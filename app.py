"""Flask dashboard and thread-safe webcam monitor service."""

from __future__ import annotations

import atexit
import csv
import io
import logging
import threading
import time
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path
from typing import Any, Callable

import cv2
from flask import Flask, Response, jsonify, render_template, request

from detector import (
    DEFAULT_CONFIG,
    AudioAlert,
    DetectionConfig,
    FaceMetrics,
    FrameOutput,
    LowLightPreprocessor,
    SafetyMonitor,
    create_landmarker,
    process_frame,
)
from event_store import EventStore


LOGGER = logging.getLogger(__name__)
BOUNDARY = b"frame"


class MonitorService:
    """Own the camera and detector on one worker thread; publish immutable snapshots."""

    def __init__(
        self,
        config: DetectionConfig = DEFAULT_CONFIG,
        camera_factory: Callable[[int], Any] | None = None,
        landmarker_factory: Callable[..., Any] | None = None,
        frame_processor: Callable[..., Any] | None = None,
        audio_factory: Callable[[], AudioAlert] | None = None,
        event_store: EventStore | None = None,
    ) -> None:
        self.config = config
        self._camera_factory = camera_factory or cv2.VideoCapture
        self._landmarker_factory = landmarker_factory or create_landmarker
        self._frame_processor = frame_processor or process_frame
        self._audio_factory = audio_factory or AudioAlert
        self.event_store = event_store or EventStore(
            Path(__file__).resolve().parent / "logs" / "driver_events.sqlite3"
        )
        self._condition = threading.Condition()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._running = False
        self._status = "Stopped"
        self._fps = 0.0
        self._metrics: FaceMetrics | None = None
        self._eye_closed_seconds = 0.0
        self._yawn_seconds = 0.0
        self._looking_away_seconds = 0.0
        self._audio_enabled = False
        self._audio_error: str | None = None
        self._error: str | None = None
        self._jpeg: bytes | None = None
        self._frame_sequence = 0
        self._session_id: str | None = None
        self._event_log_error: str | None = None
        self._session_config = config
        self._brightness: float | None = None
        self._low_light = False
        self._enhancement_applied = False
        self._awake_ack_required = False
        self._drowsy_started_monotonic: float | None = None
        self._ack_reset_event = threading.Event()
        self._ack_response_delay_seconds: float | None = None
        self._alarm_audio: AudioAlert | None = None

    def snapshot(self) -> dict[str, Any]:
        with self._condition:
            metrics = self._metrics
            return {
                "running": self._running,
                "status": self._status,
                "fps": round(self._fps, 1),
                "ear": round(metrics.ear, 3) if metrics else None,
                "mar": round(metrics.mar, 3) if metrics else None,
                "yaw": round(metrics.yaw_degrees, 1)
                if metrics and metrics.yaw_degrees is not None
                else None,
                "pitch": round(metrics.pitch_degrees, 1)
                if metrics and metrics.pitch_degrees is not None
                else None,
                "eye_closed_seconds": round(self._eye_closed_seconds, 2),
                "yawn_seconds": round(self._yawn_seconds, 2),
                "looking_away_seconds": round(self._looking_away_seconds, 2),
                "audio_enabled": self._audio_enabled,
                "audio_error": self._audio_error,
                "error": self._error,
                "event_log_error": self._event_log_error,
                "session_id": self._session_id,
                "brightness": round(self._brightness, 1)
                if self._brightness is not None
                else None,
                "low_light": self._low_light,
                "low_light_enhancement": self._session_config.low_light_enhancement,
                "enhancement_applied": self._enhancement_applied,
                "awake_ack_required": self._awake_ack_required,
                "ack_response_delay_seconds": self._ack_response_delay_seconds,
            }

    def start(
        self,
        audio_enabled: bool = False,
        low_light_enhancement: bool | None = None,
    ) -> dict[str, Any]:
        with self._condition:
            if self._thread is not None and self._thread.is_alive():
                return self.snapshot()

            self._session_config = replace(
                self.config,
                low_light_enhancement=(
                    self.config.low_light_enhancement
                    if low_light_enhancement is None
                    else low_light_enhancement
                ),
            )
            self._stop_event.clear()
            self._running = True
            self._status = "Starting"
            self._fps = 0.0
            self._metrics = None
            self._eye_closed_seconds = 0.0
            self._yawn_seconds = 0.0
            self._looking_away_seconds = 0.0
            self._audio_enabled = audio_enabled
            self._audio_error = None
            self._error = None
            self._event_log_error = None
            self._jpeg = None
            self._frame_sequence = 0
            self._brightness = None
            self._low_light = False
            self._enhancement_applied = False
            self._awake_ack_required = False
            self._drowsy_started_monotonic = None
            self._ack_response_delay_seconds = None
            self._ack_reset_event.clear()
            self._alarm_audio = None
            self._session_id = self.event_store.start_session()
            self._thread = threading.Thread(
                target=self._run,
                name="driver-safety-monitor",
                daemon=True,
            )
            self._thread.start()
            self._condition.notify_all()
            return self.snapshot()

    def stop(self, timeout: float = 10.0) -> dict[str, Any]:
        with self._condition:
            thread = self._thread
            if thread is None:
                return self.snapshot()
            self._stop_event.set()
            self._condition.notify_all()

        if thread is not threading.current_thread():
            thread.join(timeout)
            if thread.is_alive():
                raise TimeoutError(
                    "The monitor has not stopped yet; camera cleanup is still in progress."
                )
        with self._condition:
            if self._thread is thread:
                self._thread = None
            return self.snapshot()

    def set_audio_enabled(self, enabled: bool) -> dict[str, Any]:
        with self._condition:
            self._audio_enabled = enabled
            self._audio_error = None
            self._condition.notify_all()
            return self.snapshot()

    def acknowledge_awake(self) -> tuple[dict[str, Any], bool]:
        with self._condition:
            if not self._awake_ack_required:
                return self.snapshot(), False
            now = time.monotonic()
            started_at = self._drowsy_started_monotonic
            delay = max(0.0, now - started_at) if started_at is not None else 0.0
            session_id = self._session_id
            metrics = self._metrics
            alarm = self._alarm_audio
            self._awake_ack_required = False
            self._drowsy_started_monotonic = None
            self._ack_response_delay_seconds = delay
            self._eye_closed_seconds = 0.0
            self._ack_reset_event.set()
            self._condition.notify_all()

        if alarm is not None:
            alarm.stop_alarm()
        if session_id is not None:
            try:
                self.event_store.record_acknowledgement(
                    session_id,
                    delay,
                    metrics.ear if metrics else None,
                    metrics.mar if metrics else None,
                    metrics.yaw_degrees if metrics else None,
                    metrics.pitch_degrees if metrics else None,
                )
            except RuntimeError as exc:
                LOGGER.exception("Could not enqueue awake acknowledgment event")
                with self._condition:
                    self._event_log_error = str(exc)
                    self._condition.notify_all()
        return self.snapshot(), True

    def session_summary(self) -> dict[str, Any]:
        with self._condition:
            session_id = self._session_id
        return self.event_store.summary(session_id)

    def status_report(self) -> dict[str, Any]:
        state = self.snapshot()
        return {
            **state,
            **self.event_store.fatigue_analysis(state["session_id"]),
        }

    def session_report(self) -> dict[str, Any]:
        with self._condition:
            session_id = self._session_id
        return {
            **self.event_store.summary(session_id),
            **self.event_store.fatigue_analysis(session_id),
        }

    def recent_events(self, limit: int = 20) -> list[dict[str, Any]]:
        with self._condition:
            session_id = self._session_id
        return self.event_store.recent_events(session_id, limit)

    def export_rows(self) -> list[dict[str, Any]]:
        with self._condition:
            session_id = self._session_id
        return self.event_store.export_rows(session_id)

    def stream(self) -> Iterator[bytes]:
        with self._condition:
            sequence = (
                self._frame_sequence - 1
                if self._jpeg is not None
                else self._frame_sequence
            )
        while True:
            with self._condition:
                self._condition.wait_for(
                    lambda: self._frame_sequence != sequence or not self._running,
                    timeout=1.0,
                )
                frame = self._jpeg
                current_sequence = self._frame_sequence
                running = self._running

            if frame is not None and current_sequence != sequence:
                sequence = current_sequence
                yield (
                    b"--"
                    + BOUNDARY
                    + b"\r\nContent-Type: image/jpeg\r\n\r\n"
                    + frame
                    + b"\r\n"
                )
            if not running:
                return

    def _audio_requested(self) -> bool:
        with self._condition:
            return self._audio_enabled

    def _publish_frame(
        self,
        jpeg: bytes,
        output: FrameOutput,
        fps: float,
    ) -> None:
        with self._condition:
            self._jpeg = jpeg
            self._frame_sequence += 1
            self._metrics = output.metrics
            self._status = output.monitor.status
            self._eye_closed_seconds = output.monitor.eye_closed_seconds
            self._yawn_seconds = output.monitor.yawn_seconds
            self._looking_away_seconds = output.monitor.looking_away_seconds
            self._fps = fps
            self._brightness = output.brightness
            self._low_light = output.low_light
            self._enhancement_applied = output.enhancement_applied
            self._condition.notify_all()

    def _run(self) -> None:
        camera: Any | None = None
        audio: AudioAlert | None = None
        try:
            try:
                audio = self._audio_factory()
            except RuntimeError as exc:
                LOGGER.exception("Drowsiness alarm audio is unavailable")
                with self._condition:
                    self._audio_error = str(exc)
                    self._condition.notify_all()
            with self._condition:
                self._alarm_audio = audio
            with self._condition:
                session_config = self._session_config
            with self._landmarker_factory(session_config) as landmarker:
                camera = self._camera_factory(0)
                if not camera.isOpened():
                    raise RuntimeError("Could not open webcam at camera index 0.")

                monitor = SafetyMonitor(session_config)
                low_light_preprocessor = LowLightPreprocessor(session_config)
                start_time = time.perf_counter()
                frame_count = 0
                last_timestamp_ms = -1
                previous_status: str | None = None
                with self._condition:
                    session_id = self._session_id
                if session_id is None:
                    raise RuntimeError("Monitor session was not initialized.")

                def log_warning(
                    event_type: str,
                    duration_seconds: float,
                    metrics: FaceMetrics | None,
                ) -> None:
                    if event_type == "Drowsy":
                        with self._condition:
                            if not self._awake_ack_required:
                                self._awake_ack_required = True
                                self._drowsy_started_monotonic = time.monotonic()
                                if audio is not None:
                                    audio.start_alarm()
                                self._condition.notify_all()
                    try:
                        self.event_store.record_warning(
                            session_id,
                            event_type,
                            duration_seconds,
                            metrics.ear if metrics else None,
                            metrics.mar if metrics else None,
                            metrics.yaw_degrees if metrics else None,
                            metrics.pitch_degrees if metrics else None,
                        )
                    except RuntimeError as exc:
                        LOGGER.exception("Could not enqueue warning event")
                        with self._condition:
                            self._event_log_error = str(exc)
                            self._condition.notify_all()

                while not self._stop_event.is_set():
                    if self._ack_reset_event.is_set():
                        self._ack_reset_event.clear()
                        monitor.reset_eye_closure()
                        previous_status = "Alert"
                    success, frame = camera.read()
                    if not success:
                        if self._stop_event.is_set():
                            break
                        raise RuntimeError("Could not read a frame from the webcam.")

                    now = time.perf_counter()
                    frame_count += 1
                    timestamp_ms = max(
                        int((now - start_time) * 1000), last_timestamp_ms + 1
                    )
                    last_timestamp_ms = timestamp_ms
                    elapsed = now - start_time
                    fps = frame_count / elapsed if elapsed > 0 else 0.0

                    optional_audio = audio if self._audio_requested() else None

                    output = self._frame_processor(
                        frame,
                        landmarker,
                        monitor,
                        timestamp_ms,
                        now,
                        fps,
                        optional_audio,
                        previous_status,
                        log_warning,
                        session_config,
                        low_light_preprocessor,
                    )
                    previous_status = output.monitor.status
                    encoded, jpeg = cv2.imencode(".jpg", output.frame)
                    if not encoded:
                        raise RuntimeError("Could not encode the webcam frame as JPEG.")
                    self._publish_frame(jpeg.tobytes(), output, fps)
        except Exception as exc:
            LOGGER.exception("Webcam monitor stopped with an error")
            with self._condition:
                self._error = str(exc)
                self._status = "Error"
                self._condition.notify_all()
        finally:
            cleanup_errors: list[str] = []
            with self._condition:
                session_id = self._session_id
            if session_id is not None:
                try:
                    self.event_store.stop_session(session_id)
                except RuntimeError as exc:
                    LOGGER.exception("Could not enqueue session-stop event")
                    with self._condition:
                        self._event_log_error = str(exc)
                    cleanup_errors.append(f"Could not log session stop: {exc}")
            if audio is not None:
                try:
                    audio.stop_alarm()
                except Exception as exc:
                    LOGGER.exception("Could not stop the drowsiness alarm")
                    cleanup_errors.append(f"Could not stop drowsiness alarm: {exc}")
            if camera is not None:
                try:
                    camera.release()
                except Exception as exc:
                    LOGGER.exception("Could not release the webcam cleanly")
                    cleanup_errors.append(f"Could not release webcam: {exc}")
            if audio is not None:
                try:
                    audio.close()
                except Exception as exc:
                    LOGGER.exception("Could not close the audio alert cleanly")
                    cleanup_errors.append(f"Could not close audio alerts: {exc}")
            with self._condition:
                self._awake_ack_required = False
                self._drowsy_started_monotonic = None
                self._alarm_audio = None
                if cleanup_errors:
                    cleanup_message = "; ".join(cleanup_errors)
                    self._error = (
                        f"{self._error}; {cleanup_message}"
                        if self._error
                        else cleanup_message
                    )
                    self._status = "Error"
                self._running = False
                if self._status != "Error":
                    self._status = "Stopped"
                self._condition.notify_all()


def create_app(monitor: MonitorService | None = None) -> Flask:
    flask_app = Flask(__name__)
    service = monitor or MonitorService()
    flask_app.extensions["monitor_service"] = service

    @flask_app.get("/")
    def home() -> str:
        return render_template("index.html")

    @flask_app.get("/api/status")
    def status() -> Response:
        try:
            return jsonify(service.status_report())
        except RuntimeError as exc:
            return jsonify({"error": str(exc)}), 503

    @flask_app.get("/api/summary")
    def summary() -> Response:
        try:
            return jsonify(service.session_report())
        except RuntimeError as exc:
            return jsonify({"error": str(exc)}), 503

    @flask_app.get("/api/events")
    def events() -> Response:
        try:
            limit = request.args.get("limit", default=20, type=int)
            return jsonify({"events": service.recent_events(limit)})
        except RuntimeError as exc:
            return jsonify({"error": str(exc)}), 503

    @flask_app.get("/api/export.csv")
    def export_csv() -> Response:
        try:
            rows = service.export_rows()
        except RuntimeError as exc:
            return jsonify({"error": str(exc)}), 503
        output = io.StringIO(newline="")
        columns = (
            "session_id",
            "timestamp",
            "event_type",
            "duration_seconds",
            "ear",
            "mar",
            "yaw",
            "pitch",
        )
        writer = csv.DictWriter(output, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
        return Response(
            output.getvalue(),
            mimetype="text/csv",
            headers={
                "Content-Disposition": 'attachment; filename="driver-safety-events.csv"'
            },
        )

    @flask_app.get("/video_feed")
    def video_feed() -> Response:
        return Response(
            service.stream(),
            mimetype="multipart/x-mixed-replace; boundary=frame",
            headers={"Cache-Control": "no-store"},
        )

    @flask_app.post("/api/start")
    def start_monitor() -> tuple[Response, int] | Response:
        payload = request.get_json(silent=True)
        if not isinstance(payload, dict):
            return jsonify({"error": "Request body must be a JSON object."}), 400
        audio_enabled = payload.get("audio_enabled", False)
        if not isinstance(audio_enabled, bool):
            return jsonify({"error": "audio_enabled must be a boolean."}), 400
        low_light_enhancement = payload.get(
            "low_light_enhancement", service.config.low_light_enhancement
        )
        if not isinstance(low_light_enhancement, bool):
            return jsonify({"error": "low_light_enhancement must be a boolean."}), 400
        snapshot = service.start(
            audio_enabled=audio_enabled,
            low_light_enhancement=low_light_enhancement,
        )
        return jsonify(snapshot), 202

    @flask_app.post("/api/stop")
    def stop_monitor() -> tuple[Response, int] | Response:
        try:
            return jsonify(service.stop())
        except TimeoutError as exc:
            return jsonify({"error": str(exc), **service.snapshot()}), 503

    @flask_app.post("/api/acknowledge")
    def acknowledge() -> tuple[Response, int] | Response:
        state, acknowledged = service.acknowledge_awake()
        if not acknowledged:
            return jsonify({"error": "No awake acknowledgment is currently required.", **state}), 409
        try:
            return jsonify(service.status_report())
        except RuntimeError as exc:
            return jsonify({"error": str(exc), **state}), 503

    @flask_app.post("/api/audio")
    def set_audio() -> tuple[Response, int] | Response:
        payload = request.get_json(silent=True)
        if not isinstance(payload, dict):
            return jsonify({"error": "Request body must be a JSON object."}), 400
        enabled = payload.get("enabled")
        if not isinstance(enabled, bool):
            return jsonify({"error": "enabled must be a boolean."}), 400
        return jsonify(service.set_audio_enabled(enabled))

    return flask_app


monitor_service = MonitorService()
app = create_app(monitor_service)


def _shutdown_monitor() -> None:
    try:
        monitor_service.stop()
    except TimeoutError:
        LOGGER.exception("Timed out while stopping the webcam monitor")
    try:
        monitor_service.event_store.close()
    except (TimeoutError, RuntimeError):
        LOGGER.exception("Could not close the local event log cleanly")


atexit.register(_shutdown_monitor)


if __name__ == "__main__":
    app.run(threaded=True, use_reloader=False)
