"""Flask routes and monitor lifecycle tests without a physical webcam."""

from __future__ import annotations

import threading
import tempfile
import time
import unittest
from pathlib import Path
from typing import Callable
from unittest.mock import patch
from datetime import datetime, timedelta, timezone

import numpy as np

from app import MonitorService, create_app
from detector import DetectionConfig, FaceMetrics, FrameOutput, MonitorResult
from event_store import EventStore


class FakeLandmarker:
    def __init__(self) -> None:
        self.closed = False

    def __enter__(self) -> FakeLandmarker:
        return self

    def __exit__(self, *_: object) -> None:
        self.closed = True


class FakeCamera:
    def __init__(self, _: int) -> None:
        self.released = False
        self.frame_read = threading.Event()

    def isOpened(self) -> bool:
        return True

    def read(self) -> tuple[bool, np.ndarray]:
        self.frame_read.set()
        time.sleep(0.005)
        return True, np.zeros((24, 32, 3), dtype=np.uint8)

    def release(self) -> None:
        self.released = True


class FakeAudio:
    def __init__(self) -> None:
        self.closed = False
        self.play_count = 0
        self.alarm_active = False
        self.alarm_start_count = 0

    def play(self) -> None:
        self.play_count += 1

    def start_alarm(self) -> None:
        self.alarm_active = True
        self.alarm_start_count += 1

    def stop_alarm(self) -> None:
        self.alarm_active = False

    def close(self) -> None:
        self.stop_alarm()
        self.closed = True


class MonitorAppTests(unittest.TestCase):
    def setUp(self) -> None:
        self.camera: FakeCamera | None = None
        self.camera_factory_calls = 0
        self.landmarker: FakeLandmarker | None = None
        self.audio: FakeAudio | None = None
        self.emit_warning = False
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        self.event_store = EventStore(
            Path(self.temp_dir.name) / "events.sqlite3"
        )
        self.addCleanup(self.event_store.close)

        def camera_factory(index: int) -> FakeCamera:
            self.camera_factory_calls += 1
            self.camera = FakeCamera(index)
            return self.camera

        def landmarker_factory(_config: object) -> FakeLandmarker:
            self.landmarker = FakeLandmarker()
            return self.landmarker

        def audio_factory() -> FakeAudio:
            self.audio = FakeAudio()
            return self.audio

        def frame_processor(
            frame: np.ndarray,
            _landmarker: FakeLandmarker,
            _monitor: object,
            _timestamp_ms: int,
            _now: float,
            _fps: float,
            audio: FakeAudio | None,
            previous_status: str | None,
            warning_callback: Callable[[str, float, FaceMetrics | None], None],
            config: DetectionConfig,
            _preprocessor: object,
        ) -> FrameOutput:
            nonlocal warning_emitted
            if audio is not None:
                audio.play()
            metrics = FaceMetrics(0.29, 0.18, 1.5, -2.0)
            if self.emit_warning and not warning_emitted:
                warning_callback("Drowsy", 1.1, metrics)
                warning_emitted = True
            result = (
                MonitorResult("Drowsy", 1.1, 0.0, 0.0)
                if self.emit_warning and warning_emitted
                else MonitorResult("Alert", 0.0, 0.0, 0.0)
            )
            return FrameOutput(
                frame,
                metrics,
                result,
                brightness=32.0,
                low_light=True,
                enhancement_applied=config.low_light_enhancement,
            )

        warning_emitted = False
        self.service = MonitorService(
            camera_factory=camera_factory,
            landmarker_factory=landmarker_factory,
            frame_processor=frame_processor,
            audio_factory=audio_factory,
            event_store=self.event_store,
        )
        self.app = create_app(self.service)
        self.app.config.update(TESTING=True)
        self.client = self.app.test_client()
        self.jpeg_patch = patch(
            "app.cv2.imencode",
            return_value=(True, np.array([0xFF, 0xD8, 0xFF], dtype=np.uint8)),
        )
        self.jpeg_patch.start()
        self.addCleanup(self.jpeg_patch.stop)
        self.addCleanup(self._stop_service)

    def _stop_service(self) -> None:
        self.service.stop()

    def _wait_for_frame(self) -> None:
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline:
            with self.service._condition:
                if self.service._frame_sequence:
                    return
                if not self.service._running:
                    break
                self.service._condition.wait(timeout=0.02)
        self.fail(f"Monitor did not publish a frame: {self.service.snapshot()}")

    def test_dashboard_and_static_assets_are_served(self) -> None:
        page = self.client.get("/")
        stylesheet = self.client.get("/static/dashboard.css")
        script = self.client.get("/static/dashboard.js")

        self.assertEqual(page.status_code, 200)
        self.assertIn(b"Live monitoring", page.data)
        self.assertIn(b'id="session-timer"', page.data)
        self.assertIn(b'id="metric-ack-delay"', page.data)
        self.assertIn(b'id="awake-ack-button"', page.data)
        self.assertIn(b'id="drawer-toggle"', page.data)
        self.assertIn(b'href="/api/export.csv"', page.data)
        self.assertIn(b'aria-haspopup="dialog"', page.data)
        self.assertIn(b'Smart Driver Safety System Using Real-Time Eye and Mouth Behaviour Analysis', page.data)
        self.assertIn(b"Mini Project (BIS586)", page.data)
        self.assertIn(b"65/255", page.data)
        self.assertIn(b"rolling 10-minute window", page.data)
        self.assertIn(b"CSV export", page.data)
        self.assertIn(b"Presented By", page.data)
        self.assertIn(b"4JN24IS134", page.data)
        self.assertIn(b"4JN24IS173", page.data)
        self.assertIn(b"4JN24IS133", page.data)
        self.assertIn(b"4JN24IS151", page.data)
        self.assertIn(b"Under Guidance Of", page.data)
        self.assertIn(b'aria-modal="true"', page.data)
        self.assertIn(b"aboutDialog.showModal()", script.data)
        self.assertIn("aboutDialog.addEventListener", script.data.decode("utf-8"))
        self.assertIn(b"#f5f5f7", stylesheet.data)
        self.assertIn(b"backdrop-filter: blur(16px)", stylesheet.data)
        self.assertEqual(stylesheet.status_code, 200)
        self.assertEqual(script.status_code, 200)
        page.close()
        stylesheet.close()
        script.close()

    def test_start_status_audio_stream_and_stop_lifecycle(self) -> None:
        started = self.client.post(
            "/api/start",
            json={"audio_enabled": True, "low_light_enhancement": True},
        )
        self.assertEqual(started.status_code, 202)
        self._wait_for_frame()

        status = self.client.get("/api/status").get_json()
        self.assertTrue(status["running"])
        self.assertEqual(status["status"], "Alert")
        self.assertEqual(status["ear"], 0.29)
        self.assertEqual(status["mar"], 0.18)
        self.assertEqual(status["yaw"], 1.5)
        self.assertEqual(status["pitch"], -2.0)
        self.assertTrue(status["audio_enabled"])
        self.assertEqual(status["brightness"], 32.0)
        self.assertTrue(status["low_light"])
        self.assertTrue(status["low_light_enhancement"])
        self.assertTrue(status["enhancement_applied"])
        self.assertFalse(status["awake_ack_required"])
        self.assertIn(status["fatigue_level"], {"Normal", "Moderate", "High"})
        self.assertTrue(status["rest_recommendation"])
        self.assertIsNotNone(self.audio)
        self.assertGreater(self.audio.play_count, 0)

        stream = self.client.get("/video_feed", buffered=False)
        self.assertIn("multipart/x-mixed-replace", stream.content_type)
        first_frame = next(stream.response)
        self.assertIn(b"Content-Type: image/jpeg", first_frame)
        stream.close()

        audio_off = self.client.post("/api/audio", json={"enabled": False})
        self.assertEqual(audio_off.status_code, 200)
        self.assertFalse(audio_off.get_json()["audio_enabled"])
        stopped = self.client.post("/api/stop")
        self.assertEqual(stopped.status_code, 200)
        self.assertFalse(stopped.get_json()["running"])
        self.assertEqual(stopped.get_json()["status"], "Stopped")
        self.assertTrue(self.camera.released)
        self.assertTrue(self.landmarker.closed)
        self.assertTrue(self.audio.closed)
        summary = self.client.get("/api/summary").get_json()
        self.assertEqual(summary["session_id"], stopped.get_json()["session_id"])
        self.assertEqual(summary["counts"]["Drowsy"], 0)
        events = self.client.get("/api/events?limit=10").get_json()["events"]
        self.assertEqual(
            {event["event_type"] for event in events},
            {"session_start", "session_stop"},
        )
        export = self.client.get("/api/export.csv")
        self.assertEqual(export.status_code, 200)
        self.assertIn("text/csv", export.content_type)
        self.assertIn(b"session_start", export.data)
        export.close()

    def test_warning_transition_is_logged_once_with_metrics_and_summary(self) -> None:
        self.emit_warning = True
        self.client.post("/api/start", json={})
        self._wait_for_frame()

        events_response = self.client.get("/api/events?limit=10")
        warning_events = [
            event
            for event in events_response.get_json()["events"]
            if event["event_type"] == "Drowsy"
        ]
        self.assertEqual(len(warning_events), 1)
        warning = warning_events[0]
        self.assertGreaterEqual(warning["duration_seconds"], 1.0)
        self.assertEqual(warning["ear"], 0.29)
        self.assertEqual(warning["mar"], 0.18)
        self.assertEqual(warning["yaw"], 1.5)
        self.assertEqual(warning["pitch"], -2.0)
        self.assertIsNotNone(self.audio)
        self.assertTrue(self.audio.alarm_active)
        self.assertEqual(self.audio.alarm_start_count, 1)

        summary = self.client.get("/api/summary").get_json()
        self.assertEqual(summary["total_warnings"], 1)
        self.assertEqual(summary["counts"]["Drowsy"], 1)
        self.assertGreaterEqual(summary["durations_seconds"]["Drowsy"], 1.0)
        stopped = self.client.post("/api/stop").get_json()
        self.assertFalse(self.audio.alarm_active)
        self.assertTrue(self.audio.closed)
        self.assertEqual(warning["session_id"], stopped["session_id"])

    def test_acknowledgement_route_clears_latch_stops_alarm_and_logs_delay(self) -> None:
        self.emit_warning = True
        self.client.post("/api/start", json={})
        self._wait_for_frame()
        self.assertTrue(self.service.snapshot()["awake_ack_required"])

        with patch("app.time.monotonic", return_value=100.0):
            with self.service._condition:
                self.service._drowsy_started_monotonic = 90.0
            response = self.client.post("/api/acknowledge", json={})

        self.assertEqual(response.status_code, 200)
        state = response.get_json()
        self.assertFalse(state["awake_ack_required"])
        self.assertAlmostEqual(state["ack_response_delay_seconds"], 10.0)
        self.assertFalse(self.audio.alarm_active)
        self.assertEqual(state["eye_closed_seconds"], 0.0)
        self.event_store.flush()
        events = self.client.get("/api/events?limit=20").get_json()["events"]
        acknowledgements = [
            event for event in events if event["event_type"] == "awake_acknowledged"
        ]
        self.assertEqual(len(acknowledgements), 1)
        self.assertEqual(acknowledgements[0]["duration_seconds"], 10.0)
        self.client.post("/api/stop")

    def test_acknowledgement_without_latched_drowsiness_is_rejected(self) -> None:
        response = self.client.post("/api/acknowledge", json={})

        self.assertEqual(response.status_code, 409)
        self.assertFalse(response.get_json()["awake_ack_required"])

    def test_fatigue_analysis_uses_recent_session_event_patterns(self) -> None:
        session_id = self.event_store.start_session()
        self.event_store.record_warning(session_id, "Yawning", 1.2, 0.3, 0.8, 2, 1)
        self.event_store.record_warning(session_id, "Yawning", 1.1, 0.3, 0.8, 2, 1)
        self.event_store.record_warning(session_id, "Yawning", 1.0, 0.3, 0.8, 2, 1)
        moderate = self.event_store.fatigue_analysis(session_id)
        self.assertEqual(moderate["fatigue_level"], "Moderate")
        self.assertIn("safe break", moderate["rest_recommendation"])

        self.event_store.record_warning(session_id, "Drowsy", 1.0, 0.1, 0.2, 2, 1)
        self.event_store.record_warning(session_id, "Drowsy", 1.1, 0.1, 0.2, 2, 1)
        high = self.event_store.fatigue_analysis(session_id)
        self.assertEqual(high["fatigue_level"], "High")
        self.assertIn("safe location", high["rest_recommendation"])

        expired = self.event_store.fatigue_analysis(
            session_id, now=datetime.now(timezone.utc) + timedelta(minutes=11)
        )
        self.assertEqual(expired["fatigue_level"], "Normal")

    def test_invalid_audio_options_return_bad_request(self) -> None:
        start = self.client.post("/api/start", json={"audio_enabled": "yes"})
        toggle = self.client.post("/api/audio", json={"enabled": 1})
        non_object = self.client.post("/api/start", json=[])
        invalid_low_light = self.client.post(
            "/api/start", json={"low_light_enhancement": "true"}
        )

        self.assertEqual(start.status_code, 400)
        self.assertEqual(toggle.status_code, 400)
        self.assertEqual(non_object.status_code, 400)
        self.assertEqual(invalid_low_light.status_code, 400)
        self.assertFalse(self.service.snapshot()["running"])

    def test_duplicate_start_requests_share_one_monitor_session(self) -> None:
        first = self.client.post("/api/start", json={"low_light_enhancement": True})
        self._wait_for_frame()
        second = self.client.post("/api/start", json={"low_light_enhancement": False})

        self.assertEqual(first.status_code, 202)
        self.assertEqual(second.status_code, 202)
        self.assertEqual(
            first.get_json()["session_id"], second.get_json()["session_id"]
        )
        self.assertTrue(second.get_json()["low_light_enhancement"])
        self.assertIsNotNone(self.camera)
        self.assertTrue(self.camera.frame_read.is_set())
        self.assertEqual(self.camera_factory_calls, 1)
        self.assertEqual(
            len(
                [
                    event
                    for event in self.client.get("/api/events?limit=20").get_json()[
                        "events"
                    ]
                    if event["event_type"] == "session_start"
                ]
            ),
            1,
        )

    def test_audio_toggle_can_be_set_before_monitor_starts(self) -> None:
        response = self.client.post("/api/audio", json={"enabled": True})

        self.assertEqual(response.status_code, 200)
        self.assertTrue(response.get_json()["audio_enabled"])

    def test_camera_failure_is_reported_and_camera_is_released(self) -> None:
        class ClosedCamera(FakeCamera):
            def isOpened(self) -> bool:
                return False

        camera = ClosedCamera(0)
        landmarker = FakeLandmarker()
        event_store = EventStore(Path(self.temp_dir.name) / "failed-camera.sqlite3")
        self.addCleanup(event_store.close)
        service = MonitorService(
            camera_factory=lambda _index: camera,
            landmarker_factory=lambda _config: landmarker,
            frame_processor=lambda *_args: self.fail("No frame should be processed."),
            audio_factory=FakeAudio,
            event_store=event_store,
        )
        self.addCleanup(service.stop)
        client = create_app(service).test_client()

        with self.assertLogs("app", level="ERROR"):
            client.post("/api/start", json={})
            deadline = time.monotonic() + 2.0
            while time.monotonic() < deadline and service.snapshot()["running"]:
                time.sleep(0.01)

        status = client.get("/api/status").get_json()
        self.assertFalse(status["running"])
        self.assertEqual(status["status"], "Error")
        self.assertIn("Could not open webcam", status["error"])
        self.assertTrue(camera.released)
        self.assertTrue(landmarker.closed)


if __name__ == "__main__":
    unittest.main()
