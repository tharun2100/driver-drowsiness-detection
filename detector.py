"""Stage 2 webcam drowsiness and distraction monitor."""

from __future__ import annotations

import argparse
import logging
import math
import os
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Callable, Sequence

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision
from mediapipe.tasks.python.components.containers import NormalizedLandmark


PROJECT_DIR = Path(__file__).resolve().parent
LOGGER = logging.getLogger(__name__)
MODEL_PATH = PROJECT_DIR / "models" / "face_landmarker.task"
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/1/face_landmarker.task"
)
LANDMARK_GROUPS = (
    vision.FaceLandmarksConnections.FACE_LANDMARKS_LEFT_EYE,
    vision.FaceLandmarksConnections.FACE_LANDMARKS_RIGHT_EYE,
    vision.FaceLandmarksConnections.FACE_LANDMARKS_LIPS,
)

# MediaPipe Face Mesh indices, in left-to-right image order.
LEFT_EYE_EAR_POINTS = (33, 160, 158, 133, 153, 144)
RIGHT_EYE_EAR_POINTS = (362, 385, 387, 263, 373, 380)
MOUTH_POINTS = {"upper": 13, "lower": 14, "left": 78, "right": 308}
POSE_LANDMARKS = (1, 152, 33, 263, 61, 291)
POSE_MODEL_POINTS = np.array(
    [
        (0.0, 0.0, 0.0),
        (0.0, -330.0, -65.0),
        (-225.0, 170.0, -135.0),
        (225.0, 170.0, -135.0),
        (-150.0, -150.0, -125.0),
        (150.0, -150.0, -125.0),
    ],
    dtype=np.float64,
)


@dataclass(frozen=True)
class DetectionConfig:
    """Tune signal thresholds and persistence durations in one place."""

    eye_closed_ear: float = 0.21
    eye_closure_seconds: float = 1.0
    yawn_mar: float = 0.62
    yawn_seconds: float = 1.0
    looking_away_yaw_degrees: float = 25.0
    looking_away_pitch_degrees: float = 20.0
    looking_away_seconds: float = 1.2
    min_face_detection_confidence: float = 0.5
    min_face_presence_confidence: float = 0.75
    min_tracking_confidence: float = 0.75
    low_light_enhancement: bool = False
    low_light_brightness_threshold: float = 65.0
    low_light_clahe_clip_limit: float = 2.0
    low_light_clahe_grid_size: int = 8


DEFAULT_CONFIG = DetectionConfig()


@dataclass(frozen=True)
class FaceMetrics:
    ear: float
    mar: float
    yaw_degrees: float | None
    pitch_degrees: float | None


@dataclass(frozen=True)
class MonitorResult:
    status: str
    eye_closed_seconds: float
    yawn_seconds: float
    looking_away_seconds: float


@dataclass(frozen=True)
class FrameOutput:
    frame: np.ndarray
    metrics: FaceMetrics | None
    monitor: MonitorResult
    brightness: float = 0.0
    low_light: bool = False
    enhancement_applied: bool = False


@dataclass(frozen=True)
class PreprocessedFrame:
    frame: np.ndarray
    brightness: float
    low_light: bool
    enhancement_applied: bool


class LowLightPreprocessor:
    """Measure frame brightness and optionally apply CLAHE to LAB luminance."""

    def __init__(self, config: DetectionConfig = DEFAULT_CONFIG) -> None:
        self._clahe = cv2.createCLAHE(
            clipLimit=config.low_light_clahe_clip_limit,
            tileGridSize=(
                config.low_light_clahe_grid_size,
                config.low_light_clahe_grid_size,
            ),
        )

    def process(
        self, frame: np.ndarray, config: DetectionConfig = DEFAULT_CONFIG
    ) -> PreprocessedFrame:
        sample = cv2.resize(frame, (64, 64), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(sample, cv2.COLOR_BGR2GRAY)
        brightness = float(cv2.mean(gray)[0])
        low_light = brightness < config.low_light_brightness_threshold
        if not (config.low_light_enhancement and low_light):
            return PreprocessedFrame(frame, brightness, low_light, False)

        lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
        lightness, a_channel, b_channel = cv2.split(lab)
        enhanced_lightness = self._clahe.apply(lightness)
        enhanced_lab = cv2.merge((enhanced_lightness, a_channel, b_channel))
        enhanced = cv2.cvtColor(enhanced_lab, cv2.COLOR_LAB2BGR)
        return PreprocessedFrame(enhanced, brightness, low_light, True)


def ensure_model() -> Path:
    """Download the official FaceLandmarker model once, using an atomic replace."""
    if MODEL_PATH.is_file():
        return MODEL_PATH

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: str | None = None
    try:
        request = urllib.request.Request(
            MODEL_URL,
            headers={"User-Agent": "SmartDriverSafetySystem/1.0"},
        )
        with urllib.request.urlopen(request, timeout=60) as response:
            expected_size = response.headers.get("Content-Length")
            with tempfile.NamedTemporaryFile(
                mode="wb",
                dir=MODEL_PATH.parent,
                prefix=f"{MODEL_PATH.name}.",
                suffix=".tmp",
                delete=False,
            ) as temporary_file:
                temporary_path = temporary_file.name
                downloaded_size = 0
                while chunk := response.read(1024 * 1024):
                    temporary_file.write(chunk)
                    downloaded_size += len(chunk)

        if downloaded_size == 0:
            raise RuntimeError("The FaceLandmarker model download was empty.")
        if expected_size is not None and downloaded_size != int(expected_size):
            raise RuntimeError(
                "The FaceLandmarker model download was incomplete "
                f"({downloaded_size} of {expected_size} bytes)."
            )

        os.replace(temporary_path, MODEL_PATH)
        temporary_path = None
        print(f"Downloaded FaceLandmarker model to {MODEL_PATH}")
        return MODEL_PATH
    except (OSError, urllib.error.URLError, ValueError) as exc:
        raise RuntimeError(
            f"Could not download the FaceLandmarker model from {MODEL_URL}: {exc}"
        ) from exc
    finally:
        if temporary_path is not None:
            try:
                os.unlink(temporary_path)
            except FileNotFoundError:
                pass


def _distance(first: np.ndarray, second: np.ndarray) -> float:
    return float(np.linalg.norm(first - second))


def _pixel_point(
    landmarks: Sequence[NormalizedLandmark], index: int, width: int, height: int
) -> np.ndarray:
    landmark = landmarks[index]
    return np.array((landmark.x * width, landmark.y * height), dtype=np.float64)


def eye_aspect_ratio(
    landmarks: Sequence[NormalizedLandmark],
    indices: tuple[int, int, int, int, int, int],
    width: int,
    height: int,
) -> float:
    """Calculate EAR from two vertical eye spans and the horizontal eye span."""
    points = [_pixel_point(landmarks, index, width, height) for index in indices]
    horizontal = _distance(points[0], points[3])
    if horizontal <= 1e-6:
        return 0.0
    return (_distance(points[1], points[5]) + _distance(points[2], points[4])) / (
        2.0 * horizontal
    )


def mouth_aspect_ratio(
    landmarks: Sequence[NormalizedLandmark], width: int, height: int
) -> float:
    """Estimate mouth opening as vertical lip gap divided by mouth width."""
    upper = _pixel_point(landmarks, MOUTH_POINTS["upper"], width, height)
    lower = _pixel_point(landmarks, MOUTH_POINTS["lower"], width, height)
    left = _pixel_point(landmarks, MOUTH_POINTS["left"], width, height)
    right = _pixel_point(landmarks, MOUTH_POINTS["right"], width, height)
    mouth_width = _distance(left, right)
    if mouth_width <= 1e-6:
        return 0.0
    return _distance(upper, lower) / mouth_width


def _normalize_pose_angle(angle: float) -> float:
    wrapped = (angle + 180.0) % 360.0 - 180.0
    if wrapped > 90.0:
        wrapped = 180.0 - wrapped
    elif wrapped < -90.0:
        wrapped = -180.0 - wrapped
    return wrapped


def estimate_head_pose(
    landmarks: Sequence[NormalizedLandmark], width: int, height: int
) -> tuple[float, float] | None:
    """Estimate yaw and pitch in degrees using a coarse 3D face model."""
    image_points = np.array(
        [_pixel_point(landmarks, index, width, height) for index in POSE_LANDMARKS],
        dtype=np.float64,
    )
    focal_length = float(width)
    camera_matrix = np.array(
        [
            [focal_length, 0.0, width / 2.0],
            [0.0, focal_length, height / 2.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    try:
        success, rotation_vector, _ = cv2.solvePnP(
            POSE_MODEL_POINTS,
            image_points,
            camera_matrix,
            np.zeros((4, 1), dtype=np.float64),
            flags=cv2.SOLVEPNP_ITERATIVE,
        )
    except cv2.error:
        return None
    if not success:
        return None

    rotation_matrix, _ = cv2.Rodrigues(rotation_vector)
    angles, *_ = cv2.RQDecomp3x3(rotation_matrix)
    raw_pitch, raw_yaw, _ = angles
    if not math.isfinite(raw_pitch) or not math.isfinite(raw_yaw):
        return None

    yaw = _normalize_pose_angle(float(raw_yaw))
    pitch = _normalize_pose_angle(float(raw_pitch))
    return yaw, pitch


def analyze_face(
    landmarks: Sequence[NormalizedLandmark], frame_shape: tuple[int, ...]
) -> FaceMetrics:
    """Extract eye closure, mouth opening, and head-turn cues from one face."""
    height, width = frame_shape[:2]
    left_ear = eye_aspect_ratio(landmarks, LEFT_EYE_EAR_POINTS, width, height)
    right_ear = eye_aspect_ratio(landmarks, RIGHT_EYE_EAR_POINTS, width, height)
    pose = estimate_head_pose(landmarks, width, height)
    return FaceMetrics(
        ear=(left_ear + right_ear) / 2.0,
        mar=mouth_aspect_ratio(landmarks, width, height),
        yaw_degrees=pose[0] if pose else None,
        pitch_degrees=pose[1] if pose else None,
    )


class SafetyMonitor:
    """Apply persistence thresholds and prioritize the driver's visible status."""

    def __init__(self, config: DetectionConfig = DEFAULT_CONFIG) -> None:
        self.config = config
        self._closed_since: float | None = None
        self._yawning_since: float | None = None
        self._looking_away_since: float | None = None

    @staticmethod
    def _duration(started_at: float | None, now: float) -> float:
        return max(0.0, now - started_at) if started_at is not None else 0.0

    def update(self, metrics: FaceMetrics | None, now: float) -> MonitorResult:
        if metrics is None:
            self._closed_since = None
            self._yawning_since = None
            self._looking_away_since = None
            return MonitorResult("No Face Detected", 0.0, 0.0, 0.0)

        if metrics.ear < self.config.eye_closed_ear:
            if self._closed_since is None:
                self._closed_since = now
        else:
            self._closed_since = None

        if metrics.mar >= self.config.yawn_mar:
            if self._yawning_since is None:
                self._yawning_since = now
        else:
            self._yawning_since = None

        pose_available = (
            metrics.yaw_degrees is not None and metrics.pitch_degrees is not None
        )
        looking_away = pose_available and (
            abs(metrics.yaw_degrees) >= self.config.looking_away_yaw_degrees
            or abs(metrics.pitch_degrees) >= self.config.looking_away_pitch_degrees
        )
        if looking_away:
            if self._looking_away_since is None:
                self._looking_away_since = now
        else:
            self._looking_away_since = None

        eye_duration = self._duration(self._closed_since, now)
        yawn_duration = self._duration(self._yawning_since, now)
        away_duration = self._duration(self._looking_away_since, now)

        if eye_duration >= self.config.eye_closure_seconds:
            status = "Drowsy"
        elif yawn_duration >= self.config.yawn_seconds:
            status = "Yawning"
        elif away_duration >= self.config.looking_away_seconds:
            status = "Distracted"
        else:
            status = "Alert"

        return MonitorResult(status, eye_duration, yawn_duration, away_duration)

    def reset_eye_closure(self) -> None:
        """Reset the active closure timer after an awake acknowledgment."""
        self._closed_since = None


def draw_eye_and_mouth_landmarks(
    frame: np.ndarray, face_landmarks: Sequence[NormalizedLandmark]
) -> None:
    """Draw the eye and lip contours returned by the FaceLandmarker task."""
    height, width = frame.shape[:2]
    for group in LANDMARK_GROUPS:
        for connection in group:
            start = face_landmarks[connection.start]
            end = face_landmarks[connection.end]
            start_point = (
                min(max(int(start.x * width), 0), width - 1),
                min(max(int(start.y * height), 0), height - 1),
            )
            end_point = (
                min(max(int(end.x * width), 0), width - 1),
                min(max(int(end.y * height), 0), height - 1),
            )
            cv2.line(
                frame,
                start_point,
                end_point,
                color=(0, 220, 100),
                thickness=1,
                lineType=cv2.LINE_AA,
            )


class AudioAlert:
    """Play optional warning tones and a repeating drowsiness alarm."""

    def __init__(self) -> None:
        try:
            import pygame
        except ImportError as exc:
            raise RuntimeError(f"Could not import pygame for audio alerts: {exc}") from exc
        try:
            pygame.mixer.init(frequency=22050, size=-16, channels=2)
        except pygame.error as exc:
            raise RuntimeError(f"Could not initialize pygame audio alerts: {exc}") from exc
        self._pygame = pygame
        try:
            self._sound = self._make_sound(880, 0.3)
            self._alarm_sounds = [
                self._make_sound(frequency, duration)
                for frequency, duration in ((740, 0.18), (880, 0.24), (1040, 0.3))
            ]
        except (pygame.error, ValueError) as exc:
            pygame.mixer.quit()
            raise RuntimeError(f"Could not create pygame alert tones: {exc}") from exc
        self._alarm_requested = threading.Event()
        self._closed = threading.Event()
        self._channel_lock = threading.Lock()
        self._channel: Any | None = None
        self._alarm_thread = threading.Thread(
            target=self._alarm_loop,
            name="drowsiness-alarm",
            daemon=True,
        )
        self._alarm_thread.start()

    @staticmethod
    def _make_sound(frequency: int, duration: float) -> Any:
        import pygame

        sample_rate = 22050
        samples = np.arange(int(sample_rate * duration), dtype=np.float64)
        wave = 0.45 * np.sin(2.0 * np.pi * frequency * samples / sample_rate)
        stereo_wave = np.column_stack((wave, wave))
        return pygame.sndarray.make_sound(
            np.asarray(stereo_wave * 32767, dtype=np.int16)
        )

    def play(self) -> None:
        self._sound.play()

    def start_alarm(self) -> None:
        if not self._closed.is_set():
            self._alarm_requested.set()

    def stop_alarm(self) -> None:
        self._alarm_requested.clear()
        with self._channel_lock:
            if self._channel is not None:
                self._channel.stop()
                self._channel = None

    def _alarm_loop(self) -> None:
        alarm_count = 0
        while not self._closed.is_set():
            if not self._alarm_requested.wait(timeout=0.1):
                alarm_count = 0
                continue
            if self._closed.is_set() or not self._alarm_requested.is_set():
                continue

            sound_index = min(alarm_count // 3, len(self._alarm_sounds) - 1)
            try:
                channel = self._alarm_sounds[sound_index].play()
            except self._pygame.error:
                LOGGER.exception("Could not play drowsiness alarm tone")
                self._alarm_requested.clear()
                continue
            with self._channel_lock:
                self._channel = channel
            self._closed.wait(max(0.55, 1.1 - sound_index * 0.18))
            alarm_count += 1

    def close(self) -> None:
        self.stop_alarm()
        self._closed.set()
        self._alarm_thread.join(timeout=2.0)
        if self._alarm_thread.is_alive():
            raise TimeoutError("The drowsiness alarm thread did not stop in time.")
        self._pygame.mixer.quit()


STATUS_COLORS = {
    "Alert": (60, 220, 60),
    "Drowsy": (0, 0, 255),
    "Yawning": (0, 165, 255),
    "Distracted": (0, 200, 255),
    "No Face Detected": (0, 0, 255),
}
WARNING_STATUSES = {"Drowsy", "Yawning", "Distracted"}


def _draw_status(
    frame: np.ndarray,
    status: str,
    fps: float,
    metrics: FaceMetrics | None,
    result: MonitorResult,
    brightness: float,
    low_light: bool,
    enhancement_applied: bool,
) -> None:
    color = STATUS_COLORS[status]
    height, width = frame.shape[:2]
    right = min(width, 360)
    bottom = min(height, 194 if metrics is not None else 82)
    if right > 8 and bottom > 8:
        panel = frame[8:bottom, 8:right]
        shade = np.empty_like(panel)
        shade[:] = (8, 15, 21)
        cv2.addWeighted(shade, 0.72, panel, 0.28, 0, panel)

    cv2.putText(
        frame,
        f"Status: {status}",
        (20, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        color,
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        frame,
        f"FPS: {fps:.1f}",
        (20, 68),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 0),
        2,
        cv2.LINE_AA,
    )
    lighting_label = "LOW LIGHT" if low_light else "LIGHT OK"
    enhancement_label = " + CLAHE" if enhancement_applied else ""
    cv2.putText(
        frame,
        f"{lighting_label}: {brightness:.0f}/255{enhancement_label}",
        (20, 96),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (100, 220, 255) if low_light else (220, 220, 220),
        1,
        cv2.LINE_AA,
    )
    if metrics is None:
        return

    pose = (
        f"Yaw {metrics.yaw_degrees:.0f} / Pitch {metrics.pitch_degrees:.0f}"
        if metrics.yaw_degrees is not None and metrics.pitch_degrees is not None
        else "Head pose unavailable"
    )
    lines = (
        f"EAR: {metrics.ear:.2f}  closed: {result.eye_closed_seconds:.1f}s",
        f"Mouth: {metrics.mar:.2f}  open: {result.yawn_seconds:.1f}s",
        f"{pose}  away: {result.looking_away_seconds:.1f}s",
    )
    for line_number, text in enumerate(lines, start=1):
        cv2.putText(
            frame,
            text,
            (20, 100 + 27 * line_number),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )


def create_landmarker(
    config: DetectionConfig = DEFAULT_CONFIG,
) -> vision.FaceLandmarker:
    """Create the shared video-mode FaceLandmarker used by both entry points."""
    model_path = ensure_model()
    options = vision.FaceLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(model_path)),
        running_mode=vision.RunningMode.VIDEO,
        num_faces=1,
        min_face_detection_confidence=config.min_face_detection_confidence,
        min_face_presence_confidence=config.min_face_presence_confidence,
        min_tracking_confidence=config.min_tracking_confidence,
    )
    return vision.FaceLandmarker.create_from_options(options)


def process_frame(
    frame: np.ndarray,
    landmarker: vision.FaceLandmarker,
    monitor: SafetyMonitor,
    timestamp_ms: int,
    now: float,
    fps: float,
    audio_alert: AudioAlert | None = None,
    previous_status: str | None = None,
    warning_callback: Callable[
        [str, float, FaceMetrics | None], None
    ] | None = None,
    config: DetectionConfig = DEFAULT_CONFIG,
    low_light_preprocessor: LowLightPreprocessor | None = None,
) -> FrameOutput:
    """Run the shared detection, state update, optional alert, and overlay path."""
    preprocessor = low_light_preprocessor or LowLightPreprocessor(config)
    prepared = preprocessor.process(frame, config)
    rgb_frame = cv2.cvtColor(prepared.frame, cv2.COLOR_BGR2RGB)
    image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
    detection = landmarker.detect_for_video(image, timestamp_ms)

    metrics: FaceMetrics | None = None
    if detection.face_landmarks:
        face_landmarks = detection.face_landmarks[0]
        draw_eye_and_mouth_landmarks(frame, face_landmarks)
        metrics = analyze_face(face_landmarks, frame.shape)

    result = monitor.update(metrics, now)
    if (
        audio_alert is not None
        and result.status in WARNING_STATUSES
        and result.status != previous_status
        and not (result.status == "Drowsy" and warning_callback is not None)
    ):
        audio_alert.play()
    if (
        warning_callback is not None
        and result.status in WARNING_STATUSES
        and result.status != previous_status
    ):
        durations = {
            "Drowsy": result.eye_closed_seconds,
            "Yawning": result.yawn_seconds,
            "Distracted": result.looking_away_seconds,
        }
        warning_callback(result.status, durations[result.status], metrics)

    _draw_status(
        frame,
        result.status,
        fps,
        metrics,
        result,
        prepared.brightness,
        prepared.low_light,
        prepared.enhancement_applied,
    )
    return FrameOutput(
        frame,
        metrics,
        result,
        prepared.brightness,
        prepared.low_light,
        prepared.enhancement_applied,
    )


def run_webcam(
    max_frames: int | None = None,
    config: DetectionConfig = DEFAULT_CONFIG,
    audio_alert: bool = False,
) -> int:
    alert = AudioAlert() if audio_alert else None
    monitor = SafetyMonitor(config)
    low_light_preprocessor = LowLightPreprocessor(config)
    try:
        with create_landmarker(config) as landmarker:
            camera = cv2.VideoCapture(0)
            if not camera.isOpened():
                camera.release()
                print("Error: could not open webcam at camera index 0.", file=sys.stderr)
                return 1

            start_time = time.perf_counter()
            frame_count = 0
            last_timestamp_ms = -1
            previous_status: str | None = None
            try:
                while max_frames is None or frame_count < max_frames:
                    success, frame = camera.read()
                    if not success:
                        print(
                            "Error: could not read a frame from the webcam.",
                            file=sys.stderr,
                        )
                        return 1

                    frame_count += 1
                    now = time.perf_counter()
                    timestamp_ms = max(int((now - start_time) * 1000), last_timestamp_ms + 1)
                    last_timestamp_ms = timestamp_ms

                    elapsed = now - start_time
                    fps = frame_count / elapsed if elapsed > 0 else 0.0
                    output = process_frame(
                        frame,
                        landmarker,
                        monitor,
                        timestamp_ms,
                        now,
                        fps,
                        audio_alert,
                        previous_status,
                        config=config,
                        low_light_preprocessor=low_light_preprocessor,
                    )
                    previous_status = output.monitor.status
                    cv2.imshow("Smart Driver Safety System - Stage 2", output.frame)

                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break

                return 0
            finally:
                camera.release()
                cv2.destroyAllWindows()
    finally:
        if alert is not None:
            alert.close()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--max-frames",
        type=int,
        default=None,
        help="Stop after this many frames (useful for a quick startup check).",
    )
    parser.add_argument(
        "--audio-alert",
        action="store_true",
        help="Play a short pygame tone when Drowsy, Yawning, or Distracted begins.",
    )
    parser.add_argument(
        "--low-light-enhancement",
        action="store_true",
        help=(
            "Apply CLAHE to frame luminance only when brightness is below the "
            "configured threshold."
        ),
    )
    args = parser.parse_args()
    if args.max_frames is not None and args.max_frames < 1:
        parser.error("--max-frames must be greater than zero.")
    return args


if __name__ == "__main__":
    arguments = parse_args()
    try:
        raise SystemExit(
            run_webcam(
                max_frames=arguments.max_frames,
                audio_alert=arguments.audio_alert,
                config=replace(
                    DEFAULT_CONFIG,
                    low_light_enhancement=arguments.low_light_enhancement,
                ),
            )
        )
    except RuntimeError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc
