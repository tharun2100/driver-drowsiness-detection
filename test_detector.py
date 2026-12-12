"""Local unit tests for Stage 2 drowsiness and distraction logic."""

import unittest
from unittest.mock import patch
from types import SimpleNamespace

import numpy as np

from mediapipe.tasks.python.components.containers import NormalizedLandmark

from detector import (
    DEFAULT_CONFIG,
    LEFT_EYE_EAR_POINTS,
    DetectionConfig,
    FaceMetrics,
    LowLightPreprocessor,
    SafetyMonitor,
    create_landmarker,
    eye_aspect_ratio,
    mouth_aspect_ratio,
    process_frame,
)


def make_landmarks(count: int = 478) -> list[NormalizedLandmark]:
    return [NormalizedLandmark(x=0.5, y=0.5, z=0.0) for _ in range(count)]


class LandmarkMetricTests(unittest.TestCase):
    def test_eye_aspect_ratio_uses_eye_height_and_width(self) -> None:
        landmarks = make_landmarks()
        points = {
            33: (0.2, 0.5),
            160: (0.3, 0.4),
            158: (0.4, 0.4),
            133: (0.4, 0.5),
            153: (0.4, 0.6),
            144: (0.3, 0.6),
        }
        for index, (x, y) in points.items():
            landmarks[index] = NormalizedLandmark(x=x, y=y, z=0.0)

        ear = eye_aspect_ratio(landmarks, LEFT_EYE_EAR_POINTS, 100, 100)

        self.assertAlmostEqual(ear, 1.0)

    def test_mouth_aspect_ratio_is_zero_when_lips_meet(self) -> None:
        landmarks = make_landmarks()
        landmarks[78] = NormalizedLandmark(x=0.3, y=0.5, z=0.0)
        landmarks[308] = NormalizedLandmark(x=0.7, y=0.5, z=0.0)
        landmarks[13] = NormalizedLandmark(x=0.5, y=0.5, z=0.0)
        landmarks[14] = NormalizedLandmark(x=0.5, y=0.5, z=0.0)

        self.assertEqual(mouth_aspect_ratio(landmarks, 100, 100), 0.0)


class SafetyMonitorTests(unittest.TestCase):
    def setUp(self) -> None:
        self.monitor = SafetyMonitor(DEFAULT_CONFIG)

    @staticmethod
    def metrics(ear: float = 0.3, mar: float = 0.2) -> FaceMetrics:
        return FaceMetrics(ear, mar, 0.0, 0.0)

    def test_brief_blink_returns_to_alert(self) -> None:
        self.assertEqual(self.monitor.update(self.metrics(ear=0.1), 0.0).status, "Alert")
        self.assertEqual(self.monitor.update(self.metrics(ear=0.1), 0.25).status, "Alert")
        self.assertEqual(self.monitor.update(self.metrics(), 0.3).status, "Alert")
        self.assertEqual(self.monitor.update(self.metrics(), 2.0).status, "Alert")

    def test_sustained_eye_closure_is_drowsy(self) -> None:
        self.monitor.update(self.metrics(ear=0.1), 0.0)
        self.assertEqual(
            self.monitor.update(self.metrics(ear=0.1), 0.99).status, "Alert"
        )
        self.assertEqual(
            self.monitor.update(self.metrics(ear=0.1), 1.0).status, "Drowsy"
        )

    def test_yawn_requires_persistence(self) -> None:
        self.monitor.update(self.metrics(mar=0.8), 0.0)
        self.assertEqual(
            self.monitor.update(self.metrics(mar=0.8), 0.99).status, "Alert"
        )
        self.assertEqual(
            self.monitor.update(self.metrics(mar=0.8), 1.0).status, "Yawning"
        )

    def test_head_turn_requires_persistence(self) -> None:
        turned = FaceMetrics(0.3, 0.2, 30.0, 0.0)
        self.monitor.update(turned, 0.0)
        self.assertEqual(self.monitor.update(turned, 1.19).status, "Alert")
        self.assertEqual(self.monitor.update(turned, 1.2).status, "Distracted")

    def test_no_face_clears_pending_timers(self) -> None:
        self.monitor.update(self.metrics(ear=0.1), 0.0)
        missing = self.monitor.update(None, 0.8)
        self.assertEqual(missing.status, "No Face Detected")
        self.assertEqual(missing.eye_closed_seconds, 0.0)
        self.assertEqual(self.monitor.update(self.metrics(ear=0.1), 1.3).status, "Alert")

    def test_closed_eyes_take_priority_over_other_warnings(self) -> None:
        config = DetectionConfig()
        monitor = SafetyMonitor(config)
        combined = FaceMetrics(0.1, 0.8, 30.0, 0.0)
        monitor.update(combined, 0.0)
        self.assertEqual(monitor.update(combined, 1.3).status, "Drowsy")

    def test_awake_acknowledgment_resets_eye_closure_timer(self) -> None:
        closed = self.metrics(ear=0.1)
        self.monitor.update(closed, 0.0)
        self.assertEqual(self.monitor.update(closed, 0.8).eye_closed_seconds, 0.8)

        self.monitor.reset_eye_closure()
        restarted = self.monitor.update(closed, 1.0)

        self.assertEqual(restarted.status, "Alert")
        self.assertEqual(restarted.eye_closed_seconds, 0.0)


class LandmarkerConfigTests(unittest.TestCase):
    def test_face_presence_and_tracking_confidence_are_strict(self) -> None:
        self.assertEqual(DEFAULT_CONFIG.min_face_presence_confidence, 0.75)
        self.assertEqual(DEFAULT_CONFIG.min_tracking_confidence, 0.75)

    def test_stricter_confidence_is_passed_to_mediapipe(self) -> None:
        with (
            patch("detector.ensure_model"),
            patch(
                "detector.vision.FaceLandmarker.create_from_options"
            ) as create_from_options,
        ):
            create_landmarker()

        options = create_from_options.call_args.args[0]
        self.assertEqual(options.min_face_presence_confidence, 0.75)
        self.assertEqual(options.min_tracking_confidence, 0.75)

    def test_low_light_clahe_only_runs_when_enabled_and_dark(self) -> None:
        dark = np.full((120, 160, 3), 20, dtype=np.uint8)
        bright = np.full((120, 160, 3), 180, dtype=np.uint8)
        preprocessor = LowLightPreprocessor()

        off_result = preprocessor.process(dark, DetectionConfig())
        dark_result = preprocessor.process(
            dark,
            DetectionConfig(low_light_enhancement=True),
        )
        bright_result = preprocessor.process(
            bright,
            DetectionConfig(low_light_enhancement=True),
        )

        self.assertTrue(off_result.low_light)
        self.assertFalse(off_result.enhancement_applied)
        self.assertTrue(dark_result.low_light)
        self.assertTrue(dark_result.enhancement_applied)
        self.assertFalse(np.array_equal(dark_result.frame, dark))
        self.assertFalse(bright_result.low_light)
        self.assertFalse(bright_result.enhancement_applied)
        self.assertEqual(bright_result.brightness, 180.0)

    def test_default_preprocessing_does_not_modify_frame(self) -> None:
        frame = np.full((60, 80, 3), 25, dtype=np.uint8)
        result = LowLightPreprocessor().process(frame, DEFAULT_CONFIG)

        self.assertFalse(result.enhancement_applied)
        np.testing.assert_array_equal(result.frame, frame)

    def test_missing_face_result_does_not_calculate_metrics(self) -> None:
        landmarker = SimpleNamespace(
            detect_for_video=lambda _image, _timestamp: SimpleNamespace(
                face_landmarks=[]
            )
        )
        monitor = SafetyMonitor(DEFAULT_CONFIG)
        frame = np.zeros((120, 160, 3), dtype=np.uint8)
        with patch("detector.analyze_face") as analyze_face:
            output = process_frame(
                frame,
                landmarker,
                monitor,
                timestamp_ms=0,
                now=1.0,
                fps=30.0,
            )

        analyze_face.assert_not_called()
        self.assertIsNone(output.metrics)
        self.assertEqual(output.monitor.status, "No Face Detected")


if __name__ == "__main__":
    unittest.main()
