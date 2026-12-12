"""Stage 1 webcam face-landmark detector."""

from __future__ import annotations

import argparse
import os
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision
from mediapipe.tasks.python.components.containers import NormalizedLandmark


PROJECT_DIR = Path(__file__).resolve().parent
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


def draw_eye_and_mouth_landmarks(
    frame: np.ndarray, face_landmarks: list[NormalizedLandmark]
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


def run_webcam(max_frames: int | None = None) -> int:
    model_path = ensure_model()
    options = vision.FaceLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(model_path)),
        running_mode=vision.RunningMode.VIDEO,
        num_faces=5,
        min_face_detection_confidence=0.5,
        min_face_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )

    with vision.FaceLandmarker.create_from_options(options) as landmarker:
        camera = cv2.VideoCapture(0)
        if not camera.isOpened():
            camera.release()
            print("Error: could not open webcam at camera index 0.", file=sys.stderr)
            return 1

        start_time = time.perf_counter()
        frame_count = 0
        last_timestamp_ms = -1
        try:
            while max_frames is None or frame_count < max_frames:
                success, frame = camera.read()
                if not success:
                    print("Error: could not read a frame from the webcam.", file=sys.stderr)
                    return 1

                frame_count += 1
                timestamp_ms = int((time.perf_counter() - start_time) * 1000)
                timestamp_ms = max(timestamp_ms, last_timestamp_ms + 1)
                last_timestamp_ms = timestamp_ms

                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
                result = landmarker.detect_for_video(image, timestamp_ms)

                if result.face_landmarks:
                    for face_landmarks in result.face_landmarks:
                        draw_eye_and_mouth_landmarks(frame, face_landmarks)
                else:
                    cv2.putText(
                        frame,
                        "No Face Detected",
                        (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.8,
                        (0, 0, 255),
                        2,
                        cv2.LINE_AA,
                    )

                elapsed = time.perf_counter() - start_time
                fps = frame_count / elapsed if elapsed > 0 else 0.0
                cv2.putText(
                    frame,
                    f"FPS: {fps:.1f}",
                    (20, 75),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (255, 255, 0),
                    2,
                    cv2.LINE_AA,
                )
                cv2.imshow("Smart Driver Safety System - Stage 1", frame)

                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

            return 0
        finally:
            camera.release()
            cv2.destroyAllWindows()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--max-frames",
        type=int,
        default=None,
        help="Stop after this many frames (useful for a quick startup check).",
    )
    args = parser.parse_args()
    if args.max_frames is not None and args.max_frames < 1:
        parser.error("--max-frames must be greater than zero.")
    return args


if __name__ == "__main__":
    raise SystemExit(run_webcam(max_frames=parse_args().max_frames))
