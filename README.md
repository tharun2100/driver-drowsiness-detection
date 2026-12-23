# Smart Driver Safety Using Real Time Eye And Mouth Behaviour Analysis

A local, real-time driver-monitoring prototype that watches the driver's face
through a webcam and detects **drowsiness, yawning and distraction** using eye
and mouth behaviour analysis. It alerts the driver with an escalating alarm,
records every warning event, and presents live diagnostics on a web dashboard.

> **VTU 5th-semester ISE Mini Project (BIS586), Batch 40**
> Department of Information Science & Engineering, JNN College of Engineering,
> Shivamogga — 2026-27
>
> **Team:** Sagar Chandra Y (4JN23IS034) · Sagar VS (4JN24IS133) ·
> Shreyas K (4JN24IS151) · Tharun M (4JN24IS173)
>
> **Guide:** Ms. Nagashri B.N, B.E., M.Tech, Assistant Professor, Dept. of IS&E

Detection runs entirely on the local machine — no video leaves the computer.
The indicators are experimental and are **not certified driving-safety
measurements**.

## Features

- **Real-time face landmarks** with MediaPipe FaceLandmarker (478 points)
- **Eye Aspect Ratio (EAR)** for eye-closure / drowsiness detection
- **Mouth Aspect Ratio (MAR)** for yawning detection
- **Head pose (yaw/pitch)** via OpenCV `solvePnP` for distraction detection
- **Persistence timing** — a brief blink or head turn does not trigger a warning
- **States:** Alert · Drowsy · Yawning · Distracted · No Face Detected
- **Escalating audio alarm** with a latched *"I Am Awake — Stop Alarm"*
  acknowledgement; response delay is measured and logged
- **Fatigue guidance** — rolling 10-minute pattern (Moderate / High) with
  15–20 minute rest recommendation
- **Optional low-light preprocessing** — brightness-gated CLAHE enhancement
- **Flask dashboard** — live annotated stream, driver signals, persistence
  timers, session summary and recent events
- **SQLite event log + CSV export** for session analysis
- **24 unit tests** covering detector logic and dashboard lifecycle

## How it works

```
Webcam → OpenCV capture → optional CLAHE (brightness < 65/255)
       → MediaPipe FaceLandmarker → EAR / MAR / head pose
       → persistence timers → state decision
       → dashboard + alarm/acknowledgement → SQLite log / CSV export
       → fatigue analysis
```

| Cue | Metric | Threshold | Persistence | State |
|---|---|---|---|---|
| Eye closure | EAR | < 0.21 | 1.0 s | Drowsy |
| Mouth opening | MAR | ≥ 0.62 | 1.0 s | Yawning |
| Head turn | \|yaw\| / \|pitch\| | ≥ 25° / ≥ 20° | 1.2 s | Distracted |

Priority when cues overlap: **Drowsy > Yawning > Distracted**. A missing face
shows **No Face Detected** immediately and clears pending timers. Thresholds
are centralised in `DetectionConfig` in `detector.py`. Head pose is an
approximate estimate and depends on camera placement, driver position and
lighting.

## Project structure

| File | Purpose |
|---|---|
| `detector.py` | FaceLandmarker inference, EAR/MAR/head-pose metrics, safety monitor, low-light preprocessing, standalone webcam preview |
| `app.py` | Flask dashboard, MJPEG stream, monitor thread, alarm acknowledgement |
| `event_store.py` | SQLite session/event logging, summary, fatigue analysis, CSV export |
| `templates/index.html` | Dashboard page |
| `static/dashboard.css`, `static/dashboard.js` | Dashboard styling and live updates |
| `models/face_landmarker.task` | Official MediaPipe FaceLandmarker model |
| `test_detector.py`, `test_app.py` | Unit tests (24 tests) |

## Requirements

- Python 3.10+ (developed on Python 3.14, Windows 11)
- Webcam (720p or above recommended)
- 8 GB RAM minimum; GPU optional — runs on CPU at ~26–30 FPS

Pinned dependencies (`requirements.txt`): opencv-python 5.1.0.95,
mediapipe 1.4.0, numpy 2.5.5, pandas 3.1.2, matplotlib 3.11.2,
flask 3.1.3, pygame-ce 2.5.8.

## Installation

Windows (PowerShell):

```powershell
git clone https://github.com/tharun2100/driver-drowsiness-detection.git
cd driver-drowsiness-detection
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

macOS / Linux:

```bash
git clone https://github.com/tharun2100/driver-drowsiness-detection.git
cd driver-drowsiness-detection
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Usage

Run the dashboard (recommended):

```powershell
.\.venv\Scripts\python.exe .\app.py
```

Open the local address printed by Flask (normally `http://127.0.0.1:5000`),
click **Start monitoring**, and use **Stop** to release the camera.
**Export CSV** downloads the session event report.

Standalone detector preview:

```powershell
.\.venv\Scripts\python.exe .\detector.py
.\.venv\Scripts\python.exe .\detector.py --audio-alert
.\.venv\Scripts\python.exe .\detector.py --low-light-enhancement
.\.venv\Scripts\python.exe .\detector.py --max-frames 30
```

Press `q` in the preview window to exit. Camera resources are released on exit.

## Testing

```powershell
.\.venv\Scripts\python.exe -m unittest .\test_detector.py .\test_app.py -v
```

All 24 tests pass. Live validation sessions (December 2026) correctly logged
Drowsy (EAR 0.08–0.11), Yawning (MAR up to 1.00) and Distracted
(yaw up to 62°) events with acknowledgement response delays, exported via CSV.

## Limitations

- Experimental prototype — not a certified safety device; if drowsy, stop
  somewhere safe rather than relying on the alarm
- Thresholds are initial tuning values; eye shape varies per person
- Performance drops in very dark scenes; low-light enhancement helps in dim
  light but is not a substitute for an infrared camera
- Single-face, single-camera, local-only by design (privacy first)

## Future work

- Per-driver EAR calibration
- Infrared camera support for true darkness
- Mobile app version
- Learned temporal model for early fatigue prediction
- Anonymised fleet-level rest scheduling

## References

1. T. Soukupová and J. Čech, "Real-Time Eye Blink Detection Using Facial
   Landmarks", Proc. 21st Computer Vision Winter Workshop, 2016.
2. C. Lugaresi et al., "MediaPipe: A Framework for Building Perception
   Pipelines", arXiv:1906.08172, 2019.
3. Y. Kartynnik et al., "Real-Time Facial Surface Geometry from Monocular
   Video on Mobile GPUs", arXiv:1907.06724, 2019.
4. Google, "MediaPipe Face Landmarker Task Guide", MediaPipe Documentation, 2024.
