# Smart Driver Safety System

## Stage 2: drowsiness and distraction prototype

The webcam detector calculates eye aspect ratio (EAR), mouth aspect ratio
(MAR), and approximate head yaw/pitch from MediaPipe FaceLandmarker points.
Eye closure, mouth opening, and looking-away cues must persist before they
become **Drowsy**, **Yawning**, or **Distracted** states; a brief blink or head
turn does not trigger a warning. A missing face is displayed immediately as
**No Face Detected** and clears pending cue timers. When multiple warnings
overlap, the displayed priority is Drowsy, Yawning, then Distracted.

Thresholds and persistence durations are centralized in
`DetectionConfig` in `detector.py`. Defaults are EAR `< 0.21` for `1.0 s`,
MAR `>= 0.62` for `1.0 s`, or absolute yaw `>= 25°` / pitch `>= 20°` for
`1.2 s`. These are initial tuning values, not medical or safety-certified
measurements. Head pose is an approximate estimate and depends on camera
placement, driver position, and lighting.

The official FaceLandmarker task model is stored at
`models/face_landmarker.task`. If it is absent, the detector downloads it to a
temporary file and renames it into place only after the download completes.

From PowerShell in the project folder:

```powershell
.\.venv\Scripts\python.exe .\detector.py
```

For a short webcam startup check, limit the number of captured frames:

```powershell
.\.venv\Scripts\python.exe .\detector.py --max-frames 30
```

Press `q` in the preview window to exit a normal run. Camera resources are
released when the application exits.

An optional short tone can play when a warning state begins:

```powershell
.\.venv\Scripts\python.exe .\detector.py --audio-alert
```

Run the local logic and metric tests with:

```powershell
.\.venv\Scripts\python.exe -m unittest .\test_detector.py -v
```

## Flask placeholder

`app.py` serves a basic placeholder page. Run it with:

```powershell
.\.venv\Scripts\python.exe .\app.py
```

The web interface is not yet connected to the webcam detector.
