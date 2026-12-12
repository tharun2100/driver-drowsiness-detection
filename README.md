# Smart Driver Safety System

## Stage 1: webcam face-landmark test

This stage runs MediaPipe Tasks FaceLandmarker on webcam index `0`, draws
landmark contours around the eyes and mouth, and displays the current FPS. If
no face is visible, the preview displays **No Face Detected**. Press `q` in
the preview window to exit.

The first run downloads the official FaceLandmarker task model into
`models/face_landmarker.task`. The download is written to a temporary file and
renamed into place only after it completes.

From PowerShell in the project folder:

```powershell
.\.venv\Scripts\python.exe .\detector.py
```

For a short startup check, limit the number of captured frames:

```powershell
.\.venv\Scripts\python.exe .\detector.py --max-frames 30
```

## Flask placeholder

`app.py` serves a basic placeholder page. Run it with:

```powershell
.\.venv\Scripts\python.exe .\app.py
```

The web interface is not yet connected to the webcam detector.
