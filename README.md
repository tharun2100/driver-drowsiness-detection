# Smart Driver Safety System

Local webcam prototype for drowsiness and distraction cues using MediaPipe
FaceLandmarker, with a Flask dashboard, optional low-light preprocessing,
session event logging, and CSV export. Detection runs locally; indicators are
experimental and are not certified driving-safety measurements.

## Stage 5: optional low-light preprocessing

Low-light enhancement is off by default. When enabled in the dashboard or
with `--low-light-enhancement` in the standalone detector, the app estimates
brightness from a small downsampled grayscale frame. If mean brightness is
below `65/255`, CLAHE is applied to the LAB luminance channel before
FaceLandmarker inference. Normal-brightness frames are passed through
unchanged. The dashboard reports measured brightness, whether the frame is
considered low-light, and whether CLAHE was applied. The overlay and EAR/MAR
calculations continue to use the original camera frame and the model's
returned landmarks; frames with no landmarks still show **No Face Detected**
and do not compute facial metrics.

Enable the optional enhancement for standalone preview:

```powershell
.\.venv\Scripts\python.exe .\detector.py --low-light-enhancement
```

In the dashboard, select **Enhance low light** before starting monitoring.
The switch is locked while a session is active.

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
`1.2 s`. Face-presence and tracking confidence default to `0.75`, helping
discard uncertain tracked faces (for example, when the face is obscured).
When MediaPipe returns no face landmarks, facial metrics are not calculated
and pending cue timers are cleared. These are initial tuning values, not
medical or safety-certified measurements. Head pose is an approximate
estimate and depends on camera placement, driver position, and lighting.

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

## Stage 3: local Flask dashboard

The Flask dashboard streams the detector's processed webcam frames over MJPEG
and polls the shared monitor state for status, EAR, MAR, head yaw/pitch, FPS,
and active cue durations. Start and stop controls own a single background
monitor thread; the camera and MediaPipe task are created and released by that
thread. Optional audio alerts can be toggled while monitoring is running.
Video and face analysis are processed locally.

Run the dashboard with:

```powershell
.\.venv\Scripts\python.exe .\app.py
```

Open the local address printed by Flask (normally `http://127.0.0.1:5000`).
Use **Start monitoring** to open camera index `0`, and **Stop** to release it.
Press `Ctrl+C` in the server terminal to stop the server; shutdown also asks
the monitor thread to release its camera and audio resources.

## Stage 4: local event log and session report

Each dashboard monitoring session is recorded in
`logs/driver_events.sqlite3` (created on first run and ignored by Git). Session
start/stop and transitions into **Drowsy**, **Yawning**, or **Distracted** are
queued to a dedicated SQLite writer thread, so video inference does not wait
for event-log disk writes. Warning rows include an ISO-8601 UTC timestamp,
event type, cue duration at the warning transition, and available EAR, MAR,
yaw, and pitch values.

The dashboard shows warning counts and recent warning events for the current
or most recently completed session. The report endpoints are:

- `GET /api/summary` — session times, warning counts, and accumulated
  transition durations
- `GET /api/events?limit=20` — recent session events (limit is capped at 200)
- `GET /api/export.csv` — download the current session's CSV report

The CSV includes session start/stop rows as well as warning events. Logs stay
on the local machine and are not committed.

Run the detector logic and Flask route/lifecycle tests without a physical
webcam:

```powershell
.\.venv\Scripts\python.exe -m unittest .\test_detector.py .\test_app.py -v
```

The standalone webcam preview remains available:

```powershell
.\.venv\Scripts\python.exe .\detector.py
```

## Stage 6: drowsiness acknowledgment and rest guidance

When dashboard monitoring first enters **Drowsy**, the app latches an
acknowledgment requirement and starts an escalating repeating tone (when
audio playback is available). The high-contrast **I Am Awake — Stop Alarm**
control clears the latch, stops the tone, records an `awake_acknowledged`
event with its response delay, and resets the active eye-closure timer.
Stopping monitoring also clears the latch and closes the alarm.

The status and session summary include a rolling 10-minute fatigue pattern:

- **Moderate** after at least one drowsy event, three yawns, or one slow
  acknowledgment (10 seconds or longer).
- **High** after two drowsy events, two slow acknowledgments, or one drowsy
  event plus three yawns. The dashboard recommends stopping at a safe location
  for a 15–20 minute rest.
- **Normal** when no repeated fatigue pattern is detected.

These are heuristic prompts, not a medical assessment or guarantee of
fitness to drive. If drowsy, stop somewhere safe rather than relying on an
acknowledgment or alarm to continue driving.
