const statusBadge = document.querySelector("#status-badge");
const connectionNote = document.querySelector("#connection-note");
const feedState = document.querySelector("#feed-state");
const feedDot = document.querySelector("#feed-dot");
const telemetryState = document.querySelector("#telemetry-state");
const telemetryDot = document.querySelector("#telemetry-dot");
const edgePill = document.querySelector(".edge-pill");
const edgeDot = document.querySelector("#edge-dot");
const edgeStatusLabel = document.querySelector("#edge-status-label");
const sessionTimer = document.querySelector("#session-timer");
const videoFeed = document.querySelector("#video-feed");
const videoPlaceholder = document.querySelector("#video-placeholder");
const videoClaheTag = document.querySelector("#video-clahe-tag");
const errorMessage = document.querySelector("#error-message");
const startButton = document.querySelector("#start-button");
const stopButton = document.querySelector("#stop-button");
const audioToggle = document.querySelector("#audio-toggle");
const lowLightToggle = document.querySelector("#low-light-toggle");
const awakeAckBanner = document.querySelector("#awake-ack-banner");
const awakeAckButton = document.querySelector("#awake-ack-button");
const ackElapsed = document.querySelector("#ack-elapsed");
const aboutButton = document.querySelector("#about-button");
const aboutDialog = document.querySelector("#about-dialog");
const aboutCloseButton = document.querySelector("#about-close");
const drawerToggle = document.querySelector("#drawer-toggle");
const eventDrawerBody = document.querySelector("#event-drawer-body");
const summaryTotal = document.querySelector("#summary-total");
const recentEvents = document.querySelector("#recent-events");

const countFields = {
  Drowsy: document.querySelector("#count-drowsy"),
  Yawning: document.querySelector("#count-yawning"),
  Distracted: document.querySelector("#count-distracted"),
};

const fatigueFields = {
  level: document.querySelector("#fatigue-level"),
  recommendation: document.querySelector("#rest-recommendation"),
  drowsy: document.querySelector("#fatigue-drowsy"),
  yawning: document.querySelector("#fatigue-yawning"),
  slowAcks: document.querySelector("#fatigue-slow-acks"),
};

const fields = {
  ear: document.querySelector("#metric-ear"),
  mar: document.querySelector("#metric-mar"),
  yaw: document.querySelector("#metric-yaw"),
  pitch: document.querySelector("#metric-pitch"),
  fps: document.querySelector("#metric-fps"),
  videoFps: document.querySelector("#video-fps"),
  light: document.querySelector("#metric-light"),
  lightContainer: document.querySelector(".lighting-metric"),
  ackDelay: document.querySelector("#metric-ack-delay"),
  eyes: document.querySelector("#duration-eyes"),
  yawn: document.querySelector("#duration-yawn"),
  away: document.querySelector("#duration-away"),
  barEyes: document.querySelector("#bar-eyes"),
  barYawn: document.querySelector("#bar-yawn"),
  barAway: document.querySelector("#bar-away"),
};

const CUE_GATES = {
  eyes: 1.0,
  yawn: 1.0,
  away: 1.2,
};

let lowLightPreferenceDirty = false;
let ackLatchStartedMs = null;
let sessionStartedMs = null;
let sessionEndedMs = null;
let isMonitorRunning = false;

function formatNumber(value, digits = 2, suffix = "") {
  return value === null || value === undefined ? "—" : `${Number(value).toFixed(digits)}${suffix}`;
}

function formatDurationClock(totalSeconds) {
  const clamped = Math.max(0, Math.floor(totalSeconds));
  const hours = String(Math.floor(clamped / 3600)).padStart(2, "0");
  const minutes = String(Math.floor((clamped % 3600) / 60)).padStart(2, "0");
  const seconds = String(clamped % 60).padStart(2, "0");
  return `${hours}:${minutes}:${seconds}`;
}

function updateLiveTimers() {
  if (sessionStartedMs !== null) {
    const endMs = isMonitorRunning || sessionEndedMs === null ? Date.now() : sessionEndedMs;
    sessionTimer.textContent = formatDurationClock((endMs - sessionStartedMs) / 1000);
  } else {
    sessionTimer.textContent = "00:00:00";
  }

  if (ackLatchStartedMs !== null && !awakeAckBanner.hidden) {
    const elapsedSeconds = Math.max(0, (Date.now() - ackLatchStartedMs) / 1000);
    ackElapsed.textContent = `${elapsedSeconds.toFixed(1)} s`;
  }
}

function setCueProgress(barElement, seconds, gateSeconds) {
  const numeric = Number(seconds) || 0;
  const pct = Math.min(100, Math.max(0, (numeric / gateSeconds) * 100));
  barElement.style.width = `${pct.toFixed(1)}%`;
}

function setStatusDot(dot, tone) {
  dot.className = "status-dot";
  if (tone) dot.classList.add(tone);
}

function updateEdgeIndicators(state) {
  if (state.awake_ack_required || state.status === "Drowsy" || state.status === "Error") {
    edgePill.className = "edge-pill is-alarm";
    setStatusDot(edgeDot, "is-danger");
    edgeStatusLabel.textContent = state.status === "Error" ? "Sensor Fault" : "Alarm Latched";
  } else if (state.running) {
    edgePill.className = "edge-pill is-live";
    setStatusDot(edgeDot, state.status === "Yawning" || state.status === "Distracted" ? "is-caution" : "is-active");
    edgeStatusLabel.textContent = "Live · Local Edge";
  } else {
    edgePill.className = "edge-pill";
    setStatusDot(edgeDot, "");
    edgeStatusLabel.textContent = "Offline · Local Edge";
  }

  feedState.textContent = state.running ? "Streaming" : "Offline";
  setStatusDot(feedDot, state.running ? "is-active" : "");

  telemetryState.textContent = state.running ? "Live" : "Standby";
  setStatusDot(
    telemetryDot,
    !state.running
      ? ""
      : state.status === "Drowsy" || state.status === "Error"
        ? "is-danger"
        : state.status === "Yawning" || state.status === "Distracted"
          ? "is-caution"
          : "is-active",
  );
}

function updateDashboard(state) {
  isMonitorRunning = Boolean(state.running);
  statusBadge.textContent = state.status;
  statusBadge.className = "status-badge";
  if (state.status === "Alert") statusBadge.classList.add("status-alert");
  else if (state.status === "Drowsy" || state.status === "Error") statusBadge.classList.add("status-warning");
  else if (state.status === "Yawning" || state.status === "Distracted") statusBadge.classList.add("status-caution");
  else statusBadge.classList.add("status-neutral");

  connectionNote.textContent = state.running ? "Camera monitoring is active" : "Monitoring is off";
  startButton.disabled = state.running;
  stopButton.disabled = !state.running;
  lowLightToggle.disabled = state.running;
  updateEdgeIndicators(state);

  if (state.awake_ack_required) {
    if (ackLatchStartedMs === null) {
      ackLatchStartedMs = Date.now();
    }
    awakeAckBanner.hidden = false;
  } else {
    ackLatchStartedMs = null;
    awakeAckBanner.hidden = true;
    ackElapsed.textContent = "0.0 s";
  }

  fields.ear.textContent = formatNumber(state.ear);
  fields.mar.textContent = formatNumber(state.mar);
  fields.yaw.textContent = formatNumber(state.yaw, 1, "°");
  fields.pitch.textContent = formatNumber(state.pitch, 1, "°");
  fields.fps.textContent = formatNumber(state.fps, 1);
  fields.videoFps.textContent = `${formatNumber(state.fps, 1)} FPS`;
  fields.ackDelay.textContent = state.ack_response_delay_seconds === null || state.ack_response_delay_seconds === undefined
    ? "—"
    : `${Number(state.ack_response_delay_seconds).toFixed(1)} s`;

  if (state.brightness === null || state.brightness === undefined) {
    fields.light.textContent = "—";
    fields.lightContainer.classList.remove("is-low-light");
    videoClaheTag.textContent = lowLightToggle.checked || state.low_light_enhancement ? "CLAHE Armed" : "CLAHE Standby";
  } else {
    const levelLabel = state.low_light ? "Low" : "Normal";
    const claheLabel = state.enhancement_applied
      ? " · CLAHE On"
      : state.low_light
        ? " · CLAHE Off"
        : "";
    fields.light.textContent = `${levelLabel} · ${formatNumber(state.brightness, 0)}/255${claheLabel}`;
    fields.lightContainer.classList.toggle("is-low-light", Boolean(state.low_light));
    videoClaheTag.textContent = state.enhancement_applied
      ? "CLAHE Active"
      : state.low_light_enhancement
        ? "CLAHE Armed"
        : "CLAHE Off";
  }

  fields.eyes.textContent = `${formatNumber(state.eye_closed_seconds, 1)} s`;
  fields.yawn.textContent = `${formatNumber(state.yawn_seconds, 1)} s`;
  fields.away.textContent = `${formatNumber(state.looking_away_seconds, 1)} s`;
  setCueProgress(fields.barEyes, state.eye_closed_seconds, CUE_GATES.eyes);
  setCueProgress(fields.barYawn, state.yawn_seconds, CUE_GATES.yawn);
  setCueProgress(fields.barAway, state.looking_away_seconds, CUE_GATES.away);

  audioToggle.checked = Boolean(state.audio_enabled);
  if (!lowLightPreferenceDirty) {
    lowLightToggle.checked = Boolean(state.low_light_enhancement);
  }

  const error = state.error || state.audio_error || state.event_log_error;
  errorMessage.textContent = error || "";
  errorMessage.hidden = !error;
  updateFatigue(state);
  updateLiveTimers();

  if (state.running && videoFeed.hidden) {
    videoFeed.src = `/video_feed?session=${Date.now()}`;
    videoFeed.hidden = false;
    videoPlaceholder.hidden = true;
  } else if (!state.running && !videoFeed.hidden) {
    videoFeed.src = "";
    videoFeed.hidden = true;
    videoPlaceholder.hidden = false;
  }
}

function updateFatigue(report) {
  const level = report.fatigue_level || "Normal";
  fatigueFields.level.textContent = level;
  fatigueFields.level.className = `fatigue-level fatigue-${level.toLowerCase()}`;
  fatigueFields.recommendation.textContent = report.rest_recommendation
    || "Continue taking regular breaks.";
  fatigueFields.drowsy.textContent = report.counts?.Drowsy || 0;
  fatigueFields.yawning.textContent = report.counts?.Yawning || 0;
  fatigueFields.slowAcks.textContent = report.counts?.slow_acknowledgements || 0;
}

async function requestJson(url, options = {}) {
  const response = await fetch(url, {
    ...options,
    headers: { "Content-Type": "application/json", ...options.headers },
  });
  const data = await response.json();
  if (!response.ok) throw new Error(data.error || `Request failed (${response.status}).`);
  return data;
}

startButton.addEventListener("click", async () => {
  startButton.disabled = true;
  sessionStartedMs = Date.now();
  sessionEndedMs = null;
  try {
    updateDashboard(await requestJson("/api/start", {
      method: "POST",
      body: JSON.stringify({
        audio_enabled: audioToggle.checked,
        low_light_enhancement: lowLightToggle.checked,
      }),
    }));
    await Promise.all([refreshStatus(), refreshReport()]);
  } catch (error) {
    showError(error);
  }
});

stopButton.addEventListener("click", async () => {
  stopButton.disabled = true;
  try {
    updateDashboard(await requestJson("/api/stop", { method: "POST", body: "{}" }));
    await refreshReport();
  } catch (error) {
    showError(error);
  }
});

audioToggle.addEventListener("change", async () => {
  try {
    updateDashboard(await requestJson("/api/audio", {
      method: "POST",
      body: JSON.stringify({ enabled: audioToggle.checked }),
    }));
  } catch (error) {
    showError(error);
  }
});

awakeAckButton.addEventListener("click", async () => {
  awakeAckButton.disabled = true;
  try {
    updateDashboard(await requestJson("/api/acknowledge", {
      method: "POST",
      body: "{}",
    }));
    await refreshReport();
  } catch (error) {
    showError(error);
  } finally {
    awakeAckButton.disabled = false;
  }
});

aboutButton.addEventListener("click", () => {
  aboutDialog.showModal();
});

aboutCloseButton.addEventListener("click", () => {
  aboutDialog.close();
});

aboutDialog.addEventListener("click", (event) => {
  if (event.target === aboutDialog) aboutDialog.close();
});

aboutDialog.addEventListener("close", () => {
  aboutButton.focus();
});

drawerToggle.addEventListener("click", () => {
  const expanded = drawerToggle.getAttribute("aria-expanded") === "true";
  const nextExpanded = !expanded;
  drawerToggle.setAttribute("aria-expanded", String(nextExpanded));
  drawerToggle.textContent = nextExpanded ? "Collapse" : "Expand";
  eventDrawerBody.hidden = !nextExpanded;
});

lowLightToggle.addEventListener("change", () => {
  lowLightPreferenceDirty = true;
});

function showError(error) {
  errorMessage.textContent = error.message || String(error);
  errorMessage.hidden = false;
  refreshStatus();
}

async function refreshStatus() {
  try {
    updateDashboard(await requestJson("/api/status"));
  } catch (error) {
    errorMessage.textContent = error.message || String(error);
    errorMessage.hidden = false;
  }
}

function formatEventLabel(eventType) {
  if (eventType === "awake_acknowledged") return "Awake Ack";
  return eventType;
}

function renderEvents(events) {
  const visibleEvents = events.filter((event) => (
    ["Drowsy", "Yawning", "Distracted", "awake_acknowledged"].includes(event.event_type)
  ));
  recentEvents.replaceChildren();
  if (visibleEvents.length === 0) {
    const empty = document.createElement("li");
    empty.className = "empty-events";
    empty.textContent = "No warning events recorded for this session yet.";
    recentEvents.append(empty);
    return;
  }

  for (const event of visibleEvents) {
    const row = document.createElement("li");
    row.className = "event-row";
    const date = new Date(event.timestamp);
    const timeLabel = Number.isNaN(date.getTime()) ? event.timestamp : date.toLocaleTimeString();
    const time = document.createElement("time");
    time.className = "tabular-num";
    time.dateTime = event.timestamp;
    time.textContent = timeLabel;
    const type = document.createElement("strong");
    type.className = `event-type event-${event.event_type.toLowerCase()}`;
    type.textContent = formatEventLabel(event.event_type);
    const duration = document.createElement("span");
    duration.className = "tabular-num";
    duration.textContent = `${formatNumber(event.duration_seconds, 1)} s`;
    const ratios = document.createElement("span");
    ratios.className = "tabular-num";
    ratios.textContent = `${formatNumber(event.ear)} / ${formatNumber(event.mar)}`;
    row.append(time, type, duration, ratios);
    recentEvents.append(row);
  }
}

async function refreshReport() {
  try {
    const [summaryResponse, eventsResponse] = await Promise.all([
      requestJson("/api/summary"),
      requestJson("/api/events?limit=30"),
    ]);
    const startedAt = summaryResponse.started_at ? Date.parse(summaryResponse.started_at) : NaN;
    const endedAt = summaryResponse.ended_at ? Date.parse(summaryResponse.ended_at) : NaN;
    sessionStartedMs = Number.isNaN(startedAt) ? null : startedAt;
    sessionEndedMs = Number.isNaN(endedAt) ? null : endedAt;
    updateLiveTimers();

    summaryTotal.textContent = summaryResponse.total_warnings;
    updateFatigue(summaryResponse);
    for (const [status, element] of Object.entries(countFields)) {
      element.textContent = summaryResponse.counts[status] || 0;
    }
    renderEvents(eventsResponse.events);
  } catch (error) {
    errorMessage.textContent = error.message || String(error);
    errorMessage.hidden = false;
  }
}

refreshStatus();
refreshReport();
window.setInterval(refreshStatus, 700);
window.setInterval(refreshReport, 3000);
window.setInterval(updateLiveTimers, 1000);
