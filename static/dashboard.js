const statusBadge = document.querySelector("#status-badge");
const connectionNote = document.querySelector("#connection-note");
const feedState = document.querySelector("#feed-state");
const videoFeed = document.querySelector("#video-feed");
const videoPlaceholder = document.querySelector("#video-placeholder");
const errorMessage = document.querySelector("#error-message");
const startButton = document.querySelector("#start-button");
const stopButton = document.querySelector("#stop-button");
const audioToggle = document.querySelector("#audio-toggle");
const lowLightToggle = document.querySelector("#low-light-toggle");
const awakeAckBanner = document.querySelector("#awake-ack-banner");
const awakeAckButton = document.querySelector("#awake-ack-button");
const aboutButton = document.querySelector("#about-button");
const aboutDialog = document.querySelector("#about-dialog");
const aboutCloseButton = document.querySelector("#about-close");
let lowLightPreferenceDirty = false;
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
  eyes: document.querySelector("#duration-eyes"),
  yawn: document.querySelector("#duration-yawn"),
  away: document.querySelector("#duration-away"),
};

function formatNumber(value, digits = 2, suffix = "") {
  return value === null || value === undefined ? "—" : `${Number(value).toFixed(digits)}${suffix}`;
}

function updateDashboard(state) {
  statusBadge.textContent = state.status;
  statusBadge.className = "status-badge";
  if (state.status === "Alert") statusBadge.classList.add("status-alert");
  else if (state.status === "Drowsy" || state.status === "Error") statusBadge.classList.add("status-warning");
  else if (state.status === "Yawning" || state.status === "Distracted") statusBadge.classList.add("status-caution");
  else statusBadge.classList.add("status-neutral");

  connectionNote.textContent = state.running ? "Camera monitoring is active" : "Monitoring is off";
  feedState.textContent = state.running ? "STREAMING" : "OFFLINE";
  startButton.disabled = state.running;
  stopButton.disabled = !state.running;
  lowLightToggle.disabled = state.running;
  awakeAckBanner.hidden = !state.awake_ack_required;
  fields.ear.textContent = formatNumber(state.ear);
  fields.mar.textContent = formatNumber(state.mar);
  fields.yaw.textContent = formatNumber(state.yaw, 1);
  fields.pitch.textContent = formatNumber(state.pitch, 1);
  fields.fps.textContent = `${formatNumber(state.fps, 1)} `;
  fields.videoFps.textContent = `${formatNumber(state.fps, 1)} FPS`;
  fields.light.textContent = state.brightness === null
    ? "—"
    : `${state.low_light ? "Low" : "Normal"} · ${formatNumber(state.brightness, 0)}/255${state.enhancement_applied ? " · CLAHE" : ""}`;
  fields.eyes.textContent = `${formatNumber(state.eye_closed_seconds, 1)} s`;
  fields.yawn.textContent = `${formatNumber(state.yawn_seconds, 1)} s`;
  fields.away.textContent = `${formatNumber(state.looking_away_seconds, 1)} s`;
  audioToggle.checked = Boolean(state.audio_enabled);
  if (!lowLightPreferenceDirty) {
    lowLightToggle.checked = Boolean(state.low_light_enhancement);
  }

  const error = state.error || state.audio_error || state.event_log_error;
  errorMessage.textContent = error || "";
  errorMessage.hidden = !error;
  updateFatigue(state);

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
  try {
    updateDashboard(await requestJson("/api/start", {
      method: "POST",
      body: JSON.stringify({
        audio_enabled: audioToggle.checked,
        low_light_enhancement: lowLightToggle.checked,
      }),
    }));
    await refreshStatus();
  } catch (error) {
    showError(error);
  }
});

stopButton.addEventListener("click", async () => {
  stopButton.disabled = true;
  try {
    updateDashboard(await requestJson("/api/stop", { method: "POST", body: "{}" }));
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

function renderEvents(events) {
  const warnings = events.filter((event) => ["Drowsy", "Yawning", "Distracted"].includes(event.event_type));
  recentEvents.replaceChildren();
  if (warnings.length === 0) {
    const empty = document.createElement("li");
    empty.className = "empty-events";
    empty.textContent = "No warning events recorded for this session yet.";
    recentEvents.append(empty);
    return;
  }

  for (const event of warnings) {
    const row = document.createElement("li");
    row.className = "event-row";
    const date = new Date(event.timestamp);
    const timeLabel = Number.isNaN(date.getTime()) ? event.timestamp : date.toLocaleTimeString();
    const time = document.createElement("time");
    time.dateTime = event.timestamp;
    time.textContent = timeLabel;
    const type = document.createElement("strong");
    type.className = `event-type event-${event.event_type.toLowerCase()}`;
    type.textContent = event.event_type;
    const duration = document.createElement("span");
    duration.textContent = `${formatNumber(event.duration_seconds, 1)} s`;
    const ratios = document.createElement("span");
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
