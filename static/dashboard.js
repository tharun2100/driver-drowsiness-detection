const statusBadge = document.querySelector("#status-badge");
const connectionNote = document.querySelector("#connection-note");
const feedState = document.querySelector("#feed-state");
const videoFeed = document.querySelector("#video-feed");
const videoPlaceholder = document.querySelector("#video-placeholder");
const errorMessage = document.querySelector("#error-message");
const startButton = document.querySelector("#start-button");
const stopButton = document.querySelector("#stop-button");
const audioToggle = document.querySelector("#audio-toggle");

const fields = {
  ear: document.querySelector("#metric-ear"),
  mar: document.querySelector("#metric-mar"),
  yaw: document.querySelector("#metric-yaw"),
  pitch: document.querySelector("#metric-pitch"),
  fps: document.querySelector("#metric-fps"),
  videoFps: document.querySelector("#video-fps"),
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
  fields.ear.textContent = formatNumber(state.ear);
  fields.mar.textContent = formatNumber(state.mar);
  fields.yaw.textContent = formatNumber(state.yaw, 1);
  fields.pitch.textContent = formatNumber(state.pitch, 1);
  fields.fps.textContent = `${formatNumber(state.fps, 1)} `;
  fields.videoFps.textContent = `${formatNumber(state.fps, 1)} FPS`;
  fields.eyes.textContent = `${formatNumber(state.eye_closed_seconds, 1)} s`;
  fields.yawn.textContent = `${formatNumber(state.yawn_seconds, 1)} s`;
  fields.away.textContent = `${formatNumber(state.looking_away_seconds, 1)} s`;
  audioToggle.checked = Boolean(state.audio_enabled);

  const error = state.error || state.audio_error;
  errorMessage.textContent = error || "";
  errorMessage.hidden = !error;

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
      body: JSON.stringify({ audio_enabled: audioToggle.checked }),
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

refreshStatus();
window.setInterval(refreshStatus, 700);
