"use strict";

const $ = (id) => document.getElementById(id);
const number = new Intl.NumberFormat();
const player = $("player");
let selected = null;
let searchRequest = null;
let autoSearch = true;

function timecode(seconds, detailed = false) {
  const ms = Math.max(0, Math.round(seconds * 1000));
  const hours = Math.floor(ms / 3600000);
  const minutes = Math.floor(ms / 60000) % 60;
  const whole = Math.floor(ms / 1000) % 60;
  const pad = (value) => String(value).padStart(2, "0");
  const fraction = detailed ? "." + String(ms % 1000).padStart(3, "0").replace(/0{1,2}$/, "") : "";
  return (hours ? hours + ":" : "") + pad(minutes) + ":" + pad(whole) + fraction;
}

function size(bytes) {
  if (bytes < 1024) return bytes + " B";
  if (bytes < 1048576) return (bytes / 1024).toFixed(1) + " KiB";
  if (bytes < 1073741824) return (bytes / 1048576).toFixed(1) + " MiB";
  return (bytes / 1073741824).toFixed(1) + " GiB";
}

function title(filename) {
  return filename.split("/").pop().replace(/\.[^.]+$/, "").replace(/^\d{2}-/, "").replace(/[-_]/g, " ");
}

function showMessage(id, message) {
  const node = $(id);
  node.textContent = message;
  node.hidden = !message;
}

async function request(path, options) {
  const response = await fetch(path, {cache: "no-store", ...options});
  if (!response.ok) {
    const data = await response.json().catch(() => ({}));
    throw new Error(typeof data.detail === "string" ? data.detail : "Request failed (" + response.status + ").");
  }
  return response.json();
}

function loadMatch(hit, button, play) {
  selected = hit;
  document.querySelectorAll(".result[aria-current]").forEach((item) => item.removeAttribute("aria-current"));
  button.setAttribute("aria-current", "true");
  player.hidden = false;
  $("empty-screen").hidden = true;
  $("now-playing").hidden = false;
  $("match-time").hidden = false;
  $("match-time").textContent = timecode(hit.time, true);
  $("video-title").textContent = title(hit.filename);
  $("video-title").title = hit.filename;
  $("video-segment").textContent = "Segment " + timecode(hit.start) + "–" + timecode(hit.end);
  showMessage("playback-message", "");
  player.poster = hit.thumbnail;
  if (player.dataset.video !== hit.video) {
    player.dataset.video = hit.video;
    player.src = hit.video + "#t=" + hit.time;
  }
  player.currentTime = hit.time;
  if (play) {
    player.play().catch((error) => {
      if (error.name !== "AbortError" && error.name !== "NotAllowedError") {
        showMessage("playback-message", "Playback is unavailable. Try refreshing the search.");
      }
    });
  } else {
    player.pause();
  }
}

function renderResults(data) {
  const list = $("results");
  list.replaceChildren();
  $("results-count").textContent = data.frames
    ? data.results.length + " of " + (data.total_segments || 0) + " · " + data.search_ms.toFixed(1) + " ms scan"
    : "0 results";
  $("results-empty").hidden = Boolean(data.results.length);
  if (!data.results.length) {
    $("results-empty").textContent = data.frames ? "No segments matched this search." : "Index your videos to start searching.";
    $("empty-title").textContent = data.frames ? "No matching preview" : "No videos indexed yet";
    $("empty-note").textContent = data.frames
      ? "Try a different search phrase."
      : "Add videos to the library to start searching.";
    $("now-playing").hidden = true;
    $("match-time").hidden = true;
    $("empty-screen").hidden = false;
    player.hidden = true;
    player.pause();
    selected = null;
    return;
  }
  data.results.forEach((hit, rank) => {
    const item = $("result-template").content.cloneNode(true);
    const button = item.querySelector("button");
    const filename = title(hit.filename);
    item.querySelector("img").src = hit.thumbnail;
    item.querySelector(".stamp").textContent = timecode(hit.time);
    item.querySelector(".result-name").textContent = filename;
    item.querySelector(".result-range").textContent = timecode(hit.start) + "–" + timecode(hit.end);
    item.querySelector(".result-score").textContent = hit.score.toFixed(3);
    item.querySelector(".result-score").title = "Cosine similarity";
    button.title = hit.filename;
    button.setAttribute("aria-label", "Play match " + (rank + 1) + ", " + filename + ", at " + timecode(hit.time, true));
    button.addEventListener("click", () => loadMatch(hit, button, true));
    list.append(item);
    if (rank === 0) loadMatch(hit, button, false);
  });
}

async function doSearch() {
  const query = $("query").value.trim();
  if (!query) return;
  autoSearch = false;
  searchRequest?.abort();
  const controller = new AbortController();
  searchRequest = controller;
  showMessage("query-message", "");
  $("search-button").disabled = true;
  $("results-count").textContent = "Searching…";
  try {
    const data = await request("/api/search?" + new URLSearchParams({q: query}), {signal: controller.signal});
    if (searchRequest === controller) renderResults(data);
  } catch (error) {
    if (error.name !== "AbortError") {
      $("results-count").textContent = "—";
      showMessage("query-message", error.message);
    }
  } finally {
    if (searchRequest === controller) $("search-button").disabled = false;
  }
}

function renderProgress(progress) {
  const active = progress.state === "running";
  const visible = ["running", "failed", "interrupted"].includes(progress.state);
  $("index-button").disabled = active;
  $("progress-panel").hidden = !visible;
  $("progress-bar").hidden = !active;
  if (progress.total) $("progress-bar").value = (progress.done + (progress.file_fraction || 0)) / progress.total;
  else $("progress-bar").removeAttribute("value");
  if (active) {
    const counts = progress.total ? " · " + progress.done + "/" + progress.total + " videos" : "";
    const file = progress.file ? " · " + title(progress.file) : "";
    $("progress-label").textContent = progress.stage + counts + file;
  } else {
    $("progress-label").textContent = progress.state === "interrupted"
      ? "Indexing stopped. Run it again to resume."
      : "Some files could not be indexed.";
  }
  const errors = $("index-errors");
  errors.replaceChildren();
  for (const error of progress.errors || []) {
    const li = document.createElement("li");
    li.textContent = (error.file ? error.file + " — " : "") + error.message;
    errors.append(li);
  }
  errors.hidden = !errors.childElementCount;
}

async function refreshStatus() {
  try {
    const {stats, progress, device, model, default_fps: fps} = await request("/api/status");
    $("runtime").dataset.ready = "yes";
    $("runtime-text").textContent = "Local · " + device.toUpperCase();
    $("runtime").title = model;
    $("stat-videos").textContent = number.format(stats.videos);
    $("stat-frames").textContent = number.format(stats.frames);
    $("stat-duration").textContent = timecode(stats.duration);
    $("stat-storage").textContent = size(stats.vector_bytes + stats.sqlite_bytes);
    $("index-details").textContent =
      stats.indexed_fps.map((rate) => rate + " FPS").join(", ") +
      (stats.indexed_fps.length ? " · " : "") + size(stats.thumbnail_bytes) + " thumbnails · " +
      size(stats.proxy_bytes) + " playback copies · " + size(stats.video_bytes) + " source videos";
    if (!$("fps").dataset.initialized) {
      $("fps").value = progress.fps || fps;
      $("fps").dataset.initialized = "yes";
    }
    renderProgress(progress);
    if (!stats.frames && !selected) {
      $("empty-title").textContent = "No videos indexed yet";
      $("empty-note").textContent = "Add videos to the library to start searching.";
    }
    if (stats.frames && autoSearch) {
      $("query").value = document.querySelector(".chip").textContent;
      doSearch();
    }
  } catch {
    $("runtime").dataset.ready = "no";
    $("runtime-text").textContent = "Local server unavailable";
  }
}

$("search-form").addEventListener("submit", (event) => {
  event.preventDefault();
  doSearch();
});
document.querySelectorAll(".chip").forEach((button) => {
  button.addEventListener("click", () => {
    $("query").value = button.textContent;
    doSearch();
  });
});
$("library-toggle").addEventListener("click", () => {
  const open = $("library-settings").hidden;
  $("library-settings").hidden = !open;
  $("library-toggle").setAttribute("aria-expanded", String(open));
});
$("index-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  $("index-button").disabled = true;
  try {
    await request("/api/index", {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify({fps: Number($("fps").value)}),
    });
    renderProgress({state: "running", stage: "Starting indexing"});
  } catch (error) {
    $("progress-panel").hidden = false;
    $("progress-bar").hidden = true;
    $("progress-label").textContent = error.message;
    $("index-button").disabled = false;
  }
});
$("replay").addEventListener("click", () => {
  if (selected) {
    player.currentTime = selected.time;
    player.play().catch(() => {});
  }
});
player.addEventListener("error", () => {
  showMessage("playback-message", "This video is unavailable. Refresh the index if the file changed.");
});

async function poll() {
  await refreshStatus();
  setTimeout(poll, 1800);
}
poll();
