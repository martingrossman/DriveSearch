"use strict";

const $ = (id) => document.getElementById(id);
const number = new Intl.NumberFormat();
const player = $("player");
const boxCanvas = $("box-canvas");
const ctx = boxCanvas ? boxCanvas.getContext("2d") : null;
let selected = null;
let searchRequest = null;
let autoSearch = true;
let showBoxes = true;
let currentDrawnBoxes = [];
const emptyBoxes = [];
let boxWindow = null;
let displayedTime = 0;
let supportsHeadlights = false;

const LABEL_COLORS = {
  pedestrian: "#10b981",
  person: "#10b981",
  car: "#06b6d4",
  truck: "#f59e0b",
  bus: "#f97316",
  "traffic light": "#eab308",
  "stop sign": "#ef4444",
  motorcycle: "#ec4899",
  bicycle: "#d946ef",
  dog: "#a855f7",
  "traffic cone": "#f97316",
  "police car": "#3b82f6",
  ambulance: "#ef4444",
  "fire truck": "#dc2626",
};

function getColor(label) {
  return LABEL_COLORS[(label || "").toLowerCase()] || "#38bdf8";
}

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

function segmentRange(hit) {
  const subsecond = hit.end - hit.start < 1;
  return timecode(hit.start, subsecond) + "–" + timecode(hit.end, subsecond);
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

function getVideoActiveRect() {
  const container = player.getBoundingClientRect();
  const cW = Math.round(container.width) || player.clientWidth || 640;
  const cH = Math.round(container.height) || player.clientHeight || 360;
  const vW = player.videoWidth || 16;
  const vH = player.videoHeight || 9;
  const cRatio = cW / cH;
  const vRatio = vW / vH;
  let w = cW;
  let h = cH;
  let x = 0;
  let y = 0;
  if (cRatio > vRatio) {
    w = Math.round(cH * vRatio);
    x = Math.round((cW - w) / 2);
  } else if (cRatio < vRatio) {
    h = Math.round(cW / vRatio);
    y = Math.round((cH - h) / 2);
  }
  return { cW, cH, x, y, w, h };
}

function drawBoxes(boxes) {
  currentDrawnBoxes = boxes || [];
  if (!boxCanvas || !ctx) return;
  if (!showBoxes || !boxes || !boxes.length || player.hidden) {
    boxCanvas.hidden = true;
    ctx.clearRect(0, 0, boxCanvas.width, boxCanvas.height);
    return;
  }
  boxCanvas.hidden = false;

  requestAnimationFrame(() => {
    if (currentDrawnBoxes !== boxes || !showBoxes || player.hidden) return;
    const { cW, cH, x, y, w, h } = getVideoActiveRect();
    if (boxCanvas.width !== cW || boxCanvas.height !== cH) {
      boxCanvas.width = cW;
      boxCanvas.height = cH;
    } else {
      ctx.clearRect(0, 0, cW, cH);
    }

    for (const item of boxes) {
      if (item.points) {
        const [lx, ly, rx, ry] = item.points;
        const tail = item.kind === "taillight";
        ctx.strokeStyle = tail ? "#ff8086" : "#ffda80";
        ctx.lineWidth = 2;
        ctx.beginPath();
        ctx.moveTo(x + lx*w, y + ly*h);
        ctx.lineTo(x + rx*w, y + ry*h);
        ctx.stroke();
        for (const [px, py] of [[lx, ly], [rx, ry]]) {
          ctx.beginPath();
          ctx.arc(x + px*w, y + py*h, 4, 0, 2*Math.PI);
          ctx.stroke();
        }
        ctx.font = "bold 11px ui-monospace, monospace";
        ctx.fillStyle = ctx.strokeStyle;
        ctx.fillText(tail ? "Taillight pair" : "Headlight pair", x + lx*w, y + Math.min(ly, ry)*h - 7);
        continue;
      }
      const [x1, y1, x2, y2] = item.box;
      const bx = Math.round(x + x1 * w);
      const by = Math.round(y + y1 * h);
      const bw = Math.max(3, Math.round((x2 - x1) * w));
      const bh = Math.max(3, Math.round((y2 - y1) * h));
      const color = getColor(item.label);

      ctx.strokeStyle = color;
      ctx.lineWidth = 2.5;
      ctx.fillStyle = color + "26";
      ctx.strokeRect(bx, by, bw, bh);
      ctx.fillRect(bx, by, bw, bh);

      const text = `${item.label} ${Math.round(item.confidence * 100)}%`;
      ctx.font = "bold 11px ui-monospace, monospace";
      const textWidth = ctx.measureText(text).width;
      const tagH = 17;
      const tagY = Math.max(0, by - tagH);
      ctx.fillStyle = color;
      ctx.fillRect(bx, tagY, textWidth + 8, tagH);
      ctx.fillStyle = "#0c0f0d";
      ctx.fillText(text, bx + 4, tagY + 12);
    }
  });
}

function updatePlayerBoxes(time = player.currentTime) {
  if (!selected || !showBoxes || player.hidden) return;
  displayedTime = time;
  const windowNumber = Math.floor(time / 10);
  const prefix = `/media/${selected.video_id}/${selected.shard}`;
  const lightKind = selected.show_headlights ? selected.light_kind || "headlight" : "";
  const key = prefix + ":" + windowNumber + ":" + lightKind;
  if (boxWindow?.key !== key) {
    const pending = {key, samples: [], lights: []};
    boxWindow = pending;
    Promise.all([
      request(prefix + "/boxes?window=" + windowNumber),
      lightKind ? request(prefix + (selected.light_kind ? "/lights" : "/headlights") +
        "?window=" + windowNumber + "&kind=" + lightKind) : [],
    ]).then(([samples, lights]) => {
      if (boxWindow !== pending) return;
      pending.samples = samples;
      pending.lights = lights;
      updatePlayerBoxes(displayedTime);
    }).catch(() => {
      if (boxWindow === pending) boxWindow = null;
    });
    drawBoxes(emptyBoxes);
    return;
  }
  const stamp = Math.round(time * 1e6);
  const boxes = boxWindow.samples.find(s => s.start_us <= stamp && stamp < s.end_us)?.boxes || emptyBoxes;
  const lights = boxWindow.lights.filter(s => s.start_us <= stamp && stamp < s.end_us);
  const items = lights.length ? [...boxes, ...lights] : boxes;
  if (currentDrawnBoxes !== items) drawBoxes(items);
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
  $("video-segment").textContent = "Segment " + segmentRange(hit);
  showMessage("playback-message", "");
  player.poster = hit.thumbnail;
  if (player.dataset.video !== hit.video) {
    player.dataset.video = hit.video;
    player.src = hit.video + "#t=" + hit.time;
  }
  player.currentTime = hit.time;
  updatePlayerBoxes(hit.time);
  drawBoxes([...(hit.boxes || []), ...(hit.headlights || [])]);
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
  const defaults = data.weather_defaults;
  $("weather_minimum").placeholder = defaults ? String(defaults.minimum) : "Auto";
  $("weather_margin").placeholder = defaults ? String(defaults.margin) : "Auto";
  showMessage("ranking-note", data.ranking === "fallback"
    ? "Possible matches by direct text similarity. No frames passed the weather filter."
    : "");
  if (data.headlights_indexed === false) {
    showMessage("query-message", "To search tracked vehicle lights, open Manage index and index footage with Two passes for fog.");
  }
  $("results-count").textContent = data.frames
    ? data.results.length + " of " + (data.total_segments || 0) + " · " + data.search_ms.toFixed(1) + " ms scan"
    : "0 results";
  $("results-empty").hidden = Boolean(data.results.length);
  if (!data.results.length) {
    $("results-empty").textContent = data.frames ? "No segments matched this search." : "Index your videos to start searching.";
    $("empty-title").textContent = data.frames ? "No matching preview" : "No videos indexed yet";
    $("empty-note").textContent = data.frames
      ? "Open Search settings to adjust the thresholds or try direct text similarity."
      : "Add videos to the library to start searching.";
    $("now-playing").hidden = true;
    $("match-time").hidden = true;
    $("empty-screen").hidden = false;
    player.hidden = true;
    player.pause();
    drawBoxes([]);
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
    item.querySelector(".result-range").textContent = segmentRange(hit);
    item.querySelector(".result-score").textContent = hit.score.toFixed(3);
    item.querySelector(".result-score").title = "Cosine similarity";

    const boxesContainer = item.querySelector(".result-boxes");
    const sources = hit.encounter_id != null ? hit.encounter_sources :
      [...new Set((hit.headlights || []).map(pair => pair.kind || "headlight"))];
    for (const source of sources) {
      const chip = document.createElement("span");
      if (source === "car") {
        chip.className = "box-chip";
        chip.textContent = "YOLO car";
      } else {
        chip.className = "box-chip lamps " + source;
        chip.textContent = (hit.evidence === "likely_vehicle" ? "Likely vehicle · " : "") + source + " pair";
      }
      boxesContainer.append(chip);
    }
    if (boxesContainer && hit.boxes && hit.boxes.length) {
      const summary = {};
      for (const b of hit.boxes) {
        if (hit.encounter_id != null && b.label === "car") continue;
        if (!summary[b.label] || b.confidence > summary[b.label]) {
          summary[b.label] = b.confidence;
        }
      }
      for (const [lbl, conf] of Object.entries(summary)) {
        const chip = document.createElement("span");
        chip.className = "box-chip";
        chip.textContent = `${lbl} ${Math.round(conf * 100)}%`;
        chip.style.borderColor = getColor(lbl) + "88";
        chip.style.color = getColor(lbl);
        boxesContainer.append(chip);
      }
    }

    button.title = hit.filename;
    button.setAttribute("aria-label", "Play match " + (rank + 1) + ", " + filename + ", at " + timecode(hit.time, true));
    button.addEventListener("click", () => loadMatch(hit, button, true));
    list.append(item);
    if (rank === 0) loadMatch(hit, button, false);
  });
}

async function doSearch() {
  const query = $("query").value.trim();
  updateLikelyOption();
  if (!query || !$("search-form").reportValidity()) return;
  autoSearch = false;
  searchRequest?.abort();
  const controller = new AbortController();
  searchRequest = controller;
  showMessage("query-message", "");
  $("search-button").disabled = true;
  $("results-count").textContent = "Searching…";
  try {
    const params = new URLSearchParams({q: query, mode: $("search-mode").value});
    for (const id of ["minimum", "weather_minimum", "weather_margin"]) {
      const field = $(id);
      if (!field.disabled && field.value !== "") params.set(id, field.value);
    }
    if (!$("likely-option").hidden && $("include-likely").checked) params.set("include_likely", "true");
    const data = await request("/api/search?" + params, {signal: controller.signal});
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

function updateLikelyOption() {
  $("likely-option").hidden = !supportsHeadlights || !/\bcars?\b/i.test($("query").value);
}
$("query").addEventListener("input", updateLikelyOption);
$("include-likely").addEventListener("change", doSearch);

function updateWeatherFields() {
  for (const id of ["weather_minimum", "weather_margin"]) {
    $(id).disabled = $("search-mode").value === "direct";
  }
}
$("search-mode").addEventListener("change", updateWeatherFields);
$("query").addEventListener("input", () => {
  $("weather_minimum").placeholder = $("weather_margin").placeholder = "Auto";
});
$("reset-search").addEventListener("click", () => {
  $("search-mode").value = "auto";
  for (const id of ["minimum", "weather_minimum", "weather_margin"]) $(id).value = "";
  updateWeatherFields();
  doSearch();
});
updateWeatherFields();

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
    const {stats, progress, device, model, default_fps: fps, source_file: sourceFile, review_collection: review,
      supports_fog_detector: supportsFog, supports_headlights: headlights,
      supports_taillights: taillights} = await request("/api/status");
    supportsHeadlights = Boolean(headlights);
    $("headlight-example").hidden = !supportsHeadlights;
    $("taillight-example").hidden = !taillights;
    $("light-types").textContent = taillights ? "headlights and taillights" : "headlights";
    updateLikelyOption();
    $("review-link").hidden = !review;
    $("index-source").textContent = review ? "data/prq/" : sourceFile || "data/videos/";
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
      size(stats.proxy_bytes) + " playback copies · " + size(stats.video_bytes) + " source footage";
    if (!$("fps").dataset.initialized) {
      $("fps").value = progress.fps || fps;
      $("detector-mode").value = progress.detector_mode || (review ? "fog" : "single");
      $("fps").dataset.initialized = "yes";
    }
    renderProgress(progress);
    if (!supportsFog) {
      $("detector-mode").querySelector('[value="fog"]').disabled = true;
      if ($("detector-mode").value === "fog") $("index-button").disabled = true;
      $("index-details").textContent += " · Restart DriveSearch to use the updated indexer.";
    } else {
      $("detector-mode").disabled = progress.state === "running";
      if (progress.state === "running" && progress.detector_mode) $("detector-mode").value = progress.detector_mode;
    }
    if (!stats.frames && !selected) {
      $("empty-title").textContent = "No videos indexed yet";
      $("empty-note").textContent = sourceFile ? "Open Manage index to index the selected file." : "Add videos to the library to start searching.";
    }
    if (stats.frames && autoSearch) {
      $("query").value = sourceFile || review ? "road scene" : document.querySelector(".chip").textContent;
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
      body: JSON.stringify({fps: Number($("fps").value), detector_mode: $("detector-mode").value}),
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
$("toggle-boxes")?.addEventListener("click", () => {
  showBoxes = !showBoxes;
  const btn = $("toggle-boxes");
  btn.setAttribute("aria-pressed", String(showBoxes));
  btn.textContent = showBoxes ? "⛶ Boxes: ON" : "⛶ Boxes: OFF";
  if (!showBoxes) {
    drawBoxes([]);
  } else {
    updatePlayerBoxes();
  }
});

for (const event of ["seeked", "pause", "loadeddata"]) {
  player.addEventListener(event, () => updatePlayerBoxes());
}
if ("requestVideoFrameCallback" in player) {
  function onVideoFrame(now, frame) {
    updatePlayerBoxes(frame.mediaTime);
    player.requestVideoFrameCallback(onVideoFrame);
  }
  player.requestVideoFrameCallback(onVideoFrame);
} else {
  player.addEventListener("timeupdate", () => updatePlayerBoxes());
}
window.addEventListener("resize", () => {
  if (currentDrawnBoxes.length) drawBoxes(currentDrawnBoxes);
});
player.addEventListener("error", () => {
  showMessage("playback-message", "This video is unavailable. Refresh the index if the file changed.");
});

async function poll() {
  await refreshStatus();
  setTimeout(poll, 1800);
}
poll();
