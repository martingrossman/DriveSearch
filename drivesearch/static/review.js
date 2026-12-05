"use strict";
const $ = id => document.getElementById(id);
const pageSize = 24;
let options, items = [], offset = 0, total = 0, active = -1, version = 0;
let refreshOnClose = false;
let focusedTrack = null;
let selected = -1, saving = false, lastEdit = null;
const stateNames = {pending:"Pending", correct:"Correct", relabeled:"Relabeled", false_positive:"False positive"};
const clock = us => {
  const ms = Math.round(us / 1000);
  return Math.floor(ms / 60000) + ":" + String(Math.floor(ms / 1000) % 60).padStart(2, "0") + "." + String(ms % 1000).padStart(3, "0");
};
function el(tag, cls, value) {
  const node = document.createElement(tag);
  if (cls) node.className = cls;
  if (value !== undefined) node.textContent = value;
  return node;
}
async function request(path) {
  const response = await fetch(path, {cache:"no-store"});
  if (response.status === 409) {
    const data = await response.json();
    throw new Error(typeof data.detail === "string" ? data.detail : "Review data has changed. Reopen this view.");
  }
  if (!response.ok) throw new Error("Could not load review data (" + response.status + ").");
  return response.json();
}
function error(message) { $("error").textContent = message; $("error").hidden = !message; }
function isBoxQueue() {
  return ["yolo", "candidates"].includes($("model").value);
}
function updateLabels() {
  const model = $("model").value;
  const previous = $("label").value;
  const choices = {all: [], yolo: options.objects, candidates: ["car","truck"], siglip: Object.keys(options.prompts), tracks: options.track_labels || [], lamps: ["headlight", "taillight"]};
  $("label-filter").hidden = model === "all";
  $("track-source-filter").hidden = model !== "tracks";
  $("support-filter").hidden = model !== "candidates";
  $("track-focus").hidden = !focusedTrack || model !== "tracks";
  $("start-review").hidden = !options.classes || model === "tracks";
  if (focusedTrack) $("track-focus").firstElementChild.textContent = "Following track #" + focusedTrack.id;
  $("confidence-filter").hidden = model !== "yolo";
  $("status-filter").hidden = !isBoxQueue() || !options.classes;
  $("label-caption").textContent = model === "siglip" ? "Rank by prompt" : isBoxQueue() ? "Predicted class" : "Label";
  $("label").replaceChildren(new Option(model === "siglip" ? "All prompts" : "All labels", ""));
  for (const value of choices[model]) $("label").add(new Option(value, value));
  if (choices[model].includes(previous)) $("label").value = previous;
}
function summary(frame) {
  const counts = new Map();
  for (const box of frame.boxes) {
    if (box.status === "false_positive") continue;
    const name = box.corrected_label || box.label;
    counts.set(name, (counts.get(name) || 0) + 1);
  }
  const names = [...counts].map(([label,n]) => n > 1 ? label + " ×" + n : label);
  const model = $("model").value;
  if (model === "candidates") return frame.boxes.map(b => (b.corrected_label || b.label) + " · " + (b.support || "no supporting evidence")).join(" / ");
  if (model === "tracks") return (frame.tracks || []).map(trackName).join(" · ");
  if (model === "lamps") return frame.lights.map(lamp => lamp.kind + " pair").join(" · ");
  if (model === "siglip") {
    const score = frame.scores.find(s => s.label === $("label").value) || frame.scores[0];
    return score ? "SigLIP · " + score.label + " " + score.cosine.toFixed(3) : "";
  }
  if (model === "yolo") return names.join(" · ") || "All boxes marked false positive";
  const top = frame.scores[0]?.label;
  return (names.join(" · ") || "No YOLO boxes") + (top ? "  /  SigLIP: " + top : "");
}
function card(frame, index) {
  const button = el("button", "frame");
  button.type = "button";
  button.title = frame.path + " at " + clock(frame.timestamp_us);
  const thumb = el("div", "thumb");
  const image = el("img"); image.src = frame.thumbnail; image.alt = ""; image.loading = "lazy";
  thumb.append(image, el("time", "", clock(frame.timestamp_us)));
  const caption = el("div", "caption");
  caption.append(el("span","filename",frame.path), el("span","summary",summary(frame)));
  button.append(thumb, caption);
  button.addEventListener("click", () => openFrame(index));
  return button;
}
async function loadPage(nextOffset = 0, keepIfEmpty = false) {
  const ticket = ++version;
  const params = new URLSearchParams({model:$("model").value, offset:nextOffset, limit:pageSize});
  if ($("recording").value) params.set("video_id", $("recording").value);
  if ($("model").value !== "all" && $("label").value) params.set("label",$("label").value);
  if ($("model").value === "tracks") {
    params.set("track_source", $("track-source").value);
    if (focusedTrack) {
      params.set("track_id", focusedTrack.id);
      params.set("track_run", focusedTrack.run);
    }
  }
  if (isBoxQueue()) {
    if ($("model").value === "candidates") params.set("support", $("support").value);
    else params.set("confidence",$("confidence").value);
    params.set("status",$("status").value);
  }
  try {
    const data = await request("/api/review/frames?" + params);
    if (version !== ticket) return false;
    if (keepIfEmpty && !data.total) return false;
    if (nextOffset >= data.total && nextOffset > 0) return loadPage(Math.max(0, Math.floor((data.total-1)/pageSize)*pageSize));
    offset = nextOffset; total = data.total; items = data.items;
    $("grid").replaceChildren(...items.map(card));
    $("prev").disabled = offset === 0;
    $("next").disabled = offset + items.length >= total;
    $("range").textContent = total ? (offset+1) + "–" + (offset+items.length) + " of " + total.toLocaleString() + " frames" : "No frames match these filters.";
    error("");
    return true;
  } catch (e) { if (version === ticket) error(e.message); return false; }
}
function line(name, value, tag="div") {
  const entry = el(tag, "line");
  entry.append(el("span","",name),el("span","mono",value));
  return entry;
}
function inScope(box) {
  return !isBoxQueue() || ((!$("label").value || box.label === $("label").value)
    && ($("model").value === "candidates" || box.confidence >= Number($("confidence").value)));
}
function matchesReview(box) {
  return inScope(box) && (!isBoxQueue() || $("status").value === "any" || box.status === $("status").value);
}
function trackName(track) {
  return track.label + " #" + track.id + (track.estimated ? " · estimated" : " · detected");
}
function drawTracks(frame, overlay) {
  for (const track of frame.tracks || []) {
    const [x,y,r,b] = track.box;
    const rect = el("span", "track-rect" + (track.estimated ? " estimated" : ""));
    const caption = el("span", "track-caption", track.label + " #" + track.id + (track.estimated ? " · est." : ""));
    rect.append(caption);
    Object.assign(rect.style, {left:100*x+"%", top:100*y+"%", width:100*(r-x)+"%", height:100*(b-y)+"%"});
    overlay.append(rect);
    const entry = el("div", "line");
    entry.append(el("span", "", trackName(track)));
    if (!focusedTrack) {
      const follow = el("a", "track-link", "Follow track");
      follow.href = "/review?" + new URLSearchParams({view:"tracks",video:frame.video_id,track:track.id,run:track.run});
      entry.append(follow);
    }
    $("boxes").append(entry);
  }
}
function drawOverlay(frame) {
  const overlay = $("overlay");
  overlay.replaceChildren();
  $("boxes").replaceChildren();
  const tracking = $("model").value === "tracks";
  $("box-heading").textContent = tracking ? "Object tracks" : $("model").value === "candidates" ? "Weak vehicle candidates" : "YOLO-World v2";
  if (tracking) drawTracks(frame, overlay);
  for (const [i,box] of (tracking ? [] : frame.boxes).entries()) {
    const [x,y,r,b] = box.box;
    const rect = el("button","rect");
    rect.type = "button"; rect.tabIndex = -1;
    rect.dataset.status = box.status || "pending";
    rect.classList.toggle("selected", i === selected);
    rect.style.zIndex = String(2 + Math.round(1000 * (1-(r-x)*(b-y))));
    rect.title = (i+1) + ". " + (box.corrected_label || box.label);
    rect.dataset.caption = rect.title;
    rect.classList.toggle("at-top", y < .09);
    Object.assign(rect.style,{left:100*x+"%",top:100*y+"%",width:100*(r-x)+"%",height:100*(b-y)+"%"});
    overlay.append(rect);
    const label = box.corrected_label ? box.label + " → " + box.corrected_label : box.label;
    const entry = line((i+1) + ". " + label, Math.round(100*box.confidence) + "%", "button");
    entry.classList.add("box-line");
    entry.dataset.status = box.status || "pending";
    entry.setAttribute("aria-pressed", String(i === selected));
    if ("support" in box) entry.firstChild.append(el("small","box-state",box.support || "No supporting evidence"));
    if (box.status && box.status !== "pending") entry.firstChild.append(el("small","box-state",stateNames[box.status]));
    entry.title = "Select box " + (i+1) + " · original YOLO confidence";
    entry.onmouseenter = entry.onfocus = () => rect.classList.add("active");
    entry.onmouseleave = entry.onblur = () => rect.classList.remove("active");
    rect.onclick = entry.onclick = () => selectBox(i);
    $("boxes").append(entry);
  }
  if (!tracking && !frame.boxes.length) $("boxes").append(el("p","","No detected objects"));
  $("lights").replaceChildren();
  for (const lamp of frame.lights) {
    const [lx,ly,rx,ry] = lamp.points;
    for (const [x,y] of [[lx,ly],[rx,ry]]) {
      const point = el("span",lamp.kind === "taillight" ? "point tail" : "point");
      Object.assign(point.style,{left:100*x+"%",top:100*y+"%"});
      overlay.append(point);
    }
    $("lights").append(line(lamp.kind + " pair", "2 lamps"));
  }
  if (!frame.lights.length) $("lights").append(el("p","","No tracked pairs"));
}
function selectBox(i, notice="") {
  if (saving) return;
  const frame = items[active];
  if (!frame) return;
  selected = i;
  drawOverlay(frame);
  const box = frame.boxes[i];
  $("editor").hidden = $("model").value === "tracks" || !options.classes || (!box && !lastEdit);
  $("selected-name").textContent = box ? "Box " + (i+1) + " · " + (box.corrected_label || box.label) : "No detected boxes";
  $("selected-status").textContent = box ? stateNames[box.status] || "" : "";
  $("reset-box").hidden = !box || box.status === "pending";
  $("undo").disabled = !lastEdit;
  $("undo").title = lastEdit ? "Undo the last decision on sample " + (lastEdit.frame.ordinal+1) : "No edit to undo";
  $("decisions").hidden = !box;
  $("correct").disabled = box?.status === "correct";
  $("reject").disabled = box?.status === "false_positive";
  $("next-box").disabled = frame.boxes.length < 2;
  $("class-form").hidden = true;
  $("review-notice").textContent = notice;
}
function firstBox(frame) {
  const pending = frame.boxes.findIndex(b => matchesReview(b) && b.status === "pending");
  if (pending >= 0) return pending;
  const match = frame.boxes.findIndex(matchesReview);
  return match >= 0 ? match : frame.boxes.length ? 0 : -1;
}
function openFrame(i) {
  if (!items[i]) return;
  active = i;
  const frame = items[i], modal = $("detail");
  $("picture-title").textContent = frame.path;
  $("original").src = frame.picture;
  $("frame-info").textContent = clock(frame.timestamp_us) + " · Sample " + (frame.ordinal+1);
  $("raw").href = frame.picture;
  $("play").href = frame.video + "#t=" + frame.timestamp_us/1e6;
  selectBox(firstBox(frame));
  $("scores").replaceChildren();
  const more = el("details");
  more.append(el("summary","","All remaining prompts"));
  frame.scores.forEach((s,j) => {
    const entry = line(s.label,s.cosine.toFixed(3));
    entry.title = (options.prompts[s.label] || []).join(" / ");
    (j < 4 ? $("scores") : more).append(entry);
  });
  if (frame.scores.length > 4) $("scores").append(more);
  $("back-frame").disabled = offset+i === 0;
  $("forward-frame").disabled = offset+i+1 === total;
  if (!modal.open) modal.showModal();
  modal.scrollTop = 0;
}
function updateStats() {
  const count = options.recordings.reduce((n,r) => n+r.frame_count,0);
  const p = options.progress;
  const reviewed = options.classes ? " · " + options.reviewed.toLocaleString() + " reviewed" : "";
  $("stats").textContent = options.recordings.length + " recordings · " + count.toLocaleString() + " sampled frames · " +
    options.boxes.toLocaleString() + " YOLO boxes" + reviewed + (p.state === "running" ? " · Indexing " + p.done + "/" + p.total : "");
}
function sameBox(a,b) { return a.label === b.label && a.box.every((v,i) => v === b.box[i]); }
function startRelabel() {
  if (saving || selected < 0) return;
  const box = items[active].boxes[selected];
  $("class-form").hidden = false;
  $("new-class").value = box.corrected_label || "";
  $("new-class").focus();
  $("new-class").select();
}
function setBusy(value) {
  saving = value;
  $("editor").setAttribute("aria-busy", String(value));
  $("editor").inert = value;
  $("detail").querySelector(".step-tools").inert = value;
}
async function decide(status, correctedLabel=null, undo=false) {
  if (saving || !$("detail").open) return;
  const frame = undo ? lastEdit?.frame : items[active];
  const box = undo ? lastEdit?.box : frame?.boxes[selected];
  if (!box) return;
  const before = {status:box.status, corrected_label:box.corrected_label};
  const revision = undo ? lastEdit.revision : box.revision;
  const body = {label:box.label, box:box.box, revision, status, corrected_label:correctedLabel};
  setBusy(true);
  $("review-notice").textContent = "Saving…";
  try {
    const response = await fetch("/api/review/frames/" + frame.video_id + "/" + frame.shard + "/" + frame.ordinal + "/decision",
      {method:"PUT", headers:{"Content-Type":"application/json"}, body:JSON.stringify(body)});
    const data = await response.json();
    const visible = items.find(f => f.picture === frame.picture);
    const visibleBox = visible?.boxes.find(b => sameBox(b,box));
    if (!response.ok) {
      if (data.detail?.revision !== undefined) {
        Object.assign(box, data.detail);
        if (visibleBox) Object.assign(visibleBox, data.detail);
        lastEdit = null;
        refreshOnClose = true;
      }
      throw new Error(data.detail?.message || (typeof data.detail === "string" ? data.detail : "Could not save this decision."));
    }
    Object.assign(box, data);
    if (visibleBox) Object.assign(visibleBox,data);
    lastEdit = undo ? null : {frame, box, before, revision:data.revision};
    options.reviewed += Number(data.status !== "pending") - Number(before.status !== "pending");
    if (data.corrected_label && !options.classes.includes(data.corrected_label)) {
      options.classes.push(data.corrected_label);
      $("class-names").append(new Option(data.corrected_label, data.corrected_label));
    }
    updateStats();
    refreshOnClose = true;
    if (visible) {
      const index = items.indexOf(visible);
      $("grid").children[index]?.replaceWith(card(visible, index));
    }
    const notice = (undo ? "Undone" : "Saved") + " · Sample " + (frame.ordinal+1) + " · " + box.label +
      (data.status === "relabeled" ? " → " + data.corrected_label : " · " + stateNames[data.status]);
    let next = selected;
    if (!undo && status !== "pending") {
      const boxes = frame.boxes;
      const order = boxes.map((_,i) => (selected+i+1) % boxes.length);
      const pending = order.find(i => boxes[i].status === "pending" && matchesReview(boxes[i]));
      if (pending !== undefined) next = pending;
      else if (isBoxQueue() && $("status").value === "pending") {
        let nextFrame = items.findIndex((f,i) => i>active && f.boxes.some(matchesReview));
        if (nextFrame < 0) {
          if (!await loadPage(0,true)) {
            setBusy(false);
            selectBox(selected, notice + ($("error").hidden ? " · No pending boxes in this queue." : " · Queue could not refresh."));
            return;
          }
          nextFrame = 0;
        }
        setBusy(false);
        openFrame(nextFrame);
        $("review-notice").textContent = notice;
        return;
      }
    }
    setBusy(false);
    if (undo && visibleBox) {
      openFrame(items.indexOf(visible));
      next = visible.boxes.indexOf(visibleBox);
    }
    selectBox(next, notice);
  } catch (e) {
    setBusy(false);
    selectBox(selected, e.message || "Save failed. Try again.");
  }
}
async function step(direction) {
  if (saving) return;
  const pos = offset + active + direction;
  if (pos < 0 || pos >= total) return;
  if (pos < offset || pos >= offset + items.length) {
    // Reviewed frames can leave a filtered page while the dialog is open.
    const currentCount = isBoxQueue() ? items.filter(f => f.boxes.some(matchesReview)).length : items.length;
    const nextOffset = direction > 0 ? offset + currentCount : Math.max(0,offset-pageSize);
    if (!await loadPage(nextOffset) || !$("detail").open) return;
    openFrame(direction > 0 ? 0 : items.length-1);
    return;
  }
  openFrame(pos-offset);
}
async function updateAudit() {
  if (!$("audit").open) return;
  try {
    const report = await request("/api/review/report");
    $("audit-count").textContent = report.saved + " saved boxes · " + report.in_index +
      " in the current index · " + report.revisions + " saved revisions";
    const table = el("table");
    const header = table.createTHead().insertRow();
    for (const name of ["Predicted class", "Reviewed", "Correct", "Relabeled", "False positive"]) {
      header.append(el("th", "", name));
    }
    const body = table.createTBody();
    for (const item of report.classes) {
      const row = body.insertRow();
      for (const key of ["label", "reviewed", "correct", "relabeled", "false_positive"]) {
        row.insertCell().textContent = item[key];
      }
    }
    $("audit-classes").replaceChildren(...(report.classes.length ? [table] : []));
    $("audit-relabels").textContent = report.relabels.map(r => r.label + " → " + r.corrected_label + " ×" + r.count).join(" · ");
  } catch (e) {
    $("audit-count").textContent = e.message;
  }
}
$("audit").addEventListener("toggle", updateAudit);
$("detail").addEventListener("close", updateAudit);
async function refreshOptions() {
  const old = options;
  options = await request("/api/review/options");
  $("audit").hidden = !options.annotation_history;
  $("comparison-link").hidden = !options.comparison_available;
  $("scene-comparison-link").hidden = !options.scene_comparison_available;
  if (!old && options.annotation_history && location.hash === "#audit") $("audit").open = true;
  const field = $("recording"), previous = field.value;
  field.replaceChildren(new Option("All recordings",""));
  for (const r of options.recordings) field.add(new Option(r.path,String(r.id)));
  if ([...field.options].some(o => o.value === previous)) field.value = previous;
  updateLabels();
  const count = options.recordings.reduce((n,r) => n+r.frame_count,0);
  const progress = options.progress;
  updateStats();
  $("track-option").hidden = !options.track_labels;
  $("class-names").replaceChildren(...(options.classes || []).map(label => new Option(label, label)));
  if (!old) {
    const params = new URLSearchParams(location.search);
    const recording = options.recordings.find(r => String(r.id) === params.get("video"));
    const sample = Number(params.get("sample"));
    if (recording) field.value = String(recording.id);
    if (params.get("view") === "candidates") {
      $("model").value = "candidates";
      updateLabels();
      if (["car","truck"].includes(params.get("label"))) $("label").value = params.get("label");
      if (["supported","unsupported","all"].includes(params.get("support"))) $("support").value = params.get("support");
      $("status").value = "pending";
      await loadPage();
    } else if (params.get("view") === "tracks" && options.track_labels) {
      $("model").value = "tracks";
      if (params.has("track") && params.has("run")) focusedTrack = {id:params.get("track"),run:params.get("run")};
      updateLabels();
      if (options.track_labels.includes(params.get("label"))) $("label").value = params.get("label");
      if (["observed","estimated"].includes(params.get("source"))) $("track-source").value = params.get("source");
      if (await loadPage() && focusedTrack && items.length) openFrame(0);
    } else if (recording && Number.isSafeInteger(sample) && sample >= 1 && sample <= recording.frame_count) {
      if (await loadPage(Math.floor((sample-1)/pageSize)*pageSize)) {
        const pos = sample - 1 - offset;
        const frame = items[pos];
        if (params.has("coords")) {
          const coords = params.get("coords").split(",").map(Number);
          const box = frame?.boxes.findIndex(b => sameBox(b, {label:params.get("prediction"), box:coords}));
          if (frame?.shard === params.get("shard") && box >= 0) {
            openFrame(pos);
            selectBox(box);
          } else {
            error("This prediction has changed since the comparison. Open a current frame to review it.");
          }
        } else {
          openFrame(pos);
        }
      }
    } else if (options.classes && params.has("class")) {
      $("model").value = "yolo";
      updateLabels();
      const label = params.get("class");
      if (!options.objects.includes(label)) $("label").add(new Option(label,label));
      $("label").value = label;
      $("status").value = "pending";
      if (await loadPage() && items.length) openFrame(0);
    } else {
      await loadPage();
    }
  } else if (options.boxes !== old.boxes || (old.progress.state === "running" && $("model").value === "candidates") ||
             count !== old.recordings.reduce((n,r) => n+r.frame_count,0)) {
    if ($("detail").open) refreshOnClose = true;
    else await loadPage(offset);
  }
  if (progress.state === "failed") error("Indexing error: " + progress.errors.map(e => e.file + " — " + e.message).join(", "));
  if (progress.state === "running") setTimeout(() => refreshOptions().catch(e=>error(e.message)),5000);
}
$("filters").onsubmit = e => e.preventDefault();
$("start-review").onclick = async () => {
  if (!isBoxQueue()) $("model").value = "yolo";
  updateLabels();
  $("status").value = "pending";
  if (await loadPage(0) && items.length) openFrame(0);
};
$("correct").onclick = () => decide("correct");
$("reject").onclick = () => decide("false_positive");
$("relabel").onclick = startRelabel;
$("class-form").onsubmit = e => { e.preventDefault(); decide("relabeled", $("new-class").value.trim()); };
$("cancel-class").onclick = () => { $("class-form").hidden = true; $("relabel").focus(); };
$("reset-box").onclick = () => decide("pending");
$("undo").onclick = () => { if (lastEdit) decide(lastEdit.before.status, lastEdit.before.corrected_label, true); };
$("next-box").onclick = () => {
  const count = items[active]?.boxes.length;
  if (count) selectBox((selected+1)%count);
};
$("filters").onchange = e => {
  if (focusedTrack && e.target.id !== "track-source") {
    focusedTrack = null;
    $("track-focus").hidden = true;
  }
  if (e.target.id === "model") updateLabels();
  loadPage(0);
};
$("prev").onclick = () => loadPage(offset-pageSize);
$("next").onclick = () => loadPage(offset+pageSize);
$("close").onclick = () => $("detail").close();
$("back-frame").onclick = () => step(-1);
$("forward-frame").onclick = () => step(1);
document.addEventListener("keydown", e => {
  if (!$("detail").open) return;
  if (saving) { e.preventDefault(); return; }
  if (e.target.closest("input,select,textarea") || e.ctrlKey || e.metaKey || e.altKey || e.repeat) return;
  if (e.key === "ArrowLeft" || e.key === "ArrowRight") { e.preventDefault(); step(e.key === "ArrowLeft" ? -1 : 1); return; }
  if ($("editor").hidden) return;
  const id = {k:"correct", l:"relabel", x:"reject", j:"next-box", z:"undo"}[e.key.toLowerCase()];
  if (id && !$(id).disabled && !$(id).closest("[hidden]")) { e.preventDefault(); $(id).click(); }
});
$("detail").addEventListener("cancel", e => {
  if (saving || !$("class-form").hidden) {
    e.preventDefault();
    if (!saving) $("cancel-class").click();
  }
});
$("detail").addEventListener("close", async () => {
  if (refreshOnClose) {
    refreshOnClose = false;
    await loadPage(offset);
    await refreshOptions().catch(e => error(e.message));
  }
  $("grid").children[active]?.focus();
});
refreshOptions().catch(e => error(e.message));
