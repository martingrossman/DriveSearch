"""Compare a candidate box classifier against indexed predictions and saved human decisions."""
from __future__ import annotations

import base64
import os
import tempfile
from collections import defaultdict
from contextlib import closing
from datetime import datetime, timezone
from html import escape
from io import BytesIO
from itertools import batched, groupby
from urllib.parse import urlencode

from PIL import Image, ImageDraw

from .box_classifier import PROMPTS, BoxClassifier, crop_window
from .media import frames, probe
from .store import Store


def truth(row):
    if row["status"] == "pending":
        return None
    if row["status"] == "false_positive":
        return "(no object)"
    if row["status"] == "correct":
        return row["label"]
    # Lamp subtypes share one candidate output. Keep the original spelling in the report.
    name = row["corrected_label"]
    return "vehicle lamp" if name in {"headlight", "taillight", "car lights"} else name


def summarize(rows):
    counts = defaultdict(lambda: dict(reviewed=0, baseline=0, candidate=0, fixed=0, lost=0))
    for row in rows:
        expected = truth(row)
        if expected is None:
            continue
        group = counts[row["split"], row["label"]]
        before, after = row["label"] == expected, row["candidate"] == expected
        group["reviewed"] += 1
        group["baseline"] += before
        group["candidate"] += after
        group["fixed"] += after and not before
        group["lost"] += before and not after
    return counts


def thumbnail(image, box):
    left, top, right, bottom = crop_window(image.size, box, 2.2)
    crop = image.crop((left, top, right, bottom))
    crop.thumbnail((180, 118))
    sx, sy = crop.width/(right-left), crop.height/(bottom-top)
    x, y, r, b = box
    ImageDraw.Draw(crop).rectangle(((x*image.width-left)*sx, (y*image.height-top)*sy,
                                    (r*image.width-left)*sx, (b*image.height-top)*sy), outline="#d1ff91", width=1)
    stream = BytesIO()
    crop.save(stream, format="JPEG", quality=80)
    return base64.b64encode(stream.getvalue()).decode("ascii")


def prediction_frames(path, fps, predictions):
    """Match ordered box records to the same samples used by indexing."""
    with closing(frames(path, probe(path), fps)) as sampled:
        source = enumerate(sampled)
        for ordinal, records in groupby(predictions, key=lambda row: row["ordinal"]):
            for index, (stamp, image) in source:
                if index == ordinal:
                    break
            else:
                raise ValueError(f"{path.name} no longer contains indexed sample {ordinal}. Reindex it first.")
            for record in records:
                if stamp != record["timestamp_us"]:
                    raise ValueError(f"Indexed timestamp changed for {path.name} at sample {ordinal}. Reindex it first.")
                yield record, image


def evaluate(store, db, classifier, development, include_pending):
    videos = {row["id"]: row for row in db.execute("SELECT * FROM videos")}
    missing = development - {row["path"] for row in videos.values()}
    if missing:
        raise ValueError(f"Unknown development recording(s): {', '.join(sorted(missing))}")

    rows = []
    query = """SELECT video_id, ordinal, shard, path, timestamp_us, label, confidence,
                      x1, y1, x2, y2, status, corrected_label
               FROM review_predictions
               WHERE label=? AND (? OR status!='pending')
               ORDER BY video_id, ordinal, x1, y1"""
    for label in PROMPTS:
        predictions = db.execute(query, (label, include_pending))
        for video_id, records in groupby(predictions, key=lambda row: row["video_id"]):
            video = videos[video_id]
            path = store.source(video)
            if path is None:
                raise FileNotFoundError(f"Indexed source is missing or changed: {video['path']}. Reindex it first.")
            with closing(prediction_frames(path, video["fps"], records)) as samples:
                for batch in batched(samples, 8):
                    batch_records, images = zip(*batch)
                    boxes = [tuple(record[k] for k in ("x1", "y1", "x2", "y2")) for record in batch_records]
                    candidates = classifier.classify(label, images, boxes)
                    for record, candidate, image, box in zip(batch_records, candidates, images, boxes, strict=True):
                        row = {k: record[k] for k in ("path", "timestamp_us", "label", "confidence",
                                                      "status", "corrected_label")}
                        if not development:
                            row["split"] = "Reviewed"
                        elif row["path"] in development:
                            row["split"] = "Development"
                        else:
                            row["split"] = "Other recordings"
                        params = {"video": record["video_id"], "sample": record["ordinal"] + 1,
                                  "shard": record["shard"], "prediction": label, "coords": ",".join(map(str, box))}
                        row.update(candidate=candidate, thumbnail=thumbnail(image, box),
                                   review_url="/review?" + urlencode(params))
                        rows.append(row)
    return rows


def write_report(destination, rows, counts, device, development):
    def cells(values):
        return "".join(f"<td>{escape(str(value))}</td>" for value in values)

    sections = []
    for pending, changed in ((False, True), (False, False), (True, True), (True, False)):
        group = [r for r in rows if (r["status"] == "pending") == pending and (r["label"] != r["candidate"]) == changed]
        if not group:
            continue
        heading = ("Pending" if pending else "Reviewed") + (" · changed class" if changed else " · same class")
        parts = []
        for r in group:
            timestamp = r["timestamp_us"] / 1e6
            answer = r["corrected_label"] or truth(r) or "Pending"
            parts.append('<tr><td><img loading="lazy" alt="Camera crop with original detection box" src="data:image/jpeg;base64,'
                         + r["thumbnail"] + '"></td>' + cells((r["path"], f"{timestamp:.3f} s", r["label"], r["candidate"], answer))
                         + f'<td><a href="{escape(r["review_url"])}">Review box</a></td></tr>')
        sections.append(f'<details {"open" if changed and not pending else ""}><summary>{heading} ({len(group)})</summary>'
                        '<div><table><tr><th>Original crop</th><th>Recording</th><th>Time</th><th>Current</th><th>Candidate</th>'
                        '<th>Human review</th><th></th></tr>' + "".join(parts) + "</table></div></details>")
    totals = "".join("<tr>" + cells((split, label, *(m[k] for k in ("reviewed","baseline","candidate","fixed","lost")))) + "</tr>"
                     for (split, label), m in sorted(counts.items()))
    split_note = ("Development recordings: " + escape(", ".join(sorted(development))) + ".") if development else ""
    html = f"""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Detector comparison · DriveSearch</title><style>
:root{{color-scheme:dark}}*{{box-sizing:border-box}}body{{margin:32px auto;padding:0 20px;max-width:1160px;background:#141a17;
color:#edf3ee;font:16px/1.5 system-ui,sans-serif}}h1{{line-height:1.15}}p{{max-width:80ch;color:#bacabd}}details,section{{margin:24px 0}}
details>div,section{{overflow-x:auto}}summary{{cursor:pointer;color:#cee7ab;font-weight:600}}table{{border-collapse:collapse;width:100%}}
td,th{{text-align:left;padding:8px;border-bottom:1px solid #34463a;font-size:14px}}th{{white-space:nowrap}}td{{overflow-wrap:anywhere}}
img{{display:block;max-width:none}}small{{color:#aec1b3}}a{{color:#cee7ab}}</style><main><h1>Detector comparison</h1>
<p>YOLO-World’s indexed boxes with a second class check from SigLIP 2 and CLIP ViT-B/32.
A class changes when both models favor the same alternative across two crop sizes.</p>
<small>{datetime.now(timezone.utc):%Y-%m-%d %H:%M UTC} · {escape(device)} · {len(rows)} boxes · {len(set(r['path'] for r in rows))} recordings</small>
<h2>Agreement with box reviews</h2><p>Current and candidate count predictions that agree with the reviewer.
Headlights, taillights and “car lights” count as vehicle lamps. Pending boxes are excluded. Objects without a predicted box require separate recall evaluation.</p>
<section><table><tr><th>Set</th><th>Original class</th><th>Reviewed</th><th>Current</th><th>Candidate</th><th>Fixed</th><th>Lost</th></tr>{totals}</table></section>
<p>{split_note}</p>{''.join(sections)}</main></html>"""
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=destination.parent, delete=False) as file:
        temporary = file.name
    try:
        with open(temporary, "w", encoding="utf-8") as file:
            file.write(html)
        os.replace(temporary, destination)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def compare(device, development, include_pending):
    from .encoder import Encoder

    store = Store()
    encoder = Encoder(device)
    classifier = BoxClassifier(encoder)
    with store.connect() as db:
        db.execute("BEGIN")
        rows = evaluate(store, db, classifier, development, include_pending)
    counts = summarize(rows)
    destination = store.comparison_report
    write_report(destination, rows, counts, encoder.device, development)
    for (split, label), m in sorted(counts.items()):
        print(f"{split} | {label} | {m['baseline']} → {m['candidate']} of {m['reviewed']} | {m['fixed']} fixed, {m['lost']} lost")
    print(f"{len(rows)} boxes compared on {encoder.device}. Report: {destination}")
