"""Verify fog-review boxes against other views of the original camera JPEG."""
from __future__ import annotations

from bisect import bisect_left
from collections import defaultdict
from io import BytesIO

from PIL import Image, ImageOps

from .encounters import lamp_box_cost
from .search import cosine

VERSION = 3
VEHICLES = {"car", "truck", "bus", "motorcycle", "ambulance", "police car", "fire truck"}
VERIFY = {"pedestrian", "traffic light", "stop sign"}
PROMPTS = {
    "pedestrian": ("a pedestrian standing or walking by the road", "a person seen through a dashcam",
                   "a road worker standing outside wearing high visibility clothing"),
    "traffic light": ("a traffic light with signal lamps controlling traffic", "a traffic signal at a road intersection"),
    "stop sign": ("a red octagonal traffic sign with the word STOP", "a stop sign at an intersection"),
    "post": ("a roadside delineator post with a reflector", "a striped roadside marker or bollard", "a pole beside a road",
             "an orange traffic cone at a roadworks site"),
    "road sign": ("a rectangular parking or direction sign", "a round traffic sign with a speed limit number",
                 "a round red road sign", "a triangular road warning or yield sign",
                 "a blue parking sign with a white letter P", "a triangular warning sign with a black cross",
                 "a rectangular orange detour sign with a directional arrow"),
    "reflection": ("a bright reflection on the wet road surface", "glare and reflections in heavy rain"),
    "vehicle window": ("a driver seen through a vehicle windshield", "the side window or windshield of a vehicle"),
    "vehicle lamp": ("a red rear light on a motor vehicle", "a car or truck seen from behind with taillights"),
}

VEHICLE_PROMPTS = ("a car on the road", "a truck on the road", "an oncoming vehicle with its headlights on",
                   "the rear of a vehicle with its tail lights illuminated")
ROAD_PROMPTS = ("an empty stretch of road without vehicles", "an open rural road lined with trees",
               "a bare wet road surface", "empty pavement and roadside vegetation", "a road reflection or a patch of glare")

CONE_PROMPTS = {
    "traffic cone": ("an orange traffic cone with a wide base standing on the road",
                     "a red and white conical traffic cone with reflective bands", "a cone marking roadworks"),
    "vehicle lamp": ("a red rear light on a motor vehicle", "an illuminated car headlight or brake light"),
    "reflection": ("a streak of light reflected on wet pavement", "glare and reflections on a rainy road"),
    "roadside post": ("a narrow white roadside delineator post with reflectors",
                      "a tall rectangular roadworks bollard with diagonal red and white stripes"),
    "vehicle": ("the rear of a truck or car on the road",),
    "road sign": ("a road sign at the roadside",),
}


def crop_margin(scores, prompts, label):
    groups = {}
    start = 0
    for group, descriptions in prompts.items():
        stop = start + len(descriptions)
        groups[group] = float(scores[start:stop].max())
        start = stop
    target = groups.pop(label)
    rival = max(groups, key=groups.get)
    return target - groups[rival], rival


def overlap(a, b):
    x, y, r, s = a
    l, t, u, v = b
    intersection = max(0, min(r, u) - max(x, l)) * max(0, min(s, v) - max(y, t))
    area = (r - x) * (s - y) + (u - l) * (v - t) - intersection
    return intersection / area if area > 0 else 0.


def project(detection, region, size, mirrored=False):
    """Project normalized crop coordinates back into the original image."""
    x, y, r, b = region
    w, h = size
    l, t, u, v = detection["box"]
    if mirrored:
        l, u = 1 - u, 1 - l
    return dict(detection, box=[round((x+l*(r-x))/w, 4), round((y+t*(b-y))/h, 4),
                                round((x+u*(r-x))/w, 4), round((y+v*(b-y))/h, 4)])


def object_region(size, box, scale):
    w, h = size
    l, t, r, b = box
    side = max(1, min(w, h, round(scale * max((r-l)*w, (b-t)*h))))
    x = max(0, min(w-side, round((l+r)*w/2-side/2)))
    y = max(0, min(h-side, round((t+b)*h/2-side/2)))
    return x, y, x + side, y + side


def additional_vehicles(original, first, second):
    additions = []
    occupied = [item["box"] for item in original if item["label"] in VEHICLES]
    for a in first:
        if a["label"] not in VEHICLES:
            continue
        matches = [b for b in second if b["label"] == a["label"] and overlap(a["box"], b["box"]) >= .5]
        if not matches:
            continue
        best = max([a, *matches], key=lambda hit: hit["confidence"])
        if best["confidence"] >= .2 and all(overlap(best["box"], box) < .45 for box in occupied):
            additions.append(best)
            occupied.append(best["box"])
    return additions


class RoadVerifier:
    def __init__(self, encoder, detector):
        self.encoder = encoder
        self.detector = detector
        self.text = None
        self.vehicle_text = None
        self.cone_text = None

    def _vehicles(self, images, originals):
        self.detector._load()
        whole = [(0, 0, im.width, im.height) for im in images]
        bands = [(0, min(im.height-1, round(.15*im.height)), im.width, max(1, round(.86*im.height))) for im in images]
        def predictions(regions, size):
            views = [ImageOps.mirror(im.crop(region)) for im, region in zip(images, regions, strict=True)]
            hits = self.detector._predict(views, size, .15)
            return [[project(box, region, im.size, mirrored=True) for box in boxes]
                    for boxes, region, im in zip(hits, regions, images, strict=True)]
        first = predictions(whole, 416)
        second = predictions(bands, 640)
        proposals = [(i, box) for i, (base, a, b) in enumerate(zip(originals, first, second, strict=True))
                     for box in additional_vehicles(base, a, b)]
        additions = [[] for _ in images]
        if proposals and self.vehicle_text is None:
            self.vehicle_text = self.encoder.text_batch(VEHICLE_PROMPTS + ROAD_PROMPTS)
        for start in range(0, len(proposals), 8):
            batch = proposals[start:start+8]
            crops = [images[i].crop(object_region(images[i].size, box["box"], 1.45)) for i, box in batch]
            similarities = cosine(self.encoder.images(crops), self.vehicle_text)
            for (i, box), scores in zip(batch, similarities, strict=True):
                split = len(VEHICLE_PROMPTS)
                margin = float(scores[:split].max() - scores[split:].max())
                if margin > 0:
                    additions[i].append((box, "vehicle in two views", "road background", margin))
        return additions

    def _check_objects(self, candidates):
        if self.text is None:
            self.text = self.encoder.text_batch([p for prompts in PROMPTS.values() for p in prompts])
        crops = [im.crop(object_region(im.size, item["box"], 1.45)) for im, item in candidates]
        scores = cosine(self.encoder.images(crops), self.text)
        decisions = []
        uncertain = []
        for i, ((im, item), row) in enumerate(zip(candidates, scores, strict=True)):
            margin, rival = crop_margin(row, PROMPTS, item["label"])
            if abs(margin) < .015:
                uncertain.append((i, object_region(im.size, item["box"], 3.0)))
            decision = "crop supports label" if margin >= .015 else "competing crop label"
            decisions.append((decision, rival, margin))
        if uncertain:
            views = [candidates[i][0].crop(region) for i, region in uncertain]
            results = self.detector._predict(views, 416, .20)
            for (i, region), hits in zip(uncertain, results, strict=True):
                im, item = candidates[i]
                confirmed = any(hit["label"] == item["label"] and
                                overlap(item["box"], project(hit, region, im.size)["box"]) >= .35 for hit in hits)
                _, rival, margin = decisions[i]
                decisions[i] = ("context confirms label" if confirmed else "unconfirmed crop", rival, margin)
        return decisions

    def _check_cones(self, candidates):
        if self.cone_text is None:
            self.cone_text = self.encoder.text_batch([p for prompts in CONE_PROMPTS.values() for p in prompts])
        by_view = []
        for scale in (1.45, 2.6):
            crops = [im.crop(object_region(im.size, item["box"], scale)) for im, item in candidates]
            scores = cosine(self.encoder.images(crops), self.cone_text)
            by_view.append([crop_margin(row, CONE_PROMPTS, "traffic cone") for row in scores])
        decisions = []
        for views in zip(*by_view, strict=True):
            # Keep the more favorable view: dark cones can need the surrounding road for context.
            margin, rival = max(views, key=lambda view: view[0])
            if margin <= -.015:
                decision = "competing crop label"
            elif margin >= .015:
                decision = "crop supports label"
            else:
                decision = "ambiguous cone retained"
            decisions.append((decision, rival, margin))
        return decisions

    def batch(self, images, originals):
        """One audit record per base box or new vehicle, including rejected candidates."""
        additions = self._vehicles(images, originals)
        rows = [[] for _ in images]
        candidates = defaultdict(list)
        for i, (im, base, extra) in enumerate(zip(images, originals, additions, strict=True)):
            for item in base:
                if item["label"] == "traffic cone" or item["label"] in VERIFY:
                    check = self._check_cones if item["label"] == "traffic cone" else self._check_objects
                    candidates[check].append((i, len(rows[i]), im, item))
                rows[i].append((item, "original", None, None))
            rows[i].extend(extra)
        for check, entries in candidates.items():
            for start in range(0, len(entries), 8):
                group = entries[start:start+8]
                decisions = check([(im, item) for _, _, im, item in group])
                for (i, j, _, item), decision in zip(group, decisions, strict=True):
                    rows[i][j] = (item, *decision)
        return rows


REJECTED = {"competing crop label", "unconfirmed crop", "tracked vehicle lamp"}


def collect_evidence(results, ordinals, evidence):
    for ordinal, boxes in zip(ordinals, results, strict=True):
        for hit, decision, rival, margin in boxes:
            values = (ordinal, hit["label"], hit["confidence"], *hit["box"])
            evidence.append((*values, decision, rival, margin))


def contains(box, x, y):
    return box[0] <= x <= box[2] and box[1] <= y <= box[3]


def matches_vehicle_lamp(cone, pair, vehicles):
    lx, ly, rx, ry = pair
    if contains(cone, lx, ly) == contains(cone, rx, ry):
        return False
    return any(contains(body, lx, ly) and contains(body, rx, ry)
               and cone[2] - cone[0] < .5 * (body[2] - body[0])
               and lamp_box_cost(pair, body) is not None for body in vehicles)


def finalize_boxes(evidence, timestamps, taillights):
    """Reconcile active tracked lamps before publishing the audit and the accepted boxes."""
    vehicles = defaultdict(list)
    lamps = defaultdict(list)
    for row in evidence:
        if row[1] in VEHICLES and row[7] not in REJECTED:
            vehicles[row[0]].append(row[3:7])
    for start, end, *points in taillights:
        for ordinal in range(bisect_left(timestamps, start), bisect_left(timestamps, end)):
            lamps[ordinal].append(points)
    accepted = []
    for i, row in enumerate(evidence):
        ordinal, label = row[:2]
        decision, rival, margin = row[7:]
        if (label == "traffic cone" and rival in {"vehicle lamp", "reflection"} and margin <= 0
                and any(matches_vehicle_lamp(row[3:7], pair, vehicles[ordinal]) for pair in lamps[ordinal])):
            decision = "tracked vehicle lamp"
            evidence[i] = (*row[:7], decision, rival, margin)
        if decision not in REJECTED:
            accepted.append(row[:7])
    return accepted


def save_verification(db, video, shard, evidence):
    db.execute("DELETE FROM review_box_evidence WHERE video_id=?", (video,))
    db.executemany("INSERT INTO review_box_evidence VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                   ((video, *item) for item in evidence))
    db.execute("INSERT OR REPLACE INTO review_verification VALUES (?,?,?)", (video, shard, VERSION))


def verify_recording(store, row, verifier, batch_size, update):
    """Publish a complete recording transactionally, retaining pre-verification boxes."""
    video, shard = row["id"], row["shard"]
    with store.connect() as db:
        previous = db.execute("SELECT version FROM review_verification WHERE video_id=? AND shard=?",
                              (video, shard)).fetchone()
        if previous and previous[0] == VERSION:
            return False
        query = ("SELECT ordinal,label,confidence,x1,y1,x2,y2 FROM detections WHERE video_id=?" if not previous else
                 "SELECT ordinal,label,confidence,x1,y1,x2,y2 FROM review_box_evidence "
                 "WHERE video_id=? AND decision!='vehicle in two views'")
        original = defaultdict(list)
        for ordinal, label, conf, *box in db.execute(query, (video,)):
            original[ordinal].append({"label": label, "confidence": conf, "box": box})
        timestamps = store.timestamps(video, db)
        taillights = db.execute("SELECT start_us,end_us,lx,ly,rx,ry FROM taillight_pairs WHERE shard=?",
                                (shard,)).fetchall()

    evidence = []
    count = row["frame_count"]
    batch_size = min(8, batch_size)
    for start in range(0, count, batch_size):
        with store.connect() as db:
            pictures = db.execute("SELECT ordinal,jpeg FROM review_images WHERE video_id=? AND ordinal>=? AND ordinal<? "
                                  "ORDER BY ordinal", (video, start, min(count, start+batch_size))).fetchall()
        ordinals = list(range(start, min(count, start+batch_size)))
        if [p[0] for p in pictures] != ordinals:
            raise ValueError("Missing original review JPEG for detection verification.")
        images = [Image.open(BytesIO(p[1])).convert("RGB") for p in pictures]
        results = verifier.batch(images, [original[i] for i in ordinals])
        collect_evidence(results, ordinals, evidence)
        update(ordinals[-1]+1, count)
    accepted = finalize_boxes(evidence, timestamps, taillights)
    with store.lock("assets"), store.connect() as db:
        db.execute("BEGIN IMMEDIATE")
        if not db.execute("SELECT 1 FROM videos WHERE id=? AND shard=?", (video, shard)).fetchone() or not store.source(row):
            raise RuntimeError("The camera recording changed during verification.")
        db.execute("DELETE FROM detections WHERE video_id=?", (video,))
        db.executemany("INSERT INTO detections VALUES (?,?,?,?,?,?,?,?)", ((video, *item) for item in accepted))
        store.rebuild_encounters(db, video, shard)
        save_verification(db, video, shard, evidence)
    return True
