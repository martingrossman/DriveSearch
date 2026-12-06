"""Associate car boxes and lamp pairs across nearby samples in one recording."""
from dataclasses import dataclass
from itertools import groupby

BODY = 1
HEAD = 2
TAIL = 4
KINDS = {"car": BODY, "headlight": HEAD, "taillight": TAIL}


@dataclass
class Observation:
    box: tuple | None = None
    lamps: tuple | None = None
    light_kind: int = 0

    @property
    def evidence(self):
        return (BODY if self.box else 0) | self.light_kind


def overlap(a, b):
    x, y, r, s = a
    l, t, u, v = b
    intersection = max(0, min(r, u) - max(x, l)) * max(0, min(s, v) - max(y, t))
    area = (r - x) * (s - y) + (u - l) * (v - t) - intersection
    return intersection / area if area > 0 else 0.


def lamp_box_cost(pair, box):
    lx, ly, rx, ry = pair
    x1, y1, x2, y2 = box
    width, height = x2-x1, y2-y1
    if width <= 0 or height <= 0:
        return None
    span = (rx-lx) / width
    dx = abs((lx+rx-x1-x2) / (2*width))
    y = ((ly+ry)/2-y1) / height
    if .16 <= span <= 1.15 and dx <= .40 and -.05 <= y <= 1.05:
        return .25 + dx + .4*abs(y-.62) + .25*abs(span-.6)
    return None


def cost(a, b):
    candidates = []
    if a.box and b.box:
        iou = overlap(a.box, b.box)
        if iou >= .18:
            candidates.append(1-iou)
    if a.lamps and b.lamps:
        if a.light_kind != b.light_kind:
            return None
        lx, ly, rx, ry = a.lamps
        x1, y1, x2, y2 = b.lamps
        span, prev = rx-lx, x2-x1
        if prev > 0 and .60 <= span/prev <= 1.67:
            width = max(span,prev)
            dx = abs(lx+rx-x1-x2)/2
            dy = abs(ly+ry-y1-y2)/2
            if dx <= max(.004, width*.6) and dy <= max(.012, width):
                candidates.append(dx/width + .25*dy/width + .2*abs(span/prev-1))
    for lamps, box in ((a.lamps,b.box), (b.lamps,a.box)):
        if lamps and box:
            cross = lamp_box_cost(lamps,box)
            if cross is not None:
                candidates.append(cross)
    return min(candidates, default=None)


def associations(first, second, compare):
    """Lowest cost first, using each observation at most once."""
    candidates = []
    for i, a in enumerate(first):
        for j, b in enumerate(second):
            distance = compare(a,b)
            if distance is not None:
                candidates.append((distance,i,j))
    used_first, used_second = set(), set()
    for _, i, j in sorted(candidates):
        if i not in used_first and j not in used_second:
            used_first.add(i)
            used_second.add(j)
            yield i,j


def observations(rows):
    boxes, lamps = [], []
    for _, _, kind, *coords in rows:
        if kind == "car":
            boxes.append(Observation(box=tuple(coords)))
        else:
            lamps.append(Observation(lamps=tuple(coords), light_kind=KINDS[kind]))
    assigned = set()
    for i, j in associations(boxes, lamps, lambda b,l: lamp_box_cost(l.lamps,b.box)):
        boxes[i].lamps, boxes[i].light_kind = lamps[j].lamps, lamps[j].light_kind
        assigned.add(j)
    return boxes + [lamp for j,lamp in enumerate(lamps) if j not in assigned]


def encounter_frames(rows, fps):
    active = {}
    next_id = 1
    max_gap = min(1_500_000, max(310_000, 1_500_000 / fps))
    for (ordinal, stamp), items in groupby(rows, key=lambda row: (row[0], row[1])):
        current = observations(items)
        active = {i: state for i,state in active.items() if stamp-state[0] <= max_gap}
        ids = list(active)

        def track_cost(state, observation):
            last, previous = state
            distance = cost(previous, observation)
            if distance is not None:
                return distance + .1 * (stamp-last)/max_gap

        linked = {j: ids[i] for i,j in associations(list(active.values()), current, track_cost)}
        for j, observation in enumerate(current):
            track = linked.get(j)
            if track is None:
                track = next_id
                next_id += 1
            active[track] = (stamp,observation)
            yield track, ordinal, observation.evidence
