"""Find persistent pairs of bright lamps in road footage. Coordinates mark lamp centers."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from functools import lru_cache
import math

import cv2
import numpy as np

from .media import frames

TRACK_FPS = 10
PERIOD_US = 1_000_000 // TRACK_FPS


@dataclass
class Lamp:
    x: float
    y: float
    width: int
    area: int
    color: np.ndarray | None


def lamp_pairs(bright, rgb=None):
    height, width = bright.shape
    _, _, stats, centers = cv2.connectedComponentsWithStats(bright, connectivity=8)
    lamps = []
    for (x, y, w, h, area), (cx, cy) in zip(stats[1:], centers[1:]):
        if not (2 <= area <= 1600 and w <= 70 and h <= 60
                and .26 * height <= cy <= .85 * height and .04 * width <= cx <= .96 * width):
            continue
        color = None
        if rgb is not None:
            halo = rgb[max(0, y-h):y+2*h, max(0, x-w):x+2*w]
            color = halo.mean(axis=(0, 1))
            color /= 1 + color.sum()
        lamps.append(Lamp(cx, cy, w, area, color))
    lamps.sort(key=lambda lamp: lamp.x)
    candidates = []
    for i, left in enumerate(lamps):
        for j in range(i + 1, len(lamps)):
            right = lamps[j]
            gap = right.x - left.x
            if gap > 120:
                break
            lamp_width = max(left.width, right.width)
            dy = abs(left.y - right.y)
            if (gap < 4 or not 1.15 * lamp_width <= gap <= 8 * lamp_width or dy > max(2, .16 * gap)
                    or min(left.area, right.area) < .25 * max(left.area, right.area)):
                continue
            color_distance = np.linalg.norm(left.color - right.color) if rgb is not None else 0
            if color_distance <= .105:
                cost = (4 * color_distance + .18 * abs(math.log(left.area / right.area))
                        + dy / gap + .04 * gap / (left.width + right.width))
                candidates.append((cost, i, j))
    used = set()
    pairs = []
    for _, i, j in sorted(candidates):
        if i not in used and j not in used:
            used.update((i, j))
            a, b = lamps[i], lamps[j]
            pairs.append(np.array([a.x, a.y, b.x, b.y]))
    return pairs


@lru_cache(maxsize=35)
def contrast_masks(radius):
    y, x = np.ogrid[-radius:radius+1, -radius:radius+1]
    distance = x*x + y*y
    return distance <= max(2, radius*.13)**2, (distance >= (radius*.67)**2) & (distance <= radius**2)


def locally_bright(pair, gray):
    radius = int(np.clip(round((pair[2] - pair[0]) * .65), 8, 42))
    center, ring = contrast_masks(radius)
    for x, y in pair.reshape(2, 2):
        cx, cy = round(x), round(y)
        patch = gray[cy-radius:cy+radius+1, cx-radius:cx+radius+1]
        if patch.shape != ring.shape or np.percentile(patch[center], 80) - np.percentile(patch[ring], 75) < 45:
            return False
    return True


def consistent_motion(pair, history):
    current = pair
    for previous in reversed(history):
        if not previous:
            return False
        nearest = min(previous, key=lambda other: np.linalg.norm(other - current))
        span = current[2] - current[0]
        travel = np.linalg.norm((current - nearest).reshape(2, 2), axis=1)
        if travel.max() > max(4, min(32, .7 * span)) or not .72 <= span / (nearest[2] - nearest[0]) <= 1.4:
            return False
        current = nearest
    motion = (pair - current).reshape(2, 2)
    return np.linalg.norm(motion[0] - motion[1]) <= 3 + .5 * np.linalg.norm(motion.mean(axis=0))


def tracked_pairs(path, media):
    """Yield short display intervals, bounded by the next real capture time."""
    histories = {kind: deque(maxlen=3) for kind in ("headlight", "taillight")}
    last_stamp = None
    pending = []
    for stamp, image in frames(path, media, TRACK_FPS, max_video_side=1024):
        if last_stamp is not None:
            for pair in pending:
                yield (last_stamp, min(stamp, last_stamp + PERIOD_US), *pair)
            if stamp - last_stamp > 1.75 * PERIOD_US:
                for history in histories.values():
                    history.clear()
        scale = 1024 / max(image.size)
        width, height = (max(1, round(side * scale)) for side in image.size)
        rgb = cv2.resize(np.asarray(image), (width, height), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        red = rgb[:, :, 0].astype(np.int16)
        other = np.maximum(rgb[:, :, 1], rgb[:, :, 2]).astype(np.int16)
        red_mask = (red > 65) & (red - other > 24) & (red > 1.2 * other)
        dimensions = np.array([width, height, width, height])
        pending = []
        for kind, pairs in (("headlight", lamp_pairs((gray >= 220).astype(np.uint8), rgb)),
                            ("taillight", lamp_pairs(red_mask.astype(np.uint8)))):
            history = histories[kind]
            for pair in pairs:
                if len(history) == 3 and consistent_motion(pair, history):
                    if kind == "taillight" or locally_bright(pair, gray):
                        pending.append((*tuple((pair / dimensions).round(6)), kind))
            history.append(pairs)
        last_stamp = stamp
    if pending:
        end = min(last_stamp + PERIOD_US, round(media.duration * 1_000_000))
        if end > last_stamp:
            for pair in pending:
                yield (last_stamp, end, *pair)
