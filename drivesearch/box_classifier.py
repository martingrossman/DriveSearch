"""Experimental second opinion on the class of an existing road-object box."""
from __future__ import annotations

import numpy as np
import torch
from PIL import ImageOps

from .config import ROOT
from .search import cosine

PROMPTS = {
    "traffic cone": {
        "traffic cone": ("a cone shaped traffic cone with a wide flat base", "an orange and white conical road safety cone"),
        "traffic pole": ("a thin vertical roadside marker post with a reflector", "a tall straight traffic pole alongside a highway",
                         "a rectangular red and white road delineator post"),
        "vehicle lamp": ("a glowing vehicle headlight on a car", "a pair of red taillights on the rear of a car",
                         "a bright brake light on the back of a vehicle"),
    },
    "bus": {
        "bus": ("a passenger bus with a row of side windows", "the rear or front of a public transit bus",
                "a long distance passenger coach"),
        "truck": ("a freight truck with a box cargo trailer", "a semi truck carrying freight on the highway",
                  "the back of a box truck or delivery lorry"),
        "car": ("a passenger car seen from a dashcam", "a van or ordinary passenger automobile"),
    },
}
SCALES = (1.3, 2.2)
MIN_MARGIN = .005


def crop_window(size, box, scale):
    w, h = size
    x, y, r, b = box
    side = max(8, max((r-x)*w, (b-y)*h) * scale)
    # A truck spanning most of a panoramic image can be wider than the image height.
    cw, ch = min(w, side), min(h, side)
    left = max(0, min(w-cw, (x+r)*w/2-cw/2))
    top = max(0, min(h-ch, (y+b)*h/2-ch/2))
    return round(left), round(top), round(left+cw), round(top+ch)


def class_scores(scores, groups):
    columns = []
    start = 0
    for phrases in groups.values():
        end = start + len(phrases)
        columns.append(scores[:, start:end].mean(axis=1))
        start = end
    return np.column_stack(columns)


def consensus(label, siglip, clip):
    names = tuple(PROMPTS[label])
    winners = []
    margins = []
    for scores in (siglip, clip):
        ranked = np.argsort(scores)
        winners.append(names[ranked[-1]])
        margins.append(float(scores[ranked[-1]] - scores[ranked[-2]]))
    # Car can veto a bus-to-truck switch. Only the truck alternative is being tested.
    allowed = {"truck"} if label == "bus" else {"traffic pole", "vehicle lamp"}
    changed = winners[0] == winners[1] and winners[0] in allowed and min(margins) >= MIN_MARGIN
    return winners[0] if changed else label


class BoxClassifier:
    def __init__(self, encoder):
        import clip

        weights = ROOT / "weights" / "clip" / "ViT-B-32.pt"
        if not weights.is_file():
            raise FileNotFoundError(f"Local CLIP image weights are required at {weights}")
        self.encoder = encoder
        self.clip, self.preprocess = clip.load(str(weights), device=encoder.device, jit=False)
        self.clip.eval()
        self.tokens = clip.tokenize
        self.text = {}

    @torch.inference_mode()
    def classify(self, label, images, boxes):
        groups = PROMPTS[label]
        if label not in self.text:
            phrases = [p for prompts in groups.values() for p in prompts]
            tokens = self.tokens(phrases).to(self.encoder.device)
            self.text[label] = (self.encoder.text_batch(phrases), self.clip.encode_text(tokens).float().cpu().numpy())
        siglip_text, clip_text = self.text[label]
        siglip_views, clip_views = [], []
        for scale in SCALES:
            crops = [image.crop(crop_window(image.size, box, scale)) for image, box in zip(images, boxes, strict=True)]
            siglip_views.append(class_scores(cosine(self.encoder.images(crops), siglip_text), groups))
            # CLIP's center crop would cut the ends off vehicles near the image boundary.
            pixels = torch.stack([self.preprocess(ImageOps.pad(im, (224, 224), color=(123,117,104))) for im in crops])
            features = self.clip.encode_image(pixels.to(self.encoder.device)).float().cpu().numpy()
            clip_views.append(class_scores(cosine(features, clip_text), groups))
        return [consensus(label, s, c) for s, c in zip(np.mean(siglip_views, axis=0), np.mean(clip_views, axis=0), strict=True)]
