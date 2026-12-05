"""Offline comparison of open-text rankings on the same unenhanced driving images."""
import base64
import os
import sqlite3
import tempfile
import time
from contextlib import closing
from html import escape
from io import BytesIO

import torch
from PIL import Image

from .config import DATA, INDEX, MODEL_DIR, VIDEOS
from .encoder import Encoder
from .media import frames, probe
from .search import cosine

CANDIDATE = "google/siglip2-base-patch16-naflex"
REVISION = "b53b807d3a2d5e2b3911292f2d69e5341cdc064c"
DIRECTORY = DATA / "experiments" / "naflex-model"
BLIP_MODEL = "Salesforce/blip-itm-base-coco"
BLIP_REVISION = "bed8ad38cb2d04a5a4bdf2d071b3c3c0a4aa724c"
BLIP_DIR = DATA / "experiments" / "blip-model"
REPORT = "scene-comparison.html"
QUERIES = ("sun", "a road lit by direct sunlight", "oncoming headlights glowing in fog",
           "vehicles driving through heavy rain and tire spray", "snow on the road or the roadside")


def samples(per_recording, development):
    """Select evenly spaced sample ordinals and share each original image across models."""
    for root in (INDEX / "prq-review", INDEX):
        path = root / "metadata.sqlite3"
        if not path.is_file():
            continue
        with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as db:
            db.execute("BEGIN")
            for video, name, size, fps in db.execute("SELECT id,path,frame_count,fps FROM videos ORDER BY path"):
                if not size:
                    continue
                count = min(size, per_recording)
                ordinals = {int((j+.5)*size/count) for j in range(count)}
                if root == INDEX:
                    source = VIDEOS / name
                    if not name.startswith("demo/") or not source.is_file():
                        continue
                    pictures = ((i,t,im) for i,(t,im) in enumerate(frames(source, probe(source), fps, max_video_side=4096))
                                if i in ordinals)
                else:
                    rows = db.execute("SELECT ordinal,timestamp_us,jpeg FROM review_images JOIN frames USING(video_id,ordinal) "
                                      "WHERE video_id=? AND ordinal IN (" + ",".join("?" for _ in ordinals) +
                                      ") ORDER BY ordinal", (video,*sorted(ordinals)))
                    pictures = ((i,t,Image.open(BytesIO(blob)).convert("RGB")) for i,t,blob in rows)
                for ordinal,stamp,image in pictures:
                    yield name, stamp, image, name in development
                    if ordinal == max(ordinals):
                        break


class BlipMatcher:
    def __init__(self, device, queries):
        from transformers import AutoProcessor, BlipForImageTextRetrieval

        self.processor = AutoProcessor.from_pretrained(BLIP_DIR, local_files_only=True, use_fast=False)
        self.model = BlipForImageTextRetrieval.from_pretrained(
            BLIP_DIR, local_files_only=True, weights_only=True,
            dtype=torch.float32 if device == "cpu" else torch.float16,
        ).eval().to(device)
        self.tokens = self.processor.tokenizer(list(queries), return_tensors="pt", padding=True,
                                               truncation=True, max_length=128).to(device)

    @torch.inference_mode()
    def scores(self, image):
        # Encode the picture once and let each text attend to its image patches.
        pixels = self.processor(images=image, return_tensors="pt").pixel_values.to(
            device=self.model.device, dtype=self.model.dtype)
        patches = self.model.vision_model(pixel_values=pixels).last_hidden_state
        patches = patches.expand(self.tokens.input_ids.shape[0], -1, -1)
        output = self.model.text_encoder(input_ids=self.tokens.input_ids, attention_mask=self.tokens.attention_mask,
                                         encoder_hidden_states=patches,
                                         encoder_attention_mask=torch.ones_like(patches[...,0], dtype=torch.long))
        logits = self.model.itm_head(output.last_hidden_state[:,0]).float()
        return (logits[:,1] - logits[:,0]).cpu().numpy()


def compare(device, queries, per_recording, development, download=False, judgments=None):
    if download:
        from huggingface_hub import snapshot_download
        snapshot_download(CANDIDATE, revision=REVISION, local_dir=DIRECTORY,
                          allow_patterns=["*.json", "tokenizer.model", "model.safetensors"])
        snapshot_download(BLIP_MODEL, revision=BLIP_REVISION, local_dir=BLIP_DIR,
                          allow_patterns=["*.json", "vocab.txt", "pytorch_model.bin"])
    if not (DIRECTORY / "model.safetensors").is_file() or not (BLIP_DIR / "pytorch_model.bin").is_file():
        raise ValueError("Fetch the experimental model weights once with compare-scenes --download.")
    models = [Encoder(device, MODEL_DIR), Encoder(device, DIRECTORY)]
    prompts = [model.text_batch(queries) for model in models]
    blip = BlipMatcher(models[0].device, queries)
    rows = []
    times = [0., 0., 0.]
    for name,stamp,image,dev in samples(per_recording, development):
        scores = []
        for j, model in enumerate(models):
            started = time.perf_counter()
            scores.append(cosine(model.images([image]), prompts[j])[0])
            times[j] += time.perf_counter() - started
        started = time.perf_counter()
        scores.append(blip.scores(image))
        times[2] += time.perf_counter() - started
        image.thumbnail((360,170))
        thumb = BytesIO()
        image.save(thumb, "JPEG", quality=78)
        rows.append((name,stamp,base64.b64encode(thumb.getvalue()).decode(),dev,scores))
    if not rows or len(development - {r[0] for r in rows}):
        raise ValueError("No matching indexed samples, or an unknown development recording.")
    evaluation = [r for r in rows if not r[3]]
    if not evaluation:
        raise ValueError("Select at least one evaluation recording.")
    if judgments is not None:
        for name,stamp,*_ in evaluation:
            values = judgments.get(name, {}).get(str(stamp))
            if not isinstance(values, dict) or any(type(values.get(q)) is not bool for q in queries):
                raise ValueError(f"Missing relevance decisions for {name} at {stamp}.")
    names = ("SigLIP 2 Base 224", "SigLIP 2 Base NaFlex", "BLIP ITM")
    html = ['<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'
            '<title>Scene search comparison</title><style>body{font:16px system-ui;max-width:1050px;margin:2rem auto;'
            'padding:0 1rem;color:#17231b} main{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,260px),1fr));gap:1rem}'
            'figure{margin:0 0 1rem}img{width:100%;height:100px;object-fit:contain;background:#17231b}figcaption{overflow-wrap:anywhere}'
            'h2{border-top:1px solid #bbb;padding-top:1rem}</style><h1>Scene search comparison</h1>',
            f'<p>{len(evaluation)} evaluation frames · {len(rows)-len(evaluation)} development frames excluded from ranks · '
            f'{escape(models[0].device)} · original images</p>'
            '<p>Both SigLIP models rank frames by cosine similarity. BLIP ranks by its binary matching logit difference. '
            'Compare ranks within each query. The score scales differ across models.</p>']
    if development:
        html.append('<details><summary>Excluded recordings</summary><ul>'+''.join(
            '<li>'+escape(name)+'</li>' for name in sorted(development))+'</ul></details>')
    for qi, query in enumerate(queries):
        html.append(f"<h2>{escape(query)}</h2>")
        if judgments is not None:
            available = sum(judgments[name][str(stamp)][query] for name,stamp,*_ in evaluation)
            html.append(f"<p>{available} frames marked relevant among {len(evaluation)} evaluation frames.</p>")
        html.append("<main>")
        for m, model_name in enumerate(names):
            ranked = sorted(evaluation, key=lambda r: -r[4][m][qi])[:10]
            metric = ""
            if judgments is not None:
                relevant = sum(judgments[name][str(stamp)][query] for name,stamp,*_ in ranked)
                metric = f" · {relevant}/{len(ranked)} relevant"
                print(query, model_name, metric, flush=True)
            html.append(f"<section><h3>{model_name}{metric}</h3>")
            for rank,(name,stamp,thumb,_,scores) in enumerate(ranked, 1):
                grade = ""
                if judgments is not None:
                    grade = " · relevant" if judgments[name][str(stamp)][query] else " · irrelevant"
                html.append(f'<figure><img alt="" src="data:image/jpeg;base64,{thumb}"><figcaption>{rank}. '
                            f'{escape(name)} · {stamp/1e6:.3f} s · {scores[m][qi]:.3f}{grade}</figcaption></figure>')
            html.append("</section>")
        html.append("</main>")
    html.append("<p>Mean image encoding and scoring time per frame, one frame per batch: " +
                ", ".join(f"{n} {1000*t/len(rows):.0f} ms" for n,t in zip(names,times)) + ".</p>")
    destination = DATA / "experiments" / REPORT
    with tempfile.NamedTemporaryFile(mode="w", dir=destination.parent, delete=False, encoding="utf-8") as file:
        file.write("".join(html))
    os.replace(file.name, destination)
    print(destination, flush=True)
