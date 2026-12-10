# DriveSearch Algorithms & Architecture Reference

DriveSearch is an offline semantic search engine for driving footage. It samples video containers and JPEG camera Parquets, encodes the whole scene with SigLIP 2, and detects road objects with YOLO-World v2. Search uses the recorded pixels, the query text, and model evidence derived from the pixels. Filenames identify recordings, and manual decisions belong to the review workflow.

For a walkthrough from indexing to playback, see [How Search Works](HOW_SEARCH_WORKS.md).

## Contents

- [Runtime and media sources](#runtime-and-media-sources)
- [Indexing and sampling](#indexing-and-sampling)
- [Object and vehicle evidence](#object-and-vehicle-evidence)
- [Storage and publication](#storage-and-publication)
- [Query parsing and scoring](#query-parsing-and-scoring)
- [Results and playback](#results-and-playback)
- [Detection review and experiments](#detection-review-and-experiments)
- [Verification and storage estimates](#verification-and-storage-estimates)

## Runtime and media sources

`./setup.sh` on macOS and Linux and `.\setup.ps1` on Windows provision the local runtime, run tests, and prepare model weights and demo footage for indexing. `./start.sh` and `.\start.ps1` serve the browser app with Uvicorn on IPv4 loopback. The default address is `http://127.0.0.1:8765/`. Set `DRIVESEARCH_PORT` for a different port. Set `DRIVESEARCH_DEVICE` or use the CLI `--device` option to choose a device. `auto` uses MPS when available, then CUDA, then CPU for the scene encoder. Inference uses local weights after setup. [Bash launcher](start.sh) · [PowerShell launcher](start.ps1) · [Encoder](drivesearch/encoder.py)

`DRIVESEARCH_DATA` overrides the default `data/` directory. The paths below are relative to that data root unless stated otherwise.

| Source selection | Media read | Index root |
| --- | --- | --- |
| Default or `source --videos` | `videos/` recursively, including conventional videos and camera Parquets in the same folder | `index/` |
| `source FILE` | One file inside the data root | `index/sources/<SHA-256 of relative path>/` |
| Existing `source.json` with `{"collection":"prq"}` | The `prq/` directory, when it exists | `index/` |

The directory scan skips hidden paths and symlinked files. The supported extensions are `.mp4`, `.m4v`, `.mov`, `.webm`, `.mkv`, `.avi`, `.ogv`, `.ogg`, `.mts`, `.m2ts`, `.mpg`, `.mpeg`, `.wmv`, `.ts`, and `.parquet`. Directory paths in the index are relative to the active media folder. When switching between directory sources that share `index/`, the next index run prunes recordings absent from the newly selected source. Restart a running server after changing the persistent source. [Source selection](drivesearch/config.py) · [Discovery](drivesearch/indexer.py#L26) · [Index roots](drivesearch/store.py#L136)

**Index source** shows the directory or single recording used by the running server. The status API provides it as `index_source`, relative to the project when the source is inside it and absolute otherwise. Use `.venv/bin/python -m drivesearch source` to print the saved selection for future CLI runs and server starts. On Windows, use `.\.venv\Scripts\python.exe` in place of `.venv/bin/python`. [Source command](drivesearch/__main__.py#L263) · [Status API](drivesearch/web.py#L205) · [Browser label](drivesearch/static/app.js#L405)

## Indexing and sampling

```mermaid
flowchart TD
    V["Video container"] --> F["Sample RGB frames and timestamps"]
    P["Camera Parquet"] --> F
    F --> E["SigLIP 2 scene encoder"]
    F --> D["YOLO-World v2 object detector"]
    F --> T["Frame ordinals and timestamps"]
    F --> J["JPEG thumbnails for conventional videos"]
    D --> G["Accepted detections after any fog verification"]
    V --> M["Source video or H.264 playback copy"]
    P --> M
    V --> L["Optional 10 FPS lamp pass"]
    P --> L
    L --> S["SQLite evidence and frame metadata"]
    G --> S
    T --> S
    E --> A["Per-recording Float16 embedding array"]
```

### Conventional video

PyAV selects the first video stream that is not attached cover art. During sequential decoding, frames with a presentation timestamp are compared with the next sample boundary. Let `f` be the requested samples per second and `t` the frame time minus the container start time, falling back to the stream start time when the container supplies none. The initial boundary index `k` is zero.

- Accept the first frame with `t + 0.000001 >= k / f` and clamp its relative time to zero or above.
- Store `round(t × 1,000,000)` microseconds and advance `k` to `floor((t + 0.000001) × f) + 1`. A gap can skip multiple boundaries without creating synthetic samples.
- Correct the display width using the stream's sample aspect ratio. PyAV reformats the sampled image to RGB with a maximum side of 384 pixels in single mode or 1280 pixels during fresh fog indexing. Pillow applies frame rotation. The indexer saves a preview up to 384 pixels on its longest side at JPEG quality 78.

The default request is 1 FPS. The CLI and indexing API accept 0.1–60 FPS. **Manage index** in the browser currently accepts 0.1–10 FPS. The source's actual frame times determine how many samples are available. The default indexing batch size is 24. The CLI starts an index run with `index`. The app sends JSON with optional `fps`, `force`, and `detector_mode` to `POST /api/index`. This queues one background indexing job and returns HTTP 202. An active job yields HTTP 409. `GET /api/status` reports progress, device, and index statistics. [Media decoding](drivesearch/media.py) · [Indexing controls](drivesearch/config.py) · [Browser limits](drivesearch/static/index.html#L122) · [Indexing API](drivesearch/web.py#L205)

### Camera Parquet

PyArrow reads `timestamp_secondsHi`, `timestamp_seconds`, `timestamp_nanoseconds`, and the binary JPEG column `data`. The high and low seconds words form an unsigned 64-bit clock. The reader subtracts the first capture time and rounds to microseconds. Timestamps must increase at microsecond precision.

Sampling compares integer times with rational boundaries and decodes JPEGs only for selected frames. The sampled RGB images retain source dimensions at this stage. DriveSearch stores the sampled timestamps in SQLite and reads the original JPEG from the source on preview requests. For playback, PyAV writes a faststart H.264 MP4 containing the full recording, with a microsecond time base and each camera frame's capture time as its presentation timestamp. The last display interval uses the median of up to 31 recent intervals, or one second for a single-frame recording. [Camera Parquet reader](drivesearch/camera_parquet.py)

### Scene embeddings

The live encoder is `google/siglip2-base-patch16-224@75de2d5`. The local processor prepares the image inputs and pads or truncates text to 64 tokens. The model runs with Float16 weights on MPS and CUDA and Float32 weights on CPU. DriveSearch L2-normalizes the resulting 768-dimensional features in Float32, moves them to CPU, and casts the concatenated image vectors to Float16 for storage. Each sampled frame has one scene vector. Contrast-enhanced images and verification crops supply detector evidence while the scene vector represents the original sampled view. [Model configuration](drivesearch/config.py) · [Encoding](drivesearch/encoder.py) · [Batching and serialization](drivesearch/indexer.py#L58)

## Object and vehicle evidence

### Single and fog detection

YOLO-World v2 uses `yolov8s-worldv2.pt` with a fixed driving vocabulary. It stores `person` as `pedestrian` and `vehicle` and `oncoming car` as `car`. Other stored labels are `truck`, `bus`, `bicycle`, `motorcycle`, `traffic light`, `stop sign`, `dog`, `traffic cone`, `police car`, `ambulance`, and `fire truck`.

| Mode | Work performed at each indexed sample |
| --- | --- |
| `single` | Predict on the original sampled image at input size 640 with a confidence floor of 0.20. |
| `fog` | Run the same pass, then predict at input size 1280 with the same confidence floor on a copy enhanced with CLAHE on the Lab lightness channel. Merge the predictions with per-label non-maximum suppression at 0.50 IoU. Run crop verification and extra vehicle checks. |

The CLI and API reuse the last recorded detector mode when omitted and default to `single` without one. The browser preselects **Two passes for fog** when no prior mode is recorded. Changing mode triggers a rebuild. Fog indexing also runs the lamp tracker and weak-vehicle review pass on both conventional videos and Parquet recordings. [Detector](drivesearch/detector.py) · [Index orchestration](drivesearch/indexer.py#L134) · [Browser mode](drivesearch/static/app.js#L417)

### Fog-mode crop verification

- For pedestrians, traffic lights, and stop signs, SigLIP compares the crop with the proposed class and competing descriptions. A lead of at least 0.015 supports the label. When the absolute margin is below 0.015, YOLO checks a wider crop at input size 416 and confidence 0.20. The proposal is confirmed if a same-label box overlaps it by at least 0.35 IoU.
- Traffic cones are checked at 1.45× and 2.6× the longer box side. Either crop can supply the stronger cone margin. A best margin of −0.015 or lower rejects the box. A narrow candidate can also be rejected as a tracked vehicle lamp when a lamp or reflection matches or outscores the cone label and the candidate covers one center of a current taillight pair associated with an accepted vehicle.
- To recover vehicles, YOLO checks a mirrored full frame and a mirrored road band. A new box needs a same-class match with at least 0.50 IoU across the views and confidence of at least 0.20 in one of the two 0.15-floor passes. The crop must score higher for a vehicle than for road background.

Accepted boxes enter `detections`. The audit schema records decisions, rivals, and cosine margins in `review_box_evidence` and tracks the audit version in `review_verification`. The initial fog pass publishes accepted detections and their audit in the same transaction. An unchanged fog recording with a missing or outdated audit is checked using newly decoded samples. An older audit supplies its original detections when available. [Verification rules](drivesearch/road_verification.py) · [Initial publication call](drivesearch/indexer.py#L112) · [Audit storage](drivesearch/store.py#L316)

### Lamps, encounters, and review tracks

| Evidence | How it is produced | Where it is used |
| --- | --- | --- |
| Lamp pairs | A separate 10 FPS pass finds bright white or red blobs, checks pair geometry and motion across four observations, and checks local contrast for headlights. A capture gap over 175 ms resets the motion history. Each observation stores normalized lamp centers and a half-open interval up to 100 ms long, clipped at the next capture or the end of the recording. | Headlight and taillight query gates, playback overlays, and the lamp review gallery. |
| Vehicle encounters | Associate accepted `car` boxes with lamp pairs active at the indexed timestamp. Link nearby observations by box overlap, lamp geometry, and capture time. The maximum link gap is `1.5 / fps` seconds bounded to 0.310–1.5 seconds. Each member stores its track ID, sample ordinal, and evidence flags for car, headlight, or taillight. | **Include likely vehicles** can return evidence for distinct vehicles whose time ranges overlap. |
| Review object tracks | Link same-class accepted vehicles, pedestrians, and bicycles using overlap, motion, and mutual best matches. Tracks require two or more observations. After two consecutive observations, a returning box can support interpolation across one missed sample. The time from the previous observation to the returning box is capped at the smaller of 1.25 seconds and `2.5 / fps` seconds. | The review gallery displays observed or estimated boxes and can follow one track. Object search uses accepted detections. |
| Weak vehicle candidates | An extra fog pass proposes `car` and `truck` boxes at confidence from 0.12 up to, but below, 0.20. It excludes proposals that overlap accepted vehicles or better candidates by at least 0.40 IoU. A same-class box or candidate in an adjacent sample within the smaller of 0.75 seconds and `1.5 / fps` seconds can mark it as supported. A lamp pair that fits the candidate and is unassigned to accepted vehicles can also supply support. | A separate review queue stores supported and unsupported candidates. These proposals stay outside the search gate. |

[Tracking lamps](drivesearch/headlights.py) · [Building encounters](drivesearch/encounters.py) · [Review tracks](drivesearch/object_tracks.py) · [Weak candidates](drivesearch/weak_vehicles.py)

## Storage and publication

### Index layout

```text
data/
├── model/                          # Local SigLIP 2 and YOLO-World weights
├── videos/                         # Default mixed-media library
├── annotations/
│   └── videos.sqlite3              # Decision history for the default library
├── index/
│   ├── metadata.sqlite3            # Directory index for the active collection
│   ├── index.lock
│   ├── assets.lock
│   ├── progress.json
│   ├── last-successful-index.json   # Written after a successful run that indexes files
│   ├── shards/
│   │   └── <shard UUID>/
│   │       ├── embeddings.npy      # Shape (samples, 768), Float16
│   │       ├── detector-mode       # single or fog
│   │       ├── <ordinal>.jpg       # Conventional videos only
│   │       └── playback.mp4        # For sources that require a browser copy
│   └── sources/
│       └── <relative path hash>/   # Same index layout for one selected file
└── source.json                     # Present when a source selection is saved
```

The annotation database is derived from the source folder. For source root `S`, it is `S.parent/annotations/<S.name>.sqlite3`. For a selected single file, `S` is the data root itself, so the annotations directory is alongside that root. Keep source media, model weights, indexes, and annotation data outside Git. [Index and annotation paths](drivesearch/store.py#L136)

### Relational-to-binary mapping

The `videos` table gives each relative path a numeric ID and points it at the current shard UUID. It also stores the size and modification time, sampling rate, model key, duration, frame count, and asset byte counts. The zero-based sample ordinal has the same meaning in that shard's embedding array and in its SQLite frame and detection rows.

```sql
CREATE TABLE frames (
    video_id INTEGER NOT NULL REFERENCES videos(id) ON DELETE CASCADE,
    ordinal INTEGER NOT NULL,
    timestamp_us INTEGER NOT NULL,
    PRIMARY KEY (video_id, ordinal)
) WITHOUT ROWID;

CREATE TABLE detections (
    video_id INTEGER NOT NULL REFERENCES videos(id) ON DELETE CASCADE,
    ordinal INTEGER NOT NULL,
    label TEXT NOT NULL,
    confidence REAL NOT NULL,
    x1 REAL NOT NULL,
    y1 REAL NOT NULL,
    x2 REAL NOT NULL,
    y2 REAL NOT NULL
);
```

Each detection row represents one box with normalized coordinates. A frame can have several boxes of the same class. The database indexes detections by `(video_id, ordinal)` and by `(label, video_id, ordinal)`. For ordinary video, ordinal `i` also names the `i.jpg` thumbnail. For Parquet, the timestamp of ordinal `i` identifies the source JPEG. The index also stores lamp runs and pairs, vehicle encounter samples, review object tracks, weak proposals, verification evidence, and a cache of review decisions. [SQLite schema](drivesearch/store.py#L72) · [Review schema](drivesearch/review.py#L14)

### Incremental writes and cleanup

1. The index worker holds an exclusive `index.lock` for the run. It reconciles missing paths and compares source size, modification time, sampling rate, model, and detector mode. Matching shards with an embedding file can be reused. Fog mode can fill missing or out-of-date evidence on a retained shard.
2. When a recording needs indexing, the worker creates a fresh UUID directory and writes the assets there. It can copy an existing playback proxy when the source fingerprint still matches. It verifies the source size and modification time again before publication.
3. Under an exclusive `assets.lock`, SQLite uses a WAL transaction to upsert the video without changing an existing path's numeric ID, replace its frame and detection rows, and publish the shard pointer and derived evidence. The previous shard is removed after the commit. If a replacement fails before publication, the previous pointer still refers to the previous shard.
4. Search and media responses hold a shared `assets.lock` while using published shards. POSIX uses `fcntl.flock` and Windows uses `LockFileEx`. A progress read can report an interrupted job if it can acquire `index.lock` while the progress record says running. The next index run removes unreferenced shard directories and rows for removed sources.

[Indexer and progress](drivesearch/indexer.py#L134) · [Locks and publication](drivesearch/store.py) · [Shared media lock](drivesearch/web.py#L55)

## Query parsing and scoring

```mermaid
flowchart TD
    Q["Query text and search settings"] --> I["Read weather, object, and lamp terms"]
    I --> E["Encode the query and relevant weather prompts"]
    E --> C["Scan current-model shards with blocked cosine"]
    C --> G{"A weather condition applies and filtering is enabled?"}
    G -->|Yes| W["Apply the weather rule and object and lamp gates"]
    G -->|No| D["Use direct phrase scores with object and lamp gates"]
    W --> P{"Any eligible weather samples?"}
    P -->|Yes| K["Use weather-path scores"]
    P -->|No| A{"Automatic with blank thresholds and eligible direct candidates?"}
    A -->|Yes| D
    A -->|No| Z["Return no matches"]
    K --> R["Choose cutoffs by evidence group"]
    D --> R
    R --> S["Group samples and return ranked segments"]
```

### Phrase parsing and modes

The object parser consumes the longest known terms first, with whole-word, case-insensitive matching and common plural suffixes. `police car` claims both words, so it leaves no independent `car` requirement. `a police car next to a car` requires both labels at the same sample. `people` and `persons` map to `pedestrian`, and `vehicles` maps to `car`. The parser collects distinct labels without interpreting Boolean or spatial operators. In `car or truck`, both labels are required. In `road without cars`, `cars` still activates the car requirement. The full phrase supplies visual details such as color and position for scoring. [Object and lamp parser](drivesearch/search.py#L15)

The weather parser recognizes clear, sunny, fog, snow, and rain. It handles nearby negation and compound terms such as `fog lights` and `snow tires`. It uses weather gating only when exactly one condition remains and the conditions are not offered as alternatives. `Snow` is a standalone condition and `cars in heavy snowfall` is a detailed phrase. `Snow or rain` uses direct phrase similarity. [Weather parser](drivesearch/weather.py#L100)

| Browser mode | API value | Behavior |
| --- | --- | --- |
| **Automatic** | `auto` | Use the weather rule when applicable. With all thresholds blank, retain direct phrase scores and use them if evidence-eligible direct candidates exist and zero samples in the library pass both the weather and evidence gates. The UI labels these results **Possible matches**. |
| **Strict weather filtering** | `filtered` | Use the weather rule when applicable and return an empty list if no samples qualify. This is the API default. |
| **Direct text similarity** | `direct` | Score the phrase with weather gating bypassed. |

Object and lamp eligibility apply in every mode. A manually supplied result minimum, weather minimum, or weather margin disables Automatic fallback for the query. A recognized standalone weather phrase is trimmed, stripped of trailing sentence punctuation, and casefolded when used for direct text scoring. [Query routing](drivesearch/search.py#L113) · [Browser settings](drivesearch/static/index.html#L45) · [Search API](drivesearch/web.py#L219)

### Exact cosine over stored samples

Search scans shards with the current model key. It opens `embeddings.npy` in read-only memory-mapped mode and casts up to 8,192 rows per block to Float32. Let `B` be a block of dequantized image vectors and `Q` the Float32 matrix of L2-normalized text vectors. Search computes `P = B @ Q.T`, uses `einsum` to compute each image row's norm, and scores image `i` against prompt `j` as

$$
s_{ij} = \operatorname{clip}\left(\frac{P_{ij}}{\|B_i\|_2}, -1, 1\right).
$$

A zero-norm image row scores zero. An invalid or zero-norm text embedding raises an error. Recomputing image row norms accounts for norm drift during Float16 conversion. The scan is exhaustive over the stored vectors and takes work proportional to the number of samples, the 768 embedding dimensions, and the number of prompts. Memory mapping lets the OS page in the arrays, while Float32 blocks, score arrays, and eligible score vectors still use process memory. [Cosine implementation](drivesearch/search.py#L35)

### Weather rules

For an applicable weather condition, take `p` as the largest cosine over its positive descriptions and `c` as the largest cosine over all its competing descriptions. The weather gate passes when `p >= minimum` and `p − c >= margin`. A passing standalone query ranks by `p`. A passing detailed query ranks by the full phrase's cosine. Excluded scores are set to negative infinity. Cosine measures similarity in the model's embedding space.

| Condition | Positive prompts | Competing groups | Minimum | Margin |
| --- | ---: | --- | ---: | ---: |
| Clear | 3 | `poor_daylight`, `fog`, `snow`, `rain`, `overcast`, `water`, `graphics` | 0.105 | 0.020 |
| Sunny | 3 | `poor_daylight`, `fog`, `artificial_glare`, `overcast`, `night`, `snow`, `rain`, `water`, `graphics` | 0.100 | 0.015 |
| Fog | 4 | `sunny`, `clear`, `snow`, `rain`, `clear_night`, `graphics` | 0.105 | 0.025 |
| Snow | 6 | `fog`, `rain`, `clear`, `sunny`, `overcast`, `graphics` | 0.075 | 0.015 |
| Rain | 5 | `fog`, `snow`, `clear`, `sunny`, `overcast`, `night`, `graphics` | 0.105 | 0.025 |

Snow's sixth positive description covers bare pavement with snow along the verges. It is included for positive snow evidence only. Other conditions use the five base snow descriptions as competitors. **Minimum weather score** and **Weather margin** override the rule values independently. [Prompt sets and rules](drivesearch/weather.py#L74) · [Gating](drivesearch/weather.py#L147)

### Object and lamp eligibility

For ordinary object queries, SQLite groups detections by ordinal and requires `COUNT(DISTINCT label)` to match the number of query labels. Each required class must appear at the same sample. With zero requested labels, the object gate is open. An explicit headlight or taillight term requires the corresponding lamp interval at the sample time. Without encounter grouping, requesting both types requires both intervals at the same sample.

`include_likely` takes effect when the parser returns `car`. For recordings with a vehicle-light run, the search uses encounter members with either car-box or lamp evidence. Other requested classes still require same-sample detections. Explicit lamp terms require the corresponding flags on each encounter member. An encounter observation carries at most one lamp type, so combined headlight-and-taillight requests can qualify only through the per-frame path. On older shards without a vehicle-light run, the engine can add qualifying lamp samples as a separate likely-vehicle evidence group. [Conjunctive label lookup](drivesearch/store.py#L205) · [Evidence groups](drivesearch/search.py#L72) · [Encounter eligibility](drivesearch/search.py#L148)

## Results and playback

### Cutoffs and segments

After choosing the scoring path and masking ineligible samples, search computes a library-wide peak for each evidence group. The default cutoff is that group's peak minus 0.045. A manual `minimum` replaces it. With the default cutoff settings, an evidence-only query such as `oncoming headlights`, `taillights`, or `cars` with likely vehicles enabled uses −1 for non-object groups, so every eligible run can compete for the returned slots.

The second pass loads timestamps for a recording only when its scores can produce a result. Ordinary qualifying samples merge when their ordinals are consecutive and the timestamp gap is at most `1.75 / fps` seconds. Encounter hits group qualifying members of the same track and split at members that fail the score or lamp gate. The returned timestamps are in seconds. `start` is the first sample, `end` is the last sample plus `1 / fps` capped at the recording duration, and `time` is the highest-scoring sample used for the preview and seek. Results sort by descending score, then filename, then peak timestamp. `GET /api/search` defaults to 24 returned segments and accepts `limit` from 1 to 60. The response includes the total segment count before this limit for a populated index. [Clustering and result construction](drivesearch/search.py#L196) · [API limits](drivesearch/web.py#L219)

### Frame and video responses

| Route under `/media/{video_id}/{shard}` | Response |
| --- | --- |
| `/frame/{ordinal}` and `/picture/{ordinal}` | For conventional video, the saved JPEG preview. For Parquet, resolve the exact timestamp from SQLite, scan PyArrow batches up to that timestamp in the original source, and return the original JPEG bytes. |
| `/video` | The compatible source MP4 or M4V, or the shard's `playback.mp4`. GET and HEAD are supported. A valid byte-range request can receive HTTP 206 Partial Content. |
| `/boxes?window=N` and `/lights?window=N` | Model box spans and lamp intervals in 10-second windows for playback overlays. `/headlights` also serves lamp windows. |

A media URL identifies the current shard as well as the recording. Frame and video requests with a stale shard return HTTP 404. The overlay endpoints return empty lists for stale shards. Original source access checks the file's size and modification time against the index. The player seeks to the selected segment's `time` when the media is ready. [Media response](drivesearch/web.py#L47) · [Media routes](drivesearch/web.py#L261) · [Player](drivesearch/static/app.js#L200)

Conventional direct playback requires an `.mp4` or `.m4v` with one video stream, H.264 video in `yuv420p` or `yuvj420p`, and AAC or MP3 for every audio track present. For other video containers a bundled FFmpeg writes a copy up to 1920×1080 with H.264, `yuv420p`, CRF 23, and AAC when audio is present. Parquet uses the timestamp-preserving PyAV path described above. Both proxy paths enable `faststart` so MP4 metadata precedes the media data. Byte ranges let the browser retrieve the parts it needs as it plays or seeks. [Container rules and FFmpeg proxy](drivesearch/media.py) · [Parquet proxy](drivesearch/camera_parquet.py#L99)

## Detection review and experiments

The browser serves **Detection review** at `/review` for the active index. The gallery can show all frames, YOLO objects, weak vehicle candidates, object tracks, or lamp pairs. Track IDs are local to a recording and its current tracking run. The old `model=siglip` API value returns the all-frames gallery with empty score arrays. The current review UI has no precomputed scene-score view. Scene queries are scored on demand by `/api/search`. [Gallery](drivesearch/review.py#L89) · [Review controls](drivesearch/static/review.html#L25)

**Correct**, **Change class**, **False positive**, **Reset decision**, and **Undo** update the decision for an existing accepted or candidate box. A decision is keyed by source relative path, file size and modification time, timestamp, predicted label, and exact box coordinates. The annotation file stores revision history and exposes the latest decision for each box. The review gallery joins its current predictions to a cache of those decisions. Conflicting revisions and stale predictions return HTTP 409. **Annotation report & backup** shows review counts and downloads a SQLite snapshot of the history. Search and playback continue to use stored model predictions. [Decision workflow](drivesearch/review.py#L64) · [Annotation store](drivesearch/annotations.py) · [Report and backup routes](drivesearch/web.py#L152)

| Experiment | Implemented behavior |
| --- | --- |
| `compare-scenes` | Compares the live SigLIP 2 Base 224 encoder, SigLIP 2 Base NaFlex, and BLIP image-text matching on the same sampled frames. It reads the active index and samples original frames from its active directory or selected single recording. It skips source files that are missing or whose size or modification time changed since indexing. It can fetch the pinned experimental weights with `--download`, exclude recordings marked with `--development-recording` from its rankings and score against optional relevance judgments, and write `experiments/scene-comparison.html`. The SigLIP models rank by cosine. BLIP uses the difference between its match and mismatch logits. The comparison evaluates the scene models before weather and object filtering. |
| `compare-detector` | Tests a second prediction for existing cone and bus boxes against saved human decisions. It uses crop scores from SigLIP 2 and local CLIP ViT-B/32 weights. Both models must agree on an allowed alternative and lead their runner-up by at least 0.005. The command reads the active index and checks that the original source and sampled timestamps still match. Its report destination under the data root is `experiments/detector-comparison.html`. |

Generated reports are served from **Annotation report & backup** when the associated report file is available. The experiments write evaluation reports. Human decisions are recorded from the editor. [Scene comparison](drivesearch/scene_comparison.py) · [Detector comparison](drivesearch/detector_comparison.py) · [Crop classifier](drivesearch/box_classifier.py)

## Verification and storage estimates

On an indexed library, the CLI provides the following checks and measurements. Add `--demo` to `verify` when all files in the demo manifest are indexed. The demo check verifies ranking, response timestamps, JPEG previews, and MP4 byte ranges through the app.

```sh
.venv/bin/python -m unittest discover -s tests -v
.venv/bin/python -m drivesearch stats
.venv/bin/python -m drivesearch verify
.venv/bin/python -m drivesearch verify --demo
.venv/bin/python -m drivesearch benchmark --iterations 25
.venv/bin/python -m drivesearch benchmark --reindex --fps 1 --detector-mode single --iterations 25
```

`benchmark` measures warm query time, text encoding, and the post-encoding search pass, and records the first query with model loading. It saves `data/benchmark.json` for a directory library or `benchmark.json` inside the single-file index root. `--reindex` measures indexing with a temporary index built from the selected sources. Report the model revision, device, sampling rate, detector mode, and library size with any measurements. [CLI verification and benchmark](drivesearch/__main__.py#L132)

The embedding payload is `768 × 2 = 1,536` bytes per sample, plus the NumPy header per shard. One hour sampled at 1 FPS uses about 5.27 MiB of embedding payload. Only conventional video shards store per-sample JPEG previews. SQLite size depends on the frame and detection counts and the evidence generated. Proxy size depends on source content and codec settings. Use `stats` for the actual index byte counts. Open **Storage calculator** in the browser at `/static/storage-calculator.html` to estimate library and index sizes using configurable inputs for thumbnail size, metadata per frame, and proxy bitrate. Its model and storage presets are sizing scenarios. [Calculator source](drivesearch/static/storage-calculator.html) [Storage accounting](drivesearch/store.py#L379)
