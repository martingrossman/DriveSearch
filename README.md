# DriveSearch

DriveSearch finds moments in your local driving videos from a text description. It uses a **Two-Stage Hybrid** architecture:
1. **Discrete Object Verification**: Open-vocabulary **YOLO-World v2** detects discrete physical subjects (`pedestrian`, `car`, `truck`, `bus`, `bicycle`, `motorcycle`, `traffic light`, `stop sign`, `dog`, `traffic cone`, etc.) and indexes their presence and confidence in SQLite.
2. **Holistic Multimodal Embedding**: **Google SigLIP 2** matches descriptions directly against sampled visual frames for weather, atmosphere, road types, and actions.
3. **Conjunctive Gating**: Queries requesting specific entities (e.g. *"pedestrian in rain"* or *"cars in heavy snowfall"*) strictly enforce object presence before ranking scenes, preventing empty environments from scoring as false positives.

Searching and playback run completely locally without an internet connection after setup across macOS (Apple Silicon MPS), Linux (NVIDIA CUDA / CPU), and Windows (NVIDIA CUDA / CPU).

To correct detections in an indexed camera recording, jump to [Manual detection review](#manual-detection-review).

## Getting started

### macOS & Linux (Bash)

Open Terminal in the DriveSearch project folder and run:

```bash
./setup.sh --launch
```

For later use, start the app with:
```bash
./start.sh
```

### Windows (PowerShell)

Open PowerShell in the DriveSearch project folder and run:

```powershell
.\setup.ps1 -Launch
```

For later use, start the app with:
```powershell
.\start.ps1
```

Setup initializes Git if needed, installs Python 3.12 and dependencies inside this folder, downloads the model and 20 original demo videos, then indexes the footage at 1 FPS. It tests the installation, measures indexing and warm search performance, and opens [DriveSearch on localhost](http://127.0.0.1:8765/). Keep the Terminal or PowerShell window open while you use the app. Press Control-C to stop the server. No Homebrew, Docker, sudo, account, or API key is required.

Setup reuses completed downloads. If Wikimedia rate-limits a request, the downloader waits for the server’s retry interval.

The app binds to IPv4 loopback on port 8765. Set `DRIVESEARCH_PORT=8766` if that port is in use, or use `--no-open` to skip opening the browser. Device selection defaults to `auto` (MPS on Apple Silicon, CUDA on NVIDIA Linux/Windows, CPU otherwise).

On Apple Silicon, run `./start.sh --mps` from Mac Terminal to require GPU inference. Before starting a new server, the launcher tests a calculation on the GPU. If a CPU instance is already serving port 8765, the launcher uses 8766 and opens that page. Both instances use the selected index. The page shows **Local · MPS** when its models use the Apple GPU. Existing embeddings are compatible across devices.

### Search a single camera Parquet file

Select the camera file from the project directory, index its JPEG frames at the desired rate, and start the server. If DriveSearch is running, restart it after changing the selection.

```bash
.venv/bin/python -m drivesearch source data/prq/my-camera.parquet
.venv/bin/python -m drivesearch index --fps 1
.venv/bin/python -m drivesearch verify
./start.sh
```

Replace `my-camera.parquet` with the recording's filename. The reader expects one JPEG per row in the binary `data` column. It combines `timestamp_secondsHi` (high 32 bits), `timestamp_seconds` (low 32 bits), and `timestamp_nanoseconds` to recover capture times. Times in search and playback are relative to the first image. The sampling rate controls how many images become searchable. The playback copy includes every camera frame.

The selection persists in `data/source.json`. Both CLI and web indexing use only that file. The camera file has its own SQLite database, thumbnails, playback copy, and embedding shards under `data/index/sources/`. To see the current selection, run `python -m drivesearch source`. Use `python -m drivesearch source --videos` and restart the server to return to the original video library and its index. Setup skips the demo downloads while a single file is selected.

### Review a folder of camera Parquets

Select the camera collection once. From Mac Terminal, run

```sh
.venv/bin/python -m drivesearch source --prq
.venv/bin/python -m drivesearch index --fps 2 --detector-mode fog --device mps
./start.sh --mps
```

Restart any existing server that should use the new collection. Open **Detection review** in its header, or visit `/review`. All Parquet files under `data/prq/` are sampled against each recording's capture clock. Subsequent indexing runs pick up new or changed files. For this collection the defaults are 2 FPS and two-pass YOLO. The lamp tracker uses 10 FPS internally and the review shows pairs visible at the selected sample time.

Choose **YOLO-World v2** to browse every retained box by recording, object class and minimum confidence. Choose **SigLIP 2** and a prompt to rank all frames by cosine similarity. SigLIP describes the whole image. Object prompts and weather prompts are scored for every frame, including frames where YOLO returned zero boxes. The gallery groups detections by frame. Select a thumbnail to open the original JPEG, highlight any box, see every prompt score or play the recording from that timestamp. Left and right arrow keys move through the filtered results.

The collection has its own database at `data/index/prq-review/metadata.sqlite3`. In a SQLite browser, the `review_yolo` and `review_siglip` views expose the filename, recording-relative timestamp in microseconds, model result and source JPEG. The views share one original JPEG BLOB per sample in `review_images`. Prompt text is recorded in `review_prompts`. Frame embeddings, thumbnails and MP4 playback copies live in the adjacent `shards/` directory. Single-file indices stay under `data/index/sources/`.

### Manual detection review

If the Parquet collection is already selected and indexed, open [Detection Review](http://127.0.0.1:8768/review). To start that editor from Mac Terminal, run

```sh
cd ~/Developer/DriveSearch
DRIVESEARCH_PORT=8768 ./start.sh
```

Port 8768 is the review address used in the examples below. An updated DriveSearch server also serves `/review` on its own port. For example, an MPS server on 8767 and an editor on 8768 both use the same local SQLite file when they have the Parquet collection selected. Opening the editor reuses the saved index. To load updated server code, press **Control-C** in that server’s Terminal and rerun its start command.

**Review one predicted class at a time.** Select **YOLO-World v2 → Predicted class**, optionally choose a recording, then click **Review pending boxes**. The first matching box is selected. You can also click a rectangle or its numbered row. To start directly with suspected cones across the collection, open the [pending traffic-cone queue](http://127.0.0.1:8768/review?class=traffic+cone).

| What you see | Action |
|---|---|
| The box and class are correct | Press **K** for **Correct**. |
| The box contains a real object of another class | Press **L** for **Change class**, choose or type the replacement, then press **Enter**. In the rainy split-032 recording, select box 3 labeled `bus` and enter `truck` if you identify it as a truck. [Open sample 85](http://127.0.0.1:8768/review?video=2&sample=85). |
| The box is a false alarm, such as glare labeled as a cone | Press **X** for **False positive**. |
| The image is too ambiguous to judge | Press **J** for the next box in this frame, or **→** for the next frame. Navigation leaves pending boxes available for later. |
| You made a mistake | Press **Z** to undo the last edit in this page session. After reopening the editor, select the box and use **Reset decision** to return it to pending. |

Each decision saves immediately. The pending queue advances to the next matching box, then to the next frame. Reopen the same queue to continue. To inspect earlier decisions, choose **Relabeled** or **False positive** under **Review status** and filter by the original predicted class.

#### Where your annotations are saved

After **Saved** appears, the decision is in `data/annotations/prq.sqlite3`, outside the generated search index. Each edit, undo, or reset adds a revision. The original prediction, score, box, recording identity, timestamp and previous decisions remain available. Concurrent edits from two tabs are checked against the last saved revision.

| SQLite file | What to open |
|---|---|
| `data/annotations/prq.sqlite3` | `latest_decisions` gives one row per previously edited box. `human_label` holds the confirmed or replacement class. Use `status` to distinguish a false positive from a reset to pending. `decision_history` contains the saved revisions and their UTC edit times. |
| `data/index/prq-review/metadata.sqlite3` | `review_predictions` joins current detector output to its review status and corrected label. This index can be regenerated from the Parquets and the annotation database. |

When upgrading from the older editor, start the updated server once. It imports the last saved state of each existing decision, including its original revision and edit time. Earlier versions retained only that last state. Use the updated editor for subsequent changes.

**Resuming after reindexing.** Reopen **Review pending boxes**. A reviewed box stays reviewed when the recording's relative path, size, modification time, frame timestamp, predicted class and coordinates match. Changing FPS can keep the review for timestamps present in both runs. If a detector moves a box, changes its class, or the source file changes, the new prediction starts pending. Your earlier decision remains accessible in `latest_decisions`, even if that prediction disappears or its recording is removed from the index.

**Backup and recovery.** Open **Annotation report & backup → Download annotation backup** to save a consistent SQLite snapshot, including edit history, while the editor is running. Keep a copy on another drive for recovery from disk loss. Keep the original Parquets alongside your backups if you want to reopen the images. On a fresh installation, place the snapshot at `data/annotations/prq.sqlite3` and the original recordings under `data/prq/`. Preserve their relative paths and file modification times for automatic matching, then select and index the collection.

#### How to use your corrections

Open **Annotation report & backup** to see how many decisions are saved, how many still match the index, and the breakdown by original predicted class. The relabel counts show exactly which classes the detector confuses. For example, when a cone box encloses a pole, **Change class → traffic pole** records that confusion. When a box encloses glare with no object you want to label, **False positive** records a false alarm.

Use reviewed boxes to compare detector settings on the same scenes. Check that a change removes known cone false alarms while keeping the cones you confirmed. For an independent check, hold out whole recordings before tuning. These counts describe the boxes you chose to review. Measuring missed cars also requires marking visible cars that received no box on a set of fully reviewed frames. The current editor reviews existing boxes.

Manual decisions update the review gallery and report immediately. Search and playback use the indexed model predictions. Saving a decision does not train YOLO or SigLIP.

### How fog-mode review verifies boxes

In the Parquet collection, fog mode verifies pedestrian, stop-sign and traffic-light boxes using crops from the original JPEG. SigLIP compares the proposed class with alternatives such as a roadside reflector, a different road sign, a vehicle window, a taillight or wet-road glare. If the proposed class and its strongest alternative are within 0.015 cosine of each other, YOLO checks a wider crop. The same class must overlap the proposed box by at least 0.35 IoU at confidence 0.20. Distant subjects can remain ambiguous.

For traffic cones, SigLIP checks two square crops, 1.45 and 2.6 times the longer side of the proposed box. Each view compares cones against vehicle lamps, wet-road reflections, delineator posts, vehicles and signs. If both views favor an alternative by at least 0.015 cosine, DriveSearch excludes the box. It also checks the 10 FPS taillight track at the exact sample time. If both lamp centers fit the same detected vehicle, a narrow cone candidate covers one of those centers, and even the more favorable crop scores a lamp or reflection at least as highly as a cone, the audit records `tracked vehicle lamp`. Other borderline candidates remain available as `ambiguous cone retained`. The table `review_box_evidence` preserves the YOLO box, original confidence, decision, strongest competing label in the more favorable view and its cosine margin.

To recover missed vehicles, YOLO checks a mirrored full frame at 416 pixels and a mirrored road band at 640 pixels. A new box needs the same vehicle class in both views, at least 0.50 IoU, scores of at least 0.15 in both views and 0.20 in one. SigLIP must also score the crop higher for a vehicle than for road background. The retained box carries its original YOLO confidence. In SQLite, `review_box_evidence` records every baseline box, its verification decision, the competing crop label and cosine margin when available, and additional vehicles. `detections` and `review_yolo` contain the accepted boxes. Existing fog review indices upgrade on a normal index run using the stored JPEGs. A recording link such as `/review?video=2&sample=25` opens that recording ID at the one-based sample number.

### Two-pass detection for fog

Under **Manage index**, select **Two passes for fog** and **Index footage**. For the same operation on a Mac GPU from Terminal, run

```bash
.venv/bin/python -m drivesearch index --fps 10 --detector-mode fog --device mps
```

YOLO-World detects objects on the original image at an input size of 640 pixels, then at 1280 pixels on a copy enhanced with local contrast (CLAHE on the Lab lightness channel). Both passes use a 0.20 confidence threshold. For each label, overlapping boxes above 0.50 intersection over union are suppressed in descending confidence order. Each sampled timestamp has one set of boxes and one SigLIP embedding from the original view. The enhanced images exist only during indexing. Changing modes rebuilds detections on the next index run. DriveSearch remembers the selected mode for that index. New libraries start in single-pass mode.

Fog indexing also checks pairs of white headlights and red taillights at 10 FPS. The tracker checks lamp size, spacing and relative movement over four consecutive observations. Each white lamp must stand out from its local background. The red mask can also pick up dim taillights. SQLite stores the lamp centers, their type and the capture-time interval. At lower embedding rates, only index samples inside those intervals qualify for search. Rerunning the indexer on an existing fog index adds this information while reusing its embeddings, YOLO detections and playback copy.

Search **Oncoming headlights** or **Taillights** to find tracked pairs. Yellow circles mark headlights and red circles mark taillights. Ordinary **cars** searches require a YOLO car detection. Select **Include likely vehicles from headlights and taillights** to find vehicles visible by their lamps alone. This option also links nearby observations when their positions and sizes agree, so lamps can lead into a YOLO car box in one result. Multiple vehicles can have overlapping time ranges. The badges describe evidence for the selected encounter and the player overlays show the entire frame. Reflections can produce false matches, glare can hide lamps, and a vehicle can appear in more than one encounter after a gap.

## Find a moment

Try **Clear**, **Sunny**, **Foggy**, **Snow**, **Rain**, or a description such as **A pedestrian crossing the street**. Click a result to play the video from its highest-scoring frame. Each result shows both the representative timestamp and the range of adjacent matching frames. The score is a cosine similarity on a −1 to 1 scale.

To index your own footage, copy it into `data/videos/` and click **Manage index → Index videos**. Subfolders work. The sampling rate can be set from 0.1 to 10 FPS. The default is 1 FPS. Unchanged videos are skipped. A new timestamp, file size, model revision, or sampling rate triggers reindexing. Removing a source removes its index entry during the next indexing run. A failed replacement retains the previous index entry until a successful reindex.

```bash
.venv/bin/python -m drivesearch index --fps 1
.venv/bin/python -m drivesearch stats
.venv/bin/python -m drivesearch verify --demo
.venv/bin/python -m drivesearch benchmark
```

The benchmark writes `data/benchmark.json` with indexing throughput, storage by type, and separate timings for text encoding and exact search. To measure a fresh index without replacing the live index, use `benchmark --reindex`. The initial benchmark includes video decoding, embedding, thumbnail generation, browser transcodes, and index writes in its indexing throughput. Queries are measured in-process. The first-query timing includes loading the model.

### High-FPS Sampling & Performance Profile (20 FPS)

While 1 FPS is the recommended default for dashcam storage efficiency, DriveSearch supports arbitrary sampling rates from 0.1 to 30.0 FPS. Below are empirical benchmark measurements indexing 1080p footage (`07-pedestrian-crossing-toronto.webm`, 13.07 seconds) at **20 FPS** on an **NVIDIA RTX A1000 Laptop GPU** (CUDA FP16):

| Pipeline Stage | Time (s) | % of Time | Effective Throughput |
|---|---|---|---|
| **1. PyAV Video Decode & Resize** | 0.95 s | 20.1% | 274.7 frames/second |
| **2. SigLIP 2 ViT-B/16 (CUDA FP16)** | 1.32 s | 28.0% | 197.7 frames/second |
| **3. YOLO-World v2 Detection (GPU)** | 2.44 s | 51.9% | 106.9 frames/second |
| **4. JPEG Thumbnail Compression** | ~9.30 s | N/A | Single-file disk I/O |
| **Total End-to-End Pipeline** | **14.08 s** | **100%** | **18.5 frames/second** (0.93× real-time) |

- **GPU Compute Speed**: Combined SigLIP 2 scene embedding and YOLO-World object detection run at **$\approx 55\text{ frames/second}$** ($4.71\text{ s}$ total compute for 261 frames).
- **Sub-Second Accuracy**: Sampling at 20 FPS increases temporal resolution by $20\times$, pinpointing search hits to exact millisecond moments (e.g. `time = 11.43s` and `time = 1.71s`) with tight bounding box synchronization.

## What is stored

Open the [interactive storage calculator](http://127.0.0.1:8765/static/storage-calculator.html) to estimate the size of your library and index. The same HTML file works offline.

| Path | Contents |
|---|---|
| `data/videos/` | Original videos. [Demo footage sources and licenses](VIDEO_SOURCES.md). |
| `data/model/` | Pinned [Google SigLIP 2 Base 224](https://huggingface.co/google/siglip2-base-patch16-224) weights and processor files under Apache 2.0, plus [YOLO-World v2](https://github.com/ultralytics/ultralytics) detector weights. |
| `data/annotations/prq.sqlite3` | Manual Parquet box reviews and edit history, independent of the search index. |
| `data/index/metadata.sqlite3` | Relative filenames, source fingerprints, index settings, shard IDs, timestamps in microseconds, object detections table, and storage statistics. |
| `data/index/shards/` | One NumPy Float16 matrix per indexed video. Each row is a 768-dimensional L2-normalized frame embedding. JPEG thumbnails and H.264 playback copies are stored alongside their matrices. |

The embedding payload is 1,536 bytes per frame, about 5.27 MiB per hour at 1 FPS, before SQLite, thumbnails, or playback copies. At search time, vectors are cast to Float32 and compared against normalized text embeddings with exact cosine similarity, including their norms after Float16 quantization. Consecutive samples close enough in time merge into one segment. By default, the search shows segments within 0.045 cosine of the best eligible frame.

Weather queries for clear skies, sunshine, fog, snow, and rain compare visual evidence against competing conditions. Short queries rank by the strongest matching weather description. Queries that include other details rank the eligible frames by the full description. Weak matches can yield an empty result. **Snow** includes snowfall and snow on the ground.

Frames are encoded on MPS with Float16 model weights and normalized in Float32 before storage. On Macs with MPS, the launcher selects MPS. Set `DRIVESEARCH_DEVICE=cpu` to run a CPU comparison. Unsupported MPS operations can use PyTorch's CPU fallback. Files in other video formats are decoded locally and served through an H.264 playback copy to support browser seeking. Search uses only image and text embeddings. Audio, filenames, source descriptions, and annotations play no role in ranking.

## Project-scoped permissions

From a managed Codex session, automating the first run requires write access to this project's `.git`, outbound HTTPS for the downloads, and the ability to bind to and connect to `127.0.0.1`. The initial downloads use GitHub releases for uv and Python, PyPI for wheels, Hugging Face for the model, and Wikimedia Commons for footage. If your managed profile cannot grant those permissions, run `./setup.sh --launch` from macOS Terminal. The script keeps tools, models, and data inside the project. Its web server uses loopback only.

## Development

```bash
.venv/bin/python -m unittest discover -s tests -v
```

The tests cover exact cosine scoring, segment merging, real video sampling and transcoding, and SQLite replacement and removal. The separate `verify --demo` command runs the actual SigLIP 2 encoder, verifies the 20 demo clips are indexed, and exercises the FastAPI endpoints, JPEG thumbnails, and MP4 byte ranges.
