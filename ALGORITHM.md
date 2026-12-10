# DriveSearch Algorithms & Architecture Reference

DriveSearch is an offline, zero-network semantic video search engine designed for local driving footage, dashcam archives, and autonomous vehicle logs. It operates completely locally without cloud APIs, pre-existing annotations, audio transcripts, or filenames.

This document serves as the master technical specification for DriveSearch. It is organized into three parts:
- **[Part A: Introduction & Functional Overview](#part-a-introduction--functional-overview)**: Purpose, operational philosophy, and end-to-end functionality.
- **[Part B: Architectural Overview & File Map](#part-b-architectural-overview--file-map)**: Module responsibilities, codebase map, directory layout, and component interactions.
- **[Part C: In-Depth Algorithmic & Mathematical Specifications](#part-c-in-depth-algorithmic--mathematical-specifications)**: Exact mathematical formulations, state machines, pseudocode, and benchmark measurements.

---

## Table of Contents

- [Part A: Introduction & Functional Overview](#part-a-introduction--functional-overview)
  - [1. Motivation & Problem Statement](#1-motivation--problem-statement)
  - [2. Core Design Principles](#2-core-design-principles)
  - [3. High-Level Functional Lifecycle](#3-high-level-functional-lifecycle)
- [Part B: Architectural Overview & File Map](#part-b-architectural-overview--file-map)
  - [4. Codebase Module Map](#4-codebase-module-map)
  - [5. Component Interaction Flowchart](#5-component-interaction-flowchart)
  - [6. On-Disk Directory Layout & Data Artifacts](#6-on-disk-directory-layout--data-artifacts)
    - [6.1 Relational-to-Binary Mapping: How Embeddings are Linked to SQLite](#61-relational-to-binary-mapping-how-embeddings-are-linked-to-sqlite)
    - [6.2 Unified Architecture & Dynamic Parquet Extraction](#62-unified-architecture--dynamic-parquet-extraction)
- [Part C: In-Depth Algorithmic & Mathematical Specifications](#part-c-in-depth-algorithmic--mathematical-specifications)
  - [7. Model Foundations: Google SigLIP 2 vs. Standard CLIP](#7-model-foundations-google-siglip-2-vs-standard-clip)
  - [8. Algorithm 1: Video Container Decoding & Deterministic Sampling](#8-algorithm-1-video-container-decoding--deterministic-sampling)
  - [9. Algorithm 2: Image Transformation, SAR Correction & Rotation](#9-algorithm-2-image-transformation-sar-correction--rotation)
  - [10. Algorithm 3: Feature Projection & Float16 Quantization](#10-algorithm-3-feature-projection--float16-quantization)
  - [11. Algorithm 4: Quantization-Compensated Blocked Cosine Scanning](#11-algorithm-4-quantization-compensated-blocked-cosine-scanning)
  - [12. Algorithm 5: Competing Hypothesis Weather Disambiguation](#12-algorithm-5-competing-hypothesis-weather-disambiguation)
    - [12.5 Two-Stage Conjunctive Object Gating (YOLO-World v2)](#125-two-stage-conjunctive-object-gating-yolo-world-v2)
  - [13. Algorithm 6: Dynamic Cutoff & Temporal Segment Clustering](#13-algorithm-6-dynamic-cutoff--temporal-segment-clustering)
  - [14. Algorithm 7: Browser H.264 Proxy Generation & HTTP 206 Streaming](#14-algorithm-7-browser-h264-proxy-generation--http-206-streaming)
    - [14.1 Browser Direct Playback Eligibility](#141-browser-direct-playback-eligibility)
    - [14.2 FFmpeg Proxy Pipeline & Faststart Layout](#142-ffmpeg-proxy-pipeline--faststart-layout)
    - [14.3 HTTP 206 Partial Content Protocol](#143-http-206-partial-content-protocol)
    - [14.4 Architectural Rationale: Why Faststart MP4 Instead of WebM?](#144-architectural-rationale-why-faststart-mp4-instead-of-webm)
  - [15. Algorithm 8: Advisory Locking, Atomic Publication & Orphan Pruning](#15-algorithm-8-advisory-locking-atomic-publication--orphan-pruning)
  - [16. Storage Calculator & Capacity Planning Mathematics](#16-storage-calculator--capacity-planning-mathematics)
  - [17. Numerical Query Walkthrough](#17-numerical-query-walkthrough)
  - [18. Computational Complexity & Empirical Benchmarks](#18-computational-complexity--empirical-benchmarks)
  - [19. Summary of Algorithmic Invariants](#19-summary-of-algorithmic-invariants)
  - [20. Production Server Deployment: In-Memory RAM Caching & NVIDIA A400 GPU](#20-production-server-deployment-in-memory-ram-caching--nvidia-a400-gpu)
    - [20.1 Hardware Profile & Capacity Sizing (250GB RAM + A400)](#201-hardware-profile--capacity-sizing-250gb-ram--a400)
    - [20.2 In-Memory RAM Operation Architecture](#202-in-memory-ram-operation-architecture)
    - [20.3 Operating System & Kernel Page Cache Tuning](#203-operating-system--kernel-page-cache-tuning)
    - [20.4 Production Stack Configuration (Systemd & Nginx)](#204-production-stack-configuration-systemd--nginx)
    - [20.5 Step-by-Step Server Deployment Playbook](#205-step-by-step-server-deployment-playbook)

---

# Part A: Introduction & Functional Overview

## 1. Motivation & Problem Statement

Driving video archives present unique information retrieval challenges:
1. **Lack of Text Metadata**: Dashcam and vehicle telemetry video files contain no speech tracks, OCR tags, or descriptive titles—often named merely by timestamp (e.g., `2026_12_03_114502.mp4`).
2. **Massive Redundancy**: A one-hour 1080p drive generates over $100,000$ video frames, of which $99\%$ depict stationary highways or uniform asphalt. Standard frame-by-frame indexing is computationally wasteful.
3. **Multimodal Visual Ambiguity**: Surface reflections, wet pavement glare, streetlights at night, and overcast gray skies frequently trigger catastrophic false positives in standard vision-language models (e.g., mistaking bright headlights for direct sunshine, or gray daytime overcast for dense fog).
4. **Bandwidth and Privacy Constraints**: Automotive footage frequently captures identifiable license plates, pedestrians, and locations. Uploading multi-gigabyte video archives to cloud perception APIs is privacy-invasive and bandwidth-prohibitive.

**DriveSearch** solves these problems by running entirely on local consumer hardware (Apple Silicon MPS or NVIDIA CUDA GPUs). It indexes footage at deterministic time intervals, quantizes visual representations into half-precision feature shards, applies hypothesis-testing to resolve visual ambiguities, and serves instantaneous browser playback with zero-delay seeking.

---

## 2. Core Design Principles

- **Zero-Network Isolation**: Once model weights (`google/siglip2-base-patch16-224`) and demo media are downloaded, DriveSearch never initiates outbound network connections. All inference, database storage, and web presentation run strictly on loopback (`127.0.0.1`).
- **Deterministic Sampling**: The timestamp and byte sequence of sampled video frames are mathematically invariant across CPU architectures, GPU backends, and container formats. Re-indexing produces identical vectors.
- **100% Search Recall (No Approximate Graphs)**: DriveSearch rejects lossy approximate nearest neighbor (ANN) graphs (e.g., HNSW, IVF) in favor of **exact blocked cosine similarity scans** over memory-mapped Float16 matrices. On modern hardware, scanning tens of thousands of vectors takes under $50\text{ ms}$, eliminating index build times and guaranteeing zero recall drop.
- **Hypothesis-Gated Disambiguation**: Weather and environmental conditions are verified against competing negative distractors using calibrated similarity floors and margins before qualifying for search ranking.
- **Fault-Tolerant Atomic Storage**: Shard generation occurs in isolated UUID directories. Commit operations use SQLite WAL transactions bounded by OS-level advisory locks. Aborted workers leave no corrupted database records or orphaned disk files.

---

## 3. High-Level Functional Lifecycle

```mermaid
flowchart LR
    A["1. Place Video in data/videos/"] --> B["2. Discover & Index (1 FPS)"]
    B --> C["3. Extract Frames & Embed (SigLIP 2)"]
    C --> D["4. Transcode Proxy (if needed) & Publish"]
    D --> E["5. Web / API Search Query"]
    E --> F["6. Exact Scan & Hypothesis Filter"]
    F --> G["7. Temporal Cluster to Event Segments"]
    G --> H["8. Instant Playback via HTTP 206"]
```

1. **Ingestion**: The user places raw media files (`.mp4`, `.webm`, `.mov`, `.mkv`, `.parquet`) into `data/videos/`. Subdirectories are fully supported.
2. **Discovery & Change Detection**: DriveSearch inspects container size, modification timestamp, requested FPS, and model revision. Files already indexed with identical signatures are skipped in milliseconds.
3. **Frame Extraction & Embedding**: PyAV decodes the container sequentially. The system selects the exact frame at each sampling boundary (default 1 frame per second), corrects aspect ratio/rotation, saves a 384px thumbnail, and passes batched frames through Google SigLIP 2 on GPU.
4. **Quantization & Storage**: 768-dimensional visual vectors are normalized in Float32, cast to Float16, and serialized to `embeddings.npy` (1,536 bytes/frame).
5. **Playback Preparation**: If the video is not directly streamable by HTML5 browsers (e.g., WebM, VP9, or non-baseline audio/video codecs), an H.264 MP4 copy with `+faststart` metadata relocation is generated.
6. **Query & Scoring**: Users submit text phrases (e.g., `"A truck on a highway"`, `"heavy snowfall"`, `"clear skies"`). The text is embedded via SigLIP 2, compared against all memory-mapped shards using Float32 SIMD matrix operations, and filtered via weather hypothesis gates.
7. **Temporal Clustering**: Consecutive frames with similarities above an adaptive threshold ($\max - 0.045$) are merged into cohesive event segments, reporting start time, end time, and peak representative frame.
8. **Interactive Playback**: Clicking a result instantly streams the video from its peak timestamp using byte-range requests (`HTTP 206 Partial Content`).

---

# Part B: Architectural Overview & File Map

## 4. Codebase Module Map

The entire backend and frontend of DriveSearch is organized cleanly inside `drivesearch/`:

| File Path | Role | Key Functions & Classes | Algorithmic Responsibilities |
|:---|:---|:---|:---|
| **`drivesearch/config.py`** | System Configuration | `ROOT`, `DATA`, `MODEL_KEY`, `DIM`, `DEFAULT_FPS` | Defines paths, model identifiers, dimensions ($D=768$), and sampling boundaries. |
| **`drivesearch/media.py`** | Video & Audio Decoding | `probe()`, `frames()`, `make_proxy()` | Demuxes video containers via PyAV, computes PTS timebases, steps frame boundaries, corrects SAR/rotation, and transcodes H.264 faststart proxies. |
| **`drivesearch/encoder.py`** | Multimodal Inference | `Encoder`, `_packed()` | Thread-safe SigLIP 2 wrapper. Manages MPS/CUDA/CPU device selection, FP16 execution, eager attention ViT-B vision encoder, and SentencePiece text tokenizer. |
| **`drivesearch/detector.py`** | Open-Vocabulary Detection | `Detector`, `VOCABULARY` | Wraps YOLO-World v2 (`yolov8s-worldv2.pt`), sets driving domain classes, maps person &rarr; pedestrian, and extracts batched object detections. |
| **`drivesearch/indexer.py`** | Pipeline Orchestrator | `discover()`, `index_video()`, `index_library()` | Traverses files, detects signature changes, coordinates image batching across SigLIP 2 and YOLO-World, reuses existing proxies, and delegates publication. |
| **`drivesearch/store.py`** | Persistence & Concurrency | `Store`, `_file_lock()`, `_file_unlock()` | Implements cross-platform advisory file locks (`assets.lock`, `index.lock`), SQLite WAL relational schema (`videos`, `frames`, `detections`), atomic shard publication, and orphan garbage collection. |
| **`drivesearch/weather.py`** | Hypothesis Testing | `weather_intent()`, `weather_prompts()`, `weather_scores()` | Parses query intent using regex, generates positive vs. competing alternative prompt matrices, and gates visual evidence by calibrated floors and margins. |
| **`drivesearch/search.py`** | Search & Clustering Engine | `cosine()`, `merge()`, `search()`, `query_labels()` | Extracts target object labels, memory-mapped Float16 vector loader, blocked 8,192-row SIMD einsum cosine scanner, object detection masking, dynamic library-wide thresholding, and contiguous temporal merging. |
| **`drivesearch/web.py`** | REST API & Web Server | `create_app()`, `MediaResponse` | FastAPI loopback server, asynchronous background indexing worker thread pool, HTTP 206 byte-range streaming, and static SPA asset routing. |
| **`drivesearch/__main__.py`** | Command-Line Interface | `download_model()`, `download_videos()`, `verify_app()`, `benchmark()` | CLI entrypoints for downloading SigLIP 2 and YOLO-World weights, indexing libraries, running empirical benchmarks, and executing automated verification suites. |
| **`drivesearch/static/`** | Web Frontend | `app.js`, `index.html`, `style.css`, `storage-calculator.html` | Pure Vanilla JavaScript / CSS Single Page Application (SPA). Zero external frameworks, responsive dark/light theme, live progress bar, and storage sizing calculator. |

---

## 5. Component Interaction Flowchart

```mermaid
flowchart TD
    subgraph CLI_Web ["Control Interfaces"]
        CLI["CLI Commands (__main__.py)"]
        Browser["Browser UI (app.js)"]
        API["FastAPI Web Layer (web.py)"]
    end

    subgraph Coordination ["Concurrency & Locks (store.py)"]
        IndexLock["index.lock (Exclusive: Indexer)"]
        AssetsLock["assets.lock (Exclusive: Pub, Shared: Search/Stream)"]
        Progress["data/index/progress.json"]
    end

    subgraph CoreEngine ["Two-Stage Hybrid Engine"]
        Media["Media Decoder (media.py)"]
        Enc["SigLIP 2 Encoder (encoder.py)"]
        Det["YOLO-World Detector (detector.py)"]
        Idx["Indexer (indexer.py)"]
        Weath["Weather Rules (weather.py)"]
        Srch["Vector Search & Masking (search.py)"]
    end

    subgraph StorageLayout ["Persistence Layer (Unified)"]
        DB[("metadata.sqlite3 (WAL)<br/>• videos, frames, detections<br/>• annotations")]
        Shards["data/index/shards/<UUID>/<br/>• embeddings.npy (FP16)<br/>• *.jpg (384px thumbs for MP4)<br/>• playback.mp4 (H.264 proxy)"]
        Videos["data/videos/ (MP4, WebM, Parquet)"]
        ModelWeights["data/model/<br/>• SigLIP 2 Base<br/>• YOLO-World v2"]
    end

    CLI --> Idx & Srch
    Browser <--> API
    API --> Idx & Srch
    API -.-> AssetsLock
    Idx -.-> IndexLock & AssetsLock
    Idx --> Media & Enc & Det
    Media --> Videos
    Enc & Det --> ModelWeights
    Idx --> Shards & DB
    Idx --> Progress
    Srch --> Weath & Enc & Det
    Srch --> DB
    Srch -.-> Shards
```

---

## 6. On-Disk Directory Layout & Data Artifacts

DriveSearch decouples vector arrays, thumbnails, and metadata into per-video isolated shards:

```
DriveSearch/
├── data/
│   ├── model/                          # SigLIP 2 safetensors & tokenizer (~1.5 GB)
│   │   ├── config.json
│   │   ├── model.safetensors
│   │   ├── tokenizer.json
│   │   └── ...
│   ├── videos/                         # User footage or demo clips
│   │   └── demo/
│   │       ├── 01-foggy-ljubljana.webm
│   │       └── ...
│   └── index/                          # Search index data
│       ├── metadata.sqlite3            # SQLite database (videos and frames tables)
│       ├── metadata.sqlite3-wal        # Write-Ahead Log
│       ├── assets.lock                 # Advisory lock for asset reads/writes
│       ├── index.lock                  # Advisory lock for indexing concurrency
│       ├── progress.json               # Real-time worker state machine
│       ├── last-successful-index.json  # Manifest of previous successful run
│       └── shards/                     # Sharded storage directories
│           └── <32-char-hex-uuid>/     # Unique shard for each indexed video
│               ├── embeddings.npy      # Float16 array, shape (N, 768), normalized
│               ├── 0.jpg, 1.jpg, ...   # 384px JPEG thumbnails (quality 78)
│               └── playback.mp4        # Faststart H.264 proxy (if source not browser-native)
```

### 6.1 Relational-to-Binary Mapping: How Embeddings are Linked to SQLite

**Source**: `drivesearch/store.py` (`SCHEMA`, `publish()`, `timestamps()`), `drivesearch/search.py` (`search()`)

> **Beginner Guide**: For an intuitive walkthrough with diagrams and analogies explaining how search resolves matches, see [HOW_SEARCH_WORKS.md](./HOW_SEARCH_WORKS.md).

A common architectural pitfall in multimodal retrieval systems is storing embedding vectors directly as binary `BLOB` columns inside relational database rows. Storing millions of 1,536-byte Float16 vectors in SQLite causes catastrophic B-Tree fragmentation, massive Write-Ahead Log (WAL) amplification during indexing, and destroys CPU SIMD cache-line prefetching.

DriveSearch solves this through a **hybrid relational-to-binary architecture**: SQLite manages relational metadata and timestamp timebases, while contiguous on-disk Float16 matrices store visual vectors. The two layers are coupled via an **implicit positional mapping**.

#### 1. The Relational Schema (`metadata.sqlite3`)

```sql
CREATE TABLE videos (
    id              INTEGER PRIMARY KEY,
    path            TEXT NOT NULL UNIQUE,       -- Source path, e.g. "demo/01-foggy-ljubljana.webm"
    shard           TEXT NOT NULL UNIQUE,       -- 32-char UUID, e.g. "c9962a9bcc9b45be947f2d30086c2d91"
    fps             REAL NOT NULL,              -- Sample rate, e.g. 1.0
    duration        REAL NOT NULL,              -- Duration in seconds
    frame_count     INTEGER NOT NULL,           -- Total sampled frames N
    model           TEXT NOT NULL               -- Model key "google/siglip2-base-patch16-224@75de2d5"
);

CREATE TABLE frames (
    video_id        INTEGER NOT NULL REFERENCES videos(id) ON DELETE CASCADE,
    ordinal         INTEGER NOT NULL,           -- Zero-based index 0, 1, 2, ..., N-1
    timestamp_us    INTEGER NOT NULL,           -- Frame presentation time in microseconds
    PRIMARY KEY (video_id, ordinal)
) WITHOUT ROWID;

CREATE TABLE detections (
    video_id        INTEGER NOT NULL REFERENCES videos(id) ON DELETE CASCADE,
    ordinal         INTEGER NOT NULL,           -- Zero-based index matching frames.ordinal
    label           TEXT NOT NULL,              -- Target object label (e.g. "pedestrian", "car")
    count           INTEGER NOT NULL,           -- Number of detected instances in frame
    max_confidence  REAL NOT NULL,              -- Maximum detection confidence score
    PRIMARY KEY (video_id, ordinal, label)
) WITHOUT ROWID;

CREATE INDEX idx_detections_label ON detections(label, video_id, ordinal);
```

#### 2. The Linkage Hierarchy

```
SQLite: videos Table
┌────┬─────────────────────────────────┬──────────────────────────────────┬─────────────┐
│ id │ path                            │ shard (Directory Pointer)        │ frame_count │
├────┼─────────────────────────────────┼──────────────────────────────────┼─────────────┤
│ 1  │ demo/01-foggy-ljubljana.webm    │ c9962a9bcc9b45be947f2d30086c2d91 │ 1559        │
└────┴─────────────────────────────────┴──────────────────────────────────┴─────────────┘
                                                      │
                       Points directly to Shard Directory on disk:
                       data/index/shards/c9962a9bcc9b45be947f2d30086c2d91/
                                                      │
         ┌────────────────────────────────────────────┼────────────────────────────────────────┐
         ▼                                            ▼                                        ▼
┌───────────────────────────────┐           ┌──────────────────┐                     ┌──────────────────┐
│        embeddings.npy         │           │   0.jpg, 1.jpg   │                     │   playback.mp4   │
│   Shape: (1559, 768) Float16  │           │  384px JPEGs     │                     │   H.264 Proxy    │
└───────────────────────────────┘           └──────────────────┘                     └──────────────────┘
         ▲                                            ▲
         │                                            │
         │  Row index i in embeddings.npy             │  Filename i.jpg
         │  corresponds exactly to:                   │  corresponds to:
         │                                            │
         └───────────────────────┬────────────────────┘
                                 │
SQLite: frames & detections      │ Ordinal = i
┌──────────┬─────────┬───────────────────────────┬──────────────┬───────┬────────────┐
│ video_id │ ordinal │ timestamp_us              │ label        │ count │ confidence │
├──────────┼─────────┼───────────────────────────┼──────────────┼───────┼────────────┤
│    1     │    0    │ 0                         │ "car"        │   2   │ 0.88       │ ──► embeddings.npy[0] & 0.jpg
│    1     │    1    │ 1000000 (1.000s)          │ "pedestrian" │   1   │ 0.74       │ ──► embeddings.npy[1] & 1.jpg
│    1     │    2    │ 2000000 (2.000s)          │ "car"        │   4   │ 0.92       │ ──► embeddings.npy[2] & 2.jpg
│   ...    │   ...   │ ...                       │ ...          │  ...  │ ...        │
│    1     │   919   │ 919014000 (919.014s)      │ "car"        │   3   │ 0.91       │ ──► embeddings.npy[919] & 919.jpg
└──────────┴─────────┴───────────────────────────┴──────────────┴───────┴────────────┘
```

#### 3. Two-Level Composite Resolution

The linkage is governed by two invariants:

1. **Level 1 — Video Shard Resolution (`videos.shard` &rarr; Directory)**:
   Every video is allocated an immutable 32-character hexadecimal UUID upon indexing (`shard = uuid4().hex`). SQLite stores this UUID in `videos.shard`. The system resolves the on-disk directory as:
   $$\text{ShardPath} = \text{data/index/shards/} \mathbin{/} \text{videos.shard}$$

2. **Level 2 — Frame Index Invariant (`frames.ordinal` $\equiv$ Matrix Row $\equiv$ File Ordinal)**:
   The zero-based integer `ordinal` ($0 \le i < N$) creates a three-way identity:
   $$\text{Row } i \text{ in } \text{embeddings.npy} \iff \text{Thumbnail } \text{"}i\text{.jpg"} \iff \text{SQLite record where } \text{ordinal} = i$$

#### 4. Code Traceability Across Subsystems

##### A. Publication Phase (`drivesearch/store.py` &rarr; `Store.publish()`)
When frame encoding finishes, the indexer commits metadata inside an atomic SQLite transaction while holding `assets.lock`:
```python
# 1. Upsert video record and obtain internal primary key
video_id = db.execute(
    "INSERT INTO videos (...) VALUES (...) ON CONFLICT(path) DO UPDATE SET ... RETURNING id",
    tuple(row.values()),
).fetchone()[0]

# 2. Map timestamps strictly by sequential ordinal position
db.execute("DELETE FROM frames WHERE video_id = ?", (video_id,))
db.executemany(
    "INSERT INTO frames VALUES (?, ?, ?)",
    ((video_id, ordinal, stamp) for ordinal, stamp in enumerate(timestamps)),
)
```

##### B. Search & Query Resolution (`drivesearch/search.py` &rarr; `search()`)
During queries, vector scanning is decoupled from SQLite to maximize throughput:
```python
for row in db.execute("SELECT * FROM videos WHERE model = ?", (MODEL_KEY,)):
    # 1. Load Float16 array via zero-copy OS memory map (no SQLite deserialization)
    shard_path = store.shards / row["shard"] / "embeddings.npy"
    vectors = np.load(shard_path, mmap_mode="r", allow_pickle=False)
    
    # 2. Compute exact cosine similarity in 8,192-row SIMD blocks
    scores = cosine(vectors, query_embedding)
    
    # 3. Retrieve timestamps ordered by ordinal (array index i corresponds to index i in stamps)
    stamps = store.timestamps(row["id"], db)
    
    # 4. If frame ordinal 919 is the peak match within a cluster:
    best_ordinal = 919
    time_seconds = stamps[best_ordinal] / 1e6
    thumbnail_url = f"/media/{row['id']}/{row['shard']}/frame/{best_ordinal}"
    video_url = f"/media/{row['id']}/{row['shard']}/video"
```

##### C. Media Serving Phase (`drivesearch/web.py` &rarr; `MediaResponse`)
When the browser requests a frame at `/media/1/c9962a9b.../frame/919`:
```python
# 1. Verify that video_id 1 owns shard c9962a9b... in SQLite
row = store.video(video_id=1, shard=shard)
if row:
    source_path = store.source(row)
    if source_path.suffix.lower() == ".parquet":
        # 2a. Dynamic Extraction for Parquets (Zero Disk Overhead)
        stamp = db.execute("SELECT timestamp_us FROM frames WHERE video_id=? AND ordinal=?", (1, 919)).fetchone()
        payload = extract_from_parquet_via_pyarrow(source_path, stamp)
        return Response(content=payload, media_type="image/jpeg")
    else:
        # 2b. O(1) filesystem lookup directly using ordinal 919 for standard videos:
        path = store.shards / shard / f"{ordinal}.jpg"  # -> data/index/shards/.../919.jpg
        return FileResponse(path, media_type="image/jpeg")
```

#### 5. Architectural Trade-Off Analysis

```
========================================================================================================
Evaluation Vector          In-Database BLOBs (Monolithic SQLite)    DriveSearch Sharded Mapping
========================================================================================================
Vector Scan Speed          Slow: Deserializing millions of rows     Ultra-Fast: Memory-mapped binary arrays
                           via SQL cursor creates Python object     feed directly into BLAS vector registers
                           and memory allocation overhead.          at memory bus speed (50-100 GB/s).
Database Size              Bloated: Hundreds of GBs for vector      Compact: SQLite stores only scalar metadata
                           blobs leads to B-Tree rebalancing stalls (~74 KB for 20 videos, <8 MB for 100 hours).
Concurrency Under WAL      High Contention: Bulk vector writes      Zero Contention: SQLite WAL commits small
                           lock readers and bloat WAL checkpoint.   rows in <1 ms; array writes bypass SQL.
Crash Recovery             Vulnerable: Corrupted blob pages can     Isolated: Shards write to temporary UUIDs.
                           compromise the entire database file.     Interrupted runs prune only unlinked folders.
========================================================================================================
```

### 6.2 Unified Architecture & Dynamic Parquet Extraction

DriveSearch employs a **Unified Lightweight Architecture** across all media formats (MP4, WebM, Parquet). Regardless of the container format, metadata is stored in a single unified `metadata.sqlite3` index without relying on heavy BLOB storage. 

For high-resolution dashcam archives packaged as Apache Parquet files (`.parquet`):
1. **Zero Thumbnail Disk Bloat**: The indexer skips generating downscaled `.jpg` thumbnails for Parquet sources.
2. **Dynamic Streaming via PyArrow**: When the frontend requests a specific frame, the backend performs a microsecond timestamp lookup in SQLite and streams the raw JPEG payload directly out of the Parquet container using `pyarrow`. 

This guarantees full-resolution image serving for rigorous manual annotation while maintaining an extremely compact disk footprint.

---

# Part C: In-Depth Algorithmic & Mathematical Specifications

---

## 7. Model Foundations: Google SigLIP 2 vs. Standard CLIP

**Source**: `drivesearch/config.py`, `drivesearch/encoder.py`

DriveSearch employs **Google SigLIP 2 Base** (`google/siglip2-base-patch16-224`, 768-dimensional embedding space, 86M vision parameters, 150M total parameters).

### 7.1 The Sigmoid Loss Formulation
Conventional vision-language models (e.g., OpenAI CLIP) utilize a cross-entropy loss normalized over all elements in a mini-batch via softmax (InfoNCE):

$$\mathcal{L}_{\text{CLIP}} = -\frac{1}{B}\sum_{i=1}^B \log \frac{\exp\left(\tau \cdot \mathbf{x}_i^\top \mathbf{y}_i\right)}{\sum_{j=1}^B \exp\left(\tau \cdot \mathbf{x}_i^\top \mathbf{y}_j\right)}$$

Because the denominator couples every negative sample to the batch composition, CLIP's cosine scores shift dynamically depending on distractor presence.

In contrast, **SigLIP 2 replaces the batch-level softmax with pairwise sigmoid cross-entropy**:

$$\mathcal{L}_{\text{SigLIP}} = -\sum_{i=1}^B \left[ \log \sigma\left(t \cdot \mathbf{x}_i^\top \mathbf{y}_i + b\right) + \sum_{j \neq i} \log \sigma\left(-t \cdot \mathbf{x}_i^\top \mathbf{y}_j - b\right) \right]$$

where $\sigma(z) = \frac{1}{1 + e^{-z}}$, $t$ is a learned temperature, and $b$ is a learned bias.

#### Critical Algorithmic Advantages for Video Retrieval:
1. **Calibrated Absolute Probabilities**: Sigmoid loss treats each image-text pair as an independent binary classification task. As a consequence, cosine scores have calibrated physical meaning, allowing DriveSearch to enforce **static similarity floors** (e.g., $\theta_{\text{floor}} = 0.105$) and **fixed hypothesis margins** (e.g., $\Delta_{\text{margin}} = 0.020$) across diverse video libraries.
2. **Fine-Grained Semantic Discriminability**: Road artifacts, raindrops, and windshield wiper blades produce subtle embedding shifts that are overwhelmed by softmax batch competition but accurately isolated by SigLIP 2's uncoupled sigmoid loss.

### 7.2 Tokenizer & Text Projection
- **Vocabulary**: SentencePiece multilingual vocabulary ($256,000$ tokens).
- **Sequence Length**: Fixed length $L = 64$ with max-length zero-padding and truncation.
- **Pooling**: Layer-normalized pooled text output projected to unit sphere $\mathbb{S}^{767} \subset \mathbb{R}^{768}$.

---

## 8. Algorithm 1: Video Container Decoding & Deterministic Sampling

**Source**: `drivesearch/media.py` (`probe()`, `frames()`)

Video indexing must be completely deterministic: indexing a file multiple times, across different machines or frame rates, must extract the exact same frames and timestamps.

### 8.1 Container vs. Stream Timebase Resolution
Video containers represent time using discrete rational fractions $\frac{\text{num}}{\text{den}}$:
- **PyAV Container Timebase**: Fixed at $\frac{1}{1,000,000}$ (microseconds) via `av.time_base`.
- **Stream Timebase**: Defined per codec track (e.g., $\frac{1}{90,000}$ for MPEG-TS, $\frac{1}{1,000}$ for WebM/Matroska, $\frac{1}{24,000}$ for MP4).

To resolve non-zero stream starts (e.g., dashcam clips split into 3-minute segments with continuing timestamps):

$$\text{origin} = \begin{cases} 
\dfrac{\text{container.start\_time}}{\text{av.time\_base}} & \text{if } \text{container.start\_time} \neq \text{None} \\ 
\text{stream.start\_time} \times \text{stream.time\_base} & \text{otherwise} 
\end{cases}$$

For each decoded frame with presentation timestamp `frame.time` (in seconds):
$$\text{timestamp} = \max\left(0.0, \, \text{frame.time} - \text{origin}\right)$$

```mermaid
sequenceDiagram
    participant Demuxer as PyAV Demuxer
    participant Decoder as Video Stream Decoder
    participant Filter as Sampling Gate
    participant Shard as Disk Shard

    Demuxer->>Decoder: Read Packet (PTS_raw)
    Decoder->>Filter: Decode Frame (frame.time)
    Note over Filter: timestamp = max(0.0, frame.time - origin)
    alt timestamp + 1e-6 < next_sample / fps
        Filter-->>Filter: Drop Frame (Sub-boundary)
    else timestamp + 1e-6 >= next_sample / fps
        Filter->>Shard: Emit Frame (timestamp_us = round(timestamp * 1e6))
        Note over Filter: next_sample = floor((timestamp + 1e-6) * fps) + 1
    end
```

### 8.2 Floating-Point Boundary Stepping
Let $f$ be the sampling rate in frames per second ($\text{MIN\_FPS} = 0.1 \le f \le 10.0 = \text{MAX\_FPS}$). Let $\epsilon = 10^{-6}$ (1 microsecond tolerance).

1. Initialize boundary counter: $k \leftarrow 0$.
2. For each decoded frame with presentation time $t$:
   $$\text{target\_boundary} = \frac{k}{f}$$
   $$\text{If } t + \epsilon < \text{target\_boundary} \implies \text{Skip frame.}$$
3. When $t + \epsilon \ge \text{target\_boundary}$:
   - **Accept frame**: Store ordinal $i$, presentation timestamp $t_{\mu s} = \text{round}(t \times 10^6)$.
   - **Advance boundary**:
     $$k \leftarrow \left\lfloor (t + \epsilon) \cdot f \right\rfloor + 1$$

This avoids cumulative floating-point roundoff errors and ensures identical frame selection regardless of variable frame rate (VFR) container fluctuations.

---

## 9. Algorithm 2: Image Transformation, SAR Correction & Rotation

**Source**: `drivesearch/media.py` (`frames()`)

Dashcam and mobile phone cameras frequently embed non-standard geometries:
1. **Non-Square Pixels (Sample Aspect Ratio $\text{SAR} \neq 1$)**: High-efficiency vehicle cameras often compress $1920\times 1080$ scenes into $1440\times 1080$ storage arrays.
2. **Display Matrix Rotation**: Smartphones and inverted dashcam mounts record video right-side-up via EXIF rotation metadata ($90^\circ, 180^\circ, 270^\circ$).

### 9.1 Normalization Pipeline
Let $(W_{\text{raw}}, H_{\text{raw}})$ be the decoded pixel dimensions.

1. **Calculate Anamorphic Display Width**:
   $$W_{\text{display}} = W_{\text{raw}} \times \text{SAR}, \quad \text{where } \text{SAR} = \frac{\text{stream.sample\_aspect\_ratio.num}}{\text{stream.sample\_aspect\_ratio.den}}$$

2. **Isotropic Downscaling Factor** (constrained to maximum dimension of $384\text{ pixels}$):
   $$s = \min\left(1.0, \, \frac{384}{\max(W_{\text{display}}, \, H_{\text{raw}})}\right)$$
   $$W_{\text{target}} = \max\left(1, \, \text{round}(W_{\text{display}} \cdot s)\right), \quad H_{\text{target}} = \max\left(1, \, \text{round}(H_{\text{raw}} \cdot s)\right)$$

3. **Bicubic Resampling & Rotation**:
   The frame is resampled to $(W_{\text{target}}, H_{\text{target}})$ via PIL bicubic interpolation. If rotation angle $\theta \in \{90, 180, 270\}$ is present in stream side data, it is rotated prior to encoding:
   $$I_{\text{clean}} = \text{Rotate}\left(\text{Resize}(I_{\text{raw}}, (W_{\text{target}}, H_{\text{target}})), \, \theta\right)$$

4. **Dual Output Generation**:
   - **Thumbnail**: Compressed as JPEG quality 78, saved directly to disk as `data/index/shards/<uuid>/<ordinal>.jpg`.
   - **Vision Input**: Converted to RGB PyTorch tensor, normalized by SigLIP mean and variance:
     $$\mu = [0.5, 0.5, 0.5], \quad \sigma = [0.5, 0.5, 0.5]$$
     $$I_{\text{tensor}} = \frac{I_{\text{clean}} / 255.0 - \mu}{\sigma} \in \mathbb{R}^{3 \times 224 \times 224}$$

---

## 10. Algorithm 3: Feature Projection & Float16 Quantization

**Source**: `drivesearch/encoder.py` (`Encoder`), `drivesearch/indexer.py` (`index_video()`)

### 10.1 Vision Encoder Inference
Frames are batched in groups of $B$ (default $B = 24$). Given image batch $\mathbf{X} \in \mathbb{R}^{B \times 3 \times 224 \times 224}$:

$$\mathbf{Z}_{\text{proj}} = \text{SigLIP2VisionModel}(\mathbf{X}) \in \mathbb{R}^{B \times 768}$$

The feature vectors are explicitly normalized in Float32 precision along the embedding dimension:

$$\mathbf{u}_i = \frac{\mathbf{z}_i}{\|\mathbf{z}_i\|_2} = \frac{\mathbf{z}_i}{\sqrt{\sum_{j=1}^{768} z_{i,j}^2 + \epsilon_{\text{norm}}}}$$

where $\mathbf{u}_i \in \mathbb{S}^{767}$ (the 767-dimensional unit sphere).

### 10.2 Storage Representation
Vectors are concatenated for the full video and cast to half-precision Float16:

$$\mathbf{V}_{\text{shard}} = \text{cast}_{\text{float16}}\left( \begin{bmatrix} \mathbf{u}_0 \\ \mathbf{u}_1 \\ \vdots \\ \mathbf{u}_{N-1} \end{bmatrix} \right) \in \mathbb{R}^{N \times 768}$$

Serialized directly to disk as an uncompressed NumPy `.npy` binary:
$$\text{File Size} = 128 \text{ bytes (header)} + (N \times 768 \times 2) \text{ bytes}$$

---

## 11. Algorithm 4: Quantization-Compensated Blocked Cosine Scanning

**Source**: `drivesearch/search.py` (`cosine()`)

### 11.1 Quantization Norm Drift
In Float16, the machine epsilon is $\epsilon_{\text{fp16}} \approx 9.77 \times 10^{-4}$. After casting unit vector $\mathbf{u} \in \mathbb{S}^{767}$ to Float16, its Euclidean norm drifts:

$$\|\mathbf{u}_{\text{fp16}}\|_2 = \sqrt{\sum_{j=1}^{768} (\mathbf{u}_j + \delta_j)^2} \approx 1.0 \pm 0.0025$$

If similarity is computed via raw dot product $\mathbf{u}_{\text{fp16}} \cdot \mathbf{q}$, this norm drift introduces systematic errors of up to $\pm 0.003$ in cosine space—large enough to corrupt calibrated margin decisions ($\Delta_{\text{margin}} = 0.015$).

### 11.2 Chunked Block Einsum with Dynamic Normalization
To achieve exact Float32 precision without loading entire video libraries into memory, DriveSearch processes vectors in contiguous blocks of $C = 8,192$ rows using memory-mapped views (`mmap_mode="r"`).

```mermaid
flowchart LR
    DiskNpy["embeddings.npy (Float16)"] --> MMap["np.load(mmap_mode='r')"]
    MMap --> BlockChunk["Slice Block [start : start + 8192]"]
    BlockChunk --> Cast32["Cast Block to Float32"]
    Cast32 --> Einsum["Row Norms via Einsum: sqrt(sum(V_ij * V_ij))"]
    Cast32 --> Matmul["Matrix Multiply: Block @ Query.T"]
    Einsum & Matmul --> Divide["Divide: Matmul / Row_Norms"]
    Divide --> Clip["Clip to [-1.0, 1.0]"]
    Clip --> ScoreMatrix["scores[start:stop]"]
```

#### Mathematical Steps for Block $b = [start, stop)$:
Let $\mathbf{B} = \mathbf{V}_{start:stop} \in \mathbb{R}^{K \times 768}$, where $K \le 8,192$.
Let $\mathbf{Q} \in \mathbb{R}^{M \times 768}$ be the matrix of $M$ L2-normalized query vectors.

1. **Cast to Float32**:
   $$\mathbf{B}_{32} = \text{cast}_{\text{float32}}(\mathbf{B})$$

2. **Compute Exact Row Norms via SIMD Einsum**:
   Using `np.einsum("ij,ij->i", B, B)` calculates squared sums along CPU vector registers without allocating a transposed copy:
   $$\mathbf{n}_i = \sqrt{\sum_{j=1}^{768} B_{i,j}^2}, \quad \text{for } i \in [0, K-1]$$

3. **Matrix Multiplication**:
   $$\mathbf{P} = \mathbf{B}_{32} \cdot \mathbf{Q}^\top \in \mathbb{R}^{K \times M}$$

4. **Normalized Ratio & Range Clamping**:
   $$S_{i,m} = \min\left(1.0, \, \max\left(-1.0, \, \frac{P_{i,m}}{\mathbf{n}_i \cdot \|\mathbf{Q}_m\|_2}\right)\right)$$

This guarantees mathematical equivalence to Float32 inference while maintaining the Float16 on-disk footprint.

---

## 12. Algorithm 5: Competing Hypothesis Weather Disambiguation

**Source**: `drivesearch/weather.py`

### 12.1 The Vision-Language Weather Failure Mode
Multimodal foundation models match concepts using global image embeddings. In driving footage, this creates severe failure modes:
- **Overcast Day vs. Fog**: Both feature low-contrast gray skies. Standard models often score gray skies higher for "fog" than true misty roads.
- **Headlights vs. Sunshine**: Nighttime headlights or wet road glare project strongly onto "bright sun" feature directions.
- **Wet Roads vs. Snow**: Wet black asphalt reflecting a white cloudy sky resembles slush and snow patches.

DriveSearch solves this through **Competing Hypothesis Testing** based on mutually exclusive reference prompt sets.

```mermaid
graph TD
    UserQuery["Query (e.g. 'A red truck on a sunny road')"] --> Intent["weather_intent() Regex Engine"]
    Intent --> Cond{"Condition Detected?"}
    Cond -- "clear / sunny / fog / snow / rain" --> CheckNeg{"Negated or Object?<br/>e.g. 'not rain', 'fog lights'"}
    CheckNeg -- "Yes" --> Fallback["Standard Single-Prompt Cosine Search"]
    CheckNeg -- "No" --> HypothesisGen["Generate Prompts: Positives + Competing Alternatives"]

    subgraph BatchInference ["Batch GPU Inference (weather_prompts)"]
        HypothesisGen --> P_pos["Positive Hypotheses R_C (e.g. 3 prompts)"]
        HypothesisGen --> P_alt["Competing Alternatives A_C (e.g. 15 prompts)"]
        HypothesisGen --> P_query["Original User Query (if compound)"]
    end

    P_pos & P_alt & P_query --> CosineEngine["Exact Blocked Cosine Scan"]
    CosineEngine --> MaxPos["S_pos = max(Cosine(v, R_C))"]
    CosineEngine --> MaxAlt["S_alt = max(Cosine(v, A_C))"]

    subgraph DecisionGating ["Hypothesis Decision Gate (weather_scores)"]
        MaxPos & MaxAlt --> GateCheck{"S_pos >= floor<br/>AND<br/>S_pos - S_alt >= margin"}
        GateCheck -- "Fail" --> Reject["Score = -Infinity (Excluded)"]
        GateCheck -- "Pass" --> Accept{"Is Standalone?<br/>e.g. 'sunny' vs 'red truck'"}
        Accept -- "Standalone" --> ScorePos["Score = S_pos"]
        Accept -- "Compound" --> ScoreQuery["Score = Cosine(v, UserQuery)"]
    end
```

### 12.2 Regular Expression Intent Extraction
The query is analyzed by `weather_intent()`:
1. **Term Mapping**:
   $$\text{TERMS} = \begin{cases}
   \text{clear} & \text{clear (blue)? skies} \mid \text{clear weather} \mid \text{clear visibility} \\
   \text{sunny} & \text{sunny} \mid \text{sunshine} \mid \text{bright/direct sunlight} \\
   \text{fog} & \text{fog/foggy} \mid \text{mist/misty} \\
   \text{snow} & \text{snow/snowy/snowing/snowfall} \\
   \text{rain} & \text{rain/rainy/raining/rainfall}
   \end{cases}$$

2. **Negation Filter**: If preceded by `\b(not|no|without|non)[\s-]+`, the match is disqualified.
3. **Compound Object Filter**: If followed by vehicle accessories (e.g., `fog lights`, `snow tires`, `snow chains`), the match is disqualified.
4. **Disjunction Filter**: If bounded by `... or ...` with another weather condition (e.g., `rain or snow`), weather filtering is bypassed to avoid suppressing valid multi-target hits.

### 12.3 Mathematical Gating Equations
Let $R_C$ be the set of reference prompts for condition $C$, and let $A_C$ be the union of reference prompts for all competing conditions assigned to $C$:

$$S_{\text{pos}}(v) = \max_{p \in R_C} \text{Cosine}(v, \mathbf{e}(p))$$
$$S_{\text{competing}}(v) = \max_{a \in A_C} \text{Cosine}(v, \mathbf{e}(a))$$

A frame embedding $v$ satisfies the weather hypothesis if and only if:

$$\text{Eligible}(v) = \left(S_{\text{pos}}(v) \ge \theta_{\text{floor}}\right) \land \left(S_{\text{pos}}(v) - S_{\text{competing}}(v) \ge \Delta_{\text{margin}}\right)$$

The final score assigned to candidate frame $v$ is:

$$S_{\text{final}}(v) = \begin{cases} 
S_{\text{pos}}(v) & \text{if Eligible}(v) \land \text{is\_standalone} \\ 
\text{Cosine}(v, \mathbf{e}(q)) & \text{if Eligible}(v) \land \neg\text{is\_standalone} \\ 
-\infty & \text{otherwise} 
\end{cases}$$

### 12.4 Calibrated Rule Matrix (`RULES`)

```
========================================================================================================
Condition   Positive Prompts   Competing Condition Sets Evaluated             Floor (θ)   Margin (Δ)
========================================================================================================
clear       3 reference text   poor_daylight, fog, snow, rain, overcast,       0.105       0.020
                               water, graphics
sunny       3 reference text   poor_daylight, snow, rain, water, graphics      0.100       0.015
fog         4 reference text   sunny, clear, snow, rain, clear_night, graphics 0.105       0.025
snow        6 reference text   fog, rain, clear, sunny, overcast, graphics     0.075       0.015
rain        5 reference text   fog, snow, clear, sunny, overcast, night,       0.105       0.025
                               graphics
========================================================================================================
```

*Note on `graphics` prompt set*: Prompts such as `"a solid red screen, a monochromatic title card or transition with no scenery"` serve as negative distractors that prevent editing fades and camera title cards from scoring as valid weather scenes.

### 12.5 Two-Stage Conjunctive Object Gating (YOLO-World v2)

**Source**: `drivesearch/detector.py` (`Detector`, `VOCABULARY`), `drivesearch/search.py` (`query_labels()`, `search()`)

#### 1. The Attribute Dominance Failure Mode
Single-vector visual representations (including SigLIP 2 and OpenAI CLIP) project an entire $224\times 224$ image canvas into a single point on the unit sphere $\mathbb{S}^{767}$. In dashcam footage, background atmospheric elements (e.g. rain droplets on glass, dark overcast clouds, wet reflective asphalt) occupy up to $90\%$ of the visual pixels. Consequently, in compound queries such as `"pedestrian in rain"`:
- The environmental "rain" component accounts for the vast majority of vector cosine similarity ($\approx 0.104\text{--}0.120$).
- If no frame in the dataset contains both entities simultaneously, pure rain scenes with zero pedestrians score high enough to beat unrelated scenes and pass the library-wide cutoff.

DriveSearch eliminates these false positives using a **Two-Stage Hybrid Architecture**: an open-vocabulary object detector (**YOLO-World v2**, `yolov8s-worldv2.pt`) runs alongside SigLIP 2 during indexing, extracting discrete physical bounding boxes into SQLite.

```mermaid
graph TD
    Query["User Query (e.g. 'pedestrian in rain')"] --> Parser["Query Parser"]
    Parser --> Weather["weather_intent() &rarr; condition='rain'"]
    Parser --> Nouns["query_labels() &rarr; labels=['pedestrian']"]
    Parser --> SigText["SigLIP 2 Text Embedding (1, 768)"]

    subgraph TwoStageEvaluation ["Two-Stage Evaluation per Video"]
        SigText --> CosineScan["Pass 1: Blocked SIMD Cosine Similarity"]
        Weather --> WeatherGate["Weather Hypothesis Gate (scores[:, -1])"]
        CosineScan --> WeatherGate

        Nouns --> SqliteGate["SQLite Detections Lookup:<br/>SELECT ordinal FROM detections<br/>WHERE video_id = ? AND label = 'pedestrian'"]
        WeatherGate & SqliteGate --> Mask["Conjunctive Masking:<br/>scores[~matching_ordinals] = -Infinity"]
        Mask --> Top["Global Top Score & Dynamic Cutoff Calculation"]
    end

    Top --> Output["Ranked Hits: Guaranteed to contain verified physical pedestrians!"]
```

#### 2. Domain Vocabulary & Semantic Normalization
`drivesearch/detector.py` sets an open-vocabulary class list:
```python
VOCABULARY = [
    "pedestrian", "person", "car", "truck", "bus", "bicycle",
    "motorcycle", "traffic light", "stop sign", "dog",
    "traffic cone", "police car", "ambulance", "fire truck"
]
```
During detection, natural language synonyms are canonically mapped: detections of class `"person"` automatically normalize to `"pedestrian"`, ensuring queries for *"pedestrians"*, *"persons"*, or *"people"* seamlessly trigger the same physical bounding box gate.

#### 3. Conjunctive Masking Equation
Let $\mathcal{L}_{\text{query}} = \text{query\_labels}(q) \subseteq \text{VOCABULARY}$.
For video frame $v$ at ordinal $i$:

$$S_{\text{gated}}(v_i) = \begin{cases} 
S_{\text{final}}(v_i) & \text{if } \mathcal{L}_{\text{query}} = \emptyset \\ 
S_{\text{final}}(v_i) & \text{if } \forall l \in \mathcal{L}_{\text{query}}: \text{Detections}(v_i, l) \ge 1 \\ 
-\infty & \text{otherwise} 
\end{cases}$$

#### 4. High-Throughput SQLite Set Intersection
Rather than inspecting bounding boxes in Python loops, candidate frame ordinals are retrieved via an indexed SQL query:
```sql
SELECT ordinal FROM detections 
WHERE video_id = ? AND label IN ('pedestrian', 'car')
GROUP BY ordinal 
HAVING COUNT(DISTINCT label) = 2;
```
If a video contains rain but zero pedestrians, all its frames evaluate to $-\infty$. The global maximum $S_{\text{top}}$ remains unpolluted, and the system honestly reports **0 results** when compound targets do not physically exist.

---

## 13. Algorithm 6: Dynamic Cutoff & Temporal Segment Clustering

**Source**: `drivesearch/search.py` (`merge()`, `search()`)

### 13.1 Library-Wide Dynamic Cutoff
Raw similarity scores vary according to query specificity: broad queries (e.g., `"car"`) yield higher peak similarities ($\approx 0.22$) than detailed compound queries (e.g., `"A green bicycle passing a red mailbox"`, peak $\approx 0.12$).

Rather than enforcing an arbitrary static cutoff, DriveSearch calculates an adaptive threshold relative to the best match in the entire video library:

$$S_{\text{top}} = \max_{v \in \text{AllVideos}} S(v)$$
$$\text{Cutoff} = \begin{cases} 
S_{\text{top}} - 0.045 & \text{if user minimum threshold is None} \\ 
\text{user\_minimum} & \text{otherwise} 
\end{cases}$$

Frames with score $< \text{Cutoff}$ are pruned before clustering.

### 13.2 Contiguous Temporal Merging
If a vehicle appears for 8 seconds at 1 FPS, returning 8 individual results degrades user experience. DriveSearch groups contiguous matching frames into coherent event segments.

Let $O = \{o_0, o_1, \dots, o_{k-1}\}$ be the sorted indices of frames passing the cutoff in video $V$.
Let $t(o)$ be the timestamp of frame $o$ in microseconds.

The maximum allowed temporal gap is:
$$\Delta t_{\text{max}} = \frac{1.75 \times 10^6}{\text{fps}} \text{ microseconds} \quad \left(1.75 \text{ seconds at } 1 \text{ FPS}\right)$$

```mermaid
stateDiagram-v2
    [*] --> StartCluster: First Qualifying Frame (o_0)
    StartCluster --> InspectNext: first = peak = last = o_0
    
    InspectNext --> ExpandCluster: Next frame o_i == last + 1 AND timestamp(o_i) - timestamp(last) <= max_gap
    ExpandCluster --> UpdatePeak: If score(o_i) > score(peak)
    UpdatePeak --> InspectNext: peak = o_i, last = o_i
    ExpandCluster --> InspectNext: last = o_i
    
    InspectNext --> EmitCluster: Next frame o_i > last + 1 OR timestamp(o_i) - timestamp(last) > max_gap
    EmitCluster --> StartCluster: Yield (first, last, peak), first = peak = last = o_i
    
    InspectNext --> EndEmit: End of Frames
    EndEmit --> [*]: Yield final (first, last, peak)
```

#### Output Event Tuple:
For each emitted segment $S$:
- **`start`**: $t(o_{\text{first}}) \times 10^{-6}$ (seconds)
- **`end`**: $t(o_{\text{last}}) \times 10^{-6}$ (seconds)
- **`time`**: $t(o_{\text{peak}}) \times 10^{-6}$ (seconds, the exact moment shown to user)
- **`score`**: $S(o_{\text{peak}})$
- **`thumbnail`**: `/media/{video_id}/{shard}/frame/{o_peak}`
- **`video`**: `/media/{video_id}/{shard}/video`

---

## 14. Algorithm 7: Browser H.264 Proxy Generation & HTTP 206 Streaming

**Source**: `drivesearch/media.py` (`make_proxy()`), `drivesearch/web.py` (`MediaResponse`)

### 14.1 Browser Direct Playback Eligibility
HTML5 `<video>` elements cannot natively seek through arbitrary WebM, VP9, AVI, or non-baseline MP4 containers without buffering or stuttering. A video is certified for direct browser playback without transcoding if and only if:

$$\text{Direct} = \begin{cases}
\text{True} & \text{if } \text{suffix} \in \{\text{.mp4}, \text{.m4v}\} \land \text{codec} = \text{"h264"} \land \text{pix\_fmt} \in \{\text{"yuv420p"}, \text{"yuvj420p"}\} \\
& \quad \land \forall a \in \text{audio}: \text{codec}(a) \in \{\text{"aac"}, \text{"mp3"}\} \land |\text{video\_streams}| = 1 \\
\text{False} & \text{otherwise}
\end{cases}$$

### 14.2 FFmpeg Proxy Pipeline & Faststart Layout
When $\text{Direct} = \text{False}$, DriveSearch spawns an optimized FFmpeg process to create `playback.mp4`:

```bash
ffmpeg -hide_banner -nostdin -loglevel error -y \
  -i input.webm \
  -map 0:v:0 -map 0:a:0? \
  -vf "scale=w='min(iw,1920)':h='min(ih,1080)':force_original_aspect_ratio=decrease:force_divisible_by=2,setsar=1" \
  -c:v libx264 -preset veryfast -crf 23 -pix_fmt yuv420p -threads 4 \
  -c:a aac -ac 2 \
  -movflags +faststart \
  playback.mp4
```

#### The Faststart Atom Relocation:
In standard MP4 files, the `moov` atom (metadata index containing sample offsets `stco`/`co64` and time-to-sample tables `stts`) is written at the **end** of the file after the `mdat` (raw media data) atom. This forces browsers to download the entire file before playback can begin.

The `-movflags +faststart` flag repositions `moov` ahead of `mdat`:

```
Standard MP4 Layout:     [ ftyp ] [       mdat (hundreds of megabytes)       ] [ moov ]
Faststart MP4 Layout:    [ ftyp ] [ moov ] [       mdat (raw frames)                  ]
                                    └── Enables immediate byte-range seeking from frame 0
```

### 14.3 HTTP 206 Partial Content Protocol
When seeking to timestamp $T$, the browser sends an HTTP Range header:
```http
GET /media/1/c9962a9bcc9b45be947f2d30086c2d91/video HTTP/1.1
Range: bytes=1048576-2097151
```

DriveSearch wraps Starlette's `FileResponse` inside `MediaResponse`:
1. Acquires a shared lock on `assets.lock` (`LOCK_SH`).
2. Reads the requested byte range directly from disk.
3. Responds with:
   ```http
   HTTP/1.1 206 Partial Content
   Content-Range: bytes 1048576-2097151/424741424
   Content-Length: 1048576
   Content-Type: video/mp4
   ```
4. Releases the shared lock upon stream completion.

### 14.4 Architectural Rationale: Why Faststart MP4 Instead of WebM?

DriveSearch supports WebM sources for ingestion, but mandates an H.264 MP4 proxy with `+faststart` for browser streaming whenever a video is not natively streamable. There are four critical engineering reasons for this architecture:

#### 1. Seeking Architecture: MP4 Sample Tables vs. WebM `Cues`
When a user clicks a search result at timestamp **15m 19s (second 919.014)**, the browser must immediately convert that timestamp into an exact byte offset (e.g., *"fetch bytes 120,500,000 to 122,000,000"*).

```
Faststart MP4 Container Layout:
┌────────────────────┬────────────────────────────────────────────────────────┐
│  moov atom (Index) │  mdat atom (Raw Video Packets)                         │
└────────────────────┴────────────────────────────────────────────────────────┘
  ▲
  └── Located at BYTE 0: Browser downloads this ~50 KB table once on initial probe.
      It immediately knows the exact byte offset for every keyframe in the entire file.
```

- **MP4 with `+faststart`**: The `moov` atom contains complete sample offset tables (`stco`/`co64`) and time-to-sample tables (`stts`). Because `-movflags +faststart` positions `moov` at byte 0, the browser downloads the index in **1 millisecond**. It can seek to any second across a 30-minute drive in a single HTTP 206 byte-range request.
- **WebM (Matroska / EBML format)**: WebM stores seek indexes in an element called **`Cues`**. In many WebM encoders (including default Wikimedia Commons files), `Cues` are either stored at the very **end** of the file, sparse, or omitted entirely. When a browser attempts to seek into a WebM file without upfront cues, it must sequentially scan through EBML `Cluster` headers, causing multi-second seek lag, buffering spinners, or restarting playback from second 0.

#### 2. Universal Browser Compatibility (The Safari & Mobile Problem)
- **Safari on macOS and iOS**: Apple devices have historically had inconsistent native WebM container support. Even on newer versions of macOS/iOS where WebM video plays, HTTP byte-range seeking (`HTTP 206 Partial Content`) on WebM in Safari is notoriously fragile and often fails to seek reliably.
- **H.264 (AVC) + AAC inside MP4**: Universally supported by **100% of browsers and operating systems** (Chrome, Safari, Edge, Firefox, iPhone, iPad, Android). Standardizing on H.264/AAC ensures the UI functions identically across any desktop, tablet, or smartphone connected to the local network.

#### 3. Dedicated Silicon Hardware Acceleration
Instant scrubbing and playback require decoding on dedicated GPU silicon, not CPU software:
- **H.264 Hardware Decoders**: Present in virtually every silicon chip manufactured in the last 15 years (Intel QuickSync, Apple VideoToolbox, NVIDIA NVDEC, AMD VCN, Qualcomm Adreno). A 1080p H.264 stream decodes in under **2 milliseconds** with near-zero CPU and battery consumption.
- **WebM / VP9 / AV1**: Many laptop, virtualized, or mobile devices lack dedicated silicon decoders for VP8 or specific VP9 profiles, falling back to software CPU decoding (e.g., `libvpx`), which causes frame drops, fan noise, and stutter during seeking.

#### 4. The Smart Bypass: Zero Transcoding for Compliant Sources
DriveSearch does not re-encode every video. As implemented in `drivesearch/media.py` (`probe()`):
```python
direct = (
    path.suffix.lower() in {".mp4", ".m4v"}
    and video.codec_context.name == "h264"
    and video.codec_context.pix_fmt in {"yuv420p", "yuvj420p"}
    and all(s.codec_context.name in {"aac", "mp3"} for s in audio)
    and len(container.streams.video) == 1
)
```
If source footage is already encoded in **H.264 + AAC MP4**:
- `direct` evaluates to `True`.
- **Zero transcoding is performed**, saving disk space and indexing time.
- The web server streams the original source file directly!

Transcoding is an automatic fallback reserved exclusively for formats that browsers cannot reliably seek through (WebM, VP9, MKV, AVI, ProRes).

#### 5. Comparative Architectural Matrix

```
========================================================================================================
Evaluation Dimension       Faststart H.264 MP4 Proxy                Native WebM (VP8/VP9/Opus)
========================================================================================================
Seek Index Location        Guaranteed at Byte 0 (moov atom)         Often at end of file or missing (Cues)
Byte-Range Seek Latency    Instant (< 5 ms via single HTTP 206)     Unreliable (multi-second cluster scan)
Safari & iOS Support       100% Native & Robust                     Inconsistent / Flaky range seeking
Hardware Decoding          Universal dedicated GPU silicon          Often falls back to software CPU decode
Transcoding Overhead       Only created when source is non-MP4      Source kept untouched
========================================================================================================
```

---

## 15. Algorithm 8: Advisory Locking, Atomic Publication & Orphan Pruning

**Source**: `drivesearch/store.py` (`Store`)

### 15.1 Cross-Platform Advisory File Locking
To prevent race conditions between background indexing workers, search queries, and active video streaming:
- **POSIX/macOS**: Uses `fcntl.flock(handle, mode)`.
- **Windows**: Invokes Win32 kernel API `LockFileEx` / `UnlockFileEx` via Python `ctypes`.

```
Lock Type     Handle         Mode       Scope
-----------------------------------------------------------------------------------------
Worker Lock   index.lock     EXCLUSIVE  Prevents concurrent indexers (CLI vs Web UI).
Assets Lock   assets.lock    EXCLUSIVE  Acquired when writing SQLite metadata or deleting shards.
Assets Lock   assets.lock    SHARED     Acquired during search queries and video streaming.
```

### 15.2 Atomic Shard Publication Protocol
```mermaid
sequenceDiagram
    participant Worker as Indexer Worker
    participant ShardDir as data/index/shards/UUID/
    participant Lock as assets.lock
    participant SQLite as metadata.sqlite3 (WAL)

    Worker->>ShardDir: Generate thumbnails (*.jpg)
    Worker->>ShardDir: Write embeddings.npy
    Worker->>ShardDir: Write playback.mp4 (if needed)
    Note over Worker: File generation complete. Now publish.
    Worker->>Lock: Acquire EXCLUSIVE lock (_file_lock)
    Worker->>SQLite: BEGIN IMMEDIATE TRANSACTION
    Worker->>SQLite: Check for existing path record
    alt Video already indexed
        Worker->>SQLite: Fetch previous shard UUID
    end
    Worker->>SQLite: INSERT OR REPLACE INTO videos (...) RETURNING id
    Worker->>SQLite: DELETE FROM frames WHERE video_id = id
    Worker->>SQLite: INSERT INTO frames (video_id, ordinal, timestamp_us) VALUES (...)
    Worker->>SQLite: COMMIT TRANSACTION
    alt Old Shard Existed
        Worker->>ShardDir: shutil.rmtree(data/index/shards/OLD_UUID)
    end
    Worker->>Lock: Release EXCLUSIVE lock (_file_unlock)
```

### 15.3 Interrupted Worker Detection & Garbage Collection
If an indexer process is abruptly killed (power failure, SIGKILL):
1. **Detection**: `store.read_progress()` attempts non-blocking acquisition of `index.lock` (`LOCK_EX | LOCK_NB`). If acquisition succeeds while `progress.json` reports `"state": "running"`, the state is safely marked `"state": "interrupted"`.
2. **Orphan Pruning**: On the next indexing run, `store.prune()` scans `data/index/shards/`:
   $$\mathcal{S}_{\text{disk}} = \{d.\text{name} \mid d \in \text{shards.iterdir}(), \, d.\text{is\_dir}()\}$$
   $$\mathcal{S}_{\text{db}} = \{r[0] \mid r \in \text{SELECT shard FROM videos}\}$$
   $$\mathcal{S}_{\text{orphans}} = \mathcal{S}_{\text{disk}} \setminus \mathcal{S}_{\text{db}}$$
   $$\forall s \in \mathcal{S}_{\text{orphans}}: \text{shutil.rmtree}(s)$$

This guarantees zero disk leaks from aborted runs.

---

## 16. Storage Calculator & Capacity Planning Mathematics

**Source**: `drivesearch/static/storage-calculator.html`

The exact equations governing storage overhead for video library planning:

### 16.1 Fundamental Variables
- $H$: Library duration in hours.
- $T_{\text{sec}} = H \times 3,600$: Total video seconds.
- $f$: Sampling rate in FPS (default $f = 1.0$).
- $N_{\text{frames}} = \lceil T_{\text{sec}} \cdot f \rceil$: Total sampled frames.
- $D = 768$: Embedding dimensions.
- $B_{\text{float16}} = 2\text{ bytes}$: IEEE 754 Float16 width.

### 16.2 Storage Breakdown Equations

1. **Vector Embedding Payload**:
   $$\text{Bytes}_{\text{vectors}} = N_{\text{frames}} \times D \times B_{\text{float16}} + 128 \times N_{\text{videos}}$$
   $$\text{At } 1 \text{ FPS} \implies 1,536 \text{ bytes/frame} \approx 5.27 \text{ MiB per hour}$$

2. **Thumbnail Storage (JPEG q=78, max 384px)**:
   Empirical mean size for 384px road scenes: $\bar{S}_{\text{jpg}} \approx 12.38 \text{ KiB} = 12,680\text{ bytes}$.
   $$\text{Bytes}_{\text{thumbnails}} = N_{\text{frames}} \times \bar{S}_{\text{jpg}} \approx 43.5 \text{ MiB per hour at 1 FPS}$$

3. **SQLite B-Tree Footprint**:
   $$\text{Bytes}_{\text{sqlite}} = 20,480 \text{ (base DB pages)} + (N_{\text{videos}} \times 256) + (N_{\text{frames}} \times 24)$$
   $$\text{At } 1 \text{ FPS} \implies \approx 84.4 \text{ KiB per hour}$$

4. **H.264 Playback Proxy Overhead** (only for non-browser-native containers):
   Target CRF 23 at $1080\text{p}30$ yields bitrate $R_{\text{proxy}} \approx 2.5 \text{ Mbps} = 312.5 \text{ KiB/s}$.
   $$\text{Bytes}_{\text{proxy}} = T_{\text{sec}} \times 320,000 \text{ bytes/s} \approx 1.098 \text{ GiB per hour}$$

5. **Static Model Weights**:
   $$\text{Bytes}_{\text{model}} = 1,535,212,390 \text{ bytes} \approx 1.43 \text{ GiB (one-time)}$$

```
========================================================================================
Component                  Per Frame             Per Hour (1 FPS)     Per 100 Hours
========================================================================================
Vector Embeddings          1,536 bytes           5.27 MiB             527 MiB
JPEG Thumbnails            ~12.4 KiB             ~43.5 MiB            ~4.25 GiB
SQLite Frames Metadata     24 bytes              ~84.4 KiB            ~8.2 MiB
----------------------------------------------------------------------------------------
Total Index Footprint      ~13.9 KiB             ~48.8 MiB            ~4.78 GiB
========================================================================================
H.264 Playback Proxy       N/A                   ~1.10 GiB            ~110 GiB (if WebM)
Original Source Video      N/A                   Variable             Variable
========================================================================================
```

---

## 17. Numerical Query Walkthrough

To illustrate the mathematical flow during execution, consider the query:
$$q = \text{"Wet pavement and rain while driving"}$$

### Step 1: Intent Extraction
1. `weather_intent(q)` scans $q$:
   - Matches: `"rain"` (group `rain`).
   - Negations checked: None (`"Wet pavement and..."`).
   - Accessories checked: None.
   - Disjunction checked: None.
   - Result: `condition = "rain"`, `standalone = False` (query contains additional words `"wet pavement"`, `"while driving"`).

### Step 2: Batch Text Encoding
1. `weather_prompts("rain", query=q)` constructs $K = 20$ prompts:
   - 5 Positive Reference Prompts ($R_{\text{rain}}$).
   - 14 Competing Alternative Prompts ($A_{\text{rain}}$: fog, snow, clear, sunny, overcast, night, graphics).
   - 1 Compound Query Prompt ($q$).
2. SigLIP 2 encodes the 20 text prompts into Float32 matrix $\mathbf{Q} \in \mathbb{R}^{20 \times 768}$ in $\mathbf{26.2\text{ ms}}$ on CUDA.

### Step 3: Exact Cosine Scanning
For video shard `demo/02-rainy-drive-in-matanzas.webm` ($N = 62\text{ frames}$):
1. `embeddings.npy` loaded via `mmap_mode="r"`.
2. Block matrix multiplication computes similarity matrix $\mathbf{S} \in \mathbb{R}^{62 \times 20}$.
3. For frame ordinal 7 ($t = 7.007\text{s}$):
   $$S_{\text{pos}} = \max(S_{7, 0:5}) = 0.1612$$
   $$S_{\text{competing}} = \max(S_{7, 5:19}) = 0.1284$$
   $$\text{Margin} = S_{\text{pos}} - S_{\text{competing}} = 0.1612 - 0.1284 = 0.0328$$

### Step 4: Rule Gating
From `RULES["rain"]`: $\theta_{\text{floor}} = 0.105$, $\Delta_{\text{margin}} = 0.025$.
- Check 1: $S_{\text{pos}} (0.1612) \ge 0.105 \implies \mathbf{True}$.
- Check 2: $\text{Margin} (0.0328) \ge 0.025 \implies \mathbf{True}$.
- Frame 7 is **Eligible**.
- Since $\text{standalone} = \text{False}$, score is set to prompt index 19 (the full query $q$):
  $$S_{\text{final}}[7] = S_{7, 19} = 0.1612$$

### Step 5: Clustering
Qualifying frames in `02-rainy-drive-in-matanzas.webm` are clustered:
- Frames 2 through 12 have scores $\ge \text{cutoff}$.
- Ordinals are consecutive ($2, 3, 4, \dots, 12$) with timestamp gap $\Delta t = 1.0\text{s} \le 1.75\text{s}$.
- Cluster merged into single hit: $[T_{\text{start}}=2.007\text{s}, \, T_{\text{end}}=12.007\text{s}]$.
- Peak frame ordinal is $7$ with score $0.1612$.
- Result returned to UI in **$72.9\text{ ms}$**.

---

## 18. Computational Complexity & Empirical Benchmarks

### 18.1 Asymptotic Complexity

```
========================================================================================================
Stage                  Algorithm / Primitive            Time Complexity       Space Complexity
========================================================================================================
Sampling & Decoding    PyAV sequential packet demux      O(T_total * FPS)      O(1) buffer (384px)
Feature Extraction     SigLIP 2 ViT-B/16 (24-batch)      O(N_frames * L_vit)   O(B * 768) VRAM
Float16 Serialization  Direct binary array write        O(N_frames * D)       O(N_frames * 768) disk
Cosine Similarity      Blocked Matrix Multiply + Einsum  O(N_total * D * M)    O(C * D) = O(8192 * 768)
Hypothesis Gating      Vectorized max along axis         O(N_total * K_prompts)O(N_total)
Temporal Merging       Single-pass contiguous cluster   O(N_candidates)       O(N_candidates)
========================================================================================================
```

### 18.2 Empirical Benchmarks
Measured on **NVIDIA RTX A1000 Laptop GPU** (4GB VRAM), Intel Core (24 logical threads), Windows 11:

```
========================================================================================
Metric                                                   Measured Value
========================================================================================
Indexed Video Count                                      20 demo clips
Indexed Frame Count                                      3,520 frames (1 FPS, 58.6 min)
Raw Video Footprint                                      1.688 GB
Quantized Embeddings Footprint (Float16)                 5.41 MB (1,536 bytes/frame)
JPEG Thumbnails Footprint                                43.6 MB
SQLite Metadata Footprint                                73.7 KB
----------------------------------------------------------------------------------------
Cold Start Query (Model Load + SafeTensors Allocation)   3,985 ms
Warm Text Encoding (1 to 20 Prompts on CUDA)             26.2 ms median (32.3 ms p95)
Exact Vector Scan & Clustering (3,520 Vectors)           47.8 ms median (64.6 ms p95)
Total Warm Search Latency                                72.9 ms median (96.0 ms p95)
========================================================================================
```

---

## 19. Summary of Algorithmic Invariants

1. **Zero Approximation**: All searches perform exact Float32 cosine scans over Float16 quantized arrays. No ANN graph construction (HNSW, IVF) is used, guaranteeing 100% recall.
2. **Deterministic Reproducibility**: Given an identical video file, frame extraction boundaries and timestamps remain byte-for-byte identical across all architectures.
3. **Hypothesis Neutrality**: Visual evidence for weather conditions is subjected to competing alternative prompt tests, eliminating glare, overcast, and title card false positives.
4. **Crash-Safe Publication**: Indexing operations commit atomically via SQLite WAL transactions and advisory file locks, ensuring power losses or process interruptions leave no inconsistent data or orphan disk shards.

---

## 20. Production Server Deployment: In-Memory RAM Caching & NVIDIA A400 GPU

This chapter specifies the production deployment architecture for high-throughput, low-latency video search on enterprise server hardware configured with **250 GB of system RAM** and an **NVIDIA A400 GPU (4 GB VRAM)**.

### 20.1 Hardware Profile & Capacity Sizing (250GB RAM + A400)

```mermaid
graph TB
    subgraph ServerHardware ["Target Server Architecture"]
        RAM["250 GB System RAM<br/>(DDR4/DDR5: 50-100 GB/s bandwidth)"]
        GPU["NVIDIA A400 PCIe GPU<br/>(4 GB GDDR6, 96 GB/s, 50W TDP)"]
        NVMe["NVMe SSD Storage<br/>(Raw Videos, Proxies & Backups)"]
        CPU["Multi-Core Host CPU<br/>(AVX-512 / AVX2 SIMD Einsum)"]
    end

    subgraph MemoryMapping ["In-Memory Operation Strategy"]
        RAMDisk["RAM Page Cache / tmpfs<br/>100% of embeddings.npy kept in RAM"]
        VRAMAlloc["VRAM Allocation:<br/>• 1.5 GB SigLIP 2 FP16 Weights<br/>• 0.35 GB CUDA Context<br/>• 0.05 GB Text Query Tensors<br/>• ~2.1 GB Free Headroom"]
    end

    NVMe -->|One-time boot load| RAMDisk
    RAMDisk <-->|Zero disk I/O, mmap scan| CPU
    GPU <-->|Query Encoding (22ms)| CPU
    VRAMAlloc -.-> GPU
    RAMDisk -.-> RAM
```

#### Memory Sizing: 250 GB RAM
Each frame embedding requires exactly $1,536\text{ bytes}$ ($768 \text{ dimensions} \times 2 \text{ bytes Float16}$). With 250 GB of system memory:

$$\text{Capacity}_{\text{vectors}} = \frac{220 \times 10^9 \text{ bytes}}{1,536 \text{ bytes/frame}} \approx 143,229,000 \text{ frames}$$

At the default sampling rate of $1.0\text{ FPS}$:
$$\text{Max Library Duration in RAM} = \frac{143,229,000 \text{ seconds}}{3,600} \approx \mathbf{39,785 \text{ hours}} \quad (\approx \mathbf{4.54 \text{ years of continuous video}})$$

```
========================================================================================
Library Size (at 1 FPS)    Total Frames      Vector Footprint in RAM   Percentage of 250 GB
========================================================================================
100 Hours                  360,000           527 MiB                   0.21%
1,000 Hours                3,600,000         5.15 GiB                  2.06%
5,000 Hours                18,000,000        25.75 GiB                 10.30%
10,000 Hours               36,000,000        51.50 GiB                 20.60%
25,000 Hours               90,000,000        128.75 GiB                51.50%
40,000 Hours               144,000,000       206.00 GiB                82.40%
========================================================================================
```

Even for a massive enterprise library of $10,000\text{ hours}$, the entire vector index occupies only **$51.5\text{ GB}$**, leaving nearly $200\text{ GB}$ of RAM free for the Linux operating system, SQLite query cache, and web server buffers.

#### GPU Sizing: NVIDIA A400 (4 GB VRAM)
The NVIDIA A400 is an Ampere-based low-profile workstation GPU (768 CUDA cores, 24 Gen 3 Tensor Cores, 4 GB GDDR6 on a 64-bit bus delivering $96\text{ GB/s}$, $50\text{W}$ max power).

DriveSearch’s **Google SigLIP 2 Base** (`google/siglip2-base-patch16-224`) model allocates:
- **Model Parameters (Float16 weights)**: $1,500\text{ MB}$ ($1.43\text{ GiB}$).
- **PyTorch CUDA Context & Runtime**: $\approx 350\text{ MB}$.
- **Text Query Embedding Batch** ($K=1\text{ to }24\text{ prompts}$, sequence length 64): $\approx 25\text{ MB}$.
- **Image Indexing Batch** ($B=24\text{ frames}$, $224\times 224$ pixels): $\approx 450\text{ MB}$.
- **Total VRAM Footprint during Search**: **$\approx 1.88\text{ GB}$** out of $4.0\text{ GB}$ available.
- **Available Headroom**: **$\approx 2.12\text{ GB}$** ($53\%$ free VRAM).

The A400's 4 GB memory ceiling is therefore structurally protected against out-of-memory (OOM) errors during inference.

---

### 20.2 In-Memory RAM Operation Architecture

To guarantee that queries execute at physical memory bandwidth ($50\text{--}100\text{ GB/s}$) rather than NVMe speed ($3\text{--}7\text{ GB/s}$) or spinning disk speed ($150\text{ MB/s}$), DriveSearch supports two zero-code-change in-memory deployment topologies:

#### Strategy A: Kernel Page Cache Pre-Warming (Recommended)
`search.py` loads vector shards using memory-mapped files:
```python
vectors = np.load(path, mmap_mode="r", allow_pickle=False)
```
In Linux, memory-mapped files are backed directly by the kernel's unified page cache. With 250 GB of RAM, the kernel can keep every byte of `embeddings.npy` in RAM indefinitely without eviction.

1. **Pre-Warming**: On server boot or application startup, a background process sequentially reads all `embeddings.npy` files:
   ```bash
   # Touch every page into Linux page cache
   find /var/drivesearch/data/index/shards -name "embeddings.npy" -exec cat {} + > /dev/null
   ```
2. **Result**: Subsequent `np.load(..., mmap_mode="r")` calls trigger **zero disk page faults**. Matrix multiplications (`block @ query.T`) read directly from host DDR RAM channels at memory speed.

#### Strategy B: Dedicated `tmpfs` RAM-Disk Shard Mount
For systems requiring an ironclad guarantee that vector shards never touch disk during queries:
1. Mount a $100\text{ GB}$ `tmpfs` volume in RAM:
   ```bash
   sudo mkdir -p /dev/shm/drivesearch-shards
   sudo mount -t tmpfs -o size=100G,mode=0755 tmpfs /dev/shm/drivesearch-shards
   ```
2. Link the index shards directory to the RAM disk:
   ```bash
   ln -s /dev/shm/drivesearch-shards /var/drivesearch/data/index/shards
   ```
3. Keep persistent backups on NVMe using an atomic `rsync` sync script upon shard publication.

---

### 20.3 Operating System & Kernel Page Cache Tuning

Apply the following production parameters to `/etc/sysctl.d/99-drivesearch.conf` on the 250 GB server:

```ini
# /etc/sysctl.d/99-drivesearch.conf

# Discourage the kernel from reclaiming memory-mapped file pages
vm.vfs_cache_pressure = 10

# Avoid swapping vector pages under all circumstances
vm.swappiness = 1

# Allow millions of concurrent memory-mapped shard files
vm.max_map_count = 2000000

# Optimize dirty page flush writeback for shard publishing
vm.dirty_background_ratio = 5
vm.dirty_ratio = 10

# Increase socket backlog for high concurrent search traffic
net.core.somaxconn = 4096
net.ipv4.tcp_max_syn_backlog = 4096

# Enable TCP BBR congestion control for fast video segment delivery
net.core.default_qdisc = fq
net.ipv4.tcp_congestion_control = bbr
```

Apply immediately with:
```bash
sudo sysctl --system
```

---

### 20.4 Production Stack Configuration (Systemd & Nginx)

In a server environment, DriveSearch runs as a systemd-managed daemon behind an Nginx reverse proxy providing TLS termination, client authentication, and HTTP/2 range streaming.

```mermaid
flowchart LR
    Client["Browser / Mobile Client"] -->|HTTPS (Port 443)| Nginx["Nginx Reverse Proxy<br/>• TLS Termination<br/>• HTTP Range Pass-Through<br/>• Gzip Off for MP4/JPEG"]
    Nginx -->|HTTP (127.0.0.1:8765)| Uvicorn["FastAPI / Uvicorn Server<br/>(drivesearch.web:app)"]
    Uvicorn --> SigLIP["SigLIP 2 on NVIDIA A400<br/>(CUDA FP16 Text Encoder)"]
    Uvicorn --> MMap["RAM Vector Scan<br/>(250 GB RAM Page Cache)"]
```

#### 1. Systemd Service Unit (`/etc/systemd/system/drivesearch.service`)

```ini
[Unit]
Description=DriveSearch In-Memory Video Search Service
After=network.target nvidia-persistenced.service
Wants=nvidia-persistenced.service

[Service]
Type=simple
User=drivesearch
Group=drivesearch
WorkingDirectory=/var/drivesearch
Environment="PATH=/var/drivesearch/.venv/bin:/usr/local/cuda/bin:/usr/bin"
Environment="DRIVESEARCH_DATA=/var/drivesearch/data"
Environment="DRIVESEARCH_DEVICE=cuda"
Environment="CUDA_VISIBLE_DEVICES=0"
Environment="HF_HUB_OFFLINE=1"
Environment="TOKENIZERS_PARALLELISM=false"

# Warm up memory-mapped embeddings into Linux Page Cache before serving
ExecStartPre=/bin/sh -c 'find /var/drivesearch/data/index/shards -name "embeddings.npy" -exec cat {} + > /dev/null 2>&1 || true'

# Launch Uvicorn with single worker to serialize GPU inference cleanly
ExecStart=/var/drivesearch/.venv/bin/python -m uvicorn drivesearch.web:app \
  --host 127.0.0.1 \
  --port 8765 \
  --workers 1 \
  --log-level info \
  --no-access-log

Restart=always
RestartSec=3
LimitNOFILE=65536
LimitMEMLOCK=infinity

[Install]
WantedBy=multi-user.target
```

#### 2. Nginx Reverse Proxy Configuration (`/etc/nginx/sites-available/drivesearch`)

```nginx
server {
    listen 443 ssl http2;
    server_name drivesearch.internal.example.org;

    ssl_certificate /etc/ssl/certs/drivesearch.crt;
    ssl_certificate_key /etc/ssl/private/drivesearch.key;
    ssl_protocols TLSv1.2 TLSv1.3;
    ssl_ciphers HIGH:!aNULL:!MD5;

    # Maximum upload size for video ingestion
    client_max_body_size 50G;

    # Disable buffering and compression for video streaming
    proxy_buffering off;
    proxy_http_version 1.1;

    # CRITICAL: Preserve byte-range requests for instant video seeking
    proxy_set_header Range $http_range;
    proxy_set_header If-Range $http_if_range;

    location / {
        proxy_pass http://127.0.0.1:8765;
        proxy_set_header Host $host;
        proxy_set_header X-Real-IP $remote_addr;
        proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
        proxy_set_header X-Forwarded-Proto $scheme;

        # Disable gzip on media endpoints to avoid breaking byte offsets
        location ~* \.(mp4|webm|jpg|jpeg)$ {
            proxy_pass http://127.0.0.1:8765;
            gzip off;
            expires 30d;
            add_header Cache-Control "public, no-transform";
        }
    }
}
```

---

### 20.5 Step-by-Step Server Deployment Playbook

#### Phase 1: OS & NVIDIA Driver Installation (Ubuntu 24.04 LTS / Debian 12)
```bash
# Update base system
sudo apt-get update && sudo apt-get upgrade -y
sudo apt-get install -y build-essential git curl ffmpeg libavcodec-dev libavformat-dev libavutil-dev

# Install NVIDIA driver and CUDA 12 for NVIDIA A400
sudo apt-get install -y nvidia-driver-550-server nvidia-utils-550-server
sudo nvidia-smi --persistence-mode=1

# Verify NVIDIA A400 is detected with 4GB VRAM
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
```

#### Phase 2: Create Service User and Deploy Code
```bash
# Create dedicated unprivileged service user
sudo useradd -r -m -d /var/drivesearch -s /bin/bash drivesearch
sudo -u drivesearch git clone https://github.com/drivesearch/drivesearch.git /var/drivesearch
cd /var/drivesearch

# Create Python 3.12 virtual environment
sudo -u drivesearch python3.12 -m venv .venv
sudo -u drivesearch .venv/bin/pip install --upgrade pip wheel
sudo -u drivesearch .venv/bin/pip install -r requirements.txt
```

#### Phase 3: Pre-Download Model Weights & Pre-Warming Script
```bash
# Download SigLIP 2 model weights locally
sudo -u drivesearch .venv/bin/python -m drivesearch download-model

# Create a dedicated memory-warming script
sudo -u drivesearch tee scripts/warm_ram.py << 'EOF'
import time
from pathlib import Path
import numpy as np

shards = Path("/var/drivesearch/data/index/shards")
print("Pre-warming vector shards into RAM...")
t0 = time.perf_counter()
total_bytes = 0
count = 0
for npy in shards.rglob("embeddings.npy"):
    arr = np.load(npy, mmap_mode="r")
    _ = arr.sum()  # Read every byte to force kernel page-in
    total_bytes += arr.nbytes
    count += 1
dt = time.perf_counter() - t0
print(f"Warmed {count} shards ({total_bytes / (1024**2):.1f} MiB) into RAM in {dt:.3f}s ({total_bytes / dt / (1024**2):.1f} MiB/s)")
EOF
```

#### Phase 4: Enable and Start Services
```bash
# Register and start systemd service
sudo cp /var/drivesearch/scripts/drivesearch.service /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable --now drivesearch.service

# Check status and verify CUDA binding
sudo systemctl status drivesearch.service
curl -s http://127.0.0.1:8765/api/status | jq .
```

#### Phase 5: Verification on Server
Execute the automated test suite and benchmark on the NVIDIA A400:
```bash
# Run unit tests
sudo -u drivesearch .venv/bin/python -m unittest discover -s tests -v

# Run verification against the live model on CUDA
sudo -u drivesearch .venv/bin/python -m drivesearch verify --demo

# Run the official benchmark
sudo -u drivesearch .venv/bin/python -m drivesearch benchmark
```

Expected output on NVIDIA A400 with 250 GB RAM:
- **Text Encoder Warm Latency**: $\approx 22\text{--}28\text{ ms}$
- **Exact Memory-Mapped RAM Scan**: $\approx 15\text{--}40\text{ ms}$ (zero disk page faults)
- **Total Search Response Time**: **$\approx 45\text{--}70\text{ ms}$** end-to-end

