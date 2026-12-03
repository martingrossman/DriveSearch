# DriveSearch Algorithms & Mathematical Foundations

DriveSearch is an offline, zero-network semantic video search engine. It relies on a deterministic indexing pipeline, memory-mapped vector similarity scanning, competing hypothesis testing for weather recognition, and temporal segment clustering.

This document describes the algorithms, mathematical formulations, and data structures implemented across `drivesearch/`.

---

## Table of Contents

1. [Architecture Overview](#1-architecture-overview)
2. [Algorithm 1: Deterministic Frame Sampling & Normalization](#2-algorithm-1-deterministic-frame-sampling--normalization)
3. [Algorithm 2: Feature Extraction & Float16 Quantization](#3-algorithm-2-feature-extraction--float16-quantization)
4. [Algorithm 3: Quantization-Compensated Exact Cosine Similarity](#4-algorithm-3-quantization-compensated-exact-cosine-similarity)
5. [Algorithm 4: Competing Hypothesis Weather Disambiguation](#5-algorithm-4-competing-hypothesis-weather-disambiguation)
6. [Algorithm 5: Dynamic Cutoff & Temporal Segment Merging](#6-algorithm-5-dynamic-cutoff--temporal-segment-merging)
7. [Algorithm 6: Concurrency, Shard Publication & Pruning](#7-algorithm-6-concurrency-shard-publication--pruning)
8. [Complexity & Performance Summary](#8-complexity--performance-summary)

---

## 1. Architecture Overview

```mermaid
flowchart TD
    subgraph OfflineIndexing ["Offline Indexing Pipeline"]
        RawVideo["Input Video"] --> Probe["Container Probe (Duration, Start, Timebase)"]
        Probe --> Sample["Deterministic Frame Sampler (FPS Boundaries)"]
        Sample --> Transform["Aspect Ratio (SAR) & Rotation Normalization"]
        Transform --> Thumbnails["JPEG Thumbnails (Max 384px, Quality 78)"]
        Transform --> VisionEncoder["SigLIP 2 Vision Encoder (Eager, FP16)"]
        VisionEncoder --> Quantize["L2 Normalization & FP16 Quantization"]
        Quantize --> ShardWriter["Write embeddings.npy & Publish to SQLite"]
    end

    subgraph OnlineSearch ["Online Query Pipeline"]
        Query["User Text Query"] --> IntentClassifier{"Weather Intent Classifier?"}
        IntentClassifier -- "Standard Query" --> TextEncoder["Encode Query Vector (1, 768)"]
        IntentClassifier -- "Weather Intent" --> BatchEncoder["Encode Target & Competing Hypotheses"]
        
        TextEncoder --> ScanEngine["Exact Cosine Scan (Memory-Mapped FP16 &rarr; FP32)"]
        BatchEncoder --> ScanEngine
        
        ScanEngine --> HypothesisFilter["Hypothesis Margin & Floor Filter"]
        HypothesisFilter --> Threshold["Dynamic Cutoff (Top - 0.045)"]
        Threshold --> TemporalMerge["Temporal Segment Clustering & Peak Tracking"]
        TemporalMerge --> RankedResults["Ranked Hit List with Timestamps"]
    end
```

---

## 2. Algorithm 1: Deterministic Frame Sampling & Normalization

**Source**: `drivesearch/media.py` (`probe()`, `frames()`)

### 2.1 Timebase & Timestamp Calculation
Video containers (MP4, WebM, MOV) store presentation timestamps (PTS) in container or stream-specific timebases. To guarantee deterministic sampling independent of decoding speed or seeking behavior:

$$\text{origin} = \begin{cases} \frac{\text{container.start\_time}}{\text{av.time\_base}} & \text{if container.start\_time is defined} \\ \text{stream.start\_time} \times \text{stream.time\_base} & \text{otherwise} \end{cases}$$

For each decoded packet frame:
$$\text{timestamp} = \max\left(0.0, \, \text{frame.time} - \text{origin}\right)$$

### 2.2 Boundary Step Condition
Given sampling rate $f_{\text{target}}$ (default 1.0 FPS), a frame is selected if and only if it crosses the next target boundary:

$$\text{timestamp} + \epsilon \ge \frac{\text{next\_sample}}{f_{\text{target}}}, \quad \epsilon = 10^{-6}$$

Upon acceptance, the next boundary is advanced:
$$\text{next\_sample} = \left\lfloor (\text{timestamp} + \epsilon) \cdot f_{\text{target}} \right\rfloor + 1$$

The timestamp is stored in microseconds:
$$t_{\mu s} = \text{round}(\text{timestamp} \times 10^6)$$

### 2.3 Pixel Aspect Ratio (SAR) & Downscaling
To prevent distortion on non-square pixel footage (e.g., anamorphic dashcams) and normalize input sizes:

$$\text{display\_width} = \text{frame.width} \times \text{SAR}$$

$$\text{scale} = \min\left(1.0, \, \frac{384}{\max(\text{display\_width}, \, \text{frame.height})}\right)$$

$$\text{target\_width} = \max(1, \, \text{round}(\text{display\_width} \cdot \text{scale})), \quad \text{target\_height} = \max(1, \, \text{round}(\text{frame.height} \cdot \text{scale}))$$

If camera rotation metadata is present ($90^\circ, 180^\circ, 270^\circ$), bicubic rotation is applied before passing images to JPEG compression and the vision encoder.

---

## 3. Algorithm 2: Feature Extraction & Float16 Quantization

**Source**: `drivesearch/encoder.py` (`Encoder`)

### 3.1 Model Architecture
DriveSearch uses **Google SigLIP 2 Base** (`google/siglip2-base-patch16-224`):
- Patch size: $16 \times 16$
- Resolution: $224 \times 224$ pixels
- Embedding dimension: $D = 768$
- Attention implementation: Eager attention (enabling direct compatibility with Apple Silicon MPS, NVIDIA CUDA, and CPU fallbacks).

### 3.2 Projected Feature Normalization
For image batch $X$ of size $B$:
$$Z = \text{Model.get\_image\_features}(X) \in \mathbb{R}^{B \times D}$$

The features are projected and L2-normalized in Float32 precision:
$$\hat{Z}_i = \frac{Z_i}{\|Z_i\|_2} = \frac{Z_i}{\sqrt{\sum_{j=1}^D Z_{i,j}^2}}$$

### 3.3 Storage Quantization
To minimize storage overhead, normalized vectors are cast to IEEE 754 Float16 before serialization:
$$\tilde{Z} = \text{cast}_{\text{float16}}(\hat{Z}) \in \mathbb{R}^{B \times 768}$$

Storage requirement:
$$\text{Payload per frame} = 768 \times 2 \text{ bytes} = 1,536 \text{ bytes} \approx 5.27 \text{ MiB per hour at 1 FPS}$$

---

## 4. Algorithm 3: Quantization-Compensated Exact Cosine Similarity

**Source**: `drivesearch/search.py` (`cosine()`)

### 4.1 Quantization Drift Problem
Casting a normalized Float32 vector to Float16 alters its Euclidean length:
$$\|\tilde{z}\|_2 \neq 1.0 \quad (\text{typically } 0.998 \le \|\tilde{z}\|_2 \le 1.002)$$

Assuming $\|\tilde{z}\|_2 = 1.0$ causes cosine scores to drift and corrupts margin-based hypothesis testing.

### 4.2 Exact Compensation Equation
DriveSearch calculates exact cosine similarity in Float32 without disk re-quantization. Let $V \in \mathbb{R}^{N \times 768}$ be the memory-mapped matrix of $N$ video frames, and $Q \in \mathbb{R}^{M \times 768}$ be $M$ query vectors.

1. **Float32 Matrix Product**:
   $$P = V_{\text{float32}} \cdot Q_{\text{float32}}^T \in \mathbb{R}^{N \times M}$$

2. **Dynamically Calculated Vector Norms**:
   $$\|V_i\|_2 = \sqrt{\sum_{j=1}^D V_{i,j}^2}, \quad \|Q_k\|_2 = \sqrt{\sum_{j=1}^D Q_{k,j}^2}$$

3. **Compensated Normalization**:
   $$\text{sim}(V_i, Q_k) = \frac{P_{i,k}}{\|V_i\|_2 \cdot \|Q_k\|_2}$$

4. **Range Clamping**:
   $$S_{i,k} = \text{clip}\left(\text{sim}(V_i, Q_k), \, -1.0, \, 1.0\right)$$

Because $V$ is memory-mapped (`mmap_mode="r"`), scanning 10,000+ frames executes in tens of milliseconds with zero heap-allocation overhead.

---

## 5. Algorithm 4: Competing Hypothesis Weather Disambiguation

**Source**: `drivesearch/weather.py` (`weather_intent()`, `weather_scores()`)

### 5.1 Motivation
Standard vision-language models frequently misclassify road conditions due to surface reflections, wet glare, and nighttime contrast:
- Overcast daytime roads match "fog" prompts.
- Nighttime streetlights match "sunshine" prompts.
- Wet pavement matches "snow" prompts.

DriveSearch resolves this using **Competing Hypothesis Margin Testing**.

### 5.2 Intent Extraction
Query phrase $q$ is parsed using regular expressions:
1. **Negation Suppression**: Matches preceded by `not`, `no`, `without`, `non-` are discarded.
2. **Object Exclusion**: Matches followed by specific nouns (e.g., `fog lights`, `snow chains`, `snow tires`) are discarded.
3. **Alternative OR Disqualification**: Disjunctive queries (e.g., `rain or snow`) bypass weather filtering to preserve user intent.

### 5.3 Competing Hypotheses Formulation
For an active weather condition $C \in \{\text{clear}, \text{sunny}, \text{fog}, \text{snow}, \text{rain}\}$:
- $R_C$: Positive reference prompt set (size $K_{\text{pos}}$).
- $A_C$: Competing alternative prompt set composed from conflicting weather classes (size $K_{\text{alt}}$).

```mermaid
graph LR
    subgraph Positives ["Target Condition Prompts (R_C)"]
        P1["Prompt 1: Blue sky, dry road, clear visibility"]
        P2["Prompt 2: Bright midday sunshine, distinct shadows"]
    end

    subgraph Alternatives ["Competing Alternative Prompts (A_C)"]
        A1["Prompt A: Dense fog, reduced visibility"]
        A2["Prompt B: Heavy snowfall, white snowbanks"]
        A3["Prompt C: Falling rain, wet windshield, wipers"]
        A4["Prompt D: Monochromatic red/dark transition screen"]
    end

    Frame["Candidate Video Frame"] --> DotPos["Max Cosine over R_C &rarr; Score_pos"]
    Frame --> DotAlt["Max Cosine over A_C &rarr; Score_alt"]
    Positives --> DotPos
    Alternatives --> DotAlt

    DotPos --> Gate{"Eligible?<br/>Score_pos >= Floor<br/>AND<br/>(Score_pos - Score_alt) >= Margin"}
    DotAlt --> Gate
    Gate -- "Yes" --> Accept["Rank by Score_pos (or Full Query)"]
    Gate -- "No" --> Reject["Score = -Infinity"]
```

### 5.4 Decision Gate & Margin Rules
For frame embedding $v$:
$$S_{\text{pos}}(v) = \max_{p \in R_C} \text{Cosine}(v, p)$$
$$S_{\text{competing}}(v) = \max_{a \in A_C} \text{Cosine}(v, a)$$

A frame is declared **eligible** if and only if:
$$\text{Eligible}(v) = \left(S_{\text{pos}}(v) \ge \theta_{\text{floor}}\right) \land \left(S_{\text{pos}}(v) - S_{\text{competing}}(v) \ge \Delta_{\text{margin}}\right)$$

$$\text{FinalScore}(v) = \begin{cases} S_{\text{pos}}(v) & \text{if Eligible}(v) \land \text{is\_standalone} \\ \text{Cosine}(v, q) & \text{if Eligible}(v) \land \neg\text{is\_standalone} \\ -\infty & \text{otherwise} \end{cases}$$

### 5.5 Calibrated Rule Parameters

| Condition | Competing Classes Checked | $\theta_{\text{floor}}$ | $\Delta_{\text{margin}}$ |
|:---|:---|:---:|:---:|
| **`clear`** | poor daylight, fog, snow, rain, overcast, water, graphics | $0.105$ | $0.020$ |
| **`sunny`** | poor daylight, snow, rain, water, graphics | $0.100$ | $0.015$ |
| **`fog`** | sunny, clear, snow, rain, clear night, graphics | $0.105$ | $0.025$ |
| **`snow`** | fog, rain, clear, sunny, overcast, graphics | $0.075$ | $0.015$ |
| **`rain`** | fog, snow, clear, sunny, overcast, night, graphics | $0.105$ | $0.025$ |

*(Note: The `graphics` alternative rejects title cards, blank screens, and editing transitions).*

---

## 6. Algorithm 5: Dynamic Cutoff & Temporal Segment Merging

**Source**: `drivesearch/search.py` (`merge()`, `search()`)

### 6.1 Dynamic Cutoff
To prevent low-confidence noise when the library contains no strong matches:
$$S_{\text{top}} = \max_{\text{all frames}} S_{i}$$
$$\text{cutoff} = S_{\text{top}} - 0.045$$

Frames with score $< \text{cutoff}$ are immediately excluded from candidate sets.

### 6.2 Temporal Adjacency Merging
Instead of returning multiple nearly identical frames from the same 5-second driving clip, contiguous frames are clustered into a unified segment $[T_{\text{start}}, T_{\text{end}}]$.

Let $t_1, t_2, \dots, t_k$ be the timestamps of qualifying frames in a single video. Two adjacent qualifying frames $i$ and $i+1$ belong to the same segment if:

$$t_{i+1} - t_i \le \Delta t_{\text{max}}, \quad \Delta t_{\text{max}} = \max\left(2.5 \text{ seconds}, \, \frac{2.2}{\text{fps}}\right)$$

### 6.3 Peak Tracking
For each merged cluster $C = \{o_{\text{start}}, \dots, o_{\text{end}}\}$:
$$o_{\text{best}} = \arg\max_{o \in C} S(o)$$

The segment hit reports:
- **`start`**: $t(o_{\text{start}})$
- **`end`**: $t(o_{\text{end}})$
- **`time`**: $t(o_{\text{best}})$ (the representative timestamp)
- **`score`**: $S(o_{\text{best}})$ (cosine similarity of peak frame)
- **`thumbnail`**: Thumbnail path for ordinal $o_{\text{best}}$

```mermaid
gantt
    title Temporal Clustering Example (fps=1.0, max_gap=2.5s)
    dateFormat X
    axisFormat %s s

    section Frame Scores
    Frame 10 (score=0.14)  :milestone, 10, 10
    Frame 11 (score=0.17*) :milestone, 11, 11
    Frame 12 (score=0.15)  :milestone, 12, 12
    Frame 13 (score=0.13)  :milestone, 13, 13
    Frame 25 (score=0.16*) :milestone, 25, 25

    section Merged Segments
    Segment A (start=10s, peak=11s, end=13s) :active, 10, 13
    Segment B (start=25s, peak=25s, end=25s) :crit, 25, 25
```

---

## 7. Algorithm 6: Concurrency, Shard Publication & Pruning

**Source**: `drivesearch/store.py` (`Store`)

### 7.1 Cross-Platform Advisory File Locking
Concurrency between the web server, CLI indexer, and streaming clients is governed by advisory file locks:
- **Unix**: Uses `fcntl.flock(handle, mode)`.
- **Windows**: Uses Windows kernel API `LockFileEx` and `UnlockFileEx` via `ctypes.windll.kernel32`.

| Lock Name | Mode | Purpose |
|:---|:---|:---|
| **`index.lock`** | Exclusive (`LOCK_EX`) | Ensures only one indexing job can run across CLI or Web workers. |
| **`assets.lock`** | Exclusive (`LOCK_EX`) | Held during shard publication, SQLite updates, and pruning. |
| **`assets.lock`** | Shared (`LOCK_SH`) | Held during search queries, statistics queries, and media streaming. |

### 7.2 Atomic Publication Protocol
```mermaid
sequenceDiagram
    participant Worker as Indexing Worker
    participant Lock as assets.lock
    participant DB as SQLite WAL
    participant Shards as Shards Directory

    Worker->>Shards: Write embeddings.npy, thumbnails, playback.mp4 to temp shard UUID
    Worker->>Lock: Acquire Exclusive Lock
    Worker->>DB: Begin Immediate Transaction
    Worker->>DB: Fetch previous shard UUID for path (if replacing)
    Worker->>DB: UPSERT into videos RETURNING id
    Worker->>DB: DELETE FROM frames WHERE video_id = id
    Worker->>DB: INSERT INTO frames (video_id, ordinal, timestamp_us)
    Worker->>DB: Commit Transaction
    alt Previous Shard Exists
        Worker->>Shards: Remove old shard directory (rmtree)
    end
    Worker->>Lock: Release Exclusive Lock
```

### 7.3 Orphan Shard Garbage Collection
During `store.prune()`, active shard UUIDs are queried from SQLite:
$$\mathcal{U}_{\text{active}} = \{ \text{row.shard} \mid \text{row} \in \text{SELECT shard FROM videos} \}$$

Any subdirectory $D \subset \text{data/index/shards/}$ where $D.\text{name} \notin \mathcal{U}_{\text{active}}$ is safely deleted via `shutil.rmtree()`, ensuring interrupted indexing runs never leave abandoned disk artifacts.

---

## 8. Complexity & Performance Summary

| Operation | Time Complexity | Space Complexity | Real-World Performance |
|:---|:---:|:---:|:---:|
| **Frame Decode** | $O(N)$ video frames | $O(1)$ RAM buffer | $\sim 50\text{--}150 \text{ FPS}$ (via PyAV) |
| **SigLIP 2 Vision** | $O(B \cdot L)$ tokens | $O(B \cdot D)$ VRAM | $\sim 18\text{--}25 \text{ FPS}$ (NVIDIA RTX A1000) |
| **FFmpeg Proxy** | $O(\text{duration})$ | $O(1)$ RAM | $\sim 10\times\text{--}15\times$ real-time speed |
| **Exact Vector Scan** | $O(N_{\text{total}} \cdot D)$ | $O(1)$ (Memory-Mapped) | $\mathbf{42\text{--}48 \text{ ms}}$ for 3,520 vectors |
| **Text Query Encoder** | $O(K \cdot L)$ tokens | $O(K \cdot D)$ VRAM | $\mathbf{22\text{--}28 \text{ ms}}$ on CUDA |
| **Segment Merging** | $O(N_{\text{qualifying}} \log N)$ | $O(N_{\text{qualifying}})$ | $< \mathbf{1 \text{ ms}}$ |
| **End-to-End Query** | — | — | **Median $72.9 \text{ ms}$ (P95: $96.0 \text{ ms}$)** |
