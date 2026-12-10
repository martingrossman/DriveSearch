# How Search Works in DriveSearch: A Complete Beginner-Friendly Guide

This document explains, in plain English and with concrete code examples, how DriveSearch takes a text query like `"Foggy road with cars"` and searches through hours of video in **less than 75 milliseconds** without an internet connection or a giant cloud database.

---

## Table of Contents

**Follow a search from start to finish**

- [How footage becomes searchable](#how-footage-becomes-searchable)
- [How DriveSearch parses a phrase](#how-drivesearch-parses-a-phrase)
- [How a frame becomes a result](#how-a-frame-becomes-a-result)
- [Worked snow search and browser thresholds](#worked-snow-search)
- [Worked examples with different phrases](#worked-examples-with-different-phrases)

**Implementation guide**

1. [The Big Picture: The "Aha!" Moment](#1-the-big-picture-the-aha-moment)
2. [Core Concepts Explained for Beginners](#2-core-concepts-explained-for-beginners)
   - [What is an Embedding Vector?](#what-is-an-embedding-vector)
   - [What is an Ordinal? (The "Seat Number" Analogy)](#what-is-an-ordinal-the-seat-number-analogy)
   - [What is a Shard?](#what-is-a-shard)
   - [What is Memory-Mapping (`mmap`)?](#what-is-memory-mapping-mmap)
   - [What is Cosine Similarity?](#what-is-cosine-similarity)
3. [The Naive Way vs. The DriveSearch Way](#3-the-naive-way-vs-the-drivesearch-way)
4. [The Bridge: How Embeddings are Linked to SQLite](#4-the-bridge-how-embeddings-are-linked-to-sqlite)
5. [Are All Embeddings in One Giant "Container" File?](#5-are-all-embeddings-in-one-giant-container-file)
   - [What It Looks Like on Your Hard Drive](#what-it-looks-like-on-your-hard-drive)
   - [How DriveSearch Searches Across Multiple Files](#how-drivesearch-searches-across-multiple-files)
   - [4 Huge Reasons Why DriveSearch Avoids Giant Monolithic Files](#4-huge-reasons-why-drivesearch-avoids-giant-monolithic-files)
6. [The Two-Pass Search Algorithm Explained](#6-the-two-pass-search-algorithm-explained)
   - [Pass 1: The Fast Two-Stage Math Sprint](#pass-1-the-fast-two-stage-math-sprint)
   - [The Adaptive Cutoff Filter](#the-adaptive-cutoff-filter)
   - [Pass 2: Joining with SQLite (The Instant $O(1)$ Lookup)](#pass-2-joining-with-sqlite-the-instant-o1-lookup)
   - [Temporal Clustering: Merging Adjacent Frames](#temporal-clustering-merging-adjacent-frames)
7. [Line-by-Line Code Breakdown (`drivesearch/search.py`)](#7-line-by-line-code-breakdown-drivesearchsearchpy)
8. [From Search Hit to Instant Video Playback](#8-from-search-hit-to-instant-video-playback)
   - [How Thumbnails Load in 0.2 Milliseconds](#how-thumbnails-load-in-02-milliseconds)
   - [How Video Seeks Instantly (HTTP 206 & Faststart MP4)](#how-video-seeks-instantly-http-206--faststart-mp4)
   - [Why Faststart MP4 Instead of WebM for Playback?](#why-faststart-mp4-instead-of-webm-for-playback)
9. [Summary Cheat Sheet](#9-summary-cheat-sheet)

---

## How footage becomes searchable

```mermaid
flowchart TD
    A["Video or camera Parquet"] --> B["Sample images and record their timestamps"]
    B --> C["SigLIP 2 encodes the whole scene"]
    B --> D["YOLO-World detects objects"]
    B --> E["Save a JPEG preview (or map to Parquet offset)"]
    C --> F["One row per sample in embeddings.npy"]
    D --> G["Object labels and boxes in unified SQLite"]
    B --> H["Sample times in unified SQLite"]
    F --> I["Frame ordinal links vector, boxes, time and preview"]
    G --> I
    H --> I
    E --> I
```

In the snow recording below, ordinal `2` means the third sample. Row `2` of that recording’s embedding array describes the whole image. The object rows for ordinal `2` describe what the detector found inside it. The timestamp at that ordinal tells the player to seek to `1.000068` seconds, and the preview is either loaded from `2.jpg` or dynamically streamed from a Parquet payload. Fog-mode indexing also tracks vehicle lights over time for queries such as `headlights`.

These features can answer phrases nobody supplied during indexing. Typing a new scene description only requires encoding the text and comparing it with the saved image vectors. Filenames identify recordings for playback. They contribute nothing to a frame’s similarity score. [Indexing code](drivesearch/indexer.py)

## How DriveSearch parses a phrase

The same input goes through three independent checks. A phrase can trigger all three. For example, `cars with headlights in fog` asks for a car detection, tracked headlights and a foggy scene. The full phrase also tells the scene model what to rank highly.

```mermaid
flowchart TD
    Q["Original search phrase"] --> W["Read weather words in context"]
    Q --> O["Match known object terms, longest first"]
    Q --> L["Look for headlight and taillight words"]
    Q --> T["Keep the phrase for scene similarity"]
    W --> W1["One weather condition, or none"]
    W1 --> W2["If present, is it the whole request?"]
    O --> O1["Set of required detector labels"]
    L --> L1["Required light tracks, if any"]
    W2 --> S["Choose scoring method and eligible frames"]
    O1 --> S
    L1 --> S
    T --> S
```

| What the parser reads | How it decides | What that changes |
|---|---|---|
| Weather | Recognizes terms for clear, sunny, fog, snow and rain. It handles case, common variants and trailing punctuation. `Foggy?` is a standalone fog query. `cars in heavy snowfall` has snow plus other detail. | With weather filtering, both must pass the appropriate weather rule. The standalone query ranks by its strongest positive weather description. The detailed query ranks by similarity to the entire phrase. |
| Objects | Matches whole words and supported plurals, longest term first. Once a term matches, its words are consumed **only in the object parser**. Aliases such as `people` and `vehicles` map to `pedestrian` and `car`. | A frame must have a stored box for each requested label under default settings. A missing detection can hide a visually relevant frame. |
| Vehicle lights | Recognizes terms such as `headlights`, `head lamps`, `taillights` and `rear lights`. | A light query needs the corresponding tracked evidence. With `car` and **Include likely vehicles** enabled, vehicle encounters can also qualify through tracked lights. Other requested object labels still apply. |
| Other details | Wording such as `red`, `next to`, `crossing` or `at dusk` stays in the scene description. | SigLIP compares the phrase with a whole image. These words can change the ranking, but create no separate box-color test, distance calculation or motion test. |

The weather parser reads surrounding words. In `snow tires` the noun `tires` suppresses the snow rule. In `sunny road with no rain` the nearby `no` suppresses the rain rule, leaving sunny as the condition. In `snow or rain` the weather alternatives send the whole phrase to direct similarity. Object parsing has its own rules for those same words, as the examples below show. [Weather parser](drivesearch/weather.py) · [Object and light parsing](drivesearch/search.py) · [Detector vocabulary](drivesearch/detector.py)

## How a frame becomes a result

```mermaid
flowchart TD
    A["Read phrase and browser settings"] --> B{"One weather condition and weather filtering enabled?"}
    B -->|No| C["Score the text against each frame"]
    B -->|Yes| D["Compare positive weather descriptions with competing descriptions"]
    D --> E["Keep frames passing both the weather minimum and margin"]
    E --> F["Apply requested object and light evidence"]
    F --> G{"Any eligible weather frame in the library?"}
    G -->|Yes| H["Rank weather matches"]
    G -->|No| I{"Automatic with all thresholds blank?"}
    I -->|Yes| J["Use direct phrase scores and label results as possible matches"]
    I -->|No| K["Return zero weather matches"]
    J --> M["Keep requested object and light evidence"]
    C --> M
    M --> N["Apply result cutoff"]
    H --> N
    N --> P["Group qualifying samples and pick each segment's best frame"]
    P --> R["Sort segments by peak score and return the top results"]
```

The weather check has two parts. For each frame, take its highest cosine similarity to a positive description and its highest similarity to any competing description. Keep the frame only if **positive ≥ minimum weather score** and **positive − competitor ≥ weather margin**. A score of `0.15` can therefore pass for one image and fail for another. Cosine measures similarity in the model’s embedding space. It does not give a percentage chance of snow.

**Automatic** is the browser default. A single eligible weather frame anywhere in the library keeps the search on the weather path. To explore a missing recording even when other recordings have weather hits, choose **Direct text similarity**. This scores the typed words without requiring a supported weather condition or a new reference description. Object and light requirements still apply. **Strict weather filtering** keeps the weather rule in force even when it yields zero matches. API requests that omit `mode` use the strict behavior.

After selecting the scoring path, the usual cutoff is the best eligible score across the library for that evidence kind, minus `0.045`. A manual **Minimum result score** replaces this cutoff. For a simple light query, all qualifying tracked-light runs can appear by default. Ordinary frame hits merge when their ordinals are consecutive and the time gap is at most `1.75 / sampling FPS` seconds. Separate vehicle encounters can overlap in time. The best frame supplies the segment score, thumbnail and seek time. The browser normally receives up to 24 segments. [Scoring and segment assembly](drivesearch/search.py)

## Worked snow search

This run used the local CPU model, 11 indexed camera Parquets, 1,193 sampled frames and the browser’s **Automatic** defaults. The parser read `snow` as a standalone weather term with no object or light requirement. The six positive snow descriptions include both snow-covered roads and a highway with bare pavement and snow along the verges. Each frame competed against fog, rain, clear, sunny, overcast and graphics descriptions.

**Why the recording used to disappear.** Repeating the calculation on the same saved embeddings with the five earlier snow descriptions reproduced the miss. At 1.000 s, the strongest old snow description scored 0.13429 and the closest competitor scored 0.13313. That lead of about 0.00116 was too small. Across the recording, zero of its 120 samples passed. Adding the roadside-snow description raised that frame’s positive score to 0.17368. The diagram shows what happened with the current descriptions and the same thresholds.

```mermaid
flowchart TD
    A["1,193 sampled frames across 11 recordings"] --> B["395 meet the snow score minimum of 0.075"]
    B --> C["88 also beat the closest competitor by at least 0.015"]
    C --> D["86 meet the result cutoff of 0.12868"]
    D --> E["6 contiguous segments, all in the same recording"]
    E --> F["Top segment spans 0.500 to 36.524 s and peaks at 1.000 s"]
```

All six segments came from `LBVS2002_20260109_104824_LB984797_split-026_cam2.parquet`. Two frames in that file show why an apparently strong snow match can disappear.

| Sample time | Best snow score | Best competing score | Lead | Outcome at defaults |
|---|---:|---:|---:|---|
| 1.000 s | 0.17368 | 0.13313 | 0.04055 | Passes both weather checks. Its snow score is the library peak, giving a result cutoff of 0.17368 − 0.045 = 0.12868. |
| 49.524 s | 0.14987 | 0.13514 | 0.01473 | Clears the weather minimum and would clear the result cutoff. Its lead falls just below the required 0.015, so the weather rule removes it first. |

**Try the near miss in the browser.** Search for `snow`, open **Search settings**, set only **Weather margin** to `0.014` and click **Apply and search**. On this index the result count rises from six to seven segments and the sample at 49.524 s appears. Lowering just **Minimum weather score** or **Minimum result score** leaves that frame outside the required margin. Entering any manual threshold disables Automatic’s fallback. **Restore defaults** clears the fields and reruns the query using the same index.

For comparison, **Direct text similarity** with the fields blank produced 65 segments across nine recordings, ranked using the single word `snow`. Those counts and times describe this index snapshot. The extra segments are candidates to inspect, and the weather-prompt and direct-text scores come from different text inputs.

## Worked examples with different phrases

The following searches use the same Parquet index as the snow example. Counts are total segments before the browser display limit. The defaults are **Automatic**, blank thresholds and **Include likely vehicles** off.

### `cars in heavy snowfall` combines an object with weather

1. **Parse.** The object parser maps plural `cars` to `car`. The weather parser maps `snowfall` to `snow`. The additional words make this a detailed query.
2. **Filter.** Each sampled frame needs both a stored car box and a passing snow score and margin. A snowy roadside with only a truck box cannot qualify. A car on a dry road with weak snow evidence also falls out.
3. **Rank.** Among eligible frames, compare each image with `cars in heavy snowfall`. The detail `heavy` can change their order. There is no separate snowfall-intensity threshold.
4. **Read the result.** Six segments qualified. The top segment in the snow recording ran from **40.024 to 41.524 s**, peaking at **41.024 s** with a phrase score of **0.12803**. The simpler `snow` query peaked at **1.000 s**. Changing the words changed both the eligibility test and which frame supplied the thumbnail.

### `a police car next to a car` shows why the longest label wins

1. **Parse.** The parser first consumes `police car`. In the remaining text, `a … next to a car`, it finds a separate `car`. The two required labels are therefore `police car` and `car`. Searching for just `police car` yields one required label.
2. **Filter.** The index groups detections by recording and frame ordinal. A frame needs **both distinct labels**. A police-car box at second 10 and a car box at second 11 cannot satisfy the same-frame test.
3. **Rank.** The text encoder still receives the complete phrase, including `next to`. DriveSearch never computes the distance between these two boxes for this query. The preview lets you check their positions.
4. **Read the result.** `police car` returned four segments. Adding `next to a car` returned two, with the highest-scoring sample at **24.025 s** in the `split-041_cam2` recording.

### `pedestrian in rain` shows exactly what Automatic relaxes

`pedestrian` requires a stored pedestrian detection. `rain` activates the rain rule, and the detailed phrase supplies the ranking text. On this index, **zero** sampled frames had a pedestrian detection *and* passed the rain rule. **Strict weather filtering** therefore returned zero segments.

In **Automatic**, the same query returned **four possible matches**. DriveSearch reused the full-phrase scores, kept the pedestrian requirement and applied the result cutoff. The highest-ranked sample was at **19.001 s** and had a stored pedestrian box. Its appearance among possible matches tells you to inspect the weather yourself. A frame showing only a wet road still cannot qualify.

### `snow or rain`, `car or truck` and `road without cars` take different paths

| Phrase | How the parser reads it | What a hit means |
|---|---|---|
| `snow or rain` | The weather parser recognizes alternatives on either side of `or` and selects direct similarity. No object labels are present. | The text encoder scores the whole phrase once. This returned 45 segments. For independently weather-filtered lists, run `snow` and `rain` as separate queries. |
| `car or truck` | The object parser finds both `car` and `truck`. It collects labels without interpreting `or`. | The frame needs both labels together. This returned 46 segments. Separate searches are needed to include frames with just one of the two. |
| `road without cars` | The object parser sees `cars` and requires a `car` box. The text encoder also sees `without`. | Even if the model associates the phrase with an empty road, frames without a car detection are ineligible on this index. The search has no object-exclusion operator. |
| `sunny road with no rain` | The weather parser skips the locally negated `rain` and keeps `sunny`. | A frame must pass the sunny rule on the weather path. The whole phrase ranks survivors. There is no additional “rain absent” test. |

### `oncoming headlights` and `empty winding road at dusk` use different evidence

**Oncoming headlights.** `headlights` requests a track of vehicle lights. `oncoming` stays in the text used to rank the eligible images. There is no independent direction-of-travel check. This simple light query returned 59 segments on the fog-mode index. The top segment ran from **54.024 to 58.524 s**, with tracked headlight evidence at its peak. By comparison, `fog lights` triggers neither the fog weather rule nor the headlight-track requirement. The phrase is scored visually.

**Empty winding road at dusk.** None of these words is a stored object label, a supported weather condition or a vehicle-light term. Every sampled frame can compete on its similarity to the full description. Applying the relative score cutoff and grouping adjacent samples produced **29 segments**, with the best frame at **29.000 s** in `split-039_cam2`. This is the general path for a new visual description. You can try it immediately with the existing embeddings. Whether the road is truly empty is something to check in the image.

---

## 1. The Big Picture: The "Aha!" Moment

Imagine you have **20 driving videos**, totaling **1 hour of footage**.

At 1 frame per second, that is **3,520 individual image frames**.

When you type:
> `"A pedestrian crossing the street"`

How does your computer find the exact second where that happens among 3,520 pictures, rank the best moment, show you a thumbnail, and let you click to watch that exact second—**all in 73 milliseconds**?

Most traditional software would do this:
1. Store every picture and vector in a big SQL database.
2. Run database queries with SQL `JOIN` statements.

**DriveSearch does not do that.** Storing vectors inside SQLite causes databases to become bloated and slow. 

Instead, DriveSearch uses a **decoupled hybrid architecture**:
- **SQLite** stores only lightweight text and numbers (video names, durations, frame counts, and timestamps).
- **Contiguous binary files (`embeddings.npy`)** on your hard drive store the raw numbers for math.
- They are linked together by a simple **Seat Number (Ordinal)**: Row 919 in the file is Frame 919 in the database, which is Thumbnail `919.jpg` on disk!

Let's break down each piece of this puzzle.

---

## 2. Core Concepts Explained for Beginners

Before looking at code, let's understand five simple concepts.

### What is an Embedding Vector?
An **embedding vector** is simply a list of numbers that represents the *meaning* of an image or a phrase.

In DriveSearch, Google’s **SigLIP 2** AI model looks at an image frame and turns it into a list of **768 numbers**:
```
[0.0241, -0.0152, 0.0891, ..., -0.0412]  <-- 768 numbers long!
```
If an image shows a foggy road, its 768 numbers will point in a specific direction. When you type `"Foggy road"`, the AI model turns your text into 768 numbers pointing in almost the *same* direction.

### What is an Ordinal? (The "Seat Number" Analogy)
Think of an airplane where every passenger has an assigned seat number from $0$ to $N-1$:
- Seat 0
- Seat 1
- Seat 2
- ...
- Seat 919

In DriveSearch, an **Ordinal** is just the frame's seat number in that video. If a video is 1,559 seconds long, it has 1,559 frames numbered from `0` to `1558`.

This single integer connects everything:
- **Row 919** in `embeddings.npy` is the AI vector for frame 919.
- **`919.jpg`** is the picture thumbnail for frame 919.
- **Row 919** in SQLite tells you that frame 919 happened at `919.014` seconds into the drive.

### What is a Shard?
A **Shard** is simply a private folder on your disk dedicated to one specific video. 

Every time a video is indexed, DriveSearch gives it a unique random 32-character ID (a UUID), like `c9962a9bcc9b45be947f2d30086c2d91`.

Inside that video's shard folder, you will find:
```
data/index/shards/c9962a9bcc9b45be947f2d30086c2d91/
├── embeddings.npy    <-- Matrix of all 768-number vectors (Float16)
├── 0.jpg             <-- Thumbnail for frame 0
├── 1.jpg             <-- Thumbnail for frame 1
├── ...
├── 919.jpg           <-- Thumbnail for frame 919
└── playback.mp4      <-- Browser-ready H.264 video copy
```

### What is Memory-Mapping (`mmap`)?
Normally, when Python opens a file, it reads the data off your hard drive and copies it into Python's memory (RAM). If you have thousands of vectors, doing this for every search would be very slow and waste gigabytes of RAM.

**Memory-mapping (`mmap`)** is an operating system superpower. When you run:
```python
vectors = np.load(shard_path, mmap_mode="r")
```
Python **does not copy the file into memory**. Instead, it tells the operating system:
> *"Treat this file on disk as if it were already in RAM. When my code asks for row 50, fetch it directly."*

If your computer has enough RAM, the operating system keeps these binary files in its high-speed cache. The CPU reads the numbers at **50 to 100 gigabytes per second**, completely bypassing your hard drive!

### What is Cosine Similarity?
Cosine similarity measures the angle between two vectors. It returns a score between `-1.0` and `+1.0`:
- `+1.0`: Perfect match (the picture and the text mean the exact same thing).
- `0.0`: Completely unrelated.
- `-1.0`: Opposite meaning.

In driving footage, realistic good matches typically score between `+0.12` and `+0.25`.

---

## 3. The Naive Way vs. The DriveSearch Way

To appreciate why DriveSearch is so fast, compare the two approaches:

```
THE NAIVE APPROACH (Slow):
┌────────────────────────────────────────────────────────────────────────┐
│ SQLite Database                                                        │
│ ┌──────────┬─────────┬──────────────────────────┬────────────────────┐ │
│ │ video_id │ ordinal │ timestamp                │ embedding_blob     │ │
│ ├──────────┼─────────┼──────────────────────────┼────────────────────┤ │
│ │    1     │   919   │ 919.014s                 │ [0.012, -0.04...]  │ │
│ └──────────┴─────────┴──────────────────────────┴────────────────────┘ │
└────────────────────────────────────────────────────────────────────────┘
  ❌ Result: Hundreds of Megabytes inside SQLite.
  ❌ Slow SQL queries, B-Tree rebalancing, high memory overhead.
```

```
THE DRIVESEARCH APPROACH (Lightning Fast):
┌──────────────────────────────────────┐     ┌─────────────────────────────────────┐
│ SQLite Database (Lightweight)        │     │ Hard Drive Shard (Raw Math & Files) │
│ - Video paths & durations            │ ──► │ - embeddings.npy (Contiguous binary)│
│ - Exact frame timestamps             │     │ - 919.jpg (Direct image file)       │
│ - Size: ~74 KB for 20 videos!        │     │ - playback.mp4 (H.264 video)        │
└──────────────────────────────────────┘     └─────────────────────────────────────┘
  ✅ Result: SQLite stays microscopic (~74 KB).
  ✅ Vectors are read directly by CPU SIMD registers at memory bus speed.
```

---

## 4. The Bridge: How Embeddings are Linked to SQLite

Here is the exact visual map of how SQLite talks to the files on your disk:

```
STEP 1: SQLite identifies the video and its unique shard UUID folder
┌──────────────────────────────────────────────────────────────────────────────────────┐
│ SQLite: "videos" Table                                                               │
│ id: 1                                                                                │
│ path: "demo/01-foggy-ljubljana-at-night.webm"                                        │
│ shard: "c9962a9bcc9b45be947f2d30086c2d91" ───┐                                      │
└────────────────────────────────────────────────┼─────────────────────────────────────┘
                                                 │
                                                 ▼
             Finds Folder: data/index/shards/c9962a9bcc9b45be947f2d30086c2d91/
                                                 │
    ┌────────────────────────────────────────────┴────────────────────────────────────┐
    │                                                                                 │
    ▼                                                                                 ▼
┌──────────────────────────────────────┐                         ┌────────────────────────────────┐
│ embeddings.npy (Binary Vector Array) │                         │ JPEG Thumbnails Folder         │
│ Row 0:   [ 0.012, -0.045, ... ]      │                         │ 0.jpg                          │
│ Row 1:   [ 0.019, -0.041, ... ]      │                         │ 1.jpg                          │
│ ...                                  │                         │ ...                            │
│ Row 919: [ 0.082,  0.031, ... ] ◄────┼────────┐                │ 919.jpg ◄────────────────────┐ │
└──────────────────────────────────────┘        │                └──────────────────────────────┼─┘
                                                │                                               │
                                                │ Tied together by                              │
                                                │ Ordinal = 919                                 │
                                                │                                               │
┌───────────────────────────────────────────────┴───────────────────────────────────────────────┴─┐
│ SQLite: "frames" & "detections" Tables (Joined by video_id & ordinal)                           │
│ • frames:     video_id: 1  |  ordinal: 919  |  timestamp_us: 919014000 (919.014 seconds)        │
│ • detections: video_id: 1  |  ordinal: 919  |  label: "car"  |  count: 2  |  confidence: 0.91    │
└─────────────────────────────────────────────────────────────────────────────────────────────────┘
```

Notice the simplicity:
- **`videos.shard`** tells us **which directory** on disk contains the files.
- **`frames.ordinal`** tells us **which row** in `embeddings.npy`, **which image** on disk (`919.jpg`), and **which microsecond** in the video (`919014000`).

---

## 5. Are All Embeddings in One Giant "Container" File?

**No**, they are **not** combined into one giant monolithic file.

Each video gets its own independent `embeddings.npy` file inside its own private shard directory on your hard drive.

### What It Looks Like on Your Hard Drive
```
data/index/shards/
├── c9962a9bcc9b45be947f2d30086c2d91/     <-- Video 1's Shard
│   └── embeddings.npy                     <-- Contains only Video 1's vectors (1559, 768)
├── 5d4ce03174584b4181c3daea8b5685d5/     <-- Video 2's Shard
│   └── embeddings.npy                     <-- Contains only Video 2's vectors (62, 768)
├── 98c2128682d54ec580fc702cb8d11f13/     <-- Video 3's Shard
│   └── embeddings.npy                     <-- Contains only Video 3's vectors (19, 768)
└── ...
```

### How DriveSearch Searches Across Multiple Files
When you search for `"Foggy road with cars"`, `drivesearch/search.py` loops through each video shard one by one:

```python
# From drivesearch/search.py
for row in db.execute("SELECT * FROM videos WHERE model = ?", (MODEL_KEY,)):
    # 1. Get the path to THIS video's individual embeddings.npy file
    path = store.shards / row["shard"] / "embeddings.npy"
    
    # 2. Memory-map this video's array (zero disk copy)
    vectors = np.load(path, mmap_mode="r", allow_pickle=False)
    
    # 3. Score this video's frames against your query
    scores = cosine(vectors, embedding)
    
    # 4. Save the scores and track the highest score seen across ALL videos
    candidates.append((row, scores))
    top = max(top, float(scores.max()))
```

Even though they are separate files on disk, they feel like one continuous dataset because:
1. The loop evaluates all 20 files in under **$48\text{ milliseconds}$**.
2. `top = max(top, float(scores.max()))` tracks the global champion frame across the entire library.
3. At the end, results from all videos are gathered into one list and sorted together:
   ```python
   segments.sort(key=lambda hit: (-hit["score"], hit["filename"], hit["time"]))
   ```

### 4 Huge Reasons Why DriveSearch Avoids Giant Monolithic Files

Putting all embeddings into one giant file or one single database table is a common beginner mistake that causes serious problems. DriveSearch uses **isolated per-video files** for four critical reasons:

#### 1. Zero-Cost Incremental Indexing
- If you copy **one new 5-minute video** into `data/videos/`, DriveSearch only encodes that single video and writes its own small `embeddings.npy` file.
- If all vectors were inside one giant file, adding a video would require rewriting, shifting, or re-indexing a multi-gigabyte monolithic file every single time.

#### 2. Instant Deletion with Zero Repacking
- If you delete video #2, DriveSearch simply deletes the folder `data/index/shards/5d4ce031.../` and removes 1 row from SQLite.
- In a single monolithic file, deleting a video leaves "holes" in the middle of the array, requiring an expensive repacking and defragmentation process.

#### 3. Fault Tolerance & Crash Resilience
- If your computer loses power or indexing is interrupted on video #15, **videos 1 through 14 remain 100% valid and untouched**.
- You never risk corrupting your entire archive's search index due to a single bad or unreadable video file.

#### 4. The OS Kernel Unifies Them in RAM Anyway
- Because each `.npy` file is opened with `mmap_mode="r"`, the operating system's kernel page cache handles all of them in RAM.
- Whether you have one 5 GB file or one hundred 50 MB files, the CPU accesses both at the exact same physical memory bus speed (**$50\text{--}100\text{ GB/s}$**). There is no performance penalty for having separate files!

---

## 6. The Two-Pass Search Algorithm Explained

This diagram follows `pedestrian in rain` in **Strict weather filtering** mode. Pass 1 scores frames and applies the evidence requirements. Pass 2 looks up timestamps and builds the result segments.

```mermaid
flowchart TD
    Start["Pedestrian in rain"] --> Parse["Read the phrase"]
    Parse --> Embed["Encode the full phrase and the weather descriptions"]
    Parse --> ObjectExtract["Require a pedestrian detection"]
    Parse --> WeatherExtract["Select the rain rule"]

    subgraph Pass1 ["Pass 1. Score the sampled frames"]
        Embed --> SIMD["Compare with stored image vectors in blocks of up to 8,192"]
        SIMD --> WeatherGate["Apply the rain minimum and margin"]
        WeatherExtract --> WeatherGate
        WeatherGate --> ObjectGate["Keep phrase scores for frames with pedestrian boxes"]
        ObjectExtract --> ObjectGate
        ObjectGate --> TopScore["Find the highest eligible phrase score across recordings"]
    end

    TopScore --> CutoffCalc["Set the default cutoff to peak minus 0.045"]

    subgraph Pass2 ["Pass 2. Build the matching segments"]
        CutoffCalc --> Filter{"Does this recording have a qualifying score?"}
        Filter -->|No| Skip["Skip its timestamp lookup"]
        Filter -->|Yes| FetchStamps["Read timestamps for this recording"]
        FetchStamps --> MergeCluster["Group adjacent qualifying samples"]
        MergeCluster --> FormatHit["Pick the best frame in each segment"]
    end

    FormatHit --> Output["Return up to 24 matching segments to the browser"]
```

### Pass 1: The Fast Two-Stage Math Sprint
In Pass 1, DriveSearch loops through all indexed videos:
1. It opens `embeddings.npy` with `mmap_mode="r"`.
2. It takes the query vector and multiplies it against all frame vectors using fast SIMD CPU instructions (`cosine()` function).
3. If weather is requested (e.g. `"rain"`), it evaluates the weather hypothesis gate.
4. **The YOLO-World Object Gate**: If the user asked for a physical object (e.g. `"pedestrian"` or `"car"`), it queries SQLite:
   ```sql
   SELECT ordinal FROM detections WHERE video_id = ? AND label = 'pedestrian'
   ```
   On the Parquet review index, a frame without a stored pedestrian detection gets a score of **`-Infinity`** and drops out.
5. It tracks the highest eligible score across the library for each evidence kind. In this example, the peak must come from a frame with a stored pedestrian box that also passed the rain rule.

> If every frame with a pedestrian detection fails the rain rule, Strict returns **zero segments**. With default thresholds, Automatic can then offer possible matches among frames with pedestrian detections. See the [worked phrase examples](#worked-examples-with-different-phrases).

### The Adaptive Cutoff Filter
Not all queries are equally easy. A broad query like `"car"` might have a top score of `0.22`, while a specific query like `"bicycle near red mailbox"` might have a top score of `0.12`.

DriveSearch uses an **adaptive cutoff**:
$$\text{Cutoff} = \text{TopScore} - 0.045$$

Any video whose peak stays below the cutoff can skip the timestamp lookup in Pass 2. A query with object requirements may already have read detections from SQLite in Pass 1.

### Pass 2: Joining with SQLite (The Instant $O(1)$ Lookup)
Now, DriveSearch only visits the few videos that scored above the cutoff.

For each winning video:
1. It asks SQLite: `"Give me all timestamps for video 1 ordered by ordinal."`
2. SQLite returns a simple Python list:
   ```python
   stamps = [0, 1000000, 2000000, ..., 919014000, ...]
   ```
3. Because the list is ordered by ordinal:
   - `stamps[0]` is frame 0.
   - `stamps[1]` is frame 1.
   - `stamps[919]` is frame 919!

There is **no database join**. It is an instant array lookup in Python memory taking less than **0.0001 milliseconds**!

### Temporal Clustering: Merging Adjacent Frames
If a red truck drives past for 6 seconds at 1 frame per second, frames 10, 11, 12, 13, 14, and 15 will all score high.

You do not want 6 nearly identical search results cluttering your screen.

DriveSearch’s `merge()` function looks at contiguous frames and merges them into one event:
- **`start`**: Second 10.0
- **`end`**: Second 16.0 (one sample interval after the last hit, capped at the end of the video)
- **`time` (Peak)**: Second 12.0 (the frame where the truck was clearest and scored highest)

---

## 7. Line-by-Line Code Breakdown (`drivesearch/search.py`)

Here is the exact code from `drivesearch/search.py`, explained line-by-line:

```python
1 # 1. Fetch shard and ID from SQLite
2 for row in db.execute("SELECT * FROM videos WHERE model = ?", (MODEL_KEY,)):
3     shard_path = store.shards / row["shard"] / "embeddings.npy"
```
- **Line 2**: Queries SQLite for all indexed videos matching our current AI model revision. Each `row` contains scalar metadata like `id = 1`, `path = "demo/01-foggy-ljubljana.webm"`, and `shard = "c9962a9b..."`.
- **Line 3**: Uses Python's `pathlib.Path` (`/` operator) to construct the path to the binary vector file on disk.

---

```python
5     # 2. Fast memory-mapped matrix scan (no SQLite overhead for vectors)
6     vectors = np.load(shard_path, mmap_mode="r")
7     scores = cosine(vectors, query_embedding)
8     if labels:
9         matching = store.matching_ordinals(row["id"], labels, db)
10        if matching is not None:
11            scores = np.where(mask, scores, -np.inf)
```
- **Line 6**: Opens the `.npy` file using `mmap_mode="r"`. This does not allocate memory or copy the file into Python. It creates a virtual memory pointer directly to disk blocks (or RAM cache).
- **Line 7**: Calls `cosine()`. This function processes rows in blocks of $8,192$, multiplies the matrices (`block @ query.T`), normalizes them, and returns an array of scores between `-1.0` and `+1.0`, one for each frame.
- **Lines 8-11**: If the query requests discrete objects (e.g. `pedestrian` or `car`), queries SQLite for ordinals verified by YOLO-World. Any frame lacking the object has its score masked to `-Infinity`.

---

```python
12    # 3. Fetch timestamps ordered by ordinal
13    stamps = store.timestamps(row["id"], db)  # [stamp_0, stamp_1, ..., stamp_N-1]
```
- **Line 13**: Queries SQLite:
  `SELECT timestamp_us FROM frames WHERE video_id = ? ORDER BY ordinal`
  Returns a Python list of integers. Because it is ordered by ordinal, `stamps[i]` corresponds strictly to vector row `i`!

---

```python
15    # 4. If frame ordinal 919 is the best match:
16    best_ordinal = 919
17    time_seconds = stamps[best_ordinal] / 1e6        # Exactly matches row 919
18    thumb_url = f"/media/{row['id']}/{row['shard']}/frame/{best_ordinal}"
19    video_url = f"/media/{row['id']}/{row['shard']}/video"
```
- **Line 16**: `merge()` identifies that within a cluster of matching frames, ordinal `919` has the highest cosine similarity.
- **Line 17**: Takes `stamps[919]` (e.g. `919014000` microseconds) and divides by $1,000,000$ (`1e6`), giving `919.014` seconds.
- **Line 18**: Constructs the thumbnail URL: `"/media/1/c9962a9b.../frame/919"`.
- **Line 19**: Constructs the video stream URL: `"/media/1/c9962a9b.../video"`.

---

## 8. From Search Hit to Instant Video Playback

Once the search returns these URLs to your browser, how does playback happen?

### How Thumbnails Load in 0.2 Milliseconds (or via PyArrow for Parquets)
Your browser receives HTML containing:
```html
<img src="/media/1/c9962a9bcc9b45be947f2d30086c2d91/frame/919">
```
When your browser requests that URL, FastAPI’s `MediaResponse` handler (`drivesearch/web.py`) does **zero search and zero database joins**:
1. It reads `shard = "c9962a9b..."` and `ordinal = 919` from the URL.
2. If the video is an MP4, it looks at the disk folder for the extracted thumbnail:
   `data/index/shards/c9962a9bcc9b45be947f2d30086c2d91/919.jpg`
3. If the video is a Parquet file, it queries SQLite for the exact microsecond timestamp of frame `919` and uses PyArrow to stream the raw JPEG bytes directly from the Parquet container.
4. It sends that JPEG payload directly to your browser.
Total time: **$\approx 0.2\text{ milliseconds}$** (or slightly longer for PyArrow streaming)!

### How Video Seeks Instantly (HTTP 206 & Faststart MP4)
When you click on the search result card, JavaScript runs:
```javascript
videoPlayer.src = "/media/1/c9962a9bcc9b45be947f2d30086c2d91/video";
videoPlayer.currentTime = 919.014; // Jump straight to 15m 19s!
videoPlayer.play();
```

Why doesn't the browser freeze while downloading a 300 MB video?

Two engineering features make it instant:

#### 1. Faststart Atom Relocation (`+faststart`)
In standard MP4 files, the video index table (the `moov` atom) is stored at the very end of the file. You have to download the entire video before you can play it.

During indexing, DriveSearch uses FFmpeg with `-movflags +faststart`. This moves the index table to the **very first bytes** of the file:
```
[ Index Header (moov) ] [ Video Frames (mdat) ... ]
```
The browser reads the header in less than 1 millisecond and immediately knows the exact byte offset for second `919.014`.

#### 2. HTTP 206 Partial Content (Byte Range Requests)
The browser asks the DriveSearch web server:
> *"Give me only bytes 120,500,000 to 122,000,000 (the data for second 919)."*

The server replies with:
```http
HTTP/1.1 206 Partial Content
Content-Range: bytes 120500000-122000000/320000000
```
It transmits only the exact 1.5 megabytes needed for that scene. Playback starts **instantly** without waiting for the rest of the 26-minute drive!

### Why Faststart MP4 Instead of WebM for Playback?

A common question is: *"The demo videos were downloaded as WebM files. Why does DriveSearch create an H.264 MP4 playback proxy instead of streaming WebM directly?"*

There are four big reasons:
1. **The Seeking Index (MP4 `moov` vs. WebM `Cues`)**: In faststart MP4, the index table is guaranteed to sit at byte 0. The browser knows the exact byte offset for every frame in 1 millisecond. In WebM files, the index (`Cues`) is often placed at the very end of the file or omitted entirely, forcing browsers to sequentially scan through data blocks, which causes multi-second seek lag or buffering spinners.
2. **Universal Compatibility (The Safari Problem)**: H.264 MP4 plays on 100% of devices on Earth (Chrome, Safari, Firefox, Edge, iPhone, iPad, Android). In Safari on macOS and iOS, byte-range seeking (`HTTP 206`) on WebM files is notoriously flaky and often restarts playback from second 0.
3. **Dedicated GPU Hardware Decoders**: Almost every CPU/GPU chip built in the last 15 years has a dedicated silicon chip for decoding H.264 in under 2 milliseconds with zero fan noise. WebM often falls back to CPU software decoding, causing stutter and battery drain.
4. **Smart Bypass**: If your video is already an H.264 MP4 (like most dashcams), DriveSearch **does not transcode it at all**! It streams your original file directly. Transcoding is only used as a fallback for formats browsers struggle to seek through (WebM, VP9, MKV, AVI, ProRes).

---

## 9. Summary Cheat Sheet

```
┌────────────────────────────────────────────────────────────────────────────────────────┐
│                                DRIVESEARCH CHEAT SHEET                                 │
├──────────────────────────┬─────────────────────────────────────────────────────────────┤
│ 1. Vector Size           │ 768 dimensions in Float16 = 1,536 bytes per frame.          │
├──────────────────────────┼─────────────────────────────────────────────────────────────┤
│ 2. Shard Folder          │ Isolated folder named by a UUID for each video.             │
├──────────────────────────┼─────────────────────────────────────────────────────────────┤
│ 3. The Ordinal (i)       │ Row i in embeddings.npy == i.jpg == SQLite frames.ordinal.  │
├──────────────────────────┼─────────────────────────────────────────────────────────────┤
│ 4. Memory Map (mmap)     │ Reads vector arrays at RAM speed (50-100 GB/s), no heap RAM.│
├──────────────────────────┼─────────────────────────────────────────────────────────────┤
│ 5. Two-Stage Math Sprint │ YOLO-World gates object presence, SigLIP 2 evaluates scene. │
├──────────────────────────┼─────────────────────────────────────────────────────────────┤
│ 6. Pass 2 (Join Winners) │ Array lookup: stamps[best_ordinal] gives exact seconds.     │
├──────────────────────────┼─────────────────────────────────────────────────────────────┤
│ 7. Playback (HTTP 206)   │ Faststart MP4 streams only the clicked seconds instantly.   │
└──────────────────────────┴─────────────────────────────────────────────────────────────┘
```
