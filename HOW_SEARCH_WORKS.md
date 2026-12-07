# How Search Works in DriveSearch: A Complete Beginner-Friendly Guide

This document explains, in plain English and with concrete code examples, how DriveSearch takes a text query like `"Foggy road with cars"` and searches through hours of video in **less than 75 milliseconds** without an internet connection or a giant cloud database.

---

## Table of Contents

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
   - [Phase 1: Intent & Entity Extraction](#phase-1-intent--entity-extraction-the-hard-coded-logic)
   - [Phase 2: Semantic Encoding](#phase-2-semantic-encoding)
   - [Phase 3: The Math Sprint](#phase-3-the-math-sprint-pass-1)
   - [Phase 4: Adaptive Cutoff Filter](#phase-4-adaptive-cutoff-filter)
   - [Phase 5: Resolution & Temporal Clustering](#phase-5-resolution--temporal-clustering-pass-2)
   - [Phase 6: Delivery](#phase-6-delivery)
   - [6.1 The Future of Intent Parsing (Moving Beyond Regex)](#61-the-future-of-intent-parsing-moving-beyond-regex)
7. [Line-by-Line Code Breakdown (`drivesearch/search.py`)](#7-line-by-line-code-breakdown-drivesearchsearchpy)
8. [From Search Hit to Instant Video Playback](#8-from-search-hit-to-instant-video-playback)
   - [How Thumbnails Load in 0.2 Milliseconds](#how-thumbnails-load-in-02-milliseconds)
   - [How Video Seeks Instantly (HTTP 206 & Faststart MP4)](#how-video-seeks-instantly-http-206--faststart-mp4)
   - [Why Faststart MP4 Instead of WebM for Playback?](#why-faststart-mp4-instead-of-webm-for-playback)
9. [Summary Cheat Sheet](#9-summary-cheat-sheet)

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

When you hit search, `drivesearch/search.py` executes a **Two-Pass Algorithm**:

```mermaid
flowchart TD
    %% Styling
    classDef user fill:#2d3748,stroke:#4a5568,color:#fff
    classDef intent fill:#2c5282,stroke:#2b6cb0,color:#fff
    classDef ai fill:#553c9a,stroke:#4c51bf,color:#fff
    classDef pass1 fill:#744210,stroke:#6b46c1,color:#fff
    classDef pass2 fill:#276749,stroke:#38a169,color:#fff
    classDef ui fill:#975a16,stroke:#d69e2e,color:#fff
    classDef data fill:#2f855a,stroke:#38a169,color:#fff
    classDef edge fill:#702459,stroke:#97266d,color:#fff

    %% 1. Input Phase
    Start(["User types query & limits"]):::user
    
    %% 2. Intent Parsing
    subgraph IntentParsing ["Phase 1: Intent & Entity Extraction"]
        Start --> LabelExtract["Extract Object Labels<br/>(LABELS + LABEL_ALIASES)"]:::intent
        Start --> WeatherExtract["Extract Weather Intent & Alternatives<br/>(Check regex, negations, object confusion)"]:::intent
        Start --> LightExtract["Extract Light Intent<br/>(Regex: headlights/taillights)"]:::intent
        Start --> SimpleBypass{"Is Query Simple?<br/>(e.g., just 'cars' or 'headlights')"}:::edge
    end

    %% 3. AI Encoding Phase
    subgraph Encoding ["Phase 2: Semantic Encoding"]
        WeatherExtract -- "If Weather Found" --> WeatherPrompt["Generate Batch Prompts:<br/>(Positive Condition + Alternative Conditions)"]:::ai
        WeatherExtract -- "No Weather" --> RawPrompt["Use Raw User Query"]:::ai
        
        WeatherPrompt --> SigLIP["SigLIP 2 Model"]:::ai
        RawPrompt --> SigLIP
        
        SigLIP --> EmbedVector[("Output: 768-Dimension<br/>Vectors")]:::ai
    end

    %% 4. Pass 1: The Math Sprint
    subgraph Pass1 ["Phase 3: The Math Sprint (Per Video Shard)"]
        EmbedVector --> MmapLoad["mmap() load embeddings.npy"]:::pass1
        MmapLoad --> SIMD["SIMD Matrix Multiplication<br/>(cosine similarity)"]:::pass1
        
        %% Weather Alternative Scoring
        SIMD --> WeatherScore{"Was Weather Requested?"}:::pass1
        WeatherScore -- "Yes" --> AltMask["Apply Weather Margin Mask:<br/>If competing alternative score > margin, set to -Infinity"]:::edge
        WeatherScore -- "No" --> EvidenceGroup
        AltMask --> EvidenceGroup
        
        %% Evidence Grouping & SQL Masking
        EvidenceGroup{"Determine Evidence Group"}:::pass1
        
        LabelExtract -.->|Labels| SQL_Objects[("SQLite: detections table")]:::data
        LightExtract -.->|Lamps| SQL_Lights[("SQLite: headlight_runs / taillight_pairs")]:::data
        
        EvidenceGroup -- "Raw Objects" --> GroupObjects["Mask: Keep frames with YOLO objects"]:::pass1
        EvidenceGroup -- "Likely Vehicles" --> GroupLikely["Mask: Match unclassified headlights to objects (include_likely)"]:::edge
        EvidenceGroup -- "Vehicle Encounters" --> GroupTracks["Mask: Keep frames belonging to tracked vehicle paths"]:::pass1
        
        SQL_Objects -.-> GroupObjects
        SQL_Lights -.-> GroupTracks
        SQL_Lights -.-> GroupLikely
        
        GroupObjects --> MaxScore["Track Highest Global Score per Group (tops[kind])"]:::pass1
        GroupTracks --> MaxScore
        GroupLikely --> MaxScore
    end

    %% 5. Cutoff Calculation
    subgraph Cutoff ["Phase 4: Adaptive Cutoff"]
        MaxScore --> CalcCutoff{"Calculate Dynamic Cutoff"}:::pass1
        SimpleBypass -.->|"If simple query"| CalcCutoff
        
        CalcCutoff -- "Simple Query (e.g. 'cars')" --> HardCutoff["Set Cutoff = -1.0<br/>(Ignore Math, Rely purely on YOLO)"]:::edge
        CalcCutoff -- "Semantic Query" --> MathCutoff["Set Cutoff = Highest Score - 0.045"]:::pass1
        
        HardCutoff --> Filter{Score >= Cutoff?}:::pass1
        MathCutoff --> Filter
        Filter -- "No" --> Discard["Discard segment/video"]:::pass1
    end

    %% 6. Pass 2: DB Lookup & Clustering
    subgraph Pass2 ["Phase 5: Resolution & Temporal Clustering"]
        Filter -- "Yes" --> FetchStamps[("SQLite: Fetch timestamps ordered by ordinal")]:::data
        FetchStamps --> ArrayLookup["Instant Lookup:<br/>stamps[ordinal] = seconds"]:::pass2
        
        ArrayLookup --> EncounterCheck{"Is it a tracked encounter?"}:::pass2
        EncounterCheck -- "No (Raw Objects)" --> MergeTime["merge(): Group contiguous frames<br/>Max gap threshold"]:::pass2
        EncounterCheck -- "Yes (Tracked)" --> MergeEncounter["encounter_ranges(): Group by tracker ID<br/>Allow overlapping timestamps for distinct vehicles"]:::edge
        
        MergeTime --> PeakFrame["Select Event Thumbnail (Highest Score)"]:::pass2
        MergeEncounter --> PeakFrame
    end

    %% 7. Delivery
    subgraph Output ["Phase 6: Result Compilation & Delivery"]
        PeakFrame --> BuildJSON["Compile Object Boxes, Tracker IDs, Timestamps"]:::ui
        BuildJSON --> Sort["Sort globally by: (-score, filename, time)"]:::ui
        Sort --> Browser["Browser Displays Top 24 Events"]:::ui
        
        Browser -- "User clicks" --> StreamVideo["HTTP 206 Byte-Range Video Stream"]:::data
    end
```

### Phase 1: Intent & Entity Extraction (The Hard-Coded Logic)
Before any AI math happens, DriveSearch uses strict regular expressions and hard-coded rules to extract literal intent. This prevents "AI hallucination" where a semantic model might confuse the word "cars" for a road without cars.
- **Label Extraction:** It scans for known physical YOLO-World objects (like `pedestrian`, `car`, `bicycle`) and handles aliases (e.g., mapping `"people"` to `"pedestrian"`).
- **Weather Intent:** It uses strict regex (e.g., `r"rain(?:y|ing|fall)?"`) to detect weather. Crucially, it checks for negations (`"not raining"`) and object confusion (`"snow tires"` instead of snow).
- **Light Intent:** It specifically checks for `"headlights"` or `"taillights"`.
- **Simple Bypass:** If you *only* typed `"cars"`, it skips the math entirely and relies strictly on the object detector.

### Phase 2: Semantic Encoding
Your text phrase is passed to the **Google SigLIP 2** AI model to be converted into a **768-dimensional vector**. 
- If a specific weather condition was detected in Phase 1 (e.g., "rain"), DriveSearch actually injects highly-engineered, hard-coded prompt sentences (like `"a wet road on a rainy day"`) alongside competing alternative weather conditions to force the AI to clearly separate them.

### Phase 3: The Math Sprint (Pass 1)
DriveSearch loops through every indexed video shard on disk:
- **Zero-Copy Loading:** It opens `embeddings.npy` using `mmap_mode="r"`, reading directly from the OS cache without expensive RAM allocation.
- **Matrix Multiplication:** It uses fast SIMD CPU instructions (`cosine()` function) to multiply your search phrase vector against all frame vectors in the video simultaneously.
- **Evidence Grouping (The SQL Mask):** It queries SQLite for frames where YOLO-World actually saw the objects you requested. If you asked for a "pedestrian" and YOLO didn't see one, that frame's score is instantly overridden to **`-Infinity`**. It does the same for tracked vehicle encounters and headlights.

### Phase 4: Adaptive Cutoff Filter
Not all queries are equally easy. A broad query like `"car"` might have a top score of `0.22`, while a specific query like `"bicycle near red mailbox"` might have a top score of `0.12`.
DriveSearch calculates an **adaptive cutoff**: `TopScore - 0.045`. 
- Any video that never reaches this cutoff is immediately discarded, saving thousands of unnecessary database queries.
- For simple queries (e.g., just `"cars"`), it sets the cutoff to `-1.0` to return all detected objects regardless of semantic score.

### Phase 5: Resolution & Temporal Clustering (Pass 2)
For the winning videos that passed the cutoff, DriveSearch fetches the timestamp array from SQLite.
- Because the arrays are perfectly aligned (`stamps[919]` is Row 919), there are **no slow SQL JOINS**. It is an instant `O(1)` memory lookup taking `< 0.0001 ms`.
- **Temporal Clustering:** A red truck driving past spans several frames. A `merge()` function looks at contiguous high-scoring frames and clusters them into one single "Event." If the event involves a tracked vehicle, it uses `encounter_ranges()` to allow overlapping timestamps for distinct passing vehicles.

### Phase 6: Delivery
The engine compiles the peak frame thumbnails, tracker IDs, and timestamps, sorts the global top 24 events, and returns them to the browser in under 75 milliseconds.

---

## 6.1. The Future of Intent Parsing (Moving Beyond Regex)

You might notice that **Phase 1** relies heavily on hard-coded regex phrases. While this can feel "brittle" compared to modern AI, it is a deliberate architectural trade-off. 

**Why use regex?**
1. **The "Blindness" of Contrastive Models:** Models like SigLIP/CLIP are great at finding "vibes," but fail at logic and negation. If you ask SigLIP for `"A road without cars"`, it activates the "car" concept and returns frames filled with cars. The hard-coded parsing allows DriveSearch to rigidly enforce that a physical object exists via YOLO.
2. **Sub-Millisecond Speed:** Regex rules execute in ~0.05ms. Asking an LLM to extract intent would take 200-800ms, destroying the goal of sub-75ms real-time keystroke searches.
3. **Ambiguity Prevention:** Hard-coded masks prevent the AI from confusing physical descriptions (`"snow tires"`) with environmental requests (`"find footage of snow"`).

**Proposed Improvements for the Future:**
If we want to remove the brittle regex rules while keeping the system fast and local, here are three progressive architectural upgrades:

1. **Zero-Shot Text Classification (Fastest & Easiest):** Instead of regex, use a tiny, lightning-fast text classifier model (e.g., distilled BERT) running locally via ONNX. It would categorize queries into buckets (`weather:rain`, `object:headlight`) in 5-15ms, handling typos naturally.
2. **Local LLM Pre-Processing (Smartest):** Put a small local LLM (like Llama 3 8B or Phi-3) in the loop to extract a JSON intent structure (`objects`, `weather`, `lighting`, `negation`). It understands complex logic (`"cars passing by but not raining"`), but sacrifices real-time keystroke speed, likely requiring a traditional "Search" button.
3. **Shift to a Multi-Modal LLM (The Ultimate Goal):** Abandon embeddings entirely and use a Vision-Language Model (VLM like LLaVA or a local GPT-4o equivalent). During indexing, the VLM generates rich textual captions for every frame. Search queries then run a fast semantic text search against the captions. This offers infinite flexibility but makes indexing significantly slower and more computationally expensive.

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

### How Thumbnails Load in 0.2 Milliseconds
Your browser receives HTML containing:
```html
<img src="/media/1/c9962a9bcc9b45be947f2d30086c2d91/frame/919">
```
When your browser requests that URL, FastAPI’s `MediaResponse` handler (`drivesearch/web.py`) does **zero search and zero database joins**:
1. It reads `shard = "c9962a9b..."` and `ordinal = 919` from the URL.
2. It looks at the disk folder:
   `data/index/shards/c9962a9bcc9b45be947f2d30086c2d91/919.jpg`
3. It sends that JPEG file directly to your browser.
Total time: **$\approx 0.2\text{ milliseconds}$**!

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
