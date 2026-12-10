# Unifying Search and Review Architecture

## Objective
The user wants to redesign the DriveSearch architecture so that all media files (videos and parquets) can exist in one target location, build into a single unified search index, and still support the manual annotation pipeline. Currently, the annotation pipeline (and the heavy `prq-review` index) is hard-coupled to the `data/prq` directory via the `store.review` flag.

## Architecture Diagrams

### 1. Storage & Indexing Architecture
This diagram contrasts the old split architecture with the new unified, lightweight architecture. The key change is the elimination of the heavy `prq-review` SQLite database and the consolidation of all media paths into one metadata index.

```mermaid
graph TD
    subgraph Old Architecture (Heavy)
        MP4[MP4 / WebM] --> |data/videos/| StdIndex[Standard Index\nmetadata.sqlite3]
        PRQ[Parquet Files] --> |data/prq/| RevIndex[Review Index\nprq-review/metadata.sqlite3\nIncludes heavy JPEG BLOBs]
    end

    subgraph New Unified Architecture (Lightweight)
        UnifiedMedia[All Media\nMP4, WebM, Parquet] --> |data/videos/| Indexer[Lightweight Indexer]
        Indexer --> SQL[Unified Database\nmetadata.sqlite3\n- Bounding Boxes\n- Timestamps\n- NO JPEGs]
        Indexer --> Ann[Annotations Database\nannotations.sqlite3\n- Human Reviews\n- False Positives]
        Indexer --> Shards[Vector Shards\n- embeddings.npy]
    end
```

### 2. Dynamic Review Workflow (Search & Extraction)
This diagram illustrates how the web frontend requests frames, and how the backend dynamically extracts full-resolution JPEGs from the original Parquet files using PyArrow instead of relying on heavy database BLOBs or thousands of `.jpg` thumbnail files.

```mermaid
sequenceDiagram
    participant Browser as Web Browser (/review)
    participant API as FastAPI Backend (web.py)
    participant DB as SQLite (metadata.sqlite3)
    participant Parquet as Parquet Source File

    Note over Browser, Parquet: 1. Loading the Review Queue
    Browser->>API: GET /api/review/frames (Request pending detections)
    API->>DB: Query `review_predictions` view (boxes & ordinals)
    DB-->>API: Return ordinals and box coordinates
    API-->>Browser: JSON Results (No images included)
    
    Note over Browser, Parquet: 2. Fetching the high-res image dynamically
    Browser->>API: GET /media/{video_id}/{shard}/frame/{ordinal}
    API->>DB: Query `frames` table for exact `timestamp_us`
    DB-->>API: timestamp_us = 1,534,000
    
    API->>Parquet: _records(path) stream batches via PyArrow
    Note right of Parquet: Seeks to the exact microsecond<br/>timestamp and extracts binary payload.
    Parquet-->>API: Yield binary JPEG payload
    
    API-->>Browser: HTTP 200 OK (Content-Type: image/jpeg)
```

## Key Files & Context
- `drivesearch/store.py`: The `Store` class hardcodes `self.review = True` and sets the database path to `INDEX / "prq-review"` when the input path is `data/prq` or when the `review` flag is passed.
- `drivesearch/indexer.py`: The indexer checks `store.review` to determine whether to compute `scene_scores` and whether to pass `review_text` and `verifier` to `index_video`. 
- `drivesearch/review.py`: Contains the SQL schema for `review_images`, `review_scene_scores`, etc. and the logic for publishing evidence. It expects `store.review` to be true.
- `drivesearch/__main__.py`: The CLI hardcodes the `--prq` flag to trigger the review behavior.
- `drivesearch/web.py`: The web API routes under `/review` and `/api/review` explicitly check `if not store.review: raise HTTPException(...)`.
- `drivesearch/annotations.py`: Manages the human decisions database, currently hardcoded to sit next to the video folder in `Store.__init__`.

## Current Behavior
1. `Store` is initialized. If `selected_source()` returns `data/prq` OR if `review=True` is passed, it sets `self.review = True`.
2. If `self.review = True`:
   - DB goes to `data/index/prq-review/`.
   - `annotations.sqlite3` is initialized.
   - `review_images` (BLOBs) and `review_scene_scores` are created and populated during indexing.
   - Web API endpoints for review are enabled.
3. If `self.review = False`:
   - DB goes to `data/index/`.
   - No annotations, no BLOBs, no pre-computed scene matrices.

## Proposed Strategy: Unified Lightweight Annotation

The user has opted for **Lightweight Annotations**. We will decouple the annotation UI and tracking logic from the heavy BLOB storage (`review_images`) and pre-computed matrices (`review_scene_scores`). 

We will make the following architectural changes:

### 1. Unify the Store and Remove `prq` Hardcoding
- Modify `drivesearch/store.py`. Remove the logic that forces `self.review = True` and changes the database path to `prq-review` when `data/prq` is detected.
- All media, regardless of extension or directory (within `data/videos` or `data/prq`), will map to the standard unified `data/index/metadata.sqlite3` database.
- We will turn the annotation/review capabilities ON by default for the unified index, but in a "lightweight" mode. 
- Initialize `annotations.sqlite3` (pointing to `data/annotations/videos.sqlite3` or similar) in the standard index setup.

### 2. Strip Heavy Review Dependencies
- **Remove `review_images` (BLOBs):** The `/review` UI and SQL views currently rely on `review_images` to fetch JPEGs. We will modify `drivesearch/review.py` to drop the `review_images` table from the schema.
- **Update SQL Views:** Modify `review_predictions`, `review_yolo`, and `review_siglip` views to remove `i.jpeg`.
- **Remove `review_scene_scores`:** We will drop the pre-calculated matrix generation from `review.py` and `indexer.py`. The `review_siglip` view will be removed or altered to rely on standard dynamic search queries.
- **Remove `publish_evidence` BLOB writing:** Remove the `db.executemany("INSERT INTO review_images...")` from `publish_evidence`.

### 3. Dynamic Parquet Image Extraction
To maintain high-fidelity reviews without database or disk bloat, we will extract full-resolution frames directly from Parquet files on demand.
- **Update `drivesearch/web.py` (`MediaResponse`):** Modify the `__call__` method in `MediaResponse`. When the frontend requests a specific frame (`/media/{video_id}/{shard}/frame/{ordinal}`), check if the underlying file is a `.parquet`.
- **Query the Timestamp:** If it is a Parquet, query the SQLite `frames` table for the exact microsecond `timestamp_us` associated with that `ordinal`.
- **Extract via PyArrow:** Utilize existing PyArrow logic in `camera_parquet.py` (e.g. `_records`) to jump to that timestamp and extract the binary JPEG payload directly from the Parquet file.
- **Stream Response:** Stream the binary JPEG bytes directly back as the HTTP response.
- **Benefits:** This entirely replaces the need for `review_images` SQLite BLOBs or storing thousands of `.jpg` thumbnails inside `data/index/shards/` for Parquet files.

### 4. Adapt the Indexing Pipeline
- In `drivesearch/indexer.py`, ensure that `extensions` includes `.parquet` unconditionally, not just when `store.review` is true.
- Enable `weak_vehicles` and `headlights` tracking (`detector_mode="fog"`) as optional features for the unified index, rather than being locked to the review mode.
- Prevent the creation of static `.jpg` thumbnails for Parquet files during indexing, since we will extract them dynamically.

### 5. Adapt the Web API and Frontend
- In `drivesearch/web.py`, remove the `if not store.review: raise HTTPException` blockers on the `/review` endpoints.
- Update `/api/review/frames` to stop expecting base64 BLOB strings from the database and instead return paths/URLs for the frontend to fetch thumbnails/images dynamically via HTTP.
- Ensure the frontend JS (`drivesearch/static/review.js`) correctly constructs image URLs (e.g., `/media/.../frame/{ordinal}`) instead of relying on embedded data URIs.

## Verification
- Run a standard indexing pass on a mixed directory of MP4s and Parquets.
- Verify that `data/index/metadata.sqlite3` is created and is small (no BLOBs).
- Verify that Parquet shards do not contain thousands of `.jpg` thumbnails.
- Open `/review`, verify that predictions are loaded, images are fetched dynamically from the Parquet files via HTTP, and annotations can be successfully saved to `annotations.sqlite3`.