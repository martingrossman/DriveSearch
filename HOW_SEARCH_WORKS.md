# How Search Works in DriveSearch

DriveSearch finds moments in local footage from phrases such as `foggy road with cars`. It compares your words with images sampled from the recordings, then uses indexed evidence such as object boxes or vehicle lights to decide which samples qualify. Each result shows a time range and a preview of its highest-scoring frame.

## Contents

- [Index a mixed library](#index-a-mixed-library)
- [How footage becomes searchable](#how-footage-becomes-searchable)
- [How DriveSearch parses a phrase](#how-drivesearch-parses-a-phrase)
- [How a frame becomes a result](#how-a-frame-becomes-a-result)
- [Worked snow search](#worked-snow-search)
- [Worked examples with different phrases](#worked-examples-with-different-phrases)
- [From search hit to playback](#from-search-hit-to-playback)
- [Review model evidence](#review-model-evidence)

## Index a mixed library

1. After setup, put conventional files such as MP4 or WebM and camera `.parquet` files in `data/videos/`. Subfolders work. A camera Parquet must contain binary JPEGs and the camera timestamp columns listed in the [technical reference](ALGORITHM.md#camera-parquet).
2. Start DriveSearch with `./start.sh` on macOS or Linux or `.\start.ps1` on Windows. Open the app at `http://127.0.0.1:8765/`.
3. In **Manage index**, choose **Frames per second** and **Object detection**, then click **Index footage**. The browser starts at 1 FPS for a fresh library and accepts 0.1–10 FPS. **Single pass** indexes scene embeddings and object boxes. **Two passes for fog** adds contrast-enhanced detection, box verification, and headlight and taillight tracking.
4. Type a description and click **Search**. Choose a result to open the recording at the time shown on its preview.

In **Manage index**, **Index source** shows the directory or single recording the running server is using. The source command prints the saved selection for the next CLI run or server start. If you have selected a single file or the previous Parquet collection, `source --videos` switches back to the mixed library. Restart the browser server after a source change.

```sh
.venv/bin/python -m drivesearch source
.venv/bin/python -m drivesearch source --videos
```

On Windows, use `.\.venv\Scripts\python.exe` in place of `.venv/bin/python`. To index a single recording, pass its file path inside the data directory to `source`. It gets a separate index. For a directory library, indexing removes entries absent from the active folder and skips recordings with matching settings and assets. New searches and search-setting changes use the existing index. [CLI source command](drivesearch/__main__.py#L263) · [Indexing](drivesearch/indexer.py#L134)

## How footage becomes searchable

```mermaid
flowchart TD
    V["Video or camera Parquet"] --> F["Sample images and record their timestamps"]
    F --> E["SigLIP 2 represents the whole scene"]
    F --> O["YOLO-World finds labeled objects"]
    E --> A["Save one embedding row per sample"]
    O --> S["Store box labels and coordinates in SQLite"]
    F --> T["Store sample times in SQLite"]
    A --> N["The sample ordinal connects these records"]
    S --> N
    T --> N
```

An **embedding** is a list of numbers the model uses to represent an image or phrase. SigLIP 2 produces 768 numbers for each sampled image. A phrase like `foggy road` produces another list in the same space. **Cosine similarity** compares the direction of the two lists. A higher score means a closer match in the model's representation.

A **sample ordinal** is the sample's position in one recording, starting at zero. At 2 FPS, ordinal `2` means the third sample, which might have been captured at `1.074` seconds. Row `2` in `embeddings.npy` describes that image. SQLite gives its timestamp and any detected boxes. A conventional video has a corresponding `2.jpg` preview. For a Parquet recording, the timestamp identifies the original JPEG.

A **shard** is the directory for one published version of a recording's index assets. It contains its embedding array and any preview or playback files generated for it. Search memory-maps the embedding arrays, so the operating system can load their contents as needed. DriveSearch still uses memory for the blocks it scores and the results it keeps. [Index assets](drivesearch/indexer.py#L44) · [Vector scan](drivesearch/search.py#L35)

## How DriveSearch parses a phrase

The same phrase can ask for weather, objects, and lamps. For example, `cars with headlights in fog` uses a car detection, a tracked headlight pair, and the fog rule when it takes the weather path. The complete phrase also tells the scene model what to rank highly.

| What the parser reads | How it affects the search |
| --- | --- |
| Weather | Recognizes clear, sunny, fog, snow, and rain. It handles nearby negation and terms such as `fog lights` and `snow tires`. A standalone `Foggy?` ranks by fog reference descriptions. A detailed phrase such as `cars in heavy snowfall` uses the snow rule for eligibility and the full phrase for ranking. |
| Objects | Matches whole words and supported plurals, longest term first. `People` maps to `pedestrian`. Each requested label must appear at the same sample, subject to the option for likely cars. |
| Vehicle lights | Recognizes terms such as `headlights`, `head lamps`, `taillights`, and `rear lights`. The sample must overlap a tracked interval for the requested light type. |
| Other details | Wording such as `red`, `next to`, `crossing`, or `at dusk` influences the overall image-text score. The boxes supply object presence. The image preview lets you check color, distance, and position. |

Ordinary words such as `winding road` work directly with the stored scene embeddings. On the weather path, a bare weather term needs a high enough score for the condition and a lead over the closest competing description. [Weather parser](drivesearch/weather.py) · [Object and light parsing](drivesearch/search.py#L15)

## How a frame becomes a result

Open **Search settings** to choose a matching mode.

| Mode | What happens |
| --- | --- |
| **Automatic** | The browser default. When a weather rule applies, the frame must pass the weather checks and the requested object and light checks. If zero frames in the library pass and all thresholds are blank, the app can show **Possible matches** from the typed words. Those candidates still need the requested object and light evidence. |
| **Strict weather filtering** | Keeps the weather rule when it applies and returns an empty list if no frame qualifies. Requests to `/api/search` that omit `mode` use this setting. |
| **Direct text similarity** | Ranks by similarity to the typed phrase without applying a weather rule. Object and light requirements still apply. |

A weather check takes the best score against a positive description and the best score against a competing description. The positive score must clear the **Minimum weather score** and lead its competitor by the **Weather margin**. These two settings control eligibility. The **Minimum result score** controls which eligible matches become results. Setting any of the three thresholds disables Automatic fallback. Click **Apply and search** to rerun the query. **Restore defaults** clears the thresholds and selects Automatic.

With **Minimum result score** blank, a frame usually needs a score within 0.045 of the best eligible score in its evidence group. Simple light queries can include all eligible tracked runs before the result limit. Qualifying frame samples merge when they are consecutive and the time gap is at most `1.75 / sampling FPS` seconds. A likely-vehicle result can instead follow a single encounter, so two vehicles can produce overlapping time ranges. The browser shows up to 24 segments, ordered by their peak scores. [Cutoffs and segments](drivesearch/search.py#L196) · [Search settings](drivesearch/static/index.html#L45)

## Worked snow search

Consider these illustrative cosine scores for the query `snow`. The default snow minimum is 0.075 and the default margin is 0.015. Positive snow descriptions include snowfall, snow on the ground, and snow along the verges of a road with bare pavement.

| Sample | Best snow score | Best competing score | Lead | Outcome |
| --- | ---: | ---: | ---: | --- |
| A | 0.173 | 0.133 | 0.040 | Passes the weather rule. |
| B | 0.149 | 0.135 | 0.014 | Clears the minimum and falls below the required margin. |
| C | 0.090 | 0.060 | 0.030 | Passes the weather rule with a lower ranking score. |

If A has the highest eligible score in the library, the result cutoff is `0.173 − 0.045 = 0.128`. A becomes a result candidate. B is removed by the weather margin, and C falls below the result cutoff. Lowering **Weather margin** to `0.013` would admit B in this example. Lowering **Minimum result score** alone would help C. [Snow references and defaults](drivesearch/weather.py#L74) · [Filtering equations](ALGORITHM.md#weather-rules)

## Worked examples with different phrases

### Pedestrian in rain

Say the index has pedestrian boxes on dry or cloudy footage, and every frame with a pedestrian fails the rain rule. In **Strict weather filtering**, the search returns zero segments. With the default **Automatic** settings, those pedestrian frames can appear as **Possible matches**, ordered by their similarity to `pedestrian in rain`. A wet-road frame without a pedestrian box stays ineligible. If any frame in the library passes both gates, Automatic stays on the weather path. [Automatic fallback](drivesearch/search.py#L180)

### Compound labels and open descriptions

| Phrase | How the parser reads it |
| --- | --- |
| `cars in heavy snowfall` | Requires a car box and, when weather filtering is on, a passing snow score and margin. The full phrase can favor heavier snowfall in the ranking. |
| `a police car next to a car` | Requires distinct `police car` and `car` labels at the same frame. The complete phrase influences ranking. Open the preview to check where the two objects are. |
| `snow or rain` | Uses direct text similarity because the phrase offers weather alternatives. Run the conditions separately for individual weather-filtered searches. |
| `car or truck` | Requires both object labels at the same frame. |
| `road without cars` | The word `cars` still activates the car-box requirement. `Empty winding road at dusk` gives an open scene description with no required label. |

[Label matching](drivesearch/search.py#L19) · [Weather matching](drivesearch/weather.py#L122)

### Headlights, taillights, and likely vehicles

Use **Oncoming headlights** or **Taillights** after indexing with **Two passes for fog**. The lamp tracker samples at 10 FPS and looks for persistent pairs. An indexed sample must land within a tracked interval for the requested lamps. In `oncoming headlights`, direction is part of the wording used for the scene score. Yellow and red overlays mark the two lamp types.

An ordinary `cars` search requires accepted car boxes. Turn on **Include likely vehicles from headlights and taillights** to include cars inferred from tracked lamps. The encounter tracker can link a lamp pair and nearby car boxes into one vehicle's result. The preview badges show evidence for that encounter, and playback overlays can show other detections in the frame. Other labels in the phrase still require detections. Look at the preview to confirm a likely vehicle, since reflections or glare can resemble lamps. [Lamp tracking](drivesearch/headlights.py) · [Search evidence](drivesearch/search.py#L127)

## From search hit to playback

A result card uses the highest-scoring frame in the segment. For example, consecutive 2 FPS samples at 1.074 and 1.517 seconds can form one result. If the first sample scored higher, the preview shows that frame and the player seeks to 1.074 seconds. The range ends one sample interval after the last hit, capped at the recording's duration.

- **Conventional video previews** come from the small JPEGs saved during indexing.
- **Camera Parquet previews** come from the original recording. The server looks up the sample timestamp in SQLite, then reads the matching JPEG bytes from Parquet. These recordings have a separate H.264 MP4 for playback, with the original capture times preserved.
- **Video playback** uses the original MP4 or M4V when it meets the playback requirements. Otherwise DriveSearch creates a browser-friendly H.264 MP4 when it indexes the recording. The browser can read byte ranges for the parts it needs.

[Preview and video responses](drivesearch/web.py#L47) · [Playback requirements](ALGORITHM.md#frame-and-video-responses)

## Review model evidence

Open **Detection review** to inspect the active library. Use **Evidence** to choose **YOLO-World v2 · objects**, **Weak vehicle candidates**, **Object tracks**, or **Lamp tracker · light pairs**. A weak candidate is a car or truck box below the main detector cutoff. You can filter candidates by whether another nearby box or a lamp pair supports them. Object tracks let you follow the same detected class across samples and inspect positions estimated across a missed sample.

For an existing detector or candidate box, choose **Correct**, **Change class**, or **False positive**, or use **Undo**. **Reset decision** returns a reviewed box to pending. The editor records revisions in a separate annotation database and shows the updated status in the review gallery. **Annotation report & backup** shows counts and lets you download the history. Search and playback use the indexed model predictions. [Review controls](drivesearch/static/review.html) · [Annotation workflow](ALGORITHM.md#detection-review-and-experiments)
