# DriveSearch Algorithms & Mathematical Foundations

DriveSearch is an offline, zero-network semantic video search engine designed for local footage and dashcam archives. It requires no external APIs, cloud services, pre-existing metadata, audio tracks, or filenames during inference. 

This document provides a comprehensive mathematical, algorithmic, and architectural specification of the entire system as implemented in `drivesearch/`.

---

## Table of Contents

1. [System Architecture & Dataflow](#1-system-architecture--dataflow)
2. [Model Foundations: Google SigLIP 2 vs. Standard CLIP](#2-model-foundations-google-siglip-2-vs-standard-clip)
3. [Algorithm 1: Video Container Decoding & Deterministic Sampling](#3-algorithm-1-video-container-decoding--deterministic-sampling)
4. [Algorithm 2: Image Transformation, SAR Correction & Rotation](#4-algorithm-2-image-transformation-sar-correction--rotation)
5. [Algorithm 3: Feature Projection & Float16 Quantization](#5-algorithm-3-feature-projection--float16-quantization)
6. [Algorithm 4: Quantization-Compensated Blocked Cosine Scanning](#6-algorithm-4-quantization-compensated-blocked-cosine-scanning)
7. [Algorithm 5: Competing Hypothesis Weather Disambiguation](#7-algorithm-5-competing-hypothesis-weather-disambiguation)
8. [Algorithm 6: Dynamic Thresholding & Temporal Segment Clustering](#8-algorithm-6-dynamic-thresholding--temporal-segment-clustering)
9. [Algorithm 7: Browser H.264 Proxy Generation & HTTP 206 Streaming](#9-algorithm-7-browser-h264-proxy-generation--http-206-streaming)
10. [Algorithm 8: Advisory Locking, Atomic Publication & Orphan Pruning](#10-algorithm-8-advisory-locking-atomic-publication--orphan-pruning)
11. [Storage Calculator & Capacity Planning Mathematics](#11-storage-calculator--capacity-planning-mathematics)
12. [Numerical Query Walkthrough](#12-numerical-query-walkthrough)
13. [Computational Complexity & Empirical Benchmarks](#13-computational-complexity--empirical-benchmarks)

---

## 1. System Architecture & Dataflow

```mermaid
flowchart TD
    subgraph Ingestion ["1. Video Ingestion & Decoding (media.py)"]
        Raw["Raw Video (data/videos/)"] --> Probe["av.open() Container Probe"]
        Probe --> PTS["Timebase & Origin Calculation"]
        PTS --> Step["Sampling Boundary Step (1/fps)"]
        Step --> SAR["SAR & EXIF Rotation Normalization"]
        SAR --> Thumb["JPEG Thumbnail (384px, q=78)"]
        SAR --> PyTorchBatch["PyTorch Image Batch (224x224)"]
    end

    subgraph FeaturePipeline ["2. Embedding & Sharding (encoder.py, store.py)"]
        PyTorchBatch --> VisionTransformer["SigLIP 2 ViT-B/16 Vision Encoder"]
        VisionTransformer --> L2Norm["Float32 L2 Normalization"]
        L2Norm --> CastFP16["Quantize to IEEE 754 Float16"]
        CastFP16 --> NpySave["Write embeddings.npy (N x 768)"]
        Probe --> CodecCheck{"Direct Playback?<br/>H.264 + AAC in MP4"}
        CodecCheck -- "No" --> FFmpegProxy["FFmpeg libx264 faststart transcode"]
        CodecCheck -- "Yes" --> SourceLink["Direct Source Reference"]
        FFmpegProxy --> PlaybackFile["playback.mp4"]
        NpySave & Thumb & PlaybackFile --> AtomicPub["Atomic Shard Publication (assets.lock + SQLite WAL)"]
    end

    subgraph QueryPipeline ["3. Search & Hypothesis Verification (search.py, weather.py)"]
        UserQuery["Query String"] --> RegexIntent["Weather Intent Regex Classifier"]
        RegexIntent -- "Standard Query" --> SingleText["SigLIP 2 Text Encoder (1, 768)"]
        RegexIntent -- "Weather Intent" --> MultiText["SigLIP 2 Batch Text Encoder (K, 768)"]
        SingleText & MultiText --> MMapScan["Memory-Mapped Exact Cosine Similarity"]
        NpySave -.-> MMapScan
        MMapScan --> BlockEinsum["Blocked Einsum (8,192 rows) with Norm Correction"]
        BlockEinsum --> MarginFilter{"Weather Active?"}
        MarginFilter -- "Yes" --> HypGate["Hypothesis Floor & Margin Gating"]
        MarginFilter -- "No" --> RawSim["Raw Cosine Similarity"]
        HypGate & RawSim --> Cutoff["Dynamic Cutoff Filter: Top - 0.045"]
        Cutoff --> TempCluster["Temporal Cluster & Peak Tracking"]
        TempCluster --> HitSegments["Ranked Event Hits (Start, End, Peak Time)"]
    end
```

---

## 2. Model Foundations: Google SigLIP 2 vs. Standard CLIP

**Source**: `drivesearch/config.py`, `drivesearch/encoder.py`

DriveSearch employs **Google SigLIP 2 Base** (`google/siglip2-base-patch16-224`, 768-dimensional embedding space, 86M vision parameters, 150M total parameters).

### 2.1 The Sigmoid Loss Formulation
Conventional vision-language models (e.g., OpenAI CLIP) utilize a cross-entropy loss normalized over all elements in a mini-batch via softmax (InfoNCE):

$$\mathcal{L}_{\text{CLIP}} = -\frac{1}{B}\sum_{i=1}^B \log \frac{\exp\left(\tau \cdot \mathbf{x}_i^\top \mathbf{y}_i\right)}{\sum_{j=1}^B \exp\left(\tau \cdot \mathbf{x}_i^\top \mathbf{y}_j\right)}$$

Because the denominator couples every negative sample to the batch composition, CLIP's cosine scores shift dynamically depending on distractor presence.

In contrast, **SigLIP 2 replaces the batch-level softmax with pairwise sigmoid cross-entropy**:

$$\mathcal{L}_{\text{SigLIP}} = -\sum_{i=1}^B \left[ \log \sigma\left(t \cdot \mathbf{x}_i^\top \mathbf{y}_i + b\right) + \sum_{j \neq i} \log \sigma\left(-t \cdot \mathbf{x}_i^\top \mathbf{y}_j - b\right) \right]$$

where $\sigma(z) = \frac{1}{1 + e^{-z}}$, $t$ is a learned temperature, and $b$ is a learned bias.

#### Critical Algorithmic Advantages for Video Retrieval:
1. **Calibrated Absolute Probabilities**: Sigmoid loss treats each image-text pair as an independent binary classification task. As a consequence, cosine scores have calibrated physical meaning, allowing DriveSearch to enforce **static similarity floors** (e.g., $\theta_{\text{floor}} = 0.105$) and **fixed hypothesis margins** (e.g., $\Delta_{\text{margin}} = 0.020$) across diverse video libraries.
2. **Fine-Grained Semantic Discriminability**: Road artifacts, raindrops, and windshield wiper blades produce subtle embedding shifts that are overwhelmed by softmax batch competition but accurately isolated by SigLIP 2's uncoupled sigmoid loss.

### 2.2 Tokenizer & Text Projection
- **Vocabulary**: SentencePiece multilingual vocabulary ($256,000$ tokens).
- **Sequence Length**: Fixed length $L = 64$ with max-length zero-padding and truncation.
- **Pooling**: Layer-normalized pooled text output projected to unit sphere $\mathbb{S}^{767} \subset \mathbb{R}^{768}$.

---

## 3. Algorithm 1: Video Container Decoding & Deterministic Sampling

**Source**: `drivesearch/media.py` (`probe()`, `frames()`)

Video indexing must be completely deterministic: indexing a file multiple times, across different machines or frame rates, must extract the exact same frames and timestamps.

### 3.1 Container vs. Stream Timebase Resolution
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

### 3.2 Floating-Point Boundary Stepping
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

## 4. Algorithm 2: Image Transformation, SAR Correction & Rotation

**Source**: `drivesearch/media.py` (`frames()`)

Dashcam and mobile phone cameras frequently embed non-standard geometries:
1. **Non-Square Pixels (Sample Aspect Ratio $\text{SAR} \neq 1$)**: High-efficiency vehicle cameras often compress $1920\times 1080$ scenes into $1440\times 1080$ storage arrays.
2. **Display Matrix Rotation**: Smartphones and inverted dashcam mounts record video right-side-up via EXIF rotation metadata ($90^\circ, 180^\circ, 270^\circ$).

### 4.1 Normalization Pipeline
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

## 5. Algorithm 3: Feature Projection & Float16 Quantization

**Source**: `drivesearch/encoder.py` (`Encoder`), `drivesearch/indexer.py` (`index_video()`)

### 5.1 Vision Encoder Inference
Frames are batched in groups of $B$ (default $B = 24$). Given image batch $\mathbf{X} \in \mathbb{R}^{B \times 3 \times 224 \times 224}$:

$$\mathbf{Z}_{\text{proj}} = \text{SigLIP2VisionModel}(\mathbf{X}) \in \mathbb{R}^{B \times 768}$$

The feature vectors are explicitly normalized in Float32 precision along the embedding dimension:

$$\mathbf{u}_i = \frac{\mathbf{z}_i}{\|\mathbf{z}_i\|_2} = \frac{\mathbf{z}_i}{\sqrt{\sum_{j=1}^{768} z_{i,j}^2 + \epsilon_{\text{norm}}}}$$

where $\mathbf{u}_i \in \mathbb{S}^{767}$ (the 767-dimensional unit sphere).

### 5.2 Storage Representation
Vectors are concatenated for the full video and cast to half-precision Float16:

$$\mathbf{V}_{\text{shard}} = \text{cast}_{\text{float16}}\left( \begin{bmatrix} \mathbf{u}_0 \\ \mathbf{u}_1 \\ \vdots \\ \mathbf{u}_{N-1} \end{bmatrix} \right) \in \mathbb{R}^{N \times 768}$$

Serialized directly to disk as an uncompressed NumPy `.npy` binary:
$$\text{File Size} = 128 \text{ bytes (header)} + (N \times 768 \times 2) \text{ bytes}$$

---

## 6. Algorithm 4: Quantization-Compensated Blocked Cosine Scanning

**Source**: `drivesearch/search.py` (`cosine()`)

### 6.1 Quantization Norm Drift
In Float16, the machine epsilon is $\epsilon_{\text{fp16}} \approx 9.77 \times 10^{-4}$. After casting unit vector $\mathbf{u} \in \mathbb{S}^{767}$ to Float16, its Euclidean norm drifts:

$$\|\mathbf{u}_{\text{fp16}}\|_2 = \sqrt{\sum_{j=1}^{768} (\mathbf{u}_j + \delta_j)^2} \approx 1.0 \pm 0.0025$$

If similarity is computed via raw dot product $\mathbf{u}_{\text{fp16}} \cdot \mathbf{q}$, this norm drift introduces systematic errors of up to $\pm 0.003$ in cosine space—large enough to corrupt calibrated margin decisions ($\Delta_{\text{margin}} = 0.015$).

### 6.2 Chunked Block Einsum with Dynamic Normalization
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

## 7. Algorithm 5: Competing Hypothesis Weather Disambiguation

**Source**: `drivesearch/weather.py`

### 7.1 The Vision-Language Weather Failure Mode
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

### 7.2 Regular Expression Intent Extraction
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

### 7.3 Mathematical Gating Equations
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

### 7.4 Calibrated Rule Matrix (`RULES`)

```
========================================================================================================
Condition   Positive Prompts   Competing Condition Sets Evaluated             Floor (θ)   Margin (Δ)
========================================================================================================
clear       3 reference text   poor_daylight, fog, snow, rain, overcast,       0.105       0.020
                               water, graphics
sunny       3 reference text   poor_daylight, snow, rain, water, graphics      0.100       0.015
fog         4 reference text   sunny, clear, snow, rain, clear_night, graphics 0.105       0.025
snow        5 reference text   fog, rain, clear, sunny, overcast, graphics     0.075       0.015
rain        5 reference text   fog, snow, clear, sunny, overcast, night,       0.105       0.025
                               graphics
========================================================================================================
```

*Note on `graphics` prompt set*: Prompts such as `"a solid red screen, a monochromatic title card or transition with no scenery"` serve as negative distractors that prevent editing fades and camera title cards from scoring as valid weather scenes.

---

## 8. Algorithm 6: Dynamic Thresholding & Temporal Segment Clustering

**Source**: `drivesearch/search.py` (`merge()`, `search()`)

### 8.1 Library-Wide Dynamic Cutoff
Raw similarity scores vary according to query specificity: broad queries (e.g., `"car"`) yield higher peak similarities ($\approx 0.22$) than detailed compound queries (e.g., `"A green bicycle passing a red mailbox"`, peak $\approx 0.12$).

Rather than enforcing an arbitrary static cutoff, DriveSearch calculates an adaptive threshold relative to the best match in the entire video library:

$$S_{\text{top}} = \max_{v \in \text{AllVideos}} S(v)$$
$$\text{Cutoff} = \begin{cases} 
S_{\text{top}} - 0.045 & \text{if user minimum threshold is None} \\ 
\text{user\_minimum} & \text{otherwise} 
\end{cases}$$

Frames with score $< \text{Cutoff}$ are pruned before clustering.

### 8.2 Contiguous Temporal Merging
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

## 9. Algorithm 7: Browser H.264 Proxy Generation & HTTP 206 Streaming

**Source**: `drivesearch/media.py` (`make_proxy()`), `drivesearch/web.py` (`MediaResponse`)

### 9.1 Browser Direct Playback Eligibility
HTML5 `<video>` elements cannot natively seek through arbitrary WebM, VP9, AVI, or non-baseline MP4 containers without buffering or stuttering. A video is certified for direct browser playback without transcoding if and only if:

$$\text{Direct} = \begin{cases}
\text{True} & \text{if } \text{suffix} \in \{\text{.mp4}, \text{.m4v}\} \land \text{codec} = \text{"h264"} \land \text{pix\_fmt} \in \{\text{"yuv420p"}, \text{"yuvj420p"}\} \\
& \quad \land \forall a \in \text{audio}: \text{codec}(a) \in \{\text{"aac"}, \text{"mp3"}\} \land |\text{video\_streams}| = 1 \\
\text{False} & \text{otherwise}
\end{cases}$$

### 9.2 FFmpeg Proxy Pipeline & Faststart Layout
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

### 9.3 HTTP 206 Partial Content Protocol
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

---

## 10. Algorithm 8: Advisory Locking, Atomic Publication & Orphan Pruning

**Source**: `drivesearch/store.py` (`Store`)

### 10.1 Cross-Platform Advisory File Locking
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

### 10.2 Atomic Shard Publication Protocol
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

### 10.3 Interrupted Worker Detection & Garbage Collection
If an indexer process is abruptly killed (power failure, SIGKILL):
1. **Detection**: `store.read_progress()` attempts non-blocking acquisition of `index.lock` (`LOCK_EX | LOCK_NB`). If acquisition succeeds while `progress.json` reports `"state": "running"`, the state is safely marked `"state": "interrupted"`.
2. **Orphan Pruning**: On the next indexing run, `store.prune()` scans `data/index/shards/`:
   $$\mathcal{S}_{\text{disk}} = \{d.\text{name} \mid d \in \text{shards.iterdir}(), \, d.\text{is\_dir}()\}$$
   $$\mathcal{S}_{\text{db}} = \{r[0] \mid r \in \text{SELECT shard FROM videos}\}$$
   $$\mathcal{S}_{\text{orphans}} = \mathcal{S}_{\text{disk}} \setminus \mathcal{S}_{\text{db}}$$
   $$\forall s \in \mathcal{S}_{\text{orphans}}: \text{shutil.rmtree}(s)$$

This guarantees zero disk leaks from aborted runs.

---

## 11. Storage Calculator & Capacity Planning Mathematics

**Source**: `drivesearch/static/storage-calculator.html`

The exact equations governing storage overhead for video library planning:

### 11.1 Fundamental Variables
- $H$: Library duration in hours.
- $T_{\text{sec}} = H \times 3,600$: Total video seconds.
- $f$: Sampling rate in FPS (default $f = 1.0$).
- $N_{\text{frames}} = \lceil T_{\text{sec}} \cdot f \rceil$: Total sampled frames.
- $D = 768$: Embedding dimensions.
- $B_{\text{float16}} = 2\text{ bytes}$: IEEE 754 Float16 width.

### 11.2 Storage Breakdown Equations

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

## 12. Numerical Query Walkthrough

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

## 13. Computational Complexity & Empirical Benchmarks

### 13.1 Asymptotic Complexity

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

### 13.2 Empirical Benchmarks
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

## Summary of Algorithmic Invariants

1. **Zero Approximation**: All searches perform exact Float32 cosine scans over Float16 quantized arrays. No ANN graph construction (HNSW, IVF) is used, guaranteeing 100% recall.
2. **Deterministic Reproducibility**: Given an identical video file, frame extraction boundaries and timestamps remain byte-for-byte identical across all architectures.
3. **Hypothesis Neutrality**: Visual evidence for weather conditions is subjected to competing alternative prompt tests, eliminating glare, overcast, and title card false positives.
4. **Crash-Safe Publication**: Indexing operations commit atomically via SQLite WAL transactions and advisory file locks, ensuring power losses or process interruptions leave no inconsistent data or orphan disk shards.
