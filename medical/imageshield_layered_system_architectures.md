# 🛡️ ImageShield — Modular Layered System Architectures

This document breaks down **ImageShield** into clean, independent layered architectures. Each core defense layer, detection mode, and supporting product feature is separated so you can implement, test, and document them individually in your project report or presentation.

---

## 1. Protection Pipeline — Layer 1 Architecture (Face-Only Adversarial Shield)

**Goal:** Disrupt open-source face-swappers (InsightFace/InSwapper) and diffusion editors (Stable Diffusion VAE/LoRA) while keeping smooth skin visually clean ($SSIM \ge 0.94$) and processing fast ($1.5\text{s} - 8\text{s}$).

```text
+-------------------------------------------------------------------------+
| LAYER 1.1: INPUT & MULTI-FACE ROI EXTRACTION                            |
|  • Full-Resolution RGB Image (in RAM) + User-Selected Face Indices      |
|  • RetinaFace / MediaPipe detects all faces                             |
|  • Expand selected face bounding box(es) by +20% (hair, ears, jawline)  |
+-------------------------------------------------------------------------+
                                    │
                                    ▼
+-------------------------------------------------------------------------+
| LAYER 1.2: TEXTURE-ADAPTIVE JND NOISE BUDGETING                         |
|  • Compute Sobel edge gradient magnitude |∇I(x,y)| on padded face crop  |
|  • Assign low noise cap (ε_min = 3/255) to smooth skin (cheeks/forehead)|
|  • Assign high noise cap (ε_max = 12/255) to edges (brows, beard, hair) |
+-------------------------------------------------------------------------+
                                    │
                                    ▼
+-------------------------------------------------------------------------+
| LAYER 1.3: EXPECTATION OVER TRANSFORMATION (EoT) LOOP                   |
|  • Apply differentiable transforms inside every optimization step:      |
|    - Differentiable JPEG Simulation (Quality 70–90)                     |
|    - Random Bilinear Resize (0.7x – 1.2x)                               |
|    - Mild Gaussian Blur & ±5% Brightness/Contrast Jitter                |
+-------------------------------------------------------------------------+
                                    │
                                    ▼
+-------------------------------------------------------------------------+
| LAYER 1.4: FROZEN SURROGATE OPTIMIZATION (PGD)                          |
|  • Stealth Tier (1.5s): PyTorch ArcFace embedding divergence            |
|  • Social Tier  (3.5s): ArcFace + Full EoT compression survival         |
|  • Fortress Tier (8.0s): ArcFace + SD VAE latent-space distortion       |
|  • Update perturbation δ via signed gradient descent, clamped to JND map|
+-------------------------------------------------------------------------+
                                    │
                                    ▼
+-------------------------------------------------------------------------+
| LAYER 1.5: FEATHERED ALPHA COMPOSITING                                  |
|  • Resize shielded face crop back to original box dimensions            |
|  • Blend seamlessly into full-resolution photo via Gaussian alpha mask  |
|  • Output: Layer-1 Shielded Full-Resolution RGB Image (in RAM)          |
+-------------------------------------------------------------------------+
```

---

## 2. Protection Pipeline — Layer 2 Architecture (Full-Image Watermark Trap)

**Goal:** Embed an invisible, zero-checkerboard, resize-proof cryptographic grid across the **entire** image so untouched background regions stay verifiable even if an AI regenerates the face.

```text
+-------------------------------------------------------------------------+
| LAYER 2.1: COLOR-SPACE ISOLATION (CHANNEL-DISJOINT)                     |
|  • Convert Layer-1 RGB image to OpenCV YCrCb                            |
|  • Isolate Luminance (Y) channel; leave Cr/Cb untouched for Layer 1     |
+-------------------------------------------------------------------------+
                                    │
                                    ▼
+-------------------------------------------------------------------------+
| LAYER 2.2: CANONICAL 512x512 RESIDUAL NORMALIZATION                     |
|  • Resize Y channel to fixed 512x512 canonical canvas                   |
|  • Partition into 16x16 grid (256 blocks of 32x32 pixels each)          |
|  • Ensures exact block alignment even after external resizing/sharing   |
+-------------------------------------------------------------------------+
                                    │
                                    ▼
+-------------------------------------------------------------------------+
| LAYER 2.3: VARIANCE-AWARE AC-PAIR DWT-DCT EMBEDDING                     |
|  • Generate deterministic 1024-bit secret key (4 bits/block via seed)   |
|  • Apply 1-level Haar DWT -> 2D DCT on mid-frequency LH & HL subbands   |
|  • NEVER touch DC [0,0] or LL subband (eliminates checkerboard tiles)   |
|  • Embed bits via differential AC pairs: (2,3) vs (3,2), etc.           |
|  • Scale strength by block local std-dev (gentle on walls, firm on hair)|
+-------------------------------------------------------------------------+
                                    │
                                    ▼
+-------------------------------------------------------------------------+
| LAYER 2.4: FULL-RESOLUTION RESIDUAL INJECTION                           |
|  • Compute subtle residual: Δ_512 = Y_watermarked_512 - Y_orig_512      |
|  • Upsample Δ_512 to original (H, W) and add to original Y channel      |
|  • Convert YCrCb -> RGB and encode as lossless PNG (never low-Q JPEG)   |
+-------------------------------------------------------------------------+
                                    │
                                    ▼
+-------------------------------------------------------------------------+
| LAYER 2.5: CLOSED-LOOP COUPLING VERIFIER                                |
|  • Re-check ArcFace cosine similarity drop & watermark recovery (>92%)  |
|  • If Layer 2 weakened Layer 1 by >0.05, run 5 micro-adjustment steps   |
|  • Output: Final Dual-Shielded PNG + SHA-256 / pHash / Metrics          |
+-------------------------------------------------------------------------+
```

---

## 3. Deepfake Detection — Mode A Architecture (Proactive Shielded Analysis)

**Goal:** Deliver deterministic $95\% - 99\%$ verification, pixel-level tamper localization, and a scrubbing tripwire for any image previously protected by ImageShield.

```text
+-------------------------------------------------------------------------+
| MODE A.1: CANONICAL NORMALIZATION & SUBBAND EXTRACTION                  |
|  • Convert uploaded suspect photo to OpenCV YCrCb -> Y channel          |
|  • Resize Y channel to canonical 512x512 -> split into 16x16 blocks     |
|  • Extract 1-level Haar DWT (LH, HL) + 2D DCT per block                 |
+-------------------------------------------------------------------------+
                                    │
                                    ▼
+-------------------------------------------------------------------------+
| MODE A.2: DIFFERENTIAL BIT DECODING & SPATIAL SMOOTHING                 |
|  • Sum signed AC-pair differences across LH + HL (majority voting)      |
|  • Compare extracted 1024 bits against secret cryptographic grid        |
|  • Apply 3x3 spatial window smoothing to sharpen intact vs broken zones |
+-------------------------------------------------------------------------+
                                    │
                                    ▼
+-------------------------------------------------------------------------+
| MODE A.3: 3-STATE DETERMINISTIC CLASSIFIER                              |
|  • Evaluate Top-Quartile Accuracy (background) vs Low-Region Accuracy   |
|    [State 1] Overall >= 85%, Tampered < 4%  -> VERIFIED AUTHENTIC       |
|    [State 2] BG >= 80%, Local Region <= 65% -> LOCALIZED DEEPFAKE CAUGHT|
|    [State 3] Uniformly Degraded (60%–78%)   -> PURIFICATION / SCRUBBING |
|    [No Grid] Top-Quartile < 65%             -> ROUTE TO MODE B (PASSIVE)|
+-------------------------------------------------------------------------+
                                    │
                                    ▼
+-------------------------------------------------------------------------+
| MODE A.4: FORENSIC TAMPER HEATMAP GENERATOR                             |
|  • Render Green overlay on intact original blocks                       |
|  • Render Red overlay on shattered AI-modified blocks                   |
|  • Output: Deterministic Verdict + Confidence + Block Telemetry JSON    |
+-------------------------------------------------------------------------+
```

---

## 4. Deepfake Detection — Mode B Architecture (General / Unshielded Analysis)

**Goal:** Provide maximum possible reliability on **external, unshielded internet photos**—catching both full AI deepfakes and manual Photoshop/splicing edits without getting trapped in 40–60% coin-flip averages.

```text
+-------------------------------------------------------------------------+
| MODE B.1: PREPROCESSING & REGION SEGMENTATION                           |
|  • Triggered automatically when Mode A detects no ImageShield watermark |
|  • Detect face bounding box (interior face ROI vs surrounding bg ring)  |
|  • Extract raw EXIF / C2PA metadata headers before pixel transforms     |
+-------------------------------------------------------------------------+
                                    │
          ┌─────────────────────────┼─────────────────────────┐
          ▼                         ▼                         ▼
+-------------------+     +-------------------+     +-------------------+
| SIGNAL 1:         |     | SIGNAL 2:         |     | SIGNAL 3:         |
| SEMANTIC AI ViT   |     | MANUAL EDIT ELA   |     | SRM NOISE & FFT   |
| • Pretrained ViT  |     | • Re-save JPEG 90 |     | • High-pass SRM   |
|   (Deepfake v2)   |     | • Compute 16x16   |     |   residual var:   |
| • Dynamic id2label|     |   error grid      |     |   Face vs BG ring |
|   class mapping   |     | • Peak/Median ELA |     | • 2D FFT spectral |
|   (prevents label |     |   ratio catches   |     |   roll-off score  |
|   inversion bugs) |     |   manual splices  |     |   + EXIF check    |
+-------------------+     +-------------------+     +-------------------+
          │                         │                         │
          └─────────────────────────┼─────────────────────────┘
                                    │
                                    ▼
+-------------------------------------------------------------------------+
| MODE B.2: NOISY-OR PEAK-BOOSTED FUSION ENGINE                           |
|  • Replaces naive linear averaging (which drags strong detections down) |
|  • Formula: P_final = 1 - (1 - P_vit) * (1 - P_ela) * (1 - P_srm)       |
|  • Any strong specialist alert raises the final manipulation score      |
+-------------------------------------------------------------------------+
                                    │
                                    ▼
+-------------------------------------------------------------------------+
| MODE B.3: CALIBRATED PROBABILISTIC VERDICT                              |
|  • >= 70%: POTENTIALLY MANIPULATED | <= 35%: LIKELY AUTHENTIC           |
|  • 36%–69%: INCONCLUSIVE (Heavy Compression / Ambiguous Artifacts)      |
|  • Output: Transparent 3-Signal Breakdown + Probabilistic Disclaimer    |
+-------------------------------------------------------------------------+
```

---

## 5. Supporting Feature Architectures (Modular Breakdown)

### 5.1 Zero-Storage RAM-Only Privacy & Hash Registry Architecture

```text
+-------------------------------------------------------------------------+
| 1. IN-MEMORY INGESTION LAYER                                            |
|  • FastAPI UploadFile read directly into io.BytesIO / NumPy RAM buffer  |
|  • Zero disk writes (no /tmp files, no local uploads folder, no S3)     |
+-------------------------------------------------------------------------+
                                    │
                                    ▼
+-------------------------------------------------------------------------+
| 2. METADATA-ONLY CRYPTOGRAPHIC REGISTRY (PostgreSQL / SQLite)           |
|  • Store ONLY: Case ID, SHA-256 hash, perceptual hash (pHash),          |
|    salted watermark key ID, protection tier, and UTC timestamp          |
+-------------------------------------------------------------------------+
                                    │
                                    ▼
+-------------------------------------------------------------------------+
| 3. EXPLICIT MEMORY PURGE & TELEMETRY                                    |
|  • Delete raw pixel buffers & call gc.collect() immediately on response |
|  • Return ram_purge_ms telemetry to frontend Privacy Ledger badge       |
+-------------------------------------------------------------------------+
```

---

### 5.2 Live Red-Team Arena & Compression Stress-Tester Architecture

```text
+-------------------------------------------------------------------------+
| 1. PLATFORM COMPRESSION SIMULATOR                                       |
|  • WhatsApp Standard: Resize max 1280px + JPEG Quality 75               |
|  • Instagram 1080px:  Resize 1080px + JPEG Quality 80                   |
|  • Screenshot + Crop: 5% border crop + re-encode                        |
+-------------------------------------------------------------------------+
                                    │
                                    ▼
+-------------------------------------------------------------------------+
| 2. PARALLEL LIVE ATTACK RUNNER (RAW vs SHIELDED)                        |
|  • Feed both compressed Raw and Shielded images into InsightFace        |
|    (buffalo_l + inswapper_128.onnx) onto a target body/scene            |
+-------------------------------------------------------------------------+
                                    │
                                    ▼
+-------------------------------------------------------------------------+
| 3. SIDE-BY-SIDE BENCHMARK TELEMETRY                                     |
|  • Compute ArcFace Identity Cosine Similarity (e.g., 0.83 -> 0.16)      |
|  • Measure Layer 2 Watermark Survival % after compression               |
|  • Output: Side-by-side attack proof images + Delta Impact Score        |
+-------------------------------------------------------------------------+
```

---

### 5.3 Two-Way Chrome Extension (Manifest V3) Architecture

```text
+-----------------------------------+   +---------------------------------+
| OUTBOUND: AUTO-SHIELD INTERCEPTOR |   | INBOUND: RIGHT-CLICK SCANNER    |
| (content.js on Social Web Apps)   |   | (background.js Context Menu)    |
+-----------------------------------+   +---------------------------------+
| 1. Observe <input type="file">    |   | 1. User right-clicks web image  |
| 2. Intercept selected photo       |   | 2. Select "Scan with ImageShield|
| 3. POST /v1/shield (FastAPI)      |   | 3. POST /v1/verify (FastAPI)    |
| 4. Swap FileList via DataTransfer |   | 4. Render Shadow-DOM floating   |
| 5. Upload proceeds seamlessly     |   |    trust badge + tamper preview |
+-----------------------------------+   +---------------------------------+
```

---

### 5.4 One-Click Takedown Evidence PDF Architecture

```text
+-------------------------------------------------------------------------+
| 1. EVIDENCE AGGREGATION (IN-RAM)                                        |
|  • Pull Case ID, UTC Timestamp, Original & Suspect SHA-256 / pHash      |
|  • Bundle Suspect Image + Red/Green Forensic Tamper Heatmap             |
+-------------------------------------------------------------------------+
                                    │
                                    ▼
+-------------------------------------------------------------------------+
| 2. REGULATORY & POLICY TEMPLATING (ReportLab)                           |
|  • Auto-format technical findings into non-consensual imagery grievance |
|  • Align declaration with StopNCII & India IT Rules (2021)              |
+-------------------------------------------------------------------------+
                                    │
                                    ▼
+-------------------------------------------------------------------------+
| 3. STREAMING PDF EXPORT                                                 |
|  • Render PDF directly to io.BytesIO and stream as application/pdf      |
+-------------------------------------------------------------------------+
```

---

### 5.5 B2B Developer API Sandbox & Tiered Presets Architecture

```text
+-------------------------------------------------------------------------+
| 1. UNIFIED REST API GATEWAY (FastAPI)                                   |
|  • POST /v1/shield  |  POST /v1/verify  |  POST /v1/redteam             |
|  • Hardware-aware router (auto-detects CUDA / MPS / CPU fallback)       |
+-------------------------------------------------------------------------+
                                    │
                                    ▼
+-------------------------------------------------------------------------+
| 2. INTERACTIVE DEVELOPER SANDBOX (React Frontend)                       |
|  • Live cURL / Python / JS snippet generator with preset toggles        |
|  • Real-time latency telemetry & batch GPU cost estimator (~₹0.15/img)  |
+-------------------------------------------------------------------------+
```