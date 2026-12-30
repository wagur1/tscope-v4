# T-SCOPE v4: Multi-Domain Temporal Semantic Pre-Editing & Halo-Guarded Quantization-Group Rate Control for Video Coding for Machines

[![Codecs](https://img.shields.io/badge/Codecs-HEVC%2FH.265%20%7C%20H.264%2FAVC%20%7C%20VP9%20%7C%20AV1-0072BD.svg)](#34-table-iv--cross-codec-generalization)
[![Throughput](https://img.shields.io/badge/T--SCOPE%20IWA-198.0%20FPS%20%40%201080p%20(30.33x%20GMACs%20Red.)-2E7D32.svg)](#35-table-v--multi-resolution-throughput--compute-scaling)
[![Bitstream](https://img.shields.io/badge/Bitstream-100%25%20Standard%20yuv420p-455A64.svg)](#2-architecture--released-checkpoints)
[![Tests](https://img.shields.io/badge/Pytest-71%20passed%20(11%20subtests)-success.svg)](#52-quick-verification--reproduction)

> **T-SCOPE v4** is a dual-mode, standard-compliant spatio-temporal pixel pre-editor and `16×16` Quantization-Group (`QG`) rate controller for **Video Coding for Machines (VCM)**. Coupling an ImageNet-pretrained `ResNet-18` semantic stream and a full-resolution FiLM motion-detail branch with FP32 `6-DOF` Cauchy-IRLS alignment, a motion-warped `H/4` `ConvGRU`, `Smoothstep STE` foreground protection, locked background EMA, and `3×3` halo-guarded non-negative `16×16 QG ΔQP` coarsening via standard `ffmpeg addroi`, T-SCOPE v4 produces **100% standard `yuv420p` bitstreams** decodable by unmodified **HEVC/H.265 (`libx265` LDP/RA)**, **H.264/AVC (`libx264`)**, **VP9 (`libvpx`)**, and **AV1 (`SVT-AV1`)** decoders.

### Quick Links

- **Released v4 Checkpoints (6 multi-domain EMA models):** [`release_ckpts_v4/`](./release_ckpts_v4/)
- **Benchmark Reports & LaTeX Tables:** [`PAPER_SELLING_POINTS_REPORT.md`](./outputs_v4_multidomain/eval_reports/PAPER_SELLING_POINTS_REPORT.md) | [`tables_v4_paper_ready.tex`](./outputs_v4_multidomain/eval_reports/tables_v4_paper_ready.tex) | [`MULTIDOMAIN_BENCHMARK_REPORT.md`](./outputs_v4_multidomain/eval_reports/MULTIDOMAIN_BENCHMARK_REPORT.md)
- **Baseline Comparisons (`PreprocessingICM` TCSVT '24, `AccMPEG` MLSys '22, `How2Compress` ACM MM '25 & Instance Segmentation):** [`SOTA_BASELINES_COMPARISON_V4.md`](./docs/SOTA_BASELINES_COMPARISON_V4.md) | [`PREPROCESSING_ICM_V4_REPORT.md`](./outputs_preprocessing_icm_v4/PREPROCESSING_ICM_V4_REPORT.md) | [`ACCMPEG_V4_REPORT.md`](./outputs_accmpeg_v4/ACCMPEG_V4_REPORT.md) | [`HOW2COMPRESS_VS_TSCOPE_REPORT.md`](./outputs_how2compress_vs_tscope/HOW2COMPRESS_VS_TSCOPE_REPORT.md) | [`INSTANCE_SEGMENTATION_REPORT.md`](./outputs_instance_segmentation/INSTANCE_SEGMENTATION_REPORT.md)
- **Independent `Official SCOPE` Verification (COCO JPEG → HEVC Video Bridge):** [`docs/scope_jpeg_verification/`](./docs/scope_jpeg_verification/) ([`PDF`](./docs/scope_jpeg_verification/BAO_CAO_KIEM_CHUNG_SCOPE_JPEG.pdf) | [`Script`](./scripts/verify_official_scope_jpeg.py))
- **Editable Publication Figures (`.drawio` & Base MATLAB HG2 Scripts):** [`fig_v4_pipeline_overview.drawio`](./docs/figures/fig_v4_pipeline_overview.drawio) | [`docs/figures/matlab_scripts/`](./docs/figures/matlab_scripts/run_all_figures.m)
- **T-SCOPE v3 Archive & Preprint:** [`release_ckpts/`](./release_ckpts/) | [`docs/V3_Q1_BENCHMARK_REPORT.md`](./docs/V3_Q1_BENCHMARK_REPORT.md) | [`paper/main.pdf`](./paper/main.pdf) ([`EN`](./paper/main.tex)) | [`paper/main_vi.pdf`](./paper/main_vi.pdf) ([`VI`](./paper/main_vi.tex))

![T-SCOPE v4 Multi-Domain & Dual-Mode Pipeline Overview](./docs/figures/fig_v4_pipeline_overview.png)
*Figure 1: End-to-end T-SCOPE v4 architecture spanning dual-stream ImageNet `ResNet-18` + full-resolution motion FiLM encoding, shared FP32 `6-DOF` Cauchy-IRLS alignment, warped `H/4` ConvGRU, Smoothstep STE + locked BG EMA, halo-guarded `16×16 QG ΔQP` allocation, FLOP-saving `IWA` inter-frame bypass, and single-teacher Hybrid Real-Codec STE training.*

---

## 1. Two Operating Modes at Inference

`T-SCOPE v4` (`TemporalSCOPEv4Pretrained`, **`7,828,638` parameters**, base width `C = 48`) is trained once across a domain-balanced **4-domain video mixture** (`VisDrone2019-VID`, `MOT17`, `KITTI`/`KITTI-MOTS`, `DAVIS-2017`) using a **single frozen teacher** (`Faster R-CNN ResNet50-FPN v2`, `use_yolov8s = False`), and exposes two deployment modes:

| Operating Mode | Execution Mechanism | Throughput (`RTX PRO 6000`) | Analytical Compute (`GMACs/f`) | Headline Compression (`HEVC/H.265 libx265` LDP & Cross-Codec) |
| :--- | :--- | :---: | :---: | :--- |
| **Mode 1 — `T-SCOPE Full`** (`v4_resnet18_full`) | Runs full dual-stream `ResNet-18` + Motion FiLM, FP32 `6-DOF` Cauchy-IRLS, warped `H/4` ConvGRU (`192` ch), Smoothstep STE, locked BG EMA, and dynamic foreground-safe `16×16 QG ΔQP` on every frame. | `134.9 FPS` (`384p`)<br>`83.9 FPS` (`480p`)<br>`37.6 FPS` (`720p`)<br>`15.1 FPS` (`1080p`) | `123.56 G` (`384p`)<br>`204.65 G` (`480p`)<br>`463.35 G` (`720p`)<br>`1050.27 G` (`1080p`) | **Maximum bitrate reduction:** `-31.83%` `MOT17`, `-24.56%` unseen `MOT20`, `-42.94%` `VisDrone`, `-52.22%` `KITTI-val`, **`-62.22%` `KITTI-MOTS`**, `-30.06%` `DAVIS J&F`, `-51.60%` `H.264/AVC`. |
| **Mode 2 — `T-SCOPE IWA`** (`v4_resnet18_iwa`) | Runs the full dual-stream + ConvGRU stack only on keyframes (`t mod 32 = 0`); on the `31` inter-frames, shared FP32 `6-DOF` Cauchy-IRLS warps attention/background history into a `1,604`-param `H/2` `inter_refine` head (`7→16→4`) with locked BG EMA while reusing keyframe `16×16 QG ΔQP` offsets (`ΔQ_0`). | **`814.7 FPS`** (`384p`)<br>**`677.4 FPS`** (`480p`)<br>**`419.3 FPS`** (`720p`)<br>**`198.0 FPS`** (`1080p`) | **`4.07 G`** (`384p`)<br>**`6.75 G`** (`480p`)<br>**`15.28 G`** (`720p`)<br>**`34.63 G`** (`1080p`) | **Real-time `>198 FPS` at 1080p (`30.33×` / `-96.70%` GMACs reduction)** while strongly outperforming `Official SCOPE` and `How2Compress` (`-22.34%` `MOT17`, `-39.29%` `KITTI-MOTS`, `-27.43%` `VisDrone`, `-35.52%` `H.264/AVC`). |

---

## 2. Architecture & Released Checkpoints

### 2.1. Core Technical Modules

1. **Dual-Stream ImageNet `ResNet-18` + Full-Res Motion FiLM ([`models/temporal_scope_v4.py`](./models/temporal_scope_v4.py)):**
   - **Pretrained Semantic Stream:** ImageNet-pretrained `ResNet-18` (`stem + layer1..3` to `H/16`, `layer4` pruned, `freeze_bn=True`) with `1×1` GroupNorm–GELU projections at `H/16`, `H/8`, and `H/4`.
   - **Full-Resolution Motion-Detail Stream:** Processes `[I_t, ΔI_MC,t]` through three FiLM-conditioned stages (`H`, `H/2`, `H/4`) modulated by `SeverityConditioner` (codec family embedding `e_f ∈ R^8` + 6-D polynomial-hinge basis over normalized severity `s = clip((q - 22)/25, 0, 1)`).
   - **Compute Efficiency:** Operating the semantic backbone at `H/4–H/16` reduces analytical compute by **`10.3%`** relative to the from-scratch `v3` U-Net (`123.56` vs. `137.78 GMACs/frame` at `640×384`) despite `+28.2%` more parameters (`7.83M` vs. `6.11M`).
2. **Shared FP32 `6-DOF` Cauchy-IRLS Alignment & Warped `H/4` ConvGRU:**
   - Two-scale (`H/8 → H/4`) Cauchy-weighted IRLS Gauss–Newton (`δ = 0.04`, Levenberg–Marquardt damping `10^-2`) estimates global 6-DOF affine camera motion in FP32 without an optical-flow network.
   - Integrates **`< 0.75`-px static identity snapping** (eliminating bilinear resampling blur on tripod footage) and **soft sensor-noise coring** (`τ_core = 0.012`).
   - Drives a `3×3` `TemporalConvGRUCell` (`192` channels) on border-masked warped hidden states in `T-SCOPE Full`, and warps attention/background buffers for `inter_refine` in `T-SCOPE IWA`.
3. **Smoothstep STE Foreground Protection & Locked Background EMA:**
   - Sharpens raw attention `A_t` via a Hermite Smoothstep Straight-Through Estimator (`[0.12, 0.58]`) so interior foreground pixels saturate to `1.0` while background collapses cleanly to `0.0`.
   - Applies bounded severity-gated foreground refinement (`Δ_obj`) and blends multi-scale Gaussian background blur with warped history via static-confidence-locked EMA, enabling high `SKIP`/`MERGE` efficiency across 32-frame GOPs.
4. **Halo-Guarded Non-Negative `16×16 QG ΔQP` Rate Control & FLOP-Saving `IWA` Bypass:**
   - Dilates `A_eff` with a `3×3` max-pool Halo Guard before pooling onto native `16×16`-px Quantization Groups (`24×40` at `640×384`): `A_QG = 0.50 · AvgPool_16(A_guard) + 0.50 · MaxPool_16(A_guard)`.
   - Locks every foreground/boundary cell (`A_QG ≥ 0.38`) strictly to **`ΔQP = 0.0`**, applying strictly non-negative coarsening **`ΔQP ∈ [0.0, +7.14]`** to background QGs via horizontal run-length-merged `ffmpeg addroi` (`q_offset = ΔQP / 51 ∈ [0, +0.14]`).
   - In **`T-SCOPE IWA`**, 31 inter-frames per 32-frame GOP bypass the ResNet-18, motion encoder, ConvGRU, and decoder via the `1,604`-parameter `H/2` `inter_refine` head and statically reuse keyframe `16×16 QG ΔQP` offsets (`ΔQ_0`), reducing GOP compute by **`30.33×` (`-96.70%`)**.
5. **Single-Teacher Hybrid Real-Codec STE Training ([`video_codecs/hybrid_x265_ste.py`](./video_codecs/hybrid_x265_ste.py), [`losses/vcm_temporal_loss.py`](./losses/vcm_temporal_loss.py)):**
   - Forward pass executes real `ffmpeg` **HEVC/H.265 (`libx265`, 75%)** and **H.264/AVC (`libx264`, 25%)** in `yuv420p` (`aq-mode=2`); backward gradients propagate through a differentiable `8×8 DCT + 16×16 MC` proxy in FP32 via STE.
   - Supervised **exclusively** by a single frozen `Faster R-CNN ResNet50-FPN v2` teacher (`use_yolov8s = False`), keeping `YOLOv8s`, `RT-DETR-l`, `RetinaNet`, `FCOS`, `Mask R-CNN`, `YOLOv8s-seg`, and `ByteTrack` strictly zero-shot.

### 2.2. Upgrade Summary: `T-SCOPE v3 → T-SCOPE v4`

| Technical Dimension | `T-SCOPE v3` | `T-SCOPE v4` |
| :--- | :--- | :--- |
| **Encoder Backbone** | Single-stream from-scratch U-Net (`H → H/8`, [`models/temporal_scope.py`](./models/temporal_scope.py)) | **Dual-Stream Encoder** ([`models/temporal_scope_v4.py`](./models/temporal_scope_v4.py)): ImageNet `ResNet-18` (`stem + layer1..3`, `freeze_bn=True`) + full-res motion-detail FiLM branch |
| **Parameters & Compute (`640×384`, GOP=32)** | `6.11M` params (`6,108,814`)<br>`137.78` (`Full`) / `4.52` (`IWA`) `GMACs/f` | **`7.83M` params (`7,828,638`, `+28.2%`)**<br>**`123.56` (`Full`, `-10.3%`)** / **`4.07` (`IWA`, `-9.8%`)** `GMACs/f` |
| **Training Corpus** | Single domain: 4 `MOT17` pedestrian sequences | **4-Domain Balanced Mixture** ([`vcm_datasets/multi_domain_dataset.py`](./vcm_datasets/multi_domain_dataset.py)): `VisDrone2019-VID` (30%), `MOT17` (25%), `KITTI`/`KITTI-MOTS` (25%), `DAVIS-2017` (20%) — 100% sequence-disjoint splits |
| **Training Schedule & Precision** | 3-shard `FP16` Model Soup on Kaggle T4 | **Unified Single-Run `BF16`** ([`scripts/train_multidomain_colab.py`](./scripts/train_multidomain_colab.py)): `16` epochs (`6` proxy + `10` real-codec STE, `12,800` clips / `51,200` frames, `0` FP32 fallbacks, `0.2×` backbone LR, `EMA=0.999`) |
| **Codec Coverage** | `HEVC/H.265 (libx265)` & `H.264/AVC (libx264)` | Adds **HEVC Random Access (`bframes=4`)** and zero-shot **VP9 (`libvpx`)** & **AV1 (`SVT-AV1`)** via [`scripts/eval_multidomain_suite.py`](./scripts/eval_multidomain_suite.py) |

<details>
<summary>T-SCOPE v3 Reference Architecture Diagrams (Preprocessing Module & v3 Pipeline)</summary>

![T-SCOPE Spatio-Temporal Preprocessing Module](./docs/figures/fig_preprocessing_module.png)
![T-SCOPE v3 Pipeline Overview](./docs/figures/fig_pipeline_overview.png)

</details>

### 2.3. Released Checkpoints (`release_ckpts_v4/`)

All six checkpoints are trained under the identical 4-domain 16-epoch BF16 schedule (`seed=2026`, `best_ema.pt` from Stage 2):

| Checkpoint File | Architecture (`arch`) | Variant | Params | File Size | Stage-2 `best_val` | GPU & Wall Time |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| [`v4_resnet18_full_tscope.pt`](./release_ckpts_v4/v4_resnet18_full_tscope.pt) | `v4_resnet18` | `full_tscope` | `7.83M` | `29.98 MB` | `4.3765` | `L4` (`126.5m`) |
| [`v4_resnet18_iwa_gop_qp_reuse.pt`](./release_ckpts_v4/v4_resnet18_iwa_gop_qp_reuse.pt) | `v4_resnet18` | `iwa_gop_qp_reuse` | `7.83M` | `29.98 MB` | `4.5941` | `A100` (`67.3m`) |
| [`v4_resnet18_wo_ctu_delta_qp.pt`](./release_ckpts_v4/v4_resnet18_wo_ctu_delta_qp.pt) | `v4_resnet18` | `wo_ctu_delta_qp` | `7.83M` | `29.98 MB` | `4.3075` | `A100` (`68.3m`) |
| [`v4_resnet18_spatial_only_scope.pt`](./release_ckpts_v4/v4_resnet18_spatial_only_scope.pt) | `v4_resnet18` | `spatial_only_scope` | `7.83M` | `29.98 MB` | `4.1480` | `A100` (`67.9m`) |
| [`v3_unet_multidomain_full_tscope.pt`](./release_ckpts_v4/v3_unet_multidomain_full_tscope.pt) | `v3_unet` | `full_tscope` | `6.11M` | `23.35 MB` | `5.0122` | `L4` (`139.3m`) |
| [`v3_unet_multidomain_iwa_gop_qp_reuse.pt`](./release_ckpts_v4/v3_unet_multidomain_iwa_gop_qp_reuse.pt) | `v3_unet` | `iwa_gop_qp_reuse` | `6.11M` | `23.35 MB` | `5.1722` | `A100` (`67.5m`) |

---

## 3. Benchmark Results

> **Evaluation Protocol:** All rate–accuracy benchmarks encode contiguous **32-frame GOPs** (`keyint=32`, `min-keyint=32`, `scenecut=0`) in `yuv420p` at `640×384` across `CRF ∈ {27, 32, 37, 42}`. Bitrates are measured from exact PTS-ordered video packet bytes via `ffprobe`. Rate savings use monotonic **PCHIP BD-BR** (JCTVC-E137) with **10,000-resample paired clip-block bootstrap 95% confidence intervals** — **negative values (`-X%`) indicate bitrate reduction at equal machine-vision accuracy**. All figures below are verified 300-DPI PNG outputs generated from [`outputs_v4_multidomain/eval_reports/`](./outputs_v4_multidomain/eval_reports/) via our Base MATLAB HG2 suite.

![T-SCOPE v4 Multi-Domain BD-BR & Multi-Resolution Throughput](./docs/figures/fig_v4_multidomain_comparison.png)
*Figure 2: Multi-domain BD-BR compression across eight benchmarks on `HEVC/H.265 (libx265 LDP)` (left) and neural inference throughput scaling from `384p` to `1080p` on RTX PRO 6000 (right).*

### 3.1. Table I — Multi-Domain Object Detection & ByteTrack MOT (`HEVC/H.265 libx265 LDP, GOP=32`)

![8-Benchmark Multi-Domain RD Curves](./docs/figures/fig_v4_rd_curves_multidomain.png)
*Figure 3: Monotonic PCHIP rate–accuracy curves across all eight multi-domain detection, tracking, and instance segmentation benchmarks on `HEVC/H.265 (libx265 LDP, CRF ∈ {27, 32, 37, 42})`.*

| Method | MOT17 FR50 *(51c)* | MOT17 YO50 *(51c)* | MOT17 HOTA | MOT20\* FR50 *(30c)* | MOT20\* YO50 *(30c)* | MOT20\* HOTA | VisDrone FR50 *(40c)* | VisDrone YO50 *(40c)* | VisDrone HOTA | KITTI-val FR50 *(20c)* | KITTI-val YO50 *(20c)* | KITTI-val HOTA | UA-DETRAC\* FR50 *(40c)* | UA-DETRAC\* HOTA |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Direct HEVC/H.265 Anchor` | +0.00% | +0.00% | +0.00% | +0.00% | +0.00% | +0.00% | +0.00% | +0.00% | +0.00% | +0.00% | +0.00% | +0.00% | +0.00% | +0.00% |
| `Official SCOPE` *(arXiv '26)* | +0.34% | +3.22% | +1.59% | -2.57% | +7.24% | +9.31% | -5.30% | +5.55% | -6.00% | -27.70% | -3.80% | -14.01% | -4.81% | -0.89% |
| `How2Compress-Adapted` *(Disjoint)* | +0.46% | +1.65% | -- | -- | -- | -- | -- | -- | -- | -- | -- | -- | -- | -- |
| `How2Compress-Orig` *(70/30 Bridge)* | -12.41% | -7.01% | -- | -- | -- | -- | -- | -- | -- | -- | -- | -- | -- | -- |
| **`T-SCOPE IWA` *(Ours, >198 FPS)*** | -22.34% | -24.99% | -20.89% | -18.71% | -16.49% | -11.61% | -27.43% | -34.72% | -35.30% | -16.61% | -17.98% | -35.91% | -8.12% | **-36.87%** |
| **`T-SCOPE Full` *(Ours, Max Comp.)*** | **-31.83%** | **-34.94%** | **-31.65%** | **-24.56%** | **-19.58%** | **-19.97%** | **-42.94%** | **-44.07%** | **-40.95%** | **-52.22%** | **-49.87%** | **-61.74%** | **-27.07%** | -34.20% |

*\*Unseen zero-shot domains (`MOT20` and `UA-DETRAC`). All `MOT17` rows are unified on the exact same 51 held-out clips (`MOT17-11` + `MOT17-13`, `1,632` frames). Selected 95% bootstrap CIs — **`T-SCOPE Full`**: `MOT17` FR50 `[-36.6, -27.8]`, YO50 `[-40.3, -30.2]`; `MOT20` FR50 `[-28.9, -17.2]`, YO50 `[-26.8, -15.1]`. **`T-SCOPE IWA`**: `MOT17` FR50 `[-29.3, -18.6]`, YO50 `[-32.4, -17.9]`; `MOT20` FR50 `[-23.4, -13.8]`, YO50 `[-21.2, -11.0]`.*

### 3.2. Table II — Zero-Shot Generalization Across Five Detector Families (`HEVC/H.265 libx265 LDP`)

Only `Faster R-CNN R50-FPN v2` is used as a frozen training teacher; `YOLOv8s`, `RT-DETR-l`, `RetinaNet R50-FPN v2`, and `FCOS R50-FPN` are strictly zero-shot:

| Method | M17 FRCNN | M17 YOLOv8s | M17 RT-DETR | M17 RetinaNet | M17 FCOS | M20 FRCNN | M20 YOLOv8s | M20 RT-DETR | M20 RetinaNet | M20 FCOS |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Direct HEVC/H.265 Anchor` | +0.00% | +0.00% | +0.00% | +0.00% | +0.00% | +0.00% | +0.00% | +0.00% | +0.00% | +0.00% |
| `Official SCOPE` *(arXiv '26)* | +0.34% | +3.22% | +2.97% | +0.06% | -1.25% | -2.57% | +7.24% | +1.11% | -3.44% | -2.73% |
| **`T-SCOPE IWA` *(Ours, >198 FPS)*** | -22.34% | -24.99% | -22.05% | -18.49% | -22.19% | -18.71% | -16.49% | -18.81% | -13.31% | -17.84% |
| **`T-SCOPE Full` *(Ours, Max Comp.)*** | **-31.83%** | **-34.94%** | **-30.12%** | **-31.49%** | **-34.70%** | **-24.56%** | **-19.58%** | **-24.50%** | **-20.52%** | **-23.77%** |

### 3.3. Table III — Zero-Shot Real-GT Instance Segmentation (`HEVC/H.265 libx265 LDP`)

Evaluated zero-shot with `Mask R-CNN R50-FPN v2` and `YOLOv8s-seg` on pixel/RLE ground-truth annotations (`KITTI-MOTS-val` 90 clips, `DAVIS-2017-val` 49 clips `J&F`, `MOTS20-11` 28 clips):

| Method | KITTI-MOTS MR50 *(95% CI)* | KITTI-MOTS YO50 *(95% CI)* | DAVIS MR J&F | DAVIS YO J&F | MOTS20-11 MR50 *(95% CI)* | MOTS20-11 MR50:95 | MOTS20-11 YO50 *(95% CI)* |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Direct HEVC/H.265 Anchor` | +0.00% | +0.00% | +0.00% | +0.00% | +0.00% | +0.00% | +0.00% |
| `Official SCOPE` *(arXiv '26)* | -20.50% `[-24.5, -16.2]` | -17.92% `[-22.7, -12.0]` | -6.73% | -1.84% | +0.36% `[-5.2, +8.7]` | -1.99% | +6.81% `[-4.8, +24.6]` |
| **`T-SCOPE IWA` *(Ours, >198 FPS)*** | -39.29% `[-43.8, -33.5]` | -33.33% `[-38.6, -27.5]` | -13.07% | -11.63% | +3.96% `[-10.8, +15.6]` | -9.38% | -2.38% `[-17.5, +13.3]` |
| **`T-SCOPE Full` *(Ours, Max Comp.)*** | **-62.22%** `[-65.7, -58.3]` | **-60.66%** `[-64.8, -56.2]` | **-30.06%** | **-28.27%** | **-19.10%** `[-26.7, -12.8]` | **-21.14%** | **-28.38%** `[-31.9, -16.6]` |

*Note: On handheld `MOTS20-11`, `T-SCOPE IWA` retains per-frame `6-DOF` Cauchy-IRLS warping inside `inter_refine` while broadcasting keyframe `16×16 QG ΔQP` (`ΔQ_0`) across the 32-frame GOP (still achieving `-9.38%` `AP@[.5:.95]` vs. `-1.99%` for `Official SCOPE`), while dynamic per-frame QG allocation in `T-SCOPE Full` reaches `-19.10%` MR50 / `-28.38%` YO50.*

### 3.4. Table IV — Cross-Codec Generalization

Evaluated across jointly trained **HEVC/H.265 (`libx265 LDP`)** & **H.264/AVC (`libx264`)** and zero-shot **HEVC/H.265 Random Access (`libx265 RA, bframes=4`)**, **VP9 (`libvpx`)**, and **AV1 (`SVT-AV1`)** without retraining:

![Cross-Codec and Random-Access RD Curves](./docs/figures/fig_v4_crosscodec_rd_curves.png)
*Figure 4: Cross-codec rate–accuracy curves across `HEVC/H.265 (libx265 LDP/RA)`, `H.264/AVC (libx264)`, zero-shot `VP9 (libvpx)`, and zero-shot `AV1 (SVT-AV1)`.*

| Method | KITTI-MOTS<br>`HEVC/H.265` LDP *(90c)*<br>MR50 / YO50 | KITTI-MOTS<br>`H.264/AVC` (`libx264`, *30c*)<br>MR50 / YO50 | MOT17<br>`HEVC/H.265` LDP *(51c)*<br>FR50 / YO50 | MOT17<br>`HEVC/H.265` RA `B=4` *(30c)*<br>FR50 / YO50 | MOT17<br>`VP9` (`libvpx`, *25c*)<br>FR50 / YO50 | MOT17<br>`AV1` (`SVT-AV1`, *25c*)<br>FR50 / YO50 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Direct Codec Anchor` | +0.00% / +0.00% | +0.00% / +0.00% | +0.00% / +0.00% | +0.00% / +0.00% | +0.00% / +0.00% | +0.00% / +0.00% |
| **`T-SCOPE IWA`** *(>198 FPS)* | -39.29% / -33.33%<br>`[-43.8, -33.5]` | -35.52% / -32.84%<br>`[-40.3, -29.7]` | -22.34% / -24.99%<br>`[-29.3, -18.6]` | -22.80% / -22.81%<br>`[-36.8, -12.4]` | -19.09% / -16.22%<br>`[-71.8, +24.1]` | -53.12% / -3.03%<br>`[-63.2, +57.5]` |
| **`T-SCOPE Full`** *(Max Comp.)* | **-62.22%** / **-60.66%**<br>`[-65.7, -58.3]` | **-51.60%** / **-49.58%**<br>`[-56.1, -46.6]` | **-31.83%** / **-34.94%**<br>`[-36.6, -27.8]` | **-33.15%** / **-33.63%**<br>`[-42.2, -25.2]` | **-46.58%** / **-48.28%**<br>`[-75.0, +4.9]` | **-58.23%** / **-27.84%**<br>`[-66.0, +28.7]` |

*Intervals listed below each row are 95% bootstrap CIs for the primary column metric (`MR50` on KITTI-MOTS, `FR50` on MOT17). Zero-shot `YOLOv8s AP50` 95% CIs for `T-SCOPE Full`: `H.264/AVC` `[-55.4, -44.9]`, `HEVC/H.265 RA` `[-45.6, -26.1]`, `VP9 (libvpx)` `[-75.4, -16.6]`, `AV1 (SVT-AV1)` `[-72.8, -7.4]`.*

### 3.5. Table V — Multi-Resolution Throughput & Compute Scaling

Neural inference latency, throughput (FPS), and analytical compute (`GMACs/f`) across full 32-frame GOPs on an **NVIDIA RTX PRO 6000** GPU:

| Resolution | Full (`ms/f`) | Full (`FPS`) | Full (`GMACs/f`) | IWA (`ms/f`) | **IWA (`FPS`)** | **IWA (`GMACs/f`)** | Speedup | GMACs Reduction |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `384p` (`640×384`) | 7.41 | 134.91 | 123.56 | **1.23** | **814.72** | **4.07** | **6.04×** | **30.33×** |
| `480p` (`848×480`) | 11.92 | 83.89 | 204.65 | **1.48** | **677.37** | **6.75** | **8.08×** | **30.33×** |
| `720p` (`1280×720`) | 26.57 | 37.64 | 463.35 | **2.38** | **419.25** | **15.28** | **11.14×** | **30.33×** |
| `1080p` (`1920×1088`) | 66.23 | 15.10 | 1050.27 | **5.05** | **198.04** | **34.63** | **13.12×** | **30.33×** |

### 3.6. Table VI — Consolidated 8-Variant Architecture & Component Ablation (`HEVC/H.265 libx265 LDP`)

![5-Detector Zero-Shot Generalization and 8-Variant Ablation](./docs/figures/fig_v4_detectors_and_ablation.png)
*Figure 5: Zero-shot generalization across five detector families on `MOT17`/`MOT20` (left) and 8-variant architecture, dataset, and component ablation across domains (right).*

| Variant | M17 FR50 *(51c)* | M17 YO50 *(51c)* | M20 FR50 | M20 YO50 | VD FR50 | VD YO50 | KITTI FR50 | KITTI HOTA | KM MR50 | KM YO50 | DAVIS J&F | MOTS20 MR50 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `v3_mot17_full` *(U-Net, MOT17-only)* | -13.22% | -24.67% | -12.60% | -11.44% | +0.42% | -7.59% | -10.61% | -11.84% | -5.52% | -3.88% | -8.79% | -8.37% |
| `v3_mot17_iwa` *(U-Net IWA, MOT17-only)* | -9.27% | -13.77% | -9.19% | -7.13% | +14.22% | +7.25% | -13.40% | -9.31% | -5.08% | -2.84% | -2.91% | -11.49% |
| `v3_unet_md_full` *(U-Net, Multi-Domain)* | -14.93% | -21.39% | -14.22% | -11.61% | -14.44% | -19.07% | -37.50% | -53.54% | -52.85% | -52.43% | -19.64% | -17.10% |
| `v3_unet_md_iwa` *(U-Net IWA, Multi-Domain)* | -7.22% | -12.05% | -6.00% | -6.48% | +5.56% | +2.24% | -23.05% | -24.09% | -35.70% | -31.54% | -5.55% | -14.29% |
| `v4_resnet18_spatial_only` *(w/o MC+GRU, QG)* | -22.93% | -28.80% | -24.00% | -18.81% | -38.08% | -34.13% | -37.80% | -42.88% | -43.64% | -42.17% | -22.97% | -2.37% |
| `v4_resnet18_wo_ctu` *(w/o 16×16 QG ΔQP)* | -27.79% | -33.71% | -23.97% | **-20.29%** | -39.01% | -34.28% | -44.44% | -47.82% | -50.73% | -46.78% | -23.76% | -4.47% |
| **`T-SCOPE IWA` *(v4, >198 FPS)*** | -22.34% | -24.99% | -18.71% | -16.49% | -27.43% | -34.72% | -16.61% | -35.91% | -39.29% | -33.33% | -13.07% | +3.96% |
| **`T-SCOPE Full` *(v4, Complete)*** | **-31.83%** | **-34.94%** | **-24.56%** | -19.58% | **-42.94%** | **-44.07%** | **-52.22%** | **-61.74%** | **-62.22%** | **-60.66%** | **-30.06%** | **-19.10%** |

### 3.7. Table VII — Raw ByteTrack MOT Operating Points (`CRF 32` & `CRF 37`, `HEVC/H.265 libx265 LDP`)

| Dataset | Method | CRF 32 `bpp` | CRF 32 `MOTA / IDF1 / HOTA` | CRF 37 `bpp` | CRF 37 `MOTA / IDF1 / HOTA` |
| :--- | :--- | ---: | ---: | ---: | ---: |
| `MOT17 (51c)` | `Direct HEVC/H.265 Anchor` | 0.0927 | 36.2 / 43.4 / 36.7 | 0.0418 | 31.7 / 38.9 / 32.8 |
| `MOT17 (51c)` | `Official SCOPE` *(arXiv '26)* | 0.0936 | 35.9 / 43.0 / 36.6 | 0.0429 | 32.1 / 38.9 / 33.0 |
| `MOT17 (51c)` | **`T-SCOPE IWA` *(>198 FPS)*** | 0.0622 | 36.0 / 43.6 / 36.1 | 0.0287 | 31.6 / 39.0 / 32.0 |
| `MOT17 (51c)` | **`T-SCOPE Full` *(Max Comp.)*** | **0.0604** | 36.0 / 42.7 / 36.6 | **0.0287** | 32.1 / 38.6 / 32.6 |
| `MOT20 (30c)` | `Direct HEVC/H.265 Anchor` | 0.0720 | 26.8 / 36.4 / 30.4 | 0.0330 | 22.5 / 32.1 / 26.3 |
| `MOT20 (30c)` | `Official SCOPE` *(arXiv '26)* | 0.0742 | 26.3 / 36.3 / 30.2 | 0.0347 | 22.2 / 31.2 / 25.6 |
| `MOT20 (30c)` | **`T-SCOPE IWA` *(>198 FPS)*** | **0.0543** | 26.7 / 37.3 / 30.5 | **0.0265** | 21.4 / 29.9 / 24.5 |
| `MOT20 (30c)` | **`T-SCOPE Full` *(Max Comp.)*** | 0.0549 | 26.7 / 37.3 / 30.4 | 0.0271 | 21.9 / 32.1 / 25.9 |
| `VisDrone (40c)` | `Direct HEVC/H.265 Anchor` | 0.0915 | 12.7 / 22.2 / 19.1 | 0.0321 | 9.4 / 16.8 / 14.4 |
| `VisDrone (40c)` | `Official SCOPE` *(arXiv '26)* | 0.0874 | 12.1 / 21.9 / 19.1 | 0.0323 | 9.0 / 16.4 / 14.8 |
| `VisDrone (40c)` | **`T-SCOPE IWA` *(>198 FPS)*** | 0.0458 | 11.8 / 20.5 / 17.8 | 0.0175 | 8.5 / 15.5 / 13.8 |
| `VisDrone (40c)` | **`T-SCOPE Full` *(Max Comp.)*** | **0.0457** | 13.0 / 22.0 / 18.3 | **0.0174** | 8.6 / 15.6 / 14.1 |
| `KITTI-val (20c)` | `Direct HEVC/H.265 Anchor` | 0.1265 | 22.7 / 42.9 / 30.8 | 0.0605 | 18.1 / 37.0 / 25.7 |
| `KITTI-val (20c)` | `Official SCOPE` *(arXiv '26)* | 0.1082 | 21.9 / 42.6 / 30.7 | 0.0529 | 16.6 / 36.2 / 25.7 |
| `KITTI-val (20c)` | **`T-SCOPE IWA` *(>198 FPS)*** | 0.0603 | 22.1 / 42.9 / 30.5 | 0.0284 | 13.1 / 29.6 / 20.9 |
| `KITTI-val (20c)` | **`T-SCOPE Full` *(Max Comp.)*** | **0.0465** | 23.9 / 44.4 / 32.1 | **0.0246** | 17.9 / 36.3 / 25.9 |
| `UA-DETRAC (40c)` | `Direct HEVC/H.265 Anchor` | 0.0498 | -0.9 / 59.1 / 47.0 | 0.0219 | 2.3 / 56.9 / 43.8 |
| `UA-DETRAC (40c)` | `Official SCOPE` *(arXiv '26)* | 0.0501 | 8.6 / 60.4 / 47.3 | 0.0228 | 11.8 / 57.8 / 44.0 |
| `UA-DETRAC (40c)` | **`T-SCOPE IWA` *(>198 FPS)*** | **0.0382** | 7.5 / 60.6 / 47.5 | **0.0175** | 8.0 / 59.9 / 45.9 |
| `UA-DETRAC (40c)` | **`T-SCOPE Full` *(Max Comp.)*** | 0.0383 | 5.1 / 60.8 / 47.8 | 0.0179 | 7.7 / 59.4 / 45.2 |

### 3.8. Table VIII — Foreground ROI vs. Background Quality (`CRF 37` PSNR & `5-Scale MS-SSIM`)

Quantifying semantic bit redistribution across four domains (`16` clips/domain, `HEVC/H.265 libx265 LDP`):

![Foreground ROI vs Background PSNR and MS-SSIM](./docs/figures/fig_v4_fg_bg_quality.png)
*Figure 6: Foreground ROI versus background PSNR and 5-scale MS-SSIM at `CRF 37` across `KITTI-MOTS`, `MOT17`, `VisDrone`, and `DAVIS-2017`.*

| Domain *(FG Area %)* | Method | `bpp` (`32 / 37`) | FG PSNR (dB) | BG PSNR (dB) | `Δ(FG - BG)` (dB) | FG MS-SSIM | BG MS-SSIM |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `KITTI-MOTS (6.1%)` | `Direct HEVC/H.265 Anchor` | 0.161 / 0.076 | 22.77 | 25.11 | -2.34 | 0.9345 | 0.9210 |
| `KITTI-MOTS (6.1%)` | `Official SCOPE` | 0.139 / 0.066 | 22.70 | 22.95 | -0.25 | 0.9350 | 0.8913 |
| `KITTI-MOTS (6.1%)` | **`T-SCOPE IWA`** | 0.070 / 0.032 | 21.50 | 22.26 | -0.76 | 0.9064 | 0.8487 |
| `KITTI-MOTS (6.1%)` | **`T-SCOPE Full`** | **0.051 / 0.027** | 21.99 | 21.45 | **+0.53** | 0.9123 | 0.8208 |
| `MOT17 (20.3%)` | `Direct HEVC/H.265 Anchor` | 0.092 / 0.041 | 25.08 | 27.70 | -2.62 | 0.9429 | 0.9451 |
| `MOT17 (20.3%)` | `Official SCOPE` | 0.093 / 0.043 | 24.84 | 26.38 | -1.54 | 0.9416 | 0.9361 |
| `MOT17 (20.3%)` | **`T-SCOPE IWA`** | 0.063 / 0.029 | 24.28 | 24.62 | -0.35 | 0.9281 | 0.8866 |
| `MOT17 (20.3%)` | **`T-SCOPE Full`** | **0.060 / 0.028** | 24.80 | 24.17 | **+0.62** | 0.9379 | 0.8763 |
| `VisDrone (7.1%)` | `Direct HEVC/H.265 Anchor` | 0.125 / 0.035 | 22.32 | 26.28 | -3.96 | 0.9267 | 0.9320 |
| `VisDrone (7.1%)` | `Official SCOPE` | 0.082 / 0.027 | 21.84 | 24.63 | -2.79 | 0.9122 | 0.8921 |
| `VisDrone (7.1%)` | **`T-SCOPE IWA`** | 0.040 / **0.014** | 21.33 | 23.63 | -2.30 | 0.8947 | 0.8581 |
| `VisDrone (7.1%)` | **`T-SCOPE Full`** | **0.037 / 0.014** | 21.80 | 23.50 | **-1.70** | 0.9086 | 0.8550 |
| `DAVIS-2017 (10.0%)` | `Direct HEVC/H.265 Anchor` | 0.087 / 0.042 | 25.10 | 28.46 | -3.36 | 0.9263 | 0.9320 |
| `DAVIS-2017 (10.0%)` | `Official SCOPE` | 0.088 / 0.043 | 24.98 | 26.91 | -1.92 | 0.9271 | 0.9062 |
| `DAVIS-2017 (10.0%)` | **`T-SCOPE IWA`** | 0.060 / 0.030 | 24.51 | 26.16 | -1.65 | 0.9111 | 0.8728 |
| `DAVIS-2017 (10.0%)` | **`T-SCOPE Full`** | **0.058 / 0.030** | 24.96 | 25.78 | **-0.83** | 0.9224 | 0.8595 |

### 3.9. Table IX — Zero-Shot MPEG-VCM `SFU-HW-Objects-v1` (`m59143`, 37 Clips, `640×384`)

Zero-shot evaluation across the official MPEG-VCM `m59143` subset (`14` sequences across HEVC Classes `A–D`, `37` complete `GOP=32` clips resized to unified `640×384`, `libx265 LDP`, `CRF ∈ {27, 32, 37, 42}`, `15` active COCO classes including `10` non-vehicle classes, `10,000`-resample paired clip-block bootstrap 95% CIs). Full JSON: [`eval_sfu_hw_x265_ldp.json`](./outputs_v4_multidomain/eval_reports/eval_sfu_hw_x265_ldp.json) | Dataset tool: [`prepare_sfu_hw_dataset.py`](./scripts/prepare_sfu_hw_dataset.py) | Colab notebook: [`colab_v4_sfu_benchmark.ipynb`](./notebooks/colab_v4_sfu_benchmark.ipynb).

| Method | Cls A FR50 | Cls B FR50 | Cls C FR50 | Cls D FR50 | Avg(A–D) FR50 | Pooled FR50 (95% CI) | Pooled FR95 | Avg(A–D) YO50 | Pooled YO50 (95% CI) | Pooled YO95 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Direct libx265 Anchor` | +0.00% | +0.00% | +0.00% | +0.00% | +0.00% | +0.00% | +0.00% | +0.00% | +0.00% | +0.00% |
| `Official SCOPE` *(arXiv '26)* | -14.08% | -4.60% | -12.11% | -1.75% | -8.13% | -5.26% `[-15.03, +2.83]` | -3.62% | -10.22% | -12.96% `[-34.59, +12.97]` | -17.69% |
| `MPEG-VCM Spatial Resampling` | -31.82% | -8.47% | -11.53% | **-14.14%** | **-16.49%** | **-13.10%** `[-22.60, -1.93]` | -10.69% | -8.98% | +1.91% `[-22.85, +43.91]` | +9.74% |
| `Detector-ROI addroi` | -11.32% | -10.22% | -11.48% | -2.90% | -8.98% | -8.26% `[-13.28, -1.70]` | -5.59% | -4.89% | -4.90% `[-23.05, +37.67]` | -7.67% |
| **`T-SCOPE IWA` *(>198 FPS)*** | **-32.97%** | **-18.88%** | -12.01% | +22.63% | -10.31% | -3.93% `[-13.09, +11.20]` | +5.89% | -12.30% | -19.75% `[-34.99, +6.63]` | -15.76% |
| **`T-SCOPE Full` *(Max Comp.)*** | -28.68% | -17.79% | **-12.28%** | +3.85% | -13.72% | -10.99% `[-22.84, +7.85]` | **-10.87%** | **-18.75%** | **-24.39%** `[-44.24, +5.31]` | **-24.85%** |

- **Active COCO classes (15):** `person`, `bicycle`, `car`, `bus`, `truck`, plus 10 non-vehicle classes (`boat`, `chair`, `handbag`, `horse`, `hot dog`, `skateboard`, `stop sign`, `teddy bear`, `tie`, `umbrella`). MPEG-VCM `m59143` excludes `PeopleOnStreet` and Class `E`.
- **High-resolution scaling & cross-detector transfer:** On `Class B (1080p, 12c)`, `T-SCOPE Full` achieves `-38.24% [-56.48, -10.67]` YO50 and `-36.61% [-51.88, -18.30]` YO95 (`T-SCOPE IWA`: `-35.18% [-50.67, -9.27]` YO50); on `Class C (WVGA, 12c)`, `T-SCOPE Full` reaches `-12.28% [-23.31, -1.81]` FR50. Pooled across all 37 clips, `T-SCOPE Full` leads unseen `YOLOv8s` (`-24.39%` YO50, `-24.85%` YO95) and strict Faster R-CNN `AP@[.5:.95]` (`-10.87%` FR95), whereas `MPEG-VCM Spatial Resampling` leads FR50 (`-13.10%`) but degrades on unseen `YOLOv8s` (`+1.91%` YO50, `+9.74%` YO95).
- **Low-resolution Class D limitation (`416×240` upsampled to `640×384`):** Upscaled small-frame Class `D` leaves little static background for rate reallocation (`IWA`: `+22.63%` FR50, `Full`: `+3.85%` FR50, `Spatial Resampling`: `-14.14%` FR50 but `+20.27%` YO50).

### 3.10. Table X — Separated Baseline Comparison (Part 1): `PreprocessingICM` *(Lu et al., IEEE TCSVT Dec. 2024)* vs. `T-SCOPE v4`

Full report & 7/7 exact anchor-parity artifacts (`max_abs_bpp_diff = 0.000000`): [`outputs_preprocessing_icm_v4/`](./outputs_preprocessing_icm_v4/) | [`docs/SOTA_BASELINES_COMPARISON_V4.md`](./docs/SOTA_BASELINES_COMPARISON_V4.md#part-1--preprocessingicm-lu-et-al-ieee-tcsvt-dec-2024-vs-t-scope-v4).

**Table X-A — Multi-Domain Detection & ByteTrack MOT (`HEVC/H.265 libx265 LDP, GOP=32`):**

| Method | MOT17 FR50 *(51c)* | MOT17 YO50 | MOT17 HOTA | MOT20 FR50 *(30c)* | MOT20 YO50 | MOT20 HOTA | VisDrone FR50 *(40c)* | VisDrone YO50 | VisDrone HOTA | KITTI-val FR50 *(20c)* | KITTI-val YO50 | KITTI-val HOTA |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Direct HEVC/H.265 Anchor` | +0.00% | +0.00% | +0.00% | +0.00% | +0.00% | +0.00% | +0.00% | +0.00% | +0.00% | +0.00% | +0.00% | +0.00% |
| `PreprocessingICM` *(TCSVT '24, 9.46M, 24.6 FPS T4)* | -7.68% `[-18.7, +2.6]` | -27.65% | **-53.83%** | **-31.11%** | **-37.35%** | **-23.37%** | **-46.98%** | **-50.01%** | **-46.47%** | **-58.23%** | **-64.51%** | **-62.04%** |
| `T-SCOPE IWA` *(Ours, 4.07 GMACs/f @ 384p)* | -22.34% `[-29.3, -18.6]` | -24.99% | -20.89% | -18.71% | -16.49% | -11.61% | -27.43% | -34.72% | -35.30% | -16.61% | -17.98% | -35.91% |
| **`T-SCOPE Full` *(Ours, Max Comp.)*** | **-31.83%** `[-36.6, -27.8]` | **-34.94%** | -31.65% | -24.56% | -19.58% | -19.97% | -42.94% | -44.07% | -40.95% | -52.22% | -49.87% | -61.74% |

*Diagnostic note (`per_qp` bitrate): Because `PreprocessingICM` lacks foreground/background separation, temporal EMA, and QG `ΔQP`, its unbounded framewise residual acts as a contrast sharpener that **increases actual bitrate by `+10.5%`–`+30.3%`** on `MOT17`/`MOT20` (`CRF 32/37`), whereas **`T-SCOPE Full` cuts actual bitrate by `-17.9%`–`-63.2%`** across all four domains.*

**Table X-B — Zero-Shot Real-GT Instance Segmentation (`HEVC/H.265 libx265 LDP, GOP=32`, `T-SCOPE Full` wins 7/7):**

| Method | KITTI-MOTS MR50 *(95% CI)* | KITTI-MOTS YO50 | DAVIS MR J&F | DAVIS YO J&F | MOTS20-11 MR50 *(95% CI)* | MOTS20-11 MR50:95 | MOTS20-11 YO50 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Direct HEVC/H.265 Anchor` | +0.00% | +0.00% | +0.00% | +0.00% | +0.00% | +0.00% | +0.00% |
| `PreprocessingICM` *(TCSVT '24)* | -56.23% `[-59.9, -51.8]` | -57.30% | -11.86% | -7.47% | -6.34% `[-18.3, +0.5]` | -14.85% | -21.69% |
| `T-SCOPE IWA` *(Ours, >198 FPS)* | -39.29% `[-43.8, -33.5]` | -33.33% | -13.07% | -11.63% | +3.96% `[-10.8, +15.6]` | -9.38% | -2.38% |
| **`T-SCOPE Full` *(Ours, Max Comp.)*** | **-62.22%** `[-65.7, -58.3]` | **-60.66%** | **-30.06%** | **-28.27%** | **-19.10%** `[-26.7, -12.8]` | **-21.14%** | **-28.38%** |

### 3.11. Table XI — Separated Baseline Comparison (Part 2): `AccMPEG` *(Du et al., MLSys 2022)* vs. `T-SCOPE v4`

Full report & 4/4 exact `libx265` anchor-parity artifacts (`max_bpp_diff = 0.0`, plus native `libx264` evaluation): [`outputs_accmpeg_v4/`](./outputs_accmpeg_v4/) | [`docs/SOTA_BASELINES_COMPARISON_V4.md`](./docs/SOTA_BASELINES_COMPARISON_V4.md#part-2--accmpeg-du-et-al-mlsys-2022-vs-t-scope-v4).

**Table XI-A — Multi-Domain Detection & ByteTrack MOT (`HEVC/H.265 libx265 LDP, GOP=32`, `T-SCOPE Full` wins 12/12):**

| Method | MOT17 FR50 *(51c)* | MOT17 YO50 | MOT17 HOTA | MOT20 FR50 *(30c)* | MOT20 YO50 | MOT20 HOTA | VisDrone FR50 *(40c)* | VisDrone YO50 | VisDrone HOTA | KITTI-val FR50 *(20c)* | KITTI-val YO50 | KITTI-val HOTA |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Direct HEVC/H.265 Anchor` | +0.00% | +0.00% | +0.00% | +0.00% | +0.00% | +0.00% | +0.00% | +0.00% | +0.00% | +0.00% | +0.00% | +0.00% |
| `AccMPEG (NonNeg)` *(MLSys '22, 3.93M, 171.5 FPS T4)* | -14.61% `[-21.4, -9.0]` | -14.38% | -2.11% | -2.35% `[-7.2, +2.3]` | +9.66% | +8.45% | -18.95% `[-24.5, -13.6]` | -11.13% | +3.28% | -12.14% `[-38.8, +18.2]` | -6.72% | -21.55% |
| `AccMPEG (Bidir10)` *(MLSys '22)* | -12.08% `[-20.5, -5.7]` | -3.09% | +1.08% | +6.41% `[-0.2, +13.7]` | +32.23% | +28.37% | -16.92% `[-27.9, -7.1]` | -5.08% | +26.53% | -26.75% `[-44.3, -4.5]` | -13.39% | -4.09% |
| `AccMPEG (Upstream COCO)` | -11.89% `[-19.1, -5.7]` | -10.87% | -14.74% | +4.40% `[+0.2, +12.6]` | +13.11% | +6.53% | +16.93% `[+5.8, +28.4]` | +12.35% | -13.46% | -11.74% `[-37.1, +32.9]` | +2.67% | -17.22% |
| `T-SCOPE IWA` *(Ours, >198 FPS)* | -22.34% `[-29.3, -18.6]` | -24.99% | -20.89% | -18.71% `[-23.4, -13.8]` | -16.49% | -11.61% | -27.43% | -34.72% | -35.30% | -16.61% | -17.98% | -35.91% |
| **`T-SCOPE Full` *(Ours, Max Comp.)*** | **-31.83%** `[-36.6, -27.8]` | **-34.94%** | **-31.65%** | **-24.56%** `[-28.9, -17.2]` | **-19.58%** | **-19.97%** | **-42.94%** | **-44.07%** | **-40.95%** | **-52.22%** | **-49.87%** | **-61.74%** |

**Table XI-B — `AccMPEG` Native `H.264/AVC (libx264 LDP, GOP=32)` Evaluation:**

| Dataset | Method | FG Area % | Tot BDBR FR50 *(95% CI)* | Tot BDBR YO50 *(95% CI)* | Tot BDBR HOTA |
| :--- | :--- | ---: | ---: | ---: | ---: |
| `MOT17 (51c)` | `AccMPEG (NonNeg)` / `(Bidir10)` / `(Upstream COCO)` | 22.1% / 22.1% / 17.0% | `-27.12%` / `-33.84%` / `-22.10%` | `-26.02%` / `-31.51%` / `-20.81%` | `-14.17%` / `-18.20%` / `-18.39%` |
| `KITTI-val (20c)` | `AccMPEG (NonNeg)` / `(Bidir10)` / `(Upstream COCO)` | 16.4% / 16.4% / 5.2% | `-33.47%` / `-33.25%` / `-24.85%` | `-31.16%` / `-33.01%` / `-27.60%` | `-36.50%` / `-42.30%` / `-40.58%` |

---

## 4. Positioning in VCM Literature & Qualitative Demonstrations

| # | Reference Work | Core Mechanism | Key Advancement in T-SCOPE v4 |
| :--- | :--- | :--- | :--- |
| **1** | **Zhao et al.** *(DCC 2024)* | Dual-branch 2D/3D pre-processor trained solely with virtual codec and full-frame MSE. | Replaces full-frame MSE and virtual-only training with masked FPN supervision and real `yuv420p` `aq-mode=2` Hybrid STE. |
| **2** | **Official SCOPE** *(Dani et al., 2026 — `miccunifi/SCOPE`)* | Framewise dual-branch FiLM U-Net for still JPEG images. | Adds FP32 `6-DOF` Cauchy-IRLS alignment, warped `ConvGRU`, locked BG EMA, and `16×16 QG ΔQP` to eliminate inter-frame flicker across 32-frame GOPs. |
| **3** | **How2Compress** *(Wu et al., ACM MM 2025)* | Single-frame MobileViTV2 QP-offset predictor for H.264/HEVC. | Couples spatio-temporal pixel stabilization with halo-guarded `16×16 QG ΔQP` (`-31.83%` vs. `+0.46%` disjoint on 51-clip `MOT17`). |
| **4** | **TSW-Pre** *(Yang et al., IEEE TCSVT 2024)* | SFT semantic modulation using encoder-side semantic guidance. | Detector-free at encoding time; single-teacher training generalizes zero-shot to 5 detectors and 2 instance segmenters. |
| **5** | **Lu et al.** *(IEEE TCSVT 2024)* | Hybrid Forward-Codec / Backward-Proxy STE with QAL for Intra image coding. | Extends hybrid STE to multi-domain long-GOP video with camera motion compensation and `30.33×` FLOP-saving `IWA` bypass. |
| **6** | **WA-RDO / IWA-RDO** *(Fernández-Menduiña et al., ICASSP 2026)* | Keyframe RDO weight reuse across a GOP for feature coding. | Maps halo-guarded non-negative `ΔQP` onto standard `16×16` QGs (`libx265`/`libx264`) and pairs GOP reuse with an `H/2` neural bypass reaching `198–815 FPS`. |

### Multi-Domain Qualitative Comparison & Animated Demos (`HEVC/H.265 libx265, CRF = 37, GOP = 32`)

![T-SCOPE v4 Multi-Domain Qualitative Comparison](./docs/figures/fig_v4_qualitative_multidomain.png)
*Figure 7: Multi-domain qualitative comparison at `CRF = 37` (`GOP = 32`) showing clean input, pre-edited `I_edit,t`, `16×16 QG ΔQP` guard map, `HEVC/H.265` anchor reconstruction, and `T-SCOPE Full` reconstruction with downstream vision overlays.*

| `MOT17-13` (Pedestrian Det, `-40.8%` bpp) | `KITTI-MOTS 0002` (InstSeg, `-34.0%` bpp) |
| :---: | :---: |
| ![MOT17 CRF37 Demo](./docs/figures/demo_v4_mot17_crf37.gif) | ![KITTI-MOTS CRF37 Demo](./docs/figures/demo_v4_kitti_mots_crf37.gif) |
| **`VisDrone uav0000182` (ZS YOLOv8s, `-53.4%` bpp)** | **`DAVIS-2017 car-roundabout` (Video Seg, `-22.4%` bpp)** |
| ![VisDrone CRF37 Demo](./docs/figures/demo_v4_visdrone_crf37.gif) | ![DAVIS CRF37 Demo](./docs/figures/demo_v4_davis_crf37.gif) |

<details>
<summary>T-SCOPE v3 Qualitative Reference (`MOT17-11` & `MOT17-13`, `CRF = 37`)</summary>

![T-SCOPE v3 Qualitative Results](./docs/figures/fig_qualitative_v3.png)

</details>

---

## 5. Repository Structure, Quickstart & Reproducing Figures

```text
├── README.md
├── paper/                              # Manuscript sources (English & Vietnamese)
├── docs/
│   ├── V3_Q1_BENCHMARK_REPORT.md       # Detailed T-SCOPE v3 benchmark report
│   ├── scope_jpeg_verification/        # Official SCOPE COCO JPEG -> HEVC video verification
│   └── figures/
│       ├── fig_v4_pipeline_overview.drawio  # Editable Fig. 1 vector source (draw.io)
│       ├── fig_v4_*.png                # 7 publication-grade 300-DPI PNG figures
│       ├── demo_v4_*_crf37.gif         # 4 multi-domain animated qualitative demos
│       ├── matlab_scripts/             # 7 Base MATLAB HG2 scripts (run_all_figures.m + 6 plots)
│       └── qualitative_tiles/          # 20 lossless RGB tiles for Fig. 7 reconstruction
├── models/
│   ├── temporal_scope.py               # TemporalSCOPE v3 (6.11M params), 6-DOF IRLS, ConvGRU, IWA-Bypass, Halo QG
│   ├── temporal_scope_v4.py            # TemporalSCOPEv4Pretrained (ImageNet ResNet-18, 7.83M params)
│   ├── model_factory.py                # Unified checkpoint loader for v3_unet & v4_resnet18
│   └── frozen_detector_fpn.py          # Frozen Faster R-CNN R50-FPN v2 teacher & 5-detector evaluator
├── video_codecs/
│   └── hybrid_x265_ste.py              # Hybrid HEVC/H.265, H.264/AVC, VP9, AV1 (yuv420p, GOP=32) + Proxy STE
├── losses/
│   └── vcm_temporal_loss.py            # FP32/AMP-safe single-teacher VCM temporal loss
├── vcm_datasets/
│   ├── vcm_video_datasets.py           # MOT17, MOT20, KITTI/KITTI-MOTS, VisDrone, DAVIS, UA-DETRAC loaders
│   └── multi_domain_dataset.py         # BalancedMultiDomainVideoDataset (4-domain epoch sampler)
├── release_ckpts_v4/                   # 6 multi-domain v4/v3 EMA checkpoints (16 epochs)
├── release_ckpts/                      # 5 T-SCOPE v3 Uniform Model Soups with SHA-256
├── outputs_v4_multidomain/
│   ├── eval_reports/                   # Verified Phase 4 JSON reports, Markdown summaries & LaTeX tables
│   ├── qualitative_demos/              # qualitative_v4_summary.json
│   └── gate_eval/ & ckpts_v4_*/        # 51c MOT17 / 90c KITTI-MOTS gate logs & epoch metrics
├── outputs_preprocessing_icm_v4/       # PreprocessingICM (IEEE TCSVT '24) 7-domain results & checkpoint
├── outputs_accmpeg_v4/                 # AccMPEG (MLSys '22) multi-domain x265/x264 results & checkpoint
├── outputs_how2compress_vs_tscope/     # How2Compress (Original vs Adapted vs T-SCOPE) reports & JSONs
├── outputs_instance_segmentation/      # Instance segmentation comparison reports (v3 soups)
├── outputs_kaggle_pool/                # Original T-SCOPE v3 sharded benchmark outputs
├── notebooks/                          # Colab notebooks for baseline comparisons
├── scripts/                            # Multi-domain training, evaluation, FG/BG & visualization scripts
└── tests/                              # 71 unit/integration tests (11 subtests)
```

### 5.1. Minimal Python Inference (`v4` & `v3` Checkpoints)

```python
import torch
from pathlib import Path
from models.model_factory import load_tscope_checkpoint

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model, meta = load_tscope_checkpoint(
    Path("release_ckpts_v4/v4_resnet18_full_tscope.pt"),  # or v4_resnet18_iwa_gop_qp_reuse.pt
    device=device,
)
# video: [B, T, 3, H, W] in [0, 1]; family_id: 0=HEVC/H.265 (libx265), 1=H.264/AVC (libx264); severity in [0, 1]
with torch.no_grad():
    out = model(
        video,
        family_id=torch.zeros(video.shape[0], dtype=torch.long, device=device),
        severity=torch.full((video.shape[0],), 0.4, device=device),
        reuse_iframe_qp=meta["reuse_iframe_qp"],
        disable_temporal=meta["disable_temporal"],
    )
# out["i_edit"]: pre-edited frames [B, T, 3, H, W]
# out["ctu_qp_offsets"]: halo-guarded 16x16 QG Delta-QP map [B, T, H/16, W/16] in [0, +7.14]
```

### 5.2. Quick Verification & Reproduction

```bash
# 1. Run the full automated unit + integration test suite (71 passed, 11 subtests)
python -m pytest tests -q

# 2. Re-aggregate all 8 benchmark tables from saved Phase 4 JSON reports
python scripts/eval_multidomain_suite.py \
    --out_dir outputs_v4_multidomain/eval_reports \
    --aggregate_dir outputs_v4_multidomain/eval_reports

# 3. Train T-SCOPE v4 (v4_resnet18 or v3_unet) across the 4-domain mixture
python scripts/train_multidomain_colab.py \
    --arch v4_resnet18 --variant full_tscope \
    --mot17_root /path/to/mot17 --kitti_root /path/to/kitti \
    --kitti_mots_root /path/to/instances_txt --visdrone_root /path/to/visdrone \
    --davis_root /path/to/davis \
    --out_dir outputs_v4_multidomain/ckpts_v4_pretrained_full_tscope \
    --epochs 16 --clips_per_epoch 800 --ste_start_epoch 7 --enable_x265_ste

# 4. Run multi-domain / multi-task evaluation on released checkpoints
python scripts/eval_multidomain_suite.py \
    --datasets mot17 mot20 kitti_mots davis \
    --codecs x265_ldp --tasks det mot instseg \
    --out_dir outputs_v4_multidomain/eval_reports

# 5. Evaluate FG ROI vs. BG PSNR/MS-SSIM and regenerate qualitative tiles + 4-domain GIFs
python scripts/eval_fg_bg_quality.py --auto_download_scope \
    --mot17_root /path/to/mot17 --kitti_root /path/to/kitti \
    --mots_gt_root /path/to/instances_txt --visdrone_root /path/to/visdrone \
    --davis_root /path/to/davis \
    --out_json outputs_v4_multidomain/eval_reports/eval_fg_bg_quality.json

python scripts/gen_v4_qualitative_and_demos.py \
    --mot17_root /path/to/mot17 --kitti_root /path/to/kitti \
    --kitti_mots_root /path/to/instances_txt --visdrone_root /path/to/visdrone \
    --davis_root /path/to/davis
```

### 5.3. Reproducing Publication Figures (`draw.io` & Base MATLAB HG2)

All seven T-SCOPE v4 publication figures in [`docs/figures/`](./docs/figures/) are backed by editable, reproducible sources:

- **Figure 1 (`fig_v4_pipeline_overview.png`):** Editable vector diagram in [`docs/figures/fig_v4_pipeline_overview.drawio`](./docs/figures/fig_v4_pipeline_overview.drawio) (open with [diagrams.net / draw.io Desktop](https://www.diagrams.net/) and export at 300 DPI PNG).
- **Figures 2–7 (`fig_v4_multidomain_comparison.png`, `fig_v4_rd_curves_multidomain.png`, `fig_v4_crosscodec_rd_curves.png`, `fig_v4_detectors_and_ablation.png`, `fig_v4_fg_bg_quality.png`, `fig_v4_qualitative_multidomain.png`):** Generated directly from the verified JSON reports in `outputs_v4_multidomain/eval_reports/` and lossless RGB tiles in `docs/figures/qualitative_tiles/` using **Base MATLAB (R2020b–R2026a, zero toolboxes required)**:

```bash
# Regenerate all 6 data & qualitative 300-DPI PNG figures directly into docs/figures/
matlab -batch "addpath('docs/figures/matlab_scripts'); run_all_figures()"

# Or specify custom repository root and output directory explicitly:
matlab -batch "addpath('docs/figures/matlab_scripts'); run_all_figures('/path/to/tscope-v4', '/path/to/output_dir')"
```

---

## 6. Citation

If you use T-SCOPE v4, its released checkpoints, or evaluation suite in your research, please cite:

```bibtex
@misc{tscopev4_2026,
  title  = {T-SCOPE v4: Multi-Domain Temporal Semantic Pre-Editing and Halo-Guarded Quantization-Group Rate Control for Video Coding for Machines},
  author = {T-SCOPE Authors},
  year   = {2026},
  url    = {https://github.com/wagur1/tscope-v4}
}
```

---

<details>
<summary>T-SCOPE v3 Historical Benchmark Archive (MOT17-Only Model Soups & Tesla T4)</summary>

<!-- BEGIN_V3_BENCHMARKS -->
## Verified T-SCOPE v3 Q1 Benchmark Summary (Auto-Synced via `scripts/sync_paper_tables.py`)

Source manifest SHA-256: `15fbc3d5438657b2388db742fe6e3fdf63c98b62d3cccefde90618344aa139f5` (`schema_version = 3`, `640x384` 16:9, `yuv420p`, `GOP = 32`, `CRFS = [27, 32, 37, 42]`, `PchipInterpolator` + `10,000` paired clip-bootstrap 95% CIs). Full disaggregation in [`docs/V3_Q1_BENCHMARK_REPORT.md`](./docs/V3_Q1_BENCHMARK_REPORT.md).

| Variant / Method | Total BDBR (`FRCNN AP@50` + 95% CI) | Inter/P-Frame BDBR (`FRCNN AP@50`) | Total BDBR (`FRCNN AP@50:95`) | Zero-Shot `YOLOv8s AP@50` BDBR |
| :--- | :---: | :---: | :---: | :---: |
| `anchor_x265` | +0.00% (`[+0.00, +0.00]`) | +0.00% | +0.00% | +0.00% |
| `deterministic_blur_ema` | +44.26% (`[+31.93, +56.55]`) | +48.82% | +38.94% | +53.60% |
| `spatial_only_scope` | -9.80% (`[-14.91, -5.94]`) | -9.74% | -9.56% | -15.73% |
| `wo_x265_ste_proxy` | -6.03% (`[-11.83, -1.67]`) | -5.47% | -7.66% | -9.49% |
| `wo_ctu_delta_qp` | -6.24% (`[-13.00, -2.04]`) | -5.76% | -5.77% | -15.10% |
| **`iwa_gop_qp_reuse` (`-96.7%` GMACs, Ours)** | **-11.92%** (`[-18.91, -6.00]`) | -11.38% | -8.24% | -17.49% |
| **`full_tscope` (Ours)** | **-8.87%** (`[-13.45, -4.38]`) | -8.40% | -10.09% | -21.87% |

- **Cross-Codec & Random Access:** `H.264/AVC (libx264, family_id=1)` FRCNN AP@50 BDBR = -15.57% | `HEVC/H.265 Random Access (IBBP, bframes=4)` FRCNN AP@50 BDBR = -14.49%.
- **ByteTrack Multi-Object Tracking BDBR:** `MOTA` = +15.53%, `IDF1` = -0.71%, `HOTA` = -2.22%.
<!-- END_V3_BENCHMARKS -->

</details>
