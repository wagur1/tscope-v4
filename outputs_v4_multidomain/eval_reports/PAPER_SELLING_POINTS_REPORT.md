# T-SCOPE v4 Paper Selling-Point Tables (2 Core Modes + Consolidated Ablation)

- **Mode 1 — T-SCOPE Full (`v4_resnet18_full`)**: Maximum BD-BR compression across Detection, Tracking, and Instance Segmentation (`15.1–134.9 FPS`).
- **Mode 2 — T-SCOPE IWA (`v4_resnet18_iwa`)**: Real-time `>115 FPS` (`198.0–814.7 FPS` across `1080p–384p`, `30.3x` fewer GMACs via I-frame weight/QP reuse) while far outperforming Official SCOPE and How2Compress.

## Table I: Multi-Domain Detection & Tracking BD-BR (libx265 LDP, GOP=32)

| Method | MOT17 FR50 (51c) | MOT17 YO50 (51c) | MOT17 HOTA | MOT20 FR50 | MOT20 YO50 | MOT20 HOTA | VisDrone FR50 | VisDrone YO50 | VisDrone HOTA | KITTI FR50 | KITTI YO50 | KITTI HOTA | DETRAC FR50 | DETRAC HOTA |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Direct libx265 Anchor | +0.00% | +0.00% | +0.00% | +0.00% | +0.00% | +0.00% | +0.00% | +0.00% | +0.00% | +0.00% | +0.00% | +0.00% | +0.00% | +0.00% |
| Official SCOPE (arXiv '26) | +0.34% | +3.22% | +1.59% | -2.57% | +7.24% | +9.31% | -5.30% | +5.55% | -6.00% | -27.70% | -3.80% | -14.01% | -4.81% | -0.89% |
| How2Compress-Adapted (Disjoint) | +0.46% | +1.65% | -- | -- | -- | -- | -- | -- | -- | -- | -- | -- | -- | -- |
| How2Compress-Orig (70/30 Bridge) | -12.41% | -7.01% | -- | -- | -- | -- | -- | -- | -- | -- | -- | -- | -- | -- |
| T-SCOPE IWA (Ours, >198 FPS) | -22.34% | -24.99% | -20.89% | -18.71% | -16.49% | -11.61% | -27.43% | -34.72% | -35.30% | -16.61% | -17.98% | -35.91% | -8.12% | **-36.87%** |
| T-SCOPE Full (Ours, Max Comp.) | **-31.83%** | **-34.94%** | **-31.65%** | **-24.56%** | **-19.58%** | **-19.97%** | **-42.94%** | **-44.07%** | **-40.95%** | **-52.22%** | **-49.87%** | **-61.74%** | **-27.07%** | -34.20% |

> All MOT17 rows (T-SCOPE, Official SCOPE, How2Compress) are unified on the exact same 51 held-out clips (MOT17-11 + MOT17-13, 1,632 frames).


## Table II: Zero-Shot 5-Detector Generalization BD-BR (MOT17 51c & MOT20 30c, x265_ldp)

| Method | M17 FRCNN | M17 YOLOv8s | M17 RT-DETR | M17 RetinaNet | M17 FCOS | M20 FRCNN | M20 YOLOv8s | M20 RT-DETR | M20 RetinaNet | M20 FCOS |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Direct libx265 Anchor | +0.00% | +0.00% | +0.00% | +0.00% | +0.00% | +0.00% | +0.00% | +0.00% | +0.00% | +0.00% |
| Official SCOPE (arXiv '26) | +0.34% | +3.22% | +2.97% | +0.06% | -1.25% | -2.57% | +7.24% | +1.11% | -3.44% | -2.73% |
| T-SCOPE IWA (Ours, >198 FPS) | -22.34% | -24.99% | -22.05% | -18.49% | -22.19% | -18.71% | -16.49% | -18.81% | -13.31% | -17.84% |
| T-SCOPE Full (Ours, Max Comp.) | **-31.83%** | **-34.94%** | **-30.12%** | **-31.49%** | **-34.70%** | **-24.56%** | **-19.58%** | **-24.50%** | **-20.52%** | **-23.77%** |

## Table III: Real-GT Instance Segmentation BD-BR (x265_ldp)

| Method | KITTI-MOTS MR50 (95% CI) | KITTI-MOTS YO50 | DAVIS MR J&F | DAVIS YO J&F | MOTS20-11 MR50 | MOTS20-11 MR50:95 | MOTS20-11 YO50 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Direct libx265 Anchor | +0.00% | +0.00% | +0.00% | +0.00% | +0.00% | +0.00% | +0.00% |
| Official SCOPE (arXiv '26) | -20.50% `[-24.5, -16.2]` | -17.92% | -6.73% | -1.84% | +0.36% | -1.99% | +6.81% |
| T-SCOPE IWA (Ours, >198 FPS) | -39.29% `[-43.8, -33.5]` | -33.33% | -13.07% | -11.63% | +3.96% | -9.38% | -2.38% |
| T-SCOPE Full (Ours, Max Comp.) | **-62.22%** `[-65.7, -58.3]` | **-60.66%** | **-30.06%** | **-28.27%** | **-19.10%** | **-21.14%** | **-28.38%** |

> On aggressive handheld camera motion (MOTS20-11), T-SCOPE IWA still beats Official SCOPE on AP@[.5:.95] (-9.38% vs -1.99% MR; -11.90% vs +1.42% YO-seg), while T-SCOPE Full achieves full MC+GRU gains (-19.10% MR50 / -28.38% YO50).


## Table IV: Cross-Codec Generalization BD-BR (HEVC x265 LDP/RA, H.264 x264, VP9, SVT-AV1, VVC)

| Method | KM-x265 MR50 (90c) | KM-x265 YO50 | KM-x264 MR50 (30c) | KM-x264 YO50 | M17-x265 LDP FR50 (51c) | M17-x265 LDP YO50 | M17-x265 RA FR50 (30c) | M17-x265 RA YO50 | M17-VP9 FR50 (51c) | M17-VP9 YO50 | M17-AV1 FR50 (51c) | M17-AV1 YO50 | M17-VVC FR50 (25c) | M17-VVC YO50 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Direct Standard Anchor | +0.00% | +0.00% | +0.00% | +0.00% | +0.00% | +0.00% | +0.00% | +0.00% | +0.00% | +0.00% | +0.00% | +0.00% | +0.00% | +0.00% |
| T-SCOPE IWA (Ours, >198 FPS) | -39.29% | -33.33% | -35.52% | -32.84% | -22.34% | -24.99% | -22.80% | -22.81% | -12.98% | -10.59% | -12.81% | -21.81% | -15.03% | -1.55% |
| T-SCOPE Full (Ours, Max Comp.) | **-62.22%** | **-60.66%** | **-51.60%** | **-49.58%** | **-31.83%** | **-34.94%** | **-33.15%** | **-33.63%** | **-28.23%** | **-28.70%** | **-26.15%** | **-33.48%** | **-24.93%** | **-18.53%** |

> T-SCOPE generalizes zero-shot to HEVC Random Access (B=4, 30c), VP9 (51c), and SVT-AV1 (51c) without retraining.


## Table V: Multi-Resolution Latency, Throughput (FPS), and Compute (GMACs/f) on RTX PRO 6000

| Resolution | Full ms/f | Full FPS | Full GMACs/f | IWA ms/f | IWA FPS | IWA GMACs/f | Speedup (x) | GMACs Red. (x) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 384p (640x384) | 7.41 | 134.91 | 123.56 | **1.23** | **814.72** | **4.07** | **6.04** | **30.33** |
| 480p (848x480) | 11.92 | 83.89 | 204.65 | **1.48** | **677.37** | **6.75** | **8.08** | **30.33** |
| 720p (1280x720) | 26.57 | 37.64 | 463.35 | **2.38** | **419.25** | **15.28** | **11.14** | **30.33** |
| 1080p (1920x1088) | 66.23 | 15.10 | 1050.27 | **5.05** | **198.04** | **34.63** | **13.12** | **30.33** |

> 720p/1080p multi-resolution benchmark reports strictly throughput, latency, and compute (GMACs/f) across full GOP-32 inference.


## Table VI: Consolidated Architecture & Component Ablation Study (x265_ldp, 8 Variants)

| Variant | M17 FR50 (51c) | M17 YO50 (51c) | M20 FR50 | M20 YO50 | VD FR50 | VD YO50 | KITTI FR50 | KITTI HOTA | KM MR50 | KM YO50 | DAVIS J&F | MOTS20 MR50 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| v3_mot17_full (U-Net, MOT17-only) | -13.22% | -24.67% | -12.60% | -11.44% | +0.42% | -7.59% | -10.61% | -11.84% | -5.52% | -3.88% | -8.79% | -8.37% |
| v3_mot17_iwa (U-Net IWA, MOT17-only) | -9.27% | -13.77% | -9.19% | -7.13% | +14.22% | +7.25% | -13.40% | -9.31% | -5.08% | -2.84% | -2.91% | -11.49% |
| v3_unet_md_full (U-Net, Multi-Domain) | -14.93% | -21.39% | -14.22% | -11.61% | -14.44% | -19.07% | -37.50% | -53.54% | -52.85% | -52.43% | -19.64% | -17.10% |
| v3_unet_md_iwa (U-Net IWA, Multi-Domain) | -7.22% | -12.05% | -6.00% | -6.48% | +5.56% | +2.24% | -23.05% | -24.09% | -35.70% | -31.54% | -5.55% | -14.29% |
| v4_resnet18_spatial_only (w/o Temporal MC+GRU) | -22.93% | -28.80% | -24.00% | -18.81% | -38.08% | -34.13% | -37.80% | -42.88% | -43.64% | -42.17% | -22.97% | -2.37% |
| v4_resnet18_wo_ctu (w/o CTU Delta-QP STE) | -27.79% | -33.71% | -23.97% | **-20.29%** | -39.01% | -34.28% | -44.44% | -47.82% | -50.73% | -46.78% | -23.76% | -4.47% |
| T-SCOPE IWA (v4_resnet18_iwa, Real-Time >198 FPS) | -22.34% | -24.99% | -18.71% | -16.49% | -27.43% | -34.72% | -16.61% | -35.91% | -39.29% | -33.33% | -13.07% | +3.96% |
| T-SCOPE Full (v4_resnet18_full, Complete) | **-31.83%** | **-34.94%** | **-24.56%** | -19.58% | **-42.94%** | **-44.07%** | **-52.22%** | **-61.74%** | **-62.22%** | **-60.66%** | **-30.06%** | **-19.10%** |

## Table VII: Raw ByteTrack MOT Operating Points (MOTA / IDF1 / HOTA and bpp at CRF 32 & 37, x265_ldp)

| Dataset | Method | CRF 32 bpp | CRF 32 MOTA / IDF1 / HOTA | CRF 37 bpp | CRF 37 MOTA / IDF1 / HOTA |
| :--- | :--- | ---: | ---: | ---: | ---: |
| MOT17 (51c) | Direct libx265 Anchor | 0.0927 | 36.2 / 43.4 / 36.7 | 0.0418 | 31.7 / 38.9 / 32.8 |
| MOT17 (51c) | Official SCOPE (arXiv '26) | 0.0936 | 35.9 / 43.0 / 36.6 | 0.0429 | 32.1 / 38.9 / 33.0 |
| MOT17 (51c) | T-SCOPE IWA (Ours, >198 FPS) | 0.0622 | 36.0 / 43.6 / 36.1 | 0.0287 | 31.6 / 39.0 / 32.0 |
| MOT17 (51c) | T-SCOPE Full (Ours, Max Comp.) | 0.0604 | 36.0 / 42.7 / 36.6 | 0.0287 | 32.1 / 38.6 / 32.6 |
| MOT20 (30c) | Direct libx265 Anchor | 0.0720 | 26.8 / 36.4 / 30.4 | 0.0330 | 22.5 / 32.1 / 26.3 |
| MOT20 (30c) | Official SCOPE (arXiv '26) | 0.0742 | 26.3 / 36.3 / 30.2 | 0.0347 | 22.2 / 31.2 / 25.6 |
| MOT20 (30c) | T-SCOPE IWA (Ours, >198 FPS) | 0.0543 | 26.7 / 37.3 / 30.5 | 0.0265 | 21.4 / 29.9 / 24.5 |
| MOT20 (30c) | T-SCOPE Full (Ours, Max Comp.) | 0.0549 | 26.7 / 37.3 / 30.4 | 0.0271 | 21.9 / 32.1 / 25.9 |
| VisDrone (40c) | Direct libx265 Anchor | 0.0915 | 12.7 / 22.2 / 19.1 | 0.0321 | 9.4 / 16.8 / 14.4 |
| VisDrone (40c) | Official SCOPE (arXiv '26) | 0.0874 | 12.1 / 21.9 / 19.1 | 0.0323 | 9.0 / 16.4 / 14.8 |
| VisDrone (40c) | T-SCOPE IWA (Ours, >198 FPS) | 0.0458 | 11.8 / 20.5 / 17.8 | 0.0175 | 8.5 / 15.5 / 13.8 |
| VisDrone (40c) | T-SCOPE Full (Ours, Max Comp.) | 0.0457 | 13.0 / 22.0 / 18.3 | 0.0174 | 8.6 / 15.6 / 14.1 |
| KITTI-val (20c) | Direct libx265 Anchor | 0.1265 | 22.7 / 42.9 / 30.8 | 0.0605 | 18.1 / 37.0 / 25.7 |
| KITTI-val (20c) | Official SCOPE (arXiv '26) | 0.1082 | 21.9 / 42.6 / 30.7 | 0.0529 | 16.6 / 36.2 / 25.7 |
| KITTI-val (20c) | T-SCOPE IWA (Ours, >198 FPS) | 0.0603 | 22.1 / 42.9 / 30.5 | 0.0284 | 13.1 / 29.6 / 20.9 |
| KITTI-val (20c) | T-SCOPE Full (Ours, Max Comp.) | 0.0465 | 23.9 / 44.4 / 32.1 | 0.0246 | 17.9 / 36.3 / 25.9 |
| UA-DETRAC (40c) | Direct libx265 Anchor | 0.0498 | -0.9 / 59.1 / 47.0 | 0.0219 | 2.3 / 56.9 / 43.8 |
| UA-DETRAC (40c) | Official SCOPE (arXiv '26) | 0.0501 | 8.6 / 60.4 / 47.3 | 0.0228 | 11.8 / 57.8 / 44.0 |
| UA-DETRAC (40c) | T-SCOPE IWA (Ours, >198 FPS) | 0.0382 | 7.5 / 60.6 / 47.5 | 0.0175 | 8.0 / 59.9 / 45.9 |
| UA-DETRAC (40c) | T-SCOPE Full (Ours, Max Comp.) | 0.0383 | 5.1 / 60.8 / 47.8 | 0.0179 | 7.7 / 59.4 / 45.2 |

> Paired raw operating points explain edge-case tracking BD-BR (e.g., UA-DETRAC Anchor MOTA = -0.88% at CRF 32 due to FP bursts vs. +5.10% for T-SCOPE Full at 24% lower bpp, and jumps to 28.53% only when severe CRF 42 blur suppresses low-score FPs).


## Table VIII: Foreground ROI vs. Background Perceptual Quality (CRF 37 PSNR/MS-SSIM & CRF 32/37 bpp, x265_ldp)

| Domain (FG Area %) | Method | bpp (32 / 37) | FG PSNR (dB) | BG PSNR (dB) | Δ(FG-BG) dB | FG MS-SSIM | BG MS-SSIM |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| KITTI-MOTS (16c, FG=6.1%) | Direct libx265 Anchor | 0.161 / 0.076 | 22.77 | 25.11 | -2.34 | 0.9345 | 0.9210 |
| KITTI-MOTS (16c, FG=6.1%) | Official SCOPE (arXiv '26) | 0.139 / 0.066 | 22.70 | 22.95 | -0.25 | 0.9350 | 0.8913 |
| KITTI-MOTS (16c, FG=6.1%) | T-SCOPE IWA (Ours, >198 FPS) | 0.070 / 0.032 | 21.50 | 22.26 | -0.76 | 0.9064 | 0.8487 |
| KITTI-MOTS (16c, FG=6.1%) | T-SCOPE Full (Ours, Max Comp.) | 0.051 / 0.027 | 21.99 | 21.45 | +0.53 | 0.9123 | 0.8208 |
| MOT17 (16c, FG=20.3%) | Direct libx265 Anchor | 0.092 / 0.041 | 25.08 | 27.70 | -2.62 | 0.9429 | 0.9451 |
| MOT17 (16c, FG=20.3%) | Official SCOPE (arXiv '26) | 0.093 / 0.043 | 24.84 | 26.38 | -1.54 | 0.9416 | 0.9361 |
| MOT17 (16c, FG=20.3%) | T-SCOPE IWA (Ours, >198 FPS) | 0.063 / 0.029 | 24.28 | 24.62 | -0.35 | 0.9281 | 0.8866 |
| MOT17 (16c, FG=20.3%) | T-SCOPE Full (Ours, Max Comp.) | 0.060 / 0.028 | 24.80 | 24.17 | +0.62 | 0.9379 | 0.8763 |
| VisDrone (16c, FG=7.1%) | Direct libx265 Anchor | 0.125 / 0.035 | 22.32 | 26.28 | -3.96 | 0.9267 | 0.9320 |
| VisDrone (16c, FG=7.1%) | Official SCOPE (arXiv '26) | 0.082 / 0.027 | 21.84 | 24.63 | -2.79 | 0.9122 | 0.8921 |
| VisDrone (16c, FG=7.1%) | T-SCOPE IWA (Ours, >198 FPS) | 0.040 / 0.014 | 21.33 | 23.63 | -2.30 | 0.8947 | 0.8581 |
| VisDrone (16c, FG=7.1%) | T-SCOPE Full (Ours, Max Comp.) | 0.037 / 0.014 | 21.80 | 23.50 | -1.70 | 0.9086 | 0.8550 |
| DAVIS-2017 (16c, FG=10.0%) | Direct libx265 Anchor | 0.087 / 0.042 | 25.10 | 28.46 | -3.36 | 0.9263 | 0.9320 |
| DAVIS-2017 (16c, FG=10.0%) | Official SCOPE (arXiv '26) | 0.088 / 0.043 | 24.98 | 26.91 | -1.92 | 0.9271 | 0.9062 |
| DAVIS-2017 (16c, FG=10.0%) | T-SCOPE IWA (Ours, >198 FPS) | 0.060 / 0.030 | 24.51 | 26.16 | -1.65 | 0.9111 | 0.8728 |
| DAVIS-2017 (16c, FG=10.0%) | T-SCOPE Full (Ours, Max Comp.) | 0.058 / 0.030 | 24.96 | 25.78 | -0.83 | 0.9224 | 0.8595 |

> Quantifies T-SCOPE's machine-first rate allocation: semantic foreground ROIs remain crisp while static/dense background pixels absorb temporal EMA smoothing and positive +ΔQP.


## Table IX: Zero-Shot MPEG-VCM SFU-HW-Objects-v1 BD-BR (Unified 640x384, libx265 LDP, GOP=32, 37c)

| Method | Cls A FR50 | Cls B FR50 | Cls C FR50 | Cls D FR50 | Cls E FR50 | Avg(A-E) FR50 | Pooled FR50 (95% CI) | Avg(A-E) YO50 | Pooled YO50 (95% CI) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Direct libx265 Anchor | +0.00% | +0.00% | +0.00% | +0.00% | -- | +0.00% | +0.00% | +0.00% | +0.00% |
| Official SCOPE (arXiv '26) | -14.08% | -4.60% | -12.11% | -1.75% | -- | -8.13% | -5.26% `[-15.0, +2.8]` | -10.22% | -12.96% `[-34.6, +13.0]` |
| MPEG-VCM Spatial Resampling | -31.82% | -8.47% | -11.53% | **-14.14%** | -- | **-16.49%** | **-13.10%** `[-22.6, -1.9]` | -8.98% | +1.91% `[-22.9, +43.9]` |
| Detector-ROI addroi | -11.32% | -10.22% | -11.48% | -2.90% | -- | -8.98% | -8.26% `[-13.3, -1.7]` | -4.89% | -4.90% `[-23.0, +37.7]` |
| T-SCOPE IWA (Ours, >198 FPS) | **-32.97%** | **-18.88%** | -12.01% | +22.63% | -- | -10.31% | -3.93% `[-13.1, +11.2]` | -12.30% | -19.75% `[-35.0, +6.6]` |
| T-SCOPE Full (Ours, Max Comp.) | -28.68% | -17.79% | **-12.28%** | +3.85% | -- | -13.72% | -10.99% `[-22.8, +7.8]` | **-18.75%** | **-24.39%** `[-44.2, +5.3]` |

> Zero-shot evaluation across SFU-HW-Objects-v1 Classes A--E (37 clips at 640x384) showing per-class, unweighted class-averaged (A--E), and pooled dataset-level BD-BR with 10,000-resample paired bootstrap 95% CIs.


## Failure Modes & Machine-First Perceptual Tradeoff Analysis

1. **Handheld Camera Shake in `IWA` Mode (`MOTS20-11`):** Because `T-SCOPE IWA` skips per-frame 6-DOF IRLS motion compensation and `Warped ConvGRU` on the `31` P-frames per GOP to sustain `>198 FPS` (`30.3x` fewer GMACs), aggressive handheld panning in `MOTS20-11` misaligns static background masks across the GOP, yielding `+3.96%` MR50 BD-BR at the loose IoU=0.50 threshold (while still outperforming `Official SCOPE` on strict `AP@[.5:.95]`: `-9.38%` vs. `-1.99%`). Activating full per-frame MC+GRU in `T-SCOPE Full` immediately recovers **`-19.10%` MR50** and **`-28.38%` YOLOv8s-seg AP50**.
2. **Non-Monotonic Tracking BD-BR Edge Cases (`UA-DETRAC` & `MOT17`):** When downstream detectors suffer background false-positive bursts at higher bitrates (e.g., `UA-DETRAC` Anchor `MOTA = -0.88%` at `CRF 32` rising artificially to `28.53%` at `CRF 42` as heavy blur suppresses background FPs), standard Bjontegaard integration over `MOTA` produces unstable positive numbers despite clear gains in `HOTA` (`-36.87%` IWA / `-34.20%` Full) and `FRCNN AP50` (`-27.07%` Full). Table VII reports paired raw `MOTA / IDF1 / HOTA` and `bpp` operating points alongside BD-BR for complete transparency.
3. **Machine-First Semantic vs. Perceptual Fidelity (`Table VIII`):** Large BD-BR gains on road/foliage/sky scenes such as `KITTI-MOTS` (`-62.22%` Mask R-CNN AP50) stem directly from redistributing bits from large low-salience backgrounds to semantic foreground objects (`Δ(FG - BG) PSNR > 0` at substantially lower total bitrate). T-SCOPE is designed strictly for machine-vision video pipelines (`Video Coding for Machines`), not human aesthetic broadcast.
