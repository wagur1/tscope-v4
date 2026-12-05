# T-SCOPE v4 Paper Selling-Point Tables (2 Core Modes + Consolidated Ablation)

- **Mode 1 — T-SCOPE Full (`v4_resnet18_full`)**: Maximum BD-BR compression across Detection, Tracking, and Instance Segmentation (`15.1–134.9 FPS`).
- **Mode 2 — T-SCOPE IWA (`v4_resnet18_iwa`)**: Real-time `>115 FPS` (`198.0–814.7 FPS` across `1080p–384p`, `30.3x` fewer GMACs via I-frame weight/QP reuse) while far outperforming Official SCOPE and How2Compress.

## Table I: Multi-Domain Detection & Tracking BD-BR (libx265 LDP, GOP=32)

| Method | MOT17 FR50 | MOT17 YO50 | MOT20 FR50 | MOT20 YO50 | MOT20 HOTA | VisDrone FR50 | VisDrone YO50 | VisDrone HOTA | KITTI FR50 | KITTI YO50 | KITTI HOTA | DETRAC FR50 | DETRAC HOTA |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Direct libx265 Anchor | +0.00% | +0.00% | +0.00% | +0.00% | +0.00% | +0.00% | +0.00% | +0.00% | +0.00% | +0.00% | +0.00% | +0.00% | +0.00% |
| Official SCOPE (arXiv '26) | +2.11% | -3.43% | -2.57% | +7.24% | +9.31% | -5.30% | +5.55% | -6.00% | -27.70% | -3.80% | -14.01% | -4.81% | -0.89% |
| How2Compress-Adapted (Disjoint) | +0.46% | +1.65% | -- | -- | -- | -- | -- | -- | -- | -- | -- | -- | -- |
| How2Compress-Orig (70/30 Bridge) | -12.41% | -7.01% | -- | -- | -- | -- | -- | -- | -- | -- | -- | -- | -- |
| T-SCOPE IWA (Ours, >198 FPS) | -22.34% | -24.99% | -18.71% | -16.49% | -11.61% | -27.43% | -34.72% | -35.30% | -16.61% | -17.98% | -35.91% | -8.12% | **-36.87%** |
| T-SCOPE Full (Ours, Max Comp.) | **-31.83%** | **-34.94%** | **-24.56%** | **-19.58%** | **-19.97%** | **-42.94%** | **-44.07%** | **-40.95%** | **-52.22%** | **-49.87%** | **-61.74%** | **-27.07%** | -34.20% |

> MOT17 T-SCOPE & How2Compress rows use full 51-clip held-out test set (Official SCOPE YO50 from 20-clip MOT17 multi-detector run).


## Table II: Zero-Shot 5-Detector Generalization BD-BR (MOT17 20c & MOT20 30c, x265_ldp)

| Method | M17 FRCNN | M17 YOLOv8s | M17 RT-DETR | M17 RetinaNet | M17 FCOS | M20 FRCNN | M20 YOLOv8s | M20 RT-DETR | M20 RetinaNet | M20 FCOS |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Direct libx265 Anchor | +0.00% | +0.00% | +0.00% | +0.00% | +0.00% | +0.00% | +0.00% | +0.00% | +0.00% | +0.00% |
| Official SCOPE (arXiv '26) | -1.01% | -3.43% | -7.21% | +0.76% | -3.15% | -2.57% | +7.24% | +1.11% | -3.44% | -2.73% |
| T-SCOPE IWA (Ours, >198 FPS) | -21.44% | -27.91% | -15.50% | -14.90% | -19.82% | -18.71% | -16.49% | -18.81% | -13.31% | -17.84% |
| T-SCOPE Full (Ours, Max Comp.) | **-30.54%** | **-44.04%** | **-36.39%** | **-24.08%** | **-31.77%** | **-24.56%** | **-19.58%** | **-24.50%** | **-20.52%** | **-23.77%** |

## Table III: Real-GT Instance Segmentation BD-BR (x265_ldp)

| Method | KITTI-MOTS MR50 (95% CI) | KITTI-MOTS YO50 | DAVIS MR J&F | DAVIS YO J&F | MOTS20-11 MR50 | MOTS20-11 MR50:95 | MOTS20-11 YO50 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Direct libx265 Anchor | +0.00% | +0.00% | +0.00% | +0.00% | +0.00% | +0.00% | +0.00% |
| Official SCOPE (arXiv '26) | -20.50% `[-24.5, -16.2]` | -17.92% | -6.73% | -1.84% | +0.36% | -1.99% | +6.81% |
| T-SCOPE IWA (Ours, >198 FPS) | -39.29% `[-43.8, -33.5]` | -33.33% | -13.07% | -11.63% | +3.96% | -9.38% | -2.38% |
| T-SCOPE Full (Ours, Max Comp.) | **-62.22%** `[-65.7, -58.3]` | **-60.66%** | **-30.06%** | **-28.27%** | **-19.10%** | **-21.14%** | **-28.38%** |

> On aggressive handheld camera motion (MOTS20-11), T-SCOPE IWA still beats Official SCOPE on AP@[.5:.95] (-9.38% vs -1.99% MR; -11.90% vs +1.42% YO-seg), while T-SCOPE Full achieves full MC+GRU gains (-19.10% MR50 / -28.38% YO50).


## Table IV: Cross-Codec Generalization BD-BR (HEVC x265, H.264 x264, VP9, SVT-AV1)

| Method | KM-x265 MR50 | KM-x265 YO50 | KM-x264 MR50 | KM-x264 YO50 | M17-x265 FR50 | M17-x265 YO50 | M17-VP9 FR50 | M17-VP9 YO50 | M17-AV1 FR50 | M17-AV1 YO50 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Direct Standard Anchor | +0.00% | +0.00% | +0.00% | +0.00% | +0.00% | +0.00% | +0.00% | +0.00% | +0.00% | +0.00% |
| T-SCOPE IWA (Ours, >198 FPS) | -39.29% | -33.33% | -35.52% | -32.84% | -22.34% | -24.99% | -19.09% | -16.22% | **-53.18%** | -31.28% |
| T-SCOPE Full (Ours, Max Comp.) | **-62.22%** | **-60.66%** | **-51.60%** | **-49.58%** | **-31.83%** | **-34.94%** | **-46.58%** | **-48.28%** | -37.82% | **-37.82%** |

## Table V: Multi-Resolution Latency, Throughput (FPS), and Compute (GMACs/f) on RTX PRO 6000

| Resolution | Full ms/f | Full FPS | Full GMACs/f | IWA ms/f | IWA FPS | IWA GMACs/f | Speedup (x) | GMACs Red. (x) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 384p (640x384) | 7.41 | 134.91 | 123.56 | **1.23** | **814.72** | **4.07** | **6.04** | **30.33** |
| 480p (848x480) | 11.92 | 83.89 | 204.65 | **1.48** | **677.37** | **6.75** | **8.08** | **30.33** |
| 720p (1280x720) | 26.57 | 37.64 | 463.35 | **2.38** | **419.25** | **15.28** | **11.14** | **30.33** |
| 1080p (1920x1088) | 66.23 | 15.10 | 1050.27 | **5.05** | **198.04** | **34.63** | **13.12** | **30.33** |

## Table VI: Consolidated Architecture & Component Ablation Study (x265_ldp, 8 Variants)

| Variant | M17 FR50 | M17 YO50 | M20 FR50 | M20 YO50 | VD FR50 | VD YO50 | KITTI FR50 | KITTI HOTA | KM MR50 | KM YO50 | DAVIS J&F | MOTS20 MR50 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| v3_mot17_full (U-Net, MOT17-only) | -17.69% | -24.44% | -12.60% | -11.44% | +0.42% | -7.59% | -10.61% | -11.84% | -5.52% | -3.88% | -8.79% | -8.37% |
| v3_mot17_iwa (U-Net IWA, MOT17-only) | -8.29% | -26.02% | -9.19% | -7.13% | +14.22% | +7.25% | -13.40% | -9.31% | -5.08% | -2.84% | -2.91% | -11.49% |
| v3_unet_md_full (U-Net, Multi-Domain) | -5.92% | -14.63% | -14.22% | -11.61% | -14.44% | -19.07% | -37.50% | -53.54% | -52.85% | -52.43% | -19.64% | -17.10% |
| v3_unet_md_iwa (U-Net IWA, Multi-Domain) | -10.51% | -7.85% | -6.00% | -6.48% | +5.56% | +2.24% | -23.05% | -24.09% | -35.70% | -31.54% | -5.55% | -14.29% |
| v4_resnet18_spatial_only (w/o Temporal MC+GRU) | -21.95% | -41.36% | -24.00% | -18.81% | -38.08% | -34.13% | -37.80% | -42.88% | -43.64% | -42.17% | -22.97% | -2.37% |
| v4_resnet18_wo_ctu (w/o CTU Delta-QP STE) | -19.89% | -27.17% | -23.97% | **-20.29%** | -39.01% | -34.28% | -44.44% | -47.82% | -50.73% | -46.78% | -23.76% | -4.47% |
| T-SCOPE IWA (v4_resnet18_iwa, Real-Time >198 FPS) | -21.44% | -27.91% | -18.71% | -16.49% | -27.43% | -34.72% | -16.61% | -35.91% | -39.29% | -33.33% | -13.07% | +3.96% |
| T-SCOPE Full (v4_resnet18_full, Complete) | **-30.54%** | **-44.04%** | **-24.56%** | -19.58% | **-42.94%** | **-44.07%** | **-52.22%** | **-61.74%** | **-62.22%** | **-60.66%** | **-30.06%** | **-19.10%** |
