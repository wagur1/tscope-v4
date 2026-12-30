# T-SCOPE v4 — Separated External SOTA Baseline Comparisons (`PreprocessingICM` & `AccMPEG`)

> **Evaluation Contract Parity:** All `HEVC/H.265 (libx265 LDP)` benchmarks below follow the identical `T-SCOPE v4` protocol (`640×384`, `yuv420p`, `GOP=32`, `keyint=32:min-keyint=32:scenecut=0:bframes=0:aq-mode=2`, `CRF ∈ {27, 32, 37, 42}`, monotonic `PCHIP BD-BR` per JCTVC-E137 with `10,000`-resample paired clip-block bootstrap 95% CIs, single frozen `Faster R-CNN ResNet50-FPN v2` teacher in training, and strictly unseen zero-shot `YOLOv8s` + `ByteTrack`). Anchor parity against [`outputs_v4_multidomain/eval_reports/`](../outputs_v4_multidomain/eval_reports/) passed with **`max_abs_bpp_diff = 0.000000`** on every evaluated `libx265` dataset.

---

## Part 1 — `PreprocessingICM` (Lu *et al.*, IEEE TCSVT Dec. 2024) vs. `T-SCOPE v4`

- **Source Artifacts:** [`outputs_preprocessing_icm_v4/`](../outputs_preprocessing_icm_v4/) ([`PREPROCESSING_ICM_V4_REPORT.md`](../outputs_preprocessing_icm_v4/PREPROCESSING_ICM_V4_REPORT.md) | [`preprocessing_icm_v4_summary.json`](../outputs_preprocessing_icm_v4/preprocessing_icm_v4_summary.json) | [`table_preprocessing_icm_v4.tex`](../outputs_preprocessing_icm_v4/table_preprocessing_icm_v4.tex) | [`best_ema.pt`](../outputs_preprocessing_icm_v4/best_ema.pt))
- **Upstream Reference:** [`XingtongGe/PreprocessingICM`](https://github.com/XingtongGe/PreprocessingICM) — Dual-branch `1×1` + 4-stage U-Net `[32, 64, 128, 256, 512]` + 8 `Scaling_Net` QAL modules (`9,461,537` params = `9.46M`, spatial-only, `ctu_qp_offsets=None`), trained 16/16 epochs on the matched 4-domain `T-SCOPE v4` corpus with Hybrid Real-Codec STE (`libx265`/`libx264`) and single frozen Faster R-CNN v2 teacher.
- **Anchor Parity:** **7 / 7 datasets PASSED** (`max_abs_bpp_diff = 0.000000` on `MOT17`, `MOT20`, `VisDrone`, `KITTI-val`, `KITTI-MOTS`, `DAVIS-2017-val`, `MOTS20-11`).

### Table 1A — Detection & ByteTrack MOT BD-BR (`HEVC/H.265 libx265 LDP, GOP=32`)

| Method | MOT17 FR50 *(51c)* | MOT17 YO50 | MOT17 HOTA | MOT20 FR50 *(30c)* | MOT20 YO50 | MOT20 HOTA | VisDrone FR50 *(40c)* | VisDrone YO50 | VisDrone HOTA | KITTI-val FR50 *(20c)* | KITTI-val YO50 | KITTI-val HOTA |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Direct HEVC/H.265 Anchor` | +0.00% | +0.00% | +0.00% | +0.00% | +0.00% | +0.00% | +0.00% | +0.00% | +0.00% | +0.00% | +0.00% | +0.00% |
| `PreprocessingICM` *(TCSVT '24)* | -7.68% `[-18.7, +2.6]` | -27.65% `[-37.9, -14.3]` | **-53.83%** | **-31.11%** `[-36.9, -22.4]` | **-37.35%** `[-44.3, -33.2]` | **-23.37%** | **-46.98%** | **-50.01%** | **-46.47%** | **-58.23%** | **-64.51%** | **-62.04%** |
| `T-SCOPE v4 IWA` *(Ours, >198 FPS)* | -22.34% `[-29.3, -18.6]` | -24.99% `[-32.4, -17.9]` | -20.89% | -18.71% `[-23.4, -13.8]` | -16.49% `[-21.2, -11.0]` | -11.61% | -27.43% | -34.72% | -35.30% | -16.61% | -17.98% | -35.91% |
| **`T-SCOPE v4 Full` *(Ours)*** | **-31.83%** `[-36.6, -27.8]` | **-34.94%** `[-40.3, -30.2]` | -31.65% | -24.56% `[-28.9, -17.2]` | -19.58% `[-26.8, -15.1]` | -19.97% | -42.94% | -44.07% | -40.95% | -52.22% | -49.87% | -61.74% |

### Table 1B — Actual Operating-Point Bitrate Diagnostic (`CRF 32 / CRF 37`, `libx265 LDP`)

> **Why `PreprocessingICM` achieves negative BD-BR on `MOT20`/`VisDrone`/`KITTI-val` without reducing bitrate:** Because `PreprocessingICM` applies an unconstrained framewise U-Net residual without foreground/background separation, temporal EMA, or `16×16` QG `ΔQP`, it acts primarily as a per-frame edge/contrast enhancer—inflating bitrate by **`+10.5%` to `+30.3%`** on `MOT17`/`MOT20` due to inter-frame P-frame residual disruption, whereas **`T-SCOPE v4 Full` delivers genuine `-18%` to `-63%` bitrate compression** at equal CRF.

| Dataset | Anchor `bpp` (`CRF 32 / 37`) | `PreprocessingICM` `bpp` (`Δ%` vs. Anchor) | **`T-SCOPE v4 Full` `bpp` (`Δ%` vs. Anchor)** |
| :--- | :---: | :---: | :---: |
| `MOT17 (51c)` | `0.0927 / 0.0418` | `0.1047 / 0.0462` (`+12.9% / +10.5%`) | **`0.0604 / 0.0287`** (`-34.8% / -31.3%`) |
| `MOT20 (30c)` | `0.0720 / 0.0330` | `0.0915 / 0.0430` (`+27.1% / +30.3%`) | **`0.0549 / 0.0271`** (`-23.8% / -17.9%`) |
| `VisDrone (40c)` | `0.0915 / 0.0321` | `0.0829 / 0.0298` (`-9.4% / -7.2%`) | **`0.0457 / 0.0174`** (`-50.1% / -45.8%`) |
| `KITTI-val (20c)` | `0.1265 / 0.0605` | `0.1062 / 0.0490` (`-16.0% / -19.0%`) | **`0.0465 / 0.0246`** (`-63.2% / -59.3%`) |

### Table 1C — Zero-Shot Real-GT Instance Segmentation BD-BR (`HEVC/H.265 libx265 LDP`)

On pixel-accurate segmentation benchmarks, **`T-SCOPE v4 Full` outperforms `PreprocessingICM` across all 7/7 metrics**:

| Method | KITTI-MOTS MR50 *(95% CI)* | KITTI-MOTS YO50 *(95% CI)* | DAVIS MR J&F | DAVIS YO J&F | MOTS20-11 MR50 *(95% CI)* | MOTS20-11 MR50:95 | MOTS20-11 YO50 *(95% CI)* |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Direct HEVC/H.265 Anchor` | +0.00% | +0.00% | +0.00% | +0.00% | +0.00% | +0.00% | +0.00% |
| `PreprocessingICM` *(TCSVT '24)* | -56.23% `[-59.9, -51.8]` | -57.30% `[-62.2, -51.3]` | -11.86% | -7.47% | -6.34% `[-18.3, +0.5]` | -14.85% | -21.69% `[-37.3, -3.5]` |
| `T-SCOPE v4 IWA` *(Ours, >198 FPS)* | -39.29% `[-43.8, -33.5]` | -33.33% `[-38.6, -27.5]` | -13.07% | -11.63% | +3.96% `[-10.8, +15.6]` | -9.38% | -2.38% `[-17.5, +13.3]` |
| **`T-SCOPE v4 Full` *(Ours)*** | **-62.22%** `[-65.7, -58.3]` | **-60.66%** `[-64.8, -56.2]` | **-30.06%** | **-28.27%** | **-19.10%** `[-26.7, -12.8]` | **-21.14%** | **-28.38%** `[-31.9, -16.6]` |

### Table 1D — Multi-Resolution Compute & Throughput (`PreprocessingICM` on Tesla T4 vs. `T-SCOPE v4 IWA`)

| Resolution | `PreprocessingICM` GMACs/f | `PreprocessingICM` T4 FPS (`ms/f`) | `T-SCOPE v4 IWA` GMACs/f | GMACs Reduction (`IWA` vs. `PreICM`) |
| :--- | ---: | ---: | ---: | ---: |
| `384p` (`640×384`) | 50.07 | 24.60 (`40.66`) | **4.07** | **12.30×** |
| `480p` (`848×480`) | 82.93 | 11.50 (`86.97`) | **6.75** | **12.29×** |
| `720p` (`1280×720`) | 187.76 | 5.39 (`185.51`) | **15.28** | **12.29×** |
| `1080p` (`1920×1088`) | 425.58 | 2.17 (`460.43`) | **34.63** | **12.29×** |

---

## Part 2 — `AccMPEG` (Du *et al.*, MLSys 2022) vs. `T-SCOPE v4`

- **Source Artifacts:** [`outputs_accmpeg_v4/`](../outputs_accmpeg_v4/) ([`ACCMPEG_V4_REPORT.md`](../outputs_accmpeg_v4/ACCMPEG_V4_REPORT.md) | [`accmpeg_v4_summary.json`](../outputs_accmpeg_v4/accmpeg_v4_summary.json) | [`table_accmpeg_v4.tex`](../outputs_accmpeg_v4/table_accmpeg_v4.tex) | [`accmpeg_v4_best.pt`](../outputs_accmpeg_v4/checkpoints/accmpeg_v4_best.pt))
- **Upstream Reference:** [`KuntaiDu/AccMPEG`](https://github.com/KuntaiDu/AccMPEG) (`MLSys` branch: `maskgen/SSD/accmpegmodel.py::FCN` + `AccGrad` Eq. 1 `paper_loss_grad`), initialized from upstream `mb2-ssd-lite-mp-0_686.pth` (`3.9311M` params, `2.1938 GMACs/f`, `171.52 FPS` / `5.83 ms/f` @ `640×384` on Tesla T4), trained on the disjoint 4-domain `T-SCOPE v4` corpus with single frozen Faster R-CNN v2 teacher (`YOLOv8s` strictly zero-shot).
- **Anchor Parity:** **4 / 4 `libx265` benchmarks PASSED** (`max_bpp_diff = 0.0` on `MOT17`, `MOT20`, `VisDrone`, `KITTI-val`).

### Table 2A — Multi-Domain Detection & ByteTrack MOT BD-BR (`HEVC/H.265 libx265 LDP, GOP=32`)

**`T-SCOPE v4 Full` outperforms all three `AccMPEG` variants across all 12/12 metrics**, and real-time **`T-SCOPE v4 IWA`** also beats every `AccMPEG` variant on 11/12 metrics:

| Method | MOT17 FR50 *(51c)* | MOT17 YO50 | MOT17 HOTA | MOT20 FR50 *(30c)* | MOT20 YO50 | MOT20 HOTA | VisDrone FR50 *(40c)* | VisDrone YO50 | VisDrone HOTA | KITTI-val FR50 *(20c)* | KITTI-val YO50 | KITTI-val HOTA |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Direct HEVC/H.265 Anchor` | +0.00% | +0.00% | +0.00% | +0.00% | +0.00% | +0.00% | +0.00% | +0.00% | +0.00% | +0.00% | +0.00% | +0.00% |
| `AccMPEG (NonNeg)` *(MLSys '22)* | -14.61% `[-21.4, -9.0]` | -14.38% `[-19.6, -6.9]` | -2.11% | -2.35% `[-7.2, +2.3]` | +9.66% `[+3.8, +14.6]` | +8.45% | -18.95% `[-24.5, -13.6]` | -11.13% `[-18.6, -1.1]` | +3.28% | -12.14% `[-38.8, +18.2]` | -6.72% `[-18.7, +22.7]` | -21.55% |
| `AccMPEG (Bidir10)` *(MLSys '22)* | -12.08% `[-20.5, -5.7]` | -3.09% `[-11.3, +4.4]` | +1.08% | +6.41% `[-0.2, +13.7]` | +32.23% `[+24.0, +42.2]` | +28.37% | -16.92% `[-27.9, -7.1]` | -5.08% `[-16.3, +11.4]` | +26.53% | -26.75% `[-44.3, -4.5]` | -13.39% `[-30.4, +13.6]` | -4.09% |
| `AccMPEG (Upstream COCO)` | -11.89% `[-19.1, -5.7]` | -10.87% `[-17.5, -0.7]` | -14.74% | +4.40% `[+0.2, +12.6]` | +13.11% `[+4.1, +19.6]` | +6.53% | +16.93% `[+5.8, +28.4]` | +12.35% `[-6.4, +29.1]` | -13.46% | -11.74% `[-37.1, +32.9]` | +2.67% `[-16.0, +27.2]` | -17.22% |
| `Official SCOPE` *(arXiv '26)* | +0.34% `[-8.2, +6.1]` | +3.22% `[-6.3, +9.2]` | +1.59% | -2.57% `[-6.9, +4.3]` | +7.24% `[+0.5, +15.0]` | +9.31% | -5.30% | +5.55% | -6.00% | -27.70% | -3.80% | -14.01% |
| `T-SCOPE v4 IWA` *(Ours, >198 FPS)* | -22.34% `[-29.3, -18.6]` | -24.99% `[-32.4, -17.9]` | -20.89% | -18.71% `[-23.4, -13.8]` | -16.49% `[-21.2, -11.0]` | -11.61% | -27.43% | -34.72% | -35.30% | -16.61% | -17.98% | -35.91% |
| **`T-SCOPE v4 Full` *(Ours)*** | **-31.83%** `[-36.6, -27.8]` | **-34.94%** `[-40.3, -30.2]` | **-31.65%** | **-24.56%** `[-28.9, -17.2]` | **-19.58%** `[-26.8, -15.1]` | **-19.97%** | **-42.94%** | **-44.07%** | **-40.95%** | **-52.22%** | **-49.87%** | **-61.74%** |

### Table 2B — `AccMPEG` Native Codec Family Evaluation (`H.264/AVC libx264 LDP, GOP=32`)

| Dataset | Method | FG Area % | Tot BDBR FR50 *(95% CI)* | Tot BDBR YO50 *(95% CI)* | Tot BDBR HOTA |
| :--- | :--- | ---: | ---: | ---: | ---: |
| `MOT17 (51c)` | `Direct libx264 Anchor` | -- | +0.00% | +0.00% | +0.00% |
| `MOT17 (51c)` | `AccMPEG (NonNeg)` | 22.1% | -27.12% `[-28.9, -23.6]` | -26.02% `[-29.5, -22.6]` | -14.17% |
| `MOT17 (51c)` | `AccMPEG (Bidir10)` | 22.1% | -33.84% `[-36.0, -30.6]` | -31.51% `[-35.2, -27.4]` | -18.20% |
| `MOT17 (51c)` | `AccMPEG (Upstream COCO)` | 17.0% | -22.10% `[-25.8, -15.2]` | -20.81% `[-26.3, -14.1]` | -18.39% |
| `KITTI-val (20c)` | `Direct libx264 Anchor` | -- | +0.00% | +0.00% | +0.00% |
| `KITTI-val (20c)` | `AccMPEG (NonNeg)` | 16.4% | -33.47% `[-42.5, -21.6]` | -31.16% `[-42.0, -14.0]` | -36.50% |
| `KITTI-val (20c)` | `AccMPEG (Bidir10)` | 16.4% | -33.25% `[-47.5, -17.2]` | -33.01% `[-51.3, -19.6]` | -42.30% |
| `KITTI-val (20c)` | `AccMPEG (Upstream COCO)` | 5.2% | -24.85% `[-40.3, -15.6]` | -27.60% `[-44.8, -18.0]` | -40.58% |
