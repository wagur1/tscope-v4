# AccMPEG (Du et al., MLSys 2022) — T-SCOPE v4 Multi-Domain Benchmark Report

- **Upstream Reference:** `https://github.com/KuntaiDu/AccMPEG.git` (`MLSys` branch: `maskgen/SSD/accmpegmodel.py` + `AccGrad`)
- **Contract:** `640x384`, `yuv420p`, `GOP=32`, `CRF in [27, 32, 37, 42]`, `aq-mode=2`, monotonic `PCHIP BD-BR` + `10,000` paired clip-block bootstrap 95% CIs.
- **Training Provenance:** domains=`['davis', 'kitti', 'mot17', 'visdrone']`, `accgrad_mode=paper_loss_grad`, `init=upstream_ssd:mb2-ssd-lite-mp-0_686.pth`, `yolov8s_strictly_unseen_zeroshot=True`.
- **Complexity (`640x384` on `Tesla T4`):** `3.9311M` params, `2.1938 GMACs/f`, `5.83 ms/f` (`171.52 FPS`).

## 1. Multi-Domain Detection & Tracking BD-BR (`libx265` LDP, `GOP=32`)

| Method | MOT17 FR50 (51c) | MOT17 YO50 | MOT17 HOTA | MOT20 FR50 (30c) | MOT20 YO50 | MOT20 HOTA | VISDRONE FR50 (40c) | VISDRONE YO50 | VISDRONE HOTA | KITTI FR50 (20c) | KITTI YO50 | KITTI HOTA |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Direct libx265 Anchor** | +0.00% | +0.00% | +0.00% | +0.00% | +0.00% | +0.00% | +0.00% | +0.00% | +0.00% | +0.00% | +0.00% | +0.00% |
| **AccMPEG (Accmpeg Nonneg)** | -14.61% `[-21.4, -9.0]` | -14.38% `[-19.6, -6.9]` | -2.11% | -2.35% `[-7.2, +2.3]` | +9.66% `[+3.8, +14.6]` | +8.45% | -18.95% `[-24.5, -13.6]` | -11.13% `[-18.6, -1.1]` | +3.28% | -12.14% `[-38.8, +18.2]` | -6.72% `[-18.7, +22.7]` | -21.55% |
| **AccMPEG (Accmpeg Bidir10)** | -12.08% `[-20.5, -5.7]` | -3.09% `[-11.3, +4.4]` | +1.08% | +6.41% `[-0.2, +13.7]` | +32.23% `[+24.0, +42.2]` | +28.37% | -16.92% `[-27.9, -7.1]` | -5.08% `[-16.3, +11.4]` | +26.53% | -26.75% `[-44.3, -4.5]` | -13.39% `[-30.4, +13.6]` | -4.09% |
| **AccMPEG (Accmpeg Upstream Coco)** | -11.89% `[-19.1, -5.7]` | -10.87% `[-17.5, -0.7]` | -14.74% | +4.40% `[+0.2, +12.6]` | +13.11% `[+4.1, +19.6]` | +6.53% | +16.93% `[+5.8, +28.4]` | +12.35% `[-6.4, +29.1]` | -13.46% | -11.74% `[-37.1, +32.9]` | +2.67% `[-16.0, +27.2]` | -17.22% |
| **Official SCOPE (arXiv '26)** | +0.34% `[-8.2, +6.1]` | +3.22% `[-6.3, +9.2]` | +1.59% | -2.57% `[-6.9, +4.3]` | +7.24% `[+0.5, +15.0]` | +9.31% | -5.30% | +5.55% | -6.00% | -27.70% | -3.80% | -14.01% |
| **T-SCOPE IWA (Ours)** | -22.34% `[-29.3, -18.6]` | -24.99% `[-32.4, -17.9]` | -20.89% | -18.71% `[-23.4, -13.8]` | -16.49% `[-21.2, -11.0]` | -11.61% | -27.43% | -34.72% | -35.30% | -16.61% | -17.98% | -35.91% |
| **T-SCOPE Full (Ours)** | -31.83% `[-36.6, -27.8]` | -34.94% `[-40.3, -30.2]` | -31.65% | -24.56% `[-28.9, -17.2]` | -19.58% `[-26.8, -15.1]` | -19.97% | -42.94% | -44.07% | -40.95% | -52.22% | -49.87% | -61.74% |

## 2. H.264 (`libx264` LDP, `GOP=32`) Evaluation (AccMPEG Native Codec Family)

| Dataset | Method | FG Area % | Tot BDBR FR50 (95% CI) | Tot BDBR YO50 (95% CI) | Tot BDBR HOTA |
| :--- | :--- | ---: | ---: | ---: | ---: |
| `mot17` (51c) | `anchor` | -- | +0.00% | +0.00% | +0.00% |
| `mot17` (51c) | `accmpeg_nonneg` | 22.1% | -27.12% `[-28.9, -23.6]` | -26.02% `[-29.5, -22.6]` | -14.17% |
| `mot17` (51c) | `accmpeg_bidir10` | 22.1% | -33.84% `[-36.0, -30.6]` | -31.51% `[-35.2, -27.4]` | -18.20% |
| `mot17` (51c) | `accmpeg_upstream_coco` | 17.0% | -22.10% `[-25.8, -15.2]` | -20.81% `[-26.3, -14.1]` | -18.39% |
| `kitti_val` (20c) | `anchor` | -- | +0.00% | +0.00% | +0.00% |
| `kitti_val` (20c) | `accmpeg_nonneg` | 16.4% | -33.47% `[-42.5, -21.6]` | -31.16% `[-42.0, -14.0]` | -36.50% |
| `kitti_val` (20c) | `accmpeg_bidir10` | 16.4% | -33.25% `[-47.5, -17.2]` | -33.01% `[-51.3, -19.6]` | -42.30% |
| `kitti_val` (20c) | `accmpeg_upstream_coco` | 5.2% | -24.85% `[-40.3, -15.6]` | -27.60% `[-44.8, -18.0]` | -40.58% |

## 3. `anchor_x265` Parity Verification vs. `outputs_v4_multidomain/eval_reports/`

| Benchmark | Checked | Passed | Max bpp Diff | Max FR50 Diff (pp) | Max YO50 Diff (pp) | Max HOTA Diff (pp) |
| :--- | :---: | :---: | ---: | ---: | ---: | ---: |
| `kitti_val_x264_ldp` | `False` | `--` | -- | -- | -- | -- |
| `kitti_val_x265_ldp` | `True` | `True` | 0.0 | 0.014 | 0.07 | 0.009 |
| `mot17_x264_ldp` | `False` | `--` | -- | -- | -- | -- |
| `mot17_x265_ldp` | `True` | `True` | 0.0 | 0.374 | 0.008 | 0.004 |
| `mot20_x265_ldp` | `True` | `True` | 0.0 | 0.006 | 0.006 | 0.03 |
| `visdrone_x265_ldp` | `True` | `True` | 0.0 | 0.051 | 0.008 | 0.02 |
