# PreprocessingICM (Lu et al., IEEE TCSVT Dec. 2024) — T-SCOPE v4 Matched Baseline Report

## Upstream Fidelity & Protocol
- **Upstream Reference:** `https://github.com/XingtongGe/PreprocessingICM` (Lu et al., Preprocessing Enhanced Image Compression for Machine Vision, IEEE TCSVT Vol. 34, No. 12, pp. 13556-13568, Dec. 2024)
- **Architecture:** Dual-branch `1x1` + 4-stage U-Net `[32, 64, 128, 256, 512]` + 8 `Scaling_Net` QAL modules (`9,461,537` params = `9.4615M`, spatial-only, `ctu_qp_offsets=None`).
- **Compute (`640x384`, GOP=32):** `50.0687 GMACs/frame`, `40.655 ms/frame`, `24.6 FPS` on `Tesla T4`.
- **Matched Protocol:** `640x384`, `yuv420p`, `GOP=32`, `CRF in {27, 32, 37, 42}`, single frozen Faster R-CNN v2 teacher (`use_yolov8s=False` in training), Hybrid Real-Codec STE (`libx265` + `libx264`), monotonic `PCHIP BD-BR` + 10k bootstrap CI.

## Multi-Domain Benchmark Results (`preprocessing_icm` vs `anchor`)

| Dataset | Codec | Clips | FR50 BD-BR | YO50 BD-BR | HOTA BD-BR | MR50 BD-BR | J&F BD-BR |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `DAVIS-2017-val` | `x265_ldp` | 49 | -- | -- | -- | -- | -11.86% |
| `kitti_mots` | `x265_ldp` | 90 | -- | -57.30% `[-62.2, -51.3]` | -- | -56.23% `[-59.9, -51.8]` | -- |
| `kitti_val` | `x265_ldp` | 20 | -58.23% | -64.51% | -62.04% | -- | -- |
| `mot17` | `x265_ldp` | 51 | -7.68% `[-18.7, +2.6]` | -27.65% `[-37.9, -14.3]` | -53.83% | -- | -- |
| `mot20` | `x265_ldp` | 30 | -31.11% `[-36.9, -22.4]` | -37.35% `[-44.3, -33.2]` | -23.37% | -- | -- |
| `mots20_11` | `x265_ldp` | 28 | -- | -21.69% `[-37.3, -3.5]` | -- | -6.34% `[-18.3, +0.5]` | -- |
| `visdrone` | `x265_ldp` | 40 | -46.98% | -50.01% | -46.47% | -- | -- |

## Multi-Resolution Complexity & Throughput

| Resolution | Dimensions | GMACs/f | ms/f | FPS | Peak VRAM (MB) |
| :--- | :--- | ---: | ---: | ---: | ---: |
| `384p` | `640x384` | 50.0687 | 40.655 | 24.6 | 5190.59 |
| `480p` | `848x480` | 82.9263 | 86.966 | 11.5 | 5945.84 |
| `720p` | `1280x720` | 187.7576 | 185.509 | 5.39 | 2562.49 |
| `1080p` | `1920x1088` | 425.5839 | 460.434 | 2.17 | 3663.11 |
