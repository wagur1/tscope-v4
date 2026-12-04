# T-SCOPE v3 — Báo cáo Đánh giá Zero-Shot Instance Segmentation (Đa nhiệm Detection + Tracking + Segmentation)

- **Anchor Parity (`MOT17-11` / `MOTS20-11` vs. `comparison_summary.json`):** `{'checked': True, 'passed': True, 'max_total_bpp_diff': 0.0}`
- **Điều kiện đánh giá:** `libx265`, `640×384`, `yuv420p`, `GOP=32`, `CRF ∈ {27, 32, 37, 42}`. Checkpoint `release_ckpts/` **không train lại**, đánh giá zero-shot trên **Mask R-CNN R50-FPN v2** và **YOLOv8s-seg**.

## MOTS20-11 (Pedestrian, 896f)
### Backbone: `Mask R-CNN R50-FPN v2`

| Method | Tot BDBR Mask AP@50 (95% CI) | P-BDBR Mask AP@50 | Tot BDBR Mask AP@50:95 | CRF32 Mask AP@50 | CRF32 Mask IoU | CRF32 Boundary IoU (2px) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Direct libx265 Anchor** | +0.00% | +0.00% | +0.00% | 83.53% | 80.08% | 28.95% |
| **Official SCOPE (arXiv '26)** | -7.18% `[-10.8, +2.8]` | -7.27% | -1.19% | 84.10% | 80.16% | 29.18% |
| **T-SCOPE Spatial-Only** | -13.26% `[-17.3, -3.1]` | -13.38% | -5.87% | 84.11% | 79.87% | 28.75% |
| **T-SCOPE IWA-Bypass (Ours)** | -13.23% `[-17.2, -3.0]` | -12.82% | -4.66% | 83.29% | 79.82% | 28.31% |
| **T-SCOPE Full (Ours)** | -14.09% `[-22.5, -3.2]` | -13.74% | -10.80% | 83.45% | 80.06% | 28.73% |

### Backbone: `YOLOv8s-seg`

| Method | Tot BDBR Mask AP@50 (95% CI) | P-BDBR Mask AP@50 | Tot BDBR Mask AP@50:95 | CRF32 Mask AP@50 | CRF32 Mask IoU | CRF32 Boundary IoU (2px) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Direct libx265 Anchor** | +0.00% | +0.00% | +0.00% | 79.30% | 78.78% | 21.97% |
| **Official SCOPE (arXiv '26)** | +9.38% `[-4.1, +19.0]` | +10.11% | +2.00% | 78.46% | 78.98% | 21.89% |
| **T-SCOPE Spatial-Only** | -14.16% `[-25.3, -6.5]` | -14.34% | -8.89% | 79.43% | 78.73% | 22.04% |
| **T-SCOPE IWA-Bypass (Ours)** | -2.73% `[-17.1, +3.2]` | -1.76% | -2.36% | 78.50% | 78.68% | 21.64% |
| **T-SCOPE Full (Ours)** | -10.71% `[-23.9, -2.6]` | -10.16% | -11.30% | 79.38% | 78.81% | 21.76% |

## KITTI-MOTS (Car + Pedestrian)
### Backbone: `Mask R-CNN R50-FPN v2`

| Method | Tot BDBR Mask AP@50 (95% CI) | P-BDBR Mask AP@50 | Tot BDBR Mask AP@50:95 | CRF32 Mask AP@50 | CRF32 Mask IoU | CRF32 Boundary IoU (2px) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Direct libx265 Anchor** | +0.00% | +0.00% | +0.00% | 70.06% | 76.01% | 28.57% |
| **Official SCOPE (arXiv '26)** | -17.09% `[-32.4, -6.5]` | -16.94% | -19.07% | 67.86% | 76.47% | 28.77% |
| **T-SCOPE Spatial-Only** | -2.47% `[-17.1, +10.7]` | -2.16% | -0.54% | 69.10% | 75.96% | 28.35% |
| **T-SCOPE IWA-Bypass (Ours)** | -1.70% `[-14.3, +7.3]` | -1.10% | -0.09% | 67.89% | 75.85% | 28.27% |
| **T-SCOPE Full (Ours)** | -2.52% `[-13.8, +6.6]` | -1.93% | -2.44% | 69.22% | 76.11% | 28.60% |

### Backbone: `YOLOv8s-seg`

| Method | Tot BDBR Mask AP@50 (95% CI) | P-BDBR Mask AP@50 | Tot BDBR Mask AP@50:95 | CRF32 Mask AP@50 | CRF32 Mask IoU | CRF32 Boundary IoU (2px) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Direct libx265 Anchor** | +0.00% | +0.00% | +0.00% | 60.41% | 75.76% | 24.95% |
| **Official SCOPE (arXiv '26)** | -19.31% `[-30.8, -9.7]` | -19.20% | -20.37% | 57.74% | 76.25% | 25.16% |
| **T-SCOPE Spatial-Only** | +0.88% `[-13.2, +12.4]` | +1.26% | -4.24% | 59.38% | 75.83% | 25.25% |
| **T-SCOPE IWA-Bypass (Ours)** | -4.49% `[-16.2, +4.9]` | -3.96% | -3.33% | 58.76% | 75.58% | 24.92% |
| **T-SCOPE Full (Ours)** | +2.74% `[-11.1, +15.1]` | +3.47% | +0.39% | 58.89% | 75.37% | 24.71% |

