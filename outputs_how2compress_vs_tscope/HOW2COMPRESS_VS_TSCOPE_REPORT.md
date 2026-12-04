# How2Compress (ACM MM '25) vs. T-SCOPE v3 — Báo cáo So sánh Định lượng

- **Anchor Parity Check (`anchor_x265`):** `{'checked': True, 'passed': True, 'max_total_bpp_diff': 0.0, 'max_frcnn_ap50_diff_pp': 0.0}`

## 1. Bảng Chính: Tương thích chuẩn `libx265` GOP=32 trên Held-Out MOT17 (1.632 khung hình, 640×384)

| Method | Paradigm | Tot BDBR FR50 (95% CI) | P-Frame BDBR FR50 | Tot BDBR FR50:95 | Tot BDBR YOLOv8s AP@50 (ZS) | Tot BDBR YOLOv8s AP@50:95 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Direct libx265 Anchor** | Standard HEVC 4:2:0 | +0.00% | +0.00% | +0.00% | -- | -- |
| **Official SCOPE (arXiv 2026)** | Image Pre-Editor | +2.11% `[-6.3, +8.5]` | +2.67% | -2.25% | -- | -- |
| **Detector-ROI addroi (Oracle)** | Codec QG Only | -8.91% `[-15.1, -3.4]` | -7.92% | -12.59% | -- | -- |
| **How2Compress-Orig (Bridge Bidir)** | ACM MM '25 (Original->GOP32) | -12.41% `[-19.5, -6.7]` | -12.88% | -9.04% | -7.01% | -3.21% |
| **How2Compress-Orig (Bridge NonNeg)** | ACM MM '25 (Original->GOP32) | -6.76% `[-11.7, -2.0]` | -7.11% | -5.33% | -6.39% | -4.03% |
| **How2Compress-Adapted (Bidir)** | ACM MM '25 (Disjoint Bidir) | +0.46% `[-10.8, +6.4]` | +0.54% | -1.96% | +1.65% | +4.73% |
| **How2Compress-Adapted (NonNeg)** | ACM MM '25 (Disjoint NonNeg) | +0.03% `[-0.2, +1.2]` | +0.04% | +0.07% | +0.23% | +0.10% |
| **T-SCOPE IWA-Bypass (Ours)** | Keyframe + P-Bypass | -11.92% `[-18.9, -6.0]` | -11.38% | -8.24% | -- | -- |
| **T-SCOPE Full (Ours)** | MC + GRU + QG P-Carry | -8.87% `[-13.4, -4.4]` | -8.40% | -10.09% | -- | -- |

## 2. Kết quả How2Compress Nguyên bản (1-frame H.264, 70/30 per-sequence split)
- **Encoder backend:** `nvenc_AppEncCudaEM`

| Sequence | How2Compress bpp | Uniform QP=30 bpp | ΔRate vs QP=30 | FRCNN AP@50 | YOLOv8s AP@50 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `MOT17-11` | 0.54389 | 0.60129 | +9.55% | 73.19 | 70.24 |
| `MOT17-13` | 0.51660 | 0.56504 | +8.57% | 69.61 | 62.65 |

## 3. Multi-Object Tracking (`ByteTrack` trên MOT17 GOP=32)

| Method | CRF27 MOTA | CRF27 HOTA | CRF27 IDSW | Tot BDBR MOTA | Tot BDBR IDF1 | Tot BDBR HOTA |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Direct libx265 Anchor** | 38.001% | 43.323% | 222 | +0.00% | +0.00% | +0.00% |
| **How2Compress-Orig (Bridge Bidir)** | 37.499% | 43.988% | 287 | +253.12% | +11.06% | +9.83% |
| **How2Compress-Adapted (Bidir)** | 37.088% | 44.675% | 235 | +328.58% | +22.47% | +13.91% |
| **How2Compress-Adapted (NonNeg)** | 37.919% | 43.318% | 220 | -1.23% | -0.47% | -0.40% |
| **T-SCOPE IWA-Bypass (Ours)** | 39.119% | 43.174% | 262 | +0.75% | -0.16% | -3.22% |
| **T-SCOPE Full (Ours)** | 38.555% | 42.332% | 283 | +15.53% | -0.71% | -2.22% |

## 4. Khác biệt Kỹ thuật giữa How2Compress Nguyên bản vs. Adapted vs. T-SCOPE
1. **Double-Softmax Cross-Entropy (upstream bug):** `src/model/hgmodel.py` gọi `F.softmax` ở `forward()` rồi truyền xác suất vào `F.cross_entropy`. Bản `Original` giữ nguyên lỗi này; bản `Adapted` sửa sang raw logits.
2. **Chống rò rỉ dữ liệu & Teacher:** Bản `Original` tách 70/30 ngay trong `MOT17-11/13` và dùng `YOLOv8` làm teacher; bản `Adapted` tách chặt `02/04/05/10` train / `09` val / `11/13` test và chỉ dùng Faster R-CNN v2 để `YOLOv8s` giữ chuẩn zero-shot.
3. **Không gian thao tác:** `How2Compress` chỉ chỉnh `ΔQP` từng frame (không bù chuyển động `6-DOF Cauchy-IRLS`, không làm mịn nền `EMA`, không `Smoothstep STE`), nên trên 31 P-frame không triệt tiêu được nhiễu cảm biến nền như `T-SCOPE`.
