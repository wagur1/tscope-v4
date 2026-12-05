# T-SCOPE v4: Pretrained Multi-Domain Temporal Semantic Pre-Editing & Halo-Guarded QG Rate Allocation for Video Coding for Machines

> **Tiếng Việt:** Tiền biên tập ngữ nghĩa thời gian hai nhánh (Dual-Stream `ResNet-18` ImageNet + Motion `FiLM`) kết hợp bù chuyển động `6-DOF Cauchy-IRLS`, `ConvGRU`, đường tắt `IWA-Bypass` và phân bổ lượng tử hóa cấp Nhóm Lượng Tử (`16×16` QG `addroi` Delta-QP) có viền bảo vệ `3×3` cho Mã hóa Video phục vụ Thị giác Máy đa miền & đa nhiệm (**100% tương thích luồng bit chuẩn `yuv420p`** trên `HEVC/libx265`, `H.264/libx264`, và zero-shot `VP9` / `SVT-AV1`).

- **Trọng số phát hành v4 (6 mô hình EMA đa miền):** [`release_ckpts_v4/`](./release_ckpts_v4/)
- **Báo cáo T-SCOPE v4 (2 Chế độ Selling-Point + 1 Bảng Ablation):** [`PAPER_SELLING_POINTS_REPORT.md`](./outputs_v4_multidomain/eval_reports/PAPER_SELLING_POINTS_REPORT.md) | **Bảng LaTeX sẵn sàng ghép bài:** [`tables_v4_paper_ready.tex`](./outputs_v4_multidomain/eval_reports/tables_v4_paper_ready.tex) | **Báo cáo đầy đủ:** [`MULTIDOMAIN_BENCHMARK_REPORT.md`](./outputs_v4_multidomain/eval_reports/MULTIDOMAIN_BENCHMARK_REPORT.md)
- **Đối chứng `How2Compress` (ACM MM '25) & Instance Segmentation (nền v3):** [`HOW2COMPRESS_VS_TSCOPE_REPORT.md`](./outputs_how2compress_vs_tscope/HOW2COMPRESS_VS_TSCOPE_REPORT.md) | [`INSTANCE_SEGMENTATION_REPORT.md`](./outputs_instance_segmentation/INSTANCE_SEGMENTATION_REPORT.md)
- **Kiểm chứng độc lập `Official SCOPE` (COCO 5.000 ảnh JPEG -> Cầu nối Video HEVC):** [`docs/scope_jpeg_verification/`](./docs/scope_jpeg_verification/) ([`PDF`](./docs/scope_jpeg_verification/BAO_CAO_KIEM_CHUNG_SCOPE_JPEG.pdf) | [`Script`](./scripts/verify_official_scope_jpeg.py))
- **Trọng số & Bản thảo v3 Preprint:** [`release_ckpts/`](./release_ckpts/) | [`docs/V3_Q1_BENCHMARK_REPORT.md`](./docs/V3_Q1_BENCHMARK_REPORT.md) | [`paper/main.pdf`](./paper/main.pdf) ([`EN`](./paper/main.tex)) | [`paper/main_vi.pdf`](./paper/main_vi.pdf) ([`VI`](./paper/main_vi.tex))
- **Kiểm thử tự động:** `70 passed, 11 subtests passed` (`python -m pytest tests -q`)

![T-SCOPE v4 Multi-Domain & Dual-Mode Pipeline](./docs/figures/fig_v4_pipeline_overview.png)

---

## 1. Hai chế độ vận hành cốt lõi (Two Selling-Point Modes)

`T-SCOPE v4` (`TemporalSCOPEv4Pretrained`, **`7,828,638` tham số**, xương sống `ResNet-18` ImageNet kèm điều biến `FiLM`) được huấn luyện trên hỗn hợp cân bằng **4 miền dữ liệu** (`MOT17`, `KITTI-MOTS`, `VisDrone2019-VID`, `DAVIS-2017`) chỉ dùng **duy nhất 1 giáo viên đóng băng** (`Faster R-CNN ResNet50-FPN v2`, `use_yolov8s = False`), cung cấp 2 chế độ vận hành rõ ràng tại thời điểm suy luận:

| Chế độ vận hành | Cơ chế thực thi | Tốc độ (RTX PRO 6000) | Độ phức tạp (`GMACs/f`) | Điểm mạnh nổi bật |
| :--- | :--- | :---: | :---: | :--- |
| **Mode 1 — `T-SCOPE Full`** (`v4_resnet18_full`) | Chạy đầy đủ bù chuyển động `6-DOF IRLS`, `Warped H/4 ConvGRU`, `Locked BG EMA` và bản đồ QG `ΔQP` trên mọi khung hình. | `134.9 FPS` (`384p`)<br>`83.9 FPS` (`480p`)<br>`37.6 FPS` (`720p`)<br>`15.1 FPS` (`1080p`) | `123.56 G` (`384p`)<br>`204.65 G` (`480p`)<br>`463.35 G` (`720p`)<br>`1050.27 G` (`1080p`) | **Nén tối đa mọi tác vụ:** `-31.83%` `MOT17`, `-42.94%` `VisDrone`, `-52.22%` `KITTI-val`, **`-62.22%` `KITTI-MOTS`**, `-30.06%` `DAVIS J&F`, `-46.58%` `VP9`. |
| **Mode 2 — `T-SCOPE IWA`** (`v4_resnet18_iwa`) | Chỉ chạy mạng nặng tại **I-frame** (`t mod 32 = 0`), còn **31 P-frame** đi qua đường tắt nhẹ `inter_refine` + tái sử dụng trọng số/QG GOP. | **`814.7 FPS`** (`384p`)<br>**`677.4 FPS`** (`480p`)<br>**`419.3 FPS`** (`720p`)<br>**`198.0 FPS`** (`1080p`) | **`4.07 G`** (`384p`)<br>**`6.75 G`** (`480p`)<br>**`15.28 G`** (`720p`)<br>**`34.63 G`** (`1080p`) | **Thời gian thực `>198 FPS` ngay cả ở Full-HD `1080p` (`-96.70%` / `30.33×` giảm GMACs)**, đồng thời vẫn vượt xa `Official SCOPE` và `How2Compress` (`-22.34%` `MOT17`, `-39.29%` `KITTI-MOTS`, `-27.43%` `VisDrone`). |

---

## 2. Kiến trúc Spatio-Temporal, Nâng cấp `v3 -> v4` & 6 Checkpoints Phát hành

![T-SCOPE Spatio-Temporal Preprocessing Module](./docs/figures/fig_preprocessing_module.png)

<details>
<summary>Pipeline gốc T-SCOPE v3 (`6,108,814` tham số, U-Net 2D + ConvGRU)</summary>

![T-SCOPE v3 Pipeline Overview](./docs/figures/fig_pipeline_overview.png)

</details>

### 2.1. Nâng cấp cốt lõi `T-SCOPE v4` so với `T-SCOPE v3`

| Hạng mục kỹ thuật | Phiên bản cũ (`T-SCOPE v3`) | Nâng cấp ở `T-SCOPE v4` |
| :--- | :--- | :--- |
| **1. Kiến trúc Encoder** | U-Net `FiLMConvBlock` một nhánh huấn luyện từ đầu (`H -> H/8`, [`models/temporal_scope.py`](./models/temporal_scope.py)). | **Dual-Stream Encoder** ([`models/temporal_scope_v4.py`](./models/temporal_scope_v4.py)): ghép nhánh ngữ nghĩa **`ResNet18` pretrained ImageNet** (`stem + layer1..3` tới `H/16`, cắt `layer4`, `freeze_bn=True`) với nhánh chi tiết chuyển động full-res `[I_t, diff_mc_t]` thu gọn kênh tại `H/8` và `H/4`. |
| **2. Tham số & Chi phí tính toán (`640×384`, GOP 32)** | `6.11M` tham số (`6,108,814`)<br>`137.78` (`full`) / `4.52` (`iwa`) GMACs/frame | **`7.83M` tham số (`7,828,638`, `+28.2%`)**<br>**`123.56` (`full`, `-10.3%`)** / **`4.07` (`iwa`, `-9.8%`)** GMACs/frame. |
| **3. Dữ liệu huấn luyện** | Chỉ 1 miền duy nhất: 4 chuỗi `MOT17` (1 lớp người đi bộ, bbox chữ nhật). | **4 miền cân bằng theo epoch** ([`vcm_datasets/multi_domain_dataset.py`](./vcm_datasets/multi_domain_dataset.py)): `VisDrone2019-VID` (30%) + `MOT17` (25%) + `KITTI`/`KITTI-MOTS` (25%) + `DAVIS-2017` (20%) — `0%` trùng chuỗi train/val/test, kết hợp bbox đa lớp và mặt nạ instance chuẩn pixel. |
| **4. Lịch huấn luyện & Precision** | Trộn Model Soup từ 3 shard `FP16` rời trên Kaggle T4 (dừng sớm Ep 6–8, mỗi shard thấy `1/15` dữ liệu). | **Huấn luyện thống nhất 1 mô hình liền mạch (`BF16` native)** trên `L4`/`A100` ([`scripts/train_multidomain_colab.py`](./scripts/train_multidomain_colab.py)): `16` epoch (`6` proxy + `10` `real_ste`, `12,800` clips = `51,200` frames), differential LR (`backbone × 0.2`), đóng băng backbone Ep 1, `single_thread_ste=True`, chọn `best_ema.pt` theo val Stage 2. |
| **5. Codec & Đánh giá thống nhất** | Hỗ trợ `libx265` (`family_id=0`) và `libx264` (`family_id=1`). | Mở rộng hỗ trợ đánh giá chéo **`libvpx-vp9` (`family_id=2`)** và **`libsvtav1` (`family_id=3`)** trong [`video_codecs/hybrid_x265_ste.py`](./video_codecs/hybrid_x265_ste.py); bổ sung bộ đánh giá thống nhất đa miền / đa tác vụ / đa codec / đa phân giải [`scripts/eval_multidomain_suite.py`](./scripts/eval_multidomain_suite.py) và [`models/model_factory.py`](./models/model_factory.py). |

### 2.2. Chi tiết các mô-đun kỹ thuật
1. **Ép chuẩn Bitstream 4:2:0 & Cấu trúc GOP=32 (`video_codecs/hybrid_x265_ste.py`):**
   - Toàn bộ phép nén thực thi `-pix_fmt yuv420p` chuẩn công nghiệp với `EVAL_GOP_LEN = 32`, `CRF ∈ {27, 32, 37, 42}`, đo đếm byte chính xác từng khung theo PTS qua `ffprobe`.
   - Hỗ trợ đầy đủ cả **Low-Delay P (`bframes = 0`)** và **Random Access (`IBBP`, `bframes = 4`)** trên `libx265`, `libx264`, cùng kiểm thử zero-shot trên `libvpx-vp9` và `libsvtav1`.
2. **Xương sống đa miền ImageNet `ResNet-18` FiLM (`models/temporal_scope_v4.py`):**
   - Kết hợp `SeverityConditioner` (`f ∈ {0: x265, 1: x264}` + khai triển 6 chiều mức nén `CRF`) sinh vector điều biến FiLM tại từng tầng feature.
   - Dữ liệu huấn luyện cân bằng 4 miền qua `BalancedMultiDomainVideoDataset`: `MOT17` (`train`), `KITTI` (`train`), `VisDrone2019-VID` (`train`), `DAVIS-2017` (`train`) — tách tuyệt đối các chuỗi/tập kiểm thử (`disjoint split`).
3. **Nhánh thời gian `6-DOF Cauchy-IRLS` + `Warped H/4 ConvGRU` + `Locked BG EMA`:**
   - Ước lượng chuyển động toàn cục affine 6 bậc tự do hai tầng `H/8 -> H/4` ở độ chính xác `FP32` (`δ = 0.04`), tích hợp **khóa tĩnh `< 0.75 px`** và **khử nhiễu hạt cảm biến mềm** (`τ_core = 0.012`).
   - Làm mịn vùng nền tĩnh qua `Locked BG EMA` giúp bộ mã hóa liên khung chuyển phần lớn macroblock/CTU nền sang chế độ `SKIP`/`MERGE`.
4. **Phân bổ QG `40×24` có viền bảo vệ `3×3` (`compute_ctu_qp_offsets`):**
   - Mặt nạ tiền cảnh hiệu dụng `A_eff` (dùng `Smoothstep STE`) đi qua bộ lọc cực đại `3×3` Halo Guard trước khi tổng hợp xuống lưới Quantization Group `16×16 px`: `A_QG = 0.50 * AvgPool_16(A_guard) + 0.50 * MaxPool_16(A_guard)`.
   - Mọi ô chứa biên đối tượng (`A_QG >= 0.38`) bị khóa cứng `ΔQP_fg = 0.0`, chỉ vùng nền nhận độ lệch không âm **`ΔQP ∈ [0.0, +7.14]`** (`addroi` qua `-filter_script` tự động).
5. **Huấn luyện Hybrid Real-Codec STE một giáo viên duy nhất & Kiểm định chặt:**
   - Forward qua `ffmpeg` (`libx265`/`libx264` thật); Backward qua proxy khả vi `8×8 DCT + 16×16 MC` ổn định số học `FP32` (đã sửa triệt để lỗi cast `BFloat16` trong STE).
   - **Single-Teacher Strictly Enforced:** Lúc huấn luyện chỉ dùng **duy nhất `Faster R-CNN R50-FPN v2`** đóng băng (`use_yolov8s = False`), giữ nguyên tính **Zero-Shot** cho `YOLOv8s`, `RT-DETR-l`, `RetinaNet`, `FCOS`, `Mask R-CNN`, `YOLOv8s-seg` và `ByteTrack`.

### 2.3. Danh sách 6 Checkpoint đã phát hành (`release_ckpts_v4/`)

Tất cả 6 mô hình đều được huấn luyện trọn `16` epoch (`800` clips/epoch, `6` epoch `proxy` + `10` epoch `real_ste`, `0` lần fallback FP32) trên cùng bộ dữ liệu 4 miền và lưu trọng số `best_ema.pt` tại Stage 2:

| File Checkpoint | Kiến trúc (`arch`) | Biến thể (`variant`) | Tham số | Kích thước | Stage-2 `best_val` | GPU & Thời gian |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| [`v4_resnet18_full_tscope.pt`](./release_ckpts_v4/v4_resnet18_full_tscope.pt) | `v4_resnet18` | `full_tscope` | `7.83M` | `29.98 MB` | `4.3765` | `L4` (`126.5m`) |
| [`v4_resnet18_iwa_gop_qp_reuse.pt`](./release_ckpts_v4/v4_resnet18_iwa_gop_qp_reuse.pt) | `v4_resnet18` | `iwa_gop_qp_reuse` | `7.83M` | `29.98 MB` | `4.5941` | `A100` (`67.3m`) |
| [`v4_resnet18_wo_ctu_delta_qp.pt`](./release_ckpts_v4/v4_resnet18_wo_ctu_delta_qp.pt) | `v4_resnet18` | `wo_ctu_delta_qp` | `7.83M` | `29.98 MB` | `4.3075` | `A100` (`68.3m`) |
| [`v4_resnet18_spatial_only_scope.pt`](./release_ckpts_v4/v4_resnet18_spatial_only_scope.pt) | `v4_resnet18` | `spatial_only_scope` | `7.83M` | `29.98 MB` | `4.1480` | `A100` (`67.9m`) |
| [`v3_unet_multidomain_full_tscope.pt`](./release_ckpts_v4/v3_unet_multidomain_full_tscope.pt) | `v3_unet` | `full_tscope` | `6.11M` | `23.35 MB` | `5.0122` | `L4` (`139.3m`) |
| [`v3_unet_multidomain_iwa_gop_qp_reuse.pt`](./release_ckpts_v4/v3_unet_multidomain_iwa_gop_qp_reuse.pt) | `v3_unet` | `iwa_gop_qp_reuse` | `6.11M` | `23.35 MB` | `5.1722` | `A100` (`67.5m`) |

> Trên cùng dữ liệu 4 miền và cùng lịch train, chỉ riêng nâng cấp encoder từ `v3_unet` sang `v4_resnet18` đã hạ loss thẩm định Stage 2 từ `5.0122` xuống `4.3765` (và `5.1722` xuống `4.5941` ở chế độ `IWA`), đồng thời giảm `~10%` GMACs/frame.

---

## 3. Bảng kết quả tổng hợp & So sánh chuẩn Bài báo (T-SCOPE v4)

> **Quy ước BD-BR (PCHIP JCTVC-E137):** Giá trị **âm (`-X%`)** là **tiết kiệm bitrate** tại cùng chất lượng tác vụ thị giác máy (số càng âm càng tốt). Toàn bộ số liệu bên dưới trích trực tiếp từ [`PAPER_SELLING_POINTS_REPORT.md`](./outputs_v4_multidomain/eval_reports/PAPER_SELLING_POINTS_REPORT.md) và [`tables_v4_paper_ready.tex`](./outputs_v4_multidomain/eval_reports/tables_v4_paper_ready.tex).

![T-SCOPE v4 Multi-Domain BD-BR & Multi-Resolution Throughput](./docs/figures/fig_v4_multidomain_comparison.png)

### 3.1. Bảng I — Đa miền Detection & ByteTrack MOT (`libx265 LDP, GOP=32`)

So sánh 2 chế độ bán điểm của **T-SCOPE v4** với `Direct libx265 Anchor`, `Official SCOPE` (`miccunifi/SCOPE`) và `How2Compress` (`ACM MM '25`, cả bản gốc bridge 70/30 lẫn bản adapted chống rò rỉ dữ liệu):

| Method | MOT17 FR50 *(51c)* | MOT17 YO50 *(51c)* | MOT20 FR50 *(30c)* | MOT20 YO50 *(30c)* | MOT20 HOTA | VisDrone FR50 *(40c)* | VisDrone YO50 *(40c)* | VisDrone HOTA | KITTI FR50 *(20c)* | KITTI YO50 *(20c)* | KITTI HOTA | DETRAC FR50 *(40c)* | DETRAC HOTA |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Direct libx265 Anchor` | +0.00% | +0.00% | +0.00% | +0.00% | +0.00% | +0.00% | +0.00% | +0.00% | +0.00% | +0.00% | +0.00% | +0.00% | +0.00% |
| `Official SCOPE` *(arXiv '26)* | +2.11% | -3.43% | -2.57% | +7.24% | +9.31% | -5.30% | +5.55% | -6.00% | -27.70% | -3.80% | -14.01% | -4.81% | -0.89% |
| `How2Compress-Adapted` *(Disjoint)* | +0.46% | +1.65% | -- | -- | -- | -- | -- | -- | -- | -- | -- | -- | -- |
| `How2Compress-Orig` *(70/30 Bridge)* | -12.41% | -7.01% | -- | -- | -- | -- | -- | -- | -- | -- | -- | -- | -- |
| **`T-SCOPE IWA` *(Ours, >198 FPS)*** | -22.34% | -24.99% | -18.71% | -16.49% | -11.61% | -27.43% | -34.72% | -35.30% | -16.61% | -17.98% | -35.91% | -8.12% | **-36.87%** |
| **`T-SCOPE Full` *(Ours, Max Comp.)*** | **-31.83%** | **-34.94%** | **-24.56%** | **-19.58%** | **-19.97%** | **-42.94%** | **-44.07%** | **-40.95%** | **-52.22%** | **-49.87%** | **-61.74%** | **-27.07%** | -34.20% |

*Ghi chú: Số liệu `MOT17` của T-SCOPE (`gate_eval`) và `How2Compress` đo trên đủ 51 clip held-out (`1,632` frames); `Official SCOPE YO50` trên `MOT17` từ lượt đo 20 clip đa detector.*

### 3.2. Bảng II — Tổng quát hóa Zero-Shot qua 5 kiến trúc Detector khác họ (`x265_ldp`)

`YOLOv8s`, `RT-DETR-l`, `RetinaNet R50-FPN v2` và `FCOS R50-FPN` hoàn toàn bị ẩn trong quá trình huấn luyện:

| Method | M17 FRCNN | M17 YOLOv8s | M17 RT-DETR | M17 RetinaNet | M17 FCOS | M20 FRCNN | M20 YOLOv8s | M20 RT-DETR | M20 RetinaNet | M20 FCOS |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Direct libx265 Anchor` | +0.00% | +0.00% | +0.00% | +0.00% | +0.00% | +0.00% | +0.00% | +0.00% | +0.00% | +0.00% |
| `Official SCOPE` *(arXiv '26)* | -1.01% | -3.43% | -7.21% | +0.76% | -3.15% | -2.57% | +7.24% | +1.11% | -3.44% | -2.73% |
| **`T-SCOPE IWA` *(Ours, >198 FPS)*** | -21.44% | -27.91% | -15.50% | -14.90% | -19.82% | -18.71% | -16.49% | -18.81% | -13.31% | -17.84% |
| **`T-SCOPE Full` *(Ours, Max Comp.)*** | **-30.54%** | **-44.04%** | **-36.39%** | **-24.08%** | **-31.77%** | **-24.56%** | **-19.58%** | **-24.50%** | **-20.52%** | **-23.77%** |

*(Kết quả đo trên `MOT17` 20 clip và `MOT20` 30 clip đông người.)*

### 3.3. Bảng III — Phân đoạn Thực thể Nhãn Thật (`Real-GT Instance Segmentation`, `x265_ldp`)

Đánh giá zero-shot bằng `Mask R-CNN R50-FPN v2` và `YOLOv8s-seg` trên 3 tập nhãn pixel/RLE thật (`KITTI-MOTS-val` 90 clip, `DAVIS-2017-val` 49 clip $\mathcal{J}\&\mathcal{F}$, `MOTS20-11` 28 clip):

| Method | KITTI-MOTS MR50 *(95% CI)* | KITTI-MOTS YO50 | DAVIS MR J&F | DAVIS YO J&F | MOTS20-11 MR50 | MOTS20-11 MR50:95 | MOTS20-11 YO50 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Direct libx265 Anchor` | +0.00% | +0.00% | +0.00% | +0.00% | +0.00% | +0.00% | +0.00% |
| `Official SCOPE` *(arXiv '26)* | -20.50% `[-24.5, -16.2]` | -17.92% | -6.73% | -1.84% | +0.36% | -1.99% | +6.81% |
| **`T-SCOPE IWA` *(Ours, >198 FPS)*** | -39.29% `[-43.8, -33.5]` | -33.33% | -13.07% | -11.63% | +3.96% | -9.38% | -2.38% |
| **`T-SCOPE Full` *(Ours, Max Comp.)*** | **-62.22%** `[-65.7, -58.3]` | **-60.66%** | **-30.06%** | **-28.27%** | **-19.10%** | **-21.14%** | **-28.38%** |

> *Trên chuỗi camera cầm tay rung lắc mạnh (`MOTS20-11`), `T-SCOPE IWA` vẫn vượt `Official SCOPE` ở ngưỡng khắt khe `AP@[.5:.95]` (`-9.38%` vs. `-1.99%` Mask R-CNN; `-11.90%` vs. `+1.42%` YOLOv8s-seg), trong khi `T-SCOPE Full` kích hoạt đầy đủ MC + ConvGRU đạt **`-19.10%` MR50 / `-28.38%` YO50**.*

### 3.4. Bảng IV — Tổng quát hóa Đa Codec (`HEVC x265`, `H.264 x264`, Zero-Shot `VP9` & `SVT-AV1`)

| Method | KM-x265 MR50 *(90c)* | KM-x265 YO50 | KM-x264 MR50 *(30c)* | KM-x264 YO50 | M17-x265 FR50 *(51c)* | M17-x265 YO50 | M17-VP9 FR50 *(25c)* | M17-VP9 YO50 | M17-AV1 FR50 *(12c)* | M17-AV1 YO50 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Direct Standard Anchor` | +0.00% | +0.00% | +0.00% | +0.00% | +0.00% | +0.00% | +0.00% | +0.00% | +0.00% | +0.00% |
| **`T-SCOPE IWA` *(Ours, >198 FPS)*** | -39.29% | -33.33% | -35.52% | -32.84% | -22.34% | -24.99% | -19.09% | -16.22% | **-53.18%** | -31.28% |
| **`T-SCOPE Full` *(Ours, Max Comp.)*** | **-62.22%** | **-60.66%** | **-51.60%** | **-49.58%** | **-31.83%** | **-34.94%** | **-46.58%** | **-48.28%** | -37.82% | **-37.82%** |

### 3.5. Bảng V — Hiệu năng Đa phân giải (`384p -> 1080p` trên NVIDIA RTX PRO 6000 Blackwell)

| Resolution | Full (`ms/f`) | Full (`FPS`) | Full (`GMACs/f`) | IWA (`ms/f`) | **IWA (`FPS`)** | **IWA (`GMACs/f`)** | Speedup | GMACs Red. |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `384p` (`640×384`) | 7.41 | 134.91 | 123.56 | **1.23** | **814.72** | **4.07** | **6.04×** | **30.33×** |
| `480p` (`848×480`) | 11.92 | 83.89 | 204.65 | **1.48** | **677.37** | **6.75** | **8.08×** | **30.33×** |
| `720p` (`1280×720`) | 26.57 | 37.64 | 463.35 | **2.38** | **419.25** | **15.28** | **11.14×** | **30.33×** |
| `1080p` (`1920×1088`) | 66.23 | 15.10 | 1050.27 | **5.05** | **198.04** | **34.63** | **13.12×** | **30.33×** |

### 3.6. Bảng VI — Bảng Ablation Gộp (So sánh Kiến trúc, Dữ liệu & Từng Thành phần)

Gom gọn toàn bộ 8 biến thể huấn luyện (`v3_mot17`, `v3_unet_multidomain`, `v4_resnet18_spatial_only`, `v4_resnet18_wo_ctu`, `T-SCOPE IWA`, `T-SCOPE Full`) trên 12 cột chuẩn `x265_ldp`:

| Variant | M17 FR50 | M17 YO50 | M20 FR50 | M20 YO50 | VD FR50 | VD YO50 | KITTI FR50 | KITTI HOTA | KM MR50 | KM YO50 | DAVIS J&F | MOTS20 MR50 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `v3_mot17_full` *(U-Net, MOT17-only)* | -17.69% | -24.44% | -12.60% | -11.44% | +0.42% | -7.59% | -10.61% | -11.84% | -5.52% | -3.88% | -8.79% | -8.37% |
| `v3_mot17_iwa` *(U-Net IWA, MOT17-only)* | -8.29% | -26.02% | -9.19% | -7.13% | +14.22% | +7.25% | -13.40% | -9.31% | -5.08% | -2.84% | -2.91% | -11.49% |
| `v3_unet_md_full` *(U-Net, Multi-Domain)* | -5.92% | -14.63% | -14.22% | -11.61% | -14.44% | -19.07% | -37.50% | -53.54% | -52.85% | -52.43% | -19.64% | -17.10% |
| `v3_unet_md_iwa` *(U-Net IWA, Multi-Domain)* | -10.51% | -7.85% | -6.00% | -6.48% | +5.56% | +2.24% | -23.05% | -24.09% | -35.70% | -31.54% | -5.55% | -14.29% |
| `v4_resnet18_spatial_only` *(w/o MC+GRU)* | -21.95% | -41.36% | -24.00% | -18.81% | -38.08% | -34.13% | -37.80% | -42.88% | -43.64% | -42.17% | -22.97% | -2.37% |
| `v4_resnet18_wo_ctu` *(w/o CTU ΔQP STE)* | -19.89% | -27.17% | -23.97% | **-20.29%** | -39.01% | -34.28% | -44.44% | -47.82% | -50.73% | -46.78% | -23.76% | -4.47% |
| **`T-SCOPE IWA` *(v4, >198 FPS)*** | -21.44% | -27.91% | -18.71% | -16.49% | -27.43% | -34.72% | -16.61% | -35.91% | -39.29% | -33.33% | -13.07% | +3.96% |
| **`T-SCOPE Full` *(v4, Complete)*** | **-30.54%** | **-44.04%** | **-24.56%** | -19.58% | **-42.94%** | **-44.07%** | **-52.22%** | **-61.74%** | **-62.22%** | **-60.66%** | **-30.06%** | **-19.10%** |

---

## 4. Định vị công trình trong Văn liệu VCM & Phân tích chẩn đoán

| # | Công trình tiêu biểu | Cơ chế chính | Điểm nghẽn mà T-SCOPE giải quyết |
| :--- | :--- | :--- | :--- |
| **1** | **Zhao et al.** *(DCC 2024, `arXiv:2512.15331`)* | Tiền xử lý 2 nhánh (2D + 3D Conv) chỉ học qua Virtual Codec với MSE toàn khung. | MSE toàn khung ép giữ nhiễu nền; không khớp phân phối lượng tử `aq-mode=2` + `yuv420p` thật. |
| **2** | **Official SCOPE** *(Dani et al., 2026 — `miccunifi/SCOPE`)* | FiLM U-Net hai nhánh cho ảnh tĩnh JPEG, làm mờ nền qua mặt nạ `A`. | Không có bù chuyển động hay QG `addroi` -> flicker liên khung phá `SKIP` trên GOP 32 (`+18.53pp` suy giảm từ COCO JPEG sang MOT17 HEVC). |
| **3** | **How2Compress** *(ACM MM 2025 — `wyhallenwu/how2compress`)* | MobileViTV2 dự đoán `ΔQP` 1-frame cho codec H.264/HEVC. | Thiếu tiền xử lý không-thời gian & `6-DOF` MC -> trên tập chuẩn tách chuỗi `MOT17 GOP=32` chỉ đạt `+0.46%` BD-BR (so với `-31.83%` của T-SCOPE Full). |
| **4** | **TSW-Pre** *(Yang et al., IEEE TCSVT 2024)* | Điều biến ngữ nghĩa SFT gắn kèm detector ở đầu phát. | Đòi hỏi chạy detector nặng ở phía bộ mã hóa; T-SCOPE miễn detector khi suy luận. |
| **5** | **Lu et al.** *(IEEE TCSVT 2024)* | Hybrid Forward-BPG / Backward-Proxy với QAL cho ảnh Intra. | Chưa giải quyết chuỗi P/B-frame chuyển động camera hay đường tắt tốc độ cao `IWA`. |
| **6** | **WA-RDO / IWA-RDO** *(Fernández-Menduiña et al., ICASSP 2026)* | Tái sử dụng trọng số I-frame cho GOP trong mã hóa đặc trưng. | T-SCOPE đưa ánh xạ `ΔQP >= 0` có viền bảo vệ `3×3` xuống lưới QG `16×16` chuẩn `x265`/`x264` đạt `198–815 FPS`. |

### Kiểm chứng độc lập `Official SCOPE` từ JPEG (`COCO 5k`) sang Video `HEVC` (`+18.53pp` Bridge)

![Official SCOPE 4-Step Regime Bridge](./docs/scope_jpeg_verification/fig_scope_4step_bridge.png)

### Trực quan hóa Định tính (`MOT17-11` & `MOT17-13`, `CRF = 37`)

![Qualitative Results](./docs/figures/fig_qualitative_v3.png)

---

## 5. Cấu trúc thư mục & Tái lập thực nghiệm

```text
├── README.md
├── paper/                              # Bản thảo bài báo IEEEtran (English & Tiếng Việt)
├── docs/
│   ├── V3_Q1_BENCHMARK_REPORT.md       # Báo cáo chi tiết T-SCOPE v3 gốc
│   ├── scope_jpeg_verification/        # Báo cáo & hình kiểm chứng Official SCOPE (COCO JPEG -> MOT17 HEVC)
│   └── figures/                        # Kịch bản & hình vẽ kiến trúc v3/v4, đa miền, BDBR, định tính
├── models/
│   ├── temporal_scope.py               # TemporalSCOPE v3 (6.11M params), 6-DOF IRLS, ConvGRU, IWA-Bypass, Halo QG
│   ├── temporal_scope_v4.py            # TemporalSCOPEv4Pretrained (ResNet-18 ImageNet, 7.83M params)
│   ├── model_factory.py                # Bộ nạp & xây dựng đồng nhất v3_unet / v4_resnet18 theo schema_version
│   └── frozen_detector_fpn.py          # Faster R-CNN R50-FPN teacher & 5-detector zero-shot evaluator
├── video_codecs/
│   └── hybrid_x265_ste.py              # Hybrid HEVC/AVC/VP9/AV1 (yuv420p, LDP/RA GOP=32) + Proxy STE
├── losses/
│   └── vcm_temporal_loss.py            # Hàm mất mát VCM Single-Teacher ổn định FP32/AMP
├── vcm_datasets/
│   ├── vcm_video_datasets.py           # Bộ nạp MOT17, MOT20, KITTI/KITTI-MOTS, VisDrone, DAVIS, UA-DETRAC
│   └── multi_domain_dataset.py         # BalancedMultiDomainVideoDataset cân bằng 4 miền khi train
├── release_ckpts_v4/                   # 6 checkpoint EMA v4/v3 đa miền (16 epoch)
├── release_ckpts/                      # 5 Uniform Model Soups T-SCOPE v3 phát hành kèm SHA-256
├── outputs_v4_multidomain/
│   ├── eval_reports/                   # 12 JSON Phase 4 + PAPER_SELLING_POINTS_REPORT.md + tables_v4_paper_ready.tex
│   ├── gate_eval/ & gate_pre/          # Kiểm định full 51-clip MOT17 & 90-clip KITTI-MOTS gate checks
│   └── ckpts_v4_* & ckpts_v3_unet_*/   # train_metrics.json (log loss từng epoch)
├── outputs_how2compress_vs_tscope/     # Báo cáo & JSON đối chứng How2Compress (Original vs Adapted vs T-SCOPE)
├── outputs_instance_segmentation/      # Báo cáo đối chứng Instance Segmentation cho v3 soups
├── outputs_kaggle_pool/                # Kết quả T-SCOPE v3 gốc (12 shards + 10k bootstrap CI)
├── notebooks/                          # Colab notebook đối chứng How2Compress vs T-SCOPE
├── scripts/                            # Train Colab, Eval đa miền/đa nhiệm/đa codec, vẽ hình & tổng hợp LaTeX
└── tests/                              # 70 bài kiểm thử đơn vị (11 subtests) bảo vệ hợp đồng toán học & dữ liệu
```

### 5.1. Nạp thống nhất mô hình v4 / v3 trong Python

```python
import torch
from pathlib import Path
from models.model_factory import load_tscope_checkpoint

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model, meta = load_tscope_checkpoint(
    Path("release_ckpts_v4/v4_resnet18_full_tscope.pt"),
    device=device,
)
# video: [B, T, 3, H, W] trong [0, 1]; family_id: 0=libx265, 1=libx264; severity in [0, 1]
out = model(
    video,
    family_id=torch.zeros(video.shape[0], dtype=torch.long, device=device),
    severity=torch.full((video.shape[0],), 0.4, device=device),
    reuse_iframe_qp=meta["reuse_iframe_qp"],
    disable_temporal=meta["disable_temporal"],
)
# out["i_edit"]: khung hình đã tiền biên tập | out["ctu_qp_offsets"]: bản đồ Delta-QP 16x16
```

### 5.2. Lệnh kiểm tra & tái lập nhanh

```powershell
# 1. Chạy toàn bộ 70 bài kiểm thử đơn vị + tích hợp
python -m pytest tests -q

# 2. Tổng hợp lại 6 bảng Selling-Point + Ablation từ JSON đã lưu
python scripts/eval_multidomain_suite.py --out_dir outputs_v4_multidomain/eval_reports --aggregate_dir outputs_v4_multidomain/eval_reports

# 3. Tái tạo hai hình vẽ v4 (Pipeline + Biểu đồ tổng hợp 8 benchmark & FPS)
python docs/figures/gen_fig_v4_pipeline.py
python scripts/gen_fig_v4_multidomain_summary.py

# 4. Huấn luyện đa miền (v4_resnet18 hoặc v3_unet)
python scripts/train_multidomain_colab.py --arch v4_resnet18 --variant full_tscope --mot17_root /path/to/mot17 --kitti_root /path/to/kitti --kitti_mots_root /path/to/instances_txt --visdrone_root /path/to/visdrone --davis_root /path/to/davis --out_dir outputs_v4_multidomain/ckpts_v4_pretrained_full_tscope --epochs 16 --clips_per_epoch 800 --ste_start_epoch 7 --enable_x265_ste

# 5. Chạy đánh giá đa miền / đa tác vụ trên checkpoint v4_resnet18_full & v4_resnet18_iwa
python scripts/eval_multidomain_suite.py --datasets mot17 mot20 kitti_mots davis --codecs x265_ldp --tasks det mot instseg --out_dir outputs_v4_multidomain/eval_reports
```

---

<details>
<summary>Lưu trữ kết quả T-SCOPE v3 gốc (MOT17-only Model Soups & Tesla T4)</summary>

<!-- BEGIN_V3_BENCHMARKS -->
## 6. Verified T-SCOPE v3 Q1 Benchmark Summary (Auto-Synced via `scripts/sync_paper_tables.py`)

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

- **Cross-Codec & Random Access:** `libx264` (`family_id=1`) FRCNN AP@50 BDBR = -15.57% | HEVC Random Access (`IBBP`, `bframes=4`) FRCNN AP@50 BDBR = -14.49%.
- **ByteTrack Multi-Object Tracking BDBR:** `MOTA` = +15.53%, `IDF1` = -0.71%, `HOTA` = -2.22%.
<!-- END_V3_BENCHMARKS -->

</details>
