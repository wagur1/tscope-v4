# T-SCOPE v4: Pretrained Multi-Domain Temporal Semantic Pre-Editing & Halo-Guarded QG Rate Allocation for Video Coding for Machines

> **Tiếng Việt:** Tiền biên tập ngữ nghĩa thời gian hai nhánh (Dual-Stream `ResNet18` ImageNet + Motion `FiLM`) kết hợp bù chuyển động `6-DOF Cauchy-IRLS`, `ConvGRU`, đường tắt `IWA-Bypass` và phân bổ lượng tử hóa cấp Nhóm Lượng Tử (`16×16` QG `addroi` Delta-QP) có viền bảo vệ cho Mã hóa Video phục vụ Thị giác Máy — tương thích 100% luồng bit chuẩn `yuv420p` (`libx265` / `libx264` / `VP9` / `SVT-AV1`).

- **Trọng số phát hành v4 (6 mô hình EMA đa miền):** [`release_ckpts_v4/`](./release_ckpts_v4/)
- **Trọng số phát hành v3 (5 Uniform Model Soups trên `MOT17`):** [`release_ckpts/`](./release_ckpts/)
- **Kết quả Gate Evaluation v4 vs. v3 (JSON):** [`outputs_v4_multidomain/gate_eval/`](./outputs_v4_multidomain/gate_eval/) & [`outputs_v4_multidomain/gate_pre/`](./outputs_v4_multidomain/gate_pre/)
- **Báo cáo đối chứng bổ sung (nền v3):** [`outputs_instance_segmentation/INSTANCE_SEGMENTATION_REPORT.md`](./outputs_instance_segmentation/INSTANCE_SEGMENTATION_REPORT.md) | [`outputs_how2compress_vs_tscope/HOW2COMPRESS_VS_TSCOPE_REPORT.md`](./outputs_how2compress_vs_tscope/HOW2COMPRESS_VS_TSCOPE_REPORT.md) | [`docs/V3_Q1_BENCHMARK_REPORT.md`](./docs/V3_Q1_BENCHMARK_REPORT.md) | [`docs/scope_jpeg_verification/`](./docs/scope_jpeg_verification/)
- **Bản thảo bài báo v3 Preprint:** [`paper/main.pdf`](./paper/main.pdf) ([English LaTeX](./paper/main.tex)) | [`paper/main_vi.pdf`](./paper/main_vi.pdf) ([Tiếng Việt LaTeX](./paper/main_vi.tex))

![T-SCOPE Pipeline Overview](./docs/figures/fig_pipeline_overview.png)

---

## 1. Những nâng cấp cốt lõi ở T-SCOPE v4 so với v3

`T-SCOPE v4` giữ nguyên hoàn toàn bộ khung thời gian–lượng tử hóa đã kiểm chứng của `v3`, đồng thời giải quyết ba nút thắt lớn về tổng quát hóa đa lớp/đa cảnh của `v3` (vốn chỉ huấn luyện trên một miền `MOT17` với nhãn bbox người đi bộ):

| Hạng mục kỹ thuật | Phiên bản cũ (`T-SCOPE v3`) | Nâng cấp ở `T-SCOPE v4` |
| :--- | :--- | :--- |
| **1. Kiến trúc Encoder** | U-Net `FiLMConvBlock` một nhánh huấn luyện từ đầu (`H -> H/8`, [`models/temporal_scope.py`](./models/temporal_scope.py)). | **Dual-Stream Encoder** ([`models/temporal_scope_v4.py`](./models/temporal_scope_v4.py)): ghép nhánh ngữ nghĩa **`ResNet18` pretrained ImageNet** (`stem + layer1..3` tới `H/16`, cắt `layer4`, `freeze_bn=True`) với nhánh chi tiết chuyển động full-res `[I_t, diff_mc_t]` thu gọn kênh tại `H/8` và `H/4`. |
| **2. Tham số & Chi phí tính toán (`640×384`, GOP 32)** | `6.11M` tham số (`6,108,814`)<br>`137.78` (`full`) / `4.52` (`iwa`) GMACs/frame | **`7.83M` tham số (`7,828,638`, `+28.2%`)**<br>**`123.56` (`full`, `-10.3%`)** / **`4.07` (`iwa`, `-9.8%`)** GMACs/frame. |
| **3. Dữ liệu huấn luyện** | Chỉ 1 miền duy nhất: 4 chuỗi `MOT17` (1 lớp người đi bộ, bbox chữ nhật). | **4 miền cân bằng theo epoch** ([`vcm_datasets/multi_domain_dataset.py`](./vcm_datasets/multi_domain_dataset.py)): `VisDrone2019-VID` (30%) + `MOT17` (25%) + `KITTI`/`KITTI-MOTS` (25%) + `DAVIS-2017` (20%) — `0%` trùng chuỗi train/val/test, kết hợp bbox đa lớp và mặt nạ instance chuẩn pixel. |
| **4. Lịch huấn luyện & Precision** | Trộn Model Soup từ 3 shard `FP16` rời trên Kaggle T4 (dừng sớm Ep 6–8, mỗi shard thấy `1/15` dữ liệu). | **Huấn luyện thống nhất 1 mô hình liền mạch (`BF16` native)** trên `L4`/`A100` ([`scripts/train_multidomain_colab.py`](./scripts/train_multidomain_colab.py)): `16` epoch (`6` proxy + `10` `real_ste`, `12,800` clips = `51,200` frames), differential LR (`backbone × 0.2`), đóng băng backbone Ep 1, `single_thread_ste=True`, chọn `best_ema.pt` theo val Stage 2. |
| **5. Codec & Đánh giá thống nhất** | Hỗ trợ `libx265` (`family_id=0`) và `libx264` (`family_id=1`). | Mở rộng hỗ trợ đánh giá chéo **`libvpx-vp9` (`family_id=2`)** và **`libsvtav1` (`family_id=3`)** trong [`video_codecs/hybrid_x265_ste.py`](./video_codecs/hybrid_x265_ste.py); bổ sung bộ đánh giá thống nhất đa miền / đa tác vụ / đa codec / đa phân giải [`scripts/eval_multidomain_suite.py`](./scripts/eval_multidomain_suite.py) và [`models/model_factory.py`](./models/model_factory.py). |

### Thành phần giữ nguyên để đối chứng công bằng với `v3`

- **Single Frozen Teacher:** Chỉ giám sát bằng duy nhất 1 giáo viên đóng băng (`Faster R-CNN ResNet50-FPN v2`, `use_yolov8s = False`); toàn bộ `YOLOv8s`, `RetinaNet`, `FCOS`, `RT-DETR`, `Mask R-CNN`, `YOLOv8s-seg` hoàn toàn ẩn lúc train.
- **Hàm mất mát & Cơ chế lõi T-SCOPE:** Giữ nguyên `VCMTemporalPreEditLoss`, bù chuyển động toàn cục `6-DOF Cauchy-IRLS` + khóa tĩnh `< 0.75 px`, `H/4` `TemporalConvGRUCell`, khóa nền EMA, nhánh nhẹ `IWA-Bypass` (`inter_refine` tại `H/2`), và bộ điều khiển QG `16×16` có viền bảo vệ `3×3` (`+0.14` qoffset cap, P-frame monotonic carry).

---

## 2. Danh sách 6 Checkpoint đã phát hành (`release_ckpts_v4/`)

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

## 3. Kết quả đánh giá hiện có (`libx265 LDP`, `640×384`, `yuv420p`, `GOP=32`, `CRF ∈ {27, 32, 37, 42}`)

Toàn bộ kết quả Gate Evaluation dưới đây đo BDBR (`PchipInterpolator`) so với **`anchor_x265`** trên các tập held-out **0% trùng chuỗi** với tập train. Các bộ downstream ngoài `Faster R-CNN` (`YOLOv8s`, `Mask R-CNN R50-FPN v2`, `YOLOv8s-seg`) đều chạy **100% zero-shot**.

### 3.1. Tổng hợp BD-Rate trên 4 miền & 3 tác vụ (Detection, MOT ByteTrack, Instance Segmentation)

| Miền & Tập đánh giá | Tác vụ & Thước đo | `v3_mot17_full` (cũ) | `v4_resnet18_iwa` (`4.07 GMAC/f`) | `v4_resnet18_full` (`123.6 GMAC/f`) | File JSON |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **MOT17-test**<br>*(51 clips, Pedestrian Det)* | `FRCNN AP@50` (95% CI)<br>`FRCNN AP@50:95`<br>`YOLOv8s AP@50` (ZS) | `-13.22%` `[-18.69, -9.94]`<br>`-12.85%`<br>`-24.67%` | `-22.34%` `[-29.33, -18.65]`<br>`-21.71%`<br>`-24.99%` | **`-31.83%`** `[-36.63, -27.81]`<br>**`-33.07%`**<br>**`-34.94%`** | [`eval_mot17_x265_ldp.json`](./outputs_v4_multidomain/gate_eval/eval_mot17_x265_ldp.json) |
| **KITTI-MOTS-val**<br>*(90 clips, Car + Ped InstSeg)* | `Mask R-CNN Mask AP@50`<br>`Mask R-CNN AP@50:95`<br>`Mask R-CNN Car / Ped AP@50`<br>`YOLOv8s-seg AP@50` (ZS) | `-6.58%`<br>`-7.07%`<br>`-0.10%` / `-10.21%`<br>`-3.04%` | `-41.62%`<br>`-37.31%`<br>`-30.32%` / `-48.14%`<br>`-34.48%` | **`-62.78%`** `[-65.80, -59.35]`<br>**`-60.83%`**<br>**`-56.96%` / `-66.00%`**<br>**`-61.29%`** | [`eval_kitti_mots_x265_ldp.json`](./outputs_v4_multidomain/gate_eval/eval_kitti_mots_x265_ldp.json) |
| **VisDrone2019-VID-val\***<br>*(20-clip preview, Det + MOT)* | `FRCNN AP@50`<br>`YOLOv8s AP@50` (ZS)<br>`ByteTrack MOTA / HOTA` | `-11.96%`<br>`-14.99%`<br>`-15.41%` / `-26.26%` | `-33.80%`<br>`-36.68%`<br>`-28.88%` / `-33.37%` | **`-42.98%`**<br>**`-46.75%`**<br>**`-47.42%` / `-47.48%`** | [`eval_visdrone_x265_ldp.json`](./outputs_v4_multidomain/gate_pre/eval_visdrone_x265_ldp.json) |
| **DAVIS-2017-val\***<br>*(20-clip preview, Class-Agnostic Seg)* | `Mask R-CNN J&F`<br>`YOLOv8s-seg J&F` (ZS) | `-6.96%`<br>`-6.29%` | `-14.64%`<br>`-15.03%` | **`-28.49%`**<br>**`-29.37%`** | [`eval_davis_x265_ldp.json`](./outputs_v4_multidomain/gate_pre/eval_davis_x265_ldp.json) |

### 3.2. Điểm Rate–Accuracy kiểm chứng trên từng mốc QP (`MOT17-test` & `KITTI-MOTS-val`)

| Tập & Phương pháp | `QP 27` (`bpp` / Score) | `QP 32` (`bpp` / Score) | `QP 37` (`bpp` / Score) | `QP 42` (`bpp` / Score) |
| :--- | :---: | :---: | :---: | :---: |
| **MOT17 — `Anchor`** (`FRCNN AP@50`) | `0.2030` / `64.30%` | `0.0927` / `60.20%` | `0.0418` / `52.30%` | `0.0180` / `41.01%` |
| **MOT17 — `v4_resnet18_full`** | `0.1238` (`-39.0%`) / **`64.41%`** | `0.0604` (`-34.9%`) / `60.11%` | `0.0287` (`-31.2%`) / `52.22%` | `0.0132` (`-26.6%`) / **`41.53%`** |
| **KITTI-MOTS — `Anchor`** (`MRCNN Mask AP@50`) | `0.3364` / `75.32%` | `0.1603` / `67.54%` | `0.0742` / `52.63%` | `0.0317` / `30.99%` |
| **KITTI-MOTS — `v4_resnet18_full`** | `0.0963` (`-71.4%`) / `75.22%` | `0.0518` (`-67.7%`) / `67.19%` | `0.0271` (`-63.5%`) / `52.04%` | `0.0141` (`-55.4%`) / `29.67%` |

### 3.3. Ghi chú giao thức & Tiến độ Phase 4 Full Evaluation

- **Tách biệt chuỗi (Zero Sequence Overlap):** `KITTI_TRAIN_SEQS` (`12` chuỗi) và `KITTI_MOTS_VAL_SEQS` (`9` chuỗi) phân tách theo chuẩn CVPR 2019; `MOT17-test` đánh giá trên `MOT17-11` và `MOT17-13`.
- **Tiền xử lý thống nhất:** Cả `anchor` và mọi mô hình đều resize về `(384, 640)` trước khi mã hóa (tỉ lệ gốc `1242×375` của KITTI cũng được đưa về `640×384` đồng nhất ở cả `anchor`, `v3`, `v4`).
- **Tối ưu thuần VCM (Machine-First):** T-SCOPE ưu tiên bảo toàn ngữ nghĩa tiền cảnh và tiết kiệm bitrate mạnh bằng cách làm mịn nền và đẩy `+ΔQP` vùng nền — đánh đổi chất lượng thị giác vùng nền lấy hiệu quả nén cho tác vụ máy.
- **`*` Trạng thái Phase 4:** Bộ đánh giá đầy đủ trên toàn bộ `6` mô hình v4/v3 + `Official SCOPE` across full val splits, **pure zero-shot** (`MOT20`, `UA-DETRAC`), **5 codec** (`x265 LDP/RA`, `x264`, `VP9`, `SVT-AV1`) và **đa phân giải** (`384p–1080p`) đang được chạy và sẽ cập nhật vào `outputs_v4_multidomain/`.
- **Báo cáo nền v3 kèm sẵn trong repo:**
  - So sánh đa nhiệm Instance Segmentation trên `MOTS20-11` & `KITTI-MOTS`: [`INSTANCE_SEGMENTATION_REPORT.md`](./outputs_instance_segmentation/INSTANCE_SEGMENTATION_REPORT.md)
  - Đối chứng `How2Compress (ACM MM '25)` vs. `T-SCOPE v3`: [`HOW2COMPRESS_VS_TSCOPE_REPORT.md`](./outputs_how2compress_vs_tscope/HOW2COMPRESS_VS_TSCOPE_REPORT.md)
  - Kiểm chứng `Official SCOPE (miccunifi/SCOPE)` trên COCO 5,000 ảnh JPEG & phân rã `+18.53pp` sang HEVC: [`docs/scope_jpeg_verification/`](./docs/scope_jpeg_verification/)

---

## 4. Cấu trúc thư mục

```text
├── README.md
├── models/
│   ├── temporal_scope_v4.py               # TemporalSCOPEv4Pretrained (7.83M params: ResNet18 + Motion FiLM)
│   ├── temporal_scope.py                  # TemporalSCOPE v3 (6.11M params), 6-DOF IRLS, ConvGRU, IWA-Bypass, Halo QG
│   ├── model_factory.py                   # Factory thống nhất nạp checkpoint v3 / v4 theo schema_version
│   └── frozen_detector_fpn.py             # Faster R-CNN R50-FPN v2 teacher & đánh giá đa detector
├── vcm_datasets/
│   ├── vcm_video_datasets.py              # Bộ nạp MOT17, MOT20, KITTI, VisDrone2019-VID, DAVIS-2017, UA-DETRAC, SFU-HW
│   └── multi_domain_dataset.py            # BalancedMultiDomainVideoDataset phân bổ tỷ lệ miền theo từng epoch
├── video_codecs/
│   └── hybrid_x265_ste.py                 # Hybrid Real-Codec STE (x265, x264, VP9, SVT-AV1; yuv420p, single_thread_ste)
├── losses/
│   └── vcm_temporal_loss.py               # Hàm mất mát VCM Single-Teacher ổn định FP32/BF16/AMP
├── scripts/
│   ├── train_multidomain_colab.py         # Trainer v3/v4 đa miền (BF16/FP16, proxy -> real_ste, differential LR)
│   ├── eval_multidomain_suite.py          # Suite eval thống nhất (Det / MOT / InstSeg / Multi-Codec / Multi-Res + LaTeX)
│   ├── eval_instance_segmentation.py      # Đánh giá Instance Segmentation (MOTS20-11, KITTI-MOTS)
│   ├── eval_how2compress_comparison.py    # Đối chứng How2Compress (ACM MM '25) trên MOT17
│   └── ...                                # Các script chuẩn hóa & đồng bộ v3
├── release_ckpts_v4/                      # 6 checkpoint EMA v4/v3 đa miền (16 epoch)
├── release_ckpts/                         # 5 Uniform Model Soups v3 trên MOT17
├── outputs_v4_multidomain/                # train_metrics.json (6 runs) & kết quả Gate Eval (gate_eval/, gate_pre/)
├── outputs_instance_segmentation/         # Báo cáo & JSON đối chứng Instance Segmentation (nền v3)
├── outputs_how2compress_vs_tscope/        # Báo cáo & JSON đối chứng How2Compress vs. T-SCOPE v3
├── outputs_kaggle_pool/                   # Dữ liệu chuẩn hóa v3 merged_benchmarks.json & cross_backbone_bdbr.json
├── notebooks/                             # Notebook Colab đối chứng How2Compress vs. T-SCOPE
├── docs/                                  # Báo cáo v3, kiểm chứng Official SCOPE & hình vẽ kiến trúc
├── paper/                                 # Bản thảo IEEEtran v3 (Tiếng Anh & Tiếng Việt)
└── tests/                                 # Bộ unit tests (test_multidomain_v4.py, test_instance_segmentation.py, ...)
```

---

## 5. Hướng dẫn sử dụng & Tái lập nhanh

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

### 5.2. Chạy kiểm thử tự động

```powershell
# Kiểm thử kiến trúc v4, multi-domain loader, cross-codec STE và factory
python -m pytest tests/test_multidomain_v4.py -q

# Chạy toàn bộ test suite
python -m pytest -q
```

### 5.3. Huấn luyện đa miền (`v4_resnet18` hoặc `v3_unet`)

```bash
python scripts/train_multidomain_colab.py \
  --arch v4_resnet18 \
  --variant full_tscope \
  --mot17_root /path/to/mot17 \
  --kitti_root /path/to/kitti \
  --kitti_mots_root /path/to/instances_txt \
  --visdrone_root /path/to/visdrone \
  --davis_root /path/to/davis \
  --out_dir outputs_v4_multidomain/ckpts_v4_pretrained_full_tscope \
  --epochs 16 \
  --clips_per_epoch 800 \
  --ste_start_epoch 7 \
  --enable_x265_ste
```

### 5.4. Đánh giá đa miền / đa tác vụ & xuất bảng tổng hợp

```bash
python scripts/eval_multidomain_suite.py \
  --models_json models.json \
  --datasets mot17 kitti_mots visdrone davis \
  --codecs x265_ldp \
  --tasks det mot instseg \
  --mot17_root /path/to/mot17 \
  --kitti_root /path/to/kitti \
  --mots_gt_root /path/to/instances_txt \
  --visdrone_root /path/to/visdrone \
  --davis_root /path/to/davis \
  --out_dir outputs_v4_multidomain/eval_out

# Tổng hợp toàn bộ JSON -> MULTIDOMAIN_BENCHMARK_REPORT.md & tables_v4_multidomain.tex
python scripts/eval_multidomain_suite.py \
  --out_dir outputs_v4_multidomain/eval_out \
  --aggregate_dir outputs_v4_multidomain/eval_out
```
