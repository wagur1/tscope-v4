#!/usr/bin/env python3
"""
End-to-End Multi-Domain Training & Evaluation Pipeline for PreprocessingICM
(Lu et al., IEEE TCSVT Dec. 2024; upstream `XingtongGe/PreprocessingICM`)
under the exact `tscope-v4` matched-data, matched-codec protocol.

Key protocol guarantees:
  1. Architecture: Exact upstream dual-branch neural preprocessor (`1x1` branch + 4-stage U-Net
     `[32, 64, 128, 256, 512]` + 8 `Scaling_Net` Quantization Adaptation Layers, ~9.46M params).
     Strictly frame-by-frame spatial pre-processing (no temporal alignment, no ConvGRU, no QG Delta-QP).
  2. Training (`--mode train` / `both`):
     - 4-domain balanced training mixture (`VisDrone 0.30`, `MOT17 0.25`, `KITTI/KITTI-MOTS 0.25`,
       `DAVIS-2017 0.20`) with sequence-disjoint splits identical to `scripts/train_multidomain_colab.py`.
     - Single frozen `Faster R-CNN ResNet50-FPN v2` teacher (`use_yolov8s=False` strictly enforced)
       so `YOLOv8s`, `Mask R-CNN v2`, `YOLOv8s-seg`, `RT-DETR`, `RetinaNet`, `FCOS` remain 100% zero-shot.
     - Hybrid Real-Codec STE (`libx265` 75% + `libx264` 25% forward / differentiable proxy backward),
       2-stage schedule (proxy warmup epochs 1..6 -> real-codec STE epochs 7..16), EMA 0.999,
       per-epoch checkpointing (`latest.pt`, `best_ema.pt`, `train_metrics.json`), resume & time guard.
  3. Evaluation (`--mode eval` / `both`):
     - Exact `tscope-v4` contract: `GOP=32`, `640x384`, `yuv420p`, `CRF in {27, 32, 37, 42}`,
       monotonic `PCHIP BD-BR` + 10,000-resample paired clip-block bootstrap 95% CIs.
     - Benchmarks: `MOT17` (51c), `MOT20` (30c), `VisDrone` (40c), `KITTI-val` (20c),
       `KITTI-MOTS` (90c), `DAVIS` (49c), `UA-DETRAC` (40c) (`FR50`, `YO50`, `HOTA`, `MR50`, `J&F`),
       plus multi-resolution complexity profiling (params / GMACs / ms/f / FPS) and `anchor` parity check.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import shutil
import sys
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset, Subset

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from models.frozen_detector_fpn import FrozenFPNDetectorTeacher
from models.preprocessing_icm import (
    PreprocessingICM,
    PreprocessingICMLoss,
    load_preprocessing_icm_checkpoint,
)
from scripts.eval_instance_segmentation import InstanceSegEvaluator, download_and_parse_mots_gt
from scripts.eval_multidomain_suite import (
    CODEC_SPECS,
    ExtraZeroShotDetectors,
    RES_PRESETS,
    evaluate_davis_instance_seg,
    evaluate_det_and_mot_on_dataset,
    evaluate_mots_instance_seg,
)
from scripts.eval_sota_and_tracking import _estimate_tensor_gmacs
from scripts.experiment_protocol import CRFS, EVAL_GOP_LEN, IMG_H, IMG_W, SCHEMA_VERSION, TRAIN_CLIP_LEN
from scripts.kaggle_shard_runner import _call_codec_ste, _is_batch_output_finite
from vcm_datasets.multi_domain_dataset import BalancedMultiDomainVideoDataset, DEFAULT_DOMAIN_WEIGHTS
from vcm_datasets.vcm_video_datasets import RealVCMVideoDataset
from video_codecs.hybrid_x265_ste import HybridX265STE, has_ffmpeg_encoder


DAVIS_2017_ZIP_URL = "https://data.vision.ee.ethz.ch/csergi/share/davis/DAVIS-2017-trainval-480p.zip"

_NON_MOTS_DIR_NAMES = frozenset({
    "label_02",
    "calib",
    "oxts",
    "velodyne",
    "image_02",
    "image_03",
})

# Exact clip counts matching `outputs_v4_multidomain/eval_reports/eval_*_x265_ldp.json`
DEFAULT_DATASET_MAX_CLIPS: Dict[str, int] = {
    "mot17": 0,       # All 51 held-out clips (MOT17-11 + MOT17-13)
    "mot20": 30,      # First 30 clips matching eval_mot20_x265_ldp.json
    "visdrone": 40,   # First 40 clips matching eval_visdrone_x265_ldp.json
    "kitti_val": 20,  # First 20 clips matching eval_kitti_val_x265_ldp.json
    "kitti_mots": 90, # 90 linspace clips matching eval_kitti_mots_x265_ldp.json
    "davis": 0,       # All 49 val clips matching eval_davis_x265_ldp.json
    "ua_detrac": 40,  # First 40 clips matching eval_ua_detrac_x265_ldp.json
    "mots20_11": 0,   # All 28 clips matching eval_mots20_11_x265_ldp.json
}

DEFAULT_EVAL_DATASETS: Tuple[str, ...] = (
    "mot17",
    "mot20",
    "visdrone",
    "kitti_val",
    "kitti_mots",
    "davis",
    "ua_detrac",
)


def _update_ema(ema_model: nn.Module, model: nn.Module, decay: float) -> None:
    with torch.no_grad():
        for ema_p, src_p in zip(ema_model.parameters(), model.parameters()):
            ema_p.data.mul_(decay).add_(src_p.data, alpha=1.0 - decay)
        for ema_b, src_b in zip(ema_model.buffers(), model.buffers()):
            ema_b.data.copy_(src_b.data)


def _atomic_write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    tmp.replace(path)


def _is_valid_kitti_mots_rle_txt(path: Path) -> bool:
    """
    Validates that `path` is a genuine KITTI-MOTS RLE `.txt` annotation file
    (`frame_idx track_id class_id img_h img_w rle_token`), rejecting KITTI Tracking
    `calib/`, `oxts/`, `label_02/`, and other non-MOTS `.txt` files.
    """
    if not path.is_file() or path.parent.name.lower() in _NON_MOTS_DIR_NAMES:
        return False
    try:
        with path.open("r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                s = line.strip()
                if not s:
                    continue
                parts = s.split(maxsplit=5)
                if len(parts) < 6:
                    return False
                frame_idx = int(parts[0])
                track_id = int(parts[1])
                cls_id = int(parts[2])
                img_h = int(parts[3])
                img_w = int(parts[4])
                rle_token = parts[5].strip()
                return (
                    frame_idx >= 0
                    and track_id >= 0
                    and cls_id in (1, 2, 10)
                    and img_h > 0
                    and img_w > 0
                    and len(rle_token) > 0
                )
    except (OSError, ValueError):
        return False
    return False


def _is_valid_kitti_mots_dir(path: Path) -> bool:
    """Checks whether `path` is a genuine KITTI-MOTS RLE `.txt` or 16-bit PNG mask directory."""
    if not path.is_dir() or path.name.lower() in _NON_MOTS_DIR_NAMES:
        return False
    for fname in ("0000.txt", "0002.txt"):
        cand = path / fname
        if cand.is_file() and _is_valid_kitti_mots_rle_txt(cand):
            return True
    for cand in sorted(path.rglob("*.txt"))[:25]:
        if _is_valid_kitti_mots_rle_txt(cand):
            return True
    for seq_name in ("0000", "0002"):
        seq_dir = path / seq_name
        if seq_dir.is_dir() and any(seq_dir.glob("*.png")):
            return True
    return False


def discover_datasets_under_root(search_roots: Sequence[Path]) -> Dict[str, Path]:
    """
    Recursively discovers mounted VCM datasets across Kaggle (`/kaggle/input/<slug>` and
    `/kaggle/input/datasets/<owner>/<slug>`) or local cache directories without cross-dataset collisions.
    """
    found: Dict[str, Path] = {}
    visdrone_seq_parents: List[Path] = []

    for raw_root in search_roots:
        root = Path(raw_root)
        if not root.exists():
            continue

        # 1. MOT17 & MOT20 (`img1` + `gt/gt.txt`)
        if "mot17" not in found or "mot20" not in found:
            for gt_file in sorted(root.rglob("gt.txt")):
                seq_dir = gt_file.parent.parent
                if not (seq_dir / "img1").is_dir():
                    continue
                seq_upper = seq_dir.name.upper()
                if seq_upper.startswith("MOT17-") and "mot17" not in found:
                    found["mot17"] = seq_dir.parent
                elif seq_upper.startswith("MOT20-") and "mot20" not in found:
                    found["mot20"] = seq_dir.parent

        # 2. KITTI Tracking (`image_02` + `label_02`)
        if "kitti" not in found:
            for lbl_dir in sorted(root.rglob("label_02")):
                if lbl_dir.is_dir() and (lbl_dir.parent / "image_02").is_dir():
                    found["kitti"] = lbl_dir.parent
                    break

        # 3. VisDrone2019-VID (`sequences` + `annotations` -> pick common ancestor above train/val splits)
        if "visdrone" not in found:
            for seqs_dir in sorted(root.rglob("sequences")):
                if seqs_dir.is_dir() and (seqs_dir.parent / "annotations").is_dir():
                    visdrone_seq_parents.append(seqs_dir.parent)

        # 4. DAVIS-2017 (`JPEGImages/480p` + `Annotations/480p`)
        if "davis" not in found:
            for jpeg_dir in sorted(root.rglob("JPEGImages")):
                if jpeg_dir.is_dir() and (jpeg_dir.parent / "Annotations").is_dir():
                    found["davis"] = jpeg_dir.parent
                    break

        # 5. UA-DETRAC (`*.xml` paired with `<seq>/img*.jpg`)
        if "ua_detrac" not in found:
            for xml_p in sorted(root.rglob("*.xml")):
                if not xml_p.name.upper().startswith("MVI_"):
                    continue
                # Common parent containing both XML dir and image sequence dir
                cand = xml_p.parent.parent
                if any(cand.rglob(xml_p.stem)):
                    found["ua_detrac"] = cand
                    break

        # 6. Pre-cached KITTI-MOTS RLE `.txt` directory (e.g. `0000.txt` .. `0020.txt`)
        if "kitti_mots" not in found:
            for txt_0000 in sorted(root.rglob("0000.txt")):
                if txt_0000.parent.name.lower() in _NON_MOTS_DIR_NAMES:
                    continue
                txt_0002 = txt_0000.parent / "0002.txt"
                if _is_valid_kitti_mots_rle_txt(txt_0000) and _is_valid_kitti_mots_rle_txt(txt_0002):
                    found["kitti_mots"] = txt_0000.parent
                    break

    if visdrone_seq_parents and "visdrone" not in found:
        if len(visdrone_seq_parents) == 1:
            # Step up one parent so relative_to() preserves split folder name (`VisDrone2019-VID-train/val`)
            found["visdrone"] = visdrone_seq_parents[0].parent
        else:
            common = Path(os.path.commonpath([str(p) for p in visdrone_seq_parents]))
            found["visdrone"] = common

    return found


def ensure_davis_2017_downloaded(cache_dir: Path) -> Optional[Path]:
    """Downloads official DAVIS-2017-trainval-480p.zip when not locally mounted and internet is enabled."""
    target_dir = cache_dir / "davis"
    existing = discover_datasets_under_root([target_dir]).get("davis")
    if existing is not None:
        return existing

    target_dir.mkdir(parents=True, exist_ok=True)
    zip_path = target_dir / "DAVIS-2017-trainval-480p.zip"
    try:
        print(f"[Dataset] Downloading DAVIS-2017-trainval-480p.zip -> {zip_path} ...", flush=True)
        urllib.request.urlretrieve(DAVIS_2017_ZIP_URL, str(zip_path))
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(target_dir)
        zip_path.unlink(missing_ok=True)
        resolved = discover_datasets_under_root([target_dir]).get("davis")
        print(f"[Dataset] DAVIS-2017 ready at: {resolved}", flush=True)
        return resolved
    except Exception as exc:
        print(f"[Dataset] Warning: DAVIS-2017 download unavailable ({exc}); continuing without DAVIS.", flush=True)
        return None


def ensure_kitti_mots_gt_downloaded(cache_dir: Path) -> Optional[Path]:
    """Downloads official RWTH KITTI-MOTS RLE `instances_txt.zip` via `eval_instance_segmentation.py`."""
    try:
        mots_cache = cache_dir / "mots_gt"
        download_and_parse_mots_gt("kitti_mots", mots_cache, mots_gt_dir="")
        kitti_dir = mots_cache / "kitti_mots"
        if kitti_dir.is_dir():
            for p in sorted(kitti_dir.rglob("0000.txt")):
                if _is_valid_kitti_mots_rle_txt(p):
                    return p.parent
            for p in sorted(kitti_dir.rglob("*.txt")):
                if _is_valid_kitti_mots_rle_txt(p):
                    return p.parent
    except Exception as exc:
        print(f"[Dataset] Warning: RWTH KITTI-MOTS RLE download unavailable ({exc}).", flush=True)
    return None


def resolve_all_dataset_roots(args: argparse.Namespace) -> Dict[str, str]:
    """Resolves explicit CLI paths, auto-discovered `/kaggle/input` paths, and optional downloads."""
    search_roots = [Path(p) for p in (args.search_roots or []) if str(p).strip()]
    discovered = discover_datasets_under_root(search_roots) if args.auto_discover_datasets else {}

    def _pick(explicit_val: str, key: str) -> str:
        val = (explicit_val or "").strip()
        if val and val.lower() not in ("auto", "none"):
            return val
        if key in discovered:
            return str(discovered[key])
        return ""

    roots = {
        "mot17": _pick(args.mot17_root, "mot17"),
        "mot20": _pick(args.mot20_root, "mot20"),
        "kitti": _pick(args.kitti_root, "kitti"),
        "kitti_mots": _pick(args.kitti_mots_root, "kitti_mots"),
        "visdrone": _pick(args.visdrone_root, "visdrone"),
        "davis": _pick(args.davis_root, "davis"),
        "ua_detrac": _pick(args.ua_detrac_root, "ua_detrac"),
    }

    if roots["kitti_mots"] and not _is_valid_kitti_mots_dir(Path(roots["kitti_mots"])):
        print(
            f"[Datasets] Warning: Ignoring invalid kitti_mots path '{roots['kitti_mots']}' "
            f"(not a valid KITTI-MOTS RLE/PNG directory).",
            flush=True,
        )
        roots["kitti_mots"] = ""

    cache_dir = Path(args.cache_dir)
    if not roots["davis"] and args.auto_download_davis:
        d_path = ensure_davis_2017_downloaded(cache_dir)
        if d_path is not None:
            roots["davis"] = str(d_path)
    if not roots["kitti_mots"] and args.auto_download_mots_gt and roots["kitti"]:
        km_path = ensure_kitti_mots_gt_downloaded(cache_dir)
        if km_path is not None:
            roots["kitti_mots"] = str(km_path)

    print("[Datasets] Resolved roots:", json.dumps(roots, indent=2), flush=True)
    return roots


def build_multidomain_train_and_val(
    args: argparse.Namespace,
    roots: Dict[str, str],
) -> Tuple[BalancedMultiDomainVideoDataset, Dict[str, Dataset]]:
    """Constructs the exact 4-domain balanced training mixture & val splits matching `tscope-v4`."""
    domain_ds: Dict[str, Dataset] = {}
    val_ds: Dict[str, Dataset] = {}
    hw = (int(args.img_h), int(args.img_w))
    stride_tr = max(1, int(args.clip_len) // 2)

    def _add_domain(key: str, root_str: str, dfilter: str, kitti_mots: Optional[str] = None) -> None:
        if not root_str:
            return
        rpath = Path(root_str)
        if not rpath.exists():
            return
        ds_tr = RealVCMVideoDataset(
            data_root=str(rpath),
            shard_id=0,
            num_shards=1,
            clip_len=int(args.clip_len),
            stride=stride_tr,
            img_size=hw,
            is_train=True,
            enforce_disjoint_split=True,
            split="train",
            dataset_filter=dfilter,
            kitti_mots_mask_root=kitti_mots,
            truncate_boxes=True,
        )
        if len(ds_tr) > 0:
            domain_ds[key] = ds_tr
            print(f"[TrainData] Domain '{key}': {len(ds_tr)} clips", flush=True)

        if key in ("mot17", "visdrone", "davis"):
            ds_v = RealVCMVideoDataset(
                data_root=str(rpath),
                shard_id=0,
                num_shards=1,
                clip_len=int(args.clip_len),
                stride=int(args.clip_len) * 2,
                img_size=hw,
                is_train=False,
                enforce_disjoint_split=True,
                split="val",
                dataset_filter=dfilter,
                truncate_boxes=True,
            )
            if len(ds_v) > 0:
                if len(ds_v) > int(args.max_val_clips_per_domain):
                    idxs = np.linspace(0, len(ds_v) - 1, int(args.max_val_clips_per_domain), dtype=int).tolist()
                    ds_v = Subset(ds_v, idxs)
                val_ds[key] = ds_v
                print(f"[ValData]   Domain '{key}': {len(ds_v)} clips", flush=True)

    _add_domain("mot17", roots["mot17"], "mot17")
    _add_domain("kitti", roots["kitti"], "kitti", kitti_mots=roots["kitti_mots"] or None)
    _add_domain("visdrone", roots["visdrone"], "visdrone")
    _add_domain("davis", roots["davis"], "davis")

    if not domain_ds:
        if args.allow_synthetic_smoke:
            from scripts.kaggle_shard_runner import ShardedVideoClipDataset

            print("[TrainData] Using synthetic smoke fallback (--allow_synthetic_smoke).", flush=True)
            domain_ds["synthetic"] = ShardedVideoClipDataset(
                data_root="",
                shard_id=0,
                num_shards=1,
                clip_len=int(args.clip_len),
                img_size=hw,
                total_virtual_clips=max(8, int(args.clips_per_epoch)),
            )
            val_ds["synthetic"] = ShardedVideoClipDataset(
                data_root="",
                shard_id=0,
                num_shards=1,
                clip_len=int(args.clip_len),
                img_size=hw,
                total_virtual_clips=4,
            )
        else:
            raise RuntimeError("No real training domains resolved; verify dataset paths or pass --allow_synthetic_smoke.")

    weights = copy.deepcopy(DEFAULT_DOMAIN_WEIGHTS)
    if args.domain_weights_json:
        weights.update(json.loads(args.domain_weights_json))

    balanced_train = BalancedMultiDomainVideoDataset(
        domain_datasets=domain_ds,
        domain_weights=weights,
        clips_per_epoch=int(args.clips_per_epoch),
        seed=int(args.seed),
    )
    return balanced_train, val_ds


def _preprocessing_icm_batch_forward(
    *,
    model: PreprocessingICM,
    codec_ste: HybridX265STE,
    fpn_teacher: FrozenFPNDetectorTeacher,
    criterion: PreprocessingICMLoss,
    video: torch.Tensor,
    m_det: torch.Tensor,
    family_id: torch.Tensor,
    severity: torch.Tensor,
    use_amp: bool,
    amp_dtype: torch.dtype,
) -> Tuple[Dict[str, Any], Dict[str, torch.Tensor], bool]:
    b, t, _, h, w = video.shape
    i_clean_flat = video.view(b * t, 3, h, w)

    def _pass(amp_on: bool) -> Tuple[Dict[str, Any], Dict[str, torch.Tensor]]:
        ctx = (
            torch.amp.autocast("cuda", dtype=amp_dtype, enabled=amp_on)
            if video.device.type == "cuda"
            else torch.amp.autocast("cpu", dtype=torch.bfloat16, enabled=False)
        )
        with ctx:
            out_d = model(video, family_id, severity)
            # Strictly NO QG Delta-QP (ctu_qp_offsets=None) for faithful PreprocessingICM
            codec_out = _call_codec_ste(codec_ste, out_d["i_edit"], severity, None, family_id=family_id)
            i_recon_flat = codec_out["video_recon"].view(b * t, 3, h, w)
            with torch.no_grad():
                teacher_fpn = fpn_teacher.extract_fpn_features(i_clean_flat)
            student_fpn = fpn_teacher.extract_fpn_features(i_recon_flat)
            loss_d = criterion(
                i_orig=video,
                i_edit=out_d["i_edit"],
                i_recon=codec_out["video_recon"],
                rate_proxy_bpp=codec_out["rate_proxy_bpp"],
                loss_lambda=out_d["loss_lambda"],
                m_det=m_det,
                teacher_fpn_feats=teacher_fpn,
                student_fpn_feats=student_fpn,
            )
        return out_d, loss_d

    out, losses = _pass(amp_on=use_amp)
    used_fp32 = False
    if use_amp and not _is_batch_output_finite(out, losses):
        del out, losses
        out, losses = _pass(amp_on=False)
        used_fp32 = True
    return out, losses, used_fp32


def _find_resume_checkpoint(args: argparse.Namespace, out_dir: Path) -> Optional[Path]:
    if args.resume_ckpt and Path(args.resume_ckpt).is_file():
        return Path(args.resume_ckpt)
    if not args.resume:
        return None
    local_latest = out_dir / "latest.pt"
    if local_latest.is_file():
        return local_latest
    for raw_dir in (args.resume_search_dirs or []):
        dpath = Path(raw_dir)
        if not dpath.exists():
            continue
        for fname in ("latest.pt", "best_ema.pt"):
            for cand in sorted(dpath.rglob(fname)):
                if "preprocessing_icm" in str(cand).lower():
                    return cand
    return None


def train_preprocessing_icm(
    args: argparse.Namespace,
    roots: Dict[str, str],
) -> Dict[str, Any]:
    """Trains faithful PreprocessingICM + QAL under the exact `tscope-v4` matched schedule."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    train_start_wall = time.perf_counter()

    torch.manual_seed(int(args.seed))
    np.random.seed(int(args.seed))

    train_ds, val_ds_map = build_multidomain_train_and_val(args, roots)

    auto_grad_ckpt = False
    if device.type == "cuda" and not args.grad_checkpoint:
        total_vram_gb = float(torch.cuda.get_device_properties(device).total_memory) / (1024.0 ** 3)
        batch_px = int(args.batch_size) * int(args.clip_len) * int(args.img_h) * int(args.img_w)
        if total_vram_gb <= 20.0 and batch_px >= (2 * 4 * 384 * 640):
            auto_grad_ckpt = True
            print(
                f"[Memory] Auto-enabling stage-wise gradient checkpointing for {total_vram_gb:.1f} GB GPU "
                f"(B={args.batch_size}, T={args.clip_len}, {args.img_w}x{args.img_h}).",
                flush=True,
            )

    model = PreprocessingICM(
        init_identity=True,
        use_grad_checkpoint=bool(args.grad_checkpoint or auto_grad_ckpt),
    ).to(device)
    params_info = model.count_parameters()
    print(f"[Model] PreprocessingICM + 8x QAL ScalingNet: {params_info}", flush=True)

    ema_model = copy.deepcopy(model).to(device)
    ema_model.eval()
    for p in ema_model.parameters():
        p.requires_grad_(False)

    codec_ste = HybridX265STE(
        preset=args.x265_preset,
        use_real_x265_in_forward=bool(args.enable_x265_ste),
        single_thread_ste=True,
    ).to(device)

    # Strictly enforce F04 single frozen Faster R-CNN v2 teacher only (use_yolov8s=False)!
    fpn_teacher = FrozenFPNDetectorTeacher(
        pretrained=bool(args.use_pretrained_fpn),
        use_yolov8s=False,
    ).to(device)

    criterion = PreprocessingICMLoss(
        w_rate=float(args.w_rate),
        beta_pre=float(args.beta_pre),
        w_task=float(args.w_task),
        bg_fpn_weight=float(args.bg_fpn_weight),
        fg_pix_weight=float(args.fg_pix_weight),
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(args.lr),
        weight_decay=float(args.weight_decay),
    )

    use_bf16 = bool(
        device.type == "cuda"
        and torch.cuda.get_device_capability(device)[0] >= 8
        and torch.cuda.is_bf16_supported()
        and not args.disable_bf16
    )
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    use_amp = bool(device.type == "cuda" and not args.disable_amp)
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and not use_bf16))
    if device.type == "cuda":
        cc = torch.cuda.get_device_capability(device)
        print(
            f"[AMP] device={torch.cuda.get_device_name(device)} cc={cc[0]}.{cc[1]} "
            f"use_amp={use_amp} amp_dtype={amp_dtype} grad_scaler={scaler.is_enabled()} "
            f"grad_checkpoint={model.use_grad_checkpoint}",
            flush=True,
        )

    steps_per_epoch = max(1, math.ceil(len(train_ds) / max(1, int(args.batch_size))))
    total_steps = max(1, int(args.epochs) * steps_per_epoch)
    warmup_steps = min(500, max(10, total_steps // 10))
    min_lr_ratio = 0.02

    def _lr_lambda(step_i: int) -> float:
        if step_i < warmup_steps:
            return float(step_i + 1) / float(warmup_steps)
        prog = float(step_i - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return min_lr_ratio + (1.0 - min_lr_ratio) * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_lambda)

    start_epoch = 1
    global_step = 0
    best_val = float("inf")
    history: List[Dict[str, Any]] = []

    resume_path = _find_resume_checkpoint(args, out_dir)
    if resume_path is not None and resume_path.is_file():
        ckpt = torch.load(resume_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["state_dict"], strict=True)
        if "ema_state_dict" in ckpt:
            ema_model.load_state_dict(ckpt["ema_state_dict"], strict=True)
        else:
            ema_model.load_state_dict(ckpt["state_dict"], strict=True)
        if "optimizer_state_dict" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        if "scheduler_state_dict" in ckpt:
            scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        if scaler.is_enabled() and isinstance(ckpt.get("scaler_state_dict"), dict):
            scaler.load_state_dict(ckpt["scaler_state_dict"])
        start_epoch = int(ckpt.get("epoch", 0)) + 1
        global_step = int(ckpt.get("global_step", (start_epoch - 1) * steps_per_epoch))
        best_val = float(ckpt.get("best_val", best_val))
        history = list(ckpt.get("history", []))
        print(f"[Resume] Loaded {resume_path} at epoch={start_epoch - 1}, global_step={global_step}", flush=True)

    @torch.no_grad()
    def _evaluate_val(eval_net: PreprocessingICM) -> Tuple[float, Dict[str, Any]]:
        if not val_ds_map:
            return float("nan"), {}
        eval_net.eval()
        per_dom: Dict[str, Any] = {}
        losses_all: List[float] = []
        for d_name, d_ds in val_ds_map.items():
            d_losses: List[float] = []
            d_bpps: List[float] = []
            d_loader = DataLoader(d_ds, batch_size=max(1, int(args.val_batch_size)), shuffle=False)
            for vb in d_loader:
                v_vid = vb["video"].to(device)
                v_det = vb["m_det"].to(device)
                vn, vt, _, vh, vw = v_vid.shape
                for sev_val in (0.2, 0.6):
                    v_sev = torch.full((vn,), sev_val, device=device, dtype=torch.float32)
                    v_fam = torch.zeros((vn,), device=device, dtype=torch.long)
                    v_out = eval_net(v_vid, v_fam, v_sev)
                    v_cod = _call_codec_ste(codec_ste, v_out["i_edit"], v_sev, None, family_id=v_fam)
                    v_tea = fpn_teacher.extract_fpn_features(v_vid.view(vn * vt, 3, vh, vw))
                    v_stu = fpn_teacher.extract_fpn_features(v_cod["video_recon"].view(vn * vt, 3, vh, vw))
                    v_ls = criterion(
                        i_orig=v_vid,
                        i_edit=v_out["i_edit"],
                        i_recon=v_cod["video_recon"],
                        rate_proxy_bpp=v_cod["rate_proxy_bpp"],
                        loss_lambda=v_out["loss_lambda"],
                        m_det=v_det,
                        teacher_fpn_feats=v_tea,
                        student_fpn_feats=v_stu,
                    )
                    d_losses.append(float(v_ls["loss_total"].item()))
                    d_bpps.append(float(v_ls["mean_bpp"].item()))
            m_loss = float(np.mean(d_losses)) if d_losses else float("nan")
            m_bpp = float(np.mean(d_bpps)) if d_bpps else float("nan")
            per_dom[d_name] = {"val_loss": round(m_loss, 5), "val_bpp": round(m_bpp, 5)}
            if math.isfinite(m_loss):
                losses_all.append(m_loss)
        return (float(np.mean(losses_all)) if losses_all else float("nan")), per_dom

    rng = np.random.default_rng(int(args.seed) + 101)
    has_ffmpeg = shutil.which("ffmpeg") is not None
    max_train_sec = float(args.max_train_hours) * 3600.0 if float(args.max_train_hours) > 0.0 else float("inf")
    stopped_by_time_budget = False

    for epoch in range(start_epoch, int(args.epochs) + 1):
        elapsed_total = time.perf_counter() - train_start_wall
        if elapsed_total >= max_train_sec:
            print(
                f"[Budget] Stopping training before epoch {epoch} ({elapsed_total / 3600.0:.2f}h >= "
                f"{args.max_train_hours:.2f}h budget) to preserve eval time.",
                flush=True,
            )
            stopped_by_time_budget = True
            break

        use_real_ste_ep = bool(
            args.enable_x265_ste
            and (epoch >= int(args.ste_start_epoch))
            and has_ffmpeg
        )
        codec_ste.use_real_x265 = use_real_ste_ep
        stage_name = "real_ste" if use_real_ste_ep else "proxy"
        if epoch == int(args.ste_start_epoch) and int(args.ste_start_epoch) > 1:
            best_val = float("inf")

        train_ds.set_epoch(epoch)
        loader = DataLoader(
            train_ds,
            batch_size=int(args.batch_size),
            shuffle=False,
            num_workers=int(args.num_workers),
            pin_memory=(device.type == "cuda"),
        )

        model.train()
        t0 = time.perf_counter()
        ep_losses: List[float] = []
        ep_bpps: List[float] = []
        ep_by_domain: Dict[str, List[float]] = {}
        fp32_fallbacks = 0

        for step_idx, batch in enumerate(loader):
            video = batch["video"].to(device, non_blocking=True)
            m_det = batch["m_det"].to(device, non_blocking=True)
            b = video.shape[0]

            # 75% libx265 (family 0), 25% libx264 (family 1) — identical to train_multidomain_colab.py
            fam_arr = [0 if float(rng.random()) < 0.75 else 1 for _ in range(b)]
            family_id = torch.tensor(fam_arr, device=device, dtype=torch.long)
            sev_arr = rng.uniform(0.05, 0.95, size=(b,)).astype(np.float32)
            severity = torch.from_numpy(sev_arr).to(device)

            optimizer.zero_grad(set_to_none=True)
            _, losses, used_fp32 = _preprocessing_icm_batch_forward(
                model=model,
                codec_ste=codec_ste,
                fpn_teacher=fpn_teacher,
                criterion=criterion,
                video=video,
                m_det=m_det,
                family_id=family_id,
                severity=severity,
                use_amp=use_amp,
                amp_dtype=amp_dtype,
            )
            if used_fp32:
                fp32_fallbacks += 1

            loss_total = losses["loss_total"]
            if not bool(torch.isfinite(loss_total).item()):
                continue

            if scaler.is_enabled():
                prev_scale = scaler.get_scale()
                scaler.scale(loss_total).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()
                step_taken = scaler.get_scale() >= prev_scale
            else:
                loss_total.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                step_taken = True

            if step_taken:
                scheduler.step()
            global_step += 1
            eff_decay = min(float(args.ema_decay), float(1 + global_step) / float(10 + global_step))
            _update_ema(ema_model, model, decay=eff_decay)

            l_val = float(loss_total.item())
            ep_losses.append(l_val)
            ep_bpps.append(float(losses["mean_bpp"].item()))
            for dn in batch.get("domain_name", ["unknown"] * b):
                ep_by_domain.setdefault(str(dn), []).append(l_val)

            if (step_idx + 1) % max(1, int(args.log_every)) == 0:
                print(
                    f"[Ep {epoch}/{args.epochs} ({stage_name}) Step {step_idx + 1}/{len(loader)}] "
                    f"loss={np.mean(ep_losses[-args.log_every:]):.4f} "
                    f"bpp={np.mean(ep_bpps[-args.log_every:]):.4f} "
                    f"lr={optimizer.param_groups[0]['lr']:.2e}",
                    flush=True,
                )

        elapsed_s = time.perf_counter() - t0
        mean_train_loss = float(np.mean(ep_losses)) if ep_losses else float("nan")
        mean_train_bpp = float(np.mean(ep_bpps)) if ep_bpps else float("nan")
        per_dom_train = {k: round(float(np.mean(v)), 5) for k, v in sorted(ep_by_domain.items())}

        val_loss = float("nan")
        per_dom_val: Dict[str, Any] = {}
        is_best = False
        if (epoch % max(1, int(args.val_every)) == 0) or (epoch == int(args.epochs)):
            if device.type == "cuda":
                torch.cuda.empty_cache()
            val_loss, per_dom_val = _evaluate_val(ema_model)
            if device.type == "cuda":
                torch.cuda.empty_cache()
            cmp_metric = val_loss if math.isfinite(val_loss) else mean_train_loss
            if math.isfinite(cmp_metric) and cmp_metric < best_val:
                best_val = cmp_metric
                is_best = True
        elif not val_ds_map and math.isfinite(mean_train_loss) and mean_train_loss < best_val:
            best_val = mean_train_loss
            is_best = True

        ep_rec = {
            "epoch": epoch,
            "stage": stage_name,
            "global_step": global_step,
            "train_loss": round(mean_train_loss, 5),
            "train_bpp": round(mean_train_bpp, 5),
            "per_domain_train_loss": per_dom_train,
            "val_loss": None if not math.isfinite(val_loss) else round(val_loss, 5),
            "per_domain_val": per_dom_val,
            "elapsed_sec": round(elapsed_s, 1),
            "fp32_fallbacks": fp32_fallbacks,
            "is_best": is_best,
        }
        history.append(ep_rec)
        print(
            f"[Epoch {epoch}/{args.epochs} {stage_name}] train={mean_train_loss:.4f} | "
            f"bpp={mean_train_bpp:.4f} | val={ep_rec['val_loss']} | time={elapsed_s:.1f}s | per_dom={per_dom_train}",
            flush=True,
        )

        ckpt_payload = {
            "schema_version": SCHEMA_VERSION,
            "arch": "preprocessing_icm_qal",
            "upstream_repo": "XingtongGe/PreprocessingICM",
            "upstream_paper": "Lu et al., IEEE TCSVT Vol. 34, No. 12, pp. 13556-13568, Dec. 2024",
            "out_channels": list(model.out_channels),
            "epoch": epoch,
            "global_step": global_step,
            "best_val": best_val,
            "use_yolov8s_in_training": False,
            "teacher": "fasterrcnn_resnet50_fpn_v2_single_teacher",
            "state_dict": model.state_dict(),
            "ema_state_dict": ema_model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "scaler_state_dict": scaler.state_dict() if scaler.is_enabled() else None,
            "history": history,
        }
        torch.save(ckpt_payload, out_dir / "latest.pt")
        if is_best or not (out_dir / "best_ema.pt").exists():
            torch.save(
                {
                    "schema_version": SCHEMA_VERSION,
                    "arch": "preprocessing_icm_qal",
                    "upstream_repo": "XingtongGe/PreprocessingICM",
                    "out_channels": list(model.out_channels),
                    "epoch": epoch,
                    "best_val": best_val,
                    "use_yolov8s_in_training": False,
                    "state_dict": ema_model.state_dict(),
                    "ema_state_dict": ema_model.state_dict(),
                },
                out_dir / "best_ema.pt",
            )

        metrics_payload = {
            "schema_version": SCHEMA_VERSION,
            "arch": "preprocessing_icm_qal",
            "params": params_info,
            "domain_probs": train_ds.domain_probs,
            "epochs_completed": epoch,
            "stopped_by_time_budget": stopped_by_time_budget,
            "best_val": None if not math.isfinite(best_val) else round(best_val, 5),
            "history": history,
        }
        _atomic_write_json(out_dir / "train_metrics.json", metrics_payload)

    if device.type == "cuda":
        torch.cuda.empty_cache()

    best_ckpt = out_dir / "best_ema.pt"
    if not best_ckpt.is_file() and (out_dir / "latest.pt").is_file():
        best_ckpt = out_dir / "latest.pt"
    return {
        "out_dir": str(out_dir),
        "best_ckpt": str(best_ckpt),
        "best_val": None if not math.isfinite(best_val) else round(best_val, 5),
        "stopped_by_time_budget": stopped_by_time_budget,
        "history": history,
    }


@torch.no_grad()
def benchmark_preprocessing_icm_complexity(
    model: PreprocessingICM,
    device: torch.device,
    gop_len: int = EVAL_GOP_LEN,
    resolutions: Optional[Sequence[str]] = None,
    timed_reps: int = 3,
) -> Dict[str, Any]:
    """Profiles params, analytical & FlopCounter GMACs/f, ms/frame, FPS, and peak VRAM."""
    model.eval()
    res_keys = list(resolutions) if resolutions else list(RES_PRESETS.keys())
    params_info = model.count_parameters()
    fam = torch.zeros((1,), device=device, dtype=torch.long)
    sev = torch.full((1,), 0.4, device=device, dtype=torch.float32)

    per_res: Dict[str, Any] = {}
    for res_name in res_keys:
        if res_name not in RES_PRESETS:
            continue
        h, w = RES_PRESETS[res_name]
        # Scale eval frame chunk size inversely with pixel area so 1080p never OOMs 15 GB Tesla T4
        eff_chunk = max(1, min(8, int(round(8.0 * float(384 * 640) / max(1.0, float(h * w))))))
        x = torch.rand((1, gop_len, 3, h, w), device=device, dtype=torch.float32)
        # Warmup
        _ = model(x[:, : min(4, gop_len)], fam, sev, chunk_size=eff_chunk)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)

        lats_ms: List[float] = []
        for _ in range(max(1, int(timed_reps))):
            t0 = time.perf_counter()
            _ = model(x, fam, sev, chunk_size=eff_chunk)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            lats_ms.append((time.perf_counter() - t0) * 1000.0 / float(gop_len))

        peak_mb = (
            float(torch.cuda.max_memory_allocated(device)) / (1024.0 * 1024.0)
            if device.type == "cuda"
            else 0.0
        )
        mean_ms = float(np.mean(lats_ms))
        p95_ms = float(np.percentile(lats_ms, 95))
        gmacs_info = model.estimate_gmacs(height=h, width=w, clip_len=gop_len)
        fc_gmacs = _estimate_tensor_gmacs(model, lambda: model(x[:, :1], fam, sev, chunk_size=1), 1)
        del x
        if device.type == "cuda":
            torch.cuda.empty_cache()
        per_res[res_name] = {
            "height": h,
            "width": w,
            "ms_per_frame": round(mean_ms, 3),
            "p95_ms_per_frame": round(p95_ms, 3),
            "fps": round(1000.0 / max(1e-6, mean_ms), 2),
            "gmacs_per_frame": gmacs_info["gmacs_per_frame"],
            "gmacs_flop_counter": fc_gmacs,
            "peak_vram_mb": round(peak_mb, 2),
        }

    return {
        "schema_version": SCHEMA_VERSION,
        "arch": "preprocessing_icm_qal",
        "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        "gop_len": int(gop_len),
        "params": params_info,
        "resolutions": per_res,
    }


def check_anchor_parity(
    dataset_key: str,
    codec_name: str,
    report: Dict[str, Any],
    reference_dir: Path,
) -> Dict[str, Any]:
    """Compares measured `anchor` RD curve against published `outputs_v4_multidomain/eval_reports/`."""
    ref_file = reference_dir / f"eval_{dataset_key}_{codec_name}.json"
    if not ref_file.is_file():
        return {"checked": False, "reason": f"reference file not found: {ref_file.name}"}

    ref = json.loads(ref_file.read_text(encoding="utf-8"))
    ref_anc = ref.get("methods", {}).get("anchor", {}).get("per_qp", {})
    cur_anc = report.get("methods", {}).get("anchor", {}).get("per_qp", {})
    if not ref_anc or not cur_anc:
        return {"checked": False, "reason": "missing anchor per_qp"}

    bpp_diffs: List[float] = []
    metric_diffs: List[float] = []
    for q_str, ref_row in ref_anc.items():
        if q_str not in cur_anc:
            continue
        cur_row = cur_anc[q_str]
        if "total_bpp" in ref_row and "total_bpp" in cur_row:
            bpp_diffs.append(abs(float(cur_row["total_bpp"]) - float(ref_row["total_bpp"])))
        for mkey in ("frcnn_ap50_pct", "yolov8s_ap50_pct", "maskrcnn_mask_ap50_pct", "maskrcnn_jf_pct"):
            if ref_row.get(mkey) is not None and cur_row.get(mkey) is not None:
                metric_diffs.append(abs(float(cur_row[mkey]) - float(ref_row[mkey])))

    max_bpp = max(bpp_diffs) if bpp_diffs else float("nan")
    max_met = max(metric_diffs) if metric_diffs else float("nan")
    return {
        "checked": True,
        "reference_file": ref_file.name,
        "ref_num_clips": ref.get("num_clips"),
        "cur_num_clips": report.get("num_clips"),
        "max_abs_bpp_diff": round(max_bpp, 6) if math.isfinite(max_bpp) else None,
        "max_abs_metric_diff_pct": round(max_met, 3) if math.isfinite(max_met) else None,
        "parity_ok": bool(
            ref.get("num_clips") == report.get("num_clips")
            and (not bpp_diffs or max_bpp < 0.005)
            and (not metric_diffs or max_met < 0.5)
        ),
    }


def _fmt_bdbr(val: Any, ci: Any = None, latex: bool = False) -> str:
    if not isinstance(val, (int, float)) or not math.isfinite(float(val)):
        return "--"
    pct = r"\%" if latex else "%"
    s = f"{float(val):+.2f}{pct}"
    if isinstance(ci, (list, tuple)) and len(ci) == 2 and all(isinstance(v, (int, float)) for v in ci):
        ci_s = f"[{float(ci[0]):+.1f}, {float(ci[1]):+.1f}]"
        return f"{s} {{\\scriptsize {ci_s}}}" if latex else f"{s} `{ci_s}`"
    return s


def write_summary_reports(
    out_dir: Path,
    summary: Dict[str, Any],
) -> None:
    """Writes `preprocessing_icm_v4_summary.json`, `PREPROCESSING_ICM_V4_REPORT.md`, and `table_preprocessing_icm_v4.tex`."""
    _atomic_write_json(out_dir / "preprocessing_icm_v4_summary.json", summary)

    comp = summary.get("complexity", {})
    params = comp.get("params", {})
    res384 = comp.get("resolutions", {}).get("384p", {})
    benchmarks = summary.get("benchmarks", {})

    md = [
        "# PreprocessingICM (Lu et al., IEEE TCSVT Dec. 2024) — T-SCOPE v4 Matched Baseline Report",
        "",
        "## Upstream Fidelity & Protocol",
        f"- **Upstream Reference:** `{summary['upstream_fidelity']['repo']}` ({summary['upstream_fidelity']['paper']})",
        f"- **Architecture:** Dual-branch `1x1` + 4-stage U-Net `[32, 64, 128, 256, 512]` + 8 `Scaling_Net` QAL modules (`{params.get('total', 0):,}` params = `{params.get('params_millions', '--')}M`, spatial-only, `ctu_qp_offsets=None`).",
        f"- **Compute (`640x384`, GOP=32):** `{res384.get('gmacs_per_frame', '--')} GMACs/frame`, `{res384.get('ms_per_frame', '--')} ms/frame`, `{res384.get('fps', '--')} FPS` on `{comp.get('device', 'cpu')}`.",
        "- **Matched Protocol:** `640x384`, `yuv420p`, `GOP=32`, `CRF in {27, 32, 37, 42}`, single frozen Faster R-CNN v2 teacher (`use_yolov8s=False` in training), Hybrid Real-Codec STE (`libx265` + `libx264`), monotonic `PCHIP BD-BR` + 10k bootstrap CI.",
        "",
        "## Multi-Domain Benchmark Results (`preprocessing_icm` vs `anchor`)",
        "",
        "| Dataset | Codec | Clips | FR50 BD-BR | YO50 BD-BR | HOTA BD-BR | MR50 BD-BR | J&F BD-BR |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    tex = [
        "% Auto-generated by scripts/run_preprocessing_icm_v4.py",
        r"\begin{tabular}{llrrrrrr}",
        r"\hline",
        r"Dataset & Codec & Clips & FR50 & YO50 & HOTA & MR50 & J\&F \\",
        r"\hline",
    ]

    for key, rep in sorted(benchmarks.items()):
        if rep.get("status") == "skipped":
            md.append(f"| `{key}` | -- | 0 | skipped ({rep.get('reason', '')}) | -- | -- | -- | -- |")
            continue
        m = rep.get("methods", {}).get("preprocessing_icm", {})
        ds_lbl = str(rep.get("dataset", key))
        c_lbl = str(rep.get("codec", "-"))
        n_c = int(rep.get("num_clips", 0))
        fr_md = _fmt_bdbr(m.get("bdbr_frcnn_ap50"), m.get("bdbr_frcnn_ap50_ci95"), latex=False)
        yo_md = _fmt_bdbr(
            m.get("bdbr_yolov8s_ap50", m.get("bdbr_yolov8s_seg_mask_ap50")),
            m.get("bdbr_yolov8s_ap50_ci95", m.get("bdbr_yolov8s_seg_mask_ap50_ci95")),
            latex=False,
        )
        ho_md = _fmt_bdbr(m.get("bdbr_hota"), None, latex=False)
        mr_md = _fmt_bdbr(m.get("bdbr_maskrcnn_mask_ap50"), m.get("bdbr_maskrcnn_mask_ap50_ci95"), latex=False)
        jf_md = _fmt_bdbr(m.get("bdbr_maskrcnn_jf"), None, latex=False)
        md.append(f"| `{ds_lbl}` | `{c_lbl}` | {n_c} | {fr_md} | {yo_md} | {ho_md} | {mr_md} | {jf_md} |")

        fr_t = _fmt_bdbr(m.get("bdbr_frcnn_ap50"), m.get("bdbr_frcnn_ap50_ci95"), latex=True)
        yo_t = _fmt_bdbr(
            m.get("bdbr_yolov8s_ap50", m.get("bdbr_yolov8s_seg_mask_ap50")),
            m.get("bdbr_yolov8s_ap50_ci95", m.get("bdbr_yolov8s_seg_mask_ap50_ci95")),
            latex=True,
        )
        ho_t = _fmt_bdbr(m.get("bdbr_hota"), None, latex=True)
        mr_t = _fmt_bdbr(m.get("bdbr_maskrcnn_mask_ap50"), m.get("bdbr_maskrcnn_mask_ap50_ci95"), latex=True)
        jf_t = _fmt_bdbr(m.get("bdbr_maskrcnn_jf"), None, latex=True)
        ds_esc = ds_lbl.replace("_", r"\_")
        c_esc = c_lbl.replace("_", r"\_")
        tex.append(f"{ds_esc} & {c_esc} & {n_c} & {fr_t} & {yo_t} & {ho_t} & {mr_t} & {jf_t} \\\\")

    tex.extend([r"\hline", r"\end{tabular}", ""])

    if comp.get("resolutions"):
        md.extend([
            "",
            "## Multi-Resolution Complexity & Throughput",
            "",
            "| Resolution | Dimensions | GMACs/f | ms/f | FPS | Peak VRAM (MB) |",
            "| :--- | :--- | ---: | ---: | ---: | ---: |",
        ])
        for rname, rstat in comp["resolutions"].items():
            md.append(
                f"| `{rname}` | `{rstat['width']}x{rstat['height']}` | {rstat['gmacs_per_frame']} | "
                f"{rstat['ms_per_frame']} | {rstat['fps']} | {rstat['peak_vram_mb']} |"
            )

    (out_dir / "PREPROCESSING_ICM_V4_REPORT.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    (out_dir / "table_preprocessing_icm_v4.tex").write_text("\n".join(tex), encoding="utf-8")


def evaluate_preprocessing_icm_suite(
    args: argparse.Namespace,
    roots: Dict[str, str],
    ckpt_path: Optional[Path] = None,
    train_summary: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Evaluates PreprocessingICM across all requested T-SCOPE v4 datasets & codecs with resume support."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    img_hw = (int(args.img_h), int(args.img_w))

    resolved_ckpt = ckpt_path or (Path(args.eval_ckpt) if args.eval_ckpt else None)
    if resolved_ckpt is None:
        for cand in (out_dir / "best_ema.pt", out_dir / "latest.pt"):
            if cand.is_file():
                resolved_ckpt = cand
                break

    if resolved_ckpt is not None and resolved_ckpt.is_file():
        model, ckpt_meta = load_preprocessing_icm_checkpoint(resolved_ckpt, device=device, prefer_ema=True)
        print(f"[Eval] Loaded PreprocessingICM checkpoint: {resolved_ckpt} (epoch={ckpt_meta.get('epoch')})", flush=True)
    elif args.allow_untrained_eval:
        model = PreprocessingICM(init_identity=True).to(device).eval()
        ckpt_meta = {"ckpt_path": None, "arch": "preprocessing_icm_qal", "weight_source": "init_identity"}
        print("[Eval] Using untrained identity-init PreprocessingICM (--allow_untrained_eval).", flush=True)
    else:
        raise FileNotFoundError(
            f"No PreprocessingICM checkpoint found in {out_dir}; run --mode train/both or pass --eval_ckpt."
        )

    models_reg: Dict[str, Dict[str, Any]] = {
        "anchor": {"type": "anchor"},
        "preprocessing_icm": {
            "type": "tscope",
            "model": model,
            "meta": ckpt_meta,
            "reuse_iframe_qp": False,
            "disable_temporal": True,
            "use_ctu_qp": False,
        },
    }

    complexity = benchmark_preprocessing_icm_complexity(
        model,
        device=device,
        gop_len=int(args.gop_len),
        resolutions=["384p"] if args.fast_complexity else None,
        timed_reps=1 if args.fast_complexity else 3,
    )
    _atomic_write_json(out_dir / "eval_complexity_preprocessing_icm.json", complexity)

    codec = HybridX265STE(
        preset="medium",
        gop_len=int(args.gop_len),
        bframes=0,
        use_real_x265_in_forward=False,
    ).to(device)

    datasets = list(args.datasets)
    codecs = list(args.codecs)
    need_det = any(d in ("mot17", "mot20", "visdrone", "kitti_val", "ua_detrac") for d in datasets)
    need_seg = any(d in ("kitti_mots", "davis", "mots20_11") for d in datasets)

    fpn_teacher: Optional[FrozenFPNDetectorTeacher] = None
    extra_det: Optional[ExtraZeroShotDetectors] = None
    seg_eval: Optional[InstanceSegEvaluator] = None

    ref_eval_dir = ROOT_DIR / "outputs_v4_multidomain" / "eval_reports"
    benchmarks: Dict[str, Any] = {}
    anchor_parity: Dict[str, Any] = {}

    def _build_master_summary() -> Dict[str, Any]:
        return {
            "schema_version": SCHEMA_VERSION,
            "method": "preprocessing_icm",
            "upstream_fidelity": {
                "repo": "https://github.com/XingtongGe/PreprocessingICM",
                "paper": "Lu et al., Preprocessing Enhanced Image Compression for Machine Vision, IEEE TCSVT Vol. 34, No. 12, pp. 13556-13568, Dec. 2024",
                "architecture": "Dual-branch 1x1 + 4-stage UNet [32,64,128,256,512] + 8 Scaling_Net QAL modules",
                "temporal_alignment": False,
                "ctu_delta_qp": False,
                "training_teacher": "fasterrcnn_resnet50_fpn_v2_single_teacher",
                "training_use_yolov8s": False,
            },
            "protocol": {
                "img_h": int(args.img_h),
                "img_w": int(args.img_w),
                "pix_fmt": "yuv420p",
                "gop_len": int(args.gop_len),
                "crfs": [int(c) for c in args.crfs],
                "bdbr": "scipy.interpolate.PchipInterpolator_log10_rate",
                "bootstrap_resamples": 10000,
            },
            "checkpoint": ckpt_meta,
            "training": train_summary,
            "complexity": complexity,
            "anchor_parity": anchor_parity,
            "benchmarks": benchmarks,
        }

    det_root_specs = {
        "mot17": (roots["mot17"], "mot17", "test", [1]),
        "mot20": (roots["mot20"], "mot20", "test", [1]),
        "visdrone": (roots["visdrone"], "visdrone", "val", [1, 2, 3, 4, 6, 8]),
        "kitti_val": (roots["kitti"], "kitti", "val", [1, 2, 3, 7, 8]),
        "ua_detrac": (roots["ua_detrac"], "ua_detrac", "test", [3, 6, 8]),
    }

    for cname in codecs:
        if cname not in CODEC_SPECS:
            print(f"[Eval] Skipping unknown codec '{cname}'.", flush=True)
            continue
        if cname == "vp9" and not has_ffmpeg_encoder("libvpx-vp9"):
            print("[Eval] Skipping vp9 (libvpx-vp9 not installed).", flush=True)
            continue
        if cname == "svtav1" and not has_ffmpeg_encoder("libsvtav1"):
            print("[Eval] Skipping svtav1 (libsvtav1 not installed).", flush=True)
            continue

        for ds_key in datasets:
            rep_key = f"{ds_key}_{cname}"
            rep_file = out_dir / f"eval_{rep_key}.json"
            if args.resume and rep_file.is_file():
                cached = json.loads(rep_file.read_text(encoding="utf-8"))
                if cached.get("methods", {}).get("preprocessing_icm") is not None:
                    print(f"[Eval Resume] Loaded existing {rep_file.name}", flush=True)
                    benchmarks[rep_key] = cached
                    anchor_parity[rep_key] = check_anchor_parity(ds_key, cname, cached, ref_eval_dir)
                    continue

            eff_max_clips = (
                int(args.max_clips)
                if int(args.max_clips) > 0
                else int(DEFAULT_DATASET_MAX_CLIPS.get(ds_key, 0))
            )

            if ds_key in det_root_specs:
                droot, dfilt, dsplit, cls_ids = det_root_specs[ds_key]
                if not droot or not Path(droot).exists():
                    rep = {"schema_version": SCHEMA_VERSION, "dataset": ds_key, "codec": cname, "status": "skipped", "reason": f"{ds_key} root not mounted"}
                    benchmarks[rep_key] = rep
                    _atomic_write_json(rep_file, rep)
                    write_summary_reports(out_dir, _build_master_summary())
                    continue
                if fpn_teacher is None and need_det:
                    fpn_teacher = FrozenFPNDetectorTeacher(
                        pretrained=bool(args.use_pretrained_fpn),
                        use_yolov8s=bool(args.include_yolov8s),
                    ).to(device)
                    if args.include_extra_detectors:
                        extra_det = ExtraZeroShotDetectors(device)
                ds_obj = RealVCMVideoDataset(
                    data_root=droot,
                    shard_id=0,
                    num_shards=1,
                    clip_len=int(args.gop_len),
                    stride=int(args.gop_len),
                    img_size=img_hw,
                    is_train=False,
                    enforce_disjoint_split=True,
                    split=dsplit,
                    dataset_filter=dfilt,
                    truncate_boxes=True,
                )
                rep = evaluate_det_and_mot_on_dataset(
                    dataset_name=ds_key,
                    dataset=ds_obj,
                    allowed_coco=cls_ids,
                    models_reg=models_reg,
                    codec_name=cname,
                    codec=codec,
                    fpn_teacher=fpn_teacher,
                    extra_det=extra_det,
                    device=device,
                    crfs=args.crfs,
                    gop_len=int(args.gop_len),
                    run_det=True,
                    run_mot=bool(args.run_mot),
                    max_clips=eff_max_clips,
                )
                benchmarks[rep_key] = rep
                anchor_parity[rep_key] = check_anchor_parity(ds_key, cname, rep, ref_eval_dir)
                _atomic_write_json(rep_file, rep)
                write_summary_reports(out_dir, _build_master_summary())

            elif ds_key == "davis":
                droot = roots["davis"]
                if not droot or not Path(droot).exists():
                    rep = {"schema_version": SCHEMA_VERSION, "dataset": "DAVIS-2017-val", "codec": cname, "status": "skipped", "reason": "davis root not mounted"}
                    benchmarks[rep_key] = rep
                    _atomic_write_json(rep_file, rep)
                    write_summary_reports(out_dir, _build_master_summary())
                    continue
                if seg_eval is None and need_seg:
                    seg_eval = InstanceSegEvaluator(device, img_hw=img_hw, include_yolo=bool(args.include_yolov8s))
                rep = evaluate_davis_instance_seg(
                    davis_root=droot,
                    models_reg=models_reg,
                    seg_eval=seg_eval,
                    codec_name=cname,
                    codec=codec,
                    device=device,
                    img_hw=img_hw,
                    crfs=args.crfs,
                    gop_len=int(args.gop_len),
                    max_clips=eff_max_clips,
                )
                benchmarks[rep_key] = rep
                anchor_parity[rep_key] = check_anchor_parity(ds_key, cname, rep, ref_eval_dir)
                _atomic_write_json(rep_file, rep)
                write_summary_reports(out_dir, _build_master_summary())

            elif ds_key in ("kitti_mots", "mots20_11"):
                droot = roots["mot17"] if ds_key == "mots20_11" else roots["kitti"]
                if not droot or not Path(droot).exists():
                    rep = {"schema_version": SCHEMA_VERSION, "dataset": ds_key, "codec": cname, "status": "skipped", "reason": f"{ds_key} base video root not mounted"}
                    benchmarks[rep_key] = rep
                    _atomic_write_json(rep_file, rep)
                    write_summary_reports(out_dir, _build_master_summary())
                    continue
                if seg_eval is None and need_seg:
                    seg_eval = InstanceSegEvaluator(device, img_hw=img_hw, include_yolo=bool(args.include_yolov8s))
                try:
                    rep = evaluate_mots_instance_seg(
                        dataset_key=ds_key,
                        data_root=droot,
                        mots_gt_dir=roots["kitti_mots"] if ds_key == "kitti_mots" else "",
                        out_dir=out_dir,
                        models_reg=models_reg,
                        seg_eval=seg_eval,
                        codec_name=cname,
                        codec=codec,
                        device=device,
                        img_hw=img_hw,
                        crfs=args.crfs,
                        gop_len=int(args.gop_len),
                        max_clips=eff_max_clips,
                    )
                except (urllib.error.URLError, TimeoutError, ConnectionError) as exc:
                    print(f"[Eval] Warning: {ds_key} GT download unavailable ({exc}); skipping {ds_key}.", flush=True)
                    rep = {
                        "schema_version": SCHEMA_VERSION,
                        "dataset": ds_key,
                        "codec": cname,
                        "status": "skipped",
                        "reason": f"{ds_key} MOTS GT download unavailable: {exc}",
                    }
                benchmarks[rep_key] = rep
                anchor_parity[rep_key] = check_anchor_parity(ds_key, cname, rep, ref_eval_dir)
                _atomic_write_json(rep_file, rep)
                write_summary_reports(out_dir, _build_master_summary())

    master = _build_master_summary()
    write_summary_reports(out_dir, master)
    return master


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="PreprocessingICM (Lu et al., IEEE TCSVT Dec. 2024) — T-SCOPE v4 Matched Baseline"
    )
    p.add_argument("--mode", type=str, default="both", choices=["train", "eval", "both"])
    p.add_argument("--out_dir", type=str, required=True)
    p.add_argument("--cache_dir", type=str, default="/tmp/vcm_preproc_icm_cache")

    # Dataset roots & auto-discovery
    p.add_argument("--auto_discover_datasets", action="store_true")
    p.add_argument("--search_roots", nargs="+", default=["/kaggle/input"])
    p.add_argument("--auto_download_davis", action="store_true")
    p.add_argument("--auto_download_mots_gt", action="store_true")
    p.add_argument("--mot17_root", type=str, default="")
    p.add_argument("--mot20_root", type=str, default="")
    p.add_argument("--kitti_root", type=str, default="")
    p.add_argument("--kitti_mots_root", type=str, default="")
    p.add_argument("--visdrone_root", type=str, default="")
    p.add_argument("--davis_root", type=str, default="")
    p.add_argument("--ua_detrac_root", type=str, default="")
    p.add_argument("--domain_weights_json", type=str, default="")

    # Training hyperparameters (matched 1-to-1 to tscope-v4 train_multidomain_colab.py)
    p.add_argument("--epochs", type=int, default=16)
    p.add_argument("--clips_per_epoch", type=int, default=1600)
    p.add_argument("--ste_start_epoch", type=int, default=7)
    p.add_argument("--batch_size", type=int, default=4)
    p.add_argument("--val_batch_size", type=int, default=4)
    p.add_argument("--max_val_clips_per_domain", type=int, default=24)
    p.add_argument("--val_every", type=int, default=2)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--weight_decay", type=float, default=1e-4)
    p.add_argument("--ema_decay", type=float, default=0.999)
    p.add_argument("--w_rate", type=float, default=4.0)
    p.add_argument("--beta_pre", type=float, default=0.5)
    p.add_argument("--w_task", type=float, default=1.0)
    p.add_argument("--bg_fpn_weight", type=float, default=0.15)
    p.add_argument("--fg_pix_weight", type=float, default=0.5)
    p.add_argument("--img_h", type=int, default=IMG_H)
    p.add_argument("--img_w", type=int, default=IMG_W)
    p.add_argument("--clip_len", type=int, default=TRAIN_CLIP_LEN)
    p.add_argument("--enable_x265_ste", action="store_true")
    p.add_argument("--x265_preset", type=str, default="ultrafast")
    p.add_argument("--use_pretrained_fpn", action="store_true", default=True)
    p.add_argument("--no_pretrained_fpn", dest="use_pretrained_fpn", action="store_false")
    p.add_argument("--grad_checkpoint", action="store_true")
    p.add_argument("--disable_amp", action="store_true")
    p.add_argument("--disable_bf16", action="store_true")
    p.add_argument("--num_workers", type=int, default=2)
    p.add_argument("--log_every", type=int, default=100)
    p.add_argument("--seed", type=int, default=2026)

    # Checkpoint resume & session time guard
    p.add_argument("--resume", action="store_true")
    p.add_argument("--resume_ckpt", type=str, default="")
    p.add_argument("--resume_search_dirs", nargs="*", default=["/kaggle/input"])
    p.add_argument("--max_train_hours", type=float, default=6.5)

    # Evaluation protocol (exact tscope-v4 parity)
    p.add_argument("--eval_ckpt", type=str, default="")
    p.add_argument("--datasets", nargs="+", default=list(DEFAULT_EVAL_DATASETS))
    p.add_argument("--codecs", nargs="+", default=["x265_ldp"])
    p.add_argument("--crfs", nargs="+", type=int, default=list(CRFS))
    p.add_argument("--gop_len", type=int, default=EVAL_GOP_LEN)
    p.add_argument("--max_clips", type=int, default=0, help="Override clip cap across all datasets (0 = tscope-v4 defaults)")
    p.add_argument("--include_yolov8s", action="store_true", default=True)
    p.add_argument("--no_yolov8s", dest="include_yolov8s", action="store_false")
    p.add_argument("--include_extra_detectors", action="store_true")
    p.add_argument("--run_mot", action="store_true", default=True)
    p.add_argument("--no_mot", dest="run_mot", action="store_false")
    p.add_argument("--fast_complexity", action="store_true")
    p.add_argument("--allow_synthetic_smoke", action="store_true")
    p.add_argument("--allow_untrained_eval", action="store_true")
    return p.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    args = parse_args(argv)
    roots = resolve_all_dataset_roots(args)
    train_res: Optional[Dict[str, Any]] = None
    best_ckpt: Optional[Path] = Path(args.eval_ckpt) if args.eval_ckpt else None

    if args.mode in ("train", "both"):
        train_res = train_preprocessing_icm(args, roots)
        best_ckpt = Path(train_res["best_ckpt"])

    if args.mode in ("eval", "both"):
        return evaluate_preprocessing_icm_suite(
            args,
            roots,
            ckpt_path=best_ckpt,
            train_summary=train_res,
        )
    return train_res or {}


if __name__ == "__main__":
    main()
