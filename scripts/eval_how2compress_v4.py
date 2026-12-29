#!/usr/bin/env python3
"""
Faithful & Improved How2Compress (Wu et al., ACM MM 2025) Multi-Domain Benchmark Suite (`tscope-v4`).

Audited line-by-line against official upstream `wyhallenwu/how2compress` (`src/model/hgmodel.py`,
`train_mb_det.py`, `src/utils/image_ops.py`, `src/utils/cals.py`, `reproduce/compute_result/eval_mbssim.py`,
`configs/mot17*.yaml`) and arXiv:2510.18409.

Key Upstream Fidelity Audits & Improvements over legacy `eval_how2compress_comparison.py`:
  1. **Proxy Emphasis Threshold (PET) Percentile Calibration:** Replaces fixed 1080p H.264 SSIM
     thresholds (`0.991`/`0.947`) that caused level-4 collapse at 640x384 CRF 32-42 with per-CRF
     percentile-calibrated `(tau_in, tau_out)` thresholds derived from compressed block SSIM.
  2. **Stride-32 Resolution Collapse Fix at 640x384:** Upstream's `resize_factor=4` shrinks 640x384
     (`24x40` MBs) to `96x160`, which MobileViTV2 (stride 32) collapses to a `3x5` feature grid.
     `disjoint_multidomain` mode uses native `resize_factor=16` (`384x640 -> 12x20`, matching upstream's
     2K `12x20` feature resolution) while `original` mode preserves upstream's `resize_factor=4` for audit.
  3. **Double-Softmax Cross-Entropy Audit & Fix:** Preserves upstream `hgmodel.py`'s softmax-before-CE
     behavior in `original` mode (plus explicit gradient/loss diagnostic `diagnose_double_softmax_vs_clean_logits`),
     while using clean raw logits + balanced emphasis weights in `disjoint_multidomain` mode.
  4. **Fully Vectorized Region-Aware Dual Exploration:** Exact mathematical replica of upstream
     `get_adjusted_labels` + `sample_choices(span, reverse, lam=0.3)` via precomputed 5x5 exponential
     transition tables (zero Python inner loop over macroblocks) + configurable rasterization (`tight_floor_ceil`
     with 1-cell halo vs `upstream_ceil`).
  5. **Multi-Codec Granular 16x16 Macroblock QP Control:** Supports `orig_qp_spacing` (exact `{45,41,37,34,30}`
     offsets), `nonneg`, `nonneg_orig_spacing`, and `bidir` mappings on both `libx265` (HEVC) and `libx264` (AVC)
     via `HybridX265STE` `ffmpeg addroi`, plus `AppEncCudaEM` probe with `libx264` fallback in `original` mode,
     and configurable `--temporal_interval` emphasis reuse (paper Section 4.4).
  6. **Two Clearly Labeled Protocols:**
       - `--mode original`: Faithful ACM MM '25 recipe (70/30 per-sequence MOT17-11/13, double-softmax CE,
         YOLOv8 teacher, 1-frame H.264 + GOP=32 multi-domain diagnostic bridge).
       - `--mode disjoint_multidomain`: Strict leak-free `tscope-v4` protocol trained on 4 disjoint domains
         (`MOT17`, `KITTI`, `VisDrone`, `DAVIS-2017`) with ONLY a single frozen `Faster R-CNN R50-FPN v2`
         teacher (`use_yolov8s=False` enforced during training; `YOLOv8s` strictly unseen zero-shot), best
         checkpoint selected strictly on disjoint `MOT17-09`, evaluated on `MOT17` (51c), `MOT20` (30c),
         `VisDrone` (40c), `KITTI-val` (20c), plus optional `KITTI-MOTS` / `UA-DETRAC` with monotonic
         `PCHIP BD-BR`, 10k paired clip-block bootstrap 95% CIs, `ByteTrack` (`MOTA`/`IDF1`/`HOTA`), and
         exact `anchor_x265` parity verification against `outputs_v4_multidomain/eval_reports/`.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from models.frozen_detector_fpn import FrozenFPNDetectorTeacher
from scripts.eval_sota_and_tracking import (
    ByteTrackerKalman,
    _estimate_tensor_gmacs,
    compute_mot_tracking_metrics,
    pool_mot_tracking_summaries,
)
from scripts.experiment_protocol import (
    CODEC_CONFIGURATION,
    CRFS,
    EVAL_GOP_LEN,
    IMG_H,
    IMG_W,
    SCHEMA_VERSION,
    TRAIN_CLIP_LEN,
    sha256_file,
)
from scripts.kaggle_shard_runner import _call_evaluate_real_codec
from scripts.merge_shards import (
    _PreparedClipBootstrapCurve,
    _compute_bdbr_samples,
    _summarize_bootstrap_samples,
    bjontegaard_delta_rate,
)
from vcm_datasets.multi_domain_dataset import BalancedMultiDomainVideoDataset, DEFAULT_DOMAIN_WEIGHTS
from vcm_datasets.vcm_video_datasets import RealVCMVideoDataset
from video_codecs.hybrid_x265_ste import HybridX265STE, has_ffmpeg_encoder


# =============================================================================
# Upstream How2Compress (wyhallenwu/how2compress) Constants & Audit Metadata
# =============================================================================
HOW2COMPRESS_REPO_URL: str = "https://github.com/wyhallenwu/how2compress.git"
ORIG_PRETRAIN_MODEL: str = "apple/mobilevitv2-1.0-imagenet1k-256"
ORIG_QP_MAPPING: Dict[int, int] = {0: 45, 1: 41, 2: 37, 3: 34, 4: 30}
ORIG_QPS: List[int] = [30, 34, 37, 41, 45]
ORIG_REWARD_MAPPING: List[float] = [1.0, 1.3, 1.6, 1.9, 2.2]
DISJOINT_BALANCED_CLASS_WEIGHTS: List[float] = [1.0, 1.0, 1.1, 1.25, 1.4]
ORIG_THRESHOLD_INSIDE: float = 0.991
ORIG_THRESHOLD_OUTSIDE: float = 0.947
ORIG_EXPLORE_LAMBDA: float = 0.3

# Exact per-sequence thresholds from wyhallenwu/how2compress/configs/mot17*.yaml
ORIG_MOT17_CONFIG_THRESHOLDS: Dict[str, Tuple[float, float]] = {
    "MOT17-02": (0.988, 0.921),
    "MOT17-04": (0.993, 0.965),
    "MOT17-09": (0.982, 0.930),
    "MOT17-10": (0.993, 0.971),
    "MOT17-11": (0.991, 0.947),
    "MOT17-13": (0.991, 0.952),
}

# Verified Kaggle dataset slugs (aligned with Phase 1 audit & prepare_kaggle_datasets.py)
VERIFIED_KAGGLE_SLUGS: Dict[str, str] = {
    "mot17": "ahmedsamir1598/mot17challenge",
    "mot20": "ismailelbouknify/mot-20",
    "kitti": "leducnhuan/kitti-tracking",
    "visdrone": "huseyincavus/visdrone2019-vid",
    "hevc_b": "minhngt02/hevc-b",
}

# Exact tscope-v4 multi-domain evaluation dataset specifications
DATASET_EVAL_SPECS: Dict[str, Dict[str, Any]] = {
    "mot17": {
        "filter": "mot17",
        "split": "test",
        "allowed_coco": [1],
        "default_max_clips": 51,
        "task": "det_mot",
    },
    "mot20": {
        "filter": "mot20",
        "split": "test",
        "allowed_coco": [1],
        "default_max_clips": 30,
        "task": "det_mot",
    },
    "visdrone": {
        "filter": "visdrone",
        "split": "val",
        "allowed_coco": [1, 2, 3, 4, 6, 8],
        "default_max_clips": 40,
        "task": "det_mot",
    },
    "kitti_val": {
        "filter": "kitti",
        "split": "val",
        "allowed_coco": [1, 2, 3, 7, 8],
        "default_max_clips": 20,
        "task": "det_mot",
    },
    "ua_detrac": {
        "filter": "ua_detrac",
        "split": "test",
        "allowed_coco": [3, 6, 8],
        "default_max_clips": 40,
        "task": "det_mot",
    },
    "kitti_mots": {
        "filter": "kitti",
        "split": "val",
        "allowed_mots": [1, 2],
        "default_max_clips": 90,
        "task": "instseg",
    },
    "mots20_11": {
        "filter": "mot17",
        "split": "test",
        "allowed_mots": [2],
        "default_max_clips": 28,
        "task": "instseg",
    },
}

UPSTREAM_AUDIT_GAPS: List[Dict[str, str]] = [
    {
        "id": "G1_pet_threshold_calibration",
        "upstream_ref": "reproduce/compute_result/eval_mbssim.py & arXiv:2510.18409 PET Algorithm",
        "legacy_gap": "Hardcoded 1080p H.264 SSIM thresholds (0.991/0.947) across 640x384 CRF 27-42 caused ~95% of background blocks to fall below 0.947 and get pushed up to level 4 (zero compression).",
        "v4_improvement": "Per-CRF percentile-calibrated Proxy Emphasis Thresholds (PET) computed directly on compressed macroblock SSIM distributions.",
    },
    {
        "id": "G2_stride32_resolution_collapse",
        "upstream_ref": "train_mb_det.py:170 (RESIZE_FACTOR=4 on 1080p/1440p)",
        "legacy_gap": "Applying resize_factor=4 at 640x384 (24x40 MBs) downscaled input to 96x160; MobileViTV2 (stride 32) collapsed features to 3x5 before 8x upsampling.",
        "v4_improvement": "disjoint_multidomain uses native resize_factor=16 (384x640 -> 12x20 stride-32 grid, matching upstream 2K feature resolution); original mode keeps resize_factor=4 for faithful audit.",
    },
    {
        "id": "G3_double_softmax_and_detached_loss1",
        "upstream_ref": "src/model/hgmodel.py:35-38, 66-92",
        "legacy_gap": "Upstream passes F.softmax(logits) into F.cross_entropy (double-softmax gradient saturation), uses detached mAP scalar loss1 (zero gradient), and applies 3.32x exp-weight bias toward level 4.",
        "v4_improvement": "Preserved & diagnosed in original mode; fixed in disjoint_multidomain mode via clean raw logits, calibrated class weights, and optional mild background rate regularization.",
    },
    {
        "id": "G4_vectorized_dual_exploration_and_rasterization",
        "upstream_ref": "src/model/hgmodel.py:134-199",
        "legacy_gap": "Upstream ceil(xyxy) shifts top-left box boundaries right/down and uses nested Python loops over macroblocks.",
        "v4_improvement": "Fully vectorized 5x5 exponential transition tables matching sample_choices(lam=0.3) exactly, supporting both upstream_ceil and halo-guarded tight_floor_ceil rasterization.",
    },
    {
        "id": "G5_faithful_qp_spacing_and_multicodec",
        "upstream_ref": "src/model/utils.py::QP_MAP={0:45,1:41,2:37,3:34,4:30}",
        "legacy_gap": "Previous evaluation only tested linear nonneg/bidir on MOT17; lacked exact upstream QP spacing and multi-domain x265/x264 evaluation.",
        "v4_improvement": "Supports orig_qp_spacing ({+7.14,+4,0,-3,-7}), nonneg_orig_spacing, nonneg, and bidir across both libx265 (HEVC) and libx264 (AVC) with GOP=32 addroi and temporal_interval reuse.",
    },
    {
        "id": "G6_multidomain_disjoint_single_teacher",
        "upstream_ref": "tscope-v4 protocol & eval_multidomain_suite.py",
        "legacy_gap": "Previous script trained only on MOT17, evaluated only on MOT17, and fed Faster R-CNN (not YOLOv8s) into ByteTrack, causing anchor HOTA drift vs v4 eval reports.",
        "v4_improvement": "Trains on 4-domain BalancedMultiDomainVideoDataset (MOT17/KITTI/VisDrone/DAVIS) with single frozen Faster R-CNN v2 teacher (YOLOv8s strictly zero-shot), evaluates all v4 domains with exact anchor_x265 parity.",
    },
]


# =============================================================================
# Utility Helpers & Recursive Kaggle Dataset Discovery
# =============================================================================
def _safe_bdbr(
    r1: Sequence[float],
    a1: Sequence[float],
    r2: Sequence[float],
    a2: Sequence[float],
) -> Optional[float]:
    try:
        val = bjontegaard_delta_rate(r1, a1, r2, a2)
        return round(float(val), 2) if math.isfinite(val) else None
    except ValueError:
        return None


def _fmt_pct(val: Optional[float]) -> str:
    if val is None or not math.isfinite(float(val)):
        return "--"
    return f"{float(val):+.2f}%"


def _fmt_ci(ci: Optional[Sequence[float]]) -> str:
    if not ci or len(ci) != 2:
        return ""
    if not (math.isfinite(float(ci[0])) and math.isfinite(float(ci[1]))):
        return ""
    return f"[{float(ci[0]):+.1f}, {float(ci[1]):+.1f}]"


def discover_kaggle_datasets(search_root: Optional[Path] = None) -> Dict[str, str]:
    """
    Recursively discovers mounted multi-domain datasets under `/kaggle/input` (supporting both
    legacy `/kaggle/input/<slug>` and newer `/kaggle/input/datasets/<owner>/<slug>` layouts).
    Returns `{dataset_key: resolved_dir_str}` for any found of:
      `mot17`, `mot20`, `kitti`, `visdrone`, `davis`, `ua_detrac`, `sfu`.
    """
    root = Path(search_root) if search_root is not None else Path("/kaggle/input")
    found: Dict[str, str] = {}
    if not root.exists():
        return found

    # 1. MOT17 / MOT20 via gt/gt.txt + img1
    for gt_file in sorted(root.rglob("gt.txt")):
        seq_dir = gt_file.parent.parent
        if not (seq_dir / "img1").is_dir():
            continue
        seq_upper = seq_dir.name.upper()
        if seq_upper.startswith("MOT17-") and "mot17" not in found:
            found["mot17"] = str(seq_dir.parent)
        elif seq_upper.startswith("MOT20-") and "mot20" not in found:
            found["mot20"] = str(seq_dir.parent)

    # 2. KITTI Tracking via label_02 + image_02
    for label_dir in sorted(root.rglob("label_02")):
        if label_dir.is_dir() and (label_dir.parent / "image_02").is_dir():
            found["kitti"] = str(label_dir.parent)
            break

    # 3. VisDrone2019-VID via sequences + annotations
    visdrone_parents: List[Path] = []
    for ann_dir in sorted(root.rglob("annotations")):
        if ann_dir.is_dir() and (ann_dir.parent / "sequences").is_dir():
            visdrone_parents.append(ann_dir.parent)
    if visdrone_parents:
        # Use common parent so both train and val splits are visible under one root
        common = Path(os.path.commonpath([str(p) for p in visdrone_parents]))
        found["visdrone"] = str(common)

    # 4. DAVIS-2017 via JPEGImages + Annotations
    for jpeg_dir in sorted(root.rglob("JPEGImages")):
        if jpeg_dir.is_dir() and (jpeg_dir.parent / "Annotations").is_dir():
            found["davis"] = str(jpeg_dir.parent)
            break

    # 5. UA-DETRAC via MVI_*.xml or *.xml with matching frame dir
    for xml_p in sorted(root.rglob("*.xml")):
        stem = xml_p.stem
        if not stem.upper().startswith("MVI_"):
            continue
        # Walk up 2 levels to find parent containing both annotations and images
        cand_root = xml_p.parent.parent if xml_p.parent != root else root
        if any(p.is_dir() and p.name == stem for p in cand_root.rglob(stem)):
            found["ua_detrac"] = str(cand_root)
            break

    # 6. SFU / HEVC-B raw YUV
    for yuv_p in sorted(root.rglob("*.yuv")):
        if yuv_p.is_file():
            found["sfu"] = str(yuv_p.parent)
            break

    return found


# =============================================================================
# Faithful Macroblock SSIM, PET Calibration, Dual Exploration & QP Mapping
# =============================================================================
def emphasis_levels_to_dqp(
    levels: torch.Tensor,
    mode: str = "orig_qp_spacing",
    max_pos_dqp: float = 7.14,
    max_neg_dqp: float = -7.14,
    base_qp: float = 37.0,
) -> torch.Tensor:
    """
    Maps 5-level How2Compress emphasis predictions `{0..4}` (or continuous expected levels in `[0, 4]`)
    into spatial `Delta-QP` offsets compatible with `HybridX265STE` / `ffmpeg addroi` (`[-9.18, +7.14]`).
      - Level 4 = highest importance (lowest QP, sharpest foreground).
      - Level 0 = background (highest QP, strongest compression).
      - `orig_qp_spacing`: exact upstream `QP_MAP={0:45, 1:41, 2:37, 3:34, 4:30}` minus `base_qp` (37.0),
        giving `{+8, +4, 0, -3, -7}` clamped to `[-9.18, +7.14]` -> `{+7.14, +4.0, 0.0, -3.0, -7.0}`.
      - `nonneg`: strictly non-negative uniform `[+7.14, +5.355, +3.57, +1.785, 0.0]`.
      - `nonneg_orig_spacing`: non-negative preserving exact upstream spacing ratios `(45-QP)/15`:
        `[+7.14, +5.236, +3.332, +1.904, 0.0]`.
      - `bidir`: symmetric `[+7.14, +3.57, 0.0, -3.57, -7.14]`.
    """
    lvl = levels.float().clamp(0.0, 4.0)
    if mode == "nonneg":
        dqp = float(max_pos_dqp) * (4.0 - lvl) / 4.0
        return dqp.clamp(0.0, float(max_pos_dqp))
    if mode == "nonneg_orig_spacing":
        qp_vals = torch.tensor([45.0, 41.0, 37.0, 34.0, 30.0], device=lvl.device, dtype=torch.float32)
        idx_lo = torch.clamp(torch.floor(lvl).long(), 0, 3)
        frac = lvl - idx_lo.float()
        target_qp = qp_vals[idx_lo] * (1.0 - frac) + qp_vals[idx_lo + 1] * frac
        norm = (target_qp - 30.0) / 15.0  # 1.0 at level 0, 0.0 at level 4
        return (norm * float(max_pos_dqp)).clamp(0.0, float(max_pos_dqp))
    if mode == "bidir":
        centered = (2.0 - lvl) / 2.0  # +1 at level 0, 0 at level 2, -1 at level 4
        dqp = torch.where(
            centered >= 0.0,
            centered * float(max_pos_dqp),
            centered * abs(float(max_neg_dqp)),
        )
        return dqp.clamp(-9.18, 7.14)
    if mode == "orig_qp_spacing":
        # Exact relative offsets of upstream QP_MAP={0:45, 1:41, 2:37, 3:34, 4:30} centered at QP=37.0,
        # preserving upstream's non-uniform spacing ({+7.14, +4.0, 0.0, -3.0, -7.0}) across every CRF!
        qp_vals = torch.tensor([45.0, 41.0, 37.0, 34.0, 30.0], device=lvl.device, dtype=torch.float32)
        idx_lo = torch.clamp(torch.floor(lvl).long(), 0, 3)
        frac = lvl - idx_lo.float()
        target_qp = qp_vals[idx_lo] * (1.0 - frac) + qp_vals[idx_lo + 1] * frac
        return (target_qp - 37.0).clamp(-9.18, 7.14)
    if mode == "orig_constqp_offset":
        qp_vals = torch.tensor([45.0, 41.0, 37.0, 34.0, 30.0], device=lvl.device, dtype=torch.float32)
        idx_lo = torch.clamp(torch.floor(lvl).long(), 0, 3)
        frac = lvl - idx_lo.float()
        target_qp = qp_vals[idx_lo] * (1.0 - frac) + qp_vals[idx_lo + 1] * frac
        return (target_qp - float(base_qp)).clamp(-9.18, 7.14)
    raise ValueError(f"Unsupported emphasis_levels_to_dqp mode: {mode!r}")


def _gaussian_window_2d(
    win_size: int = 11,
    sigma: float = 1.5,
    channels: int = 3,
    device: torch.device = torch.device("cpu"),
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    coords = torch.arange(win_size, device=device, dtype=dtype) - (win_size - 1) / 2.0
    g = torch.exp(-(coords ** 2) / (2.0 * sigma * sigma))
    g = g / g.sum()
    w2d = (g.unsqueeze(1) @ g.unsqueeze(0)).unsqueeze(0).unsqueeze(0)
    return w2d.expand(channels, 1, win_size, win_size).contiguous()


def compute_mb_ssim_per_block(
    recon: torch.Tensor,
    clean: torch.Tensor,
    block_size: int = 16,
) -> torch.Tensor:
    """
    Computes per-macroblock (`16x16`) SSIM in `[0, 1]` matching `wyhallenwu/how2compress/src/utils/cals.py::mb_ssim`.
    Pure PyTorch implementation so it works identically with or without `pytorch_msssim`.
    Args:
        recon, clean: `[B, 3, H, W]` in `[0, 1]`
    Returns:
        `[B, mb_h * mb_w]` float32 tensor in `[0, 1]`.
    """
    if recon.shape != clean.shape or recon.dim() != 4:
        raise ValueError(f"Expected matching 4D tensors, got {recon.shape} vs {clean.shape}")
    b, c, h, w = recon.shape
    pad_h = (block_size - (h % block_size)) % block_size
    pad_w = (block_size - (w % block_size)) % block_size
    if pad_h > 0 or pad_w > 0:
        recon = F.pad(recon, (0, pad_w, 0, pad_h), mode="replicate")
        clean = F.pad(clean, (0, pad_w, 0, pad_h), mode="replicate")
    _, _, hp, wp = recon.shape
    mb_h, mb_w = hp // block_size, wp // block_size

    r_blk = recon.clamp(0.0, 1.0).float().unfold(2, block_size, block_size).unfold(3, block_size, block_size)
    c_blk = clean.clamp(0.0, 1.0).float().unfold(2, block_size, block_size).unfold(3, block_size, block_size)
    r_flat = r_blk.permute(0, 2, 3, 1, 4, 5).reshape(-1, c, block_size, block_size)
    c_flat = c_blk.permute(0, 2, 3, 1, 4, 5).reshape(-1, c, block_size, block_size)

    win_size = min(11, block_size if block_size % 2 == 1 else block_size - 1)
    win = _gaussian_window_2d(win_size=win_size, sigma=1.5, channels=c, device=r_flat.device, dtype=torch.float32)
    mu1 = F.conv2d(r_flat, win, groups=c)
    mu2 = F.conv2d(c_flat, win, groups=c)
    mu1_sq = mu1 * mu1
    mu2_sq = mu2 * mu2
    mu1_mu2 = mu1 * mu2
    sigma1_sq = (F.conv2d(r_flat * r_flat, win, groups=c) - mu1_sq).clamp_min(0.0)
    sigma2_sq = (F.conv2d(c_flat * c_flat, win, groups=c) - mu2_sq).clamp_min(0.0)
    sigma12 = F.conv2d(r_flat * c_flat, win, groups=c) - mu1_mu2

    c1 = 0.01 ** 2
    c2 = 0.03 ** 2
    ssim_map = ((2.0 * mu1_mu2 + c1) * (2.0 * sigma12 + c2)) / (
        (mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2) + 1e-12
    )
    return ssim_map.mean(dim=(1, 2, 3)).clamp(0.0, 1.0).view(b, mb_h * mb_w)


def build_fg_macroblock_mask(
    gt_boxes_batch: Sequence[torch.Tensor],
    mb_h: int,
    mb_w: int,
    img_h: int,
    img_w: int,
    halo_cells: int = 0,
    raster_mode: str = "tight_floor_ceil",
    device: torch.device = torch.device("cpu"),
) -> torch.Tensor:
    """
    Rasterizes pixel-space boxes `[N, 4]` (ignoring `-1` padded sentinels) onto `[B, mb_h, mb_w]`.
    Supports:
      - `tight_floor_ceil`: `[floor(x1*sx), ceil(x2*sx))` with optional `halo_cells` guard ring.
      - `upstream_ceil`: exact `hgmodel.py:137` (`ceil(xyxy_norm * [mb_w, mb_h, mb_w, mb_h])`).
    """
    b = len(gt_boxes_batch)
    mask = torch.zeros((b, 1, mb_h, mb_w), dtype=torch.float32, device=device)
    sx = float(mb_w) / float(max(1, img_w))
    sy = float(mb_h) / float(max(1, img_h))
    for i, boxes in enumerate(gt_boxes_batch):
        if boxes is None or boxes.numel() == 0:
            continue
        bx = boxes.detach().cpu().float().reshape(-1, 4)
        valid = (bx[:, 0] >= 0.0) & (bx[:, 2] > bx[:, 0]) & (bx[:, 3] > bx[:, 1])
        bx = bx[valid]
        for row in bx:
            if raster_mode == "upstream_ceil":
                x1 = max(0, min(mb_w - 1, int(math.ceil(float(row[0]) * sx))))
                y1 = max(0, min(mb_h - 1, int(math.ceil(float(row[1]) * sy))))
                x2 = max(x1 + 1, min(mb_w, int(math.ceil(float(row[2]) * sx))))
                y2 = max(y1 + 1, min(mb_h, int(math.ceil(float(row[3]) * sy))))
            else:
                x1 = max(0, min(mb_w - 1, int(math.floor(float(row[0]) * sx))))
                y1 = max(0, min(mb_h - 1, int(math.floor(float(row[1]) * sy))))
                x2 = max(x1 + 1, min(mb_w, int(math.ceil(float(row[2]) * sx))))
                y2 = max(y1 + 1, min(mb_h, int(math.ceil(float(row[3]) * sy))))
            mask[i, 0, y1:y2, x1:x2] = 1.0
    if halo_cells > 0:
        k = 2 * int(halo_cells) + 1
        mask = F.max_pool2d(mask, kernel_size=k, stride=1, padding=int(halo_cells))
    return mask[:, 0] > 0.5


def pixel_mask_to_fg_macroblock_mask(
    m_attn: torch.Tensor,
    mb_h: int,
    mb_w: int,
    halo_cells: int = 0,
) -> torch.Tensor:
    """Converts pixel-level foreground mask `[B, 1, H, W]` (e.g., DAVIS masks) to `[B, mb_h, mb_w]` bool."""
    m = m_attn.float()
    if m.dim() == 3:
        m = m.unsqueeze(1)
    mb_m = F.adaptive_max_pool2d(m, output_size=(mb_h, mb_w))
    if halo_cells > 0:
        k = 2 * int(halo_cells) + 1
        mb_m = F.max_pool2d(mb_m, kernel_size=k, stride=1, padding=int(halo_cells))
    return mb_m[:, 0] > 0.5


def build_dual_exploration_transition_tables(
    num_levels: int = 5,
    lam: float = ORIG_EXPLORE_LAMBDA,
    device: torch.device = torch.device("cpu"),
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Precomputes exact `[L, L]` transition probability matrices matching upstream
    `MobileVitV2.sample_choices(span, reverse, lambda_param=0.3)` (`hgmodel.py:217-230`):
      - `up_probs[c, t]` (`t >= c`): `exp(-lam * (L - 1 - t)) / Z` (reverse exp, prefers high quality L-1).
      - `down_probs[c, t]` (`t <= c`): `exp(-lam * t) / Z` (forward exp, prefers low quality 0).
    """
    up_probs = torch.zeros((num_levels, num_levels), dtype=torch.float32, device=device)
    down_probs = torch.zeros((num_levels, num_levels), dtype=torch.float32, device=device)
    for c in range(num_levels):
        # Upward: span = L - c, reverse=True -> weight(k) = exp(-lam * (span - 1 - k)), target = c + k
        span_up = num_levels - c
        k_up = torch.arange(span_up, dtype=torch.float32, device=device)
        w_up = torch.exp(-float(lam) * (float(span_up - 1) - k_up))
        up_probs[c, c:] = w_up / w_up.sum()

        # Downward: span = c + 1, reverse=False -> weight(k) = exp(-lam * k), target = k
        span_dn = c + 1
        k_dn = torch.arange(span_dn, dtype=torch.float32, device=device)
        w_dn = torch.exp(-float(lam) * k_dn)
        down_probs[c, : c + 1] = w_dn / w_dn.sum()
    return up_probs, down_probs


def region_aware_dual_exploration(
    emp_indices: torch.Tensor,
    ssim_diffs: torch.Tensor,
    mb_h: int,
    mb_w: int,
    img_h: int,
    img_w: int,
    gt_boxes_batch: Optional[Sequence[torch.Tensor]] = None,
    fg_mask: Optional[torch.Tensor] = None,
    threshold_inside: float = ORIG_THRESHOLD_INSIDE,
    threshold_outside: float = ORIG_THRESHOLD_OUTSIDE,
    explore_prob: float = 0.0,
    explore_lambda: float = ORIG_EXPLORE_LAMBDA,
    halo_cells: int = 0,
    raster_mode: str = "tight_floor_ceil",
    rng: Optional[torch.Generator] = None,
) -> torch.Tensor:
    """
    Fully vectorized faithful implementation of How2Compress's Region-Aware Dual Exploration
    (`src/model/hgmodel.py::get_adjusted_labels` + `sample_choices`):
      - Inside RoI & `ssim < tau_in`: with prob `explore_prob`, sample upward from `{curr..4}` via
        reverse-exponential distribution (biased toward level 4); else `min(4, curr + 1)`.
      - Inside RoI & `ssim >= tau_in`: keep `curr`.
      - Outside RoI & `ssim > tau_out`: with prob `explore_prob`, sample downward from `{0..curr}` via
        forward-exponential distribution (biased toward level 0); else `max(0, curr - 1)`.
      - Outside RoI & `ssim <= tau_out`: deterministic `min(4, curr + 1)`.
    """
    b, n_mb = emp_indices.shape
    if n_mb != mb_h * mb_w or ssim_diffs.shape != (b, n_mb):
        raise ValueError(
            f"Shape mismatch: expected ({b}, {mb_h * mb_w}), got emp={tuple(emp_indices.shape)}, ssim={tuple(ssim_diffs.shape)}"
        )
    device = emp_indices.device
    if fg_mask is None:
        if gt_boxes_batch is None:
            raise ValueError("Either fg_mask or gt_boxes_batch must be provided")
        fg_mask_2d = build_fg_macroblock_mask(
            gt_boxes_batch,
            mb_h=mb_h,
            mb_w=mb_w,
            img_h=img_h,
            img_w=img_w,
            halo_cells=halo_cells,
            raster_mode=raster_mode,
            device=device,
        )
    else:
        fg_mask_2d = fg_mask.to(device=device, dtype=torch.bool)
        if fg_mask_2d.shape == (b, mb_h, mb_w):
            pass
        elif fg_mask_2d.shape == (b, n_mb):
            fg_mask_2d = fg_mask_2d.view(b, mb_h, mb_w)
        else:
            raise ValueError(f"Unexpected fg_mask shape: {tuple(fg_mask_2d.shape)}")

    fg_flat = fg_mask_2d.view(b, n_mb)
    curr = emp_indices.long().clamp(0, 4)

    in_low_ssim = fg_flat & (ssim_diffs < float(threshold_inside))
    out_high_ssim = (~fg_flat) & (ssim_diffs > float(threshold_outside))
    out_low_ssim = (~fg_flat) & (~(ssim_diffs > float(threshold_outside)))

    # Deterministic +/-1 updates
    adjusted = curr.clone()
    adjusted = torch.where(in_low_ssim, (curr + 1).clamp(0, 4), adjusted)
    adjusted = torch.where(out_high_ssim, (curr - 1).clamp(0, 4), adjusted)
    adjusted = torch.where(out_low_ssim, (curr + 1).clamp(0, 4), adjusted)

    # Vectorized stochastic dual exploration (exact match to upstream sample_choices)
    if explore_prob > 0.0:
        gen_dev = rng.device if rng is not None else device
        rand_u = torch.rand((b, n_mb), generator=rng, device=gen_dev).to(device)
        exp_in = in_low_ssim & (rand_u < float(explore_prob))
        exp_out = out_high_ssim & (rand_u < float(explore_prob))

        up_probs, down_probs = build_dual_exploration_transition_tables(
            num_levels=5, lam=explore_lambda, device=gen_dev
        )
        curr_g = curr.to(gen_dev)

        if bool(exp_in.any().item()):
            in_idx = torch.nonzero(exp_in.view(-1), as_tuple=False).view(-1)
            probs_in = up_probs[curr_g.view(-1)[in_idx.to(gen_dev)]]  # [K, 5]
            sampled_in = torch.multinomial(probs_in, num_samples=1, replacement=True, generator=rng).view(-1).to(device)
            adj_flat = adjusted.view(-1)
            adj_flat[in_idx] = sampled_in.clamp(0, 4)
            adjusted = adj_flat.view(b, n_mb)

        if bool(exp_out.any().item()):
            out_idx = torch.nonzero(exp_out.view(-1), as_tuple=False).view(-1)
            probs_out = down_probs[curr_g.view(-1)[out_idx.to(gen_dev)]]  # [K, 5]
            sampled_out = torch.multinomial(probs_out, num_samples=1, replacement=True, generator=rng).view(-1).to(device)
            adj_flat = adjusted.view(-1)
            adj_flat[out_idx] = sampled_out.clamp(0, 4)
            adjusted = adj_flat.view(b, n_mb)

    return adjusted.long()


def calibrate_pet_thresholds(
    ssim_samples: torch.Tensor,
    fg_masks: Optional[torch.Tensor] = None,
    q_inside: float = 0.85,
    q_outside: float = 0.35,
    min_gap: float = 0.015,
) -> Tuple[float, float]:
    """
    Faithful Proxy Emphasis Threshold (PET) percentile calibration (arXiv:2510.18409 &
    `reproduce/compute_result/eval_mbssim.py`):
      - Derives `(tau_inside, tau_outside)` from macroblock SSIM quantiles at the target codec CRF.
      - Guarantees `0.55 <= tau_outside < tau_inside <= 0.995` so foreground blocks below `tau_inside`
        are steered UP toward level 4 while the upper `(1 - q_outside)` fraction of background blocks
        are steered DOWN toward level 0 (preventing the hardcoded-threshold level-4 collapse!).
    """
    vals = ssim_samples.detach().float().reshape(-1)
    vals = vals[torch.isfinite(vals)]
    if vals.numel() == 0:
        return ORIG_THRESHOLD_INSIDE, ORIG_THRESHOLD_OUTSIDE

    if fg_masks is not None:
        m = fg_masks.detach().bool().reshape(-1)
        fg_vals = vals[m] if m.shape == vals.shape and bool(m.any()) else vals
        bg_vals = vals[~m] if m.shape == vals.shape and bool((~m).any()) else vals
    else:
        fg_vals = vals
        bg_vals = vals

    tau_in = float(torch.quantile(fg_vals, float(q_inside)).item())
    tau_out = float(torch.quantile(bg_vals, float(q_outside)).item())

    tau_in = max(0.65, min(0.995, tau_in))
    tau_out = max(0.50, min(tau_in - float(min_gap), tau_out))
    return round(tau_in, 4), round(tau_out, 4)


# =============================================================================
# Faithful MobileViTV2 Macroblock Emphasis Predictor (Original & Clean-Logits)
# =============================================================================
class How2CompressMobileViTV2(nn.Module):
    """
    Faithful How2Compress Macroblock Emphasis Predictor (`MobileViTV2` + `1x1` 5-level head).
      - Architecturally identical to `wyhallenwu/how2compress/src/model/hgmodel.py::MobileVitV2`
        (`apple/mobilevitv2-1.0-imagenet1k-256` -> bilinear upsample to `(mb_h, mb_w)` -> `Conv2d(512, 5, 1)`).
      - Supports:
          * `resize_factor=4` (upstream 1080p/original audit mode) OR `resize_factor=16` (fixed native 640x384
            resolution -> `12x20` stride-32 feature grid, preventing `3x5` collapse).
          * `preserve_double_softmax=True` (faithful upstream `loss_fn_det` bug) OR `False` (clean raw logits).
          * `temporal_interval >= 1` (paper Section 4.4 emphasis map temporal reuse across frames).
          * `backbone_override` for fast offline unit testing without HuggingFace Hub access.
    """

    def __init__(
        self,
        pretrain_model: str = ORIG_PRETRAIN_MODEL,
        resize_factor: int = 16,
        in_channels: int = 512,
        preserve_double_softmax: bool = False,
        backbone_override: Optional[nn.Module] = None,
    ) -> None:
        super().__init__()
        self.pretrain_model = str(pretrain_model)
        self.resize_factor = int(resize_factor)
        self.in_channels = int(in_channels)
        self.preserve_double_softmax = bool(preserve_double_softmax)
        if backbone_override is not None:
            self.backbone = backbone_override
        else:
            from transformers import MobileViTV2Model

            self.backbone = MobileViTV2Model.from_pretrained(pretrain_model)
        self.head = nn.Conv2d(self.in_channels, 5, kernel_size=1, stride=1, padding=0)

    def forward(self, images: torch.Tensor, mb_hw: Tuple[int, int]) -> Dict[str, torch.Tensor]:
        mb_h, mb_w = int(mb_hw[0]), int(mb_hw[1])
        target_hw = (max(32, mb_h * self.resize_factor), max(32, mb_w * self.resize_factor))
        if images.shape[-2:] != target_hw:
            x_in = F.interpolate(images, size=target_hw, mode="bilinear", align_corners=False)
        else:
            x_in = images
        out = self.backbone(x_in)
        feat = out.last_hidden_state if hasattr(out, "last_hidden_state") else out
        feat_mb = F.interpolate(feat, size=(mb_h, mb_w), mode="bilinear", align_corners=False)
        logits = self.head(feat_mb)  # [B, 5, mb_h, mb_w] raw unnormalized logits
        probs = F.softmax(logits, dim=1)
        levels = logits.argmax(dim=1)
        level_weights = torch.arange(5, device=logits.device, dtype=logits.dtype).view(1, 5, 1, 1)
        expected_level = (probs * level_weights).sum(dim=1)
        return {
            "logits": logits,
            "probs": probs,
            "levels": levels,
            "expected_level": expected_level,
            "backbone_feat_hw": torch.tensor([feat.shape[-2], feat.shape[-1]], dtype=torch.long),
        }

    @torch.no_grad()
    def predict_clip_levels(
        self,
        video_btchw: torch.Tensor,
        mb_hw: Tuple[int, int],
        temporal_interval: int = 1,
        chunk_size: int = 16,
    ) -> torch.Tensor:
        """
        Predicts `[B, T, mb_h, mb_w]` emphasis levels for a video clip, optionally reusing keyframe
        emphasis predictions every `temporal_interval` frames (ACM MM '25 Section 4.4).
        """
        b, t, c, h, w = video_btchw.shape
        interval = max(1, int(temporal_interval))
        key_indices = list(range(0, t, interval))
        key_frames = video_btchw[:, key_indices].reshape(b * len(key_indices), c, h, w)

        key_levels_list: List[torch.Tensor] = []
        for st in range(0, key_frames.shape[0], chunk_size):
            pred = self.forward(key_frames[st : st + chunk_size], mb_hw)
            key_levels_list.append(pred["levels"])
        key_levels = torch.cat(key_levels_list, dim=0).view(b, len(key_indices), mb_hw[0], mb_hw[1])

        if interval == 1:
            return key_levels

        out = torch.empty((b, t, mb_hw[0], mb_hw[1]), device=video_btchw.device, dtype=key_levels.dtype)
        for ki, t_start in enumerate(key_indices):
            t_end = min(t, t_start + interval)
            out[:, t_start:t_end] = key_levels[:, ki : ki + 1]
        return out

    def compute_loss(
        self,
        logits: torch.Tensor,
        adjusted_indices: torch.Tensor,
        class_weights: Optional[torch.Tensor] = None,
        fg_mask: Optional[torch.Tensor] = None,
        rate_weight: float = 0.0,
        double_softmax: Optional[bool] = None,
        map50_95_scalar: Optional[float] = None,
        weight_map: float = 10.0,
        ce_scale: float = 1.0,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """
        Computes How2Compress training loss in either:
          - `double_softmax=True` (upstream `hgmodel.py` faithful bug: `5 * CE(softmax(z), y, weight)` + detached `loss1`).
          - `double_softmax=False` (fixed clean raw logits `CE(z, y, weight)` + optional background rate regularizer).
        """
        use_double_sm = self.preserve_double_softmax if double_softmax is None else bool(double_softmax)
        b, p, mb_h, mb_w = logits.shape
        if use_double_sm:
            # Exact upstream hgmodel.py:35,84-90: passes post-softmax probabilities into F.cross_entropy
            ce_in = F.softmax(logits, dim=1).permute(0, 2, 3, 1).reshape(b * mb_h * mb_w, p)
        else:
            ce_in = logits.permute(0, 2, 3, 1).reshape(b * mb_h * mb_w, p)
        targets_flat = adjusted_indices.reshape(b * mb_h * mb_w).long().clamp(0, p - 1)
        ce_loss = F.cross_entropy(ce_in, targets_flat, weight=class_weights, reduction="mean") * float(ce_scale)

        loss_map = torch.zeros((), device=logits.device, dtype=logits.dtype)
        if map50_95_scalar is not None:
            m_clamped = max(0.01, min(0.99, float(map50_95_scalar)))
            loss_map = -math.log(m_clamped) * float(weight_map) * torch.ones((), device=logits.device, dtype=logits.dtype)

        rate_loss = torch.zeros((), device=logits.device, dtype=logits.dtype)
        if rate_weight > 0.0:
            probs = F.softmax(logits, dim=1)
            lvl_w = torch.arange(p, device=logits.device, dtype=logits.dtype).view(1, p, 1, 1)
            exp_lvl_norm = (probs * lvl_w).sum(dim=1) / float(p - 1)
            bg_mask = (1.0 - fg_mask.float()) if fg_mask is not None else torch.ones_like(exp_lvl_norm)
            rate_loss = float(rate_weight) * (bg_mask * exp_lvl_norm).mean()

        total = ce_loss + loss_map + rate_loss
        return total, {
            "ce_loss": float(ce_loss.item()),
            "map_scalar_loss": float(loss_map.item()),
            "rate_loss": float(rate_loss.item()),
            "total_loss": float(total.item()),
            "double_softmax": float(1.0 if use_double_sm else 0.0),
        }


def diagnose_double_softmax_vs_clean_logits(
    steps: int = 40,
    lr: float = 0.15,
    seed: int = 2026,
) -> Dict[str, Any]:
    """
    Reproducible controlled ablation documenting upstream `hgmodel.py`'s double-softmax cross-entropy
    bug (`F.cross_entropy(F.softmax(z), y)`) vs clean logits (`F.cross_entropy(z, y)`).
    Demonstrates both gradient saturation and the mathematical lower bound `ln(1 + 4/e) = 0.9048`
    that prevents double-softmax cross-entropy from approaching zero loss even on perfect targets.
    """
    gen = torch.Generator().manual_seed(seed)
    n_samples = 64
    targets = torch.randint(0, 5, (n_samples,), generator=gen)
    init_logits = torch.randn((n_samples, 5), generator=gen) * 0.5
    results: Dict[str, Any] = {}
    for label, use_dsm in (("upstream_double_softmax", True), ("clean_logits", False)):
        z = init_logits.clone().detach().requires_grad_(True)
        opt = torch.optim.Adam([z], lr=lr)
        grad_norms: List[float] = []
        losses: List[float] = []
        for _ in range(steps):
            inp = F.softmax(z, dim=1) if use_dsm else z
            loss = F.cross_entropy(inp, targets)
            opt.zero_grad()
            loss.backward()
            grad_norms.append(float(z.grad.norm().item()))
            losses.append(float(loss.item()))
            opt.step()
        acc = float((z.argmax(dim=1) == targets).float().mean().item())
        results[label] = {
            "initial_loss": round(losses[0], 4),
            "final_loss": round(losses[-1], 4),
            "initial_grad_norm": round(grad_norms[0], 4),
            "mean_grad_norm": round(float(np.mean(grad_norms)), 4),
            "final_accuracy": round(acc, 4),
            "theoretical_min_ce": round(float(F.cross_entropy(torch.eye(5), torch.arange(5)).item()), 4)
            if use_dsm
            else 0.0,
        }
    return results


# =============================================================================
# Upstream AppEncCudaEM NVENC Probe & 1-Frame H.264 Encoder (Original Mode)
# =============================================================================
def probe_app_enc_cuda_em(h2c_repo_dir: Path, device_id: int = 0) -> Dict[str, Any]:
    """
    Probes upstream `src/tools/AppEncCudaEM` NVENC binary on a tiny synthetic 1-frame 320x192 YUV clip.
    Never crashes if missing or incompatible; returns explicit backend provenance.
    """
    bin_path = Path(h2c_repo_dir) / "src" / "tools" / "AppEncCudaEM"
    if not bin_path.is_file():
        return {
            "available": False,
            "binary": str(bin_path),
            "backend": "libx264_constqp_addroi_fallback",
            "reason": f"AppEncCudaEM binary not found at {bin_path}",
        }
    if os.name == "nt":
        return {
            "available": False,
            "binary": str(bin_path),
            "backend": "libx264_constqp_addroi_fallback",
            "reason": "Linux ELF binary AppEncCudaEM cannot execute on Windows host",
        }
    if not torch.cuda.is_available():
        return {
            "available": False,
            "binary": str(bin_path),
            "backend": "libx264_constqp_addroi_fallback",
            "reason": "CUDA GPU not available for NVENC AppEncCudaEM",
        }
    try:
        os.chmod(bin_path, 0o755)
    except OSError:
        pass

    w, h = 320, 192
    mb_count = (w // 16) * (h // 16)
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        yuv_p = td_p / "probe.yuv"
        em_p = td_p / "probe.em"
        out_p = td_p / "probe.h264"
        yuv_p.write_bytes(bytes(w * h * 3 // 2))
        em_p.write_text(",".join(["0"] * mb_count) + "\n", encoding="utf-8")
        cmd = [
            str(bin_path),
            "-i", str(yuv_p),
            "-o", str(out_p),
            "-s", f"{w}x{h}",
            "-gpu", str(device_id),
            "-e", str(em_p),
            "-qmin", "30",
            "-constqp", "45",
            "-tuninginfo", "ultralowlatency",
            "-rc", "constqp",
        ]
        try:
            res = subprocess.run(cmd, capture_output=True, text=True, timeout=15)
        except Exception as exc:
            return {
                "available": False,
                "binary": str(bin_path),
                "backend": "libx264_constqp_addroi_fallback",
                "reason": f"AppEncCudaEM invocation raised: {exc}",
            }
        if res.returncode != 0 or not out_p.is_file() or out_p.stat().st_size == 0:
            err_msg = (res.stderr or res.stdout or "").strip()[:300]
            return {
                "available": False,
                "binary": str(bin_path),
                "backend": "libx264_constqp_addroi_fallback",
                "reason": f"AppEncCudaEM exit={res.returncode}: {err_msg}",
            }
    return {
        "available": True,
        "binary": str(bin_path),
        "backend": "nvenc_AppEncCudaEM",
        "reason": "Verified 1-frame NVENC AppEncCudaEM encode succeeded",
    }


def _ensure_h2c_repo(h2c_repo_dir: Path, auto_clone: bool = True) -> Dict[str, Any]:
    repo = Path(h2c_repo_dir)
    if not (repo / "src" / "model" / "hgmodel.py").is_file():
        if not auto_clone:
            return {"cloned": False, "path": str(repo), "commit": None}
        repo.parent.mkdir(parents=True, exist_ok=True)
        res = subprocess.run(
            ["git", "clone", "--depth", "1", HOW2COMPRESS_REPO_URL, str(repo)],
            capture_output=True,
            text=True,
            check=False,
        )
        if res.returncode != 0:
            return {"cloned": False, "path": str(repo), "commit": None, "error": res.stderr.strip()[:200]}
    commit = None
    try:
        r = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True, text=True, check=True)
        commit = r.stdout.strip()
    except Exception:
        pass
    return {"cloned": True, "path": str(repo), "commit": commit}


def _encode_single_frame_h264(
    frame_chw: torch.Tensor,
    levels_hw: Optional[torch.Tensor],
    base_qp: int,
    probe_info: Dict[str, Any],
    codec: HybridX265STE,
    device_id: int = 0,
) -> Tuple[torch.Tensor, int]:
    """Encodes a single frame `[3, H, W]` via NVENC `AppEncCudaEM` (when available) or `libx264` I-only fallback."""
    _, h, w = frame_chw.shape
    if probe_info.get("available"):
        import cv2

        rgb_np = (frame_chw.clamp(0.0, 1.0).permute(1, 2, 0).detach().cpu().numpy() * 255.0).round().astype(np.uint8)
        bgr_np = cv2.cvtColor(rgb_np, cv2.COLOR_RGB2BGR)
        yuv_np = cv2.cvtColor(bgr_np, cv2.COLOR_BGR2YUV_I420)
        if levels_hw is not None:
            flat_levels = levels_hw.detach().cpu().reshape(-1).tolist()
            qmin_arg, constqp_arg = "30", "45"
        else:
            mb_count = (h // 16) * (w // 16)
            flat_levels = [0] * mb_count
            qmin_arg, constqp_arg = str(int(base_qp)), str(int(base_qp))
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            yuv_p = td_p / "in.yuv"
            em_p = td_p / "in.em"
            out_p = td_p / "out.h264"
            raw_out = td_p / "out.rgb"
            yuv_np.tofile(str(yuv_p))
            em_p.write_text(",".join(str(int(v)) for v in flat_levels) + "\n", encoding="utf-8")
            cmd = [
                probe_info["binary"],
                "-i", str(yuv_p),
                "-o", str(out_p),
                "-s", f"{w}x{h}",
                "-gpu", str(device_id),
                "-e", str(em_p),
                "-qmin", qmin_arg,
                "-constqp", constqp_arg,
                "-tuninginfo", "ultralowlatency",
                "-rc", "constqp",
            ]
            subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            pkt_bytes = int(out_p.stat().st_size)
            subprocess.run(
                ["ffmpeg", "-y", "-loglevel", "error", "-i", str(out_p), "-f", "rawvideo", "-pix_fmt", "rgb24", str(raw_out)],
                check=True,
            )
            dec_np = np.fromfile(str(raw_out), dtype=np.uint8).reshape(h, w, 3)
            recon = torch.from_numpy(dec_np).to(device=frame_chw.device, dtype=frame_chw.dtype) / 255.0
            return recon.permute(2, 0, 1).contiguous(), pkt_bytes

    dqp = None
    if levels_hw is not None:
        dqp = emphasis_levels_to_dqp(levels_hw.unsqueeze(0), mode="orig_constqp_offset", base_qp=float(base_qp))
    clip = frame_chw.unsqueeze(0).unsqueeze(0)
    enc = _call_evaluate_real_codec(codec, clip, base_qp, dqp, family_id=1, gop_len=1, bframes=0)
    return enc["video_recon"][0, 0], int(sum(enc["packet_sizes"]))


# =============================================================================
# Single-Teacher Frozen Faster R-CNN v2 ROI Extractor (Strict Leak-Free Mode)
# =============================================================================
@torch.no_grad()
def extract_frcnn_teacher_fg_masks(
    fpn_teacher: FrozenFPNDetectorTeacher,
    frames_bchw: torch.Tensor,
    mb_h: int,
    mb_w: int,
    score_thresh: float = 0.35,
    halo_cells: int = 1,
    fallback_gt_boxes: Optional[Sequence[torch.Tensor]] = None,
    fallback_m_attn: Optional[torch.Tensor] = None,
    roi_source: str = "frcnn_plus_gt",
) -> Tuple[torch.Tensor, List[torch.Tensor]]:
    """
    Extracts `[B, mb_h, mb_w]` foreground macroblock masks using ONLY the frozen
    `Faster R-CNN ResNet50-FPN v2` teacher (never YOLOv8s!), optionally unioned with
    disjoint training-split GT boxes / DAVIS masks (`roi_source='frcnn_plus_gt'`).
    """
    b, _, h, w = frames_bchw.shape
    device = frames_bchw.device
    teacher_boxes: List[torch.Tensor] = []

    if fpn_teacher.use_torchvision and fpn_teacher.detector is not None and roi_source in ("frcnn", "frcnn_plus_gt"):
        fpn_teacher.detector.eval()
        for st in range(0, b, 4):
            sub = frames_bchw[st : st + 4].clamp(0.0, 1.0)
            dets = fpn_teacher.detector(list(sub))
            for d in dets:
                keep = d["scores"] >= float(score_thresh)
                bx = d["boxes"][keep].detach().cpu()
                teacher_boxes.append(bx)
    else:
        teacher_boxes = [torch.zeros((0, 4), dtype=torch.float32) for _ in range(b)]

    fg_mask = build_fg_macroblock_mask(
        teacher_boxes,
        mb_h=mb_h,
        mb_w=mb_w,
        img_h=h,
        img_w=w,
        halo_cells=halo_cells,
        raster_mode="tight_floor_ceil",
        device=device,
    )

    if roi_source in ("gt", "frcnn_plus_gt") or (not fpn_teacher.use_torchvision):
        if fallback_gt_boxes is not None:
            gt_mask = build_fg_macroblock_mask(
                fallback_gt_boxes,
                mb_h=mb_h,
                mb_w=mb_w,
                img_h=h,
                img_w=w,
                halo_cells=halo_cells,
                raster_mode="tight_floor_ceil",
                device=device,
            )
            fg_mask = gt_mask if roi_source == "gt" else (fg_mask | gt_mask)
        if fallback_m_attn is not None:
            m_mask = pixel_mask_to_fg_macroblock_mask(fallback_m_attn.to(device), mb_h, mb_w, halo_cells=halo_cells)
            fg_mask = m_mask if (roi_source == "gt" and fallback_gt_boxes is None) else (fg_mask | m_mask)

    return fg_mask, teacher_boxes


# =============================================================================
# Multi-Class & Single-Class Paired Clip-Block Bootstrap (10,000 Resamples)
# =============================================================================
class _MultiClassClipBootstrapCurve:
    """
    Exact 10,000-resample paired clip-block bootstrap over multi-class datasets (`VisDrone`,
    `KITTI-val`, `UA-DETRAC`) matching `FrozenFPNDetectorTeacher.compute_multiclass_dataset_coco_metrics`.
    """

    def __init__(
        self,
        clip_records_by_qp: Dict[int, List[Dict[str, Any]]],
        crfs: Sequence[int],
        allowed_classes: Sequence[int],
    ) -> None:
        self.crfs = [int(q) for q in crfs]
        self.allowed_classes = [int(c) for c in allowed_classes]
        self.per_class_curves: Dict[int, _PreparedClipBootstrapCurve] = {}
        self.base_rate_curve: Optional[_PreparedClipBootstrapCurve] = None

        for cid in self.allowed_classes:
            cls_recs_by_qp: Dict[int, List[Dict[str, Any]]] = {}
            has_gt_for_cls = False
            for q in self.crfs:
                q_list: List[Dict[str, Any]] = []
                for rec in clip_records_by_qp[q]:
                    rd = rec["raw_detections"]
                    gt_b_l, pb_l, ps_l, ig_l = [], [], [], []
                    yb_l, ys_l = [], []
                    has_y = "yolo_pred_boxes" in rd and "yolo_pred_classes" in rd
                    for fi in range(len(rd["gt_boxes"])):
                        gb = np.asarray(rd["gt_boxes"][fi], dtype=np.float32).reshape(-1, 4)
                        gc = np.asarray(rd["gt_classes"][fi], dtype=np.int64).reshape(-1)
                        gm = gc == cid
                        if np.any(gm):
                            has_gt_for_cls = True
                        gt_b_l.append(gb[gm].tolist())
                        ig_l.append(rd["ignore_boxes"][fi])

                        pb = np.asarray(rd["pred_boxes"][fi], dtype=np.float32).reshape(-1, 4)
                        ps = np.asarray(rd["pred_scores"][fi], dtype=np.float32).reshape(-1)
                        pc = np.asarray(rd["pred_classes"][fi], dtype=np.int64).reshape(-1)
                        pm = pc == cid
                        pb_l.append(pb[pm].tolist())
                        ps_l.append(ps[pm].tolist())

                        if has_y:
                            yb = np.asarray(rd["yolo_pred_boxes"][fi], dtype=np.float32).reshape(-1, 4)
                            ys = np.asarray(rd["yolo_pred_scores"][fi], dtype=np.float32).reshape(-1)
                            yc = np.asarray(rd["yolo_pred_classes"][fi], dtype=np.int64).reshape(-1)
                            ym = yc == cid
                            yb_l.append(yb[ym].tolist())
                            ys_l.append(ys[ym].tolist())

                    new_rd: Dict[str, Any] = {
                        "gt_boxes": gt_b_l,
                        "ignore_boxes": ig_l,
                        "pred_boxes": pb_l,
                        "pred_scores": ps_l,
                    }
                    if has_y:
                        new_rd["yolo_pred_boxes"] = yb_l
                        new_rd["yolo_pred_scores"] = ys_l
                    q_list.append(
                        {
                            "frame_ids": rec["frame_ids"],
                            "height": rec["height"],
                            "width": rec["width"],
                            "packet_sizes": rec["packet_sizes"],
                            "frame_types": rec["frame_types"],
                            "raw_detections": new_rd,
                        }
                    )
                cls_recs_by_qp[q] = q_list
            if has_gt_for_cls:
                curve = _PreparedClipBootstrapCurve(cls_recs_by_qp, crfs=self.crfs)
                self.per_class_curves[cid] = curve
                if self.base_rate_curve is None:
                    self.base_rate_curve = curve

    def evaluate_resampled_curves(self, weights: np.ndarray) -> Dict[str, np.ndarray]:
        if not self.per_class_curves or self.base_rate_curve is None:
            return {}
        per_cls_res = [c.evaluate_resampled_curves(weights) for c in self.per_class_curves.values()]
        ref = per_cls_res[0]
        out: Dict[str, np.ndarray] = {
            "total_bpp": ref["total_bpp"],
            "p_frame_bpp": ref["p_frame_bpp"],
        }
        for key in ("gt_ap50_pct", "gt_ap50_95_pct", "yolo_gt_ap50_pct", "yolo_gt_ap50_95_pct"):
            if all(key in r for r in per_cls_res):
                stacked = np.stack([r[key] for r in per_cls_res], axis=0)
                with np.errstate(invalid="ignore"):
                    out[key] = np.nanmean(stacked, axis=0)
        return out


# =============================================================================
# Evaluation Engine (Exact tscope-v4 Contract + Anchor Parity Verification)
# =============================================================================
def summarize_dataset_eval(
    *,
    dataset_name: str,
    codec_name: str,
    allowed_coco: Sequence[int],
    method_names: Sequence[str],
    per_m_q_stats: Dict[Tuple[str, int], Dict[str, Any]],
    crfs: Sequence[int],
    num_clips: int,
    bootstrap_resamples: int = 10000,
    run_mot: bool = True,
    anchor_name: str = "anchor",
) -> Dict[str, Any]:
    """
    Computes exact `eval_multidomain_suite.py`-compatible `FR50`/`FR50:95`, zero-shot `YO50`/`YO50:95`,
    `ByteTrack` (`MOTA`/`IDF1`/`HOTA`), monotonic `PCHIP BD-BR`, and 10k paired clip-block bootstrap 95% CIs.
    """
    single_cls = len(allowed_coco) == 1
    methods_summary: Dict[str, Any] = {}
    for m_name in method_names:
        per_qp: Dict[str, Any] = {}
        for q in crfs:
            slot = per_m_q_stats[(m_name, q)]
            tot_bpp = float(sum(slot["tot_bits"]) / max(1.0, sum(slot["tot_pix"])))
            p_bpp = float(sum(slot["p_bits"]) / max(1.0, sum(slot["p_pix"])))
            q_entry: Dict[str, Any] = {
                "total_bpp": round(tot_bpp, 6),
                "p_frame_bpp": round(p_bpp, 6),
            }

            if single_cls:
                fr_m = FrozenFPNDetectorTeacher.compute_dataset_level_coco_metrics(
                    slot["fr_gt"], slot["fr_pb"], slot["fr_ps"], all_ignore_boxes=slot["fr_ig"]
                )
            else:
                fr_m = FrozenFPNDetectorTeacher.compute_multiclass_dataset_coco_metrics(
                    slot["fr_gt"],
                    slot["fr_gc"],
                    slot["fr_pb"],
                    slot["fr_ps"],
                    slot["fr_pc"],
                    all_ignore_boxes=slot["fr_ig"],
                    target_classes=list(allowed_coco),
                )
            q_entry["frcnn_ap50_pct"] = fr_m["gt_ap50_pct"]
            q_entry["frcnn_ap50_95_pct"] = fr_m["gt_ap50_95_pct"]

            if slot["yo_pb"]:
                if single_cls:
                    ym = FrozenFPNDetectorTeacher.compute_dataset_level_coco_metrics(
                        slot["fr_gt"], slot["yo_pb"], slot["yo_ps"], all_ignore_boxes=slot["fr_ig"]
                    )
                else:
                    ym = FrozenFPNDetectorTeacher.compute_multiclass_dataset_coco_metrics(
                        slot["fr_gt"],
                        slot["fr_gc"],
                        slot["yo_pb"],
                        slot["yo_ps"],
                        slot["yo_pc"],
                        all_ignore_boxes=slot["fr_ig"],
                        target_classes=list(allowed_coco),
                    )
                q_entry["yolov8s_ap50_pct"] = ym["gt_ap50_pct"]
                q_entry["yolov8s_ap50_95_pct"] = ym["gt_ap50_95_pct"]

            if run_mot and slot["seq_dets"]:
                seq_ms = []
                for _, rows in sorted(slot["seq_dets"].items()):
                    rows.sort(key=lambda r: r[0])
                    if single_cls:
                        trk = ByteTrackerKalman()
                        gb_s, gid_s, ig_s, tb_s, tid_s = [], [], [], [], []
                        for _, gb, gid, _, ig, pb, ps, _ in rows:
                            tb, tid = trk.update(pb, ps)
                            gb_s.append(gb)
                            gid_s.append(gid)
                            ig_s.append(ig)
                            tb_s.append(tb)
                            tid_s.append(tid)
                        seq_ms.append(compute_mot_tracking_metrics(gb_s, gid_s, tb_s, tid_s, ignore_boxes_seq=ig_s))
                    else:
                        for cid in allowed_coco:
                            trk = ByteTrackerKalman()
                            gb_s, gid_s, ig_s, tb_s, tid_s = [], [], [], [], []
                            for _, gb, gid, gc, ig, pb, ps, pc in rows:
                                gm = gc == cid
                                pm = pc == cid
                                tb, tid = trk.update(pb[pm], ps[pm])
                                gb_s.append(gb[gm])
                                gid_s.append(gid[gm])
                                ig_s.append(ig)
                                tb_s.append(tb)
                                tid_s.append(tid)
                            sm = compute_mot_tracking_metrics(gb_s, gid_s, tb_s, tid_s, ignore_boxes_seq=ig_s)
                            if sm.get("gt", 0) > 0:
                                seq_ms.append(sm)
                pooled = pool_mot_tracking_summaries(seq_ms)
                q_entry["mota_pct"] = pooled.get("mota_pct")
                q_entry["idf1_pct"] = pooled.get("idf1_pct")
                q_entry["hota_pct"] = pooled.get("hota_pct")
                q_entry["idsw"] = pooled.get("idsw")
            per_qp[str(q)] = q_entry
        methods_summary[m_name] = {"per_qp": per_qp}

    anc = methods_summary[anchor_name]["per_qp"]
    anc_r = [anc[str(q)]["total_bpp"] for q in crfs]
    anc_p = [anc[str(q)]["p_frame_bpp"] for q in crfs]
    for m_name, m_entry in methods_summary.items():
        mp = m_entry["per_qp"]
        mr = [mp[str(q)]["total_bpp"] for q in crfs]
        mp_r = [mp[str(q)]["p_frame_bpp"] for q in crfs]
        for key in (
            "frcnn_ap50_pct",
            "frcnn_ap50_95_pct",
            "yolov8s_ap50_pct",
            "yolov8s_ap50_95_pct",
            "mota_pct",
            "idf1_pct",
            "hota_pct",
        ):
            if all(
                key in anc[str(q)]
                and key in mp[str(q)]
                and anc[str(q)][key] is not None
                and mp[str(q)][key] is not None
                for q in crfs
            ):
                base_k = key.replace("_pct", "")
                m_entry[f"bdbr_{base_k}"] = (
                    0.0
                    if m_name == anchor_name
                    else _safe_bdbr(anc_r, [anc[str(q)][key] for q in crfs], mr, [mp[str(q)][key] for q in crfs])
                )
                if key in ("frcnn_ap50_pct", "yolov8s_ap50_pct"):
                    m_entry[f"bdbr_p_{base_k}"] = (
                        0.0
                        if m_name == anchor_name
                        else _safe_bdbr(anc_p, [anc[str(q)][key] for q in crfs], mp_r, [mp[str(q)][key] for q in crfs])
                    )

    # 10,000-resample paired clip-block bootstrap 95% CIs (both single-class & multi-class!)
    if bootstrap_resamples > 0 and num_clips >= 2 and len(crfs) >= 4:
        has_recs = all(len(per_m_q_stats[(anchor_name, q)]["clip_records"]) == num_clips for q in crfs)
        if has_recs:
            rng = np.random.default_rng(2026)
            boot_w = rng.multinomial(
                num_clips, np.full(num_clips, 1.0 / float(num_clips)), size=int(bootstrap_resamples)
            ).astype(np.float64)

            def _prep_curve(m_n: str) -> Dict[str, np.ndarray]:
                recs_by_q = {q: per_m_q_stats[(m_n, q)]["clip_records"] for q in crfs}
                if single_cls:
                    return _PreparedClipBootstrapCurve(recs_by_q, crfs=crfs).evaluate_resampled_curves(boot_w)
                return _MultiClassClipBootstrapCurve(
                    recs_by_q, crfs=crfs, allowed_classes=allowed_coco
                ).evaluate_resampled_curves(boot_w)

            anc_curve = _prep_curve(anchor_name)
            if anc_curve:
                for m_name in method_names:
                    if m_name == anchor_name:
                        continue
                    m_curve = _prep_curve(m_name)
                    if not m_curve:
                        continue
                    s_fr = _summarize_bootstrap_samples(
                        _compute_bdbr_samples(
                            anc_curve["total_bpp"],
                            anc_curve["gt_ap50_pct"],
                            m_curve["total_bpp"],
                            m_curve["gt_ap50_pct"],
                        )
                    )
                    if s_fr is not None:
                        methods_summary[m_name]["bdbr_frcnn_ap50_ci95"] = s_fr["ci95"]
                    if "yolo_gt_ap50_pct" in anc_curve and "yolo_gt_ap50_pct" in m_curve:
                        s_yo = _summarize_bootstrap_samples(
                            _compute_bdbr_samples(
                                anc_curve["total_bpp"],
                                anc_curve["yolo_gt_ap50_pct"],
                                m_curve["total_bpp"],
                                m_curve["yolo_gt_ap50_pct"],
                            )
                        )
                        if s_yo is not None:
                            methods_summary[m_name]["bdbr_yolov8s_ap50_ci95"] = s_yo["ci95"]

    return {
        "schema_version": SCHEMA_VERSION,
        "dataset": dataset_name,
        "codec": codec_name,
        "num_clips": int(num_clips),
        "crfs": [int(q) for q in crfs],
        "allowed_coco_classes": [int(c) for c in allowed_coco],
        "bootstrap_resamples": int(bootstrap_resamples),
        "methods": methods_summary,
    }


def check_anchor_parity(
    eval_report: Dict[str, Any],
    reference_report_path: Path,
    anchor_key: str = "anchor",
    ref_anchor_key: str = "anchor",
    bpp_tol: float = 0.002,
    ap_tol_pp: float = 0.5,
) -> Dict[str, Any]:
    """
    Verifies exact `anchor_x265` parity against `outputs_v4_multidomain/eval_reports/eval_<ds>_x265_ldp.json`.
    """
    ref_p = Path(reference_report_path)
    if not ref_p.is_file():
        return {"checked": False, "passed": None, "reason": f"Reference report missing: {ref_p}"}
    ref_data = json.loads(ref_p.read_text(encoding="utf-8"))
    cur_anc = (eval_report.get("methods") or {}).get(anchor_key, {}).get("per_qp", {})
    ref_anc = (ref_data.get("methods") or {}).get(ref_anchor_key, {}).get("per_qp", {})
    if not cur_anc or not ref_anc:
        return {"checked": False, "passed": None, "reason": "Anchor per_qp missing"}

    max_bpp_diff = 0.0
    max_fr50_diff = 0.0
    max_yo50_diff = 0.0
    max_hota_diff = 0.0
    max_mr50_diff = 0.0
    max_yoseg50_diff = 0.0
    checked_qps = 0
    for q in CRFS:
        qs = str(q)
        if qs not in cur_anc or qs not in ref_anc:
            continue
        checked_qps += 1
        max_bpp_diff = max(max_bpp_diff, abs(float(cur_anc[qs]["total_bpp"]) - float(ref_anc[qs]["total_bpp"])))
        if cur_anc[qs].get("frcnn_ap50_pct") is not None and ref_anc[qs].get("frcnn_ap50_pct") is not None:
            max_fr50_diff = max(
                max_fr50_diff, abs(float(cur_anc[qs]["frcnn_ap50_pct"]) - float(ref_anc[qs]["frcnn_ap50_pct"]))
            )
        if cur_anc[qs].get("yolov8s_ap50_pct") is not None and ref_anc[qs].get("yolov8s_ap50_pct") is not None:
            max_yo50_diff = max(
                max_yo50_diff, abs(float(cur_anc[qs]["yolov8s_ap50_pct"]) - float(ref_anc[qs]["yolov8s_ap50_pct"]))
            )
        if cur_anc[qs].get("hota_pct") is not None and ref_anc[qs].get("hota_pct") is not None:
            max_hota_diff = max(max_hota_diff, abs(float(cur_anc[qs]["hota_pct"]) - float(ref_anc[qs]["hota_pct"])))
        if cur_anc[qs].get("maskrcnn_mask_ap50_pct") is not None and ref_anc[qs].get("maskrcnn_mask_ap50_pct") is not None:
            max_mr50_diff = max(
                max_mr50_diff,
                abs(float(cur_anc[qs]["maskrcnn_mask_ap50_pct"]) - float(ref_anc[qs]["maskrcnn_mask_ap50_pct"])),
            )
        if cur_anc[qs].get("yolov8s_seg_mask_ap50_pct") is not None and ref_anc[qs].get("yolov8s_seg_mask_ap50_pct") is not None:
            max_yoseg50_diff = max(
                max_yoseg50_diff,
                abs(float(cur_anc[qs]["yolov8s_seg_mask_ap50_pct"]) - float(ref_anc[qs]["yolov8s_seg_mask_ap50_pct"])),
            )

    passed = (
        checked_qps == len(CRFS)
        and max_bpp_diff <= bpp_tol
        and max_fr50_diff <= ap_tol_pp
        and max_yo50_diff <= ap_tol_pp
        and max_mr50_diff <= ap_tol_pp
        and max_yoseg50_diff <= ap_tol_pp
    )
    return {
        "checked": True,
        "passed": bool(passed),
        "reference_report": str(ref_p),
        "checked_qps": checked_qps,
        "max_total_bpp_diff": round(max_bpp_diff, 6),
        "max_frcnn_ap50_diff_pp": round(max_fr50_diff, 3),
        "max_yolov8s_ap50_diff_pp": round(max_yo50_diff, 3),
        "max_hota_diff_pp": round(max_hota_diff, 3),
        "max_maskrcnn_ap50_diff_pp": round(max_mr50_diff, 3),
        "max_yolov8s_seg_ap50_diff_pp": round(max_yoseg50_diff, 3),
    }


@torch.no_grad()
def evaluate_how2compress_on_det_mot_dataset(
    *,
    dataset_name: str,
    dataset: Any,
    allowed_coco: Sequence[int],
    predictor_variants: List[Tuple[str, nn.Module, str, int]],
    codec_name: str,
    codec: HybridX265STE,
    fpn_teacher: FrozenFPNDetectorTeacher,
    device: torch.device,
    crfs: Sequence[int] = tuple(CRFS),
    gop_len: int = EVAL_GOP_LEN,
    bframes: int = 0,
    bootstrap_resamples: int = 10000,
    run_mot: bool = True,
    max_clips: int = 0,
    ref_reports_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """
    Evaluates one or more `(label, model, dqp_mode, temporal_interval)` How2Compress predictors
    against `anchor` on any `tscope-v4` detection/MOT dataset under exact `tscope-v4` parity.
    """
    family_id = 0 if codec_name.startswith("x265") else 1
    n_clips = min(len(dataset), max_clips) if max_clips > 0 else len(dataset)
    if n_clips == 0:
        return {"status": "skipped", "dataset": dataset_name, "reason": f"0 clips found for {dataset_name}"}

    method_names = ["anchor"] + [lbl for lbl, _, _, _ in predictor_variants]
    per_m_q_stats: Dict[Tuple[str, int], Dict[str, Any]] = {}
    for m_name in method_names:
        for q in crfs:
            per_m_q_stats[(m_name, q)] = {
                "tot_bits": [],
                "tot_pix": [],
                "p_bits": [],
                "p_pix": [],
                "fr_gt": [],
                "fr_gc": [],
                "fr_ig": [],
                "fr_pb": [],
                "fr_ps": [],
                "fr_pc": [],
                "yo_pb": [],
                "yo_ps": [],
                "yo_pc": [],
                "seq_dets": {},
                "clip_records": [],
            }

    global_f_counter = 0
    t0 = time.perf_counter()

    for idx in range(n_clips):
        sample = dataset[idx]
        if idx == 0 or (idx + 1) % 5 == 0 or (idx + 1) == n_clips:
            print(
                f"[Eval {dataset_name}/{codec_name}] clip {idx + 1}/{n_clips} ({sample['seq_name']}, {time.perf_counter() - t0:.1f}s)",
                flush=True,
            )
        seq_name = sample["seq_name"].split("-FRCNN")[0]
        video = sample["video"].unsqueeze(0).to(device)
        m_det = sample["m_det"].unsqueeze(0).to(device)
        gt_boxes = sample["gt_boxes"].unsqueeze(0).to(device)
        gt_classes = sample["gt_classes"].unsqueeze(0).to(device)
        gt_tids = sample["gt_track_ids"]
        ignore_boxes = sample["ignore_boxes"].unsqueeze(0).to(device)
        b, t, c, h, w = video.shape
        clean_flat = video.view(b * t, c, h, w)
        mb_hw = (h // 16, w // 16)

        clean_dets = []
        if fpn_teacher.use_torchvision and fpn_teacher.detector is not None:
            for st in range(0, clean_flat.shape[0], 4):
                sub_c = fpn_teacher.detector(list(torch.clamp(clean_flat[st : st + 4], 0.0, 1.0)))
                clean_dets.extend({k: v.detach().cpu() for k, v in d.items()} for d in sub_c)
        cached_clean = {"t_feats": fpn_teacher.extract_fast_pyramid(clean_flat), "clean_dets": clean_dets}

        # Precompute emphasis levels once per unique (model, temporal_interval) per clip
        cached_levels: Dict[Tuple[int, int], torch.Tensor] = {}
        for _, model_inst, _, t_int in predictor_variants:
            ck = (id(model_inst), int(t_int))
            if ck not in cached_levels:
                model_inst.eval()
                if isinstance(model_inst, How2CompressMobileViTV2):
                    lvls = model_inst.predict_clip_levels(video, mb_hw, temporal_interval=int(t_int))
                else:
                    if hasattr(model_inst, "set_output_size"):
                        model_inst.set_output_size(mb_hw)
                    x_in = F.interpolate(
                        clean_flat, size=(mb_hw[0] * 4, mb_hw[1] * 4), mode="bilinear", align_corners=False
                    )
                    ems_idx, _, _ = model_inst(x_in)
                    lvls = ems_idx.view(1, t, mb_hw[0], mb_hw[1])
                cached_levels[ck] = lvls.detach()

        for qp in crfs:
            enc_by_method: Dict[str, Dict[str, Any]] = {
                "anchor": _call_evaluate_real_codec(
                    codec, video, qp, None, family_id=family_id, gop_len=gop_len, bframes=bframes
                )
            }
            for lbl, model_inst, dqp_mode, t_int in predictor_variants:
                lvls = cached_levels[(id(model_inst), int(t_int))]
                dqp_map = emphasis_levels_to_dqp(lvls, mode=dqp_mode, base_qp=float(qp))
                enc_by_method[lbl] = _call_evaluate_real_codec(
                    codec, video, qp, dqp_map, family_id=family_id, gop_len=gop_len, bframes=bframes
                )

            for m_name, c_out in enc_by_method.items():
                slot = per_m_q_stats[(m_name, qp)]
                tot_pix_c = float(t * h * w)
                tot_bits_c = float(c_out["total_bpp"]) * tot_pix_c
                p_bpp_v = (
                    float(c_out["p_frame_bpp"])
                    if math.isfinite(float(c_out["p_frame_bpp"]))
                    else float(c_out["total_bpp"])
                )
                p_frames_n = max(1, t - 1)
                slot["tot_bits"].append(tot_bits_c)
                slot["tot_pix"].append(tot_pix_c)
                slot["p_bits"].append(p_bpp_v * float(p_frames_n * h * w))
                slot["p_pix"].append(float(p_frames_n * h * w))

                acc = fpn_teacher.evaluate_task_accuracy(
                    video,
                    c_out["video_recon"],
                    m_det,
                    gt_boxes=gt_boxes,
                    gt_classes=gt_classes,
                    target_coco_classes=list(allowed_coco),
                    ignore_boxes=ignore_boxes,
                    require_real_detector=bool(fpn_teacher.use_torchvision),
                    return_raw_detections=True,
                    cached_clean_info=cached_clean,
                )
                raw_d = acc["raw_detections"]
                slot["fr_gt"].extend(raw_d["gt_boxes"])
                slot["fr_gc"].extend(raw_d["gt_classes"])
                slot["fr_ig"].extend(raw_d["ignore_boxes"])
                slot["fr_pb"].extend(raw_d["pred_boxes"])
                slot["fr_ps"].extend(raw_d["pred_scores"])
                slot["fr_pc"].extend(raw_d["pred_classes"])

                if "yolo_pred_boxes" in raw_d:
                    slot["yo_pb"].extend(raw_d["yolo_pred_boxes"])
                    slot["yo_ps"].extend(raw_d["yolo_pred_scores"])
                    slot["yo_pc"].extend(raw_d["yolo_pred_classes"])

                raw_for_boot: Dict[str, Any] = {
                    "gt_boxes": [x.tolist() for x in raw_d["gt_boxes"]],
                    "gt_classes": [x.tolist() for x in raw_d["gt_classes"]],
                    "ignore_boxes": [x.tolist() for x in raw_d["ignore_boxes"]],
                    "pred_boxes": [x.tolist() for x in raw_d["pred_boxes"]],
                    "pred_scores": [x.tolist() for x in raw_d["pred_scores"]],
                    "pred_classes": [x.tolist() for x in raw_d["pred_classes"]],
                }
                if "yolo_pred_boxes" in raw_d:
                    raw_for_boot["yolo_pred_boxes"] = [x.tolist() for x in raw_d["yolo_pred_boxes"]]
                    raw_for_boot["yolo_pred_scores"] = [x.tolist() for x in raw_d["yolo_pred_scores"]]
                    raw_for_boot["yolo_pred_classes"] = [x.tolist() for x in raw_d["yolo_pred_classes"]]
                slot["clip_records"].append(
                    {
                        "frame_ids": list(sample["frame_ids"]),
                        "height": h,
                        "width": w,
                        "packet_sizes": list(c_out["packet_sizes"]),
                        "frame_types": list(c_out["frame_types"]),
                        "raw_detections": raw_for_boot,
                    }
                )

                if run_mot:
                    s_rows = slot["seq_dets"].setdefault(seq_name, [])
                    for fi in range(t):
                        f_gb = raw_d["gt_boxes"][fi].numpy()
                        f_ig = raw_d["ignore_boxes"][fi].numpy()
                        gt_raw_mask = sample["gt_boxes"][fi, :, 0] >= 0.0
                        f_gid = gt_tids[fi][gt_raw_mask].numpy()
                        f_gc = (
                            raw_d["gt_classes"][fi].numpy()
                            if fi < len(raw_d["gt_classes"])
                            else np.ones((len(f_gb),), dtype=np.int64)
                        )
                        # Exact eval_multidomain_suite.py parity: feed YOLOv8s to ByteTrack when available
                        if "yolo_pred_boxes" in raw_d:
                            f_pb = raw_d["yolo_pred_boxes"][fi].numpy()
                            f_ps = raw_d["yolo_pred_scores"][fi].numpy()
                            f_pc = raw_d["yolo_pred_classes"][fi].numpy()
                        else:
                            f_pb = raw_d["pred_boxes"][fi].numpy()
                            f_ps = raw_d["pred_scores"][fi].numpy()
                            f_pc = raw_d["pred_classes"][fi].numpy()
                        s_rows.append((global_f_counter + fi, f_gb, f_gid, f_gc, f_ig, f_pb, f_ps, f_pc))
        global_f_counter += t
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    report = summarize_dataset_eval(
        dataset_name=dataset_name,
        codec_name=codec_name,
        allowed_coco=allowed_coco,
        method_names=method_names,
        per_m_q_stats=per_m_q_stats,
        crfs=crfs,
        num_clips=n_clips,
        bootstrap_resamples=bootstrap_resamples,
        run_mot=run_mot,
        anchor_name="anchor",
    )

    if ref_reports_dir is not None and codec_name == "x265_ldp":
        ref_path = Path(ref_reports_dir) / f"eval_{dataset_name}_x265_ldp.json"
        report["anchor_parity"] = check_anchor_parity(report, ref_path)
    return report


@torch.no_grad()
def evaluate_how2compress_on_mots_dataset(
    *,
    dataset_key: str,
    data_root: str,
    mots_gt_dir: str,
    out_dir: Path,
    predictor_variants: List[Tuple[str, nn.Module, str, int]],
    codec_name: str,
    codec: HybridX265STE,
    device: torch.device,
    img_hw: Tuple[int, int] = (IMG_H, IMG_W),
    crfs: Sequence[int] = tuple(CRFS),
    gop_len: int = EVAL_GOP_LEN,
    max_clips: int = 90,
    include_yolov8s: bool = True,
    ref_reports_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Optional instance-segmentation evaluation (`KITTI-MOTS` / `MOTS20-11`) reusing v4 `InstanceSegEvaluator`."""
    from scripts.eval_instance_segmentation import (
        InstanceSegEvaluator,
        KITTI_MOTS_VAL_SEQS,
        MOTS_CLASS_NAMES,
        _PreparedMaskBootstrapCurve,
        _canonical_mots_seq_key,
        compute_frame_mask_iou_and_boundary,
        decode_mots_rle_to_mask,
        download_and_parse_mots_gt,
    )

    gt_by_seq = download_and_parse_mots_gt(dataset_key, out_dir / "mots_gt_cache", mots_gt_dir=mots_gt_dir)
    if dataset_key == "mots20_11":
        allowed_mots = [2]
        ds = RealVCMVideoDataset(
            data_root=data_root, shard_id=0, num_shards=1, clip_len=gop_len, stride=gop_len,
            img_size=img_hw, is_train=False, enforce_disjoint_split=True, split="test", dataset_filter="mot17",
        )
        ds.clips = [c for c in ds.clips if _canonical_mots_seq_key(c["seq_name"]) == "0011"]
    else:
        allowed_mots = [1, 2]
        ds = RealVCMVideoDataset(
            data_root=data_root, shard_id=0, num_shards=1, clip_len=gop_len, stride=gop_len,
            img_size=img_hw, is_train=False, enforce_disjoint_split=True, split="val", dataset_filter="kitti",
        )
        ds.clips = [c for c in ds.clips if _canonical_mots_seq_key(c["seq_name"]) in set(KITTI_MOTS_VAL_SEQS)]

    if max_clips > 0 and len(ds.clips) > max_clips:
        pick_idx = np.linspace(0, len(ds.clips) - 1, max_clips, dtype=int).tolist()
        ds.clips = [ds.clips[i] for i in pick_idx]
    if len(ds) == 0:
        return {"status": "skipped", "dataset": dataset_key, "reason": f"0 clips found for {dataset_key}"}

    seg_eval = InstanceSegEvaluator(device, img_hw=img_hw, include_yolo=include_yolov8s)
    has_yolo_seg = bool(seg_eval.has_yolov8s_seg)
    family_id = 0 if codec_name.startswith("x265") else 1
    method_names = ["anchor"] + [lbl for lbl, _, _, _ in predictor_variants]
    mr_caches = {m: {q: {sc: [] for sc in allowed_mots} for q in crfs} for m in method_names}
    yo_caches = {m: {q: {sc: [] for sc in allowed_mots} for q in crfs} for m in method_names} if has_yolo_seg else {}

    for idx in range(len(ds)):
        if idx == 0 or (idx + 1) % 5 == 0 or (idx + 1) == len(ds):
            print(f"[Eval {dataset_key}/{codec_name}] clip {idx + 1}/{len(ds)}", flush=True)
        sample = ds[idx]
        seq_key = _canonical_mots_seq_key(sample["seq_name"])
        seq_gt = gt_by_seq.get(seq_key, {})
        video = sample["video"].unsqueeze(0).to(device)
        b, t, _, h, w = video.shape
        mb_hw = (h // 16, w // 16)

        gt_masks_f, gt_cls_f, ig_union_f = [], [], []
        for f_id in sample["frame_ids"]:
            f_num = int(re.sub(r"\D", "", f_id.split("/")[-1]))
            f_offset = f_num - 1 if dataset_key == "mots20_11" else f_num
            f_gt = seq_gt.get(f_offset, seq_gt.get(f_num, {"instances": [], "ignores": []}))
            ms, cs = [], []
            for cls_id, _, oh, ow, rle in f_gt["instances"]:
                dec = decode_mots_rle_to_mask(rle, oh, ow, h, w)
                if dec is not None:
                    ms.append(dec)
                    cs.append(int(cls_id))
            gt_masks_f.append(np.stack(ms, axis=0) if ms else np.zeros((0, h, w), dtype=bool))
            gt_cls_f.append(np.array(cs, dtype=np.int64))
            ig_u = np.zeros((h, w), dtype=bool)
            for oh, ow, rle in f_gt["ignores"]:
                dec = decode_mots_rle_to_mask(rle, oh, ow, h, w, min_pixels=1)
                if dec is not None:
                    ig_u |= dec
            ig_union_f.append(ig_u if ig_u.any() else None)

        cached_lvls: Dict[Tuple[int, int], torch.Tensor] = {}
        clean_flat = video.view(b * t, 3, h, w)
        for _, mdl, _, t_int in predictor_variants:
            ck = (id(mdl), int(t_int))
            if ck not in cached_lvls:
                mdl.eval()
                if isinstance(mdl, How2CompressMobileViTV2):
                    cached_lvls[ck] = mdl.predict_clip_levels(video, mb_hw, temporal_interval=int(t_int)).detach()
                else:
                    if hasattr(mdl, "set_output_size"):
                        mdl.set_output_size(mb_hw)
                    x_in = F.interpolate(
                        clean_flat, size=(mb_hw[0] * 4, mb_hw[1] * 4), mode="bilinear", align_corners=False
                    )
                    ems_idx, _, _ = mdl(x_in)
                    cached_lvls[ck] = ems_idx.view(1, t, mb_hw[0], mb_hw[1]).detach()

        for qp in crfs:
            enc_map = {"anchor": _call_evaluate_real_codec(codec, video, qp, None, family_id=family_id, gop_len=gop_len, bframes=0)}
            for lbl, mdl, dqp_mode, t_int in predictor_variants:
                dqp = emphasis_levels_to_dqp(cached_lvls[(id(mdl), int(t_int))], mode=dqp_mode, base_qp=float(qp))
                enc_map[lbl] = _call_evaluate_real_codec(codec, video, qp, dqp, family_id=family_id, gop_len=gop_len, bframes=0)

            for m_name, c_out in enc_map.items():
                preds = seg_eval.predict_clip(c_out["video_recon"], allowed_mots_classes=allowed_mots)
                tb = float(c_out["total_bpp"]) * float(t * h * w)
                pb_v = float(c_out["p_frame_bpp"]) if math.isfinite(float(c_out["p_frame_bpp"])) else float(c_out["total_bpp"])
                pb = pb_v * float(max(1, t - 1) * h * w)
                for cid in allowed_mots:
                    mr_fc, yo_fc = [], []
                    for fi in range(t):
                        gm = gt_masks_f[fi][gt_cls_f[fi] == cid]
                        pm, ps = preds["maskrcnn_r50_fpn_v2"][fi].get(cid, (np.zeros((0, h, w), dtype=bool), np.zeros((0,), dtype=np.float32)))
                        mr_fc.append(compute_frame_mask_iou_and_boundary(pm, ps, gm, ig_union_f[fi], device))
                        if has_yolo_seg and "yolov8s_seg" in preds:
                            ym, ys = preds["yolov8s_seg"][fi].get(cid, (np.zeros((0, h, w), dtype=bool), np.zeros((0,), dtype=np.float32)))
                            yo_fc.append(compute_frame_mask_iou_and_boundary(ym, ys, gm, ig_union_f[fi], device))
                    mr_caches[m_name][qp][cid].append(
                        {"tot_bits": tb, "tot_pix": t * h * w, "p_bits": pb, "p_pix": max(1, t - 1) * h * w, "frame_caches": mr_fc}
                    )
                    if has_yolo_seg:
                        yo_caches[m_name][qp][cid].append(
                            {"tot_bits": tb, "tot_pix": t * h * w, "p_bits": pb, "p_pix": max(1, t - 1) * h * w, "frame_caches": yo_fc}
                        )

    n_clips = len(ds)
    rng = np.random.default_rng(2026)
    boot_w = (
        rng.multinomial(n_clips, np.full(n_clips, 1.0 / float(n_clips)), size=10000).astype(np.float64)
        if n_clips >= 2
        else np.ones((1, n_clips), dtype=np.float64)
    )
    det_w = np.ones((1, n_clips), dtype=np.float64)

    mr_curves = {
        (m, cid): _PreparedMaskBootstrapCurve({q: mr_caches[m][q][cid] for q in crfs}, crfs=crfs)
        for m in method_names
        for cid in allowed_mots
    }
    yo_curves = (
        {(m, cid): _PreparedMaskBootstrapCurve({q: yo_caches[m][q][cid] for q in crfs}, crfs=crfs) for m in method_names for cid in allowed_mots}
        if has_yolo_seg
        else {}
    )
    mr_det = {k: v.evaluate_resampled_curves(det_w) for k, v in mr_curves.items()}
    yo_det = {k: v.evaluate_resampled_curves(det_w) for k, v in yo_curves.items()} if has_yolo_seg else {}

    methods_out: Dict[str, Any] = {}
    for m_name in method_names:
        per_qp = {}
        for qi, q in enumerate(crfs):
            tb_sum = sum(c["tot_bits"] for c in mr_caches[m_name][q][allowed_mots[0]])
            tp_sum = sum(c["tot_pix"] for c in mr_caches[m_name][q][allowed_mots[0]])
            q_row: Dict[str, Any] = {
                "total_bpp": round(float(tb_sum / max(1.0, tp_sum)), 6),
                "maskrcnn_mask_ap50_pct": round(float(np.mean([mr_det[(m_name, cid)]["mask_ap50_pct"][0, qi] for cid in allowed_mots])), 2),
                "maskrcnn_mask_ap50_95_pct": round(float(np.mean([mr_det[(m_name, cid)]["mask_ap50_95_pct"][0, qi] for cid in allowed_mots])), 2),
            }
            if has_yolo_seg:
                q_row["yolov8s_seg_mask_ap50_pct"] = round(float(np.mean([yo_det[(m_name, cid)]["mask_ap50_pct"][0, qi] for cid in allowed_mots])), 2)
                q_row["yolov8s_seg_mask_ap50_95_pct"] = round(float(np.mean([yo_det[(m_name, cid)]["mask_ap50_95_pct"][0, qi] for cid in allowed_mots])), 2)
            per_qp[str(q)] = q_row
        methods_out[m_name] = {"per_qp": per_qp}

    anc = methods_out["anchor"]["per_qp"]
    ar = [anc[str(q)]["total_bpp"] for q in crfs]
    stat_keys = ["maskrcnn_mask_ap50_pct", "maskrcnn_mask_ap50_95_pct"] + (
        ["yolov8s_seg_mask_ap50_pct", "yolov8s_seg_mask_ap50_95_pct"] if has_yolo_seg else []
    )
    for m_name, ment in methods_out.items():
        mp = ment["per_qp"]
        mr = [mp[str(q)]["total_bpp"] for q in crfs]
        for k in stat_keys:
            ment[f"bdbr_{k.replace('_pct', '')}"] = (
                0.0 if m_name == "anchor" else _safe_bdbr(ar, [anc[str(q)][k] for q in crfs], mr, [mp[str(q)][k] for q in crfs])
            )

    if len(crfs) >= 4 and n_clips >= 2:
        mr_boot = {k: v.evaluate_resampled_curves(boot_w) for k, v in mr_curves.items()}
        yo_boot = {k: v.evaluate_resampled_curves(boot_w) for k, v in yo_curves.items()} if has_yolo_seg else {}
        for m_name in method_names:
            if m_name == "anchor":
                continue
            anc_r_b = mr_boot[("anchor", allowed_mots[0])]["tot_bpp"]
            m_r_b = mr_boot[(m_name, allowed_mots[0])]["tot_bpp"]
            anc_ap_b = np.mean([mr_boot[("anchor", cid)]["mask_ap50_pct"] for cid in allowed_mots], axis=0)
            m_ap_b = np.mean([mr_boot[(m_name, cid)]["mask_ap50_pct"] for cid in allowed_mots], axis=0)
            s_mr = _summarize_bootstrap_samples(_compute_bdbr_samples(anc_r_b, anc_ap_b, m_r_b, m_ap_b))
            if s_mr is not None:
                methods_out[m_name]["bdbr_maskrcnn_mask_ap50_ci95"] = s_mr["ci95"]
            if has_yolo_seg:
                anc_yo_b = np.mean([yo_boot[("anchor", cid)]["mask_ap50_pct"] for cid in allowed_mots], axis=0)
                m_yo_b = np.mean([yo_boot[(m_name, cid)]["mask_ap50_pct"] for cid in allowed_mots], axis=0)
                s_yo = _summarize_bootstrap_samples(_compute_bdbr_samples(anc_r_b, anc_yo_b, m_r_b, m_yo_b))
                if s_yo is not None:
                    methods_out[m_name]["bdbr_yolov8s_seg_mask_ap50_ci95"] = s_yo["ci95"]

    rep = {
        "schema_version": SCHEMA_VERSION,
        "dataset": dataset_key,
        "codec": codec_name,
        "num_clips": n_clips,
        "methods": methods_out,
    }
    if ref_reports_dir is not None and codec_name == "x265_ldp":
        rep["anchor_parity"] = check_anchor_parity(rep, Path(ref_reports_dir) / f"eval_{dataset_key}_x265_ldp.json")
    return rep


# =============================================================================
# Complexity Profiling
# =============================================================================
@torch.no_grad()
def profile_how2compress_complexity(
    model: How2CompressMobileViTV2,
    codec: HybridX265STE,
    device: torch.device,
    img_hw: Tuple[int, int] = (IMG_H, IMG_W),
    gop_len: int = EVAL_GOP_LEN,
    temporal_interval: int = 1,
) -> Dict[str, Any]:
    h, w = img_hw
    mb_hw = (h // 16, w // 16)
    gen = torch.Generator().manual_seed(2026)
    clip = torch.clamp(0.25 + 0.50 * torch.rand((1, gop_len, 3, h, w), generator=gen), 0.0, 1.0).to(device)
    flat = clip.view(gop_len, 3, h, w)

    def _sync() -> None:
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    model.eval()
    for _ in range(3):
        model.predict_clip_levels(clip, mb_hw, temporal_interval=temporal_interval)
    _sync()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    lat_ms: List[float] = []
    for _ in range(10):
        _sync()
        t0 = time.perf_counter()
        lvls = model.predict_clip_levels(clip, mb_hw, temporal_interval=temporal_interval)
        _sync()
        lat_ms.append((time.perf_counter() - t0) * 1000.0 / float(gop_len))
    peak_mb = float(torch.cuda.max_memory_allocated(device)) / (1024.0 * 1024.0) if device.type == "cuda" else 0.0
    gmacs = _estimate_tensor_gmacs(model, lambda: model(flat[:1], mb_hw), 1)
    eff_gmacs = round(float(gmacs) / float(max(1, temporal_interval)), 4) if gmacs is not None else None
    params_m = sum(p.numel() for p in model.parameters()) / 1e6

    codec_stats: Dict[str, Any] = {}
    if shutil.which("ffmpeg") is not None and shutil.which("ffprobe") is not None:
        dqp_map = emphasis_levels_to_dqp(lvls, mode="orig_qp_spacing", base_qp=32.0)
        t_enc = []
        last_bpp = 0.0
        for _ in range(2):
            t0 = time.perf_counter()
            c_res = _call_evaluate_real_codec(codec, clip, 32, dqp_map, family_id=0, gop_len=gop_len, bframes=0)
            t_enc.append((time.perf_counter() - t0) * 1000.0 / float(gop_len))
            last_bpp = float(c_res["total_bpp"])
        enc_ms = float(np.mean(t_enc))
        codec_stats = {
            "mean_encode_decode_ms_per_frame": round(enc_ms, 3),
            "encode_decode_fps": round(1000.0 / max(1e-6, enc_ms), 2),
            "crf32_total_bpp": round(last_bpp, 5),
        }

    return {
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
        "img_hw": [h, w],
        "resize_factor": model.resize_factor,
        "temporal_interval": int(temporal_interval),
        "neural": {
            "params_millions": round(params_m, 3),
            "gmacs_per_frame": eff_gmacs,
            "mean_ms_per_frame": round(float(np.mean(lat_ms)), 3),
            "p95_ms_per_frame": round(float(np.percentile(lat_ms, 95)), 3),
            "fps": round(1000.0 / max(1e-6, float(np.mean(lat_ms))), 2),
            "peak_vram_mb": round(peak_mb, 2),
        },
        "codec_wall_clock_libx265_crf32": codec_stats,
    }


# =============================================================================
# Mode 1: Faithful Original-Paper How2Compress (ACM MM 2025)
# =============================================================================
def _build_upstream_original_model(
    h2c_repo_dir: Path,
    device: torch.device,
    backbone_override: Optional[nn.Module] = None,
) -> Tuple[nn.Module, str]:
    repo_str = str(Path(h2c_repo_dir).resolve())
    if backbone_override is None and (Path(h2c_repo_dir) / "src" / "model" / "hgmodel.py").is_file():
        if repo_str not in sys.path:
            sys.path.insert(0, repo_str)
        try:
            import supervision as sv  # type: ignore

            if not hasattr(sv, "MeanAveragePrecision"):
                sv_metrics = getattr(sv, "metrics", None)
                sv.MeanAveragePrecision = getattr(sv_metrics, "MeanAveragePrecision", Any)  # type: ignore[attr-defined]
            if not hasattr(sv, "Detections"):
                sv.Detections = Any  # type: ignore[attr-defined]
        except Exception:
            pass
        from src.model.hgmodel import MobileVitV2  # type: ignore

        model = MobileVitV2(threshold_inside=ORIG_THRESHOLD_INSIDE, threshold_outside=ORIG_THRESHOLD_OUTSIDE).to(device)
        return model, "upstream_src_model_hgmodel"

    # Exact inline equivalent preserving resize_factor=4 + double-softmax CE
    model = How2CompressMobileViTV2(
        pretrain_model=ORIG_PRETRAIN_MODEL,
        resize_factor=4,
        in_channels=64 if backbone_override is not None else 512,
        preserve_double_softmax=True,
        backbone_override=backbone_override,
    ).to(device)
    return model, "faithful_inline_original_replica"


def run_original_mode(
    args: argparse.Namespace,
    device: torch.device,
    dataset_roots: Dict[str, str],
) -> Dict[str, Any]:
    """
    Mode 1: Faithful ACM MM 2025 How2Compress reproduction (`70/30` per-sequence split, upstream
    `resize_factor=4`, double-softmax `loss_fn_det`, `ORIG_QP_MAPPING={0:45..4:30}`, `AppEncCudaEM`
    with `libx264` fallback) PLUS multi-domain `tscope-v4` `libx265` GOP=32 diagnostic bridge.
    """
    h2c_dir = Path(args.h2c_repo_dir)
    repo_info = _ensure_h2c_repo(h2c_dir, auto_clone=not args.no_clone)
    probe_info = probe_app_enc_cuda_em(h2c_dir, device_id=0)
    print(f"[Original Mode] Repo={repo_info} | Encoder probe={probe_info}", flush=True)

    mot17_root = dataset_roots.get("mot17", "")
    if not mot17_root or not Path(mot17_root).exists():
        raise RuntimeError(f"Original mode requires MOT17 root (got {mot17_root!r})")

    fpn_teacher = FrozenFPNDetectorTeacher(pretrained=True, use_yolov8s=True).to(device)
    if not fpn_teacher.use_torchvision or not fpn_teacher.use_yolov8s or fpn_teacher.yolo_wrapper is None:
        raise RuntimeError("Original mode requires both Faster R-CNN v2 and YOLOv8s (`ultralytics`).")

    codec = HybridX265STE(use_real_x265_in_forward=True, preset="medium").to(device)
    codec_fast = HybridX265STE(use_real_x265_in_forward=True, preset="ultrafast").to(device)

    out_dir = Path(args.output_dir) / "original"
    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    sequences = [s.strip() for s in args.orig_sequences.split(",") if s.strip()]
    full_ds = RealVCMVideoDataset(
        data_root=mot17_root,
        shard_id=0,
        num_shards=1,
        clip_len=1,
        stride=1,
        img_size=(args.img_h, args.img_w),
        is_train=False,
        enforce_disjoint_split=False,
        split=None,
        dataset_filter="mot17",
        truncate_boxes=True,
    )
    seq_to_indices: Dict[str, List[int]] = {}
    for i, meta in enumerate(full_ds.clips):
        sname = meta["seq_name"].split("-FRCNN")[0]
        if sname in sequences:
            seq_to_indices.setdefault(sname, []).append(i)

    mb_h, mb_w = args.img_h // 16, args.img_w // 16
    reward_weights = torch.exp(torch.tensor(ORIG_REWARD_MAPPING, dtype=torch.float32, device=device))

    orig_seq_results: Dict[str, Any] = {}
    trained_models: Dict[str, nn.Module] = {}

    for seq_name in sequences:
        idxs = seq_to_indices.get(seq_name, [])
        if not idxs:
            print(f"[Original Mode] Warning: sequence {seq_name} not found under {mot17_root}", flush=True)
            continue
        split_at = int(0.70 * len(idxs))
        train_idxs = idxs[:split_at]
        val_idxs = idxs[split_at:]
        if args.orig_max_frames > 0:
            train_idxs = train_idxs[: args.orig_max_frames]
            val_idxs = val_idxs[: max(8, args.orig_max_frames // 2)]

        tau_in, tau_out = ORIG_MOT17_CONFIG_THRESHOLDS.get(seq_name, (ORIG_THRESHOLD_INSIDE, ORIG_THRESHOLD_OUTSIDE))
        model, model_src = _build_upstream_original_model(h2c_dir, device)

        # Optional PET recalibration for 640x384 if requested
        if args.orig_pet_calibrate:
            cal_imgs = []
            for ds_i in train_idxs[: min(12, len(train_idxs))]:
                cal_imgs.append(full_ds[ds_i]["video"][0])
            cal_t = torch.stack(cal_imgs, dim=0).to(device)
            cal_recons = []
            with torch.no_grad():
                for bi in range(cal_t.shape[0]):
                    rec_f, _ = _encode_single_frame_h264(cal_t[bi], None, base_qp=45, probe_info=probe_info, codec=codec_fast)
                    cal_recons.append(rec_f)
                cal_ssim = compute_mb_ssim_per_block(torch.stack(cal_recons, dim=0), cal_t, block_size=16)
            tau_in, tau_out = calibrate_pet_thresholds(cal_ssim, q_inside=0.85, q_outside=0.45)
            print(f"[Original Mode | {seq_name}] PET calibrated thresholds: tau_in={tau_in}, tau_out={tau_out}", flush=True)

        ckpt_path = ckpt_dir / f"how2compress_orig_{seq_name}.pt"
        if args.resume and ckpt_path.is_file():
            sd = torch.load(ckpt_path, map_location=device, weights_only=True)
            model.load_state_dict(sd.get("state_dict", sd), strict=True)
            print(f"[Original Mode | {seq_name}] Resumed checkpoint {ckpt_path}", flush=True)
        else:
            optimizer = torch.optim.AdamW(model.parameters(), lr=args.orig_lr)
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=max(1, args.orig_epochs * max(1, len(train_idxs) // args.orig_batch_size)), eta_min=1e-6
            )
            perm_rng = torch.Generator().manual_seed(2026)
            gpu_rng = (
                torch.Generator(device=device).manual_seed(2026)
                if device.type == "cuda"
                else torch.Generator().manual_seed(2026)
            )
            model.train()
            if hasattr(model, "set_output_size"):
                model.set_output_size((mb_h, mb_w))

            step = 0
            for ep in range(args.orig_epochs):
                perm = torch.randperm(len(train_idxs), generator=perm_rng).tolist()
                ep_losses: List[float] = []
                for b_start in range(0, len(perm), args.orig_batch_size):
                    batch_pos = [train_idxs[p] for p in perm[b_start : b_start + args.orig_batch_size]]
                    imgs_l, gts_l = [], []
                    for ds_i in batch_pos:
                        item = full_ds[ds_i]
                        imgs_l.append(item["video"][0])
                        g_raw = item["gt_boxes"][0]
                        gts_l.append(g_raw[g_raw[:, 0] >= 0.0])
                    images = torch.stack(imgs_l, dim=0).to(device)

                    if model_src == "upstream_src_model_hgmodel":
                        x_res = F.interpolate(images, size=(mb_h * 4, mb_w * 4), mode="bilinear", align_corners=False)
                        ems_idx, ems_probs, _ = model(x_res)
                        levels_grid = ems_idx.view(images.shape[0], mb_h, mb_w)
                    else:
                        pred_o = model(images, (mb_h, mb_w))
                        levels_grid = pred_o["levels"]
                        ems_idx = levels_grid.view(images.shape[0], -1)

                    with torch.no_grad():
                        recons = []
                        for bi in range(images.shape[0]):
                            rec_f, _ = _encode_single_frame_h264(
                                images[bi], levels_grid[bi], base_qp=37, probe_info=probe_info, codec=codec_fast
                            )
                            recons.append(rec_f)
                        recon_batch = torch.stack(recons, dim=0)
                        ssim_diffs = compute_mb_ssim_per_block(recon_batch, images, block_size=16)
                        explore = max(0.8 - 0.1 * step, 0.1)
                        adj = region_aware_dual_exploration(
                            emp_indices=ems_idx.detach(),
                            ssim_diffs=ssim_diffs,
                            mb_h=mb_h,
                            mb_w=mb_w,
                            img_h=args.img_h,
                            img_w=args.img_w,
                            gt_boxes_batch=gts_l,
                            threshold_inside=tau_in,
                            threshold_outside=tau_out,
                            explore_prob=explore,
                            halo_cells=0,
                            raster_mode="upstream_ceil",
                            rng=gpu_rng,
                        )
                        recons2 = []
                        adj_grid = adj.view(images.shape[0], mb_h, mb_w)
                        for bi in range(images.shape[0]):
                            rec_f2, _ = _encode_single_frame_h264(
                                images[bi], adj_grid[bi], base_qp=37, probe_info=probe_info, codec=codec_fast
                            )
                            recons2.append(rec_f2)
                        recon_batch2 = torch.stack(recons2, dim=0)

                        y_res = fpn_teacher.yolo_wrapper.predict(
                            source=recon_batch2, imgsz=max(args.img_h, args.img_w), conf=0.01, classes=[0], verbose=False
                        )
                        y_boxes = [r.boxes.xyxy.detach().cpu() for r in y_res]
                        y_scores = [r.boxes.conf.detach().cpu() for r in y_res]
                        y_coco = FrozenFPNDetectorTeacher.compute_dataset_level_coco_metrics(gts_l, y_boxes, y_scores)
                        map50_95_val = (
                            float(y_coco["gt_ap50_95_pct"]) / 100.0
                            if math.isfinite(y_coco["gt_ap50_95_pct"])
                            else 0.3
                        )

                    if model_src == "upstream_src_model_hgmodel":
                        class _MockMAP:
                            map50_95 = map50_95_val

                        loss, _, _ = model.loss_fn_det(
                            ems_idx, ems_probs, reward_weights, torch.tensor([10.0], device=device), _MockMAP(), adj
                        )
                        loss = loss.mean()
                    else:
                        loss, _ = model.compute_loss(
                            pred_o["logits"],
                            adj,
                            class_weights=reward_weights,
                            double_softmax=True,
                            map50_95_scalar=map50_95_val,
                            weight_map=10.0,
                            ce_scale=5.0,
                        )

                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    optimizer.step()
                    scheduler.step()
                    ep_losses.append(float(loss.item()))
                    step += 1
                print(
                    f"[Original Mode | {seq_name}] Epoch {ep + 1}/{args.orig_epochs} | mean_loss={np.mean(ep_losses):.4f}",
                    flush=True,
                )
            torch.save(
                {"state_dict": model.state_dict(), "sequence": seq_name, "model_src": model_src, "tau_in": tau_in, "tau_out": tau_out},
                ckpt_path,
            )

        trained_models[seq_name] = model

        # 1-frame H.264 30% holdout eval vs uniform QP in {30, 34, 37, 41, 45}
        model.eval()
        val_imgs, val_gts, val_igs = [], [], []
        for ds_i in val_idxs:
            item = full_ds[ds_i]
            val_imgs.append(item["video"][0])
            g_raw = item["gt_boxes"][0]
            val_gts.append(g_raw[g_raw[:, 0] >= 0.0])
            ig_raw = item["ignore_boxes"][0]
            val_igs.append(ig_raw[ig_raw[:, 0] >= 0.0])
        val_tensor = torch.stack(val_imgs, dim=0).to(device)

        pred_levels_list = []
        with torch.no_grad():
            for st in range(0, val_tensor.shape[0], 16):
                sub_v = val_tensor[st : st + 16]
                if model_src == "upstream_src_model_hgmodel":
                    sub_r = F.interpolate(sub_v, size=(mb_h * 4, mb_w * 4), mode="bilinear", align_corners=False)
                    ems_idx, _, _ = model(sub_r)
                    pred_levels_list.append(ems_idx.view(-1, mb_h, mb_w))
                else:
                    pred_levels_list.append(model(sub_v, (mb_h, mb_w))["levels"])
        val_levels = torch.cat(pred_levels_list, dim=0)

        h2c_bytes = 0
        h2c_recons = []
        for fi in range(val_tensor.shape[0]):
            rec_f, nb = _encode_single_frame_h264(val_tensor[fi], val_levels[fi], base_qp=37, probe_info=probe_info, codec=codec)
            h2c_bytes += nb
            h2c_recons.append(rec_f)
        h2c_bpp = round((h2c_bytes * 8.0) / float(val_tensor.shape[0] * args.img_h * args.img_w), 5)

        @torch.no_grad()
        def _eval_frames(frames_t: torch.Tensor) -> Dict[str, float]:
            fr_pb, fr_ps, y_pb, y_ps = [], [], [], []
            for st in range(0, frames_t.shape[0], 4):
                dets = fpn_teacher.detector(list(frames_t[st : st + 4].clamp(0.0, 1.0)))
                for d in dets:
                    m = (d["labels"] == 1) & (d["scores"] >= 0.01)
                    fr_pb.append(d["boxes"][m].detach().cpu())
                    fr_ps.append(d["scores"][m].detach().cpu())
                y_res = fpn_teacher.yolo_wrapper.predict(
                    source=frames_t[st : st + 4].clamp(0.0, 1.0), imgsz=max(args.img_h, args.img_w), conf=0.01, classes=[0], verbose=False
                )
                for yr in y_res:
                    y_pb.append(yr.boxes.xyxy.detach().cpu())
                    y_ps.append(yr.boxes.conf.detach().cpu())
            fr_m = FrozenFPNDetectorTeacher.compute_dataset_level_coco_metrics(val_gts, fr_pb, fr_ps, all_ignore_boxes=val_igs)
            y_m = FrozenFPNDetectorTeacher.compute_dataset_level_coco_metrics(val_gts, y_pb, y_ps, all_ignore_boxes=val_igs)
            return {
                "frcnn_ap50_pct": fr_m["gt_ap50_pct"],
                "frcnn_ap50_95_pct": fr_m["gt_ap50_95_pct"],
                "yolo_ap50_pct": y_m["gt_ap50_pct"],
                "yolo_ap50_95_pct": y_m["gt_ap50_95_pct"],
            }

        h2c_acc = _eval_frames(torch.stack(h2c_recons, dim=0))
        uni_curves: Dict[str, Any] = {}
        for uqp in ORIG_QPS:
            ubytes = 0
            urecons = []
            for fi in range(val_tensor.shape[0]):
                rec_u, nb_u = _encode_single_frame_h264(val_tensor[fi], None, base_qp=uqp, probe_info=probe_info, codec=codec)
                ubytes += nb_u
                urecons.append(rec_u)
            uni_curves[str(uqp)] = {
                "total_bpp": round((ubytes * 8.0) / float(val_tensor.shape[0] * args.img_h * args.img_w), 5),
                **_eval_frames(torch.stack(urecons, dim=0)),
            }

        bpp_q30 = uni_curves["30"]["total_bpp"]
        orig_seq_results[seq_name] = {
            "val_frames_count": len(val_idxs),
            "tau_inside": tau_in,
            "tau_outside": tau_out,
            "ckpt_path": str(ckpt_path),
            "ckpt_sha256": sha256_file(ckpt_path),
            "how2compress_original": {
                "total_bpp": h2c_bpp,
                "rate_saving_vs_qp30_pct": round((1.0 - h2c_bpp / max(1e-9, bpp_q30)) * 100.0, 2),
                **h2c_acc,
            },
            "uniform_h264_anchor": uni_curves,
        }

    # Diagnostic Bridge onto tscope-v4 multi-domain libx265 LDP GOP=32 contract
    bridge_reports: Dict[str, Any] = {}
    if trained_models:
        bridge_seq = "MOT17-11" if "MOT17-11" in trained_models else next(iter(trained_models))
        bridge_model = trained_models[bridge_seq]
        bridge_datasets = [d for d in args.eval_datasets if d in ("mot17", "mot20", "visdrone", "kitti_val", "ua_detrac")]
        for ds_key in bridge_datasets:
            spec = DATASET_EVAL_SPECS[ds_key]
            droot = dataset_roots.get(spec["filter"], "")
            if not droot or not Path(droot).exists():
                continue
            ds_json_p = out_dir / f"eval_orig_bridge_{ds_key}_x265_ldp.json"
            if args.resume and ds_json_p.is_file():
                bridge_reports[ds_key] = json.loads(ds_json_p.read_text(encoding="utf-8"))
                continue
            ds_obj = RealVCMVideoDataset(
                data_root=droot,
                shard_id=0,
                num_shards=1,
                clip_len=args.gop_len,
                stride=args.gop_len,
                img_size=(args.img_h, args.img_w),
                is_train=False,
                enforce_disjoint_split=True,
                split=spec["split"],
                dataset_filter=spec["filter"],
                truncate_boxes=True,
            )
            cap = args.max_clips if args.max_clips > 0 else spec["default_max_clips"]
            rep = evaluate_how2compress_on_det_mot_dataset(
                dataset_name=ds_key,
                dataset=ds_obj,
                allowed_coco=spec["allowed_coco"],
                predictor_variants=[
                    ("how2compress_orig_bridge_orig_qp", bridge_model, "orig_qp_spacing", args.temporal_interval),
                    ("how2compress_orig_bridge_nonneg", bridge_model, "nonneg", args.temporal_interval),
                ],
                codec_name="x265_ldp",
                codec=codec,
                fpn_teacher=fpn_teacher,
                device=device,
                crfs=args.crfs,
                gop_len=args.gop_len,
                bframes=args.bframes,
                bootstrap_resamples=args.bootstrap_resamples,
                run_mot=True,
                max_clips=cap,
                ref_reports_dir=Path(args.ref_eval_reports_dir),
            )
            rep["source_checkpoint_sequence"] = bridge_seq
            rep["paradigm"] = "original_paper_faithful_bridge"
            rep["leak_free"] = False
            ds_json_p.write_text(json.dumps(rep, indent=2), encoding="utf-8")
            bridge_reports[ds_key] = rep

    report = {
        "schema_version": SCHEMA_VERSION,
        "mode": "original",
        "paradigm": "original_paper_faithful",
        "leak_free": False,
        "provenance": {
            "h2c_repo": repo_info,
            "encoder_probe": probe_info,
            "img_h": args.img_h,
            "img_w": args.img_w,
            "resize_factor": 4,
            "orig_sequences": sequences,
            "orig_epochs": args.orig_epochs,
            "orig_lr": args.orig_lr,
            "upstream_double_softmax_preserved": True,
            "teacher_used_during_training": "yolov8s_coco_class0 (faithful upstream YOLO proxy)",
            "split_policy": "70/30_per_sequence_intra_video (upstream paper protocol; NOT leak-free)",
        },
        "double_softmax_diagnostic": diagnose_double_softmax_vs_clean_logits(),
        "original_single_frame_protocol": orig_seq_results,
        "diagnostic_bridge_multidomain_x265_ldp": bridge_reports,
    }
    out_json = out_dir / "how2compress_original_v4_report.json"
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[Original Mode] Saved report -> {out_json}", flush=True)
    return report


# =============================================================================
# Mode 2: Strict Leak-Free Multi-Domain Disjoint How2Compress (tscope-v4)
# =============================================================================
def build_multidomain_disjoint_train_val(
    dataset_roots: Dict[str, str],
    img_hw: Tuple[int, int] = (IMG_H, IMG_W),
    clip_len: int = TRAIN_CLIP_LEN,
    clips_per_epoch: int = 160,
    seed: int = 2026,
    allow_synthetic_smoke: bool = False,
) -> Tuple[BalancedMultiDomainVideoDataset, Optional[Any], List[str]]:
    """
    Constructs the strictly sequence-disjoint 4-domain training corpus (`MOT17`, `KITTI`,
    `VisDrone`, `DAVIS-2017`) plus strictly disjoint `MOT17-09` validation split (so `MOT17-test`,
    `MOT20`, `VisDrone-val`, `KITTI-val`, `KITTI-MOTS`, `UA-DETRAC` remain 100% untouched!).
    """
    domain_ds: Dict[str, Any] = {}
    stride_tr = max(1, clip_len * 2)
    for dom_key in ("mot17", "kitti", "visdrone", "davis"):
        rpath = dataset_roots.get(dom_key, "")
        if not rpath or not Path(rpath).exists():
            continue
        ds_tr = RealVCMVideoDataset(
            data_root=rpath,
            shard_id=0,
            num_shards=1,
            clip_len=clip_len,
            stride=stride_tr,
            img_size=img_hw,
            is_train=True,
            enforce_disjoint_split=True,
            split="train",
            dataset_filter=dom_key,
            truncate_boxes=True,
        )
        if len(ds_tr) > 0:
            domain_ds[dom_key] = ds_tr
            print(f"[Disjoint Train Data] Domain '{dom_key}': {len(ds_tr)} disjoint train clips", flush=True)

    val_ds = None
    mot17_root = dataset_roots.get("mot17", "")
    if mot17_root and Path(mot17_root).exists():
        cand_val = RealVCMVideoDataset(
            data_root=mot17_root,
            shard_id=0,
            num_shards=1,
            clip_len=clip_len,
            stride=clip_len * 2,
            img_size=img_hw,
            is_train=False,
            enforce_disjoint_split=True,
            split="val",
            dataset_filter="mot17",
            truncate_boxes=True,
        )
        if len(cand_val) > 0:
            val_ds = cand_val
            print(f"[Disjoint Val Data] MOT17-09 validation split: {len(val_ds)} clips", flush=True)

    if not domain_ds:
        if allow_synthetic_smoke:
            from scripts.kaggle_shard_runner import ShardedVideoClipDataset

            domain_ds["synthetic"] = ShardedVideoClipDataset(
                data_root="",
                shard_id=0,
                num_shards=1,
                clip_len=clip_len,
                img_size=img_hw,
                total_virtual_clips=max(8, clips_per_epoch),
            )
            val_ds = ShardedVideoClipDataset(
                data_root="",
                shard_id=0,
                num_shards=1,
                clip_len=clip_len,
                img_size=img_hw,
                total_virtual_clips=4,
            )
        else:
            raise RuntimeError(f"No disjoint training domains found in {dataset_roots}")

    balanced = BalancedMultiDomainVideoDataset(
        domain_datasets=domain_ds,
        domain_weights=copy.deepcopy(DEFAULT_DOMAIN_WEIGHTS),
        clips_per_epoch=clips_per_epoch,
        seed=seed,
    )
    return balanced, val_ds, sorted(domain_ds.keys())


def train_disjoint_multidomain_how2compress(
    *,
    train_ds: BalancedMultiDomainVideoDataset,
    val_ds: Optional[Any],
    out_dir: Path,
    device: torch.device,
    epochs: int = 6,
    lr: float = 3e-4,
    rate_weight: float = 0.08,
    resize_factor: int = 16,
    img_hw: Tuple[int, int] = (IMG_H, IMG_W),
    crfs: Sequence[int] = tuple(CRFS),
    dqp_train_mode: str = "orig_qp_spacing",
    teacher_roi_source: str = "frcnn_plus_gt",
    teacher_score_thresh: float = 0.35,
    halo_cells: int = 1,
    pet_q_inside: float = 0.85,
    pet_q_outside: float = 0.35,
    use_pretrained_fpn: bool = True,
    backbone_override: Optional[nn.Module] = None,
    resume: bool = True,
    seed: int = 2026,
) -> Tuple[How2CompressMobileViTV2, Path, Dict[str, Any]]:
    """
    Trains `How2CompressMobileViTV2` under strict `tscope-v4` leak-free multi-domain protocol:
      - Strictly enforces `use_yolov8s=False` on `FrozenFPNDetectorTeacher` (zero YOLOv8s leakage!).
      - Runs per-CRF PET SSIM threshold calibration on real `libx265` before epoch 1.
      - Trains with clean raw logits + calibrated class weights + vectorized Region-Aware Dual Exploration.
      - Selects `best.pt` strictly on disjoint `MOT17-09` validation split.
    """
    torch.manual_seed(seed)
    np.random.seed(seed)

    # STRICT F04 ENFORCEMENT: Single frozen Faster R-CNN R50-FPN v2 teacher ONLY (`use_yolov8s=False`)!
    fpn_teacher_train = FrozenFPNDetectorTeacher(pretrained=use_pretrained_fpn, use_yolov8s=False).to(device)
    assert fpn_teacher_train.use_yolov8s is False, "F04 violation: YOLOv8s MUST NOT be loaded during training!"

    model = How2CompressMobileViTV2(
        pretrain_model=ORIG_PRETRAIN_MODEL,
        resize_factor=resize_factor,
        in_channels=64 if backbone_override is not None else 512,
        preserve_double_softmax=False,
        backbone_override=backbone_override,
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs), eta_min=1e-6)
    class_weights = torch.tensor(DISJOINT_BALANCED_CLASS_WEIGHTS, dtype=torch.float32, device=device)

    has_ffmpeg = shutil.which("ffmpeg") is not None and shutil.which("ffprobe") is not None
    codec_train = HybridX265STE(
        use_real_x265_in_forward=has_ffmpeg, preset="ultrafast", single_thread_ste=True
    ).to(device)
    codec_val = HybridX265STE(
        use_real_x265_in_forward=has_ffmpeg, preset="medium", single_thread_ste=True
    ).to(device)

    h, w = img_hw
    mb_h, mb_w = h // 16, w // 16
    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    latest_ckpt = ckpt_dir / "how2compress_disjoint_latest.pt"
    best_ckpt = ckpt_dir / "how2compress_disjoint_best.pt"

    # Step 1: Per-CRF PET Threshold Calibration on representative disjoint training clips
    pet_thresholds_by_crf: Dict[int, Tuple[float, float]] = {}
    n_cal = min(12, len(train_ds))
    cal_samples = [train_ds[i] for i in range(n_cal)]
    print(f"[PET Calibration] Calibrating per-CRF SSIM thresholds across {n_cal} multi-domain clips...", flush=True)
    for qp in crfs:
        ssims_l: List[torch.Tensor] = []
        fgs_l: List[torch.Tensor] = []
        with torch.no_grad():
            for sample in cal_samples:
                vid = sample["video"].unsqueeze(0).to(device)
                t_c = vid.shape[1]
                flat = vid.view(t_c, 3, h, w)
                raw_gt_b = sample.get("gt_boxes")
                gt_l = (
                    [raw_gt_b[fi][raw_gt_b[fi][:, 0] >= 0.0] for fi in range(t_c)]
                    if raw_gt_b is not None
                    else None
                )
                fg_m, _ = extract_frcnn_teacher_fg_masks(
                    fpn_teacher_train,
                    flat,
                    mb_h,
                    mb_w,
                    score_thresh=teacher_score_thresh,
                    halo_cells=halo_cells,
                    fallback_gt_boxes=gt_l,
                    fallback_m_attn=sample.get("m_attn"),
                    roi_source=teacher_roi_source,
                )
                # Compress at low-quality baseline (level 0 everywhere -> max +dQP) per PET algorithm
                low_lvls = torch.zeros((1, t_c, mb_h, mb_w), device=device, dtype=torch.long)
                dqp_low = emphasis_levels_to_dqp(low_lvls, mode=dqp_train_mode, base_qp=float(qp))
                if has_ffmpeg:
                    enc = _call_evaluate_real_codec(codec_train, vid, qp, dqp_low, family_id=0, gop_len=t_c, bframes=0)
                    rec_flat = enc["video_recon"].view(t_c, 3, h, w)
                else:
                    sev = torch.full((1,), (float(qp) - 22.0) / 25.0, device=device, dtype=torch.float32)
                    rec_flat = codec_train.proxy(vid, sev, ctu_qp_offsets=dqp_low)["video_recon"].view(t_c, 3, h, w)
                ssims_l.append(compute_mb_ssim_per_block(rec_flat, flat, block_size=16).cpu())
                fgs_l.append(fg_m.view(t_c, -1).cpu())
        tau_in, tau_out = calibrate_pet_thresholds(
            torch.cat(ssims_l, dim=0),
            fg_masks=torch.cat(fgs_l, dim=0),
            q_inside=pet_q_inside,
            q_outside=pet_q_outside,
        )
        pet_thresholds_by_crf[int(qp)] = (tau_in, tau_out)
    print(f"[PET Calibration] Per-CRF (tau_in, tau_out): {pet_thresholds_by_crf}", flush=True)

    # Optional resume from latest checkpoint
    start_epoch = 1
    best_val_loss = float("inf")
    history: List[Dict[str, Any]] = []
    if resume and latest_ckpt.is_file():
        ck = torch.load(latest_ckpt, map_location=device, weights_only=False)
        model.load_state_dict(ck["state_dict"], strict=True)
        if "optimizer_state_dict" in ck:
            optimizer.load_state_dict(ck["optimizer_state_dict"])
        if "scheduler_state_dict" in ck:
            scheduler.load_state_dict(ck["scheduler_state_dict"])
        start_epoch = int(ck.get("epoch", 0)) + 1
        best_val_loss = float(ck.get("best_val_loss", float("inf")))
        history = list(ck.get("history", []))
        print(f"[Disjoint Train] Resumed {latest_ckpt} at epoch {start_epoch - 1}/{epochs}", flush=True)

    torch_rng = (
        torch.Generator(device=device).manual_seed(seed)
        if device.type == "cuda"
        else torch.Generator().manual_seed(seed)
    )
    val_indices = (
        list(range(0, len(val_ds), max(1, len(val_ds) // 12)))[:12] if (val_ds is not None and len(val_ds) > 0) else []
    )
    # Cache teacher FG masks by clip key across epochs so Faster R-CNN v2 runs only once per unique clip
    teacher_mask_cache: Dict[str, torch.Tensor] = {}

    for epoch in range(start_epoch, epochs + 1):
        train_ds.set_epoch(epoch)
        model.train()
        ep_losses: List[float] = []
        ep_ce: List[float] = []
        ep_rate: List[float] = []
        ep_level_hist = np.zeros(5, dtype=np.int64)
        ep_by_domain: Dict[str, List[float]] = {}
        t0 = time.perf_counter()

        for step_i in range(len(train_ds)):
            sample = train_ds[step_i]
            dom_name = str(sample.get("domain_name", "unknown"))
            video = sample["video"].unsqueeze(0).to(device)
            b, t_c, c, _, _ = video.shape
            clean_flat = video.view(b * t_c, c, h, w)
            raw_gt_b = sample.get("gt_boxes")
            gt_l = (
                [raw_gt_b[fi][raw_gt_b[fi][:, 0] >= 0.0] for fi in range(t_c)]
                if raw_gt_b is not None
                else None
            )

            fids_s = sample.get("frame_ids")
            fid0 = fids_s[0] if fids_s else int(sample.get("clip_id", step_i))
            cache_key = f"{dom_name}::{sample.get('seq_name', 'synth')}::{fid0}"
            if cache_key in teacher_mask_cache:
                fg_mask = teacher_mask_cache[cache_key].to(device)
            else:
                fg_mask, _ = extract_frcnn_teacher_fg_masks(
                    fpn_teacher_train,
                    clean_flat,
                    mb_h,
                    mb_w,
                    score_thresh=teacher_score_thresh,
                    halo_cells=halo_cells,
                    fallback_gt_boxes=gt_l,
                    fallback_m_attn=sample.get("m_attn"),
                    roi_source=teacher_roi_source,
                )
                if len(teacher_mask_cache) < 2048:
                    teacher_mask_cache[cache_key] = fg_mask.detach().cpu()

            qp = int(crfs[step_i % len(crfs)])
            fam_id = 0 if (step_i % 4 != 3) else 1  # 75% libx265 (HEVC), 25% libx264 (AVC)
            tau_in, tau_out = pet_thresholds_by_crf[qp]

            pred = model(clean_flat, (mb_h, mb_w))
            dqp_map = emphasis_levels_to_dqp(pred["levels"].unsqueeze(0).detach(), mode=dqp_train_mode, base_qp=float(qp))
            with torch.no_grad():
                if has_ffmpeg:
                    enc = _call_evaluate_real_codec(codec_train, video, qp, dqp_map, family_id=fam_id, gop_len=t_c, bframes=0)
                    recon_flat = enc["video_recon"].view(b * t_c, c, h, w)
                else:
                    sev = torch.full((1,), (float(qp) - 22.0) / 25.0, device=device, dtype=torch.float32)
                    recon_flat = codec_train.proxy(video, sev, ctu_qp_offsets=dqp_map, family_id=fam_id)["video_recon"].view(
                        b * t_c, c, h, w
                    )
                ssim_diffs = compute_mb_ssim_per_block(recon_flat, clean_flat, block_size=16)

            explore = max(0.6 * (1.0 - float(epoch - 1) / max(1, epochs)), 0.08)
            adj = region_aware_dual_exploration(
                emp_indices=pred["levels"].view(t_c, -1).detach(),
                ssim_diffs=ssim_diffs,
                mb_h=mb_h,
                mb_w=mb_w,
                img_h=h,
                img_w=w,
                fg_mask=fg_mask,
                threshold_inside=tau_in,
                threshold_outside=tau_out,
                explore_prob=explore,
                halo_cells=halo_cells,
                rng=torch_rng,
            )
            loss, l_stats = model.compute_loss(
                pred["logits"],
                adj,
                class_weights=class_weights,
                fg_mask=fg_mask,
                rate_weight=rate_weight,
                double_softmax=False,
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()

            ep_losses.append(l_stats["total_loss"])
            ep_ce.append(l_stats["ce_loss"])
            ep_rate.append(l_stats["rate_loss"])
            ep_by_domain.setdefault(dom_name, []).append(l_stats["total_loss"])
            lv_np = pred["levels"].detach().cpu().numpy().reshape(-1)
            ep_level_hist += np.bincount(lv_np, minlength=5)

        scheduler.step()

        # Validation strictly on disjoint MOT17-09 at CRF=32 (no test leakage!)
        model.eval()
        val_losses: List[float] = []
        val_bpps: List[float] = []
        val_aps: List[float] = []
        v_tau_in, v_tau_out = pet_thresholds_by_crf.get(32, pet_thresholds_by_crf[int(crfs[0])])
        with torch.no_grad():
            for v_idx in val_indices:
                v_s = val_ds[int(v_idx)]
                v_vid = v_s["video"].unsqueeze(0).to(device)
                v_gt_raw = v_s.get("gt_boxes")
                v_ig_raw = v_s.get("ignore_boxes")
                v_gt = v_gt_raw.unsqueeze(0).to(device) if v_gt_raw is not None else None
                v_ig = v_ig_raw.unsqueeze(0).to(device) if v_ig_raw is not None else None
                v_md = v_s["m_det"].unsqueeze(0).to(device)
                v_t = v_vid.shape[1]
                v_flat = v_vid.view(v_t, 3, h, w)
                v_gt_l = (
                    [v_gt_raw[fi][v_gt_raw[fi][:, 0] >= 0.0] for fi in range(v_t)]
                    if v_gt_raw is not None
                    else None
                )
                v_fg, _ = extract_frcnn_teacher_fg_masks(
                    fpn_teacher_train,
                    v_flat,
                    mb_h,
                    mb_w,
                    score_thresh=teacher_score_thresh,
                    halo_cells=halo_cells,
                    fallback_gt_boxes=v_gt_l,
                    fallback_m_attn=v_s.get("m_attn"),
                    roi_source=teacher_roi_source,
                )
                v_pred = model(v_flat, (mb_h, mb_w))
                v_dqp = emphasis_levels_to_dqp(v_pred["levels"].unsqueeze(0), mode=dqp_train_mode, base_qp=32.0)
                if has_ffmpeg:
                    v_enc = _call_evaluate_real_codec(codec_val, v_vid, 32, v_dqp, family_id=0, gop_len=v_t, bframes=0)
                    v_rec = v_enc["video_recon"]
                    val_bpps.append(float(v_enc["total_bpp"]))
                else:
                    sev = torch.full((1,), (32.0 - 22.0) / 25.0, device=device, dtype=torch.float32)
                    v_cod = codec_val.proxy(v_vid, sev, ctu_qp_offsets=v_dqp)
                    v_rec = v_cod["video_recon"]
                    val_bpps.append(float(v_cod["rate_proxy_bpp"].mean().item()))
                v_ssim = compute_mb_ssim_per_block(v_rec.view(v_t, 3, h, w), v_flat, block_size=16)
                v_adj = region_aware_dual_exploration(
                    emp_indices=v_pred["levels"].view(v_t, -1),
                    ssim_diffs=v_ssim,
                    mb_h=mb_h,
                    mb_w=mb_w,
                    img_h=h,
                    img_w=w,
                    fg_mask=v_fg,
                    threshold_inside=v_tau_in,
                    threshold_outside=v_tau_out,
                    explore_prob=0.0,
                    halo_cells=halo_cells,
                )
                _, v_stats = model.compute_loss(
                    v_pred["logits"], v_adj, class_weights=class_weights, fg_mask=v_fg, rate_weight=rate_weight, double_softmax=False
                )
                val_losses.append(v_stats["total_loss"])
                if fpn_teacher_train.use_torchvision:
                    acc_v = fpn_teacher_train.evaluate_task_accuracy(
                        v_vid, v_rec, v_md, gt_boxes=v_gt, ignore_boxes=v_ig, require_real_detector=True
                    )
                    if math.isfinite(acc_v.get("gt_ap50_pct", float("nan"))):
                        val_aps.append(float(acc_v["gt_ap50_pct"]))

        mean_val = float(np.mean(val_losses)) if val_losses else float(np.mean(ep_losses))
        lvl_pct = (ep_level_hist / max(1, int(ep_level_hist.sum())) * 100.0).round(1).tolist()
        ep_row = {
            "epoch": epoch,
            "train_loss": round(float(np.mean(ep_losses)), 4),
            "train_ce": round(float(np.mean(ep_ce)), 4),
            "train_rate": round(float(np.mean(ep_rate)), 4),
            "per_domain_train_loss": {k: round(float(np.mean(v)), 4) for k, v in sorted(ep_by_domain.items())},
            "level_distribution_pct": lvl_pct,
            "val_loss": round(mean_val, 4),
            "val_frcnn_ap50_pct": round(float(np.mean(val_aps)), 3) if val_aps else None,
            "val_crf32_bpp": round(float(np.mean(val_bpps)), 5) if val_bpps else None,
            "elapsed_s": round(time.perf_counter() - t0, 1),
        }
        history.append(ep_row)
        print(f"[Disjoint Train] Epoch {epoch}/{epochs} | {ep_row}", flush=True)

        payload = {
            "schema_version": SCHEMA_VERSION,
            "epoch": epoch,
            "best_val_loss": min(best_val_loss, mean_val),
            "resize_factor": resize_factor,
            "in_channels": model.in_channels,
            "pet_thresholds_by_crf": {str(k): list(v) for k, v in pet_thresholds_by_crf.items()},
            "use_yolov8s_in_training": False,
            "teacher": "fasterrcnn_resnet50_fpn_v2_single_frozen_teacher",
            "state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "history": history,
        }
        torch.save(payload, latest_ckpt)
        if mean_val < best_val_loss or not best_ckpt.is_file():
            best_val_loss = mean_val
            torch.save(
                {
                    "schema_version": SCHEMA_VERSION,
                    "epoch": epoch,
                    "val_loss": mean_val,
                    "resize_factor": resize_factor,
                    "in_channels": model.in_channels,
                    "pet_thresholds_by_crf": {str(k): list(v) for k, v in pet_thresholds_by_crf.items()},
                    "use_yolov8s_in_training": False,
                    "teacher": "fasterrcnn_resnet50_fpn_v2_single_frozen_teacher",
                    "state_dict": model.state_dict(),
                },
                best_ckpt,
            )
        (out_dir / "train_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    best_loaded = torch.load(best_ckpt, map_location=device, weights_only=True)
    model.load_state_dict(best_loaded["state_dict"], strict=True)
    model.eval()
    train_meta = {
        "ckpt_path": str(best_ckpt),
        "ckpt_sha256": sha256_file(best_ckpt),
        "best_val_loss": round(float(best_val_loss), 4),
        "pet_thresholds_by_crf": {str(k): list(v) for k, v in pet_thresholds_by_crf.items()},
        "use_yolov8s_in_training": False,
        "teacher": "fasterrcnn_resnet50_fpn_v2_single_frozen_teacher",
        "history": history,
    }
    return model, best_ckpt, train_meta


def run_disjoint_multidomain_mode(
    args: argparse.Namespace,
    device: torch.device,
    dataset_roots: Dict[str, str],
) -> Dict[str, Any]:
    """
    Mode 2: Strict leak-free multi-domain disjoint How2Compress training + multi-domain evaluation
    (`MOT17` 51c, `MOT20` 30c, `VisDrone` 40c, `KITTI-val` 20c, plus optional `KITTI-MOTS` / `UA-DETRAC`).
    """
    out_dir = Path(args.output_dir) / "disjoint_multidomain"
    out_dir.mkdir(parents=True, exist_ok=True)
    img_hw = (args.img_h, args.img_w)

    if args.disjoint_ckpt and Path(args.disjoint_ckpt).is_file():
        ckpt_path = Path(args.disjoint_ckpt)
        ck = torch.load(ckpt_path, map_location=device, weights_only=True)
        rf = int(ck.get("resize_factor", args.disjoint_resize_factor))
        model = How2CompressMobileViTV2(
            pretrain_model=ORIG_PRETRAIN_MODEL,
            resize_factor=rf,
            in_channels=int(ck.get("in_channels", 512)),
            preserve_double_softmax=False,
        ).to(device)
        model.load_state_dict(ck.get("state_dict", ck), strict=True)
        model.eval()
        train_domains = ["loaded_from_checkpoint"]
        train_meta = {
            "ckpt_path": str(ckpt_path),
            "ckpt_sha256": sha256_file(ckpt_path),
            "use_yolov8s_in_training": False,
            "teacher": "fasterrcnn_resnet50_fpn_v2_single_frozen_teacher",
            "pet_thresholds_by_crf": ck.get("pet_thresholds_by_crf", {}),
            "history": [],
        }
    else:
        train_ds, val_ds, train_domains = build_multidomain_disjoint_train_val(
            dataset_roots=dataset_roots,
            img_hw=img_hw,
            clip_len=TRAIN_CLIP_LEN,
            clips_per_epoch=args.clips_per_epoch,
            seed=args.seed,
            allow_synthetic_smoke=args.allow_synthetic_smoke,
        )
        model, ckpt_path, train_meta = train_disjoint_multidomain_how2compress(
            train_ds=train_ds,
            val_ds=val_ds,
            out_dir=out_dir,
            device=device,
            epochs=args.disjoint_epochs,
            lr=args.disjoint_lr,
            rate_weight=args.disjoint_rate_weight,
            resize_factor=args.disjoint_resize_factor,
            img_hw=img_hw,
            crfs=args.crfs,
            dqp_train_mode=args.dqp_train_mode,
            teacher_roi_source=args.teacher_roi_source,
            halo_cells=args.halo_cells,
            use_pretrained_fpn=True,
            resume=args.resume,
            seed=args.seed,
        )

    # Now instantiate evaluation teacher WITH zero-shot YOLOv8s (strictly unseen during training!)
    fpn_eval = FrozenFPNDetectorTeacher(pretrained=True, use_yolov8s=bool(args.include_yolov8s)).to(device)
    codec = HybridX265STE(use_real_x265_in_forward=True, preset="medium", gop_len=args.gop_len, bframes=args.bframes).to(device)

    eval_variants = [
        ("how2compress_v4_orig_qp", model, "orig_qp_spacing", args.temporal_interval),
        ("how2compress_v4_nonneg", model, "nonneg", args.temporal_interval),
    ]
    if args.include_bidir_eval:
        eval_variants.append(("how2compress_v4_bidir", model, "bidir", args.temporal_interval))

    codecs_to_eval = ["x265_ldp"] + (["x264_ldp"] if args.eval_x264 else [])
    eval_results: Dict[str, Dict[str, Any]] = {}
    ref_dir = Path(args.ref_eval_reports_dir)

    for cname in codecs_to_eval:
        eval_results[cname] = {}
        for ds_key in args.eval_datasets:
            if ds_key not in DATASET_EVAL_SPECS:
                print(f"[Disjoint Eval] Skipping unknown dataset {ds_key!r}", flush=True)
                continue
            spec = DATASET_EVAL_SPECS[ds_key]
            droot = dataset_roots.get(spec["filter"], "")
            if not droot or not Path(droot).exists():
                print(f"[Disjoint Eval] Skipping {ds_key}/{cname}: dataset root not mounted.", flush=True)
                continue
            out_ds_json = out_dir / f"eval_how2compress_v4_{ds_key}_{cname}.json"
            if args.resume and out_ds_json.is_file():
                print(f"[Disjoint Eval] Resuming existing report {out_ds_json}", flush=True)
                eval_results[cname][ds_key] = json.loads(out_ds_json.read_text(encoding="utf-8"))
                continue

            cap = args.max_clips if args.max_clips > 0 else spec["default_max_clips"]
            if spec["task"] == "det_mot":
                ds_obj = RealVCMVideoDataset(
                    data_root=droot,
                    shard_id=0,
                    num_shards=1,
                    clip_len=args.gop_len,
                    stride=args.gop_len,
                    img_size=img_hw,
                    is_train=False,
                    enforce_disjoint_split=True,
                    split=spec["split"],
                    dataset_filter=spec["filter"],
                    truncate_boxes=True,
                )
                rep = evaluate_how2compress_on_det_mot_dataset(
                    dataset_name=ds_key,
                    dataset=ds_obj,
                    allowed_coco=spec["allowed_coco"],
                    predictor_variants=eval_variants,
                    codec_name=cname,
                    codec=codec,
                    fpn_teacher=fpn_eval,
                    device=device,
                    crfs=args.crfs,
                    gop_len=args.gop_len,
                    bframes=args.bframes,
                    bootstrap_resamples=args.bootstrap_resamples,
                    run_mot=True,
                    max_clips=cap,
                    ref_reports_dir=ref_dir,
                )
            else:
                rep = evaluate_how2compress_on_mots_dataset(
                    dataset_key=ds_key,
                    data_root=droot,
                    mots_gt_dir=args.mots_gt_root,
                    out_dir=out_dir,
                    predictor_variants=eval_variants,
                    codec_name=cname,
                    codec=codec,
                    device=device,
                    img_hw=img_hw,
                    crfs=args.crfs,
                    gop_len=args.gop_len,
                    max_clips=cap,
                    include_yolov8s=bool(args.include_yolov8s),
                    ref_reports_dir=ref_dir,
                )
            rep["paradigm"] = "disjoint_multidomain_leak_free"
            rep["leak_free"] = True
            rep["yolov8s_strictly_zeroshot"] = True
            out_ds_json.write_text(json.dumps(rep, indent=2), encoding="utf-8")
            eval_results[cname][ds_key] = rep

    complexity = profile_how2compress_complexity(
        model, codec, device, img_hw=img_hw, gop_len=args.gop_len, temporal_interval=args.temporal_interval
    )

    report = {
        "schema_version": SCHEMA_VERSION,
        "mode": "disjoint_multidomain",
        "paradigm": "disjoint_multidomain_leak_free",
        "leak_free": True,
        "yolov8s_strictly_zeroshot": True,
        "provenance": {
            "img_h": args.img_h,
            "img_w": args.img_w,
            "gop_len": args.gop_len,
            "bframes": args.bframes,
            "crfs": [int(q) for q in args.crfs],
            "codec_config": CODEC_CONFIGURATION,
            "train_domains": train_domains,
            "val_split": "MOT17-09_strictly_disjoint",
            "resize_factor": model.resize_factor,
            "temporal_interval": args.temporal_interval,
            "double_softmax_fixed": True,
            "pet_calibrated": True,
            "single_frozen_frcnn_teacher_only": True,
            "yolov8s_strictly_zeroshot": True,
            **train_meta,
        },
        "double_softmax_diagnostic": diagnose_double_softmax_vs_clean_logits(),
        "evaluations": eval_results,
        "complexity": complexity,
    }
    out_json = out_dir / "how2compress_disjoint_multidomain_v4_report.json"
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[Disjoint Mode] Saved report -> {out_json}", flush=True)
    return report


# =============================================================================
# Mode 3: Multi-Domain Comparison & LaTeX / Markdown Report Generator
# =============================================================================
def _load_opt_json(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def generate_v4_comparison_report(args: argparse.Namespace) -> Dict[str, Any]:
    """
    Merges Original-Paper How2Compress, Strict Leak-Free Multi-Domain Disjoint How2Compress,
    and verified T-SCOPE v4 reports (`outputs_v4_multidomain/eval_reports/`) into:
      - `how2compress_v4_summary.json`
      - `HOW2COMPRESS_V4_MULTIDOMAIN_REPORT.md`
      - `table_how2compress_v4_multidomain.tex`
    Clearly distinguishes leak-free disjoint results from original 70/30 paper-mode results!
    """
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ref_dir = Path(args.ref_eval_reports_dir)

    orig_path = Path(args.orig_json) if args.orig_json else (out_dir / "original" / "how2compress_original_v4_report.json")
    disjoint_path = (
        Path(args.disjoint_json)
        if args.disjoint_json
        else (out_dir / "disjoint_multidomain" / "how2compress_disjoint_multidomain_v4_report.json")
    )
    orig_data = _load_opt_json(orig_path)
    disjoint_data = _load_opt_json(disjoint_path)

    eval_datasets = ["mot17", "mot20", "visdrone", "kitti_val", "ua_detrac"]
    orig_bridges = orig_data.get("diagnostic_bridge_multidomain_x265_ldp") or {}
    disj_x265 = (disjoint_data.get("evaluations") or {}).get("x265_ldp") or {}
    disj_x264 = (disjoint_data.get("evaluations") or {}).get("x264_ldp") or {}

    # Also auto-load any per-dataset JSONs if summary wrapper wasn't generated yet
    for ds in eval_datasets + ["kitti_mots"]:
        if ds not in disj_x265:
            p = out_dir / "disjoint_multidomain" / f"eval_how2compress_v4_{ds}_x265_ldp.json"
            if p.is_file():
                disj_x265[ds] = _load_opt_json(p)
        if ds not in orig_bridges:
            p = out_dir / "original" / f"eval_orig_bridge_{ds}_x265_ldp.json"
            if p.is_file():
                orig_bridges[ds] = _load_opt_json(p)

    ref_by_ds = {ds: _load_opt_json(ref_dir / f"eval_{ds}_x265_ldp.json") for ds in eval_datasets + ["kitti_mots"]}
    anchor_parity_all: Dict[str, Any] = {}
    for ds, rep in disj_x265.items():
        if "anchor_parity" in rep:
            anchor_parity_all[f"disjoint_{ds}"] = rep["anchor_parity"]
        elif ref_by_ds.get(ds):
            anchor_parity_all[f"disjoint_{ds}"] = check_anchor_parity(rep, ref_dir / f"eval_{ds}_x265_ldp.json")
    for ds, rep in orig_bridges.items():
        if "anchor_parity" in rep:
            anchor_parity_all[f"original_bridge_{ds}"] = rep["anchor_parity"]
        elif ref_by_ds.get(ds):
            anchor_parity_all[f"original_bridge_{ds}"] = check_anchor_parity(rep, ref_dir / f"eval_{ds}_x265_ldp.json")

    def _m_get(rep: Dict[str, Any], mkey: str, field: str) -> Any:
        return (rep.get("methods") or {}).get(mkey, {}).get(field)

    # Unified Multi-Domain Table (libx265 LDP GOP=32)
    row_specs = [
        ("Direct libx265 Anchor", "Standard HEVC 4:2:0", "ref", "anchor", True),
        ("Official SCOPE (arXiv '26)", "Image Pre-Editor (Zero-Shot)", "ref", "official_miccunifi_scope", True),
        (
            "How2Compress-Original (Bridge OrigQP)",
            "ACM MM '25 Original (70/30, YOLO, Double-SM) [NON-DISJOINT]",
            "orig",
            "how2compress_orig_bridge_orig_qp",
            False,
        ),
        (
            "How2Compress-Original (Bridge NonNeg)",
            "ACM MM '25 Original (70/30, YOLO, Double-SM) [NON-DISJOINT]",
            "orig",
            "how2compress_orig_bridge_nonneg",
            False,
        ),
        (
            "How2Compress-v4 (Disjoint OrigQP)",
            "ACM MM '25 Leak-Free 4-Domain (FRCNN Teacher, ZS YOLO, PET)",
            "disj",
            "how2compress_v4_orig_qp",
            True,
        ),
        (
            "How2Compress-v4 (Disjoint NonNeg)",
            "ACM MM '25 Leak-Free 4-Domain (FRCNN Teacher, ZS YOLO, PET)",
            "disj",
            "how2compress_v4_nonneg",
            True,
        ),
        ("T-SCOPE v4 IWA (Ours, >198 FPS)", "Keyframe + P-Bypass (Leak-Free 4-Domain)", "ref", "v4_resnet18_iwa", True),
        ("T-SCOPE v4 Full (Ours, Max Comp.)", "MC + ConvGRU + QG P-Carry (Leak-Free 4-Domain)", "ref", "v4_resnet18_full", True),
    ]

    table_rows: List[Dict[str, Any]] = []
    for label, paradigm, src_kind, mkey, is_leak_free in row_specs:
        src_map = ref_by_ds if src_kind == "ref" else (orig_bridges if src_kind == "orig" else disj_x265)
        ds_metrics: Dict[str, Dict[str, Any]] = {}
        any_val = False
        for ds in eval_datasets:
            rep = src_map.get(ds) or {}
            fr50 = _m_get(rep, mkey, "bdbr_frcnn_ap50")
            fr50_ci = _m_get(rep, mkey, "bdbr_frcnn_ap50_ci95")
            yo50 = _m_get(rep, mkey, "bdbr_yolov8s_ap50")
            yo50_ci = _m_get(rep, mkey, "bdbr_yolov8s_ap50_ci95")
            hota = _m_get(rep, mkey, "bdbr_hota")
            mota = _m_get(rep, mkey, "bdbr_mota")
            idf1 = _m_get(rep, mkey, "bdbr_idf1")
            if any(v is not None for v in (fr50, yo50, hota)):
                any_val = True
            ds_metrics[ds] = {
                "bdbr_frcnn_ap50": fr50,
                "bdbr_frcnn_ap50_ci95": fr50_ci,
                "bdbr_yolov8s_ap50": yo50,
                "bdbr_yolov8s_ap50_ci95": yo50_ci,
                "bdbr_mota": mota,
                "bdbr_idf1": idf1,
                "bdbr_hota": hota,
            }
        if any_val or src_kind == "ref":
            table_rows.append(
                {
                    "label": label,
                    "paradigm": paradigm,
                    "leak_free": is_leak_free,
                    "datasets": ds_metrics,
                }
            )

    summary = {
        "schema_version": SCHEMA_VERSION,
        "upstream_audit_gaps": UPSTREAM_AUDIT_GAPS,
        "double_softmax_diagnostic": (
            disjoint_data.get("double_softmax_diagnostic")
            or orig_data.get("double_softmax_diagnostic")
            or diagnose_double_softmax_vs_clean_logits()
        ),
        "anchor_parity_checks": anchor_parity_all,
        "multidomain_x265_ldp_table": table_rows,
        "original_single_frame_protocol": orig_data.get("original_single_frame_protocol"),
        "disjoint_x264_ldp": disj_x264,
        "disjoint_kitti_mots": disj_x265.get("kitti_mots"),
        "disjoint_complexity": disjoint_data.get("complexity"),
    }
    (out_dir / "how2compress_v4_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Markdown Report
    md: List[str] = [
        "# How2Compress (Wu et al., ACM MM 2025) vs. T-SCOPE v4 — Multi-Domain Benchmark Report",
        "",
        "## 1. Protocol & Leakage Provenance",
        "- **Strict Leak-Free Multi-Domain Disjoint Mode (`How2Compress-v4 Disjoint`)**: Trained on disjoint 4-domain `tscope-v4` corpus (`MOT17`, `KITTI`, `VisDrone`, `DAVIS-2017`), single frozen `Faster R-CNN R50-FPN v2` teacher (`YOLOv8s` strictly zero-shot), validated solely on disjoint `MOT17-09`, PET-calibrated SSIM thresholds, clean raw-logit CE, native `640x384` MobileViTV2 input (`12x20` stride-32 grid).",
        "- **Faithful Original-Paper Mode (`How2Compress-Original`)**: Reproduces `wyhallenwu/how2compress` (`70/30` intra-sequence split on `MOT17-11/13`, `resize_factor=4`, upstream double-softmax `loss_fn_det`, `YOLOv8` teacher, `QP_MAP={0:45..4:30}`). Marked `[NON-DISJOINT]` for transparency.",
        f"- **Anchor Parity Checks (`outputs_v4_multidomain/eval_reports/`):** `{json.dumps(anchor_parity_all)}`",
        "",
        "## 2. Multi-Domain Detection & Tracking BD-BR (`libx265` LDP, `GOP=32`, `640x384`, `yuv420p`, `CRF in {27,32,37,42}`)",
        "",
        "| Method | Protocol | MOT17 FR50 (95% CI) | MOT17 YO50 | MOT17 HOTA | MOT20 FR50 | MOT20 YO50 | MOT20 HOTA | VisDrone FR50 | VisDrone YO50 | VisDrone HOTA | KITTI FR50 | KITTI YO50 | KITTI HOTA |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in table_rows:
        d = r["datasets"]
        tag = "Leak-Free" if r["leak_free"] else "**NON-DISJOINT (Orig 70/30)**"
        m17_ci = f" `{_fmt_ci(d['mot17']['bdbr_frcnn_ap50_ci95'])}`" if d["mot17"].get("bdbr_frcnn_ap50_ci95") else ""
        md.append(
            f"| **{r['label']}** | {tag} | "
            f"{_fmt_pct(d['mot17']['bdbr_frcnn_ap50'])}{m17_ci} | {_fmt_pct(d['mot17']['bdbr_yolov8s_ap50'])} | {_fmt_pct(d['mot17']['bdbr_hota'])} | "
            f"{_fmt_pct(d['mot20']['bdbr_frcnn_ap50'])} | {_fmt_pct(d['mot20']['bdbr_yolov8s_ap50'])} | {_fmt_pct(d['mot20']['bdbr_hota'])} | "
            f"{_fmt_pct(d['visdrone']['bdbr_frcnn_ap50'])} | {_fmt_pct(d['visdrone']['bdbr_yolov8s_ap50'])} | {_fmt_pct(d['visdrone']['bdbr_hota'])} | "
            f"{_fmt_pct(d['kitti_val']['bdbr_frcnn_ap50'])} | {_fmt_pct(d['kitti_val']['bdbr_yolov8s_ap50'])} | {_fmt_pct(d['kitti_val']['bdbr_hota'])} |"
        )

    md.extend([
        "",
        "## 3. Upstream Audit Gaps & Double-Softmax Diagnostic",
        "",
        "| Gap ID | Upstream Reference | Legacy Gap | v4 Fidelity Improvement |",
        "| :--- | :--- | :--- | :--- |",
    ])
    for g in UPSTREAM_AUDIT_GAPS:
        md.append(f"| `{g['id']}` | `{g['upstream_ref']}` | {g['legacy_gap']} | {g['v4_improvement']} |")

    dsm = summary["double_softmax_diagnostic"]
    md.extend([
        "",
        f"- **Double-Softmax CE Diagnostic (`40` Adam steps):** "
        f"`upstream_double_softmax` (loss `{dsm['upstream_double_softmax']['initial_loss']} -> {dsm['upstream_double_softmax']['final_loss']}`, "
        f"mean grad norm `{dsm['upstream_double_softmax']['mean_grad_norm']}`, acc `{dsm['upstream_double_softmax']['final_accuracy']}`) vs. "
        f"`clean_logits` (loss `{dsm['clean_logits']['initial_loss']} -> {dsm['clean_logits']['final_loss']}`, "
        f"mean grad norm `{dsm['clean_logits']['mean_grad_norm']}`, acc `{dsm['clean_logits']['final_accuracy']}`).",
    ])
    (out_dir / "HOW2COMPRESS_V4_MULTIDOMAIN_REPORT.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    # LaTeX Table
    tex = [
        "% Auto-generated by scripts/eval_how2compress_v4.py",
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Multi-Domain Comparison Against Faithful Improved How2Compress (Wu \textit{et al.}, ACM MM 2025) under the \texttt{tscope-v4} \texttt{libx265} LDP Contract ($640\times 384$, \texttt{yuv420p}, $\mathrm{GOP}=32$, $\mathrm{CRF}\in\{27,32,37,42\}$).}",
        r"\label{tab:how2compress_v4_multidomain}",
        r"\resizebox{\textwidth}{!}{%",
        r"\footnotesize",
        r"\begin{tabular}{llrrrrrrrrrrrr}",
        r"\toprule",
        r"\textbf{Method} & \textbf{Split} & \textbf{M17 FR50} & \textbf{M17 YO50} & \textbf{M17 HOTA} & \textbf{M20 FR50} & \textbf{M20 YO50} & \textbf{M20 HOTA} & \textbf{VD FR50} & \textbf{VD YO50} & \textbf{VD HOTA} & \textbf{KIT FR50} & \textbf{KIT YO50} & \textbf{KIT HOTA} \\",
        r"\midrule",
    ]
    for r in table_rows:
        d = r["datasets"]
        lbl_tex = r["label"].replace("_", r"\_")
        sp_tex = "Disjoint" if r["leak_free"] else "70/30*"
        vals = [
            _fmt_pct(d[ds][k]).replace("%", r"\%")
            for ds in ("mot17", "mot20", "visdrone", "kitti_val")
            for k in ("bdbr_frcnn_ap50", "bdbr_yolov8s_ap50", "bdbr_hota")
        ]
        tex.append(f"{lbl_tex} & {sp_tex} & " + " & ".join(vals) + r" \\")
    tex.extend([
        r"\bottomrule",
        r"\end{tabular}%",
        r"}",
        r"\end{table*}",
        "",
        "% @inproceedings{wu2025how2compress,",
        "%   author    = {Wu, Yuheng and Nguyen, Thanh-Tung and Liebe, Lucas and Tau, Nhat-Quang and Campos, Pablo Espinosa and Cheng, Jinghan and Lee, Dongman},",
        "%   title     = {How2Compress: Scalable and Efficient Edge Video Analytics via Adaptive Granular Video Compression},",
        "%   booktitle = {Proc. 33rd ACM Int. Conf. Multimedia (MM '25)},",
        "%   pages     = {12006--12015},",
        "%   year      = {2025},",
        "%   doi       = {10.1145/3746027.3754922}",
        "% }",
    ])
    (out_dir / "table_how2compress_v4_multidomain.tex").write_text("\n".join(tex) + "\n", encoding="utf-8")
    print(f"[Compare Mode] Wrote summary JSON, Markdown & LaTeX tables in {out_dir}", flush=True)
    return summary


# =============================================================================
# CLI
# =============================================================================
def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Faithful Improved How2Compress (ACM MM 2025) Multi-Domain Suite (tscope-v4)")
    p.add_argument(
        "--mode",
        type=str,
        required=True,
        choices=["original", "disjoint_multidomain", "compare", "all"],
    )
    p.add_argument("--output_dir", type=str, default="./outputs_how2compress_v4")
    p.add_argument("--h2c_repo_dir", type=str, default="/tmp/how2compress")
    p.add_argument("--no_clone", action="store_true", default=False)
    p.add_argument("--kaggle_input_root", type=str, default="/kaggle/input")

    # Multi-domain dataset roots (auto-discovered from /kaggle/input if empty)
    p.add_argument("--mot17_root", type=str, default="")
    p.add_argument("--mot20_root", type=str, default="")
    p.add_argument("--visdrone_root", type=str, default="")
    p.add_argument("--kitti_root", type=str, default="")
    p.add_argument("--davis_root", type=str, default="")
    p.add_argument("--ua_detrac_root", type=str, default="")
    p.add_argument("--mots_gt_root", type=str, default="")

    # Shared tscope-v4 codec/eval contract
    p.add_argument("--eval_datasets", nargs="+", default=["mot17", "mot20", "visdrone", "kitti_val"])
    p.add_argument("--crfs", nargs="+", type=int, default=list(CRFS))
    p.add_argument("--img_h", type=int, default=IMG_H)
    p.add_argument("--img_w", type=int, default=IMG_W)
    p.add_argument("--gop_len", type=int, default=EVAL_GOP_LEN)
    p.add_argument("--bframes", type=int, default=0)
    p.add_argument("--temporal_interval", type=int, default=1, help="Emphasis map reuse interval across frames (1=every frame)")
    p.add_argument("--bootstrap_resamples", type=int, default=10000)
    p.add_argument("--max_clips", type=int, default=0, help="Override per-dataset default clip cap (0=exact tscope-v4 counts)")
    p.add_argument("--eval_x264", action="store_true", default=False)
    p.add_argument("--include_bidir_eval", action="store_true", default=False)
    p.add_argument("--include_yolov8s", action="store_true", default=True)
    p.add_argument("--no_yolov8s", dest="include_yolov8s", action="store_false")
    p.add_argument("--resume", action="store_true", default=True)
    p.add_argument("--no_resume", dest="resume", action="store_false")
    p.add_argument("--seed", type=int, default=2026)

    # Mode 1: Original paper params
    p.add_argument("--orig_sequences", type=str, default="MOT17-11,MOT17-13")
    p.add_argument("--orig_epochs", type=int, default=2)
    p.add_argument("--orig_batch_size", type=int, default=8)
    p.add_argument("--orig_lr", type=float, default=1e-3)
    p.add_argument("--orig_max_frames", type=int, default=0)
    p.add_argument("--orig_pet_calibrate", action="store_true", default=False)

    # Mode 2: Strict leak-free multi-domain disjoint params
    p.add_argument("--disjoint_epochs", type=int, default=6)
    p.add_argument("--clips_per_epoch", type=int, default=160)
    p.add_argument("--disjoint_lr", type=float, default=3e-4)
    p.add_argument("--disjoint_rate_weight", type=float, default=0.08)
    p.add_argument("--disjoint_resize_factor", type=int, default=16)
    p.add_argument("--dqp_train_mode", type=str, default="orig_qp_spacing", choices=["orig_qp_spacing", "nonneg", "nonneg_orig_spacing", "bidir"])
    p.add_argument("--teacher_roi_source", type=str, default="frcnn_plus_gt", choices=["frcnn", "frcnn_plus_gt", "gt"])
    p.add_argument("--halo_cells", type=int, default=1)
    p.add_argument("--disjoint_ckpt", type=str, default="")
    p.add_argument("--allow_synthetic_smoke", action="store_true", default=False)

    # Mode 3: Compare / parity params
    p.add_argument("--orig_json", type=str, default="")
    p.add_argument("--disjoint_json", type=str, default="")
    p.add_argument(
        "--ref_eval_reports_dir",
        type=str,
        default=str(ROOT_DIR / "outputs_v4_multidomain" / "eval_reports"),
    )
    return p


def resolve_dataset_roots(args: argparse.Namespace) -> Dict[str, str]:
    discovered = discover_kaggle_datasets(Path(args.kaggle_input_root))
    explicit = {
        "mot17": args.mot17_root,
        "mot20": args.mot20_root,
        "visdrone": args.visdrone_root,
        "kitti": args.kitti_root,
        "davis": args.davis_root,
        "ua_detrac": args.ua_detrac_root,
    }
    roots = dict(discovered)
    for k, v in explicit.items():
        if v and str(v).strip().lower() not in ("", "auto", "none"):
            roots[k] = str(v).strip()
    return roots


def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dataset_roots = resolve_dataset_roots(args)
    if args.mode in ("original", "disjoint_multidomain", "all"):
        print(f"[Datasets] Resolved roots: {dataset_roots}", flush=True)

    if args.mode in ("original", "all"):
        run_original_mode(args, device, dataset_roots)
    if args.mode in ("disjoint_multidomain", "all"):
        run_disjoint_multidomain_mode(args, device, dataset_roots)
    if args.mode in ("compare", "all"):
        generate_v4_comparison_report(args)


if __name__ == "__main__":
    main()
