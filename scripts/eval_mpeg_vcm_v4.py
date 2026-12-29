#!/usr/bin/env python3
"""
P0 MPEG-VCM Standard-Compliant Baselines Suite for T-SCOPE v4 (`eval_mpeg_vcm_v4.py`).

Ports and hardens the v3 standard-compliant MPEG-VCM baselines to the full `T-SCOPE v4`
multi-domain evaluation contract (`libx265` LDP `GOP=32`, `640x384`, `yuv420p`,
`CRF in {27, 32, 37, 42}`, `aq-mode=2`, monotonic `PCHIP BD-BR` + 10k paired clip-block
bootstrap 95% CIs):
  1. `anchor_x265`: Standard unedited HEVC Main 4:2:0 anchor (with exact parity verification
     against `outputs_v4_multidomain/eval_reports/eval_<dataset>_<codec>.json`).
  2. `detector_roi_codec_addroi` (Oracle): Clean-frame Faster R-CNN ResNet50-FPN v2
     detections + 3x3 halo-guarded native `16x16` QG `+DeltaQP` via `ffmpeg addroi` with
     ZERO pixel modification (exact upper-bound ROI-only baseline).
  3. `mpeg_vcm_spatial_resampling`: MPEG-VCM Track 2 spatial resampling baseline
     (anti-aliased bilinear downscaling across 16px-aligned CRF-matched scale factors +
     real `libx265` coding + bicubic restoration to original `(H, W)` prior to vision
     inference, with exact original-pixel bitrate accounting).
  4. `deterministic_blur_ema` (Optional): Hand-crafted edge-gated spatial Gaussian blur +
     motion-weighted temporal background EMA baseline (no neural weights, no Delta-QP).

Evaluates across all 8 `T-SCOPE v4` multi-domain benchmarks:
  - Detection + ByteTrack MOT:
      `mot17` (51c), `mot20` (30c), `visdrone` (40c), `kitti_val` (20c), `ua_detrac` (40c)
      (`FR50`, `YO50`, `MOTA`, `IDF1`, `HOTA`, `PCHIP BD-BR` + 10k paired clip-block 95% CIs)
  - Instance Segmentation:
      `kitti_mots` (90c `MR50`/`YO50`), `davis` (49c `J&F`), `mots20_11` (28c `MR50`/`MR50:95`/`YO50`)

Checkpoints incrementally after each dataset (`eval_mpeg_vcm_<dataset>_<codec>.json`) with
atomic writes + `--resume` support, and continuously refreshes `mpeg_vcm_v4_summary.json`,
`MPEG_VCM_V4_BENCHMARK_REPORT.md`, and `table_mpeg_vcm_v4.tex`.
"""
from __future__ import annotations

import argparse
import io
import json
import math
import os
import re
import sys
import tempfile
import time
import urllib.request
import warnings
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from models.frozen_detector_fpn import FrozenFPNDetectorTeacher
from models.temporal_scope import gaussian_blur_5x5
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
from scripts.eval_multidomain_suite import CODEC_SPECS, _compute_j_and_f_score
from scripts.eval_sota_and_tracking import (
    ByteTrackerKalman,
    compute_mot_tracking_metrics,
    pool_mot_tracking_summaries,
)
from scripts.experiment_protocol import CRFS, EVAL_GOP_LEN, IMG_H, IMG_W, SCHEMA_VERSION
from scripts.kaggle_shard_runner import _call_evaluate_real_codec
from scripts.merge_shards import (
    _PreparedClipBootstrapCurve,
    _compute_bdbr_samples,
    _summarize_bootstrap_samples,
    bjontegaard_delta_rate,
)
from vcm_datasets.vcm_video_datasets import RealVCMVideoDataset
from video_codecs.hybrid_x265_ste import HybridX265STE, has_ffmpeg_encoder


# ======================================================================================
# 1. Protocol Constants & Dataset Specifications
# ======================================================================================

SUPPORTED_METHODS: Tuple[str, ...] = (
    "anchor_x265",
    "detector_roi_codec_addroi",
    "mpeg_vcm_spatial_resampling",
    "deterministic_blur_ema",
)
CORE_METHODS: Tuple[str, ...] = (
    "anchor_x265",
    "detector_roi_codec_addroi",
    "mpeg_vcm_spatial_resampling",
)

DEFAULT_SPATIAL_SCALE_BY_QP: Dict[int, float] = {
    27: 0.85,
    32: 0.75,
    37: 0.65,
    42: 0.55,
}
DEFAULT_ROI_BG_DQP: float = 4.0
DEFAULT_ROI_CONTEXT_PAD: int = 12
DEFAULT_ROI_SCORE_THRESH: float = 0.35
DEFAULT_QG_SIZE: int = 16
DAVIS_2017_ZIP_URL: str = (
    "https://data.vision.ee.ethz.ch/csergi/share/davis/DAVIS-2017-trainval-480p.zip"
)

DET_MOT_DATASET_SPECS: Dict[str, Dict[str, Any]] = {
    "mot17": {
        "display": "MOT17",
        "filter": "mot17",
        "split": "test",
        "allowed_coco": [1],
        "default_max_clips": 51,
        "root_key": "mot17",
    },
    "mot20": {
        "display": "MOT20",
        "filter": "mot20",
        "split": "test",
        "allowed_coco": [1],
        "default_max_clips": 30,
        "root_key": "mot20",
    },
    "visdrone": {
        "display": "VisDrone",
        "filter": "visdrone",
        "split": "val",
        "allowed_coco": [1, 2, 3, 4, 6, 8],
        "default_max_clips": 40,
        "root_key": "visdrone",
    },
    "kitti_val": {
        "display": "KITTI-val",
        "filter": "kitti",
        "split": "val",
        "allowed_coco": [1, 2, 3, 7, 8],
        "default_max_clips": 20,
        "root_key": "kitti",
    },
    "ua_detrac": {
        "display": "UA-DETRAC",
        "filter": "ua_detrac",
        "split": "test",
        "allowed_coco": [3, 6, 8],
        "default_max_clips": 40,
        "root_key": "ua_detrac",
    },
}

INSTSEG_DATASET_SPECS: Dict[str, Dict[str, Any]] = {
    "kitti_mots": {
        "display": "KITTI-MOTS",
        "allowed_mots": [1, 2],
        "roi_allowed_coco": [1, 3],
        "default_max_clips": 90,
        "root_key": "kitti",
    },
    "davis": {
        "display": "DAVIS-2017",
        "allowed_mots": None,
        "roi_allowed_coco": None,  # class-agnostic foreground objects
        "default_max_clips": 49,
        "root_key": "davis",
    },
    "mots20_11": {
        "display": "MOTS20-11",
        "allowed_mots": [2],
        "roi_allowed_coco": [1],
        "default_max_clips": 28,
        "root_key": "mot17",
    },
}

ALL_V4_DATASETS: Tuple[str, ...] = (
    "mot17",
    "mot20",
    "visdrone",
    "kitti_val",
    "ua_detrac",
    "kitti_mots",
    "davis",
    "mots20_11",
)


# ======================================================================================
# 2. Core P0 MPEG-VCM Baselines (+ Optional Deterministic Blur+EMA)
# ======================================================================================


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


def _clean_float(val: Any, ndigits: int = 3) -> Optional[float]:
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    return round(f, ndigits) if math.isfinite(f) else None


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
        os.replace(tmp_name, str(path))
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def _atomic_write_json(path: Path, payload: Any) -> None:
    _atomic_write_text(path, json.dumps(payload, indent=2, allow_nan=False) + "\n")


@torch.no_grad()
def run_clean_frcnn_detector(
    video: torch.Tensor,
    detector: torch.nn.Module,
    chunk_size: int = 4,
) -> List[Dict[str, torch.Tensor]]:
    """Run frozen Faster R-CNN ResNet50-FPN v2 on clean `[B, T, 3, H, W]` frames."""
    b, t, c, h, w = video.shape
    flat = torch.clamp(video.view(b * t, c, h, w), 0.0, 1.0)
    detector.eval()
    dets_out: List[Dict[str, torch.Tensor]] = []
    for st in range(0, flat.shape[0], max(1, int(chunk_size))):
        sub = detector(list(flat[st : st + max(1, int(chunk_size))]))
        dets_out.extend({k: v.detach().cpu() for k, v in d.items()} for d in sub)
    return dets_out


def extract_clean_frcnn_roi_boxes(
    clean_dets: Sequence[Dict[str, torch.Tensor]],
    allowed_coco: Optional[Sequence[int]] = None,
    score_thresh: float = DEFAULT_ROI_SCORE_THRESH,
) -> List[torch.Tensor]:
    """
    Filter clean-frame Faster R-CNN v2 detections into per-frame XYXY ROI boxes.
    When `allowed_coco is None` (e.g. class-agnostic DAVIS), retains all COCO categories.
    """
    allowed_t = (
        torch.tensor([int(c) for c in allowed_coco], dtype=torch.long)
        if allowed_coco is not None
        else None
    )
    boxes_per_frame: List[torch.Tensor] = []
    for det in clean_dets:
        scores = det["scores"].detach().cpu().float()
        boxes = det["boxes"].detach().cpu().float().reshape(-1, 4)
        mask = scores >= float(score_thresh)
        if allowed_t is not None and "labels" in det:
            labels = det["labels"].detach().cpu().long()
            mask = mask & torch.isin(labels, allowed_t)
        boxes_per_frame.append(boxes[mask])
    return boxes_per_frame


@torch.no_grad()
def build_oracle_roi_dqp_offsets(
    video: torch.Tensor,
    boxes_per_frame: Sequence[torch.Tensor],
    qg_size: int = DEFAULT_QG_SIZE,
    bg_dqp: float = DEFAULT_ROI_BG_DQP,
    context_pad: int = DEFAULT_ROI_CONTEXT_PAD,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """
    Oracle Detector-ROI Codec Control (`detector_roi_codec_addroi`):
      1. Rasterizes clean-frame Faster R-CNN v2 boxes (+ `context_pad` px) onto binary FG mask.
      2. Pools to native `16x16` quantization groups (`H//16 x W//16`).
      3. Applies a `3x3` QG halo guard (`F.max_pool2d(..., kernel_size=3, stride=1, padding=1)`)
         so `+DeltaQP` never clips object boundaries.
      4. Emits strictly non-negative background `+DeltaQP` (`0.0` on FG+halo, `bg_dqp` on BG)
         with ZERO pixel modification.
    """
    if video.dim() != 5:
        raise ValueError(f"Expected 5D video tensor [B, T, C, H, W], got {tuple(video.shape)}")
    b, t, _, h, w = video.shape
    n_frames = b * t
    if len(boxes_per_frame) != n_frames:
        raise ValueError(
            f"boxes_per_frame length ({len(boxes_per_frame)}) != B*T ({n_frames})"
        )
    if qg_size < 1 or h < qg_size or w < qg_size:
        raise ValueError(f"Invalid qg_size={qg_size} for frame {h}x{w}")

    fg_mask = torch.zeros((n_frames, 1, h, w), device=video.device, dtype=torch.float32)
    total_boxes = 0
    pad_px = max(0, int(context_pad))
    for f_idx, boxes in enumerate(boxes_per_frame):
        if boxes is None or boxes.numel() == 0:
            continue
        bx = boxes.detach().cpu().float().reshape(-1, 4)
        for box in bx:
            x1 = max(0, int(math.floor(float(box[0]) - pad_px)))
            y1 = max(0, int(math.floor(float(box[1]) - pad_px)))
            x2 = min(w, int(math.ceil(float(box[2]) + pad_px)))
            y2 = min(h, int(math.ceil(float(box[3]) + pad_px)))
            if x2 > x1 and y2 > y1:
                fg_mask[f_idx, 0, y1:y2, x1:x2] = 1.0
                total_boxes += 1

    qg_fg = F.max_pool2d(fg_mask, kernel_size=int(qg_size), stride=int(qg_size))
    qg_halo = F.max_pool2d(qg_fg, kernel_size=3, stride=1, padding=1)
    dqp_val = max(0.0, float(bg_dqp))
    dqp = (dqp_val * (1.0 - qg_halo[:, 0])).view(b, t, qg_halo.shape[-2], qg_halo.shape[-1])

    fg_qg_frac = float(qg_fg.mean().item())
    halo_qg_frac = float(qg_halo.mean().item())
    stats = {
        "fg_qg_frac": round(fg_qg_frac, 5),
        "fg_halo_qg_frac": round(halo_qg_frac, 5),
        "bg_coarsened_qg_frac": round(1.0 - halo_qg_frac, 5),
        "mean_dqp": round(float(dqp.mean().item()), 5),
        "max_dqp": round(float(dqp.max().item()), 5),
        "min_dqp": round(float(dqp.min().item()), 5),
        "total_roi_boxes": float(total_boxes),
        "zero_pixel_modification": 1.0,
    }
    return dqp, stats


def resolve_spatial_resampling_dims(
    h: int,
    w: int,
    qp: int,
    scale_by_qp: Optional[Dict[int, float]] = None,
    align: int = 16,
) -> Tuple[int, int, float]:
    """
    Resolve 16px-aligned (yuv420p-safe) reduced resolution `(H_s, W_s)` and scale factor for
    MPEG-VCM Track 2 Spatial Resampling at a given CRF operating point.
    """
    scales = DEFAULT_SPATIAL_SCALE_BY_QP if scale_by_qp is None else scale_by_qp
    scale = float(scales.get(int(qp), max(0.50, min(0.90, 1.0 - 0.015 * (int(qp) - 20)))))
    scale = max(0.25, min(1.0, scale))
    a = max(2, int(align))
    min_dim = min(h, w, max(32, a * 2))
    hs = max(min_dim, int(round((h * scale) / float(a))) * a)
    ws = max(min_dim, int(round((w * scale) / float(a))) * a)
    # Never exceed original frame size and guarantee even dimensions for yuv420p
    hs = min(h, hs)
    ws = min(w, ws)
    hs = max(2, (hs // 2) * 2)
    ws = max(2, (ws // 2) * 2)
    return hs, ws, scale


@torch.no_grad()
def encode_mpeg_vcm_spatial_resampling_v4(
    video: torch.Tensor,
    qp: int,
    codec: HybridX265STE,
    codec_spec: Dict[str, Any],
    gop_len: int,
    scale_by_qp: Optional[Dict[int, float]] = None,
) -> Dict[str, Any]:
    """
    Standard MPEG-VCM Track 2 Spatial Resampling baseline:
      1. Anti-aliased bilinear downscale to 16px-aligned `(H_s, W_s)` matched to CRF.
      2. Encode `(H_s, W_s)` with real codec (`libx265` / `libx264` / `vp9` / `svtav1`, `yuv420p`).
      3. Express ALL bitrates strictly in bits per ORIGINAL `(H * W)` pixel
         (matching `sum(packet_sizes) * 8 / (T * H * W)`).
      4. Restore decoded frames back to exact `(H, W)` via bicubic interpolation prior to
         machine-vision inference (detection, ByteTrack MOT, instance segmentation).
    """
    b, t, c, h, w = video.shape
    hs, ws, scale = resolve_spatial_resampling_dims(h, w, qp, scale_by_qp=scale_by_qp, align=16)

    down = F.interpolate(
        video.view(b * t, c, h, w),
        size=(hs, ws),
        mode="bilinear",
        align_corners=False,
        antialias=True,
    ).view(b, t, c, hs, ws)

    c_out = _call_evaluate_real_codec(
        codec,
        down,
        int(qp),
        None,
        family_id=int(codec_spec["family_id"]),
        gop_len=int(gop_len),
        bframes=int(codec_spec["bframes"]),
    )

    up_recon = torch.clamp(
        F.interpolate(
            c_out["video_recon"].view(b * t, c, hs, ws),
            size=(h, w),
            mode="bicubic",
            align_corners=False,
        ),
        0.0,
        1.0,
    ).view(b, t, c, h, w)

    area_ratio = float(hs * ws) / float(h * w)
    out = dict(c_out)
    out["video_recon"] = up_recon
    out["height"] = int(h)
    out["width"] = int(w)
    out["encoded_height"] = int(hs)
    out["encoded_width"] = int(ws)
    out["scale_factor"] = round(float(scale), 4)
    out["area_ratio"] = round(area_ratio, 6)
    for bpp_key in ("total_bpp", "i_frame_bpp", "p_frame_bpp", "only_p_frame_bpp", "b_frame_bpp"):
        if bpp_key in c_out and isinstance(c_out[bpp_key], (int, float)) and math.isfinite(float(c_out[bpp_key])):
            out[bpp_key] = float(c_out[bpp_key]) * area_ratio
    if "rate_per_frame" in c_out and isinstance(c_out["rate_per_frame"], torch.Tensor):
        out["rate_per_frame"] = c_out["rate_per_frame"] * area_ratio
    return out


@torch.no_grad()
def apply_deterministic_blur_ema(video: torch.Tensor) -> torch.Tensor:
    """
    Port of v3 `deterministic_blur_ema` heuristic baseline (`scripts/kaggle_shard_runner.py`):
    cascaded 5x5 Gaussian blur + finite-difference edge protection + exponential temporal EMA.
    Zero neural weights, zero codec Delta-QP.
    """
    b, t, _, h, w = video.shape
    v = torch.clamp(video, 0.0, 1.0)
    blur_v = gaussian_blur_5x5(
        gaussian_blur_5x5(gaussian_blur_5x5(v.view(b * t, 3, h, w)))
    ).view(b, t, 3, h, w)
    dx = F.pad((v[..., :, 1:] - v[..., :, :-1]).abs(), (0, 1, 0, 0))
    dy = F.pad((v[..., 1:, :] - v[..., :-1, :]).abs(), (0, 0, 0, 1))
    edge_gate = torch.clamp((dx + dy).mean(dim=2, keepdim=True) * 6.0, 0.0, 1.0)
    ema_frames: List[torch.Tensor] = []
    bg_prev: Optional[torch.Tensor] = None
    for step_t in range(t):
        v_t = v[:, step_t]
        b_t = blur_v[:, step_t]
        if step_t > 0 and bg_prev is not None:
            diff_mag = (v_t - v[:, step_t - 1]).abs().mean(dim=1, keepdim=True)
            static_w = 0.85 * torch.exp(-15.0 * diff_mag)
            b_t = static_w * bg_prev + (1.0 - static_w) * b_t
        bg_prev = b_t
        e_t = edge_gate[:, step_t]
        ema_frames.append(torch.clamp(e_t * v_t + (1.0 - e_t) * b_t, 0.0, 1.0))
    return torch.stack(ema_frames, dim=1)


@torch.no_grad()
def encode_clip_for_mpeg_vcm_method(
    method_name: str,
    video: torch.Tensor,
    qp: int,
    codec: HybridX265STE,
    codec_spec: Dict[str, Any],
    gop_len: int,
    *,
    roi_dqp: Optional[torch.Tensor] = None,
    blur_ema_video: Optional[torch.Tensor] = None,
    scale_by_qp: Optional[Dict[int, float]] = None,
) -> Dict[str, Any]:
    """Dispatch real-codec encoding for any supported MPEG-VCM baseline method."""
    fam = int(codec_spec["family_id"])
    bf = int(codec_spec["bframes"])
    supports_qp = bool(codec_spec["supports_ctu_qp"])

    if method_name == "anchor_x265":
        return _call_evaluate_real_codec(
            codec, video, int(qp), None, family_id=fam, gop_len=int(gop_len), bframes=bf
        )
    if method_name == "detector_roi_codec_addroi":
        # Strictly ZERO pixel modification: pass clean `video` unchanged + 3x3 halo-guarded QG +dQP
        eff_dqp = roi_dqp if (supports_qp and roi_dqp is not None) else None
        out = _call_evaluate_real_codec(
            codec, video, int(qp), eff_dqp, family_id=fam, gop_len=int(gop_len), bframes=bf
        )
        out["zero_pixel_modification"] = True
        return out
    if method_name == "mpeg_vcm_spatial_resampling":
        return encode_mpeg_vcm_spatial_resampling_v4(
            video, int(qp), codec, codec_spec, int(gop_len), scale_by_qp=scale_by_qp
        )
    if method_name == "deterministic_blur_ema":
        v_pre = blur_ema_video if blur_ema_video is not None else apply_deterministic_blur_ema(video)
        return _call_evaluate_real_codec(
            codec, v_pre, int(qp), None, family_id=fam, gop_len=int(gop_len), bframes=bf
        )
    raise ValueError(f"Unsupported MPEG-VCM baseline method: {method_name!r}")


# ======================================================================================
# 3. Anchor Parity Check & Paired Clip-Block Bootstrap Helpers
# ======================================================================================


def check_anchor_parity(
    eval_report: Dict[str, Any],
    ref_reports_dir: Optional[Path],
    dataset_key: str,
    codec_name: str,
    crfs: Sequence[int],
    bpp_tol: float = 0.002,
    metric_tol_pp: float = 0.50,
) -> Dict[str, Any]:
    """
    Verifies exact `anchor_x265` operating-point parity against `outputs_v4_multidomain/eval_reports/`.
    """
    if ref_reports_dir is None or not Path(ref_reports_dir).is_dir():
        return {"checked": False, "reason": "Reference reports directory unavailable"}

    ref_path = Path(ref_reports_dir) / f"eval_{dataset_key}_{codec_name}.json"
    if not ref_path.is_file():
        return {
            "checked": False,
            "reason": f"Reference report not found: {ref_path.name}",
            "reference_file": str(ref_path),
        }

    ref_data = json.loads(ref_path.read_text(encoding="utf-8"))
    ref_methods = ref_data.get("methods", {})
    ref_anc = ref_methods.get("anchor") or ref_methods.get("anchor_x265")
    eval_anc = eval_report.get("methods", {}).get("anchor_x265")
    if not ref_anc or not eval_anc:
        return {
            "checked": False,
            "reason": "Anchor entry missing in reference or evaluated report",
            "reference_file": str(ref_path),
        }

    ref_n = int(ref_data.get("num_clips", 0) or 0)
    eval_n = int(eval_report.get("num_clips", 0) or 0)
    num_clips_match = (ref_n == eval_n) and (ref_n > 0)

    ref_pqp = ref_anc.get("per_qp", {})
    eval_pqp = eval_anc.get("per_qp", {})

    bpp_keys = ("total_bpp", "p_frame_bpp")
    metric_keys = (
        "frcnn_ap50_pct",
        "frcnn_ap50_95_pct",
        "yolov8s_ap50_pct",
        "yolov8s_ap50_95_pct",
        "mota_pct",
        "idf1_pct",
        "hota_pct",
        "maskrcnn_mask_ap50_pct",
        "maskrcnn_mask_ap50_95_pct",
        "yolov8s_seg_mask_ap50_pct",
        "maskrcnn_jf_pct",
        "yolov8s_seg_jf_pct",
    )

    max_diffs: Dict[str, float] = {}
    compared_crfs: List[int] = []
    for q in crfs:
        qs = str(int(q))
        if qs not in ref_pqp or qs not in eval_pqp:
            continue
        compared_crfs.append(int(q))
        for k in bpp_keys + metric_keys:
            rv = ref_pqp[qs].get(k)
            ev = eval_pqp[qs].get(k)
            if isinstance(rv, (int, float)) and isinstance(ev, (int, float)):
                if math.isfinite(float(rv)) and math.isfinite(float(ev)):
                    diff = abs(float(rv) - float(ev))
                    max_diffs[k] = round(max(max_diffs.get(k, 0.0), diff), 6)

    if not compared_crfs:
        return {
            "checked": False,
            "reason": "No overlapping CRF keys between reference and evaluated report",
            "reference_file": str(ref_path),
        }

    bpp_ok = all(max_diffs[k] <= bpp_tol for k in bpp_keys if k in max_diffs)
    metric_ok = all(max_diffs[k] <= metric_tol_pp for k in metric_keys if k in max_diffs)
    passed = bool(num_clips_match and bpp_ok and metric_ok)
    return {
        "checked": True,
        "passed": passed,
        "reference_file": str(ref_path),
        "num_clips_match": num_clips_match,
        "ref_num_clips": ref_n,
        "eval_num_clips": eval_n,
        "compared_crfs": compared_crfs,
        "max_diffs": max_diffs,
        "tolerances": {"bpp": bpp_tol, "metric_pp": metric_tol_pp},
    }


def _filter_clip_records_for_class(
    clip_records_by_qp: Dict[int, List[Dict[str, Any]]],
    class_id: int,
    crfs: Sequence[int],
) -> Tuple[Dict[int, List[Dict[str, Any]]], int]:
    """Slice multi-class clip records down to a single COCO class for exact `_PreparedClipBootstrapCurve`."""
    filtered: Dict[int, List[Dict[str, Any]]] = {}
    total_gt_for_cls = 0
    for q in crfs:
        q_recs: List[Dict[str, Any]] = []
        for rec in clip_records_by_qp[q]:
            rd = rec["raw_detections"]
            gt_b_out: List[List[List[float]]] = []
            pb_out: List[List[List[float]]] = []
            ps_out: List[List[float]] = []
            ypb_out: List[List[List[float]]] = []
            yps_out: List[List[float]] = []
            has_yo = "yolo_pred_boxes" in rd and "yolo_pred_classes" in rd

            for fi in range(len(rec["frame_ids"])):
                f_gb = rd["gt_boxes"][fi]
                f_gc = rd["gt_classes"][fi]
                sel_g = [b for b, c in zip(f_gb, f_gc) if int(c) == int(class_id)]
                if q == crfs[0]:
                    total_gt_for_cls += len(sel_g)
                gt_b_out.append(sel_g)

                f_pb = rd["pred_boxes"][fi]
                f_ps = rd["pred_scores"][fi]
                f_pc = rd["pred_classes"][fi]
                sel_p = [(b, s) for b, s, c in zip(f_pb, f_ps, f_pc) if int(c) == int(class_id)]
                pb_out.append([x[0] for x in sel_p])
                ps_out.append([x[1] for x in sel_p])

                if has_yo:
                    f_yb = rd["yolo_pred_boxes"][fi]
                    f_ys = rd["yolo_pred_scores"][fi]
                    f_yc = rd["yolo_pred_classes"][fi]
                    sel_y = [(b, s) for b, s, c in zip(f_yb, f_ys, f_yc) if int(c) == int(class_id)]
                    ypb_out.append([x[0] for x in sel_y])
                    yps_out.append([x[1] for x in sel_y])

            raw_cls: Dict[str, Any] = {
                "gt_boxes": gt_b_out,
                "ignore_boxes": rd["ignore_boxes"],
                "pred_boxes": pb_out,
                "pred_scores": ps_out,
            }
            if has_yo:
                raw_cls["yolo_pred_boxes"] = ypb_out
                raw_cls["yolo_pred_scores"] = yps_out

            q_recs.append(
                {
                    "frame_ids": rec["frame_ids"],
                    "height": rec["height"],
                    "width": rec["width"],
                    "packet_sizes": rec["packet_sizes"],
                    "frame_types": rec["frame_types"],
                    "raw_detections": raw_cls,
                }
            )
        filtered[q] = q_recs
    return filtered, total_gt_for_cls


def compute_det_bootstrap_cis(
    per_m_q_stats: Dict[Tuple[str, int], Dict[str, Any]],
    method_names: Sequence[str],
    allowed_coco: Sequence[int],
    crfs: Sequence[int],
    n_clips: int,
    bootstrap_resamples: int = 10000,
    seed: int = 2026,
) -> Dict[str, Dict[str, Any]]:
    """
    Computes paired clip-block bootstrap 95% CIs (`10,000` resamples default) for BOTH
    single-class (`MOT17`, `MOT20`) and multi-class (`VisDrone`, `KITTI-val`, `UA-DETRAC`)
    detection benchmarks using `_PreparedClipBootstrapCurve`.
    """
    ci_out: Dict[str, Dict[str, Any]] = {m: {} for m in method_names}
    if bootstrap_resamples <= 0 or n_clips < 2 or len(crfs) < 4:
        return ci_out

    rng = np.random.default_rng(int(seed))
    boot_w = rng.multinomial(
        n_clips, np.full(n_clips, 1.0 / float(n_clips)), size=int(bootstrap_resamples)
    ).astype(np.float64)

    single_cls = len(allowed_coco) == 1
    if single_cls:
        anc_recs = {q: per_m_q_stats[("anchor_x265", q)]["clip_records"] for q in crfs}
        anc_curve = _PreparedClipBootstrapCurve(anc_recs, crfs=crfs).evaluate_resampled_curves(boot_w)
        for m_name in method_names:
            if m_name == "anchor_x265":
                continue
            m_recs = {q: per_m_q_stats[(m_name, q)]["clip_records"] for q in crfs}
            m_curve = _PreparedClipBootstrapCurve(m_recs, crfs=crfs).evaluate_resampled_curves(boot_w)
            for metric_key, out_key in (
                ("gt_ap50_pct", "bdbr_frcnn_ap50_ci95"),
                ("gt_ap50_95_pct", "bdbr_frcnn_ap50_95_ci95"),
                ("yolo_gt_ap50_pct", "bdbr_yolov8s_ap50_ci95"),
                ("yolo_gt_ap50_95_pct", "bdbr_yolov8s_ap50_95_ci95"),
            ):
                if metric_key in anc_curve and metric_key in m_curve:
                    summ = _summarize_bootstrap_samples(
                        _compute_bdbr_samples(
                            anc_curve["total_bpp"],
                            anc_curve[metric_key],
                            m_curve["total_bpp"],
                            m_curve[metric_key],
                        )
                    )
                    if summ is not None:
                        ci_out[m_name][out_key] = summ["ci95"]
            if "p_frame_bpp" in anc_curve and "p_frame_bpp" in m_curve:
                if np.isfinite(anc_curve["p_frame_bpp"]).all() and np.isfinite(m_curve["p_frame_bpp"]).all():
                    summ_p = _summarize_bootstrap_samples(
                        _compute_bdbr_samples(
                            anc_curve["p_frame_bpp"],
                            anc_curve["gt_ap50_pct"],
                            m_curve["p_frame_bpp"],
                            m_curve["gt_ap50_pct"],
                        )
                    )
                    if summ_p is not None:
                        ci_out[m_name]["bdbr_p_frcnn_ap50_ci95"] = summ_p["ci95"]
        return ci_out

    # Multi-class paired clip-block bootstrap: average resampled per-class AP curves over active classes
    active_classes: List[int] = []
    anc_raw = {q: per_m_q_stats[("anchor_x265", q)]["clip_records"] for q in crfs}
    anc_per_cls: Dict[int, Dict[str, np.ndarray]] = {}
    for cid in allowed_coco:
        cls_recs, gt_cnt = _filter_clip_records_for_class(anc_raw, cid, crfs)
        if gt_cnt == 0:
            continue
        active_classes.append(int(cid))
        anc_per_cls[int(cid)] = _PreparedClipBootstrapCurve(
            cls_recs, crfs=crfs
        ).evaluate_resampled_curves(boot_w)

    if not active_classes:
        return ci_out

    anc_bpp = anc_per_cls[active_classes[0]]["total_bpp"]
    has_yo = all("yolo_gt_ap50_pct" in anc_per_cls[c] for c in active_classes)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        anc_fr50 = np.nanmean([anc_per_cls[c]["gt_ap50_pct"] for c in active_classes], axis=0)
        anc_fr95 = np.nanmean([anc_per_cls[c]["gt_ap50_95_pct"] for c in active_classes], axis=0)
        anc_yo50 = (
            np.nanmean([anc_per_cls[c]["yolo_gt_ap50_pct"] for c in active_classes], axis=0)
            if has_yo
            else None
        )

    for m_name in method_names:
        if m_name == "anchor_x265":
            continue
        m_raw = {q: per_m_q_stats[(m_name, q)]["clip_records"] for q in crfs}
        m_per_cls: Dict[int, Dict[str, np.ndarray]] = {}
        for cid in active_classes:
            cls_recs, _ = _filter_clip_records_for_class(m_raw, cid, crfs)
            m_per_cls[cid] = _PreparedClipBootstrapCurve(
                cls_recs, crfs=crfs
            ).evaluate_resampled_curves(boot_w)
        m_bpp = m_per_cls[active_classes[0]]["total_bpp"]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            m_fr50 = np.nanmean([m_per_cls[c]["gt_ap50_pct"] for c in active_classes], axis=0)
            m_fr95 = np.nanmean([m_per_cls[c]["gt_ap50_95_pct"] for c in active_classes], axis=0)

        s_fr50 = _summarize_bootstrap_samples(_compute_bdbr_samples(anc_bpp, anc_fr50, m_bpp, m_fr50))
        if s_fr50 is not None:
            ci_out[m_name]["bdbr_frcnn_ap50_ci95"] = s_fr50["ci95"]
        s_fr95 = _summarize_bootstrap_samples(_compute_bdbr_samples(anc_bpp, anc_fr95, m_bpp, m_fr95))
        if s_fr95 is not None:
            ci_out[m_name]["bdbr_frcnn_ap50_95_ci95"] = s_fr95["ci95"]
        if anc_yo50 is not None and all("yolo_gt_ap50_pct" in m_per_cls[c] for c in active_classes):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                m_yo50 = np.nanmean([m_per_cls[c]["yolo_gt_ap50_pct"] for c in active_classes], axis=0)
            s_yo50 = _summarize_bootstrap_samples(_compute_bdbr_samples(anc_bpp, anc_yo50, m_bpp, m_yo50))
            if s_yo50 is not None:
                ci_out[m_name]["bdbr_yolov8s_ap50_ci95"] = s_yo50["ci95"]

    return ci_out


def compute_davis_bootstrap_cis(
    clip_stats_by_m_q: Dict[Tuple[str, int], List[Dict[str, float]]],
    method_names: Sequence[str],
    crfs: Sequence[int],
    n_clips: int,
    bootstrap_resamples: int = 10000,
    seed: int = 2026,
) -> Dict[str, Dict[str, Any]]:
    """Vectorized paired clip-block bootstrap 95% CIs for DAVIS-2017 J&F BD-BR."""
    ci_out: Dict[str, Dict[str, Any]] = {m: {} for m in method_names}
    if bootstrap_resamples <= 0 or n_clips < 2 or len(crfs) < 4:
        return ci_out

    rng = np.random.default_rng(int(seed))
    boot_w = rng.multinomial(
        n_clips, np.full(n_clips, 1.0 / float(n_clips)), size=int(bootstrap_resamples)
    ).astype(np.float64)

    def _eval_method(m_name: str) -> Dict[str, np.ndarray]:
        n_q = len(crfs)
        bpp = np.zeros((boot_w.shape[0], n_q), dtype=np.float64)
        mr_jf = np.full((boot_w.shape[0], n_q), np.nan, dtype=np.float64)
        yo_jf = np.full((boot_w.shape[0], n_q), np.nan, dtype=np.float64)
        has_yo = True
        for qi, q in enumerate(crfs):
            rows = clip_stats_by_m_q[(m_name, q)]
            bits = np.array([r["tot_bits"] for r in rows], dtype=np.float64)
            pix = np.array([max(1.0, r["tot_pix"]) for r in rows], dtype=np.float64)
            bpp[:, qi] = (boot_w @ bits) / np.maximum(boot_w @ pix, 1.0)

            mr_s = np.array([r["mr_jf_sum"] for r in rows], dtype=np.float64)
            mr_c = np.array([r["mr_jf_cnt"] for r in rows], dtype=np.float64)
            den_m = boot_w @ mr_c
            ok_m = den_m > 0.0
            mr_jf[ok_m, qi] = (boot_w[ok_m] @ mr_s) / den_m[ok_m]

            yo_c = np.array([r.get("yo_jf_cnt", 0.0) for r in rows], dtype=np.float64)
            if float(yo_c.sum()) <= 0.0:
                has_yo = False
            else:
                yo_s = np.array([r.get("yo_jf_sum", 0.0) for r in rows], dtype=np.float64)
                den_y = boot_w @ yo_c
                ok_y = den_y > 0.0
                yo_jf[ok_y, qi] = (boot_w[ok_y] @ yo_s) / den_y[ok_y]
        out = {"bpp": bpp, "mr_jf": mr_jf}
        if has_yo:
            out["yo_jf"] = yo_jf
        return out

    anc_c = _eval_method("anchor_x265")
    for m_name in method_names:
        if m_name == "anchor_x265":
            continue
        m_c = _eval_method(m_name)
        s_mr = _summarize_bootstrap_samples(
            _compute_bdbr_samples(anc_c["bpp"], anc_c["mr_jf"], m_c["bpp"], m_c["mr_jf"])
        )
        if s_mr is not None:
            ci_out[m_name]["bdbr_maskrcnn_jf_ci95"] = s_mr["ci95"]
        if "yo_jf" in anc_c and "yo_jf" in m_c:
            s_yo = _summarize_bootstrap_samples(
                _compute_bdbr_samples(anc_c["bpp"], anc_c["yo_jf"], m_c["bpp"], m_c["yo_jf"])
            )
            if s_yo is not None:
                ci_out[m_name]["bdbr_yolov8s_seg_jf_ci95"] = s_yo["ci95"]
    return ci_out


# ======================================================================================
# 4. Dataset Evaluation Runners (Detection+MOT, DAVIS InstSeg, MOTS InstSeg)
# ======================================================================================


@torch.no_grad()
def evaluate_det_and_mot_mpeg_vcm(
    *,
    dataset_name: str,
    dataset: Any,
    allowed_coco: Sequence[int],
    methods: Sequence[str],
    codec_name: str,
    codec: HybridX265STE,
    fpn_teacher: FrozenFPNDetectorTeacher,
    device: torch.device,
    crfs: Sequence[int],
    gop_len: int,
    run_mot: bool = True,
    max_clips: int = 0,
    bootstrap_resamples: int = 10000,
    roi_bg_dqp: float = DEFAULT_ROI_BG_DQP,
    roi_context_pad: int = DEFAULT_ROI_CONTEXT_PAD,
    roi_score_thresh: float = DEFAULT_ROI_SCORE_THRESH,
    scale_by_qp: Optional[Dict[int, float]] = None,
    ref_reports_dir: Optional[Path] = None,
    require_real_detector: bool = True,
) -> Dict[str, Any]:
    """
    Evaluates MPEG-VCM baselines on a Detection + ByteTrack MOT benchmark under the exact
    `T-SCOPE v4` evaluation contract (`FR50`, `YO50`, `MOTA`, `IDF1`, `HOTA`, PCHIP BD-BR,
    10k paired clip-block bootstrap 95% CIs, and `anchor_x265` parity check).
    """
    codec_spec = CODEC_SPECS[codec_name]
    n_clips = min(len(dataset), int(max_clips)) if int(max_clips) > 0 else len(dataset)
    if n_clips == 0:
        return {"status": "skipped", "dataset": dataset_name, "codec": codec_name, "reason": f"0 clips found for {dataset_name}"}

    single_cls = len(allowed_coco) == 1
    method_list = list(methods)
    if "anchor_x265" not in method_list:
        method_list = ["anchor_x265"] + method_list

    per_m_q_stats: Dict[Tuple[str, int], Dict[str, Any]] = {}
    for m_name in method_list:
        for q in crfs:
            per_m_q_stats[(m_name, int(q))] = {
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
                "extra_meta": [],
            }

    roi_diag_rows: List[Dict[str, float]] = []
    t_start = time.perf_counter()
    global_f_counter = 0

    for idx in range(n_clips):
        sample = dataset[idx]
        if idx == 0 or (idx + 1) % 5 == 0 or (idx + 1) == n_clips:
            print(
                f"[MPEG-VCM Det+MOT | {dataset_name}/{codec_name}] clip {idx + 1}/{n_clips} "
                f"({sample.get('seq_name', f'clip_{idx}')}) [{time.perf_counter() - t_start:.1f}s]",
                flush=True,
            )

        seq_name = str(sample.get("seq_name", f"seq_{idx}")).split("-FRCNN")[0]
        video = sample["video"].unsqueeze(0).to(device)
        m_det = sample["m_det"].unsqueeze(0).to(device)
        gt_boxes = sample["gt_boxes"].unsqueeze(0).to(device)
        gt_classes = (
            sample["gt_classes"].unsqueeze(0).to(device)
            if "gt_classes" in sample
            else torch.ones(gt_boxes.shape[:3], dtype=torch.long, device=device)
        )
        gt_tids = sample.get("gt_track_ids")
        ignore_boxes = sample["ignore_boxes"].unsqueeze(0).to(device)
        b, t, c, h, w = video.shape
        clean_flat = video.view(b * t, c, h, w)

        # Single clean-frame Faster R-CNN v2 pass reused for both teacher cache and Oracle ROI!
        clean_dets: List[Dict[str, torch.Tensor]] = []
        if fpn_teacher.use_torchvision and fpn_teacher.detector is not None:
            clean_dets = run_clean_frcnn_detector(video, fpn_teacher.detector, chunk_size=4)
        cached_clean = {
            "t_feats": fpn_teacher.extract_fast_pyramid(clean_flat),
            "clean_dets": clean_dets,
        }

        roi_dqp_clip: Optional[torch.Tensor] = None
        if "detector_roi_codec_addroi" in method_list:
            if clean_dets:
                roi_boxes = extract_clean_frcnn_roi_boxes(
                    clean_dets, allowed_coco=allowed_coco, score_thresh=roi_score_thresh
                )
            else:
                # Fallback for unit tests with pretrained=False mock detector
                roi_boxes = [
                    sample["gt_boxes"][fi][sample["gt_boxes"][fi][:, 0] >= 0.0].cpu()
                    for fi in range(t)
                ]
            roi_dqp_clip, roi_stats = build_oracle_roi_dqp_offsets(
                video,
                roi_boxes,
                qg_size=DEFAULT_QG_SIZE,
                bg_dqp=roi_bg_dqp,
                context_pad=roi_context_pad,
            )
            roi_diag_rows.append(roi_stats)

        blur_ema_clip: Optional[torch.Tensor] = (
            apply_deterministic_blur_ema(video) if "deterministic_blur_ema" in method_list else None
        )

        frame_ids = list(sample.get("frame_ids", [f"{seq_name}/{global_f_counter + i + 1:06d}" for i in range(t)]))

        for qp in crfs:
            qp_i = int(qp)
            for m_name in method_list:
                c_out = encode_clip_for_mpeg_vcm_method(
                    m_name,
                    video,
                    qp_i,
                    codec,
                    codec_spec,
                    gop_len,
                    roi_dqp=roi_dqp_clip,
                    blur_ema_video=blur_ema_clip,
                    scale_by_qp=scale_by_qp,
                )
                slot = per_m_q_stats[(m_name, qp_i)]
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

                if m_name == "mpeg_vcm_spatial_resampling":
                    slot["extra_meta"].append(
                        {
                            "encoded_height": c_out.get("encoded_height"),
                            "encoded_width": c_out.get("encoded_width"),
                            "scale_factor": c_out.get("scale_factor"),
                        }
                    )

                acc = fpn_teacher.evaluate_task_accuracy(
                    video,
                    c_out["video_recon"],
                    m_det,
                    gt_boxes=gt_boxes,
                    gt_classes=gt_classes,
                    target_coco_classes=list(allowed_coco),
                    ignore_boxes=ignore_boxes,
                    require_real_detector=require_real_detector,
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
                    "ignore_boxes": [x.tolist() for x in raw_d["ignore_boxes"]],
                    "pred_boxes": [x.tolist() for x in raw_d["pred_boxes"]],
                    "pred_scores": [x.tolist() for x in raw_d["pred_scores"]],
                }
                if not single_cls:
                    raw_for_boot["gt_classes"] = [x.tolist() for x in raw_d["gt_classes"]]
                    raw_for_boot["pred_classes"] = [x.tolist() for x in raw_d["pred_classes"]]
                if "yolo_pred_boxes" in raw_d:
                    raw_for_boot["yolo_pred_boxes"] = [x.tolist() for x in raw_d["yolo_pred_boxes"]]
                    raw_for_boot["yolo_pred_scores"] = [x.tolist() for x in raw_d["yolo_pred_scores"]]
                    if not single_cls:
                        raw_for_boot["yolo_pred_classes"] = [x.tolist() for x in raw_d["yolo_pred_classes"]]

                slot["clip_records"].append(
                    {
                        "frame_ids": frame_ids,
                        "height": int(h),
                        "width": int(w),
                        "packet_sizes": [int(s) for s in c_out["packet_sizes"]],
                        "frame_types": list(c_out["frame_types"]),
                        "raw_detections": raw_for_boot,
                    }
                )

                if run_mot and gt_tids is not None:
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
                        # Exact parity with eval_multidomain_suite.py: YOLOv8s for ByteTrack when available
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

    # Aggregate dataset-level metrics per method & CRF
    methods_summary: Dict[str, Any] = {}
    for m_name in method_list:
        per_qp: Dict[str, Any] = {}
        for q in crfs:
            qp_i = int(q)
            slot = per_m_q_stats[(m_name, qp_i)]
            tot_bpp = float(sum(slot["tot_bits"]) / max(1.0, sum(slot["tot_pix"])))
            p_bpp = float(sum(slot["p_bits"]) / max(1.0, sum(slot["p_pix"])))
            q_entry: Dict[str, Any] = {
                "total_bpp": round(tot_bpp, 6),
                "p_frame_bpp": round(p_bpp, 6),
            }

            if m_name == "mpeg_vcm_spatial_resampling" and slot["extra_meta"]:
                q_entry["encoded_height"] = slot["extra_meta"][0]["encoded_height"]
                q_entry["encoded_width"] = slot["extra_meta"][0]["encoded_width"]
                q_entry["scale_factor"] = slot["extra_meta"][0]["scale_factor"]

            if slot["fr_pb"]:
                if single_cls:
                    fr_m = fpn_teacher.compute_dataset_level_coco_metrics(
                        slot["fr_gt"], slot["fr_pb"], slot["fr_ps"], all_ignore_boxes=slot["fr_ig"]
                    )
                else:
                    fr_m = fpn_teacher.compute_multiclass_dataset_coco_metrics(
                        slot["fr_gt"],
                        slot["fr_gc"],
                        slot["fr_pb"],
                        slot["fr_ps"],
                        slot["fr_pc"],
                        all_ignore_boxes=slot["fr_ig"],
                        target_classes=list(allowed_coco),
                    )
                q_entry["frcnn_ap50_pct"] = fr_m["gt_ap50_pct"] if math.isfinite(fr_m["gt_ap50_pct"]) else None
                q_entry["frcnn_ap50_95_pct"] = fr_m["gt_ap50_95_pct"] if math.isfinite(fr_m["gt_ap50_95_pct"]) else None

            if slot["yo_pb"]:
                if single_cls:
                    yo_m = fpn_teacher.compute_dataset_level_coco_metrics(
                        slot["fr_gt"], slot["yo_pb"], slot["yo_ps"], all_ignore_boxes=slot["fr_ig"]
                    )
                else:
                    yo_m = fpn_teacher.compute_multiclass_dataset_coco_metrics(
                        slot["fr_gt"],
                        slot["fr_gc"],
                        slot["yo_pb"],
                        slot["yo_ps"],
                        slot["yo_pc"],
                        all_ignore_boxes=slot["fr_ig"],
                        target_classes=list(allowed_coco),
                    )
                q_entry["yolov8s_ap50_pct"] = yo_m["gt_ap50_pct"] if math.isfinite(yo_m["gt_ap50_pct"]) else None
                q_entry["yolov8s_ap50_95_pct"] = yo_m["gt_ap50_95_pct"] if math.isfinite(yo_m["gt_ap50_95_pct"]) else None

            if run_mot and slot["seq_dets"]:
                seq_ms: List[Dict[str, Any]] = []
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
                        seq_ms.append(
                            compute_mot_tracking_metrics(gb_s, gid_s, tb_s, tid_s, ignore_boxes_seq=ig_s)
                        )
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

            per_qp[str(qp_i)] = q_entry
        methods_summary[m_name] = {"per_qp": per_qp}

    # Monotonic PCHIP BD-BR vs anchor_x265
    anc = methods_summary["anchor_x265"]["per_qp"]
    anc_r = [anc[str(int(q))]["total_bpp"] for q in crfs]
    anc_p = [anc[str(int(q))]["p_frame_bpp"] for q in crfs]
    for m_name, m_entry in methods_summary.items():
        mp = m_entry["per_qp"]
        mr = [mp[str(int(q))]["total_bpp"] for q in crfs]
        mp_r = [mp[str(int(q))]["p_frame_bpp"] for q in crfs]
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
                anc[str(int(q))].get(key) is not None and mp[str(int(q))].get(key) is not None
                for q in crfs
            ):
                m_entry[f"bdbr_{key.replace('_pct', '')}"] = (
                    0.0
                    if m_name == "anchor_x265"
                    else _safe_bdbr(
                        anc_r,
                        [anc[str(int(q))][key] for q in crfs],
                        mr,
                        [mp[str(int(q))][key] for q in crfs],
                    )
                )
        if all(
            anc[str(int(q))].get("frcnn_ap50_pct") is not None
            and mp[str(int(q))].get("frcnn_ap50_pct") is not None
            for q in crfs
        ):
            m_entry["bdbr_p_frcnn_ap50"] = (
                0.0
                if m_name == "anchor_x265"
                else _safe_bdbr(
                    anc_p,
                    [anc[str(int(q))]["frcnn_ap50_pct"] for q in crfs],
                    mp_r,
                    [mp[str(int(q))]["frcnn_ap50_pct"] for q in crfs],
                )
            )

    # 10,000-resample paired clip-block bootstrap 95% CIs (single-class & multi-class)
    if require_real_detector or (per_m_q_stats[("anchor_x265", int(crfs[0]))]["fr_pb"]):
        cis = compute_det_bootstrap_cis(
            per_m_q_stats,
            method_names=method_list,
            allowed_coco=allowed_coco,
            crfs=[int(q) for q in crfs],
            n_clips=n_clips,
            bootstrap_resamples=bootstrap_resamples,
        )
        for m_name, ci_map in cis.items():
            methods_summary[m_name].update(ci_map)

    if "detector_roi_codec_addroi" in methods_summary and roi_diag_rows:
        methods_summary["detector_roi_codec_addroi"]["oracle_roi_diagnostics"] = {
            "mean_fg_qg_frac": round(float(np.mean([r["fg_qg_frac"] for r in roi_diag_rows])), 5),
            "mean_fg_halo_qg_frac": round(float(np.mean([r["fg_halo_qg_frac"] for r in roi_diag_rows])), 5),
            "mean_bg_coarsened_qg_frac": round(float(np.mean([r["bg_coarsened_qg_frac"] for r in roi_diag_rows])), 5),
            "mean_dqp": round(float(np.mean([r["mean_dqp"] for r in roi_diag_rows])), 5),
            "bg_dqp_setting": float(roi_bg_dqp),
            "context_pad_px": int(roi_context_pad),
            "score_thresh": float(roi_score_thresh),
            "halo_guard": "3x3_qg_maxpool",
            "zero_pixel_modification": True,
        }

    report: Dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "suite": "mpeg_vcm_v4",
        "task_type": "det_mot",
        "dataset": dataset_name,
        "codec": codec_name,
        "num_clips": n_clips,
        "gop_len": int(gop_len),
        "crfs": [int(q) for q in crfs],
        "allowed_coco_classes": [int(c) for c in allowed_coco],
        "bootstrap_resamples": int(bootstrap_resamples),
        "elapsed_sec": round(time.perf_counter() - t_start, 2),
        "methods": methods_summary,
    }
    report["anchor_parity"] = check_anchor_parity(
        report, ref_reports_dir, dataset_name, codec_name, crfs
    )
    return report


@torch.no_grad()
def evaluate_davis_mpeg_vcm(
    *,
    davis_root: str,
    methods: Sequence[str],
    seg_eval: InstanceSegEvaluator,
    roi_detector: Optional[torch.nn.Module],
    codec_name: str,
    codec: HybridX265STE,
    device: torch.device,
    img_hw: Tuple[int, int],
    crfs: Sequence[int],
    gop_len: int,
    max_clips: int = 0,
    bootstrap_resamples: int = 10000,
    roi_bg_dqp: float = DEFAULT_ROI_BG_DQP,
    roi_context_pad: int = DEFAULT_ROI_CONTEXT_PAD,
    roi_score_thresh: float = DEFAULT_ROI_SCORE_THRESH,
    scale_by_qp: Optional[Dict[int, float]] = None,
    ref_reports_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Evaluates MPEG-VCM baselines on DAVIS-2017 val (`J`, `F`, `J&F`) with 10k clip-block CI."""
    ds = RealVCMVideoDataset(
        data_root=davis_root,
        shard_id=0,
        num_shards=1,
        clip_len=int(gop_len),
        stride=int(gop_len),
        img_size=img_hw,
        is_train=False,
        enforce_disjoint_split=True,
        split="val",
        dataset_filter="davis",
        truncate_boxes=True,
    )
    n_clips = min(len(ds), int(max_clips)) if int(max_clips) > 0 else len(ds)
    if n_clips == 0:
        return {"status": "skipped", "dataset": "davis", "codec": codec_name, "reason": "0 DAVIS-val clips found"}

    from PIL import Image

    codec_spec = CODEC_SPECS[codec_name]
    method_list = list(methods)
    if "anchor_x265" not in method_list:
        method_list = ["anchor_x265"] + method_list

    per_m_q: Dict[Tuple[str, int], Dict[str, Any]] = {
        (m, int(q)): {
            "tot_bits": [],
            "tot_pix": [],
            "mr_j": [],
            "mr_f": [],
            "mr_jf": [],
            "yo_j": [],
            "yo_f": [],
            "yo_jf": [],
        }
        for m in method_list
        for q in crfs
    }
    clip_boot_rows: Dict[Tuple[str, int], List[Dict[str, float]]] = {
        (m, int(q)): [] for m in method_list for q in crfs
    }
    roi_diag_rows: List[Dict[str, float]] = []
    t_start = time.perf_counter()

    for idx in range(n_clips):
        if idx == 0 or (idx + 1) % 5 == 0 or (idx + 1) == n_clips:
            print(
                f"[MPEG-VCM DAVIS/{codec_name}] clip {idx + 1}/{n_clips} [{time.perf_counter() - t_start:.1f}s]",
                flush=True,
            )
        sample = ds[idx]
        mask_paths = ds.clips[idx]["mask_paths"]
        video = sample["video"].unsqueeze(0).to(device)
        b, t, c, h, w = video.shape

        gt_masks_per_f: List[List[np.ndarray]] = []
        for mp in mask_paths:
            arr = np.array(Image.open(mp))
            if arr.ndim == 3:
                arr = arr[..., 0]
            if arr.shape[:2] != (h, w):
                arr_t = torch.from_numpy(arr.astype(np.float32))[None, None]
                arr = F.interpolate(arr_t, size=(h, w), mode="nearest")[0, 0].numpy().astype(np.int32)
            insts = [
                (arr == int(uid))
                for uid in np.unique(arr)
                if int(uid) > 0 and int((arr == int(uid)).sum()) >= 16
            ]
            gt_masks_per_f.append(insts)

        roi_dqp_clip: Optional[torch.Tensor] = None
        if "detector_roi_codec_addroi" in method_list:
            if roi_detector is not None:
                clean_dets = run_clean_frcnn_detector(video, roi_detector, chunk_size=4)
                roi_boxes = extract_clean_frcnn_roi_boxes(
                    clean_dets, allowed_coco=None, score_thresh=roi_score_thresh
                )
            else:
                roi_boxes = [torch.zeros((0, 4), dtype=torch.float32) for _ in range(t)]
            roi_dqp_clip, roi_stats = build_oracle_roi_dqp_offsets(
                video,
                roi_boxes,
                qg_size=DEFAULT_QG_SIZE,
                bg_dqp=roi_bg_dqp,
                context_pad=roi_context_pad,
            )
            roi_diag_rows.append(roi_stats)

        blur_ema_clip = (
            apply_deterministic_blur_ema(video) if "deterministic_blur_ema" in method_list else None
        )

        for qp in crfs:
            qp_i = int(qp)
            for m_name in method_list:
                c_out = encode_clip_for_mpeg_vcm_method(
                    m_name,
                    video,
                    qp_i,
                    codec,
                    codec_spec,
                    gop_len,
                    roi_dqp=roi_dqp_clip,
                    blur_ema_video=blur_ema_clip,
                    scale_by_qp=scale_by_qp,
                )
                slot = per_m_q[(m_name, qp_i)]
                tb = float(c_out["total_bpp"]) * float(t * h * w)
                tp = float(t * h * w)
                slot["tot_bits"].append(tb)
                slot["tot_pix"].append(tp)
                recon_flat = torch.clamp(c_out["video_recon"].view(b * t, c, h, w), 0.0, 1.0)

                c_mr_sum, c_mr_cnt = 0.0, 0.0
                for fi in range(t):
                    out_mr = seg_eval.maskrcnn([recon_flat[fi]])[0]
                    keep = out_mr["scores"] >= 0.05
                    pm = (
                        (out_mr["masks"][keep, 0] > 0.5).detach().cpu().numpy()
                        if bool(keep.any())
                        else np.zeros((0, h, w), dtype=bool)
                    )
                    j_v, f_v, jf_v = _compute_j_and_f_score(pm, gt_masks_per_f[fi], device)
                    if math.isfinite(jf_v):
                        slot["mr_j"].append(j_v)
                        slot["mr_f"].append(f_v)
                        slot["mr_jf"].append(jf_v)
                        c_mr_sum += jf_v
                        c_mr_cnt += 1.0

                c_yo_sum, c_yo_cnt = 0.0, 0.0
                if seg_eval.has_yolov8s_seg:
                    y_seg = seg_eval._yolo_holder[0]
                    yolo_res = y_seg.predict(source=recon_flat, imgsz=max(h, w), conf=0.05, verbose=False)
                    for fi, r in enumerate(yolo_res):
                        if r.masks is not None and r.masks.data is not None and len(r.masks.data) > 0:
                            m_data = r.masks.data.float().unsqueeze(1)
                            if m_data.shape[-2:] != (h, w):
                                m_data = F.interpolate(m_data, size=(h, w), mode="bilinear", align_corners=False)
                            pm = (m_data[:, 0] > 0.5).detach().cpu().numpy()
                        else:
                            pm = np.zeros((0, h, w), dtype=bool)
                        j_v, f_v, jf_v = _compute_j_and_f_score(pm, gt_masks_per_f[fi], device)
                        if math.isfinite(jf_v):
                            slot["yo_j"].append(j_v)
                            slot["yo_f"].append(f_v)
                            slot["yo_jf"].append(jf_v)
                            c_yo_sum += jf_v
                            c_yo_cnt += 1.0

                clip_boot_rows[(m_name, qp_i)].append(
                    {
                        "tot_bits": tb,
                        "tot_pix": tp,
                        "mr_jf_sum": c_mr_sum,
                        "mr_jf_cnt": c_mr_cnt,
                        "yo_jf_sum": c_yo_sum,
                        "yo_jf_cnt": c_yo_cnt,
                    }
                )

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    methods_out: Dict[str, Any] = {}
    for m_name in method_list:
        per_qp = {}
        for q in crfs:
            qp_i = int(q)
            sl = per_m_q[(m_name, qp_i)]
            row: Dict[str, Any] = {
                "total_bpp": round(float(sum(sl["tot_bits"]) / max(1.0, sum(sl["tot_pix"]))), 6),
                "maskrcnn_j_pct": round(float(np.mean(sl["mr_j"])), 2) if sl["mr_j"] else None,
                "maskrcnn_f_pct": round(float(np.mean(sl["mr_f"])), 2) if sl["mr_f"] else None,
                "maskrcnn_jf_pct": round(float(np.mean(sl["mr_jf"])), 2) if sl["mr_jf"] else None,
            }
            if sl["yo_jf"]:
                row["yolov8s_seg_jf_pct"] = round(float(np.mean(sl["yo_jf"])), 2)
            per_qp[str(qp_i)] = row
        methods_out[m_name] = {"per_qp": per_qp}

    anc = methods_out["anchor_x265"]["per_qp"]
    ar = [anc[str(int(q))]["total_bpp"] for q in crfs]
    for m_name, ment in methods_out.items():
        mp = ment["per_qp"]
        mr = [mp[str(int(q))]["total_bpp"] for q in crfs]
        for k in ("maskrcnn_jf_pct", "yolov8s_seg_jf_pct"):
            if all(anc[str(int(q))].get(k) is not None and mp[str(int(q))].get(k) is not None for q in crfs):
                ment[f"bdbr_{k.replace('_pct', '')}"] = (
                    0.0
                    if m_name == "anchor_x265"
                    else _safe_bdbr(
                        ar,
                        [anc[str(int(q))][k] for q in crfs],
                        mr,
                        [mp[str(int(q))][k] for q in crfs],
                    )
                )

    cis = compute_davis_bootstrap_cis(
        clip_boot_rows,
        method_names=method_list,
        crfs=[int(q) for q in crfs],
        n_clips=n_clips,
        bootstrap_resamples=bootstrap_resamples,
    )
    for m_name, ci_map in cis.items():
        methods_out[m_name].update(ci_map)

    if "detector_roi_codec_addroi" in methods_out and roi_diag_rows:
        methods_out["detector_roi_codec_addroi"]["oracle_roi_diagnostics"] = {
            "mean_fg_qg_frac": round(float(np.mean([r["fg_qg_frac"] for r in roi_diag_rows])), 5),
            "mean_fg_halo_qg_frac": round(float(np.mean([r["fg_halo_qg_frac"] for r in roi_diag_rows])), 5),
            "mean_dqp": round(float(np.mean([r["mean_dqp"] for r in roi_diag_rows])), 5),
            "zero_pixel_modification": True,
        }

    report: Dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "suite": "mpeg_vcm_v4",
        "task_type": "instseg_davis",
        "dataset": "DAVIS-2017-val",
        "codec": codec_name,
        "num_clips": n_clips,
        "gop_len": int(gop_len),
        "crfs": [int(q) for q in crfs],
        "bootstrap_resamples": int(bootstrap_resamples),
        "elapsed_sec": round(time.perf_counter() - t_start, 2),
        "methods": methods_out,
    }
    report["anchor_parity"] = check_anchor_parity(
        report, ref_reports_dir, "davis", codec_name, crfs
    )
    return report


@torch.no_grad()
def evaluate_mots_mpeg_vcm(
    *,
    dataset_key: str,
    data_root: str,
    mots_gt_dir: str,
    out_dir: Path,
    methods: Sequence[str],
    seg_eval: InstanceSegEvaluator,
    roi_detector: Optional[torch.nn.Module],
    codec_name: str,
    codec: HybridX265STE,
    device: torch.device,
    img_hw: Tuple[int, int],
    crfs: Sequence[int],
    gop_len: int,
    max_clips: int = 0,
    bootstrap_resamples: int = 10000,
    roi_bg_dqp: float = DEFAULT_ROI_BG_DQP,
    roi_context_pad: int = DEFAULT_ROI_CONTEXT_PAD,
    roi_score_thresh: float = DEFAULT_ROI_SCORE_THRESH,
    scale_by_qp: Optional[Dict[int, float]] = None,
    ref_reports_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Evaluates MPEG-VCM baselines on `kitti_mots` (90c) or `mots20_11` (28c) with 10k CIs."""
    gt_by_seq = download_and_parse_mots_gt(
        dataset_key, out_dir / "mots_gt_cache", mots_gt_dir=mots_gt_dir
    )
    spec = INSTSEG_DATASET_SPECS[dataset_key]
    allowed_mots: List[int] = list(spec["allowed_mots"])
    roi_allowed_coco: Optional[List[int]] = spec["roi_allowed_coco"]

    if dataset_key == "mots20_11":
        ds = RealVCMVideoDataset(
            data_root=data_root,
            shard_id=0,
            num_shards=1,
            clip_len=int(gop_len),
            stride=int(gop_len),
            img_size=img_hw,
            is_train=False,
            enforce_disjoint_split=True,
            split="test",
            dataset_filter="mot17",
        )
        ds.clips = [c for c in ds.clips if _canonical_mots_seq_key(c["seq_name"]) == "0011"]
    else:
        ds = RealVCMVideoDataset(
            data_root=data_root,
            shard_id=0,
            num_shards=1,
            clip_len=int(gop_len),
            stride=int(gop_len),
            img_size=img_hw,
            is_train=False,
            enforce_disjoint_split=True,
            split="val",
            dataset_filter="kitti",
        )
        ds.clips = [
            c for c in ds.clips if _canonical_mots_seq_key(c["seq_name"]) in set(KITTI_MOTS_VAL_SEQS)
        ]

    if int(max_clips) > 0 and len(ds.clips) > int(max_clips):
        pick_idx = np.linspace(0, len(ds.clips) - 1, int(max_clips), dtype=int).tolist()
        ds.clips = [ds.clips[i] for i in pick_idx]

    n_clips = len(ds)
    if n_clips == 0:
        return {"status": "skipped", "dataset": dataset_key, "codec": codec_name, "reason": f"0 clips found for {dataset_key}"}

    codec_spec = CODEC_SPECS[codec_name]
    method_list = list(methods)
    if "anchor_x265" not in method_list:
        method_list = ["anchor_x265"] + method_list

    has_yolo_seg = bool(seg_eval.has_yolov8s_seg)
    mr_caches = {m: {int(q): {sc: [] for sc in allowed_mots} for q in crfs} for m in method_list}
    yo_caches = (
        {m: {int(q): {sc: [] for sc in allowed_mots} for q in crfs} for m in method_list}
        if has_yolo_seg
        else {}
    )
    roi_diag_rows: List[Dict[str, float]] = []
    t_start = time.perf_counter()

    for idx in range(n_clips):
        if idx == 0 or (idx + 1) % 5 == 0 or (idx + 1) == n_clips:
            print(
                f"[MPEG-VCM {dataset_key}/{codec_name}] clip {idx + 1}/{n_clips} [{time.perf_counter() - t_start:.1f}s]",
                flush=True,
            )
        sample = ds[idx]
        seq_key = _canonical_mots_seq_key(sample["seq_name"])
        seq_gt = gt_by_seq.get(seq_key, {})
        video = sample["video"].unsqueeze(0).to(device)
        b, t, _, h, w = video.shape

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

        roi_dqp_clip: Optional[torch.Tensor] = None
        if "detector_roi_codec_addroi" in method_list:
            if roi_detector is not None:
                clean_dets = run_clean_frcnn_detector(video, roi_detector, chunk_size=4)
                roi_boxes = extract_clean_frcnn_roi_boxes(
                    clean_dets, allowed_coco=roi_allowed_coco, score_thresh=roi_score_thresh
                )
            else:
                roi_boxes = [torch.zeros((0, 4), dtype=torch.float32) for _ in range(t)]
            roi_dqp_clip, roi_stats = build_oracle_roi_dqp_offsets(
                video,
                roi_boxes,
                qg_size=DEFAULT_QG_SIZE,
                bg_dqp=roi_bg_dqp,
                context_pad=roi_context_pad,
            )
            roi_diag_rows.append(roi_stats)

        blur_ema_clip = (
            apply_deterministic_blur_ema(video) if "deterministic_blur_ema" in method_list else None
        )

        for qp in crfs:
            qp_i = int(qp)
            for m_name in method_list:
                c_out = encode_clip_for_mpeg_vcm_method(
                    m_name,
                    video,
                    qp_i,
                    codec,
                    codec_spec,
                    gop_len,
                    roi_dqp=roi_dqp_clip,
                    blur_ema_video=blur_ema_clip,
                    scale_by_qp=scale_by_qp,
                )
                preds = seg_eval.predict_clip(c_out["video_recon"], allowed_mots_classes=allowed_mots)
                tb = float(c_out["total_bpp"]) * float(t * h * w)
                pb_v = (
                    float(c_out["p_frame_bpp"])
                    if math.isfinite(float(c_out["p_frame_bpp"]))
                    else float(c_out["total_bpp"])
                )
                pb = pb_v * float(max(1, t - 1) * h * w)
                for cid in allowed_mots:
                    mr_fc, yo_fc = [], []
                    for fi in range(t):
                        gm = gt_masks_f[fi][gt_cls_f[fi] == cid]
                        pm, ps = preds["maskrcnn_r50_fpn_v2"][fi].get(
                            cid, (np.zeros((0, h, w), dtype=bool), np.zeros((0,), dtype=np.float32))
                        )
                        mr_fc.append(compute_frame_mask_iou_and_boundary(pm, ps, gm, ig_union_f[fi], device))
                        if has_yolo_seg and "yolov8s_seg" in preds:
                            ym, ys = preds["yolov8s_seg"][fi].get(
                                cid, (np.zeros((0, h, w), dtype=bool), np.zeros((0,), dtype=np.float32))
                            )
                            yo_fc.append(compute_frame_mask_iou_and_boundary(ym, ys, gm, ig_union_f[fi], device))
                    mr_caches[m_name][qp_i][cid].append(
                        {
                            "tot_bits": tb,
                            "tot_pix": t * h * w,
                            "p_bits": pb,
                            "p_pix": max(1, t - 1) * h * w,
                            "frame_caches": mr_fc,
                        }
                    )
                    if has_yolo_seg:
                        yo_caches[m_name][qp_i][cid].append(
                            {
                                "tot_bits": tb,
                                "tot_pix": t * h * w,
                                "p_bits": pb,
                                "p_pix": max(1, t - 1) * h * w,
                                "frame_caches": yo_fc,
                            }
                        )

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    rng = np.random.default_rng(2026)
    boot_w = (
        rng.multinomial(
            n_clips, np.full(n_clips, 1.0 / float(n_clips)), size=int(bootstrap_resamples)
        ).astype(np.float64)
        if (int(bootstrap_resamples) > 0 and n_clips >= 2)
        else np.ones((1, n_clips), dtype=np.float64)
    )
    det_w = np.ones((1, n_clips), dtype=np.float64)
    int_crfs = [int(q) for q in crfs]

    mr_curves = {
        (m, cid): _PreparedMaskBootstrapCurve({q: mr_caches[m][q][cid] for q in int_crfs}, crfs=int_crfs)
        for m in method_list
        for cid in allowed_mots
    }
    yo_curves = (
        {
            (m, cid): _PreparedMaskBootstrapCurve({q: yo_caches[m][q][cid] for q in int_crfs}, crfs=int_crfs)
            for m in method_list
            for cid in allowed_mots
        }
        if has_yolo_seg
        else {}
    )

    mr_det = {k: v.evaluate_resampled_curves(det_w) for k, v in mr_curves.items()}
    yo_det = {k: v.evaluate_resampled_curves(det_w) for k, v in yo_curves.items()} if has_yolo_seg else {}

    methods_out: Dict[str, Any] = {}
    for m_name in method_list:
        per_qp = {}
        for qi, q in enumerate(int_crfs):
            tb_sum = sum(c["tot_bits"] for c in mr_caches[m_name][q][allowed_mots[0]])
            tp_sum = sum(c["tot_pix"] for c in mr_caches[m_name][q][allowed_mots[0]])
            q_row: Dict[str, Any] = {
                "total_bpp": round(float(tb_sum / max(1.0, tp_sum)), 6),
                "maskrcnn_mask_ap50_pct": _clean_float(
                    np.nanmean([mr_det[(m_name, cid)]["mask_ap50_pct"][0, qi] for cid in allowed_mots]), 2
                ),
                "maskrcnn_mask_ap50_95_pct": _clean_float(
                    np.nanmean([mr_det[(m_name, cid)]["mask_ap50_95_pct"][0, qi] for cid in allowed_mots]), 2
                ),
            }
            for cid in allowed_mots:
                cname_cls = MOTS_CLASS_NAMES.get(cid, str(cid))
                q_row[f"maskrcnn_{cname_cls}_ap50_pct"] = _clean_float(
                    mr_det[(m_name, cid)]["mask_ap50_pct"][0, qi], 2
                )
            if has_yolo_seg:
                q_row["yolov8s_seg_mask_ap50_pct"] = _clean_float(
                    np.nanmean([yo_det[(m_name, cid)]["mask_ap50_pct"][0, qi] for cid in allowed_mots]), 2
                )
                q_row["yolov8s_seg_mask_ap50_95_pct"] = _clean_float(
                    np.nanmean([yo_det[(m_name, cid)]["mask_ap50_95_pct"][0, qi] for cid in allowed_mots]), 2
                )
                for cid in allowed_mots:
                    cname_cls = MOTS_CLASS_NAMES.get(cid, str(cid))
                    q_row[f"yolov8s_seg_{cname_cls}_ap50_pct"] = _clean_float(
                        yo_det[(m_name, cid)]["mask_ap50_pct"][0, qi], 2
                    )
            per_qp[str(q)] = q_row
        methods_out[m_name] = {"per_qp": per_qp}

    anc = methods_out["anchor_x265"]["per_qp"]
    ar = [anc[str(q)]["total_bpp"] for q in int_crfs]
    stat_keys = ["maskrcnn_mask_ap50_pct", "maskrcnn_mask_ap50_95_pct"] + [
        f"maskrcnn_{MOTS_CLASS_NAMES.get(c, str(c))}_ap50_pct" for c in allowed_mots
    ]
    if has_yolo_seg:
        stat_keys += ["yolov8s_seg_mask_ap50_pct", "yolov8s_seg_mask_ap50_95_pct"] + [
            f"yolov8s_seg_{MOTS_CLASS_NAMES.get(c, str(c))}_ap50_pct" for c in allowed_mots
        ]
    for m_name, ment in methods_out.items():
        mp = ment["per_qp"]
        mr = [mp[str(q)]["total_bpp"] for q in int_crfs]
        for k in stat_keys:
            if all(anc[str(q)].get(k) is not None and mp[str(q)].get(k) is not None for q in int_crfs):
                ment[f"bdbr_{k.replace('_pct', '')}"] = (
                    0.0
                    if m_name == "anchor_x265"
                    else _safe_bdbr(
                        ar, [anc[str(q)][k] for q in int_crfs], mr, [mp[str(q)][k] for q in int_crfs]
                    )
                )

    if len(int_crfs) >= 4 and n_clips >= 2 and int(bootstrap_resamples) > 0:
        mr_boot = {k: v.evaluate_resampled_curves(boot_w) for k, v in mr_curves.items()}
        yo_boot = {k: v.evaluate_resampled_curves(boot_w) for k, v in yo_curves.items()} if has_yolo_seg else {}
        for m_name in method_list:
            if m_name == "anchor_x265":
                continue
            anc_r_b = mr_boot[("anchor_x265", allowed_mots[0])]["tot_bpp"]
            m_r_b = mr_boot[(m_name, allowed_mots[0])]["tot_bpp"]
            anc_ap_b = np.mean([mr_boot[("anchor_x265", cid)]["mask_ap50_pct"] for cid in allowed_mots], axis=0)
            m_ap_b = np.mean([mr_boot[(m_name, cid)]["mask_ap50_pct"] for cid in allowed_mots], axis=0)
            s_mr = _summarize_bootstrap_samples(_compute_bdbr_samples(anc_r_b, anc_ap_b, m_r_b, m_ap_b))
            if s_mr is not None:
                methods_out[m_name]["bdbr_maskrcnn_mask_ap50_ci95"] = s_mr["ci95"]
            if has_yolo_seg:
                anc_yo_b = np.mean([yo_boot[("anchor_x265", cid)]["mask_ap50_pct"] for cid in allowed_mots], axis=0)
                m_yo_b = np.mean([yo_boot[(m_name, cid)]["mask_ap50_pct"] for cid in allowed_mots], axis=0)
                s_yo = _summarize_bootstrap_samples(_compute_bdbr_samples(anc_r_b, anc_yo_b, m_r_b, m_yo_b))
                if s_yo is not None:
                    methods_out[m_name]["bdbr_yolov8s_seg_mask_ap50_ci95"] = s_yo["ci95"]

    if "detector_roi_codec_addroi" in methods_out and roi_diag_rows:
        methods_out["detector_roi_codec_addroi"]["oracle_roi_diagnostics"] = {
            "mean_fg_qg_frac": round(float(np.mean([r["fg_qg_frac"] for r in roi_diag_rows])), 5),
            "mean_fg_halo_qg_frac": round(float(np.mean([r["fg_halo_qg_frac"] for r in roi_diag_rows])), 5),
            "mean_dqp": round(float(np.mean([r["mean_dqp"] for r in roi_diag_rows])), 5),
            "zero_pixel_modification": True,
        }

    report: Dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "suite": "mpeg_vcm_v4",
        "task_type": "instseg_mots",
        "dataset": dataset_key,
        "codec": codec_name,
        "num_clips": n_clips,
        "gop_len": int(gop_len),
        "crfs": int_crfs,
        "bootstrap_resamples": int(bootstrap_resamples),
        "elapsed_sec": round(time.perf_counter() - t_start, 2),
        "methods": methods_out,
    }
    report["anchor_parity"] = check_anchor_parity(
        report, ref_reports_dir, dataset_key, codec_name, int_crfs
    )
    return report


# ======================================================================================
# 5. Recursive Kaggle / Local Dataset Auto-Discovery & Incremental Checkpoint Resume
# ======================================================================================


def discover_v4_datasets(
    explicit_roots: Optional[Dict[str, str]] = None,
    search_roots: Sequence[str] = ("/kaggle/input",),
) -> Dict[str, str]:
    """
    Auto-discovers all T-SCOPE v4 datasets recursively under `/kaggle/input` (supporting both
    `/kaggle/input/<slug>` and newer `/kaggle/input/datasets/<owner>/<slug>`) while honoring
    explicit CLI overrides first.
    """
    resolved: Dict[str, str] = {}
    if explicit_roots:
        for key, raw in explicit_roots.items():
            val = (raw or "").strip()
            if val and val.lower() not in ("auto", "none") and Path(val).exists():
                resolved[key] = str(Path(val))

    roots_to_scan = [Path(p) for p in search_roots if p and Path(p).exists()]
    for base in roots_to_scan:
        # 1. MOT17 / MOT20
        if "mot17" not in resolved or "mot20" not in resolved:
            for gt_file in sorted(base.rglob("gt.txt")):
                seq_dir = gt_file.parent.parent
                if not (seq_dir / "img1").is_dir():
                    continue
                upper = seq_dir.name.upper()
                if upper.startswith("MOT17-") and "mot17" not in resolved:
                    resolved["mot17"] = str(seq_dir.parent)
                elif upper.startswith("MOT20-") and "mot20" not in resolved:
                    resolved["mot20"] = str(seq_dir.parent)

        # 2. KITTI Tracking (shared by kitti_val + kitti_mots)
        if "kitti" not in resolved:
            for lbl_dir in sorted(base.rglob("label_02")):
                if lbl_dir.is_dir() and (lbl_dir.parent / "image_02").is_dir():
                    resolved["kitti"] = str(lbl_dir.parent)
                    break

        # 3. VisDrone2019-VID (prefer val parent so enforce_disjoint_split=True picks val split)
        if "visdrone" not in resolved:
            vd_cands: List[Path] = []
            for seqs_dir in sorted(base.rglob("sequences")):
                if seqs_dir.is_dir() and (seqs_dir.parent / "annotations").is_dir():
                    vd_cands.append(seqs_dir.parent)
            if vd_cands:
                val_cands = [p for p in vd_cands if "val" in str(p).lower()]
                resolved["visdrone"] = str(val_cands[0] if val_cands else vd_cands[0])

        # 4. DAVIS-2017
        if "davis" not in resolved:
            for jpeg_dir in sorted(base.rglob("JPEGImages")):
                if jpeg_dir.is_dir() and (jpeg_dir.parent / "Annotations").is_dir():
                    resolved["davis"] = str(jpeg_dir.parent)
                    break

        # 5. UA-DETRAC
        if "ua_detrac" not in resolved:
            for xml_p in sorted(base.rglob("*.xml")):
                stem = xml_p.stem
                if not stem.upper().startswith("MVI_"):
                    continue
                # Check if sibling/parent tree contains matching image directory
                parent_cand = xml_p.parent.parent
                if any(parent_cand.rglob(stem)):
                    resolved["ua_detrac"] = str(parent_cand)
                    break

    return resolved


def ensure_davis_2017(target_dir: Path) -> Optional[str]:
    """Downloads and extracts official DAVIS-2017 trainval 480p archive if not already present."""
    existing = discover_v4_datasets(search_roots=[str(target_dir)]).get("davis")
    if existing:
        return existing

    target_dir.mkdir(parents=True, exist_ok=True)
    zip_path = target_dir / "DAVIS-2017-trainval-480p.zip"
    try:
        if not zip_path.is_file():
            print(f"[DAVIS Download] Fetching {DAVIS_2017_ZIP_URL} -> {zip_path}...", flush=True)
            req = urllib.request.Request(DAVIS_2017_ZIP_URL, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=300) as resp, zip_path.open("wb") as dst:
                while True:
                    chunk = resp.read(1024 * 1024)
                    if not chunk:
                        break
                    dst.write(chunk)
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(target_dir)
        found = discover_v4_datasets(search_roots=[str(target_dir)]).get("davis")
        if found:
            print(f"[DAVIS Download] Extracted DAVIS-2017 -> {found}", flush=True)
        return found
    except Exception as exc:
        print(f"[DAVIS Download] Warning: failed to fetch DAVIS-2017 ({exc})", flush=True)
        return None


def dataset_checkpoint_path(out_dir: Path, dataset_key: str, codec_name: str) -> Path:
    return Path(out_dir) / f"eval_mpeg_vcm_{dataset_key}_{codec_name}.json"


def is_dataset_checkpoint_complete(
    ckpt_path: Path,
    required_methods: Sequence[str],
    crfs: Sequence[int],
    expected_num_clips: int = 0,
) -> bool:
    """Checks whether an incremental per-dataset JSON checkpoint is valid and complete for `--resume`."""
    if not ckpt_path.is_file():
        return False
    try:
        data = json.loads(ckpt_path.read_text(encoding="utf-8"))
    except Exception:
        return False
    if not isinstance(data, dict) or data.get("status") == "skipped":
        return False
    num_clips = int(data.get("num_clips", 0) or 0)
    if num_clips <= 0:
        return False
    if expected_num_clips > 0 and num_clips != int(expected_num_clips):
        return False
    methods_map = data.get("methods")
    if not isinstance(methods_map, dict):
        return False
    for m in required_methods:
        entry = methods_map.get(m)
        if not isinstance(entry, dict):
            return False
        pqp = entry.get("per_qp")
        if not isinstance(pqp, dict):
            return False
        for q in crfs:
            if str(int(q)) not in pqp:
                return False
    return True


# ======================================================================================
# 6. Aggregated Summary, Markdown Report & Paper LaTeX Table (`table_mpeg_vcm_v4.tex`)
# ======================================================================================


def _tex_escape(s: str) -> str:
    return str(s).replace("&", r"\&").replace("_", r"\_").replace("%", r"\%")


def _fmt_bdbr(val: Any, *, latex: bool = False, bold: bool = False) -> str:
    if not isinstance(val, (int, float)) or not math.isfinite(float(val)):
        return "--"
    txt = f"{float(val):+.2f}" + (r"\%" if latex else "%")
    if not bold:
        return txt
    return rf"\textbf{{{txt}}}" if latex else f"**{txt}**"


def _fmt_bdbr_with_ci(
    entry: Dict[str, Any],
    key: str,
    ci_key: str,
    *,
    latex: bool = False,
    bold: bool = False,
) -> str:
    val = entry.get(key)
    base = _fmt_bdbr(val, latex=latex, bold=bold)
    if base == "--":
        return "--"
    ci = entry.get(ci_key)
    if isinstance(ci, (list, tuple)) and len(ci) == 2 and all(isinstance(x, (int, float)) for x in ci):
        ci_str = f"[{float(ci[0]):+.1f}, {float(ci[1]):+.1f}]"
        return f"{base} {{\\scriptsize {ci_str}}}" if latex else f"{base} `{ci_str}`"
    return base


def _load_json_if_exists(path: Path) -> Dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def aggregate_mpeg_vcm_reports(
    out_dir: Path,
    ref_reports_dir: Optional[Path] = None,
    codec_name: str = "x265_ldp",
) -> Dict[str, Any]:
    """
    Aggregates all incremental `eval_mpeg_vcm_<dataset>_<codec>.json` checkpoints in `out_dir`
    and writes:
      - `mpeg_vcm_v4_summary.json`
      - `MPEG_VCM_V4_BENCHMARK_REPORT.md`
      - `table_mpeg_vcm_v4.tex`
    Optionally overlays published T-SCOPE v4 reference rows (`v4_resnet18_full`, `v4_resnet18_iwa`,
    `official_miccunifi_scope`) from `ref_reports_dir` for direct side-by-side comparison.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    reports_by_ds: Dict[str, Dict[str, Any]] = {}
    for ds_key in ALL_V4_DATASETS:
        p = dataset_checkpoint_path(out_dir, ds_key, codec_name)
        if p.is_file():
            reports_by_ds[ds_key] = _load_json_if_exists(p)

    # Also collect any non-default dataset/codec files present in out_dir
    all_json_reports: Dict[str, Dict[str, Any]] = {}
    for jp in sorted(out_dir.glob("eval_mpeg_vcm_*.json")):
        all_json_reports[jp.name] = _load_json_if_exists(jp)

    ref_by_ds: Dict[str, Dict[str, Any]] = {}
    if ref_reports_dir is not None and Path(ref_reports_dir).is_dir():
        for ds_key in ALL_V4_DATASETS:
            rp = Path(ref_reports_dir) / f"eval_{ds_key}_{codec_name}.json"
            if rp.is_file():
                ref_by_ds[ds_key] = _load_json_if_exists(rp)

    present_methods = set()
    for rep in reports_by_ds.values():
        present_methods.update(rep.get("methods", {}).keys())

    # Ordered rows: Anchor -> MPEG-VCM baselines -> optional Blur+EMA -> T-SCOPE v4 reference rows
    row_specs: List[Tuple[str, str, str]] = [("Direct libx265 Anchor", "anchor_x265", "eval")]
    if "mpeg_vcm_spatial_resampling" in present_methods or not present_methods:
        row_specs.append(("MPEG-VCM Spatial Resampling", "mpeg_vcm_spatial_resampling", "eval"))
    if "deterministic_blur_ema" in present_methods:
        row_specs.append(("Deterministic Blur+EMA", "deterministic_blur_ema", "eval"))
    if "detector_roi_codec_addroi" in present_methods or not present_methods:
        row_specs.append(("Detector-ROI addroi (Oracle)", "detector_roi_codec_addroi", "eval"))

    if ref_by_ds:
        row_specs.extend(
            [
                ("Official SCOPE (arXiv '26) [Ref]", "official_miccunifi_scope", "ref"),
                ("T-SCOPE v4 IWA (>198 FPS) [Ref]", "v4_resnet18_iwa", "ref"),
                ("T-SCOPE v4 Full (Max Comp.) [Ref]", "v4_resnet18_full", "ref"),
            ]
        )

    def _get_entry(ds_key: str, m_key: str, source: str) -> Dict[str, Any]:
        src = reports_by_ds if source == "eval" else ref_by_ds
        rep = src.get(ds_key, {})
        methods = rep.get("methods", {})
        if m_key in methods:
            return methods[m_key]
        if m_key == "anchor_x265" and "anchor" in methods:
            return methods["anchor"]
        return {}

    md_lines: List[str] = [
        f"# MPEG-VCM Standard-Compliant Baselines on T-SCOPE v4 Multi-Domain Suite (`{codec_name}`)",
        "",
        f"- Completed datasets in `{out_dir.name}`: `{len(reports_by_ds)}/{len(ALL_V4_DATASETS)}` "
        f"({', '.join(sorted(reports_by_ds.keys())) or 'none'})",
        "- Protocol: `libx265` LDP `GOP=32`, `640x384`, `yuv420p`, `CRF in {27, 32, 37, 42}`, "
        "`aq-mode=2`, monotonic `PCHIP BD-BR` + 10k paired clip-block bootstrap 95% CIs.",
    ]
    tex_lines: List[str] = [
        "% Auto-generated by scripts/eval_mpeg_vcm_v4.py",
        "% P0 MPEG-VCM Standard-Compliant Baselines across T-SCOPE v4 Multi-Domain Benchmarks",
        "",
    ]

    # Table I: Detection & ByteTrack MOT across 5 domains
    t1_cols: List[Tuple[str, str, str, str]] = [
        ("MOT17 FR50", "mot17", "bdbr_frcnn_ap50", "bdbr_frcnn_ap50_ci95"),
        ("MOT17 YO50", "mot17", "bdbr_yolov8s_ap50", "bdbr_yolov8s_ap50_ci95"),
        ("MOT17 HOTA", "mot17", "bdbr_hota", ""),
        ("MOT20 FR50", "mot20", "bdbr_frcnn_ap50", "bdbr_frcnn_ap50_ci95"),
        ("MOT20 YO50", "mot20", "bdbr_yolov8s_ap50", "bdbr_yolov8s_ap50_ci95"),
        ("MOT20 HOTA", "mot20", "bdbr_hota", ""),
        ("VisDrone FR50", "visdrone", "bdbr_frcnn_ap50", "bdbr_frcnn_ap50_ci95"),
        ("VisDrone YO50", "visdrone", "bdbr_yolov8s_ap50", "bdbr_yolov8s_ap50_ci95"),
        ("VisDrone HOTA", "visdrone", "bdbr_hota", ""),
        ("KITTI FR50", "kitti_val", "bdbr_frcnn_ap50", "bdbr_frcnn_ap50_ci95"),
        ("KITTI YO50", "kitti_val", "bdbr_yolov8s_ap50", "bdbr_yolov8s_ap50_ci95"),
        ("KITTI HOTA", "kitti_val", "bdbr_hota", ""),
        ("DETRAC FR50", "ua_detrac", "bdbr_frcnn_ap50", "bdbr_frcnn_ap50_ci95"),
        ("DETRAC HOTA", "ua_detrac", "bdbr_hota", ""),
    ]

    md_lines.append("\n## Table I: Detection & ByteTrack MOT BD-BR (%) Across 5 Domains\n")
    md_lines.append("| Method | " + " | ".join(c[0] for c in t1_cols) + " |")
    md_lines.append("| :--- | " + " | ".join("---:" for _ in t1_cols) + " |")

    tex_lines.append("% Table I: Multi-Domain Detection & Tracking BD-BR (%)")
    tex_lines.append(r"\begin{table*}[t]")
    tex_lines.append(r"\centering")
    tex_lines.append(
        r"\caption{MPEG-VCM standard-compliant baselines vs. T-SCOPE v4 on multi-domain detection "
        r"and ByteTrack MOT (libx265 LDP, GOP=32, $640\times 384$, yuv420p, PCHIP BD-BR \%; lower is better).}"
    )
    tex_lines.append(r"\label{tab:mpeg_vcm_v4_det_mot}")
    tex_lines.append(r"\resizebox{\textwidth}{!}{%")
    tex_lines.append(rf"\begin{{tabular}}{{l{'r' * len(t1_cols)}}}")
    tex_lines.append(r"\hline")
    tex_lines.append("Method & " + " & ".join(_tex_escape(c[0]) for c in t1_cols) + r" \\")
    tex_lines.append(r"\hline")

    for label, m_key, src in row_specs:
        m_cells = [label]
        t_cells = [_tex_escape(label)]
        for _, ds_k, met_k, ci_k in t1_cols:
            ent = _get_entry(ds_k, m_key, src)
            if ci_k and ds_k == "mot17" and met_k == "bdbr_frcnn_ap50":
                m_cells.append(_fmt_bdbr_with_ci(ent, met_k, ci_k, latex=False))
                t_cells.append(_fmt_bdbr_with_ci(ent, met_k, ci_k, latex=True))
            else:
                m_cells.append(_fmt_bdbr(ent.get(met_k), latex=False))
                t_cells.append(_fmt_bdbr(ent.get(met_k), latex=True))
        md_lines.append("| " + " | ".join(m_cells) + " |")
        tex_lines.append(" & ".join(t_cells) + r" \\")

    tex_lines.append(r"\hline")
    tex_lines.append(r"\end{tabular}}")
    tex_lines.append(r"\end{table*}")
    tex_lines.append("")

    # Table II: Instance Segmentation across KITTI-MOTS, DAVIS-2017, MOTS20-11
    t2_cols: List[Tuple[str, str, str, str]] = [
        ("KITTI-MOTS MR50 (95% CI)", "kitti_mots", "bdbr_maskrcnn_mask_ap50", "bdbr_maskrcnn_mask_ap50_ci95"),
        ("KITTI-MOTS YO50", "kitti_mots", "bdbr_yolov8s_seg_mask_ap50", ""),
        ("DAVIS MR J&F", "davis", "bdbr_maskrcnn_jf", "bdbr_maskrcnn_jf_ci95"),
        ("DAVIS YO J&F", "davis", "bdbr_yolov8s_seg_jf", ""),
        ("MOTS20-11 MR50", "mots20_11", "bdbr_maskrcnn_mask_ap50", "bdbr_maskrcnn_mask_ap50_ci95"),
        ("MOTS20-11 MR50:95", "mots20_11", "bdbr_maskrcnn_mask_ap50_95", ""),
        ("MOTS20-11 YO50", "mots20_11", "bdbr_yolov8s_seg_mask_ap50", ""),
    ]

    md_lines.append("\n## Table II: Instance Segmentation BD-BR (%) Across 3 Benchmarks\n")
    md_lines.append("| Method | " + " | ".join(c[0] for c in t2_cols) + " |")
    md_lines.append("| :--- | " + " | ".join("---:" for _ in t2_cols) + " |")

    tex_lines.append("% Table II: Multi-Domain Instance Segmentation BD-BR (%)")
    tex_lines.append(r"\begin{table*}[t]")
    tex_lines.append(r"\centering")
    tex_lines.append(
        r"\caption{MPEG-VCM standard-compliant baselines vs. T-SCOPE v4 on pixel-level instance "
        r"segmentation (KITTI-MOTS 90c, DAVIS-2017 49c, MOTS20-11 28c; libx265 LDP, GOP=32, BD-BR \%).}"
    )
    tex_lines.append(r"\label{tab:mpeg_vcm_v4_instseg}")
    tex_lines.append(r"\resizebox{\textwidth}{!}{%")
    tex_lines.append(rf"\begin{{tabular}}{{l{'r' * len(t2_cols)}}}")
    tex_lines.append(r"\hline")
    tex_lines.append("Method & " + " & ".join(_tex_escape(c[0]) for c in t2_cols) + r" \\")
    tex_lines.append(r"\hline")

    for label, m_key, src in row_specs:
        m_cells = [label]
        t_cells = [_tex_escape(label)]
        for _, ds_k, met_k, ci_k in t2_cols:
            ent = _get_entry(ds_k, m_key, src)
            if ci_k:
                m_cells.append(_fmt_bdbr_with_ci(ent, met_k, ci_k, latex=False))
                t_cells.append(_fmt_bdbr_with_ci(ent, met_k, ci_k, latex=True))
            else:
                m_cells.append(_fmt_bdbr(ent.get(met_k), latex=False))
                t_cells.append(_fmt_bdbr(ent.get(met_k), latex=True))
        md_lines.append("| " + " | ".join(m_cells) + " |")
        tex_lines.append(" & ".join(t_cells) + r" \\")

    tex_lines.append(r"\hline")
    tex_lines.append(r"\end{tabular}}")
    tex_lines.append(r"\end{table*}")
    tex_lines.append("")

    # Table III: Anchor Parity Audit vs outputs_v4_multidomain/eval_reports/
    md_lines.append("\n## Table III: Anchor Parity Verification vs. `outputs_v4_multidomain/eval_reports/`\n")
    md_lines.append("| Dataset | Clips (Eval / Ref) | Checked | Passed | Max bpp Diff | Max Metric Diff (pp) |")
    md_lines.append("| :--- | :---: | :---: | :---: | ---: | ---: |")
    parity_summary: Dict[str, Any] = {}
    for ds_key in ALL_V4_DATASETS:
        rep = reports_by_ds.get(ds_key)
        if not rep:
            continue
        par = rep.get("anchor_parity", {})
        parity_summary[ds_key] = par
        max_d = par.get("max_diffs", {})
        bpp_diff = max((max_d[k] for k in ("total_bpp", "p_frame_bpp") if k in max_d), default=None)
        met_diff = max(
            (v for k, v in max_d.items() if k not in ("total_bpp", "p_frame_bpp")), default=None
        )
        clips_str = f"{par.get('eval_num_clips', rep.get('num_clips', '?'))} / {par.get('ref_num_clips', '?')}"
        md_lines.append(
            f"| `{ds_key}` | {clips_str} | {par.get('checked', False)} | {par.get('passed', False)} | "
            f"{f'{bpp_diff:.6f}' if bpp_diff is not None else '--'} | "
            f"{f'{met_diff:.3f}' if met_diff is not None else '--'} |"
        )

    summary_payload: Dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "suite": "mpeg_vcm_v4",
        "codec": codec_name,
        "completed_datasets": sorted(reports_by_ds.keys()),
        "num_completed_datasets": len(reports_by_ds),
        "anchor_parity": parity_summary,
        "reports": all_json_reports,
    }

    _atomic_write_json(out_dir / "mpeg_vcm_v4_summary.json", summary_payload)
    _atomic_write_text(out_dir / "MPEG_VCM_V4_BENCHMARK_REPORT.md", "\n".join(md_lines) + "\n")
    _atomic_write_text(out_dir / "table_mpeg_vcm_v4.tex", "\n".join(tex_lines) + "\n")
    print(
        f"[Aggregate] Updated mpeg_vcm_v4_summary.json, MPEG_VCM_V4_BENCHMARK_REPORT.md & "
        f"table_mpeg_vcm_v4.tex ({len(reports_by_ds)}/{len(ALL_V4_DATASETS)} datasets).",
        flush=True,
    )
    return summary_payload


# ======================================================================================
# 7. CLI Entrypoint & Orchestration
# ======================================================================================


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="P0 MPEG-VCM Standard-Compliant Baselines on T-SCOPE v4 Multi-Domain Suite"
    )
    p.add_argument(
        "--datasets",
        nargs="+",
        default=list(ALL_V4_DATASETS),
        choices=list(ALL_V4_DATASETS),
        help="Benchmarks to evaluate (default: all 8 T-SCOPE v4 benchmarks).",
    )
    p.add_argument(
        "--codecs",
        nargs="+",
        default=["x265_ldp"],
        choices=list(CODEC_SPECS.keys()),
    )
    p.add_argument(
        "--methods",
        nargs="+",
        default=list(CORE_METHODS),
        choices=list(SUPPORTED_METHODS),
        help="MPEG-VCM baseline methods to run (anchor_x265 is always included).",
    )
    p.add_argument(
        "--include_blur_ema",
        action="store_true",
        default=False,
        help="Also include the optional deterministic_blur_ema heuristic baseline.",
    )
    p.add_argument("--mot17_root", type=str, default="")
    p.add_argument("--mot20_root", type=str, default="")
    p.add_argument("--visdrone_root", type=str, default="")
    p.add_argument("--kitti_root", type=str, default="")
    p.add_argument("--ua_detrac_root", type=str, default="")
    p.add_argument("--davis_root", type=str, default="")
    p.add_argument("--mots_gt_root", type=str, default="")
    p.add_argument("--auto_discover_kaggle", action="store_true", default=True)
    p.add_argument("--no_auto_discover_kaggle", dest="auto_discover_kaggle", action="store_false")
    p.add_argument(
        "--search_roots",
        nargs="+",
        default=["/kaggle/input"],
        help="Additional root directories scanned during auto-discovery.",
    )
    p.add_argument("--auto_download_davis", action="store_true", default=False)
    p.add_argument("--davis_download_dir", type=str, default="/tmp/davis_2017")
    p.add_argument("--include_yolov8s", action="store_true", default=True)
    p.add_argument("--no_yolov8s", dest="include_yolov8s", action="store_false")
    p.add_argument("--skip_mot", action="store_true", default=False)
    p.add_argument("--crfs", nargs="+", type=int, default=list(CRFS))
    p.add_argument("--gop_len", type=int, default=EVAL_GOP_LEN)
    p.add_argument("--img_h", type=int, default=IMG_H)
    p.add_argument("--img_w", type=int, default=IMG_W)
    p.add_argument(
        "--max_clips",
        type=int,
        default=0,
        help="Global clip cap override (0 uses exact v4 per-dataset clip counts: 51/30/40/20/40/90/49/28).",
    )
    p.add_argument("--bootstrap_resamples", type=int, default=10000)
    p.add_argument("--roi_bg_dqp", type=float, default=DEFAULT_ROI_BG_DQP)
    p.add_argument("--roi_context_pad", type=int, default=DEFAULT_ROI_CONTEXT_PAD)
    p.add_argument("--roi_score_thresh", type=float, default=DEFAULT_ROI_SCORE_THRESH)
    p.add_argument("--resampling_scales_json", type=str, default="")
    p.add_argument(
        "--ref_reports_dir",
        type=str,
        default=str(ROOT_DIR / "outputs_v4_multidomain" / "eval_reports"),
        help="Directory containing T-SCOPE v4 reference reports for anchor parity & comparison tables.",
    )
    p.add_argument("--out_dir", type=str, default=str(ROOT_DIR / "outputs_mpeg_vcm_v4"))
    p.add_argument("--resume", action="store_true", default=True)
    p.add_argument("--no_resume", dest="resume", action="store_false")
    p.add_argument("--aggregate_only", action="store_true", default=False)
    return p.parse_args(argv)


def _resolve_methods(args: argparse.Namespace) -> List[str]:
    methods = list(dict.fromkeys(args.methods))
    if "anchor_x265" not in methods:
        methods.insert(0, "anchor_x265")
    if args.include_blur_ema and "deterministic_blur_ema" not in methods:
        methods.append("deterministic_blur_ema")
    return methods


def _parse_scale_by_qp(raw_json: str) -> Optional[Dict[int, float]]:
    if not raw_json or not raw_json.strip():
        return None
    parsed = json.loads(raw_json)
    return {int(k): float(v) for k, v in parsed.items()}


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ref_dir = Path(args.ref_reports_dir) if args.ref_reports_dir and Path(args.ref_reports_dir).is_dir() else None

    if args.aggregate_only:
        for cname in args.codecs:
            aggregate_mpeg_vcm_reports(out_dir, ref_reports_dir=ref_dir, codec_name=cname)
        return

    methods = _resolve_methods(args)
    scale_by_qp = _parse_scale_by_qp(args.resampling_scales_json)
    explicit_roots = {
        "mot17": args.mot17_root,
        "mot20": args.mot20_root,
        "visdrone": args.visdrone_root,
        "kitti": args.kitti_root,
        "ua_detrac": args.ua_detrac_root,
        "davis": args.davis_root,
    }
    roots = (
        discover_v4_datasets(explicit_roots=explicit_roots, search_roots=args.search_roots)
        if args.auto_discover_kaggle
        else {k: v for k, v in explicit_roots.items() if v and Path(v).exists()}
    )

    if "davis" in args.datasets and "davis" not in roots and args.auto_download_davis:
        dl_davis = ensure_davis_2017(Path(args.davis_download_dir))
        if dl_davis:
            roots["davis"] = dl_davis

    print(
        f"[MPEG-VCM v4] Methods={methods} | Datasets={args.datasets} | Codecs={args.codecs} | "
        f"CRFs={args.crfs} | GOP={args.gop_len} | Res={args.img_w}x{args.img_h}",
        flush=True,
    )
    print(f"[MPEG-VCM v4] Resolved dataset roots: {json.dumps(roots, indent=2)}", flush=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    img_hw = (int(args.img_h), int(args.img_w))
    codec = HybridX265STE(
        preset="medium", gop_len=int(args.gop_len), bframes=0, use_real_x265_in_forward=False
    ).to(device)

    need_det = any(d in DET_MOT_DATASET_SPECS for d in args.datasets)
    need_seg = any(d in INSTSEG_DATASET_SPECS for d in args.datasets)
    need_roi_frcnn = "detector_roi_codec_addroi" in methods

    fpn_teacher: Optional[FrozenFPNDetectorTeacher] = None
    if need_det or need_roi_frcnn:
        fpn_teacher = FrozenFPNDetectorTeacher(
            pretrained=True, use_yolov8s=bool(args.include_yolov8s and need_det)
        ).to(device)
        if not fpn_teacher.use_torchvision or fpn_teacher.detector is None:
            raise RuntimeError("Pretrained Faster R-CNN ResNet50-FPN v2 is required for MPEG-VCM v4 evaluation.")

    seg_eval: Optional[InstanceSegEvaluator] = None

    def _get_seg_eval() -> InstanceSegEvaluator:
        nonlocal seg_eval
        if seg_eval is None:
            seg_eval = InstanceSegEvaluator(device, img_hw=img_hw, include_yolo=bool(args.include_yolov8s))
        return seg_eval

    for cname in args.codecs:
        if cname == "vp9" and not has_ffmpeg_encoder("libvpx-vp9"):
            print("[Codec] Skipping vp9 (libvpx-vp9 unavailable in ffmpeg).", flush=True)
            continue
        if cname == "svtav1" and not has_ffmpeg_encoder("libsvtav1"):
            print("[Codec] Skipping svtav1 (libsvtav1 unavailable in ffmpeg).", flush=True)
            continue

        for ds_key in args.datasets:
            ckpt_path = dataset_checkpoint_path(out_dir, ds_key, cname)
            if args.resume and is_dataset_checkpoint_complete(ckpt_path, methods, args.crfs):
                print(f"[Resume] Skipping completed checkpoint: {ckpt_path.name}", flush=True)
                continue

            if ds_key in DET_MOT_DATASET_SPECS:
                spec = DET_MOT_DATASET_SPECS[ds_key]
                droot = roots.get(spec["root_key"], "")
                if not droot or not Path(droot).exists():
                    print(f"[Skip] {ds_key}: root '{spec['root_key']}' not found/mounted.", flush=True)
                    continue
                eff_max = int(args.max_clips) if int(args.max_clips) > 0 else int(spec["default_max_clips"])
                ds_obj = RealVCMVideoDataset(
                    data_root=droot,
                    shard_id=0,
                    num_shards=1,
                    clip_len=int(args.gop_len),
                    stride=int(args.gop_len),
                    img_size=img_hw,
                    is_train=False,
                    enforce_disjoint_split=True,
                    split=spec["split"],
                    dataset_filter=spec["filter"],
                    truncate_boxes=True,
                )
                assert fpn_teacher is not None
                rep = evaluate_det_and_mot_mpeg_vcm(
                    dataset_name=ds_key,
                    dataset=ds_obj,
                    allowed_coco=spec["allowed_coco"],
                    methods=methods,
                    codec_name=cname,
                    codec=codec,
                    fpn_teacher=fpn_teacher,
                    device=device,
                    crfs=args.crfs,
                    gop_len=int(args.gop_len),
                    run_mot=not args.skip_mot,
                    max_clips=eff_max,
                    bootstrap_resamples=int(args.bootstrap_resamples),
                    roi_bg_dqp=float(args.roi_bg_dqp),
                    roi_context_pad=int(args.roi_context_pad),
                    roi_score_thresh=float(args.roi_score_thresh),
                    scale_by_qp=scale_by_qp,
                    ref_reports_dir=ref_dir,
                )
                _atomic_write_json(ckpt_path, rep)
                print(
                    f"[Checkpoint] Saved {ckpt_path.name} (clips={rep.get('num_clips')}, "
                    f"parity={rep.get('anchor_parity', {}).get('passed')})",
                    flush=True,
                )
                aggregate_mpeg_vcm_reports(out_dir, ref_reports_dir=ref_dir, codec_name=cname)

            elif ds_key == "davis":
                droot = roots.get("davis", "")
                if not droot or not Path(droot).exists():
                    print("[Skip] davis: DAVIS-2017 root not found/mounted.", flush=True)
                    continue
                eff_max = (
                    int(args.max_clips)
                    if int(args.max_clips) > 0
                    else int(INSTSEG_DATASET_SPECS["davis"]["default_max_clips"])
                )
                rep = evaluate_davis_mpeg_vcm(
                    davis_root=droot,
                    methods=methods,
                    seg_eval=_get_seg_eval(),
                    roi_detector=fpn_teacher.detector if fpn_teacher is not None else None,
                    codec_name=cname,
                    codec=codec,
                    device=device,
                    img_hw=img_hw,
                    crfs=args.crfs,
                    gop_len=int(args.gop_len),
                    max_clips=eff_max,
                    bootstrap_resamples=int(args.bootstrap_resamples),
                    roi_bg_dqp=float(args.roi_bg_dqp),
                    roi_context_pad=int(args.roi_context_pad),
                    roi_score_thresh=float(args.roi_score_thresh),
                    scale_by_qp=scale_by_qp,
                    ref_reports_dir=ref_dir,
                )
                _atomic_write_json(ckpt_path, rep)
                print(
                    f"[Checkpoint] Saved {ckpt_path.name} (clips={rep.get('num_clips')}, "
                    f"parity={rep.get('anchor_parity', {}).get('passed')})",
                    flush=True,
                )
                aggregate_mpeg_vcm_reports(out_dir, ref_reports_dir=ref_dir, codec_name=cname)

            elif ds_key in ("kitti_mots", "mots20_11"):
                spec = INSTSEG_DATASET_SPECS[ds_key]
                droot = roots.get(spec["root_key"], "")
                if not droot or not Path(droot).exists():
                    print(f"[Skip] {ds_key}: root '{spec['root_key']}' not found/mounted.", flush=True)
                    continue
                eff_max = int(args.max_clips) if int(args.max_clips) > 0 else int(spec["default_max_clips"])
                rep = evaluate_mots_mpeg_vcm(
                    dataset_key=ds_key,
                    data_root=droot,
                    mots_gt_dir=args.mots_gt_root,
                    out_dir=out_dir,
                    methods=methods,
                    seg_eval=_get_seg_eval(),
                    roi_detector=fpn_teacher.detector if fpn_teacher is not None else None,
                    codec_name=cname,
                    codec=codec,
                    device=device,
                    img_hw=img_hw,
                    crfs=args.crfs,
                    gop_len=int(args.gop_len),
                    max_clips=eff_max,
                    bootstrap_resamples=int(args.bootstrap_resamples),
                    roi_bg_dqp=float(args.roi_bg_dqp),
                    roi_context_pad=int(args.roi_context_pad),
                    roi_score_thresh=float(args.roi_score_thresh),
                    scale_by_qp=scale_by_qp,
                    ref_reports_dir=ref_dir,
                )
                _atomic_write_json(ckpt_path, rep)
                print(
                    f"[Checkpoint] Saved {ckpt_path.name} (clips={rep.get('num_clips')}, "
                    f"parity={rep.get('anchor_parity', {}).get('passed')})",
                    flush=True,
                )
                aggregate_mpeg_vcm_reports(out_dir, ref_reports_dir=ref_dir, codec_name=cname)

        # Final aggregation pass for this codec
        aggregate_mpeg_vcm_reports(out_dir, ref_reports_dir=ref_dir, codec_name=cname)


if __name__ == "__main__":
    main()
