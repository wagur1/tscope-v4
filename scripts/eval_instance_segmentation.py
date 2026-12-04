#!/usr/bin/env python3
"""
Zero-Shot Multi-Task Instance Segmentation Evaluation for T-SCOPE v3
(Mask R-CNN ResNet50-FPN v2 + YOLOv8s-seg) on Pixel-Annotated Video Benchmarks:
  1. MOTS20-11 (MOT17-11, 28 complete 32-frame GOPs = 896 frames, pedestrian pixel RLE masks)
  2. KITTI-MOTS Validation (official CVPR 2019 val sequences, up to 30 complete 32-frame GOPs,
     multi-class car + pedestrian pixel RLE masks)

Evaluates published `release_ckpts/` soups (`tscope_full`, `tscope_iwa_gop_qp_reuse`,
`tscope_spatial_only`) against `anchor_x265` and `official_miccunifi_scope` under T-SCOPE v3's
exact schema_version=3 contract (640x384 16:9, yuv420p, GOP=32, CRFs=[27,32,37,42], PCHIP BDBR
+ paired clip-block bootstrap 95% CIs, Mean Matched Mask IoU, and 2px Contour Boundary IoU).
"""
import argparse
import hashlib
import io
import json
import math
import re
import sys
import time
import urllib.request
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from models.temporal_scope import TemporalSCOPE
from scripts.eval_sota_and_tracking import (
    _load_soup_or_fresh,
    apply_official_scope_clip,
    try_setup_official_scope,
)
from scripts.experiment_protocol import CRFS, EVAL_GOP_LEN, IMG_H, IMG_W, SCHEMA_VERSION
from scripts.kaggle_shard_runner import (
    _call_evaluate_real_codec,
    _construct_real_dataset,
    _safe_find_mounted_dataset,
)
from scripts.merge_shards import (
    _compute_bdbr_samples,
    _summarize_bootstrap_samples,
    bjontegaard_delta_rate,
)
from video_codecs.hybrid_x265_ste import HybridX265STE


MOTS20_GT_URL = "https://www.vision.rwth-aachen.de/media/resource_files/instances_txt_motschallenge.zip"
KITTI_MOTS_GT_URL = "https://www.vision.rwth-aachen.de/media/resource_files/instances_txt.zip"
KITTI_MOTS_VAL_SEQS = ("0002", "0006", "0007", "0008", "0010", "0013", "0014", "0016", "0018")
MOTS_CLASS_NAMES: Dict[int, str] = {1: "car", 2: "pedestrian"}
COCO_TO_MOTS_CLASS: Dict[int, int] = {3: 1, 1: 2}
YOLO_TO_MOTS_CLASS: Dict[int, int] = {2: 1, 0: 2}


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


def _decode_coco_rle_pure_py(counts_str: str, height: int, width: int) -> np.ndarray:
    """
    Pure-Python fallback decoder for COCO compressed LEB128/varint RLE strings (column-major
    Fortran layout matching `pycocotools.mask.decode`). Used only when `pycocotools` is absent.
    """
    s = counts_str.encode("ascii") if isinstance(counts_str, str) else counts_str
    n = len(s)
    cnts: List[int] = []
    i = 0
    while i < n:
        x = 0
        k = 0
        more = 1
        while more:
            c = s[i] - 48
            x |= (c & 0x1F) << (5 * k)
            more = c & 0x20
            i += 1
            k += 1
            if not more and (c & 0x10):
                x |= -1 << (5 * k)
        if len(cnts) > 2:
            x += cnts[-2]
        cnts.append(int(x))

    total_pixels = int(height) * int(width)
    flat = np.zeros(total_pixels, dtype=np.uint8)
    pos = 0
    val = 0
    for c in cnts:
        if c < 0:
            raise ValueError(f"Negative decoded RLE run length: {c}")
        end = min(total_pixels, pos + c)
        if val == 1 and end > pos:
            flat[pos:end] = 1
        pos = end
        val ^= 1
        if pos >= total_pixels:
            break
    return flat.reshape((int(height), int(width)), order="F").astype(bool)


def decode_mots_rle_to_mask(
    rle_str: str,
    orig_h: int,
    orig_w: int,
    target_h: int,
    target_w: int,
    min_pixels: int = 4,
) -> Optional[np.ndarray]:
    """
    Decodes a MOTS COCO-RLE string into a `(target_h, target_w)` boolean mask using nearest
    resampling, returning `None` if fewer than `min_pixels` foreground pixels survive.
    """
    try:
        from pycocotools import mask as coco_mask  # type: ignore

        rle_obj = {"size": [int(orig_h), int(orig_w)], "counts": rle_str.encode("ascii")}
        raw_mask = coco_mask.decode(rle_obj).astype(bool)
    except Exception:
        raw_mask = _decode_coco_rle_pure_py(rle_str, int(orig_h), int(orig_w))

    if (orig_h, orig_w) != (target_h, target_w):
        t_mask = torch.from_numpy(raw_mask.astype(np.float32))[None, None]
        resized = F.interpolate(t_mask, size=(int(target_h), int(target_w)), mode="nearest")
        out_mask = (resized[0, 0].numpy() > 0.5)
    else:
        out_mask = raw_mask

    if int(out_mask.sum()) < int(min_pixels):
        return None
    return out_mask


def parse_mots_txt_file(
    txt_path: Path,
    allowed_classes: Sequence[int],
) -> Dict[int, Dict[str, Any]]:
    """
    Parses a single MOTS `<seq>.txt` file (`time_frame track_id class_id img_h img_w rle_str`)
    into `{frame_idx: {"instances": [(cls_id, track_id, h, w, rle_str), ...], "ignores": [(h, w, rle_str), ...]}}`.
    """
    allowed_set = set(int(c) for c in allowed_classes)
    per_frame: Dict[int, Dict[str, Any]] = {}
    with open(txt_path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split(maxsplit=5)
            if len(parts) < 6:
                continue
            frame_idx = int(parts[0])
            track_id = int(parts[1])
            cls_id = int(parts[2])
            h = int(parts[3])
            w = int(parts[4])
            rle_str = parts[5].strip()
            slot = per_frame.setdefault(frame_idx, {"instances": [], "ignores": []})
            if cls_id == 10:
                slot["ignores"].append((h, w, rle_str))
            elif cls_id in allowed_set:
                slot["instances"].append((cls_id, track_id, h, w, rle_str))
    return per_frame


def download_and_parse_mots_gt(
    dataset_name: str,
    gt_cache_dir: Path,
    mots_gt_dir: str = "",
) -> Dict[str, Dict[int, Dict[str, Any]]]:
    """
    Loads (and if needed downloads) official MOTS pixel RLE annotations for `mots20_11` or `kitti_mots`.
    Returns `{seq_key_4digit: {frame_idx: {"instances": [...], "ignores": [...]}}}`.
    """
    if dataset_name == "mots20_11":
        url = MOTS20_GT_URL
        sub_dir = gt_cache_dir / "mots20_11"
        allowed_classes = [2]
        target_seqs = {"0011"}
    elif dataset_name == "kitti_mots":
        url = KITTI_MOTS_GT_URL
        sub_dir = gt_cache_dir / "kitti_mots"
        allowed_classes = [1, 2]
        target_seqs = set(KITTI_MOTS_VAL_SEQS)
    else:
        raise ValueError(f"Unsupported dataset_name={dataset_name!r}")

    search_dir = Path(mots_gt_dir) if mots_gt_dir else sub_dir
    txt_files = sorted(search_dir.rglob("*.txt")) if search_dir.exists() else []
    if not txt_files:
        sub_dir.mkdir(parents=True, exist_ok=True)
        print(f"[MOTS GT] Downloading {url} -> {sub_dir}...", flush=True)
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=120) as resp:
            zip_bytes = resp.read()
        with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
            for member in zf.namelist():
                if member.endswith(".txt"):
                    out_p = sub_dir / Path(member).name
                    out_p.write_bytes(zf.read(member))
        txt_files = sorted(sub_dir.glob("*.txt"))
        if not txt_files:
            raise RuntimeError(f"No MOTS .txt files extracted from {url}")

    parsed: Dict[str, Dict[int, Dict[str, Any]]] = {}
    for txt_p in txt_files:
        seq_key = re.sub(r"\D", "", txt_p.stem).zfill(4)
        if seq_key in target_seqs:
            parsed[seq_key] = parse_mots_txt_file(txt_p, allowed_classes=allowed_classes)
    if not parsed:
        raise RuntimeError(f"No matching MOTS sequence GT files found under {search_dir} for {sorted(target_seqs)}")
    return parsed


def _masks_to_boundary_ring(masks: torch.Tensor, kernel_size: int = 5) -> torch.Tensor:
    """
    Computes an inner morphological boundary contour mask (`mask ^ erode(mask)`) for `[N, H, W]`
    float/bool masks using `max_pool2d` negation. Default `kernel_size=5` gives a 2-pixel contour.
    """
    if masks.numel() == 0:
        return masks.float()
    pad = kernel_size // 2
    m_f = masks.float().unsqueeze(1)
    eroded = -F.max_pool2d(-m_f, kernel_size=kernel_size, stride=1, padding=pad)
    return torch.clamp(m_f[:, 0] - eroded[:, 0], 0.0, 1.0)


def compute_frame_mask_iou_and_boundary(
    pred_masks: np.ndarray,
    pred_scores: np.ndarray,
    gt_masks: np.ndarray,
    ignore_union: Optional[np.ndarray],
    device: torch.device,
    boundary_kernel: int = 5,
) -> Dict[str, Any]:
    """
    Vectorized exact mask IoU `[P, G]`, ignore IOA `[P]`, and 2px boundary IoU on `IoU >= 0.50`
    greedy matches for a single frame and category.
    """
    n_pred = int(pred_masks.shape[0]) if pred_masks.ndim == 3 else 0
    n_gt = int(gt_masks.shape[0]) if gt_masks.ndim == 3 else 0

    if n_pred == 0:
        return {
            "n_gt": n_gt,
            "scores": np.zeros((0,), dtype=np.float32),
            "gt_iou_mat": np.zeros((0, n_gt), dtype=np.float32),
            "ig_ioa": np.zeros((0,), dtype=np.float32),
            "matched_iou_sum": 0.0,
            "matched_biou_sum": 0.0,
            "matched_count": 0,
        }

    p_t = torch.from_numpy(pred_masks.astype(np.float32)).to(device)
    p_flat = p_t.view(n_pred, -1)
    p_area = p_flat.sum(dim=1).clamp_min(1.0)

    if ignore_union is not None and bool(ignore_union.any()):
        ig_t = torch.from_numpy(ignore_union.astype(np.float32)).to(device).view(-1)
        ig_ioa_t = (p_flat @ ig_t) / p_area
        ig_ioa = ig_ioa_t.detach().cpu().numpy().astype(np.float32)
    else:
        ig_ioa = np.zeros((n_pred,), dtype=np.float32)

    if n_gt == 0:
        return {
            "n_gt": 0,
            "scores": np.asarray(pred_scores, dtype=np.float32).reshape(n_pred),
            "gt_iou_mat": np.zeros((n_pred, 0), dtype=np.float32),
            "ig_ioa": ig_ioa,
            "matched_iou_sum": 0.0,
            "matched_biou_sum": 0.0,
            "matched_count": 0,
        }

    g_t = torch.from_numpy(gt_masks.astype(np.float32)).to(device)
    g_flat = g_t.view(n_gt, -1)
    g_area = g_flat.sum(dim=1).clamp_min(1.0)

    inter = p_flat @ g_flat.t()
    union = (p_area[:, None] + g_area[None, :] - inter).clamp_min(1.0)
    iou_mat_t = inter / union
    iou_mat = iou_mat_t.detach().cpu().numpy().astype(np.float32)

    # Boundary IoU on inner 2-px contours
    pb_flat = _masks_to_boundary_ring(p_t, kernel_size=boundary_kernel).view(n_pred, -1)
    gb_flat = _masks_to_boundary_ring(g_t, kernel_size=boundary_kernel).view(n_gt, -1)
    pb_area = pb_flat.sum(dim=1).clamp_min(1.0)
    gb_area = gb_flat.sum(dim=1).clamp_min(1.0)
    b_inter = pb_flat @ gb_flat.t()
    b_union = (pb_area[:, None] + gb_area[None, :] - b_inter).clamp_min(1.0)
    biou_mat = (b_inter / b_union).detach().cpu().numpy().astype(np.float32)

    # Greedy matching at IoU >= 0.50 (excluding ignore-covered predictions)
    scores_np = np.asarray(pred_scores, dtype=np.float32).reshape(n_pred)
    order = np.argsort(-scores_np, kind="mergesort")
    gt_taken = np.zeros((n_gt,), dtype=bool)
    m_iou_sum = 0.0
    m_biou_sum = 0.0
    m_cnt = 0
    for pi in order:
        if float(ig_ioa[pi]) >= 0.50 and float(iou_mat[pi].max(initial=0.0)) < 0.50:
            continue
        row = np.where(gt_taken, -1.0, iou_mat[pi])
        best_g = int(np.argmax(row))
        best_iou = float(row[best_g])
        if best_iou >= 0.50:
            gt_taken[best_g] = True
            m_iou_sum += best_iou
            m_biou_sum += float(biou_mat[pi, best_g])
            m_cnt += 1

    return {
        "n_gt": n_gt,
        "scores": scores_np,
        "gt_iou_mat": iou_mat,
        "ig_ioa": ig_ioa,
        "matched_iou_sum": m_iou_sum,
        "matched_biou_sum": m_biou_sum,
        "matched_count": m_cnt,
    }


def _score_mask_ap_at_threshold(
    frame_caches: Sequence[Dict[str, Any]],
    iou_thresh: float,
) -> float:
    """
    Exact 101-point COCO AP computation from compact per-frame IoU & ignore-IOA caches,
    matching `FrozenFPNDetectorTeacher._score_dataset_ap_at_threshold`.
    """
    total_gt = sum(int(fc["n_gt"]) for fc in frame_caches)
    if total_gt == 0:
        return float("nan")

    pairs: List[Tuple[float, int, int]] = []
    for f_idx, fc in enumerate(frame_caches):
        scores = fc["scores"]
        for p_idx in range(len(scores)):
            pairs.append((float(scores[p_idx]), f_idx, p_idx))
    if not pairs:
        return 0.0

    pairs.sort(key=lambda item: -item[0])
    matched = [np.zeros((int(fc["n_gt"]),), dtype=bool) for fc in frame_caches]
    tp_list: List[float] = []
    fp_list: List[float] = []

    for _, f_idx, p_idx in pairs:
        fc = frame_caches[f_idx]
        n_g = int(fc["n_gt"])
        ig_val = float(fc["ig_ioa"][p_idx]) if len(fc["ig_ioa"]) > p_idx else 0.0
        if n_g > 0:
            row = np.where(matched[f_idx], -1.0, fc["gt_iou_mat"][p_idx])
            best_g = int(np.argmax(row))
            if float(row[best_g]) >= iou_thresh:
                matched[f_idx][best_g] = True
                tp_list.append(1.0)
                fp_list.append(0.0)
                continue
        if ig_val >= iou_thresh:
            continue
        tp_list.append(0.0)
        fp_list.append(1.0)

    if not tp_list:
        return 0.0

    tp_cum = np.cumsum(np.asarray(tp_list, dtype=np.float64))
    fp_cum = np.cumsum(np.asarray(fp_list, dtype=np.float64))
    recall = tp_cum / float(total_gt)
    precision = tp_cum / np.maximum(tp_cum + fp_cum, 1e-9)
    mpre = np.maximum.accumulate(precision[::-1])[::-1]
    recall_grid = np.linspace(0.0, 1.0, 101, dtype=np.float64)
    ap_vals = np.zeros_like(recall_grid)
    inds = np.searchsorted(recall, recall_grid, side="left")
    valid = inds < recall.shape[0]
    ap_vals[valid] = mpre[inds[valid]]
    return float(ap_vals.mean())


def score_mask_coco_metrics(frame_caches: Sequence[Dict[str, Any]]) -> Dict[str, float]:
    """Computes exact 101-point COCO Mask AP@50 and Mask AP@50:95 across cached frames."""
    iou_thresholds = [round(0.50 + 0.05 * i, 2) for i in range(10)]
    aps = [_score_mask_ap_at_threshold(frame_caches, thr) for thr in iou_thresholds]
    if any(math.isnan(v) for v in aps):
        return {"mask_ap50_pct": float("nan"), "mask_ap50_95_pct": float("nan")}
    return {
        "mask_ap50_pct": round(float(aps[0] * 100.0), 3),
        "mask_ap50_95_pct": round(float(sum(aps) / len(aps) * 100.0), 3),
    }


class _PreparedMaskBootstrapCurve:
    """
    Fast score-binned bootstrap helper for paired clip-block Mask AP@50 & Mask AP@50:95 CIs.
    Each clip stores exact per-threshold descending score-binned `(tp, fp)` histograms and `n_gt`,
    reducing 2,000-resample BDBR CIs over 10 COCO IoU thresholds to <0.2s vectorized matmuls.
    """

    def __init__(
        self,
        clips_by_qp: Dict[int, List[Dict[str, Any]]],
        crfs: Sequence[int],
        num_bins: int = 1000,
    ) -> None:
        self.crfs = [int(q) for q in crfs]
        self.num_bins = int(num_bins)
        self.iou_thresholds = [round(0.50 + 0.05 * i, 2) for i in range(10)]
        self.n_thr = len(self.iou_thresholds)
        n_q = len(self.crfs)
        n_clips = len(clips_by_qp[self.crfs[0]])

        self.tot_bits = np.zeros((n_q, n_clips), dtype=np.float64)
        self.tot_pix = np.zeros((n_q, n_clips), dtype=np.float64)
        self.p_bits = np.zeros((n_q, n_clips), dtype=np.float64)
        self.p_pix = np.zeros((n_q, n_clips), dtype=np.float64)
        self.clip_ngt = np.zeros((n_q, n_clips), dtype=np.float64)
        self.tp_bins = np.zeros((n_q, self.n_thr, n_clips, self.num_bins), dtype=np.float64)
        self.fp_bins = np.zeros((n_q, self.n_thr, n_clips, self.num_bins), dtype=np.float64)

        for qi, q in enumerate(self.crfs):
            for ci, clip in enumerate(clips_by_qp[q]):
                self.tot_bits[qi, ci] = float(clip["tot_bits"])
                self.tot_pix[qi, ci] = float(max(1, clip["tot_pix"]))
                self.p_bits[qi, ci] = float(clip["p_bits"])
                self.p_pix[qi, ci] = float(max(1, clip["p_pix"]))

                fcs = clip["frame_caches"]
                self.clip_ngt[qi, ci] = float(sum(int(fc["n_gt"]) for fc in fcs))
                # Pre-sort predictions inside this clip and determine exact per-frame matches at each thr
                clip_pairs: List[Tuple[float, int, int]] = []
                for f_idx, fc in enumerate(fcs):
                    sc = fc["scores"]
                    for p_idx in range(len(sc)):
                        clip_pairs.append((float(sc[p_idx]), f_idx, p_idx))
                if not clip_pairs:
                    continue
                clip_pairs.sort(key=lambda item: -item[0])

                for ti, thr in enumerate(self.iou_thresholds):
                    matched = [np.zeros((int(fc["n_gt"]),), dtype=bool) for fc in fcs]
                    for score_val, f_idx, p_idx in clip_pairs:
                        fc = fcs[f_idx]
                        n_g = int(fc["n_gt"])
                        ig_val = float(fc["ig_ioa"][p_idx]) if len(fc["ig_ioa"]) > p_idx else 0.0
                        # Bin descending: score 1.0 -> bin 0, score 0.0 -> bin num_bins-1
                        b_idx = min(self.num_bins - 1, max(0, int((1.0 - max(0.0, min(1.0, score_val))) * (self.num_bins - 1))))
                        if n_g > 0:
                            row = np.where(matched[f_idx], -1.0, fc["gt_iou_mat"][p_idx])
                            best_g = int(np.argmax(row))
                            if float(row[best_g]) >= thr:
                                matched[f_idx][best_g] = True
                                self.tp_bins[qi, ti, ci, b_idx] += 1.0
                                continue
                        if ig_val >= thr:
                            continue
                        self.fp_bins[qi, ti, ci, b_idx] += 1.0

    def evaluate_resampled_curves(self, boot_weights: np.ndarray) -> Dict[str, np.ndarray]:
        n_boot = boot_weights.shape[0]
        n_q = len(self.crfs)
        tot_bpp = np.zeros((n_boot, n_q), dtype=np.float64)
        p_bpp = np.zeros((n_boot, n_q), dtype=np.float64)
        ap50 = np.full((n_boot, n_q), np.nan, dtype=np.float64)
        ap50_95 = np.full((n_boot, n_q), np.nan, dtype=np.float64)
        recall_grid = np.linspace(0.0, 1.0, 101, dtype=np.float64)

        for qi in range(n_q):
            tot_bpp[:, qi] = (boot_weights @ self.tot_bits[qi]) / np.maximum(boot_weights @ self.tot_pix[qi], 1.0)
            p_bpp[:, qi] = (boot_weights @ self.p_bits[qi]) / np.maximum(boot_weights @ self.p_pix[qi], 1.0)
            gt_totals = boot_weights @ self.clip_ngt[qi]
            valid_gt = gt_totals > 0.0
            if not valid_gt.any():
                continue

            ap_by_thr = np.zeros((self.n_thr, n_boot), dtype=np.float64)
            for ti in range(self.n_thr):
                tp_b = boot_weights @ self.tp_bins[qi, ti]  # [N_boot, B]
                fp_b = boot_weights @ self.fp_bins[qi, ti]
                tp_cum = np.cumsum(tp_b, axis=1)
                fp_cum = np.cumsum(fp_b, axis=1)
                prec = tp_cum / np.maximum(tp_cum + fp_cum, 1e-9)
                mpre = np.maximum.accumulate(prec[:, ::-1], axis=1)[:, ::-1]
                rec = tp_cum / np.maximum(gt_totals[:, None], 1.0)
                for bi in range(n_boot):
                    if not valid_gt[bi]:
                        continue
                    inds = np.searchsorted(rec[bi], recall_grid, side="left")
                    v = inds < self.num_bins
                    vals = np.zeros(101, dtype=np.float64)
                    vals[v] = mpre[bi, inds[v]]
                    ap_by_thr[ti, bi] = float(vals.mean() * 100.0)

            ap50[:, qi] = np.where(valid_gt, ap_by_thr[0], np.nan)
            ap50_95[:, qi] = np.where(valid_gt, ap_by_thr.mean(axis=0), np.nan)

        return {"tot_bpp": tot_bpp, "p_bpp": p_bpp, "mask_ap50_pct": ap50, "mask_ap50_95_pct": ap50_95}


class InstanceSegEvaluator(nn.Module):
    """Runs frozen unseen pretrained `Mask R-CNN ResNet50-FPN v2` and `YOLOv8s-seg` predictors."""

    def __init__(self, device: torch.device, img_hw: Tuple[int, int], include_yolo: bool = True) -> None:
        super().__init__()
        self.device = device
        self.img_h, self.img_w = int(img_hw[0]), int(img_hw[1])
        from torchvision.models.detection import MaskRCNN_ResNet50_FPN_V2_Weights, maskrcnn_resnet50_fpn_v2

        print("[InstanceSeg] Loading frozen Mask R-CNN R50-FPN v2 & YOLOv8s-seg...", flush=True)
        self.maskrcnn = maskrcnn_resnet50_fpn_v2(weights=MaskRCNN_ResNet50_FPN_V2_Weights.DEFAULT).to(device).eval()
        for p in self.maskrcnn.parameters():
            p.requires_grad_(False)

        self._yolo_holder: List[Any] = []
        self.has_yolov8s_seg = False
        if include_yolo:
            try:
                from ultralytics import YOLO

                y_seg = YOLO("yolov8s-seg.pt")
                y_seg.model.to(device).eval()
                for p in y_seg.model.parameters():
                    p.requires_grad_(False)
                self._yolo_holder = [y_seg]
                self.has_yolov8s_seg = True
            except Exception as exc:
                print(f"[InstanceSeg] Warning: yolov8s-seg unavailable ({exc}); skipping yolov8s_seg.", flush=True)

    @torch.no_grad()
    def predict_clip(
        self,
        recon_video: torch.Tensor,
        allowed_mots_classes: Sequence[int],
        score_thresh: float = 0.05,
    ) -> Dict[str, List[Dict[int, Tuple[np.ndarray, np.ndarray]]]]:
        """
        Runs active segmentation models on `[1, T, 3, H, W]` decoded video.
        Returns `{model_name: [ {mots_cls_id: (masks_bool [P, H, W], scores_f32 [P])}, ... ]}` of length `T`.
        """
        flat = torch.clamp(recon_video[0], 0.0, 1.0)
        t_len, _, h, w = flat.shape
        allowed_set = set(int(c) for c in allowed_mots_classes)
        outputs: Dict[str, List[Dict[int, Tuple[np.ndarray, np.ndarray]]]] = {
            "maskrcnn_r50_fpn_v2": [{} for _ in range(t_len)]
        }

        # 1. Mask R-CNN R50-FPN v2
        for start in range(0, t_len, 4):
            preds = self.maskrcnn(list(flat[start : start + 4]))
            for off, d in enumerate(preds):
                fi = start + off
                labels = d["labels"].detach().cpu().numpy()
                scores = d["scores"].detach().cpu().numpy()
                masks_t = d["masks"].detach()  # [N, 1, H, W]
                for coco_cid, mots_cid in COCO_TO_MOTS_CLASS.items():
                    if mots_cid not in allowed_set:
                        continue
                    sel = (labels == coco_cid) & (scores >= score_thresh)
                    if not np.any(sel):
                        continue
                    idx_t = torch.from_numpy(np.where(sel)[0]).to(masks_t.device)
                    sub_m = (masks_t[idx_t, 0] >= 0.50).cpu().numpy().astype(bool)
                    outputs["maskrcnn_r50_fpn_v2"][fi][mots_cid] = (sub_m, scores[sel].astype(np.float32))

        # 2. YOLOv8s-seg
        if self.has_yolov8s_seg and self._yolo_holder:
            outputs["yolov8s_seg"] = [{} for _ in range(t_len)]
            y_seg = self._yolo_holder[0]
            yolo_classes = [y_c for y_c, m_c in YOLO_TO_MOTS_CLASS.items() if m_c in allowed_set]
            for start in range(0, t_len, 8):
                y_res = y_seg.predict(
                    source=flat[start : start + 8],
                    imgsz=max(h, w),
                    conf=score_thresh,
                    classes=yolo_classes,
                    retina_masks=True,
                    verbose=False,
                )
                for off, r in enumerate(y_res):
                    fi = start + off
                    if r.masks is None or r.boxes is None or len(r.boxes) == 0:
                        continue
                    y_cls = r.boxes.cls.detach().cpu().numpy().astype(np.int64)
                    y_conf = r.boxes.conf.detach().cpu().numpy().astype(np.float32)
                    m_data = r.masks.data.detach()  # [N, mH, mW]
                    if m_data.shape[-2:] != (h, w):
                        m_data = F.interpolate(m_data.unsqueeze(1), size=(h, w), mode="nearest")[:, 0]
                    for yc, mots_cid in YOLO_TO_MOTS_CLASS.items():
                        if mots_cid not in allowed_set:
                            continue
                        sel = y_cls == yc
                        if not np.any(sel):
                            continue
                        idx_t = torch.from_numpy(np.where(sel)[0]).to(m_data.device)
                        sub_m = (m_data[idx_t] >= 0.50).cpu().numpy().astype(bool)
                        outputs["yolov8s_seg"][fi][mots_cid] = (sub_m, y_conf[sel])

        return outputs


def _canonical_mots_seq_key(seq_name: str) -> str:
    """Normalizes `MOT17-11-FRCNN` -> `0011`, `KITTI-0002` -> `0002`, `0011` -> `0011`."""
    base = seq_name.split("-FRCNN")[0]
    tail = base.rsplit("-", 1)[-1] if "-" in base else base
    digits = re.sub(r"\D", "", tail)
    return digits.zfill(4)


def _select_benchmark_clips(
    dataset_name: str,
    data_root: str,
    mots_gt: Dict[str, Dict[int, Dict[str, Any]]],
    img_hw: Tuple[int, int],
    gop_len: int,
    max_clips: int,
) -> Tuple[Any, List[int]]:
    """Constructs dataset and selects exact non-overlapping GOP clip indices with MOTS GT alignment."""
    if dataset_name == "mots20_11":
        ds = _construct_real_dataset(
            data_root=data_root,
            shard_id=0,
            num_shards=1,
            clip_len=gop_len,
            stride=gop_len,
            img_hw=img_hw,
            is_train=False,
            enforce_disjoint_split=True,
            split="test",
        )
        selected = [i for i, meta in enumerate(ds.clips) if meta["seq_name"].split("-FRCNN")[0] == "MOT17-11"]
        if max_clips > 0:
            selected = selected[:max_clips]
    elif dataset_name == "kitti_mots":
        import inspect
        from vcm_datasets.vcm_video_datasets import RealVCMVideoDataset

        sig = inspect.signature(RealVCMVideoDataset.__init__)
        ds_kwargs: Dict[str, Any] = {
            "data_root": str(data_root),
            "shard_id": 0,
            "num_shards": 1,
            "clip_len": gop_len,
            "stride": gop_len,
            "img_size": img_hw if (img_hw[0] != img_hw[1] or "img_h" in sig.parameters) else img_hw[0],
            "is_train": False,
            "enforce_disjoint_split": False,
            "split": "test",
        }
        if "img_h" in sig.parameters and "img_w" in sig.parameters:
            ds_kwargs["img_h"], ds_kwargs["img_w"] = img_hw
        if "dataset_filter" in sig.parameters:
            ds_kwargs["dataset_filter"] = "kitti"
        ds = RealVCMVideoDataset(**ds_kwargs)
        val_set = set(KITTI_MOTS_VAL_SEQS)
        val_indices = [
            i for i, meta in enumerate(ds.clips) if _canonical_mots_seq_key(meta["seq_name"]) in val_set
        ]
        if max_clips > 0 and len(val_indices) > max_clips:
            picks = np.linspace(0, len(val_indices) - 1, num=max_clips, dtype=int)
            selected = [val_indices[int(p)] for p in picks]
        else:
            selected = val_indices
    else:
        raise ValueError(f"Unsupported dataset={dataset_name!r}")

    if not selected:
        raise RuntimeError(f"No matching clips found for dataset={dataset_name} under {data_root}")

    # GT alignment check
    total_frames = 0
    matched_frames = 0
    total_gt_instances = 0
    for ci in selected:
        meta = ds.clips[ci]
        seq_key = _canonical_mots_seq_key(meta["seq_name"])
        seq_gt = mots_gt.get(seq_key, {})
        for fpath in meta["frame_paths"]:
            total_frames += 1
            f_num = int(re.sub(r"\D", "", fpath.stem) or ("0" if dataset_name == "kitti_mots" else "1"))
            if f_num in seq_gt:
                matched_frames += 1
                total_gt_instances += len(seq_gt[f_num]["instances"])

    frac = matched_frames / max(1, total_frames)
    min_req = 0.90 if dataset_name == "mots20_11" else 0.45
    if total_gt_instances == 0 or frac < min_req:
        raise RuntimeError(
            f"MOTS GT alignment check failed for {dataset_name}: {matched_frames}/{total_frames} "
            f"({frac:.1%}) frames matched, instances={total_gt_instances}"
        )
    print(
        f"[InstanceSeg | {dataset_name}] Selected {len(selected)} clips ({total_frames} frames) | "
        f"GT frame coverage={matched_frames}/{total_frames} ({frac:.1%}), total GT masks={total_gt_instances}",
        flush=True,
    )
    return ds, selected


def _decode_clip_gt_masks(
    sample: Dict[str, Any],
    dataset_name: str,
    mots_gt: Dict[str, Dict[int, Dict[str, Any]]],
    allowed_classes: Sequence[int],
    img_hw: Tuple[int, int],
) -> List[Dict[str, Any]]:
    """Decodes all RLE GT & ignore masks for the `T` frames of one clip."""
    seq_key = _canonical_mots_seq_key(sample["seq_name"])
    seq_gt = mots_gt.get(seq_key, {})
    th, tw = int(img_hw[0]), int(img_hw[1])
    out_frames: List[Dict[str, Any]] = []

    for fid in sample["frame_ids"]:
        f_num = int(str(fid).split("/")[-1])
        rec = seq_gt.get(f_num, {"instances": [], "ignores": []})
        by_cls: Dict[int, List[np.ndarray]] = {int(c): [] for c in allowed_classes}
        for cls_id, _tid, oh, ow, rle_str in rec["instances"]:
            if cls_id in by_cls:
                m = decode_mots_rle_to_mask(rle_str, oh, ow, th, tw)
                if m is not None:
                    by_cls[cls_id].append(m)

        ig_union: Optional[np.ndarray] = None
        for oh, ow, rle_str in rec["ignores"]:
            m = decode_mots_rle_to_mask(rle_str, oh, ow, th, tw, min_pixels=1)
            if m is not None:
                ig_union = m if ig_union is None else (ig_union | m)

        cls_arrays: Dict[int, np.ndarray] = {}
        for cid, m_list in by_cls.items():
            cls_arrays[cid] = np.stack(m_list, axis=0) if m_list else np.zeros((0, th, tw), dtype=bool)
        out_frames.append({"gt_by_cls": cls_arrays, "ignore_union": ig_union})
    return out_frames


def summarize_instance_seg_results(
    clip_records: Dict[Tuple[str, int, str, int], List[Dict[str, Any]]],
    active_methods: Sequence[str],
    seg_models: Sequence[str],
    allowed_classes: Sequence[int],
    crfs: Sequence[int],
    bootstrap_resamples: int,
) -> Dict[str, Any]:
    """
    Aggregates per-CRF rate, exact COCO Mask AP@50 & AP@50:95, Mean Matched IoU & 2px Boundary IoU,
    per-class AP (for multi-class KITTI-MOTS), PCHIP BDBR, and paired clip-block bootstrap 95% CIs.
    """
    rng = np.random.default_rng(2026)
    first_key = (active_methods[0], int(crfs[0]), seg_models[0], int(allowed_classes[0]))
    num_clips = len(clip_records[first_key])
    boot_w = (
        rng.multinomial(num_clips, np.full(num_clips, 1.0 / float(num_clips)), size=bootstrap_resamples).astype(np.float64)
        if (bootstrap_resamples > 0 and num_clips >= 2)
        else None
    )

    out_by_model: Dict[str, Any] = {}
    for seg_m in seg_models:
        methods_out: Dict[str, Any] = {}
        anc_boot: Dict[int, Dict[str, np.ndarray]] = {}

        # Precompute bootstrap per-class curves for anchor first
        if boot_w is not None:
            for cid in allowed_classes:
                anc_boot[cid] = _PreparedMaskBootstrapCurve(
                    {int(q): clip_records[("anchor_x265", int(q), seg_m, cid)] for q in crfs}, crfs
                ).evaluate_resampled_curves(boot_w)

        for m_name in active_methods:
            pqp: Dict[str, Any] = {}
            cls_boot_curves: Dict[int, Dict[str, np.ndarray]] = {}
            if boot_w is not None:
                for cid in allowed_classes:
                    if m_name == "anchor_x265":
                        cls_boot_curves[cid] = anc_boot[cid]
                    else:
                        cls_boot_curves[cid] = _PreparedMaskBootstrapCurve(
                            {int(q): clip_records[(m_name, int(q), seg_m, cid)] for q in crfs}, crfs
                        ).evaluate_resampled_curves(boot_w)

            for q in crfs:
                q_int = int(q)
                # Rate comes from the clip records (identical across classes)
                rate_recs = clip_records[(m_name, q_int, seg_m, int(allowed_classes[0]))]
                tot_bits = sum(int(r["tot_bits"]) for r in rate_recs)
                tot_pix = sum(max(1, int(r["tot_pix"])) for r in rate_recs)
                p_bits = sum(int(r["p_bits"]) for r in rate_recs)
                p_pix = sum(max(1, int(r["p_pix"])) for r in rate_recs)

                ap50_per_cls: List[float] = []
                ap95_per_cls: List[float] = []
                per_class_q: Dict[str, Any] = {}
                miou_sum = 0.0
                biou_sum = 0.0
                m_cnt = 0

                for cid in allowed_classes:
                    recs = clip_records[(m_name, q_int, seg_m, int(cid))]
                    all_fcs = [fc for r in recs for fc in r["frame_caches"]]
                    coco_m = score_mask_coco_metrics(all_fcs)
                    c_iou = sum(float(r["matched_iou_sum"]) for r in recs)
                    c_biou = sum(float(r["matched_biou_sum"]) for r in recs)
                    c_cnt = sum(int(r["matched_count"]) for r in recs)
                    miou_sum += c_iou
                    biou_sum += c_biou
                    m_cnt += c_cnt
                    cname = MOTS_CLASS_NAMES.get(int(cid), str(cid))
                    per_class_q[cname] = {
                        "mask_ap50_pct": coco_m["mask_ap50_pct"],
                        "mask_ap50_95_pct": coco_m["mask_ap50_95_pct"],
                        "mean_mask_iou_pct": round(c_iou / max(1, c_cnt) * 100.0, 3) if c_cnt > 0 else None,
                        "mean_boundary_iou_pct": round(c_biou / max(1, c_cnt) * 100.0, 3) if c_cnt > 0 else None,
                        "matched_instances": int(c_cnt),
                    }
                    if math.isfinite(coco_m["mask_ap50_pct"]):
                        ap50_per_cls.append(coco_m["mask_ap50_pct"])
                    if math.isfinite(coco_m["mask_ap50_95_pct"]):
                        ap95_per_cls.append(coco_m["mask_ap50_95_pct"])

                pqp[str(q_int)] = {
                    "total_bpp": round(tot_bits / max(1, tot_pix), 5),
                    "p_frame_bpp": round(p_bits / max(1, p_pix), 5),
                    "mask_ap50_pct": round(float(np.mean(ap50_per_cls)), 3) if ap50_per_cls else float("nan"),
                    "mask_ap50_95_pct": round(float(np.mean(ap95_per_cls)), 3) if ap95_per_cls else float("nan"),
                    "mean_mask_iou_pct": round(miou_sum / max(1, m_cnt) * 100.0, 3) if m_cnt > 0 else None,
                    "mean_boundary_iou_pct": round(biou_sum / max(1, m_cnt) * 100.0, 3) if m_cnt > 0 else None,
                    "matched_instances": int(m_cnt),
                    "per_class": per_class_q,
                }

            anc_q = methods_out["anchor_x265"]["per_qp"] if m_name != "anchor_x265" else pqp
            q_keys = [str(int(q)) for q in crfs]
            r_anc_tot = [anc_q[k]["total_bpp"] for k in q_keys]
            r_anc_p = [anc_q[k]["p_frame_bpp"] for k in q_keys]
            a_anc_50 = [anc_q[k]["mask_ap50_pct"] for k in q_keys]
            a_anc_95 = [anc_q[k]["mask_ap50_95_pct"] for k in q_keys]
            r_tot = [pqp[k]["total_bpp"] for k in q_keys]
            r_p = [pqp[k]["p_frame_bpp"] for k in q_keys]
            a_50 = [pqp[k]["mask_ap50_pct"] for k in q_keys]
            a_95 = [pqp[k]["mask_ap50_95_pct"] for k in q_keys]

            entry: Dict[str, Any] = {
                "per_qp": pqp,
                "bdbr_tot_mask_ap50_pct": 0.0 if m_name == "anchor_x265" else _safe_bdbr(r_anc_tot, a_anc_50, r_tot, a_50),
                "bdbr_p_mask_ap50_pct": 0.0 if m_name == "anchor_x265" else _safe_bdbr(r_anc_p, a_anc_50, r_p, a_50),
                "bdbr_tot_mask_ap50_95_pct": 0.0 if m_name == "anchor_x265" else _safe_bdbr(r_anc_tot, a_anc_95, r_tot, a_95),
                "bdbr_p_mask_ap50_95_pct": 0.0 if m_name == "anchor_x265" else _safe_bdbr(r_anc_p, a_anc_95, r_p, a_95),
            }

            if len(allowed_classes) > 1:
                per_cls_bdbr: Dict[str, Any] = {}
                for cid in allowed_classes:
                    cname = MOTS_CLASS_NAMES.get(int(cid), str(cid))
                    ca_50 = [anc_q[k]["per_class"][cname]["mask_ap50_pct"] for k in q_keys]
                    cm_50 = [pqp[k]["per_class"][cname]["mask_ap50_pct"] for k in q_keys]
                    ca_95 = [anc_q[k]["per_class"][cname]["mask_ap50_95_pct"] for k in q_keys]
                    cm_95 = [pqp[k]["per_class"][cname]["mask_ap50_95_pct"] for k in q_keys]
                    per_cls_bdbr[cname] = {
                        "bdbr_tot_mask_ap50_pct": 0.0 if m_name == "anchor_x265" else _safe_bdbr(r_anc_tot, ca_50, r_tot, cm_50),
                        "bdbr_tot_mask_ap50_95_pct": 0.0 if m_name == "anchor_x265" else _safe_bdbr(r_anc_tot, ca_95, r_tot, cm_95),
                    }
                entry["per_class_bdbr"] = per_cls_bdbr

            if boot_w is not None and m_name != "anchor_x265":
                cid0 = int(allowed_classes[0])
                anc_tot_r = anc_boot[cid0]["tot_bpp"]
                anc_p_r = anc_boot[cid0]["p_bpp"]
                tst_tot_r = cls_boot_curves[cid0]["tot_bpp"]
                tst_p_r = cls_boot_curves[cid0]["p_bpp"]
                anc_mean_50 = np.nanmean(np.stack([anc_boot[c]["mask_ap50_pct"] for c in allowed_classes], axis=0), axis=0)
                tst_mean_50 = np.nanmean(np.stack([cls_boot_curves[c]["mask_ap50_pct"] for c in allowed_classes], axis=0), axis=0)
                anc_mean_95 = np.nanmean(np.stack([anc_boot[c]["mask_ap50_95_pct"] for c in allowed_classes], axis=0), axis=0)
                tst_mean_95 = np.nanmean(np.stack([cls_boot_curves[c]["mask_ap50_95_pct"] for c in allowed_classes], axis=0), axis=0)

                s50_tot = _summarize_bootstrap_samples(_compute_bdbr_samples(anc_tot_r, anc_mean_50, tst_tot_r, tst_mean_50))
                s50_p = _summarize_bootstrap_samples(_compute_bdbr_samples(anc_p_r, anc_mean_50, tst_p_r, tst_mean_50))
                s95_tot = _summarize_bootstrap_samples(_compute_bdbr_samples(anc_tot_r, anc_mean_95, tst_tot_r, tst_mean_95))
                if s50_tot:
                    entry["bdbr_tot_mask_ap50_ci95"] = s50_tot["ci95"]
                if s50_p:
                    entry["bdbr_p_mask_ap50_ci95"] = s50_p["ci95"]
                if s95_tot:
                    entry["bdbr_tot_mask_ap50_95_ci95"] = s95_tot["ci95"]

            methods_out[m_name] = entry
        out_by_model[seg_m] = methods_out

    return {"num_clips": num_clips, "models": out_by_model}


@torch.no_grad()
def run_eval_instance_segmentation(args: argparse.Namespace, device: torch.device) -> Dict[str, Any]:
    """Runs end-to-end zero-shot instance segmentation evaluation on `mots20_11` or `kitti_mots`."""
    img_hw = (args.img_h, args.img_w)
    allowed_classes = [2] if args.dataset == "mots20_11" else [1, 2]
    mots_gt = download_and_parse_mots_gt(args.dataset, Path(args.gt_cache_dir), mots_gt_dir=args.mots_gt_dir)
    ds, clip_indices = _select_benchmark_clips(
        args.dataset, args.data_root, mots_gt, img_hw=img_hw, gop_len=args.gop_len, max_clips=args.max_clips
    )

    soup_dir = Path(args.soup_dir)
    models_dict: Dict[str, TemporalSCOPE] = {}
    soup_hashes: Dict[str, str] = {}
    for var, max_dqp in [("spatial_only_scope", 0.0), ("iwa_gop_qp_reuse", 7.14), ("full_tscope", 7.14)]:
        mdl, h_hex = _load_soup_or_fresh(soup_dir, var, max_dqp=max_dqp, device=device)
        models_dict[var] = mdl
        if h_hex:
            soup_hashes[var] = h_hex

    scope_bundle = (
        {"available": False, "reason": "skipped via --no_official_scope"}
        if args.no_official_scope
        else try_setup_official_scope(scope_ckpt="", scope_repo_dir="/tmp/SCOPE", auto_download=True, device=device)
    )
    active_methods = ["anchor_x265", "tscope_spatial_only", "tscope_iwa_gop_qp_reuse", "tscope_full"]
    if scope_bundle.get("available"):
        active_methods.insert(1, "official_miccunifi_scope")

    seg_eval = InstanceSegEvaluator(device=device, img_hw=img_hw, include_yolo=not args.no_yolo)
    seg_models = ["maskrcnn_r50_fpn_v2"] + (["yolov8s_seg"] if seg_eval.has_yolov8s_seg else [])
    codec = HybridX265STE(use_real_x265_in_forward=True, preset="medium").to(device)
    fam0 = torch.tensor([0], device=device, dtype=torch.long)

    clip_records: Dict[Tuple[str, int, str, int], List[Dict[str, Any]]] = {
        (m, int(q), sm, int(c)): []
        for m in active_methods
        for q in CRFS
        for sm in seg_models
        for c in allowed_classes
    }

    t0 = time.perf_counter()
    for pos, clip_idx in enumerate(clip_indices, start=1):
        sample = ds[clip_idx]
        video = sample["video"].unsqueeze(0).to(device)
        gt_frames = _decode_clip_gt_masks(sample, args.dataset, mots_gt, allowed_classes, img_hw=img_hw)
        b, t_len, _, h, w = video.shape
        area = h * w

        for qp in CRFS:
            q_int = int(qp)
            sev = torch.tensor([(q_int - 22.0) / 25.0], device=device, dtype=torch.float32)

            p_sp = models_dict["spatial_only_scope"](video, fam0, sev, reuse_iframe_qp=False, disable_temporal=True)
            p_iwa = models_dict["iwa_gop_qp_reuse"](video, fam0, sev, reuse_iframe_qp=True, disable_temporal=False)
            p_full = models_dict["full_tscope"](video, fam0, sev, reuse_iframe_qp=False, disable_temporal=False)

            method_inputs: List[Tuple[str, torch.Tensor, Optional[torch.Tensor]]] = [
                ("anchor_x265", video, None),
                ("tscope_spatial_only", p_sp["i_edit"], None),
                ("tscope_iwa_gop_qp_reuse", p_iwa["i_edit"], p_iwa["ctu_qp_offsets"]),
                ("tscope_full", p_full["i_edit"], p_full["ctu_qp_offsets"]),
            ]
            if scope_bundle.get("available"):
                off_edit = apply_official_scope_clip(video, q_int, scope_bundle, chunk_size=8)
                method_inputs.insert(1, ("official_miccunifi_scope", off_edit, None))

            for m_name, vid_in, dqp_in in method_inputs:
                enc = _call_evaluate_real_codec(codec, vid_in, q_int, dqp_in, family_id=0, gop_len=args.gop_len, bframes=0)
                preds_by_model = seg_eval.predict_clip(enc["video_recon"], allowed_classes)

                tot_bits = sum(int(s) * 8 for s in enc["packet_sizes"])
                tot_pix = len(enc["packet_sizes"]) * area
                p_bits = sum(int(s) * 8 for s, ft in zip(enc["packet_sizes"], enc["frame_types"]) if ft != "I")
                p_pix = sum(1 for ft in enc["frame_types"] if ft != "I") * area

                for sm in seg_models:
                    sm_preds = preds_by_model[sm]
                    for cid in allowed_classes:
                        f_caches: List[Dict[str, Any]] = []
                        c_iou_sum = 0.0
                        c_biou_sum = 0.0
                        c_cnt = 0
                        for fi in range(t_len):
                            gt_arr = gt_frames[fi]["gt_by_cls"][cid]
                            ig_u = gt_frames[fi]["ignore_union"]
                            p_arr, p_sc = sm_preds[fi].get(
                                cid, (np.zeros((0, h, w), dtype=bool), np.zeros((0,), dtype=np.float32))
                            )
                            st = compute_frame_mask_iou_and_boundary(p_arr, p_sc, gt_arr, ig_u, device=device)
                            c_iou_sum += float(st["matched_iou_sum"])
                            c_biou_sum += float(st["matched_biou_sum"])
                            c_cnt += int(st["matched_count"])
                            f_caches.append(
                                {
                                    "n_gt": st["n_gt"],
                                    "scores": st["scores"],
                                    "gt_iou_mat": st["gt_iou_mat"],
                                    "ig_ioa": st["ig_ioa"],
                                }
                            )
                        clip_records[(m_name, q_int, sm, int(cid))].append(
                            {
                                "frame_caches": f_caches,
                                "matched_iou_sum": c_iou_sum,
                                "matched_biou_sum": c_biou_sum,
                                "matched_count": c_cnt,
                                "tot_bits": tot_bits,
                                "tot_pix": tot_pix,
                                "p_bits": p_bits,
                                "p_pix": p_pix,
                            }
                        )
                del enc, preds_by_model

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        if pos % 5 == 0 or pos == len(clip_indices):
            print(
                f"[InstanceSeg | {args.dataset}] Clip {pos}/{len(clip_indices)} ({time.perf_counter() - t0:.1f}s)",
                flush=True,
            )

    summary = summarize_instance_seg_results(
        clip_records=clip_records,
        active_methods=active_methods,
        seg_models=seg_models,
        allowed_classes=allowed_classes,
        crfs=CRFS,
        bootstrap_resamples=args.bootstrap_resamples,
    )
    report = {
        "schema_version": SCHEMA_VERSION,
        "dataset": args.dataset,
        "provenance": {
            "img_h": args.img_h,
            "img_w": args.img_w,
            "gop_len": args.gop_len,
            "bframes": 0,
            "crfs": list(CRFS),
            "num_clips": len(clip_indices),
            "num_frames": len(clip_indices) * args.gop_len,
            "allowed_classes": {str(c): MOTS_CLASS_NAMES[c] for c in allowed_classes},
            "soup_sha256": soup_hashes,
            "official_scope_status": {k: v for k, v in scope_bundle.items() if k != "model"},
            "seg_models": seg_models,
            "bootstrap_resamples": args.bootstrap_resamples,
            "zero_shot_note": "Pretrained T-SCOPE Faster-RCNN-trained soups evaluated strictly zero-shot without segmentation retraining.",
        },
        "results": summary,
    }

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"instseg_{args.dataset}_report.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[InstanceSeg | {args.dataset}] Saved report -> {out_path}", flush=True)
    return report


def _fmt_pct(val: Optional[float], signed: bool = True) -> str:
    if val is None or not math.isfinite(float(val)):
        return "--"
    return f"{val:+.2f}%" if signed else f"{val:.2f}%"


def _fmt_ci(ci: Optional[Sequence[float]]) -> str:
    if not ci or len(ci) != 2:
        return ""
    return f"`[{ci[0]:+.1f}, {ci[1]:+.1f}]`"


def run_summarize(args: argparse.Namespace) -> Dict[str, Any]:
    """Combines MOTS20-11 and KITTI-MOTS reports into summary JSON, Vietnamese Markdown report, and LaTeX table."""
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    mots20_p = Path(args.mots20_json) if args.mots20_json else out_dir / "instseg_mots20_11_report.json"
    kitti_p = Path(args.kitti_mots_json) if args.kitti_mots_json else out_dir / "instseg_kitti_mots_report.json"
    if not mots20_p.is_file() or not kitti_p.is_file():
        raise FileNotFoundError(f"Missing instance segmentation reports: {mots20_p}, {kitti_p}")

    mots20_rep = json.loads(mots20_p.read_text(encoding="utf-8"))
    kitti_rep = json.loads(kitti_p.read_text(encoding="utf-8"))

    # Anchor parity check on MOT17-11 (`mots20_11`) against `comparison_summary.json`
    parity_info: Dict[str, Any] = {"checked": False, "passed": True, "max_total_bpp_diff": 0.0}
    comp_p = Path(args.compare_json) if args.compare_json else (ROOT_DIR / "outputs_how2compress_vs_tscope" / "comparison_summary.json")
    if comp_p.is_file():
        comp = json.loads(comp_p.read_text(encoding="utf-8"))
        mot11_ref = comp.get("adapted_per_sequence", {}).get("MOT17-11", {}).get("anchor_x265", {}).get("per_qp", {})
        if mot11_ref:
            m20_models = mots20_rep["results"]["models"]
            first_sm = next(iter(m20_models))
            m20_anc = m20_models[first_sm]["anchor_x265"]["per_qp"]
            diffs = [
                abs(float(m20_anc[str(q)]["total_bpp"]) - float(mot11_ref[str(q)]["total_bpp"]))
                for q in CRFS
                if str(q) in m20_anc and str(q) in mot11_ref
            ]
            max_diff = max(diffs) if diffs else 0.0
            parity_info = {
                "checked": True,
                "passed": bool(diffs and max_diff <= 0.002),
                "max_total_bpp_diff": round(float(max_diff), 6),
            }

    pretty_names = [
        ("anchor_x265", "Direct libx265 Anchor", "Standard HEVC 4:2:0"),
        ("official_miccunifi_scope", "Official SCOPE (arXiv '26)", "Image Pre-Editor"),
        ("tscope_spatial_only", "T-SCOPE Spatial-Only", "Framewise Ablation"),
        ("tscope_iwa_gop_qp_reuse", "T-SCOPE IWA-Bypass (Ours)", "Keyframe + P-Bypass (113 FPS)"),
        ("tscope_full", "T-SCOPE Full (Ours)", "MC + GRU + QG P-Carry"),
    ]

    summary = {
        "schema_version": SCHEMA_VERSION,
        "anchor_parity_check_mot17_11": parity_info,
        "mots20_11": mots20_rep,
        "kitti_mots": kitti_rep,
    }
    (out_dir / "instance_segmentation_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Build Markdown report
    md_lines = [
        "# T-SCOPE v3 — Báo cáo Đánh giá Zero-Shot Instance Segmentation (Đa nhiệm Detection + Tracking + Segmentation)",
        "",
        f"- **Anchor Parity (`MOT17-11` / `MOTS20-11` vs. `comparison_summary.json`):** `{parity_info}`",
        "- **Điều kiện đánh giá:** `libx265`, `640×384`, `yuv420p`, `GOP=32`, `CRF ∈ {27, 32, 37, 42}`. Checkpoint `release_ckpts/` **không train lại**, đánh giá zero-shot trên **Mask R-CNN R50-FPN v2** và **YOLOv8s-seg**.",
        "",
    ]

    tex_rows: List[str] = []
    for ds_label, rep in [("MOTS20-11 (Pedestrian, 896f)", mots20_rep), ("KITTI-MOTS (Car + Pedestrian)", kitti_rep)]:
        md_lines.append(f"## {ds_label}")
        models_map = rep["results"]["models"]
        for sm_key, sm_title in [("maskrcnn_r50_fpn_v2", "Mask R-CNN R50-FPN v2"), ("yolov8s_seg", "YOLOv8s-seg")]:
            if sm_key not in models_map:
                continue
            sm_res = models_map[sm_key]
            md_lines.extend([
                f"### Backbone: `{sm_title}`",
                "",
                "| Method | Tot BDBR Mask AP@50 (95% CI) | P-BDBR Mask AP@50 | Tot BDBR Mask AP@50:95 | CRF32 Mask AP@50 | CRF32 Mask IoU | CRF32 Boundary IoU (2px) |",
                "| :--- | :--- | :--- | :--- | :--- | :--- | :--- |",
            ])
            for m_key, m_label, _ in pretty_names:
                if m_key not in sm_res:
                    continue
                row = sm_res[m_key]
                q32 = row["per_qp"]["32"]
                ci_str = _fmt_ci(row.get("bdbr_tot_mask_ap50_ci95"))
                b50 = f"{_fmt_pct(row['bdbr_tot_mask_ap50_pct'])} {ci_str}".strip()
                md_lines.append(
                    f"| **{m_label}** | {b50} | {_fmt_pct(row['bdbr_p_mask_ap50_pct'])} | "
                    f"{_fmt_pct(row['bdbr_tot_mask_ap50_95_pct'])} | {q32['mask_ap50_pct']:.2f}% | "
                    f"{_fmt_pct(q32.get('mean_mask_iou_pct'), signed=False)} | {_fmt_pct(q32.get('mean_boundary_iou_pct'), signed=False)} |"
                )
            md_lines.append("")

    # Build combined IEEEtran LaTeX table (Mask R-CNN + YOLOv8s-seg across MOTS20-11 and KITTI-MOTS)
    m20_m = mots20_rep["results"]["models"]
    km_m = kitti_rep["results"]["models"]
    for m_key, m_label, m_para in pretty_names:
        if m_key not in m20_m.get("maskrcnn_r50_fpn_v2", {}):
            continue
        def _get(d: Dict[str, Any], sm: str, field: str) -> Optional[float]:
            return d.get(sm, {}).get(m_key, {}).get(field)

        def _get_q32(d: Dict[str, Any], sm: str, field: str) -> Optional[float]:
            return d.get(sm, {}).get(m_key, {}).get("per_qp", {}).get("32", {}).get(field)

        tex_rows.append(
            f"{m_label} & {m_para} & "
            f"{_fmt_pct(_get(m20_m, 'maskrcnn_r50_fpn_v2', 'bdbr_tot_mask_ap50_pct'))} & "
            f"{_fmt_pct(_get(m20_m, 'maskrcnn_r50_fpn_v2', 'bdbr_tot_mask_ap50_95_pct'))} & "
            f"{_fmt_pct(_get(m20_m, 'yolov8s_seg', 'bdbr_tot_mask_ap50_pct'))} & "
            f"{_fmt_pct(_get_q32(m20_m, 'maskrcnn_r50_fpn_v2', 'mean_boundary_iou_pct'), signed=False)} & "
            f"{_fmt_pct(_get(km_m, 'maskrcnn_r50_fpn_v2', 'bdbr_tot_mask_ap50_pct'))} & "
            f"{_fmt_pct(_get(km_m, 'maskrcnn_r50_fpn_v2', 'bdbr_tot_mask_ap50_95_pct'))} & "
            f"{_fmt_pct(_get(km_m, 'yolov8s_seg', 'bdbr_tot_mask_ap50_pct'))} \\\\"
        )

    tex_lines = [
        "% Auto-generated by scripts/eval_instance_segmentation.py",
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Zero-Shot Multi-Task Instance Segmentation Transfer on \texttt{MOTS20-11} and \texttt{KITTI-MOTS} Validation ($640\times 384$, \texttt{libx265} $\mathrm{GOP}=32$, $\mathrm{CRF}\in\{27,32,37,42\}$). No Segmentation Labels Seen During Training.}",
        r"\label{tab:instance_segmentation}",
        r"\resizebox{\textwidth}{!}{%",
        r"\footnotesize",
        r"\begin{tabular}{llcccc ccc}",
        r"\toprule",
        r"\textbf{Method} & \textbf{Paradigm} & \textbf{MOTS20 Mask50} & \textbf{MOTS20 Mask50:95} & \textbf{MOTS20 YOLO-Seg50} & \textbf{MOTS20 BIoU@32} & \textbf{KITTI Mask50} & \textbf{KITTI Mask50:95} & \textbf{KITTI YOLO-Seg50} \\",
        r"\midrule",
        *tex_rows,
        r"\bottomrule",
        r"\end{tabular}%",
        r"}",
        r"\end{table*}",
    ]
    (out_dir / "INSTANCE_SEGMENTATION_REPORT.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    (out_dir / "table_instance_segmentation.tex").write_text("\n".join(tex_lines) + "\n", encoding="utf-8")
    print(f"[Summarize] Generated instance_segmentation_summary.json, INSTANCE_SEGMENTATION_REPORT.md, table_instance_segmentation.tex in {out_dir}", flush=True)
    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Zero-Shot Instance Segmentation Benchmark for T-SCOPE v3")
    parser.add_argument("--mode", type=str, required=True, choices=["eval", "summarize"])
    parser.add_argument("--dataset", type=str, default="mots20_11", choices=["mots20_11", "kitti_mots"])
    parser.add_argument("--data_root", type=str, default="auto")
    parser.add_argument("--mots_gt_dir", type=str, default="")
    parser.add_argument("--gt_cache_dir", type=str, default="/tmp/mots_gt")
    parser.add_argument("--soup_dir", type=str, default=str(ROOT_DIR / "release_ckpts"))
    parser.add_argument("--output_dir", type=str, default="./outputs_instance_segmentation")
    parser.add_argument("--img_h", type=int, default=IMG_H)
    parser.add_argument("--img_w", type=int, default=IMG_W)
    parser.add_argument("--gop_len", type=int, default=EVAL_GOP_LEN)
    parser.add_argument("--max_clips", type=int, default=30)
    parser.add_argument("--bootstrap_resamples", type=int, default=2000)
    parser.add_argument("--no_yolo", action="store_true", default=False)
    parser.add_argument("--no_official_scope", action="store_true", default=False)
    parser.add_argument("--mots20_json", type=str, default="")
    parser.add_argument("--kitti_mots_json", type=str, default="")
    parser.add_argument("--compare_json", type=str, default="")
    return parser


def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()
    if args.mode == "summarize":
        run_summarize(args)
        return

    data_root = (args.data_root or "").strip()
    if data_root.lower() in ("", "auto", "none"):
        ds_hint = "mot17" if args.dataset == "mots20_11" else "kitti"
        mounted = _safe_find_mounted_dataset(ds_hint)
        if mounted is None:
            raise FileNotFoundError(f"Could not auto-detect dataset {ds_hint!r} under /kaggle/input")
        data_root = str(mounted)
    args.data_root = data_root

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    run_eval_instance_segmentation(args, device)


if __name__ == "__main__":
    main()
