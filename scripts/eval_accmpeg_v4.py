#!/usr/bin/env python3
"""
Faithful Multi-Domain AccMPEG (Du et al., MLSys 2022) Training & Evaluation Suite (`eval_accmpeg_v4.py`).

Implements end-to-end training and multi-domain evaluation of `KuntaiDu/AccMPEG` under the exact
`tscope-v4` contract (`640x384`, `yuv420p`, `GOP=32`, `CRF in {27, 32, 37, 42}`, `aq-mode=2`):
  1. Training (`--mode train` or `--mode train_and_eval`):
     - Disjoint 4-domain balanced training corpus (`MOT17-02/04/05/10`, `KITTI` train 12 seqs,
       `VisDrone2019-VID` train, optional `DAVIS-2017` train) and disjoint validation split
       (`MOT17-09`, `VisDrone` val, optional `DAVIS` val).
     - Single frozen `Faster R-CNN ResNet50-FPN v2` teacher (`use_yolov8s=False` strictly enforced)
       for genuine `16x16` macroblock `AccGrad` label generation (`paper_loss_grad` MLSys '22 Eq. 1
       or `score_grad` upstream `train_cityscape.py`), keeping `YOLOv8s` 100% unseen zero-shot.
     - Trains faithful `AccModel` (`MobileNetV2-SSD-Lite` 3700-ch pyramid + 3-layer binary head)
       with upstream weighted Cross-Entropy (`[1.0, 2.0]`) or multi-threshold CE.
  2. Multi-Domain Evaluation (`--mode eval` or `--mode train_and_eval`):
     - Evaluates on `MOT17` (51c), `MOT20` (30c), `VisDrone` (40c), `KITTI-val` (20c)
       (plus optional `UA-DETRAC` 40c) on `libx265` LDP (`x265_ldp`) and optional `libx264` LDP (`x264_ldp`).
     - Bridges AccMPEG's binary 2-level `16x16` macroblock `qp_matrix` cleanly onto `HybridX265STE`
       `ffmpeg addroi` (`nonneg`: `ΔQP_fg=0.0, ΔQP_bg=+7.14`; optional `bidir10`: `ΔQP_fg=-2.86, ΔQP_bg=+7.14`
       preserving upstream's 10-QP `hq=30 / lq=40` spread).
     - Computes monotonic `PCHIP BD-BR` + 10,000-resample paired clip-block bootstrap 95% CIs across
       `Faster R-CNN v2` (`FR50`, `FR50:95`), zero-shot `YOLOv8s` (`YO50`, `YO50:95`), and
       `ByteTrack` (`MOTA`, `IDF1`, `HOTA`), plus `anchor_x265` parity check against
       `outputs_v4_multidomain/eval_reports/` and complexity/FPS profiling.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from models.accmpeg_model import (
    ACCMPEG_DEFAULT_BOUND,
    ACCMPEG_DEFAULT_CONV_SIZE,
    ACCMPEG_DEFAULT_HIGH_QP,
    ACCMPEG_DEFAULT_LOW_QP,
    ACCMPEG_DEFAULT_SMOOTH_FRAMES,
    ACCMPEG_TILE_SIZE,
    ACCMPEG_UPSTREAM_CKPT_REL,
    ACCMPEG_UPSTREAM_REPO_URL,
    ACCMPEG_UPSTREAM_SSD_WEIGHT_REL,
    HYBRID_ADDROI_MAX_DQP,
    AccModel,
    accmpeg_mask_to_qp_offsets,
    compute_accgrad_labels,
    compute_accmpeg_loss,
)
from models.frozen_detector_fpn import FrozenFPNDetectorTeacher
from scripts.eval_sota_and_tracking import (
    ByteTrackerKalman,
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
from video_codecs.hybrid_x265_ste import HybridX265STE


CODEC_SPECS: Dict[str, Dict[str, Any]] = {
    "x265_ldp": {"family_id": 0, "bframes": 0, "label": "HEVC (libx265 LDP)"},
    "x264_ldp": {"family_id": 1, "bframes": 0, "label": "H.264 (libx264 LDP)"},
}

# Exact clip budgets matching `outputs_v4_multidomain/eval_reports/eval_*_x265_ldp.json`
DATASET_SPECS: Dict[str, Dict[str, Any]] = {
    "mot17": {"filter": "mot17", "split": "test", "allowed_coco": [1], "default_max_clips": 0},
    "mot20": {"filter": "mot20", "split": "test", "allowed_coco": [1], "default_max_clips": 30},
    "visdrone": {"filter": "visdrone", "split": "val", "allowed_coco": [1, 2, 3, 4, 6, 8], "default_max_clips": 40},
    "kitti_val": {"filter": "kitti", "split": "val", "allowed_coco": [1, 2, 3, 7, 8], "default_max_clips": 20},
    "ua_detrac": {"filter": "ua_detrac", "split": "test", "allowed_coco": [3, 6, 8], "default_max_clips": 40},
}


# ======================================================================================
# 1. Dataset Auto-Discovery (Local + Kaggle `/kaggle/input` & `/kaggle/input/datasets/`)
# ======================================================================================


def discover_v4_dataset_roots(
    search_root: Optional[Path] = None,
    explicit: Optional[Dict[str, str]] = None,
) -> Dict[str, Optional[Path]]:
    """
    Auto-discovers mounted `tscope-v4` datasets recursively under `search_root` (default `/kaggle/input`),
    supporting both legacy `/kaggle/input/<slug>` and newer `/kaggle/input/datasets/<owner>/<slug>` layouts.
    Explicit non-empty CLI paths always take precedence.
    """
    roots: Dict[str, Optional[Path]] = {
        "mot17": None,
        "mot20": None,
        "kitti": None,
        "visdrone": None,
        "davis": None,
        "ua_detrac": None,
    }
    if explicit:
        for k, v in explicit.items():
            if k in roots and v and Path(v).exists():
                roots[k] = Path(v)

    base = Path(search_root) if search_root is not None else Path("/kaggle/input")
    if not base.exists():
        return roots

    if roots["mot17"] is None or roots["mot20"] is None:
        for gt_file in sorted(base.rglob("gt.txt")):
            seq_dir = gt_file.parent.parent
            if not (seq_dir / "img1").is_dir():
                continue
            name_up = seq_dir.name.upper()
            if name_up.startswith("MOT17-") and roots["mot17"] is None:
                roots["mot17"] = seq_dir.parent
            elif name_up.startswith("MOT20-") and roots["mot20"] is None:
                roots["mot20"] = seq_dir.parent

    if roots["kitti"] is None:
        for lbl_dir in sorted(base.rglob("label_02")):
            if lbl_dir.is_dir() and (lbl_dir.parent / "image_02").is_dir():
                roots["kitti"] = lbl_dir.parent
                break

    if roots["visdrone"] is None:
        for seqs_dir in sorted(base.rglob("sequences")):
            if seqs_dir.is_dir() and (seqs_dir.parent / "annotations").is_dir():
                cand = seqs_dir.parent
                parent_cand = cand.parent
                if parent_cand != Path("/kaggle/input") and any(
                    (parent_cand / p / "sequences").is_dir()
                    for p in ("VisDrone2019-VID-train", "VisDrone2019-VID-val", "train", "val")
                ):
                    cand = parent_cand
                elif parent_cand != Path("/kaggle/input") and sum(
                    1 for p in parent_cand.iterdir() if p.is_dir() and (p / "sequences").is_dir()
                ) >= 2:
                    cand = parent_cand
                roots["visdrone"] = cand
                break

    if roots["davis"] is None:
        for jpeg_dir in sorted(base.rglob("JPEGImages")):
            if jpeg_dir.is_dir() and (jpeg_dir.parent / "Annotations").is_dir():
                roots["davis"] = jpeg_dir.parent
                break

    if roots["ua_detrac"] is None:
        for xml_p in sorted(base.rglob("MVI_*.xml")):
            if xml_p.is_file():
                roots["ua_detrac"] = xml_p.parent.parent
                break

    return roots


def ensure_upstream_accmpeg_repo(repo_dir: Path, auto_clone: bool = False) -> Dict[str, Any]:
    """Optionally clones `KuntaiDu/AccMPEG` (MLSys branch) to access official pretrained weights."""
    repo = Path(repo_dir)
    ssd_w = repo / ACCMPEG_UPSTREAM_SSD_WEIGHT_REL
    best_w = repo / ACCMPEG_UPSTREAM_CKPT_REL
    if not ssd_w.is_file() and auto_clone:
        repo.parent.mkdir(parents=True, exist_ok=True)
        res = subprocess.run(
            ["git", "clone", "--depth", "1", ACCMPEG_UPSTREAM_REPO_URL, str(repo)],
            capture_output=True,
            text=True,
            check=False,
        )
        if res.returncode != 0:
            print(f"[AccMPEG] Warning: upstream clone failed ({res.stderr.strip()[:200]})", flush=True)
    commit = None
    if (repo / ".git").exists():
        r = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True, text=True, check=False)
        if r.returncode == 0:
            commit = r.stdout.strip()
    return {
        "repo_dir": str(repo),
        "commit": commit,
        "ssd_weights": str(ssd_w) if ssd_w.is_file() else "",
        "upstream_ckpt": str(best_w) if best_w.is_file() else "",
    }


# ======================================================================================
# 2. Safe BD-BR & 10,000-Resample Paired Clip-Block Bootstrap (Single + Multi-Class)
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


def _filter_clip_records_by_class(
    recs_by_qp: Dict[int, List[Dict[str, Any]]],
    class_id: int,
) -> Dict[int, List[Dict[str, Any]]]:
    """Filters multi-class clip records down to a single COCO class ID for `_PreparedClipBootstrapCurve`."""
    out: Dict[int, List[Dict[str, Any]]] = {}
    for q, recs in recs_by_qp.items():
        q_list: List[Dict[str, Any]] = []
        for r in recs:
            rd = r["raw_detections"]
            gt_b_out, pb_out, ps_out = [], [], []
            yb_out, ys_out = [], []
            has_y = "yolo_pred_boxes" in rd
            for fi in range(len(rd["gt_boxes"])):
                gb = rd["gt_boxes"][fi]
                gc = rd["gt_classes"][fi]
                gt_b_out.append([b for b, c in zip(gb, gc) if int(c) == class_id])

                pb = rd["pred_boxes"][fi]
                ps = rd["pred_scores"][fi]
                pc = rd["pred_classes"][fi]
                keep_p = [i for i, c in enumerate(pc) if int(c) == class_id]
                pb_out.append([pb[i] for i in keep_p])
                ps_out.append([ps[i] for i in keep_p])

                if has_y:
                    yb = rd["yolo_pred_boxes"][fi]
                    ys = rd["yolo_pred_scores"][fi]
                    yc = rd["yolo_pred_classes"][fi]
                    keep_y = [i for i, c in enumerate(yc) if int(c) == class_id]
                    yb_out.append([yb[i] for i in keep_y])
                    ys_out.append([ys[i] for i in keep_y])

            rd_cls: Dict[str, Any] = {
                "gt_boxes": gt_b_out,
                "ignore_boxes": rd["ignore_boxes"],
                "pred_boxes": pb_out,
                "pred_scores": ps_out,
            }
            if has_y:
                rd_cls["yolo_pred_boxes"] = yb_out
                rd_cls["yolo_pred_scores"] = ys_out
            q_list.append(
                {
                    "frame_ids": r["frame_ids"],
                    "height": r["height"],
                    "width": r["width"],
                    "packet_sizes": r["packet_sizes"],
                    "frame_types": r["frame_types"],
                    "raw_detections": rd_cls,
                }
            )
        out[q] = q_list
    return out


def compute_paired_clip_bootstrap_cis(
    clip_records_by_method: Dict[str, Dict[int, List[Dict[str, Any]]]],
    *,
    anchor_name: str,
    allowed_coco: Sequence[int],
    crfs: Sequence[int],
    bootstrap_resamples: int = 10000,
    seed: int = 2026,
) -> Dict[str, Dict[str, Any]]:
    """
    Computes exact 10,000-resample paired clip-block bootstrap 95% CIs on `bdbr_frcnn_ap50_ci95`
    and `bdbr_yolov8s_ap50_ci95` for both single-class (`MOT17`, `MOT20`) and multi-class
    (`VisDrone`, `KITTI-val`, `UA-DETRAC`) datasets.
    """
    n_clips = len(clip_records_by_method[anchor_name][crfs[0]])
    if bootstrap_resamples <= 0 or n_clips < 2 or len(crfs) < 4:
        return {}

    rng = np.random.default_rng(int(seed))
    boot_w = rng.multinomial(
        n_clips, np.full(n_clips, 1.0 / float(n_clips)), size=int(bootstrap_resamples)
    ).astype(np.float64)

    single_cls = len(allowed_coco) == 1
    out: Dict[str, Dict[str, Any]] = {}

    if single_cls:
        anc_eval = _PreparedClipBootstrapCurve(
            clip_records_by_method[anchor_name], crfs=crfs
        ).evaluate_resampled_curves(boot_w)
        for m_name, recs_by_q in clip_records_by_method.items():
            if m_name == anchor_name:
                continue
            m_eval = _PreparedClipBootstrapCurve(recs_by_q, crfs=crfs).evaluate_resampled_curves(boot_w)
            ci_entry: Dict[str, Any] = {}
            s_fr = _summarize_bootstrap_samples(
                _compute_bdbr_samples(
                    anc_eval["total_bpp"], anc_eval["gt_ap50_pct"],
                    m_eval["total_bpp"], m_eval["gt_ap50_pct"],
                )
            )
            if s_fr is not None:
                ci_entry["bdbr_frcnn_ap50_ci95"] = s_fr["ci95"]
            if "yolo_gt_ap50_pct" in anc_eval and "yolo_gt_ap50_pct" in m_eval:
                s_yo = _summarize_bootstrap_samples(
                    _compute_bdbr_samples(
                        anc_eval["total_bpp"], anc_eval["yolo_gt_ap50_pct"],
                        m_eval["total_bpp"], m_eval["yolo_gt_ap50_pct"],
                    )
                )
                if s_yo is not None:
                    ci_entry["bdbr_yolov8s_ap50_ci95"] = s_yo["ci95"]
            out[m_name] = ci_entry
        return out

    # Multi-class: evaluate each present class with shared `boot_w` and average class AP@50 per resample
    present_classes = sorted(
        {
            int(c)
            for r in clip_records_by_method[anchor_name][crfs[0]]
            for gc_f in r["raw_detections"].get("gt_classes", [])
            for c in gc_f
            if int(c) in allowed_coco
        }
    )
    if not present_classes:
        return {}

    def _eval_multiclass_curves(recs_by_q: Dict[int, List[Dict[str, Any]]]) -> Dict[str, np.ndarray]:
        fr_curves: List[np.ndarray] = []
        yo_curves: List[np.ndarray] = []
        tot_bpp: Optional[np.ndarray] = None
        for cid in present_classes:
            cls_recs = _filter_clip_records_by_class(recs_by_q, cid)
            ev = _PreparedClipBootstrapCurve(cls_recs, crfs=crfs).evaluate_resampled_curves(boot_w)
            if tot_bpp is None:
                tot_bpp = ev["total_bpp"]
            fr_curves.append(ev["gt_ap50_pct"])
            if "yolo_gt_ap50_pct" in ev:
                yo_curves.append(ev["yolo_gt_ap50_pct"])
        res_d: Dict[str, np.ndarray] = {
            "total_bpp": tot_bpp if tot_bpp is not None else np.zeros((bootstrap_resamples, len(crfs))),
            "gt_ap50_pct": np.nanmean(np.stack(fr_curves, axis=0), axis=0),
        }
        if len(yo_curves) == len(present_classes):
            res_d["yolo_gt_ap50_pct"] = np.nanmean(np.stack(yo_curves, axis=0), axis=0)
        return res_d

    anc_mc = _eval_multiclass_curves(clip_records_by_method[anchor_name])
    for m_name, recs_by_q in clip_records_by_method.items():
        if m_name == anchor_name:
            continue
        m_mc = _eval_multiclass_curves(recs_by_q)
        ci_entry = {}
        s_fr = _summarize_bootstrap_samples(
            _compute_bdbr_samples(
                anc_mc["total_bpp"], anc_mc["gt_ap50_pct"],
                m_mc["total_bpp"], m_mc["gt_ap50_pct"],
            )
        )
        if s_fr is not None:
            ci_entry["bdbr_frcnn_ap50_ci95"] = s_fr["ci95"]
        if "yolo_gt_ap50_pct" in anc_mc and "yolo_gt_ap50_pct" in m_mc:
            s_yo = _summarize_bootstrap_samples(
                _compute_bdbr_samples(
                    anc_mc["total_bpp"], anc_mc["yolo_gt_ap50_pct"],
                    m_mc["total_bpp"], m_mc["yolo_gt_ap50_pct"],
                )
            )
            if s_yo is not None:
                ci_entry["bdbr_yolov8s_ap50_ci95"] = s_yo["ci95"]
        out[m_name] = ci_entry
    return out


# ======================================================================================
# 3. Disjoint 4-Domain AccGrad Label Generation & AccModel Training
# ======================================================================================


class _SyntheticAccMPEGDataset(Dataset):
    """Deterministic synthetic moving-rectangle video dataset for fast offline smoke tests."""

    def __init__(
        self,
        num_clips: int = 8,
        clip_len: int = 4,
        img_hw: Tuple[int, int] = (IMG_H, IMG_W),
        seed: int = 2026,
    ) -> None:
        self.num_clips = int(num_clips)
        self.clip_len = int(clip_len)
        self.h, self.w = int(img_hw[0]), int(img_hw[1])
        self.seed = int(seed)

    def __len__(self) -> int:
        return self.num_clips

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        rng = np.random.default_rng(self.seed + idx * 97)
        bg = rng.uniform(0.15, 0.35, size=(1, 3, self.h, self.w)).astype(np.float32)
        frames = np.repeat(bg, self.clip_len, axis=0)
        gt_boxes = torch.full((self.clip_len, 16, 4), -1.0, dtype=torch.float32)
        gt_classes = torch.full((self.clip_len, 16), -1, dtype=torch.long)
        gt_tracks = torch.full((self.clip_len, 16), -1, dtype=torch.long)
        ignore_boxes = torch.full((self.clip_len, 16, 4), -1.0, dtype=torch.float32)
        m_det = torch.zeros((self.clip_len, 1, self.h, self.w), dtype=torch.float32)

        bw, bh = max(32, self.w // 8), max(48, self.h // 4)
        base_x = int(rng.integers(16, max(17, self.w - bw - 32)))
        base_y = int(rng.integers(16, max(17, self.h - bh - 16)))
        for fi in range(self.clip_len):
            noise = rng.uniform(-0.02, 0.02, size=(3, self.h, self.w)).astype(np.float32)
            frames[fi] = np.clip(frames[fi] + noise, 0.0, 1.0)
            x1 = min(self.w - bw - 4, base_x + fi * 4)
            y1 = base_y
            x2 = x1 + bw
            y2 = y1 + bh
            frames[fi, 0, y1:y2, x1:x2] = 0.85
            frames[fi, 1, y1:y2, x1:x2] = 0.25
            frames[fi, 2, y1:y2, x1:x2] = 0.20
            gt_boxes[fi, 0] = torch.tensor([float(x1), float(y1), float(x2), float(y2)])
            gt_classes[fi, 0] = 1
            gt_tracks[fi, 0] = 1
            m_det[fi, 0, max(0, y1 - 8) : min(self.h, y2 + 8), max(0, x1 - 8) : min(self.w, x2 + 8)] = 1.0

        return {
            "video": torch.from_numpy(frames),
            "m_attn": m_det.clone(),
            "m_det": m_det,
            "gt_boxes": gt_boxes,
            "gt_classes": gt_classes,
            "gt_track_ids": gt_tracks,
            "ignore_boxes": ignore_boxes,
            "seq_name": f"SYNTH-{idx:02d}",
            "frame_ids": [f"SYNTH-{idx:02d}/{fi + 1:06d}" for fi in range(self.clip_len)],
        }


def build_multidomain_accmpeg_train_val(
    args: argparse.Namespace,
    roots: Dict[str, Optional[Path]],
) -> Tuple[Dataset, Dict[str, Dataset], List[str]]:
    """
    Constructs strictly sequence-disjoint 4-domain training (`MOT17`, `KITTI`, `VisDrone`, `DAVIS`)
    and validation (`MOT17-09`, `VisDrone-val`, `DAVIS-val`) frame datasets (`clip_len=1`).
    Uses `is_train=False` with `split='train'` & `enforce_disjoint_split=True` so cached `AccGrad`
    labels align deterministically with aspect-preserving `(img_h, img_w)` frames while strictly
    excluding every held-out validation/test sequence.
    """
    hw = (int(args.img_h), int(args.img_w))
    train_domains: Dict[str, Dataset] = {}
    val_domains: Dict[str, Dataset] = {}

    domain_cfg = [
        ("mot17", roots.get("mot17"), "mot17", 6),
        ("kitti", roots.get("kitti"), "kitti", 6),
        ("visdrone", roots.get("visdrone"), "visdrone", 12),
        ("davis", roots.get("davis"), "davis", 4),
    ]

    for key, rpath, dfilter, tr_stride in domain_cfg:
        if rpath is None or not Path(rpath).exists():
            continue
        ds_tr = RealVCMVideoDataset(
            data_root=str(rpath),
            shard_id=0,
            num_shards=1,
            clip_len=1,
            stride=tr_stride,
            img_size=hw,
            is_train=False,
            enforce_disjoint_split=True,
            split="train",
            dataset_filter=dfilter,
            truncate_boxes=True,
        )
        if len(ds_tr) > 0:
            train_domains[key] = ds_tr
            print(f"[Train Data] Domain '{key}' (disjoint train split): {len(ds_tr)} frames", flush=True)

        if key in ("mot17", "visdrone", "davis"):
            ds_v = RealVCMVideoDataset(
                data_root=str(rpath),
                shard_id=0,
                num_shards=1,
                clip_len=1,
                stride=max(8, tr_stride * 2),
                img_size=hw,
                is_train=False,
                enforce_disjoint_split=True,
                split="val",
                dataset_filter=dfilter,
                truncate_boxes=True,
            )
            if len(ds_v) > 0:
                val_domains[key] = ds_v
                print(f"[Val Data] Domain '{key}' (disjoint val split): {len(ds_v)} frames", flush=True)

    if not train_domains:
        if getattr(args, "allow_synthetic_smoke", False):
            print("[Train Data] Using synthetic smoke fallback dataset (--allow_synthetic_smoke).", flush=True)
            train_domains["synthetic"] = _SyntheticAccMPEGDataset(
                num_clips=max(8, int(args.train_frames)), clip_len=1, img_hw=hw, seed=args.seed
            )
            val_domains["synthetic"] = _SyntheticAccMPEGDataset(
                num_clips=max(4, int(args.val_frames)), clip_len=1, img_hw=hw, seed=args.seed + 500
            )
        else:
            raise RuntimeError("No real 4-domain training datasets found; provide dataset roots or mount Kaggle datasets.")

    balanced_train = BalancedMultiDomainVideoDataset(
        domain_datasets=train_domains,
        domain_weights=copy.deepcopy(DEFAULT_DOMAIN_WEIGHTS),
        clips_per_epoch=int(args.train_frames),
        seed=int(args.seed),
    )
    return balanced_train, val_domains, sorted(train_domains.keys())


def _precompute_accgrad_cache(
    dataset: Dataset,
    fpn_teacher: FrozenFPNDetectorTeacher,
    device: torch.device,
    *,
    max_frames: int,
    accgrad_mode: str,
    conf_thresh: float,
    tile_size: int = ACCMPEG_TILE_SIZE,
    tag: str = "train",
) -> Dict[str, torch.Tensor]:
    """
    Computes genuine `16x16` macroblock `AccGrad` labels once per sampled frame using the single
    frozen `Faster R-CNN ResNet50-FPN v2` teacher, storing compact `uint8` images + `float16`
    normalized `AccGrad` maps so multi-epoch `AccModel` training is fast and deterministic.
    """
    n_total = min(len(dataset), int(max_frames)) if max_frames > 0 else len(dataset)
    if n_total == 0:
        raise RuntimeError(f"Empty dataset for AccGrad cache ({tag})")

    idxs = (
        np.linspace(0, len(dataset) - 1, n_total, dtype=int).tolist()
        if n_total < len(dataset)
        else list(range(n_total))
    )

    imgs_u8: List[torch.Tensor] = []
    accgrad_f16: List[torch.Tensor] = []
    t0 = time.perf_counter()

    for i, ds_i in enumerate(idxs):
        sample = dataset[int(ds_i)]
        frame_chw = sample["video"][0]  # [3, H, W] in [0, 1]
        gt_b = sample["gt_boxes"][0]
        gt_c = sample.get("gt_classes", torch.ones((1, gt_b.shape[0]), dtype=torch.long))[0]

        hq = frame_chw.unsqueeze(0).to(device)
        res = compute_accgrad_labels(
            hq,
            fpn_teacher,
            gt_boxes_batch=[gt_b],
            gt_classes_batch=[gt_c],
            mode=accgrad_mode,
            tile_size=tile_size,
            conf_thresh=conf_thresh,
            normalize=True,
        )
        imgs_u8.append((frame_chw.clamp(0.0, 1.0) * 255.0).round().to(torch.uint8).cpu())
        accgrad_f16.append(res["accgrad_map"][0].to(torch.float16).cpu())

        if (i + 1) % 100 == 0 or (i + 1) == n_total:
            fg_frac = float((res["accgrad_map"] > 0.1).float().mean().item())
            print(
                f"[AccGrad/{tag}] {i + 1}/{n_total} frames ({time.perf_counter() - t0:.1f}s) "
                f"| sample fg(>0.1)={fg_frac:.3f}",
                flush=True,
            )

    return {
        "images_u8": torch.stack(imgs_u8, dim=0),
        "accgrad_f16": torch.stack(accgrad_f16, dim=0),
    }


def train_accmpeg_multidomain(
    args: argparse.Namespace,
    roots: Dict[str, Optional[Path]],
    device: torch.device,
    upstream_info: Optional[Dict[str, Any]] = None,
) -> Tuple[AccModel, Path, Dict[str, Any]]:
    """
    Trains faithful `AccModel` on the disjoint 4-domain corpus using ONLY a single frozen
    `Faster R-CNN ResNet50-FPN v2` teacher (`use_yolov8s=False` strictly enforced).
    """
    torch.manual_seed(int(args.seed))
    np.random.seed(int(args.seed))

    out_dir = Path(args.output_dir)
    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    best_ckpt_path = ckpt_dir / "accmpeg_v4_best.pt"

    train_ds, val_ds_map, train_domains = build_multidomain_accmpeg_train_val(args, roots)

    # Strictly enforce F04: single frozen Faster R-CNN v2 teacher only, ZERO YOLOv8s during training!
    fpn_teacher_train = FrozenFPNDetectorTeacher(
        pretrained=not getattr(args, "no_pretrained_teacher", False),
        use_yolov8s=False,
    ).to(device)
    assert fpn_teacher_train.use_yolov8s is False, "Contract violation: YOLOv8s must be strictly unseen during training!"

    cache_path = Path(args.accgrad_cache) if args.accgrad_cache else (ckpt_dir / "accgrad_cache_v4.pt")
    if cache_path.is_file() and not args.rebuild_accgrad_cache:
        print(f"[AccGrad] Loading cached labels from {cache_path}", flush=True)
        cache_obj = torch.load(cache_path, map_location="cpu", weights_only=False)
        tr_cache = cache_obj["train"]
        val_cache = cache_obj["val"]
    else:
        tr_cache = _precompute_accgrad_cache(
            train_ds,
            fpn_teacher_train,
            device,
            max_frames=int(args.train_frames),
            accgrad_mode=args.accgrad_mode,
            conf_thresh=float(args.accgrad_conf_thresh),
            tag="train",
        )
        val_imgs_list: List[torch.Tensor] = []
        val_ag_list: List[torch.Tensor] = []
        if val_ds_map:
            per_dom_cap = max(4, int(args.val_frames) // max(1, len(val_ds_map)))
            for d_name, d_ds in sorted(val_ds_map.items()):
                vc = _precompute_accgrad_cache(
                    d_ds,
                    fpn_teacher_train,
                    device,
                    max_frames=per_dom_cap,
                    accgrad_mode=args.accgrad_mode,
                    conf_thresh=float(args.accgrad_conf_thresh),
                    tag=f"val_{d_name}",
                )
                val_imgs_list.append(vc["images_u8"])
                val_ag_list.append(vc["accgrad_f16"])
            val_cache = {
                "images_u8": torch.cat(val_imgs_list, dim=0),
                "accgrad_f16": torch.cat(val_ag_list, dim=0),
            }
        else:
            # Disjoint fallback if only training splits without a separate val domain were mounted
            n_all = tr_cache["images_u8"].shape[0]
            n_hold = max(2, min(n_all // 5, int(args.val_frames))) if n_all >= 4 else 1
            val_cache = {
                "images_u8": tr_cache["images_u8"][-n_hold:].clone(),
                "accgrad_f16": tr_cache["accgrad_f16"][-n_hold:].clone(),
            }
            tr_cache = {
                "images_u8": tr_cache["images_u8"][:-n_hold].clone(),
                "accgrad_f16": tr_cache["accgrad_f16"][:-n_hold].clone(),
            }
        if args.save_accgrad_cache:
            torch.save(
                {
                    "train": tr_cache,
                    "val": val_cache,
                    "accgrad_mode": args.accgrad_mode,
                    "train_domains": train_domains,
                },
                cache_path,
            )
            print(f"[AccGrad] Saved cache -> {cache_path}", flush=True)

    # Free teacher VRAM before training AccModel
    del fpn_teacher_train
    if device.type == "cuda":
        torch.cuda.empty_cache()

    ssd_w_path = args.upstream_ssd_ckpt or (upstream_info or {}).get("ssd_weights", "")
    init_tv = bool(args.init_torchvision_backbone and not ssd_w_path)
    model = AccModel(
        tile_size=ACCMPEG_TILE_SIZE,
        freeze_backbone=bool(args.freeze_backbone),
        pretrained_ssd_path=ssd_w_path if (ssd_w_path and Path(ssd_w_path).is_file()) else None,
        init_torchvision_backbone=init_tv,
    ).to(device)
    print(f"[AccModel] Initialized ({model.init_source}), freeze_backbone={model.backbone_frozen}", flush=True)

    param_groups = model.parameter_groups(args.lr, backbone_lr_mult=float(args.backbone_lr_mult))
    optimizer = torch.optim.AdamW(param_groups, lr=float(args.lr), weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, int(args.epochs)), eta_min=max(1e-6, float(args.lr) * 0.02)
    )

    tr_imgs = tr_cache["images_u8"]
    tr_ag = tr_cache["accgrad_f16"]
    va_imgs = val_cache["images_u8"]
    va_ag = val_cache["accgrad_f16"]
    n_tr = tr_imgs.shape[0]
    n_va = va_imgs.shape[0]
    bs = max(1, int(args.batch_size))
    rng = np.random.default_rng(int(args.seed) + 17)

    best_val_loss = float("inf")
    history: List[Dict[str, Any]] = []

    for epoch in range(1, int(args.epochs) + 1):
        model.train()
        order = rng.permutation(n_tr)
        ep_losses: List[float] = []
        ep_fg_pred: List[float] = []
        ep_fg_tgt: List[float] = []
        t0 = time.perf_counter()

        for st in range(0, n_tr, bs):
            b_idx = order[st : st + bs]
            # BatchNorm requires >1 sample during training if last batch has size 1
            if len(b_idx) == 1 and n_tr > 1:
                continue
            imgs = tr_imgs[b_idx].to(device=device, dtype=torch.float32) / 255.0
            targets = tr_ag[b_idx].to(device=device, dtype=torch.float32)

            # Exact horizontal-flip equivariant augmentation
            if rng.random() < 0.5:
                imgs = torch.flip(imgs, dims=[-1])
                targets = torch.flip(targets, dims=[-1])

            logits = model(imgs)
            loss, l_stats = compute_accmpeg_loss(
                logits,
                targets,
                loss_mode=args.loss_mode,
                threshold=float(args.accgrad_thresh),
                pos_weight=float(args.pos_weight),
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()

            ep_losses.append(l_stats["loss"])
            ep_fg_pred.append(l_stats["pred_fg_frac"])
            ep_fg_tgt.append(l_stats["target_fg_frac"])

        scheduler.step()

        # Disjoint validation pass
        model.eval()
        val_losses: List[float] = []
        val_recalls: List[float] = []
        val_ious: List[float] = []
        val_fg_preds: List[float] = []
        with torch.no_grad():
            for st in range(0, n_va, bs):
                imgs_v = va_imgs[st : st + bs].to(device=device, dtype=torch.float32) / 255.0
                tgts_v = va_ag[st : st + bs].to(device=device, dtype=torch.float32)
                logits_v = model(imgs_v)
                _, v_stats = compute_accmpeg_loss(
                    logits_v,
                    tgts_v,
                    loss_mode=args.loss_mode,
                    threshold=float(args.accgrad_thresh),
                    pos_weight=float(args.pos_weight),
                )
                val_losses.append(v_stats["loss"])
                val_fg_preds.append(v_stats["pred_fg_frac"])
                pred_b = logits_v.softmax(dim=1)[:, 1] > float(args.bound)
                tgt_b = tgts_v[:, 0] > float(args.accgrad_thresh)
                inter = float((pred_b & tgt_b).sum().item())
                union = float((pred_b | tgt_b).sum().item())
                tgt_sum = float(tgt_b.sum().item())
                if tgt_sum > 0:
                    val_recalls.append(inter / tgt_sum)
                if union > 0:
                    val_ious.append(inter / union)

        mean_val = float(np.mean(val_losses)) if val_losses else float("nan")
        row = {
            "epoch": epoch,
            "train_loss": round(float(np.mean(ep_losses)) if ep_losses else float("nan"), 4),
            "train_tgt_fg_frac": round(float(np.mean(ep_fg_tgt)) if ep_fg_tgt else 0.0, 4),
            "train_pred_fg_frac": round(float(np.mean(ep_fg_pred)) if ep_fg_pred else 0.0, 4),
            "val_loss": round(mean_val, 4),
            "val_fg_recall": round(float(np.mean(val_recalls)) if val_recalls else 0.0, 4),
            "val_fg_iou": round(float(np.mean(val_ious)) if val_ious else 0.0, 4),
            "val_pred_fg_frac": round(float(np.mean(val_fg_preds)) if val_fg_preds else 0.0, 4),
            "elapsed_s": round(time.perf_counter() - t0, 1),
        }
        history.append(row)
        print(f"[AccMPEG Train] Epoch {epoch}/{args.epochs} | {row}", flush=True)

        if math.isfinite(mean_val) and mean_val < best_val_loss:
            best_val_loss = mean_val
            torch.save(
                {
                    "schema_version": SCHEMA_VERSION,
                    "arch": "AccModel_MobileNetV2_SSD_Lite",
                    "state_dict": model.state_dict(),
                    "epoch": epoch,
                    "val_loss": mean_val,
                    "init_source": model.init_source,
                    "train_domains": train_domains,
                    "accgrad_mode": args.accgrad_mode,
                    "accgrad_thresh": float(args.accgrad_thresh),
                    "loss_mode": args.loss_mode,
                    "yolov8s_strictly_unseen_zeroshot": True,
                    "history": history,
                },
                best_ckpt_path,
            )

    if best_ckpt_path.is_file():
        best_sd = torch.load(best_ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(best_sd["state_dict"], strict=True)
    model.eval()

    train_meta = {
        "ckpt_path": str(best_ckpt_path),
        "ckpt_sha256": sha256_file(best_ckpt_path) if best_ckpt_path.is_file() else None,
        "init_source": model.init_source,
        "train_domains": train_domains,
        "num_train_frames": int(n_tr),
        "num_val_frames": int(n_va),
        "accgrad_mode": args.accgrad_mode,
        "accgrad_thresh": float(args.accgrad_thresh),
        "loss_mode": args.loss_mode,
        "pos_weight": float(args.pos_weight),
        "yolov8s_strictly_unseen_zeroshot": True,
        "best_val_loss": round(best_val_loss, 4) if math.isfinite(best_val_loss) else None,
        "history": history,
    }
    return model, best_ckpt_path, train_meta


# ======================================================================================
# 4. Multi-Domain Evaluation (`eval_multidomain_suite.py` Parity + Anchor Check)
# ======================================================================================


def check_anchor_parity(
    eval_report: Dict[str, Any],
    ref_reports_dir: Path,
) -> Dict[str, Any]:
    """
    Verifies exact `anchor` parity (`total_bpp`, `frcnn_ap50_pct`, `yolov8s_ap50_pct`, `hota_pct`)
    against `outputs_v4_multidomain/eval_reports/eval_{dataset}_{codec}.json`.
    """
    ds_name = eval_report.get("dataset", "")
    codec_name = eval_report.get("codec", "")
    ref_path = Path(ref_reports_dir) / f"eval_{ds_name}_{codec_name}.json"
    if not ref_path.is_file():
        return {"checked": False, "ref_path": str(ref_path), "reason": "Reference report not found"}

    ref_data = json.loads(ref_path.read_text(encoding="utf-8"))
    ref_anc = (ref_data.get("methods", {}).get("anchor") or {}).get("per_qp", {})
    cur_anc = (eval_report.get("methods", {}).get("anchor") or {}).get("per_qp", {})
    if not ref_anc or not cur_anc:
        return {"checked": False, "ref_path": str(ref_path), "reason": "Missing anchor per_qp"}

    max_bpp = 0.0
    max_fr50 = 0.0
    max_yo50 = 0.0
    max_hota = 0.0
    checked_qps = 0
    for q in CRFS:
        qs = str(q)
        if qs not in ref_anc or qs not in cur_anc:
            continue
        checked_qps += 1
        r_q, c_q = ref_anc[qs], cur_anc[qs]
        if r_q.get("total_bpp") is not None and c_q.get("total_bpp") is not None:
            max_bpp = max(max_bpp, abs(float(r_q["total_bpp"]) - float(c_q["total_bpp"])))
        if r_q.get("frcnn_ap50_pct") is not None and c_q.get("frcnn_ap50_pct") is not None:
            max_fr50 = max(max_fr50, abs(float(r_q["frcnn_ap50_pct"]) - float(c_q["frcnn_ap50_pct"])))
        if r_q.get("yolov8s_ap50_pct") is not None and c_q.get("yolov8s_ap50_pct") is not None:
            max_yo50 = max(max_yo50, abs(float(r_q["yolov8s_ap50_pct"]) - float(c_q["yolov8s_ap50_pct"])))
        if r_q.get("hota_pct") is not None and c_q.get("hota_pct") is not None:
            max_hota = max(max_hota, abs(float(r_q["hota_pct"]) - float(c_q["hota_pct"])))

    passed = checked_qps >= 4 and max_bpp <= 0.002 and max_fr50 <= 0.5
    return {
        "checked": True,
        "passed": passed,
        "ref_path": str(ref_path),
        "ref_num_clips": ref_data.get("num_clips"),
        "cur_num_clips": eval_report.get("num_clips"),
        "max_total_bpp_diff": round(max_bpp, 6),
        "max_frcnn_ap50_diff_pp": round(max_fr50, 3),
        "max_yolov8s_ap50_diff_pp": round(max_yo50, 3),
        "max_hota_diff_pp": round(max_hota, 3),
    }


@torch.no_grad()
def evaluate_accmpeg_on_dataset(
    *,
    dataset_name: str,
    dataset: Dataset,
    allowed_coco: Sequence[int],
    variant_specs: List[Dict[str, Any]],
    codec_name: str,
    codec: HybridX265STE,
    fpn_teacher: FrozenFPNDetectorTeacher,
    device: torch.device,
    crfs: Sequence[int] = tuple(CRFS),
    gop_len: int = EVAL_GOP_LEN,
    max_clips: int = 0,
    bootstrap_resamples: int = 10000,
    run_tracking: bool = True,
    require_real_detector: bool = True,
    ref_reports_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """
    Evaluates `anchor` plus one or more AccMPEG variants on `dataset` under exact `tscope-v4`
    protocol (`eval_multidomain_suite.py` parity).

    Each item in `variant_specs` is:
      `{"name": str, "model": AccModel, "qp_mode": str, "bound": float, "smooth_frames": int,
        "conv_size": int, "morph_postprocess": bool, "bg_delta_qp": float, "high_qp": int, "low_qp": int}`
    """
    codec_spec = CODEC_SPECS[codec_name]
    fam = int(codec_spec["family_id"])
    bf = int(codec_spec["bframes"])

    n_clips = min(len(dataset), int(max_clips)) if int(max_clips) > 0 else len(dataset)
    if n_clips == 0:
        return {"status": "skipped", "dataset": dataset_name, "codec": codec_name, "reason": "0 clips found"}

    single_cls = len(allowed_coco) == 1
    method_names = ["anchor"] + [v["name"] for v in variant_specs]
    per_m_q: Dict[Tuple[str, int], Dict[str, Any]] = {}
    fg_areas_by_m: Dict[str, List[float]] = {v["name"]: [] for v in variant_specs}

    for m_name in method_names:
        for q in crfs:
            per_m_q[(m_name, q)] = {
                "tot_bits": [],
                "tot_pix": [],
                "p_bits": [],
                "p_pix": [],
                "fr_gt": [], "fr_gc": [], "fr_ig": [], "fr_pb": [], "fr_ps": [], "fr_pc": [],
                "yo_pb": [], "yo_ps": [], "yo_pc": [],
                "seq_dets": {},
                "clip_records": [],
            }

    global_f_counter = 0
    t0 = time.perf_counter()

    for idx in range(n_clips):
        sample = dataset[idx]
        if idx == 0 or (idx + 1) % 5 == 0 or (idx + 1) == n_clips:
            print(
                f"[Eval AccMPEG | {dataset_name}/{codec_name}] clip {idx + 1}/{n_clips} "
                f"({sample['seq_name']}, {time.perf_counter() - t0:.1f}s)",
                flush=True,
            )

        seq_name = sample["seq_name"].split("-FRCNN")[0]
        video = sample["video"].unsqueeze(0).to(device)  # [1, T, 3, H, W]
        m_det = sample["m_det"].unsqueeze(0).to(device)
        gt_boxes = sample["gt_boxes"].unsqueeze(0).to(device)
        gt_classes = sample["gt_classes"].unsqueeze(0).to(device)
        gt_tids = sample["gt_track_ids"]
        ignore_boxes = sample["ignore_boxes"].unsqueeze(0).to(device)
        b, t, c, h, w = video.shape
        clean_flat = video.view(b * t, c, h, w)

        # Cache clean detections once per clip (exact `eval_multidomain_suite.py` parity)
        cached_clean: Optional[Dict[str, Any]] = None
        if fpn_teacher.use_torchvision and fpn_teacher.detector is not None:
            clean_dets = []
            for st in range(0, clean_flat.shape[0], 4):
                sub_c = fpn_teacher.detector(list(torch.clamp(clean_flat[st : st + 4], 0.0, 1.0)))
                clean_dets.extend({k: v.detach().cpu() for k, v in d.items()} for d in sub_c)
            cached_clean = {"t_feats": fpn_teacher.extract_fast_pyramid(clean_flat), "clean_dets": clean_dets}

        # Precompute AccMPEG macroblock masks ONCE per clip (CRF-independent!)
        cached_dqp: Dict[str, torch.Tensor] = {}
        cached_raw_probs: Dict[int, torch.Tensor] = {}
        for vspec in variant_specs:
            mdl: AccModel = vspec["model"]
            mdl.eval()
            mid = id(mdl)
            if mid not in cached_raw_probs:
                p_chunks = []
                for st in range(0, clean_flat.shape[0], 16):
                    p_chunks.append(mdl.predict_fg_prob(clean_flat[st : st + 16]))
                cached_raw_probs[mid] = torch.cat(p_chunks, dim=0)  # [T, 1, mb_h, mb_w]
            from models.accmpeg_model import dilate_binarize, postprocess_mask, temporal_smooth_probs

            sm_p = temporal_smooth_probs(cached_raw_probs[mid], smooth_frames=int(vspec.get("smooth_frames", ACCMPEG_DEFAULT_SMOOTH_FRAMES)))
            bin_m = (sm_p > float(vspec.get("bound", ACCMPEG_DEFAULT_BOUND))).float()
            conv_k = int(vspec.get("conv_size", ACCMPEG_DEFAULT_CONV_SIZE))
            if conv_k > 1:
                bin_m = dilate_binarize(bin_m, lower_bound=0.5, kernel_size=conv_k)
            if bool(vspec.get("morph_postprocess", False)):
                bin_m = postprocess_mask(bin_m, kernel_size=3)
            bin_bt = bin_m[:, 0].unsqueeze(0)  # [1, T, mb_h, mb_w]
            fg_areas_by_m[vspec["name"]].append(float(bin_bt.mean().item() * 100.0))

            cached_dqp[vspec["name"]] = accmpeg_mask_to_qp_offsets(
                bin_bt,
                qp_mode=str(vspec.get("qp_mode", "nonneg")),
                bg_delta_qp=float(vspec.get("bg_delta_qp", HYBRID_ADDROI_MAX_DQP)),
                high_qp=int(vspec.get("high_qp", ACCMPEG_DEFAULT_HIGH_QP)),
                low_qp=int(vspec.get("low_qp", ACCMPEG_DEFAULT_LOW_QP)),
            )

        for qp in crfs:
            for m_name in method_names:
                dqp_map = None if m_name == "anchor" else cached_dqp[m_name]
                c_out = _call_evaluate_real_codec(
                    codec, video, int(qp), dqp_map, family_id=fam, gop_len=gop_len, bframes=bf
                )
                slot = per_m_q[(m_name, int(qp))]
                tot_pix_c = float(t * h * w)
                tot_bits_c = float(c_out["total_bpp"]) * tot_pix_c
                p_bpp_v = float(c_out["p_frame_bpp"]) if math.isfinite(float(c_out["p_frame_bpp"])) else float(c_out["total_bpp"])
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

                if run_tracking and raw_d["gt_boxes"]:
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
        if device.type == "cuda":
            torch.cuda.empty_cache()

    methods_summary: Dict[str, Any] = {}
    for m_name in method_names:
        per_qp: Dict[str, Any] = {}
        for q in crfs:
            slot = per_m_q[(m_name, int(q))]
            tot_bpp = float(sum(slot["tot_bits"]) / max(1.0, sum(slot["tot_pix"])))
            p_bpp = float(sum(slot["p_bits"]) / max(1.0, sum(slot["p_pix"])))
            q_entry: Dict[str, Any] = {"total_bpp": round(tot_bpp, 6), "p_frame_bpp": round(p_bpp, 6)}

            if slot["fr_gt"]:
                if single_cls:
                    fr_m = fpn_teacher.compute_dataset_level_coco_metrics(
                        slot["fr_gt"], slot["fr_pb"], slot["fr_ps"], all_ignore_boxes=slot["fr_ig"]
                    )
                else:
                    fr_m = fpn_teacher.compute_multiclass_dataset_coco_metrics(
                        slot["fr_gt"], slot["fr_gc"], slot["fr_pb"], slot["fr_ps"], slot["fr_pc"],
                        all_ignore_boxes=slot["fr_ig"], target_classes=list(allowed_coco),
                    )
                q_entry["frcnn_ap50_pct"] = fr_m["gt_ap50_pct"]
                q_entry["frcnn_ap50_95_pct"] = fr_m["gt_ap50_95_pct"]

            if slot["yo_pb"]:
                if single_cls:
                    ym = fpn_teacher.compute_dataset_level_coco_metrics(
                        slot["fr_gt"], slot["yo_pb"], slot["yo_ps"], all_ignore_boxes=slot["fr_ig"]
                    )
                else:
                    ym = fpn_teacher.compute_multiclass_dataset_coco_metrics(
                        slot["fr_gt"], slot["fr_gc"], slot["yo_pb"], slot["yo_ps"], slot["yo_pc"],
                        all_ignore_boxes=slot["fr_ig"], target_classes=list(allowed_coco),
                    )
                q_entry["yolov8s_ap50_pct"] = ym["gt_ap50_pct"]
                q_entry["yolov8s_ap50_95_pct"] = ym["gt_ap50_95_pct"]

            if run_tracking and slot["seq_dets"]:
                seq_ms = []
                for _, rows in sorted(slot["seq_dets"].items()):
                    rows.sort(key=lambda r: r[0])
                    if single_cls:
                        trk = ByteTrackerKalman()
                        gb_s, gid_s, ig_s, tb_s, tid_s = [], [], [], [], []
                        for _, gb, gid, _, ig, pb, ps, _ in rows:
                            tb, tid = trk.update(pb, ps)
                            gb_s.append(gb); gid_s.append(gid); ig_s.append(ig)
                            tb_s.append(tb); tid_s.append(tid)
                        seq_ms.append(compute_mot_tracking_metrics(gb_s, gid_s, tb_s, tid_s, ignore_boxes_seq=ig_s))
                    else:
                        for cid in allowed_coco:
                            trk = ByteTrackerKalman()
                            gb_s, gid_s, ig_s, tb_s, tid_s = [], [], [], [], []
                            for _, gb, gid, gc, ig, pb, ps, pc in rows:
                                gm = gc == cid
                                pm = pc == cid
                                tb, tid = trk.update(pb[pm], ps[pm])
                                gb_s.append(gb[gm]); gid_s.append(gid[gm]); ig_s.append(ig)
                                tb_s.append(tb); tid_s.append(tid)
                            sm = compute_mot_tracking_metrics(gb_s, gid_s, tb_s, tid_s, ignore_boxes_seq=ig_s)
                            if sm.get("gt", 0) > 0:
                                seq_ms.append(sm)
                pooled = pool_mot_tracking_summaries(seq_ms)
                q_entry["mota_pct"] = pooled.get("mota_pct")
                q_entry["idf1_pct"] = pooled.get("idf1_pct")
                q_entry["hota_pct"] = pooled.get("hota_pct")
            per_qp[str(q)] = q_entry

        entry_m: Dict[str, Any] = {"per_qp": per_qp}
        if m_name in fg_areas_by_m and fg_areas_by_m[m_name]:
            entry_m["mean_fg_macroblock_pct"] = round(float(np.mean(fg_areas_by_m[m_name])), 2)
        methods_summary[m_name] = entry_m

    # Monotonic PCHIP BD-BR (Total bpp & P-frame bpp)
    anc = methods_summary["anchor"]["per_qp"]
    anc_r = [anc[str(q)]["total_bpp"] for q in crfs]
    anc_p = [anc[str(q)]["p_frame_bpp"] for q in crfs]
    for m_name, m_entry in methods_summary.items():
        mp = m_entry["per_qp"]
        mr = [mp[str(q)]["total_bpp"] for q in crfs]
        mp_r = [mp[str(q)]["p_frame_bpp"] for q in crfs]
        for key in (
            "frcnn_ap50_pct", "frcnn_ap50_95_pct",
            "yolov8s_ap50_pct", "yolov8s_ap50_95_pct",
            "mota_pct", "idf1_pct", "hota_pct",
        ):
            if all(
                anc[str(q)].get(key) is not None
                and mp[str(q)].get(key) is not None
                and math.isfinite(float(anc[str(q)][key]))
                and math.isfinite(float(mp[str(q)][key]))
                for q in crfs
            ):
                base_k = key.replace("_pct", "")
                m_entry[f"bdbr_{base_k}"] = (
                    0.0
                    if m_name == "anchor"
                    else _safe_bdbr(anc_r, [anc[str(q)][key] for q in crfs], mr, [mp[str(q)][key] for q in crfs])
                )
                if key in ("frcnn_ap50_pct", "yolov8s_ap50_pct"):
                    m_entry[f"bdbr_p_{base_k}"] = (
                        0.0
                        if m_name == "anchor"
                        else _safe_bdbr(anc_p, [anc[str(q)][key] for q in crfs], mp_r, [mp[str(q)][key] for q in crfs])
                    )

    # 10,000-resample paired clip-block bootstrap 95% CIs (single-class AND multi-class!)
    if per_m_q[("anchor", crfs[0])]["fr_gt"]:
        recs_by_method = {
            m: {int(q): per_m_q[(m, int(q))]["clip_records"] for q in crfs}
            for m in method_names
        }
        ci_map = compute_paired_clip_bootstrap_cis(
            recs_by_method,
            anchor_name="anchor",
            allowed_coco=allowed_coco,
            crfs=crfs,
            bootstrap_resamples=bootstrap_resamples,
            seed=2026,
        )
        for m_name, ci_vals in ci_map.items():
            methods_summary[m_name].update(ci_vals)

    report: Dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "dataset": dataset_name,
        "codec": codec_name,
        "num_clips": n_clips,
        "gop_len": int(gop_len),
        "crfs": [int(q) for q in crfs],
        "allowed_coco_classes": list(allowed_coco),
        "methods": methods_summary,
    }
    if ref_reports_dir is not None:
        report["anchor_parity_check"] = check_anchor_parity(report, ref_reports_dir)
    return report


@torch.no_grad()
def profile_accmpeg_complexity(
    model: AccModel,
    codec: HybridX265STE,
    device: torch.device,
    *,
    img_hw: Tuple[int, int] = (IMG_H, IMG_W),
    gop_len: int = EVAL_GOP_LEN,
    smooth_frames: int = ACCMPEG_DEFAULT_SMOOTH_FRAMES,
) -> Dict[str, Any]:
    """Benchmarks `AccModel` parameters, GMACs/frame, GPU/CPU latency/FPS, peak VRAM, and real-codec wall clock."""
    h, w = int(img_hw[0]), int(img_hw[1])
    model.eval()
    gmacs_info = model.estimate_gmacs(height=h, width=w)

    gen = torch.Generator().manual_seed(2026)
    clip = torch.clamp(0.25 + 0.50 * torch.rand((1, gop_len, 3, h, w), generator=gen), 0.0, 1.0).to(device)
    flat = clip.view(gop_len, 3, h, w)

    def _sync() -> None:
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    for _ in range(2):
        _ = model(flat[:4])
    _sync()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    lat_ms: List[float] = []
    n_runs = 6 if device.type == "cuda" else 2
    for _ in range(n_runs):
        _sync()
        t0 = time.perf_counter()
        _ = model.predict_clip_masks(clip, smooth_frames=smooth_frames)
        _sync()
        lat_ms.append((time.perf_counter() - t0) * 1000.0 / float(gop_len))

    peak_mb = float(torch.cuda.max_memory_allocated(device)) / (1024.0 * 1024.0) if device.type == "cuda" else 0.0

    codec_bench: Dict[str, Any] = {}
    if shutil.which("ffmpeg") is not None and shutil.which("ffprobe") is not None:
        masks = model.predict_clip_masks(clip, smooth_frames=smooth_frames)["binary_mask"]
        dqp = accmpeg_mask_to_qp_offsets(masks, qp_mode="nonneg")
        t_enc: List[float] = []
        last_bpp = 0.0
        for _ in range(2):
            t0 = time.perf_counter()
            c_res = _call_evaluate_real_codec(codec, clip, 32, dqp, family_id=0, gop_len=gop_len, bframes=0)
            t_enc.append((time.perf_counter() - t0) * 1000.0 / float(gop_len))
            last_bpp = float(c_res["total_bpp"])
        codec_bench = {
            "mean_encode_decode_ms_per_frame": round(float(np.mean(t_enc)), 3),
            "encode_decode_fps": round(1000.0 / max(1e-6, float(np.mean(t_enc))), 2),
            "crf32_total_bpp": round(last_bpp, 5),
        }

    return {
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
        "resolution": f"{w}x{h}",
        "gop_len": int(gop_len),
        "neural": {
            **gmacs_info,
            "mean_ms_per_frame": round(float(np.mean(lat_ms)), 3),
            "p95_ms_per_frame": round(float(np.percentile(lat_ms, 95)), 3),
            "fps": round(1000.0 / max(1e-6, float(np.mean(lat_ms))), 2),
            "peak_vram_mb": round(peak_mb, 2),
        },
        "codec_wall_clock_libx265_crf32": codec_bench,
    }


# ======================================================================================
# 5. Summary JSON, Markdown Report & IEEE LaTeX Table Generation
# ======================================================================================


def _fmt_bdbr(val: Optional[float], ci: Optional[Sequence[float]] = None, latex: bool = False) -> str:
    if val is None or not math.isfinite(float(val)):
        return "--"
    pct = r"\%" if latex else "%"
    base = f"{float(val):+.2f}{pct}"
    if ci and len(ci) == 2 and all(isinstance(x, (int, float)) for x in ci):
        ci_s = f"[{float(ci[0]):+.1f}, {float(ci[1]):+.1f}]"
        return f"{base} {{\\scriptsize {ci_s}}}" if latex else f"{base} `{ci_s}`"
    return base


def _load_opt_json(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def generate_accmpeg_reports(
    out_dir: Path,
    eval_reports: Dict[str, Dict[str, Any]],
    *,
    train_meta: Optional[Dict[str, Any]] = None,
    complexity: Optional[Dict[str, Any]] = None,
    ref_reports_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """
    Writes `accmpeg_v4_summary.json`, `ACCMPEG_V4_REPORT.md`, and `table_accmpeg_v4.tex`,
    placing AccMPEG side-by-side with `tscope-v4`'s verified reference baselines when available.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ref_dir = Path(ref_reports_dir) if ref_reports_dir is not None else (ROOT_DIR / "outputs_v4_multidomain" / "eval_reports")

    # Collect parity checks across all evaluated datasets
    parity_checks = {
        k: v.get("anchor_parity_check")
        for k, v in eval_reports.items()
        if isinstance(v, dict) and "anchor_parity_check" in v
    }

    summary = {
        "schema_version": SCHEMA_VERSION,
        "baseline": "AccMPEG (Du et al., MLSys 2022)",
        "upstream_repo": ACCMPEG_UPSTREAM_REPO_URL,
        "codec_contract": {
            "img_h": IMG_H,
            "img_w": IMG_W,
            "pix_fmt": "yuv420p",
            "gop_len": EVAL_GOP_LEN,
            "crfs": list(CRFS),
            "aq_mode": CODEC_CONFIGURATION["aq_mode"],
            "bdbr_interpolator": "scipy.interpolate.PchipInterpolator_log10_rate",
            "bootstrap_resamples": 10000,
        },
        "training": train_meta,
        "complexity": complexity,
        "anchor_parity_checks": parity_checks,
        "evaluations": eval_reports,
    }
    (out_dir / "accmpeg_v4_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Build Markdown report
    md: List[str] = [
        "# AccMPEG (Du et al., MLSys 2022) — T-SCOPE v4 Multi-Domain Benchmark Report",
        "",
        f"- **Upstream Reference:** `{ACCMPEG_UPSTREAM_REPO_URL}` (`MLSys` branch: `maskgen/SSD/accmpegmodel.py` + `AccGrad`)",
        f"- **Contract:** `640x384`, `yuv420p`, `GOP=32`, `CRF in {list(CRFS)}`, `aq-mode=2`, monotonic `PCHIP BD-BR` + `10,000` paired clip-block bootstrap 95% CIs.",
    ]
    if train_meta:
        md.append(
            f"- **Training Provenance:** domains=`{train_meta.get('train_domains')}`, "
            f"`accgrad_mode={train_meta.get('accgrad_mode')}`, `init={train_meta.get('init_source')}`, "
            f"`yolov8s_strictly_unseen_zeroshot={train_meta.get('yolov8s_strictly_unseen_zeroshot')}`."
        )
    if complexity and complexity.get("neural"):
        n_c = complexity["neural"]
        md.append(
            f"- **Complexity (`{complexity.get('resolution')}` on `{complexity.get('gpu_name')}`):** "
            f"`{n_c.get('params_millions')}M` params, `{n_c.get('gmacs_per_frame')} GMACs/f`, "
            f"`{n_c.get('mean_ms_per_frame')} ms/f` (`{n_c.get('fps')} FPS`)."
        )

    # Section 1: Multi-domain HEVC (x265_ldp) comparison table
    hevc_ds_order = ["mot17", "mot20", "visdrone", "kitti_val", "ua_detrac"]
    present_hevc = [d for d in hevc_ds_order if f"{d}_x265_ldp" in eval_reports and eval_reports[f"{d}_x265_ldp"].get("methods")]

    tex: List[str] = [
        "% Auto-generated by scripts/eval_accmpeg_v4.py",
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Multi-Domain BD-BR (\%) Evaluation of Faithful AccMPEG (Du \textit{et al.}, MLSys 2022) vs. T-SCOPE v4 (\texttt{libx265} LDP, $\mathrm{GOP}=32$, $640\times 384$, $\mathrm{CRF}\in\{27,32,37,42\}$).}",
        r"\label{tab:accmpeg_v4_multidomain}",
        r"\resizebox{\textwidth}{!}{%",
        r"\footnotesize",
    ]

    if present_hevc:
        md.extend(["", "## 1. Multi-Domain Detection & Tracking BD-BR (`libx265` LDP, `GOP=32`)", ""])
        hdrs = ["Method"]
        for d in present_hevc:
            n_c = eval_reports[f"{d}_x265_ldp"].get("num_clips", "?")
            tag = d.upper().replace("_VAL", "")
            hdrs.extend([f"{tag} FR50 ({n_c}c)", f"{tag} YO50", f"{tag} HOTA"])
        md.append("| " + " | ".join(hdrs) + " |")
        md.append("| :--- | " + " | ".join("---:" for _ in hdrs[1:]) + " |")

        col_spec = "l" + "r" * (len(hdrs) - 1)
        tex.append(rf"\begin{{tabular}}{{{col_spec}}}")
        tex.append(r"\toprule")
        tex.append(" & ".join(h.replace("_", r"\_") for h in hdrs) + r" \\")
        tex.append(r"\midrule")

        # Determine AccMPEG method keys present in the first HEVC report
        acc_keys = [
            k for k in eval_reports[f"{present_hevc[0]}_x265_ldp"]["methods"].keys()
            if k != "anchor"
        ]
        # Load reference T-SCOPE v4 reports if present
        ref_by_ds = {d: _load_opt_json(ref_dir / f"eval_{d}_x265_ldp.json") for d in present_hevc}

        row_specs: List[Tuple[str, str, str]] = [("Direct libx265 Anchor", "cur", "anchor")]
        for ak in acc_keys:
            nice = ak.replace("_", " ").title()
            row_specs.append((f"AccMPEG ({nice})", "cur", ak))
        if any(ref_by_ds[d].get("methods", {}).get("official_miccunifi_scope") for d in present_hevc):
            row_specs.append(("Official SCOPE (arXiv '26)", "ref", "official_miccunifi_scope"))
        if any(ref_by_ds[d].get("methods", {}).get("v4_resnet18_iwa") for d in present_hevc):
            row_specs.append(("T-SCOPE IWA (Ours)", "ref", "v4_resnet18_iwa"))
        if any(ref_by_ds[d].get("methods", {}).get("v4_resnet18_full") for d in present_hevc):
            row_specs.append(("T-SCOPE Full (Ours)", "ref", "v4_resnet18_full"))

        for lbl, src_kind, mkey in row_specs:
            m_cells = [f"**{lbl}**"]
            t_cells = [lbl.replace("_", r"\_")]
            for d in present_hevc:
                src_rep = eval_reports[f"{d}_x265_ldp"] if src_kind == "cur" else ref_by_ds[d]
                ment = src_rep.get("methods", {}).get(mkey, {})
                m_cells.append(_fmt_bdbr(ment.get("bdbr_frcnn_ap50"), ment.get("bdbr_frcnn_ap50_ci95"), latex=False))
                m_cells.append(_fmt_bdbr(ment.get("bdbr_yolov8s_ap50"), ment.get("bdbr_yolov8s_ap50_ci95"), latex=False))
                m_cells.append(_fmt_bdbr(ment.get("bdbr_hota"), None, latex=False))
                t_cells.append(_fmt_bdbr(ment.get("bdbr_frcnn_ap50"), None, latex=True))
                t_cells.append(_fmt_bdbr(ment.get("bdbr_yolov8s_ap50"), None, latex=True))
                t_cells.append(_fmt_bdbr(ment.get("bdbr_hota"), None, latex=True))
            md.append("| " + " | ".join(m_cells) + " |")
            tex.append(" & ".join(t_cells) + r" \\")

        tex.extend([r"\bottomrule", r"\end{tabular}%", "}"])
    tex.extend([
        r"\end{table*}",
        "",
        "% BibTeX citation for AccMPEG (MLSys 2022):",
        "% @inproceedings{du2022accmpeg,",
        "%   author    = {Du, Kuntai and Zhang, Qizheng and Arapin, Anton and Wang, Haodong and Xia, Zhengxu and Jiang, Junchen},",
        "%   title     = {AccMPEG: Optimizing Video Encoding for Accurate Video Analytics},",
        "%   booktitle = {Proc. Machine Learning and Systems (MLSys)},",
        "%   volume    = {4},",
        "%   pages     = {450--466},",
        "%   year      = {2022}",
        "% }",
    ])

    # Section 2: H.264 (libx264 LDP) results if evaluated (AccMPEG's original target codec)
    present_avc = [d for d in hevc_ds_order if f"{d}_x264_ldp" in eval_reports and eval_reports[f"{d}_x264_ldp"].get("methods")]
    if present_avc:
        md.extend(["", "## 2. H.264 (`libx264` LDP, `GOP=32`) Evaluation (AccMPEG Native Codec Family)", ""])
        md.append("| Dataset | Method | FG Area % | Tot BDBR FR50 (95% CI) | Tot BDBR YO50 (95% CI) | Tot BDBR HOTA |")
        md.append("| :--- | :--- | ---: | ---: | ---: | ---: |")
        for d in present_avc:
            rep = eval_reports[f"{d}_x264_ldp"]
            for mk, ment in rep["methods"].items():
                fg_s = f"{ment['mean_fg_macroblock_pct']:.1f}%" if "mean_fg_macroblock_pct" in ment else "--"
                md.append(
                    f"| `{d}` ({rep.get('num_clips')}c) | `{mk}` | {fg_s} | "
                    f"{_fmt_bdbr(ment.get('bdbr_frcnn_ap50'), ment.get('bdbr_frcnn_ap50_ci95'))} | "
                    f"{_fmt_bdbr(ment.get('bdbr_yolov8s_ap50'), ment.get('bdbr_yolov8s_ap50_ci95'))} | "
                    f"{_fmt_bdbr(ment.get('bdbr_hota'))} |"
                )

    # Section 3: Anchor Parity Verification
    if parity_checks:
        md.extend(["", "## 3. `anchor_x265` Parity Verification vs. `outputs_v4_multidomain/eval_reports/`", ""])
        md.append("| Benchmark | Checked | Passed | Max bpp Diff | Max FR50 Diff (pp) | Max YO50 Diff (pp) | Max HOTA Diff (pp) |")
        md.append("| :--- | :---: | :---: | ---: | ---: | ---: | ---: |")
        for k, pc in sorted(parity_checks.items()):
            md.append(
                f"| `{k}` | `{pc.get('checked')}` | `{pc.get('passed', '--')}` | "
                f"{pc.get('max_total_bpp_diff', '--')} | {pc.get('max_frcnn_ap50_diff_pp', '--')} | "
                f"{pc.get('max_yolov8s_ap50_diff_pp', '--')} | {pc.get('max_hota_diff_pp', '--')} |"
            )

    (out_dir / "ACCMPEG_V4_REPORT.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    (out_dir / "table_accmpeg_v4.tex").write_text("\n".join(tex) + "\n", encoding="utf-8")
    print(f"[Report] Wrote accmpeg_v4_summary.json, ACCMPEG_V4_REPORT.md, table_accmpeg_v4.tex -> {out_dir}", flush=True)
    return summary


# ======================================================================================
# 6. CLI Entrypoint
# ======================================================================================


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Faithful AccMPEG (MLSys '22) Multi-Domain Training & Evaluation Suite")
    p.add_argument("--mode", type=str, default="train_and_eval", choices=["train", "eval", "train_and_eval"])
    p.add_argument("--output_dir", type=str, default="./outputs_accmpeg_v4")
    p.add_argument("--ref_reports_dir", type=str, default=str(ROOT_DIR / "outputs_v4_multidomain" / "eval_reports"))

    # Dataset roots (auto-discovered under /kaggle/input if omitted)
    p.add_argument("--kaggle_input_root", type=str, default="/kaggle/input")
    p.add_argument("--mot17_root", type=str, default="")
    p.add_argument("--mot20_root", type=str, default="")
    p.add_argument("--kitti_root", type=str, default="")
    p.add_argument("--visdrone_root", type=str, default="")
    p.add_argument("--davis_root", type=str, default="")
    p.add_argument("--ua_detrac_root", type=str, default="")

    # Upstream AccMPEG weights / checkpoints
    p.add_argument("--upstream_repo_dir", type=str, default="/tmp/AccMPEG")
    p.add_argument("--auto_clone_upstream", action="store_true", default=False)
    p.add_argument("--upstream_ssd_ckpt", type=str, default="", help="Path to mb2-ssd-lite-mp-0_686.pth")
    p.add_argument("--upstream_accmpeg_ckpt", type=str, default="", help="Optional official COCO AccMPEG .pth.best to evaluate alongside")
    p.add_argument("--ckpt", type=str, default="", help="Trained AccModel checkpoint path (for --mode eval)")
    p.add_argument("--init_torchvision_backbone", action="store_true", default=True)
    p.add_argument("--no_init_torchvision_backbone", dest="init_torchvision_backbone", action="store_false")

    # Training hyperparameters
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--backbone_lr_mult", type=float, default=0.1)
    p.add_argument("--freeze_backbone", action="store_true", default=False)
    p.add_argument("--train_frames", type=int, default=1600)
    p.add_argument("--val_frames", type=int, default=240)
    p.add_argument("--accgrad_mode", type=str, default="paper_loss_grad", choices=["paper_loss_grad", "score_grad"])
    p.add_argument("--accgrad_conf_thresh", type=float, default=0.3)
    p.add_argument("--accgrad_thresh", type=float, default=0.1)
    p.add_argument("--loss_mode", type=str, default="weighted_ce", choices=["weighted_ce", "multi_thresh_ce"])
    p.add_argument("--pos_weight", type=float, default=2.0)
    p.add_argument("--accgrad_cache", type=str, default="")
    p.add_argument("--save_accgrad_cache", action="store_true", default=True)
    p.add_argument("--rebuild_accgrad_cache", action="store_true", default=False)
    p.add_argument("--seed", type=int, default=2026)

    # AccMPEG inference & addroi mapping parameters
    p.add_argument("--bound", type=float, default=ACCMPEG_DEFAULT_BOUND)
    p.add_argument("--smooth_frames", type=int, default=ACCMPEG_DEFAULT_SMOOTH_FRAMES)
    p.add_argument("--conv_size", type=int, default=ACCMPEG_DEFAULT_CONV_SIZE)
    p.add_argument("--morph_postprocess", action="store_true", default=False)
    p.add_argument("--bg_delta_qp", type=float, default=HYBRID_ADDROI_MAX_DQP)
    p.add_argument("--high_qp", type=int, default=ACCMPEG_DEFAULT_HIGH_QP)
    p.add_argument("--low_qp", type=int, default=ACCMPEG_DEFAULT_LOW_QP)
    p.add_argument("--include_bidir10", action="store_true", default=True)
    p.add_argument("--no_bidir10", dest="include_bidir10", action="store_false")

    # Evaluation protocol parameters
    p.add_argument("--datasets", nargs="+", default=["mot17", "mot20", "visdrone", "kitti_val"])
    p.add_argument("--codecs", nargs="+", default=["x265_ldp"])
    p.add_argument("--eval_x264", action="store_true", default=False, help="Convenience flag appending x264_ldp to --codecs")
    p.add_argument("--crfs", nargs="+", type=int, default=list(CRFS))
    p.add_argument("--gop_len", type=int, default=EVAL_GOP_LEN)
    p.add_argument("--img_h", type=int, default=IMG_H)
    p.add_argument("--img_w", type=int, default=IMG_W)
    p.add_argument("--max_clips", type=int, default=0, help="Global override >0 caps every dataset (0 = exact v4 defaults)")
    p.add_argument("--bootstrap_resamples", type=int, default=10000)
    p.add_argument("--include_yolov8s", action="store_true", default=True)
    p.add_argument("--no_yolov8s", dest="include_yolov8s", action="store_false")
    p.add_argument("--skip_tracking", action="store_true", default=False)
    p.add_argument("--skip_existing", action="store_true", default=False)
    p.add_argument("--preset", type=str, default="medium")
    p.add_argument("--allow_synthetic_smoke", action="store_true", default=False)
    p.add_argument("--no_pretrained_teacher", action="store_true", default=False)
    return p


def main(argv: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    codecs_to_run = list(dict.fromkeys(list(args.codecs) + (["x264_ldp"] if args.eval_x264 else [])))
    roots = discover_v4_dataset_roots(
        search_root=Path(args.kaggle_input_root),
        explicit={
            "mot17": args.mot17_root,
            "mot20": args.mot20_root,
            "kitti": args.kitti_root,
            "visdrone": args.visdrone_root,
            "davis": args.davis_root,
            "ua_detrac": args.ua_detrac_root,
        },
    )
    print(f"[Setup] Device={device} | Codecs={codecs_to_run} | Roots={ {k: str(v) if v else None for k, v in roots.items()} }", flush=True)

    upstream_info = ensure_upstream_accmpeg_repo(
        Path(args.upstream_repo_dir), auto_clone=bool(args.auto_clone_upstream)
    )

    train_meta: Optional[Dict[str, Any]] = None
    trained_model: Optional[AccModel] = None

    if args.mode in ("train", "train_and_eval"):
        trained_model, ckpt_path, train_meta = train_accmpeg_multidomain(
            args, roots, device, upstream_info=upstream_info
        )
        print(f"[Train] Finished -> {ckpt_path}", flush=True)

    if args.mode == "train":
        summary = generate_accmpeg_reports(out_dir, {}, train_meta=train_meta)
        return summary

    # Load model for evaluation
    if trained_model is None:
        trained_model = AccModel(tile_size=ACCMPEG_TILE_SIZE).to(device)
        if args.ckpt and Path(args.ckpt).is_file():
            trained_model.load_upstream_accmpeg_checkpoint(args.ckpt)
            print(f"[Eval] Loaded trained AccModel from {args.ckpt}", flush=True)
        elif not args.allow_synthetic_smoke:
            raise RuntimeError("--mode eval requires --ckpt pointing to a trained AccModel checkpoint.")
    trained_model.eval()

    variant_specs: List[Dict[str, Any]] = [
        {
            "name": "accmpeg_nonneg",
            "model": trained_model,
            "qp_mode": "nonneg",
            "bound": float(args.bound),
            "smooth_frames": int(args.smooth_frames),
            "conv_size": int(args.conv_size),
            "morph_postprocess": bool(args.morph_postprocess),
            "bg_delta_qp": float(args.bg_delta_qp),
            "high_qp": int(args.high_qp),
            "low_qp": int(args.low_qp),
        }
    ]
    if args.include_bidir10:
        variant_specs.append(
            {
                "name": "accmpeg_bidir10",
                "model": trained_model,
                "qp_mode": "bidir_gap10",
                "bound": float(args.bound),
                "smooth_frames": int(args.smooth_frames),
                "conv_size": int(args.conv_size),
                "morph_postprocess": bool(args.morph_postprocess),
                "bg_delta_qp": float(args.bg_delta_qp),
                "high_qp": int(args.high_qp),
                "low_qp": int(args.low_qp),
            }
        )

    up_ckpt_path = args.upstream_accmpeg_ckpt or upstream_info.get("upstream_ckpt", "")
    if up_ckpt_path and Path(up_ckpt_path).is_file():
        up_model = AccModel(tile_size=ACCMPEG_TILE_SIZE, pretrained_accmpeg_path=up_ckpt_path).to(device)
        up_model.eval()
        variant_specs.append(
            {
                "name": "accmpeg_upstream_coco",
                "model": up_model,
                "qp_mode": "nonneg",
                "bound": float(args.bound),
                "smooth_frames": int(args.smooth_frames),
                "conv_size": int(args.conv_size),
                "morph_postprocess": bool(args.morph_postprocess),
                "bg_delta_qp": float(args.bg_delta_qp),
                "high_qp": int(args.high_qp),
                "low_qp": int(args.low_qp),
            }
        )
        print(f"[Eval] Registered official upstream COCO checkpoint: {up_ckpt_path}", flush=True)

    fpn_teacher_eval = FrozenFPNDetectorTeacher(
        pretrained=not getattr(args, "no_pretrained_teacher", False),
        use_yolov8s=bool(args.include_yolov8s and not getattr(args, "no_pretrained_teacher", False)),
    ).to(device)
    codec = HybridX265STE(preset=args.preset, gop_len=int(args.gop_len), bframes=0, use_real_x265_in_forward=False).to(device)
    img_hw = (int(args.img_h), int(args.img_w))
    ref_dir = Path(args.ref_reports_dir)

    eval_reports: Dict[str, Dict[str, Any]] = {}
    root_key_map = {
        "mot17": "mot17",
        "mot20": "mot20",
        "visdrone": "visdrone",
        "kitti_val": "kitti",
        "ua_detrac": "ua_detrac",
    }

    for cname in codecs_to_run:
        if cname not in CODEC_SPECS:
            raise ValueError(f"Unsupported codec {cname!r}; expected one of {list(CODEC_SPECS)}")
        for ds_key in args.datasets:
            if ds_key not in DATASET_SPECS:
                raise ValueError(f"Unsupported dataset {ds_key!r}; expected one of {list(DATASET_SPECS)}")
            rep_key = f"{ds_key}_{cname}"
            out_json = out_dir / f"eval_accmpeg_{rep_key}.json"
            if args.skip_existing and out_json.is_file():
                eval_reports[rep_key] = json.loads(out_json.read_text(encoding="utf-8"))
                print(f"[Eval] Loaded cached report {out_json}", flush=True)
                continue

            dspec = DATASET_SPECS[ds_key]
            rpath = roots.get(root_key_map[ds_key])
            eff_max = int(args.max_clips) if int(args.max_clips) > 0 else int(dspec["default_max_clips"])

            if rpath is not None and rpath.exists():
                ds_obj: Dataset = RealVCMVideoDataset(
                    data_root=str(rpath),
                    shard_id=0,
                    num_shards=1,
                    clip_len=int(args.gop_len),
                    stride=int(args.gop_len),
                    img_size=img_hw,
                    is_train=False,
                    enforce_disjoint_split=True,
                    split=dspec["split"],
                    dataset_filter=dspec["filter"],
                    truncate_boxes=True,
                )
            elif args.allow_synthetic_smoke:
                ds_obj = _SyntheticAccMPEGDataset(
                    num_clips=max(2, eff_max or 2),
                    clip_len=int(args.gop_len),
                    img_hw=img_hw,
                    seed=int(args.seed) + 1000,
                )
            else:
                print(f"[Eval] Skipping {ds_key}/{cname}: dataset root not mounted.", flush=True)
                continue

            rep = evaluate_accmpeg_on_dataset(
                dataset_name=ds_key,
                dataset=ds_obj,
                allowed_coco=dspec["allowed_coco"],
                variant_specs=variant_specs,
                codec_name=cname,
                codec=codec,
                fpn_teacher=fpn_teacher_eval,
                device=device,
                crfs=args.crfs,
                gop_len=int(args.gop_len),
                max_clips=eff_max,
                bootstrap_resamples=int(args.bootstrap_resamples),
                run_tracking=not bool(args.skip_tracking),
                require_real_detector=not bool(args.no_pretrained_teacher),
                ref_reports_dir=ref_dir,
            )
            out_json.write_text(json.dumps(rep, indent=2), encoding="utf-8")
            eval_reports[rep_key] = rep
            print(f"[Eval] Saved {out_json}", flush=True)

    complexity = profile_accmpeg_complexity(
        trained_model, codec, device, img_hw=img_hw, gop_len=int(args.gop_len), smooth_frames=int(args.smooth_frames)
    )
    summary = generate_accmpeg_reports(
        out_dir,
        eval_reports,
        train_meta=train_meta,
        complexity=complexity,
        ref_reports_dir=ref_dir,
    )
    return summary


if __name__ == "__main__":
    main()
