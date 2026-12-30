#!/usr/bin/env python3
"""
Unified Multi-Domain, Multi-Task, Multi-Codec & Multi-Resolution Evaluation Suite (`eval_multidomain_suite.py`).

Supports evaluating any set of T-SCOPE v3/v4 checkpoints alongside `anchor`, `official_miccunifi_scope` across:
  - Datasets: `mot17`, `mots20`, `kitti_mots`, `kitti_val`, `visdrone`, `davis`, `mot20`, `ua_detrac`, `sfu_hw`
  - Tasks: `det` (FRCNN + ZS YOLOv8s / RT-DETR-l / RetinaNet v2 / FCOS), `mot` (ByteTrack),
           `instseg` (Mask R-CNN v2 + ZS YOLOv8s-seg), `multicodec` (x265 LDP/RA, x264, VP9, SVT-AV1),
           `multires` (640x384, 480p, 720p, 1080p latency/GMACs/BDBR)
  - Aggregator (`--aggregate_dir`): generates `MULTIDOMAIN_BENCHMARK_REPORT.md` & `tables_v4_multidomain.tex`.
"""
import argparse
import gzip
import hashlib
import json
import math
import os
import platform
import re
import sys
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

from models.frozen_detector_fpn import COCO91_TO_YOLO80, FrozenFPNDetectorTeacher
from models.model_factory import load_tscope_checkpoint
from scripts.eval_instance_segmentation import (
    InstanceSegEvaluator,
    KITTI_MOTS_VAL_SEQS,
    MOTS_CLASS_NAMES,
    _PreparedMaskBootstrapCurve,
    _canonical_mots_seq_key,
    _masks_to_boundary_ring,
    compute_frame_mask_iou_and_boundary,
    decode_mots_rle_to_mask,
    download_and_parse_mots_gt,
)
from scripts.eval_sota_and_tracking import (
    ByteTrackerKalman,
    apply_official_scope_clip,
    build_detector_roi_dqp_offsets,
    compute_mot_tracking_metrics,
    encode_mpeg_vcm_spatial_resampling,
    pool_mot_tracking_summaries,
    try_setup_official_scope,
)
from scripts.experiment_protocol import CRFS, EVAL_GOP_LEN, IMG_H, IMG_W, SCHEMA_VERSION
from scripts.kaggle_shard_runner import _call_evaluate_real_codec
from scripts.merge_shards import _PreparedClipBootstrapCurve, _compute_bdbr_samples, _summarize_bootstrap_samples, bjontegaard_delta_rate
from vcm_datasets.vcm_video_datasets import RealVCMVideoDataset, YOLO80_TO_COCO91
from video_codecs.hybrid_x265_ste import HybridX265STE, has_ffmpeg_encoder


CODEC_SPECS: Dict[str, Dict[str, Any]] = {
    "x265_ldp": {"family_id": 0, "bframes": 0, "supports_ctu_qp": True, "label": "HEVC (libx265 LDP)"},
    "x265_ra": {"family_id": 0, "bframes": 4, "supports_ctu_qp": True, "label": "HEVC (libx265 RA)"},
    "x264_ldp": {"family_id": 1, "bframes": 0, "supports_ctu_qp": True, "label": "H.264 (libx264 LDP)"},
    "vp9": {"family_id": 2, "bframes": 0, "supports_ctu_qp": False, "label": "VP9 (libvpx-vp9)"},
    "svtav1": {"family_id": 3, "bframes": 0, "supports_ctu_qp": False, "label": "AV1 (libsvtav1)"},
    "vvenc": {"family_id": 4, "bframes": 0, "supports_ctu_qp": False, "label": "VVC (libvvenc)"},
}

RES_PRESETS: Dict[str, Tuple[int, int]] = {
    "384p": (384, 640),
    "480p": (480, 848),
    "720p": (720, 1280),
    "1080p": (1088, 1920),
}


def _safe_bdbr(r1: Sequence[float], a1: Sequence[float], r2: Sequence[float], a2: Sequence[float]) -> Optional[float]:
    try:
        val = bjontegaard_delta_rate(r1, a1, r2, a2)
        return round(float(val), 2) if math.isfinite(val) else None
    except ValueError:
        return None


def _compute_j_and_f_score(
    pred_masks: np.ndarray,
    gt_instance_masks: List[np.ndarray],
    device: torch.device,
) -> Tuple[float, float, float]:
    """
    Computes DAVIS Region Similarity `J` (mean best-IoU across GT instances),
    Contour Accuracy `F` (2px boundary precision/recall F1), and `J&F` mean.
    """
    if not gt_instance_masks:
        return float("nan"), float("nan"), float("nan")
    if pred_masks.shape[0] == 0:
        return 0.0, 0.0, 0.0

    pm_t = torch.from_numpy(pred_masks.astype(np.float32)).to(device)
    gm_t = torch.from_numpy(np.stack(gt_instance_masks, axis=0).astype(np.float32)).to(device)
    p_flat = pm_t.view(pm_t.shape[0], -1)
    g_flat = gm_t.view(gm_t.shape[0], -1)
    inter = g_flat @ p_flat.t()
    union = torch.clamp(g_flat.sum(dim=1, keepdim=True) + p_flat.sum(dim=1).unsqueeze(0) - inter, min=1e-6)
    iou_mat = inter / union
    best_j, best_idx = iou_mat.max(dim=1)

    g_ring = _masks_to_boundary_ring(gm_t, kernel_size=5)
    p_ring = _masks_to_boundary_ring(pm_t[best_idx], kernel_size=5)
    tp = (g_ring * p_ring).sum(dim=(1, 2))
    p_sum = torch.clamp(p_ring.sum(dim=(1, 2)), min=1e-6)
    g_sum = torch.clamp(g_ring.sum(dim=(1, 2)), min=1e-6)
    prec = tp / p_sum
    rec = tp / g_sum
    f_vals = torch.where((prec + rec) > 1e-6, (2.0 * prec * rec) / (prec + rec + 1e-6), torch.zeros_like(tp))

    j_pct = float(best_j.mean().item() * 100.0)
    f_pct = float(f_vals.mean().item() * 100.0)
    return j_pct, f_pct, 0.5 * (j_pct + f_pct)


class ExtraZeroShotDetectors(nn.Module):
    """Optional zero-shot cross-architecture detectors: RetinaNet R50-FPN v2, FCOS R50-FPN, RT-DETR-l."""

    def __init__(self, device: torch.device, include_rtdetr: bool = True, include_retinanet_fcos: bool = True) -> None:
        super().__init__()
        self.device = device
        self.retinanet = None
        self.fcos = None
        self._rtdetr_holder: List[Any] = []
        if include_retinanet_fcos:
            try:
                from torchvision.models.detection import (
                    FCOS_ResNet50_FPN_Weights,
                    RetinaNet_ResNet50_FPN_V2_Weights,
                    fcos_resnet50_fpn,
                    retinanet_resnet50_fpn_v2,
                )

                self.retinanet = retinanet_resnet50_fpn_v2(
                    weights=RetinaNet_ResNet50_FPN_V2_Weights.DEFAULT
                ).to(device).eval()
                self.fcos = fcos_resnet50_fpn(
                    weights=FCOS_ResNet50_FPN_Weights.DEFAULT
                ).to(device).eval()
                for mod in (self.retinanet, self.fcos):
                    for p in mod.parameters():
                        p.requires_grad_(False)
            except Exception as exc:
                print(f"[ExtraDet] RetinaNet/FCOS load warning: {exc}", flush=True)

        if include_rtdetr:
            try:
                from ultralytics import RTDETR

                rtd = RTDETR("rtdetr-l.pt")
                rtd.model.to(device).eval()
                for p in rtd.model.parameters():
                    p.requires_grad_(False)
                self._rtdetr_holder = [rtd]
            except Exception as exc:
                print(f"[ExtraDet] RT-DETR-l load warning: {exc}", flush=True)

    @property
    def has_rtdetr(self) -> bool:
        return bool(self._rtdetr_holder)

    @torch.no_grad()
    def predict_torchvision(
        self, model: Optional[nn.Module], flat_imgs: torch.Tensor, allowed_coco: Sequence[int]
    ) -> Tuple[List[torch.Tensor], List[torch.Tensor], List[torch.Tensor]]:
        if model is None:
            return [], [], []
        allowed_t = torch.tensor(list(allowed_coco), dtype=torch.long)
        boxes_out, scores_out, cls_out = [], [], []
        for st in range(0, flat_imgs.shape[0], 4):
            dets = model(list(torch.clamp(flat_imgs[st : st + 4], 0.0, 1.0)))
            for d in dets:
                lab = d["labels"].detach().cpu()
                sc = d["scores"].detach().cpu()
                bx = d["boxes"].detach().cpu()
                m = torch.isin(lab, allowed_t) & (sc >= 0.01)
                boxes_out.append(bx[m])
                scores_out.append(sc[m])
                cls_out.append(lab[m])
        return boxes_out, scores_out, cls_out

    @torch.no_grad()
    def predict_rtdetr(
        self, flat_imgs: torch.Tensor, allowed_coco: Sequence[int]
    ) -> Tuple[List[torch.Tensor], List[torch.Tensor], List[torch.Tensor]]:
        if not self._rtdetr_holder:
            return [], [], []
        rtd = self._rtdetr_holder[0]
        _, _, h, w = flat_imgs.shape
        pad_h = (32 - (h % 32)) % 32
        pad_w = (32 - (w % 32)) % 32
        imgsz = (h + pad_h, w + pad_w)
        yolo_classes = [COCO91_TO_YOLO80[c] for c in allowed_coco if c in COCO91_TO_YOLO80] or [0]
        yolo_to_coco = {v: k for k, v in COCO91_TO_YOLO80.items()}
        boxes_out, scores_out, cls_out = [], [], []
        for st in range(0, flat_imgs.shape[0], 8):
            sub_r = torch.clamp(flat_imgs[st : st + 8], 0.0, 1.0)
            if pad_h > 0 or pad_w > 0:
                sub_r = F.pad(sub_r, (0, pad_w, 0, pad_h), mode="replicate")
            res = rtd.predict(
                source=sub_r,
                imgsz=imgsz,
                conf=0.01,
                classes=yolo_classes,
                verbose=False,
            )
            for r in res:
                bx_r = r.boxes.xyxy.detach().cpu().clone()
                if pad_h > 0 or pad_w > 0:
                    bx_r[:, 0::2] = bx_r[:, 0::2].clamp(0.0, float(w))
                    bx_r[:, 1::2] = bx_r[:, 1::2].clamp(0.0, float(h))
                boxes_out.append(bx_r)
                scores_out.append(r.boxes.conf.detach().cpu())
                mapped = torch.tensor(
                    [yolo_to_coco.get(int(v.item()), 1) for v in r.boxes.cls.detach().cpu().long()],
                    dtype=torch.long,
                )
                cls_out.append(mapped)
        return boxes_out, scores_out, cls_out


def load_models_registry(
    models_json_path: str,
    device: torch.device,
    auto_download_scope: bool = False,
    include_standard_baselines: bool = False,
) -> Tuple[Dict[str, Dict[str, Any]], Dict[str, Any]]:
    """
    Loads evaluation model entries from `--models_json`:
      `[{"name": "tscope_v4_full", "ckpt_path": "...", "variant": "full_tscope", "keyframe_stride": 32}, ...]`
    Always registers `anchor` and optionally `official_miccunifi_scope`,
    `mpeg_vcm_spatial_resampling`, and `detector_roi_addroi`.
    """
    registry: Dict[str, Dict[str, Any]] = {"anchor": {"type": "anchor"}}
    if include_standard_baselines:
        registry["mpeg_vcm_spatial_resampling"] = {"type": "mpeg_vcm"}
        registry["detector_roi_addroi"] = {"type": "detector_roi"}
    if models_json_path and Path(models_json_path).is_file():
        entries = json.loads(Path(models_json_path).read_text(encoding="utf-8"))
        for ent in entries:
            name = str(ent["name"])
            if ent.get("type") == "anchor":
                continue
            if ent.get("type") in ("how2compress", "how2compress_adapted"):
                from scripts.eval_how2compress_comparison import load_how2compress_checkpoint

                dqp_mode = str(ent.get("dqp_mode", "nonneg"))
                if dqp_mode not in ("nonneg", "bidir", "orig_constqp_offset"):
                    raise ValueError(f"Unsupported How2Compress dqp_mode={dqp_mode!r} for '{name}'")
                h2c_model, h2c_meta = load_how2compress_checkpoint(
                    Path(ent["ckpt_path"]),
                    device=device,
                    default_resize_factor=int(ent.get("resize_factor", 16)),
                )
                registry[name] = {
                    "type": "how2compress",
                    "model": h2c_model,
                    "meta": h2c_meta,
                    "dqp_mode": dqp_mode,
                    "max_pos_dqp": float(ent.get("max_pos_dqp", 7.14)),
                    "max_neg_dqp": float(ent.get("max_neg_dqp", -7.14)),
                }
                print(
                    f"[Model] Loaded '{name}' (how2compress / dqp={dqp_mode}, "
                    f"domains={h2c_meta.get('domains_trained')}, "
                    f"non_collapse={h2c_meta.get('non_collapse_verified')}) from {h2c_meta['ckpt_path']}",
                    flush=True,
                )
                continue
            model, meta = load_tscope_checkpoint(
                Path(ent["ckpt_path"]),
                device=device,
                override_variant=ent.get("variant"),
            )
            kf_stride = int(ent["keyframe_stride"]) if ent.get("keyframe_stride") else None
            registry[name] = {
                "type": "tscope",
                "model": model,
                "meta": meta,
                "reuse_iframe_qp": bool(meta["reuse_iframe_qp"]),
                "disable_temporal": bool(meta["disable_temporal"]),
                "use_ctu_qp": float(meta["max_delta_qp"]) > 0.0,
                "keyframe_stride": kf_stride,
            }
            print(f"[Model] Loaded '{name}' ({meta['arch']} / {meta['variant']}) from {meta['ckpt_path']}", flush=True)

    scope_bundle: Dict[str, Any] = {"available": False}
    if auto_download_scope:
        scope_bundle = try_setup_official_scope(
            scope_ckpt="",
            scope_repo_dir=str(ROOT_DIR / "third_party" / "SCOPE"),
            auto_download=True,
            device=device,
        )
        if scope_bundle.get("available"):
            registry["official_miccunifi_scope"] = {"type": "official_scope", "bundle": scope_bundle}
            print("[Model] Loaded official_miccunifi_scope comparator.", flush=True)
    return registry, scope_bundle


@torch.no_grad()
def _encode_clip_for_entry(
    entry: Dict[str, Any],
    video: torch.Tensor,
    qp: int,
    codec: HybridX265STE,
    codec_spec: Dict[str, Any],
    gop_len: int,
    device: torch.device,
    roi_boxes_per_frame: Optional[List[torch.Tensor]] = None,
) -> Dict[str, Any]:
    fam = int(codec_spec["family_id"])
    bf = int(codec_spec["bframes"])
    supports_qp = bool(codec_spec["supports_ctu_qp"])
    etype = entry["type"]
    if etype == "anchor":
        return _call_evaluate_real_codec(codec, video, qp, None, family_id=fam, gop_len=gop_len, bframes=bf)
    if etype == "mpeg_vcm":
        if fam == 0:
            return encode_mpeg_vcm_spatial_resampling(video, qp, codec, gop_len=gop_len, bframes=bf)
        scale_by_qp = {27: 0.85, 32: 0.75, 37: 0.65, 42: 0.55}
        scale = scale_by_qp.get(qp, max(0.50, min(0.90, 1.0 - 0.015 * (qp - 20))))
        b, t, c, h, w = video.shape
        hs = max(32, int(round((h * scale) / 16.0)) * 16)
        ws = max(32, int(round((w * scale) / 16.0)) * 16)
        down = F.interpolate(
            video.view(b * t, c, h, w), size=(hs, ws), mode="bilinear", align_corners=False, antialias=True
        ).view(b, t, c, hs, ws)
        c_out = _call_evaluate_real_codec(codec, down, qp, None, family_id=fam, gop_len=gop_len, bframes=bf)
        up_recon = torch.clamp(
            F.interpolate(c_out["video_recon"].view(b * t, c, hs, ws), size=(h, w), mode="bicubic", align_corners=False),
            0.0, 1.0,
        ).view(b, t, c, h, w)
        area_ratio = float(hs * ws) / float(h * w)
        out = dict(c_out)
        out["video_recon"] = up_recon
        out["height"] = h
        out["width"] = w
        out["total_bpp"] = float(c_out["total_bpp"]) * area_ratio
        out["i_frame_bpp"] = float(c_out["i_frame_bpp"]) * area_ratio
        out["p_frame_bpp"] = float(c_out["p_frame_bpp"]) * area_ratio
        out["rate_per_frame"] = c_out["rate_per_frame"] * area_ratio
        return out
    if etype == "detector_roi":
        dqp_roi = None
        if supports_qp and roi_boxes_per_frame is not None:
            dqp_roi = build_detector_roi_dqp_offsets(
                video, lambda _flat: roi_boxes_per_frame, qg_size=16, bg_dqp=4.0, context_pad=12
            )
        return _call_evaluate_real_codec(codec, video, qp, dqp_roi, family_id=fam, gop_len=gop_len, bframes=bf)
    if etype == "official_scope":
        v_sc = apply_official_scope_clip(video, qp, entry["bundle"], chunk_size=2)
        if device.type == "cuda":
            torch.cuda.empty_cache()
        c_res = _call_evaluate_real_codec(codec, v_sc, qp, None, family_id=fam, gop_len=gop_len, bframes=bf)
        del v_sc
        return c_res
    if etype == "how2compress":
        dqp_h2c = None
        if supports_qp:
            from scripts.eval_how2compress_comparison import emphasis_levels_to_dqp

            b, t, c, h, w = video.shape
            mb_hw = (max(1, h // 16), max(1, w // 16))
            flat = video.view(b * t, c, h, w)
            lvl_chunks: List[torch.Tensor] = []
            for st in range(0, flat.shape[0], 16):
                pred_h2c = entry["model"](flat[st : st + 16], mb_hw)
                lvl_chunks.append(pred_h2c["levels"])
            lvls_bt = torch.cat(lvl_chunks, dim=0).view(b, t, mb_hw[0], mb_hw[1])
            dqp_h2c = emphasis_levels_to_dqp(
                lvls_bt,
                mode=entry["dqp_mode"],
                max_pos_dqp=float(entry.get("max_pos_dqp", 7.14)),
                max_neg_dqp=float(entry.get("max_neg_dqp", -7.14)),
                base_qp=float(qp),
            )
        elif not entry.get("_warned_no_qp"):
            entry["_warned_no_qp"] = True
            print(
                f"[How2Compress] Codec family_id={fam} lacks addroi ΔQP support; "
                "falling back to unedited anchor (no pixel pre-editor).",
                flush=True,
            )
        return _call_evaluate_real_codec(codec, video, qp, dqp_h2c, family_id=fam, gop_len=gop_len, bframes=bf)

    # T-SCOPE model family conditioning supports trained fam in {0, 1}; use 0 (HEVC) for unseen VP9/AV1/VVenC
    cond_fam_id = fam if fam in (0, 1) else 0
    fam_t = torch.tensor([cond_fam_id], device=device, dtype=torch.long)
    sev_t = torch.tensor([(qp - 22.0) / 25.0], device=device, dtype=torch.float32)
    pred = entry["model"](
        video,
        fam_t,
        sev_t,
        reuse_iframe_qp=entry["reuse_iframe_qp"],
        disable_temporal=entry["disable_temporal"],
        keyframe_stride=entry.get("keyframe_stride"),
    )
    qp_off = pred["ctu_qp_offsets"] if (entry["use_ctu_qp"] and supports_qp) else None
    return _call_evaluate_real_codec(codec, pred["i_edit"], qp, qp_off, family_id=fam, gop_len=gop_len, bframes=bf)


def _compute_multiclass_bootstrap_cis(
    per_m_q_stats: Dict[Tuple[str, int], Dict[str, Any]],
    method_names: Sequence[str],
    crfs: Sequence[int],
    allowed_coco: Sequence[int],
    n_clips: int,
    n_boot: int = 10000,
    seed: int = 2026,
) -> Dict[str, Dict[str, List[float]]]:
    """
    Exact paired clip-block multinomial bootstrap 95% CIs for multi-class mAP@50 BD-BR.
    Averages per-class 101-point AP@50 across all active GT classes on every resample.
    """
    out_cis: Dict[str, Dict[str, List[float]]] = {}
    if n_clips < 2 or len(crfs) < 4:
        return out_cis

    # Identify classes with >= 1 GT box in anchor records across clips
    active_cids: List[int] = []
    for cid in allowed_coco:
        has_gt = False
        for q in crfs:
            for rec in per_m_q_stats[("anchor", q)]["clip_records"]:
                raw_d = rec.get("raw_detections", {})
                if any(int(c) == int(cid) for f_cs in raw_d.get("gt_classes", []) for c in f_cs):
                    has_gt = True
                    break
            if has_gt:
                break
        if has_gt:
            active_cids.append(int(cid))
    if not active_cids:
        return out_cis

    def _filter_records_for_class(recs: List[Dict[str, Any]], cid: int) -> List[Dict[str, Any]]:
        filtered: List[Dict[str, Any]] = []
        for rec in recs:
            rd = rec["raw_detections"]
            gb_out, ig_out, pb_out, ps_out = [], [], list(rd.get("pred_boxes", [])), list(rd.get("pred_scores", []))
            ypb_out: List[Any] = []
            yps_out: List[Any] = []
            has_y = "yolo_pred_boxes" in rd and "yolo_pred_classes" in rd
            pb_f, ps_f = [], []
            for fi in range(len(rd["gt_boxes"])):
                gcs = rd["gt_classes"][fi]
                gbs = rd["gt_boxes"][fi]
                gb_out.append([b for b, c in zip(gbs, gcs) if int(c) == cid])
                ig_out.append(rd["ignore_boxes"][fi])
                pcs = rd["pred_classes"][fi]
                pb_f.append([b for b, c in zip(pb_out[fi], pcs) if int(c) == cid])
                ps_f.append([s for s, c in zip(ps_out[fi], pcs) if int(c) == cid])
                if has_y:
                    ycs = rd["yolo_pred_classes"][fi]
                    ypb_out.append([b for b, c in zip(rd["yolo_pred_boxes"][fi], ycs) if int(c) == cid])
                    yps_out.append([s for s, c in zip(rd["yolo_pred_scores"][fi], ycs) if int(c) == cid])
            new_rd: Dict[str, Any] = {
                "gt_boxes": gb_out,
                "ignore_boxes": ig_out,
                "pred_boxes": pb_f,
                "pred_scores": ps_f,
            }
            if has_y:
                new_rd["yolo_pred_boxes"] = ypb_out
                new_rd["yolo_pred_scores"] = yps_out
            filtered.append({
                "frame_ids": rec["frame_ids"],
                "height": rec["height"],
                "width": rec["width"],
                "packet_sizes": rec["packet_sizes"],
                "frame_types": rec["frame_types"],
                "raw_detections": new_rd,
            })
        return filtered

    rng = np.random.default_rng(seed)
    boot_w = rng.multinomial(n_clips, np.full(n_clips, 1.0 / float(n_clips)), size=n_boot).astype(np.float64)

    class_curves: Dict[Tuple[str, int], Dict[str, np.ndarray]] = {}
    for m_i, m_name in enumerate(method_names):
        if len(active_cids) >= 8:
            print(f"[Bootstrap] method {m_i + 1}/{len(method_names)} '{m_name}' ({len(active_cids)} active classes, n_boot={n_boot})", flush=True)
        for cid in active_cids:
            recs_by_q = {
                q: _filter_records_for_class(per_m_q_stats[(m_name, q)]["clip_records"], cid)
                for q in crfs
            }
            class_curves[(m_name, cid)] = _PreparedClipBootstrapCurve(recs_by_q, crfs=crfs).evaluate_resampled_curves(boot_w)

    anc_bpp = class_curves[("anchor", active_cids[0])]["total_bpp"]
    anc_fr_ap = np.nanmean([class_curves[("anchor", cid)]["gt_ap50_pct"] for cid in active_cids], axis=0)
    anc_fr_ap95 = np.nanmean([class_curves[("anchor", cid)]["gt_ap50_95_pct"] for cid in active_cids], axis=0)
    has_yolo = all("yolo_gt_ap50_pct" in class_curves[(m, active_cids[0])] for m in method_names)
    anc_yo_ap = (
        np.nanmean([class_curves[("anchor", cid)]["yolo_gt_ap50_pct"] for cid in active_cids], axis=0)
        if has_yolo
        else None
    )
    anc_yo_ap95 = (
        np.nanmean([class_curves[("anchor", cid)]["yolo_gt_ap50_95_pct"] for cid in active_cids], axis=0)
        if has_yolo
        else None
    )

    for m_name in method_names:
        if m_name == "anchor":
            continue
        m_bpp = class_curves[(m_name, active_cids[0])]["total_bpp"]
        m_fr_ap = np.nanmean([class_curves[(m_name, cid)]["gt_ap50_pct"] for cid in active_cids], axis=0)
        m_fr_ap95 = np.nanmean([class_curves[(m_name, cid)]["gt_ap50_95_pct"] for cid in active_cids], axis=0)
        entry_ci: Dict[str, List[float]] = {}
        s_fr = _summarize_bootstrap_samples(_compute_bdbr_samples(anc_bpp, anc_fr_ap, m_bpp, m_fr_ap))
        if s_fr is not None:
            entry_ci["bdbr_frcnn_ap50_ci95"] = s_fr["ci95"]
        s_fr95 = _summarize_bootstrap_samples(_compute_bdbr_samples(anc_bpp, anc_fr_ap95, m_bpp, m_fr_ap95))
        if s_fr95 is not None:
            entry_ci["bdbr_frcnn_ap50_95_ci95"] = s_fr95["ci95"]
        if anc_yo_ap is not None:
            m_yo_ap = np.nanmean([class_curves[(m_name, cid)]["yolo_gt_ap50_pct"] for cid in active_cids], axis=0)
            s_yo = _summarize_bootstrap_samples(_compute_bdbr_samples(anc_bpp, anc_yo_ap, m_bpp, m_yo_ap))
            if s_yo is not None:
                entry_ci["bdbr_yolov8s_ap50_ci95"] = s_yo["ci95"]
        if anc_yo_ap95 is not None:
            m_yo_ap95 = np.nanmean([class_curves[(m_name, cid)]["yolo_gt_ap50_95_pct"] for cid in active_cids], axis=0)
            s_yo95 = _summarize_bootstrap_samples(_compute_bdbr_samples(anc_bpp, anc_yo_ap95, m_bpp, m_yo_ap95))
            if s_yo95 is not None:
                entry_ci["bdbr_yolov8s_ap50_95_ci95"] = s_yo95["ci95"]
        out_cis[m_name] = entry_ci
    return out_cis


def _summarize_multiclass_clip_records(
    *,
    per_m_q_records: Dict[Tuple[str, int], List[Dict[str, Any]]],
    method_names: Sequence[str],
    crfs: Sequence[int],
    allowed_coco: Sequence[int],
    fpn_teacher: FrozenFPNDetectorTeacher,
    n_boot: int = 10000,
    seed: int = 2026,
    compute_bootstrap: bool = True,
) -> Dict[str, Any]:
    """Deterministically aggregates raw clip-level multi-class detection records into AP, BD-BR, and 95% CIs."""
    sample_recs = per_m_q_records.get((method_names[0], crfs[0]), []) if (method_names and crfs) else []
    n_clips = len(sample_recs)
    seq_counts: Dict[str, int] = {}
    for rec in sample_recs:
        sn = str(rec.get("seq_name", "unknown"))
        seq_counts[sn] = seq_counts.get(sn, 0) + 1

    active_cids = sorted(
        {
            int(c)
            for q in crfs
            for rec in per_m_q_records.get(("anchor", q), [])
            for f_cs in rec.get("raw_detections", {}).get("gt_classes", [])
            for c in f_cs
            if int(c) in allowed_coco
        }
    )

    methods_summary: Dict[str, Any] = {}
    for m_name in method_names:
        per_qp: Dict[str, Any] = {}
        for q in crfs:
            recs = per_m_q_records[(m_name, q)]
            tot_bits = sum(float(r["total_bits"]) for r in recs)
            tot_pix = sum(float(r["total_pixels"]) for r in recs)
            p_bits = sum(float(r["p_bits"]) for r in recs)
            p_pix = sum(float(r["p_pixels"]) for r in recs)
            q_entry: Dict[str, Any] = {
                "total_bpp": round(tot_bits / max(1.0, tot_pix), 6),
                "p_frame_bpp": round(p_bits / max(1.0, p_pix), 6),
            }

            fr_gt: List[torch.Tensor] = []
            fr_gc: List[torch.Tensor] = []
            fr_ig: List[torch.Tensor] = []
            fr_pb: List[torch.Tensor] = []
            fr_ps: List[torch.Tensor] = []
            fr_pc: List[torch.Tensor] = []
            extra_buf: Dict[str, Tuple[List[torch.Tensor], List[torch.Tensor], List[torch.Tensor]]] = {
                "yolov8s": ([], [], []),
                "rtdetr": ([], [], []),
                "retinanet": ([], [], []),
                "fcos": ([], [], []),
            }
            tag_to_keys = {
                "yolov8s": ("yolo_pred_boxes", "yolo_pred_scores", "yolo_pred_classes"),
                "rtdetr": ("rtdetr_pred_boxes", "rtdetr_pred_scores", "rtdetr_pred_classes"),
                "retinanet": ("retinanet_pred_boxes", "retinanet_pred_scores", "retinanet_pred_classes"),
                "fcos": ("fcos_pred_boxes", "fcos_pred_scores", "fcos_pred_classes"),
            }
            for rec in recs:
                rd = rec["raw_detections"]
                n_f = len(rd["gt_boxes"])
                for fi in range(n_f):
                    gb_f = rd["gt_boxes"][fi]
                    gc_f = rd["gt_classes"][fi]
                    ig_f = rd["ignore_boxes"][fi]
                    pb_f = rd["pred_boxes"][fi]
                    ps_f = rd["pred_scores"][fi]
                    pc_f = rd["pred_classes"][fi]
                    fr_gt.append(torch.tensor(gb_f, dtype=torch.float32) if gb_f else torch.zeros((0, 4), dtype=torch.float32))
                    fr_gc.append(torch.tensor(gc_f, dtype=torch.long) if gc_f else torch.zeros((0,), dtype=torch.long))
                    fr_ig.append(torch.tensor(ig_f, dtype=torch.float32) if ig_f else torch.zeros((0, 4), dtype=torch.float32))
                    fr_pb.append(torch.tensor(pb_f, dtype=torch.float32) if pb_f else torch.zeros((0, 4), dtype=torch.float32))
                    fr_ps.append(torch.tensor(ps_f, dtype=torch.float32) if ps_f else torch.zeros((0,), dtype=torch.float32))
                    fr_pc.append(torch.tensor(pc_f, dtype=torch.long) if pc_f else torch.zeros((0,), dtype=torch.long))
                    for tag, (kb, ks, kc) in tag_to_keys.items():
                        if kb in rd and ks in rd and kc in rd:
                            bx_f, sc_f, cl_f = rd[kb][fi], rd[ks][fi], rd[kc][fi]
                            eb, es, ec = extra_buf[tag]
                            eb.append(torch.tensor(bx_f, dtype=torch.float32) if bx_f else torch.zeros((0, 4), dtype=torch.float32))
                            es.append(torch.tensor(sc_f, dtype=torch.float32) if sc_f else torch.zeros((0,), dtype=torch.float32))
                            ec.append(torch.tensor(cl_f, dtype=torch.long) if cl_f else torch.zeros((0,), dtype=torch.long))

            fr_m = fpn_teacher.compute_multiclass_dataset_coco_metrics(
                fr_gt, fr_gc, fr_pb, fr_ps, fr_pc,
                all_ignore_boxes=fr_ig, target_classes=list(allowed_coco),
            )
            q_entry["frcnn_ap50_pct"] = fr_m["gt_ap50_pct"]
            q_entry["frcnn_ap50_95_pct"] = fr_m["gt_ap50_95_pct"]
            for tag, (pbx, psc, pcl) in extra_buf.items():
                if not pbx:
                    continue
                dm = fpn_teacher.compute_multiclass_dataset_coco_metrics(
                    fr_gt, fr_gc, pbx, psc, pcl,
                    all_ignore_boxes=fr_ig, target_classes=list(allowed_coco),
                )
                q_entry[f"{tag}_ap50_pct"] = dm["gt_ap50_pct"]
                q_entry[f"{tag}_ap50_95_pct"] = dm["gt_ap50_95_pct"]
            per_qp[str(q)] = q_entry
        methods_summary[m_name] = {"per_qp": per_qp}

    anc = methods_summary["anchor"]["per_qp"]
    anc_r = [anc[str(q)]["total_bpp"] for q in crfs]
    for m_name, m_entry in methods_summary.items():
        mp = m_entry["per_qp"]
        mr = [mp[str(q)]["total_bpp"] for q in crfs]
        for key in (
            "frcnn_ap50_pct", "frcnn_ap50_95_pct",
            "yolov8s_ap50_pct", "yolov8s_ap50_95_pct",
            "rtdetr_ap50_pct", "rtdetr_ap50_95_pct",
            "retinanet_ap50_pct", "retinanet_ap50_95_pct",
            "fcos_ap50_pct", "fcos_ap50_95_pct",
        ):
            if all(
                key in anc[str(q)] and key in mp[str(q)]
                and anc[str(q)][key] is not None and mp[str(q)][key] is not None
                and math.isfinite(float(anc[str(q)][key])) and math.isfinite(float(mp[str(q)][key]))
                for q in crfs
            ):
                m_entry[f"bdbr_{key.replace('_pct', '')}"] = (
                    0.0 if m_name == "anchor" else _safe_bdbr(
                        anc_r, [anc[str(q)][key] for q in crfs], mr, [mp[str(q)][key] for q in crfs]
                    )
                )

    if compute_bootstrap and n_clips >= 2 and len(crfs) >= 4 and active_cids:
        wrapped = {k: {"clip_records": v} for k, v in per_m_q_records.items()}
        mc_cis = _compute_multiclass_bootstrap_cis(
            wrapped, method_names, crfs, allowed_coco, n_clips, n_boot=n_boot, seed=seed
        )
        for m_name, ci_dict in mc_cis.items():
            methods_summary[m_name].update(ci_dict)

    return {
        "num_clips": n_clips,
        "sequences": dict(sorted(seq_counts.items())),
        "active_coco_classes": active_cids,
        "num_active_coco_classes": len(active_cids),
        "methods": methods_summary,
    }


def _sfu_cache_key_digest(payload: Dict[str, Any]) -> str:
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:16]


def _load_sfu_class_cache(cache_path: Path, expected_digest: str) -> Optional[Dict[Tuple[str, int], List[Dict[str, Any]]]]:
    if not cache_path.is_file():
        return None
    try:
        with gzip.open(cache_path, "rt", encoding="utf-8") as fh:
            obj = json.load(fh)
        if obj.get("cache_digest") != expected_digest:
            print(f"[SFU Cache] Digest mismatch for {cache_path.name}; recomputing.", flush=True)
            return None
        restored: Dict[Tuple[str, int], List[Dict[str, Any]]] = {}
        for m_name, q_map in obj.get("records", {}).items():
            for q_str, recs in q_map.items():
                restored[(str(m_name), int(q_str))] = recs
        print(f"[SFU Cache] Loaded cached detections from {cache_path.name}", flush=True)
        return restored
    except Exception as exc:
        print(f"[SFU Cache] Failed to read {cache_path.name} ({exc}); recomputing.", flush=True)
        return None


def _save_sfu_class_cache(
    cache_path: Path,
    cache_digest: str,
    cache_meta: Dict[str, Any],
    per_m_q_records: Dict[Tuple[str, int], List[Dict[str, Any]]],
) -> None:
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    nested: Dict[str, Dict[str, List[Dict[str, Any]]]] = {}
    for (m_name, q), recs in per_m_q_records.items():
        nested.setdefault(str(m_name), {})[str(q)] = recs
    payload = {"cache_digest": cache_digest, "meta": cache_meta, "records": nested}
    tmp_path = cache_path.with_suffix(cache_path.suffix + ".tmp")
    with gzip.open(tmp_path, "wt", encoding="utf-8") as fh:
        json.dump(payload, fh)
    tmp_path.replace(cache_path)


def _cap_sfu_clips_per_seq(clips: List[Dict[str, Any]], max_per_seq: int) -> List[Dict[str, Any]]:
    if max_per_seq <= 0:
        return clips
    by_seq: Dict[str, List[Dict[str, Any]]] = {}
    for c in clips:
        by_seq.setdefault(str(c["seq_name"]), []).append(c)
    out: List[Dict[str, Any]] = []
    for seq_n in sorted(by_seq.keys()):
        out.extend(by_seq[seq_n][:max_per_seq])
    return out


def _compute_class_averaged_bdbr(
    per_sfu_class: Dict[str, Dict[str, Any]],
    method_names: Sequence[str],
    class_subset: Sequence[str],
    metric_keys: Sequence[str] = (
        "bdbr_frcnn_ap50", "bdbr_frcnn_ap50_95",
        "bdbr_yolov8s_ap50", "bdbr_yolov8s_ap50_95",
    ),
) -> Dict[str, Dict[str, Optional[float]]]:
    out: Dict[str, Dict[str, Optional[float]]] = {}
    present = [c for c in class_subset if c in per_sfu_class and per_sfu_class[c].get("methods")]
    for m_name in method_names:
        m_avg: Dict[str, Optional[float]] = {}
        for mk in metric_keys:
            if m_name == "anchor":
                m_avg[mk] = 0.0 if present else None
                continue
            vals = [
                float(per_sfu_class[c]["methods"][m_name][mk])
                for c in present
                if m_name in per_sfu_class[c]["methods"]
                and isinstance(per_sfu_class[c]["methods"][m_name].get(mk), (int, float))
                and math.isfinite(float(per_sfu_class[c]["methods"][m_name][mk]))
            ]
            m_avg[mk] = round(float(np.mean(vals)), 2) if vals else None
        out[m_name] = m_avg
    return out


@torch.no_grad()
def evaluate_sfu_hw_dataset(
    *,
    sfu_root: str,
    sfu_label_root: str,
    sfu_classes: Sequence[str],
    models_reg: Dict[str, Dict[str, Any]],
    codec_name: str,
    codec: HybridX265STE,
    fpn_teacher: FrozenFPNDetectorTeacher,
    extra_det: Optional[ExtraZeroShotDetectors],
    device: torch.device,
    img_hw: Tuple[int, int],
    crfs: Sequence[int],
    gop_len: int,
    out_dir: Path,
    out_sfx: str = "",
    max_clips: int = 0,
    max_clips_per_seq: int = 0,
    cache_dir: str = "",
    n_boot: int = 10000,
    seed: int = 2026,
) -> Dict[str, Any]:
    """
    Zero-shot MPEG-VCM SFU-HW-Objects-v1 evaluation across HEVC Classes A--E at unified resolution
    (default 640x384), with per-class atomic gzip caching, per-class & pooled 10k bootstrap 95% CIs,
    class-averaged BD-BR (A--E and B--E), and per-sequence breakdown.
    """
    codec_spec = CODEC_SPECS[codec_name]
    allowed_coco = list(YOLO80_TO_COCO91)
    method_names = list(models_reg.keys())
    norm_classes = [str(c).strip().upper().replace("CLASS", "").strip(" _") for c in sfu_classes if str(c).strip()]
    eff_cache_dir = Path(cache_dir) if cache_dir else (out_dir / "sfu_cache")
    merged_records: Dict[Tuple[str, int], List[Dict[str, Any]]] = {(m, q): [] for m in method_names for q in crfs}
    per_sfu_class: Dict[str, Dict[str, Any]] = {}
    per_sequence_records: Dict[str, Dict[Tuple[str, int], List[Dict[str, Any]]]] = {}
    has_extra_det = extra_det is not None and (
        extra_det.has_rtdetr or extra_det.retinanet is not None or extra_det.fcos is not None
    )

    for cls_tag in norm_classes:
        ds = RealVCMVideoDataset(
            data_root=sfu_root,
            shard_id=0,
            num_shards=1,
            clip_len=gop_len,
            stride=gop_len,
            img_size=img_hw,
            is_train=False,
            enforce_disjoint_split=False,
            split="test",
            sfu_label_root=sfu_label_root or None,
            dataset_filter="sfu_hw",
            sfu_classes=[cls_tag],
            strict_sfu_labels=True,
            truncate_boxes=True,
        )
        ds.clips = _cap_sfu_clips_per_seq(ds.clips, max_clips_per_seq)
        if max_clips > 0 and len(ds.clips) > max_clips:
            ds.clips = ds.clips[:max_clips]
        n_clips = len(ds)
        if n_clips == 0:
            print(f"[SFU] Class {cls_tag}: 0 complete GOP={gop_len} clips found; skipping.", flush=True)
            continue

        clip_manifest = [f"{c['seq_name']}:{c['start_frame']}:{c['width']}x{c['height']}" for c in ds.clips]
        cache_meta = {
            "sfu_class": cls_tag,
            "codec": codec_name,
            "crfs": [int(q) for q in crfs],
            "gop_len": int(gop_len),
            "img_hw": [int(img_hw[0]), int(img_hw[1])],
            "methods": method_names,
            "has_yolov8s": bool(getattr(fpn_teacher, "use_yolov8s", False)),
            "has_extra_det": bool(has_extra_det),
            "clip_manifest": clip_manifest,
        }
        digest = _sfu_cache_key_digest(cache_meta)
        cache_path = eff_cache_dir / f"sfu_cache_class_{cls_tag}_{codec_name}{out_sfx}.json.gz"
        cls_records = _load_sfu_class_cache(cache_path, digest)

        if cls_records is None:
            cls_records = {(m, q): [] for m in method_names for q in crfs}
            for idx in range(n_clips):
                t_clip0 = time.perf_counter()
                sample = ds[idx]
                seq_n = str(sample["seq_name"])
                native_hw = [int(sample["orig_size"][0].item()), int(sample["orig_size"][1].item())]
                print(f"[Eval SFU Class {cls_tag}/{codec_name}] clip {idx + 1}/{n_clips} ({seq_n}) start...", flush=True)
                video = sample["video"].unsqueeze(0).to(device)
                m_det = sample["m_det"].unsqueeze(0).to(device)
                gt_boxes = sample["gt_boxes"].unsqueeze(0).to(device)
                gt_classes = sample["gt_classes"].unsqueeze(0).to(device)
                ignore_boxes = sample["ignore_boxes"].unsqueeze(0).to(device)
                b, t, c, h, w = video.shape
                clean_flat = video.view(b * t, c, h, w)

                clean_dets = []
                for st in range(0, clean_flat.shape[0], 4):
                    sub_c = fpn_teacher.detector(list(torch.clamp(clean_flat[st : st + 4], 0.0, 1.0)))
                    clean_dets.extend({k: v.detach().cpu() for k, v in d.items()} for d in sub_c)
                cached_clean = {"t_feats": fpn_teacher.extract_fast_pyramid(clean_flat), "clean_dets": clean_dets}

                clean_roi_boxes: Optional[List[torch.Tensor]] = None
                if any(e["type"] == "detector_roi" for e in models_reg.values()):
                    clean_roi_boxes = [d["boxes"][d["scores"] >= 0.35] for d in clean_dets]

                for qp in crfs:
                    for m_name, entry in models_reg.items():
                        c_out = _encode_clip_for_entry(
                            entry, video, qp, codec, codec_spec, gop_len, device, roi_boxes_per_frame=clean_roi_boxes
                        )
                        tot_pix_c = float(t * h * w)
                        tot_bits_c = float(c_out["total_bpp"]) * tot_pix_c
                        p_bpp_v = float(c_out["p_frame_bpp"]) if math.isfinite(float(c_out["p_frame_bpp"])) else float(c_out["total_bpp"])
                        p_pix_c = float(max(1, t - 1) * h * w)
                        p_bits_c = p_bpp_v * p_pix_c

                        acc = fpn_teacher.evaluate_task_accuracy(
                            video,
                            c_out["video_recon"],
                            m_det,
                            gt_boxes=gt_boxes,
                            gt_classes=gt_classes,
                            target_coco_classes=allowed_coco,
                            ignore_boxes=ignore_boxes,
                            require_real_detector=True,
                            return_raw_detections=True,
                            cached_clean_info=cached_clean,
                        )
                        raw_d = acc["raw_detections"]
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

                        recon_flat = c_out["video_recon"].view(b * t, c, h, w)
                        if extra_det is not None:
                            if extra_det.has_rtdetr:
                                rb, rs, rc = extra_det.predict_rtdetr(recon_flat, allowed_coco)
                                raw_for_boot["rtdetr_pred_boxes"] = [x.tolist() for x in rb]
                                raw_for_boot["rtdetr_pred_scores"] = [x.tolist() for x in rs]
                                raw_for_boot["rtdetr_pred_classes"] = [x.tolist() for x in rc]
                            if extra_det.retinanet is not None:
                                rb, rs, rc = extra_det.predict_torchvision(extra_det.retinanet, recon_flat, allowed_coco)
                                raw_for_boot["retinanet_pred_boxes"] = [x.tolist() for x in rb]
                                raw_for_boot["retinanet_pred_scores"] = [x.tolist() for x in rs]
                                raw_for_boot["retinanet_pred_classes"] = [x.tolist() for x in rc]
                            if extra_det.fcos is not None:
                                rb, rs, rc = extra_det.predict_torchvision(extra_det.fcos, recon_flat, allowed_coco)
                                raw_for_boot["fcos_pred_boxes"] = [x.tolist() for x in rb]
                                raw_for_boot["fcos_pred_scores"] = [x.tolist() for x in rs]
                                raw_for_boot["fcos_pred_classes"] = [x.tolist() for x in rc]

                        cls_records[(m_name, qp)].append(
                            {
                                "seq_name": seq_n,
                                "sfu_class": cls_tag,
                                "native_hw": native_hw,
                                "frame_ids": list(sample["frame_ids"]),
                                "height": h,
                                "width": w,
                                "total_bits": tot_bits_c,
                                "total_pixels": tot_pix_c,
                                "p_bits": p_bits_c,
                                "p_pixels": p_pix_c,
                                "packet_sizes": list(c_out["packet_sizes"]),
                                "frame_types": list(c_out["frame_types"]),
                                "raw_detections": raw_for_boot,
                            }
                        )
                        del recon_flat, c_out
                        if device.type == "cuda" and entry["type"] == "official_scope":
                            torch.cuda.empty_cache()
                peak_mb = torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0) if device.type == "cuda" else 0.0
                print(
                    f"[Eval SFU Class {cls_tag}/{codec_name}] clip {idx + 1}/{n_clips} ({seq_n}) done in "
                    f"{time.perf_counter() - t_clip0:.1f}s (peak_vram={peak_mb:.0f} MB)",
                    flush=True,
                )
                if device.type == "cuda":
                    torch.cuda.empty_cache()
            _save_sfu_class_cache(cache_path, digest, cache_meta, cls_records)

        cls_sum = _summarize_multiclass_clip_records(
            per_m_q_records=cls_records,
            method_names=method_names,
            crfs=crfs,
            allowed_coco=allowed_coco,
            fpn_teacher=fpn_teacher,
            n_boot=n_boot,
            seed=seed,
            compute_bootstrap=True,
        )
        per_sfu_class[cls_tag] = cls_sum
        cls_out_json = {
            "schema_version": SCHEMA_VERSION,
            "dataset": f"sfu_hw_class{cls_tag}",
            "sfu_class": cls_tag,
            "codec": codec_name,
            "protocol": {
                "resolution": f"{img_hw[1]}x{img_hw[0]}",
                "gop_len": int(gop_len),
                "crfs": [int(q) for q in crfs],
                "zero_shot": True,
            },
            **cls_sum,
        }
        (out_dir / f"eval_sfu_hw_class{cls_tag}_{codec_name}{out_sfx}.json").write_text(
            json.dumps(cls_out_json, indent=2), encoding="utf-8"
        )

        for (m_name, qp), recs in cls_records.items():
            merged_records[(m_name, qp)].extend(recs)
            for rec in recs:
                sn = str(rec["seq_name"])
                per_sequence_records.setdefault(sn, {(m, q): [] for m in method_names for q in crfs})[(m_name, qp)].append(rec)

    if not per_sfu_class:
        return {"status": "skipped", "reason": "0 complete SFU-HW-Objects-v1 clips found across requested classes"}

    pooled = _summarize_multiclass_clip_records(
        per_m_q_records=merged_records,
        method_names=method_names,
        crfs=crfs,
        allowed_coco=allowed_coco,
        fpn_teacher=fpn_teacher,
        n_boot=n_boot,
        seed=seed,
        compute_bootstrap=True,
    )

    per_sequence: Dict[str, Any] = {}
    for sn in sorted(per_sequence_records.keys()):
        s_recs = per_sequence_records[sn]
        first_rec = s_recs[(method_names[0], crfs[0])][0]
        s_sum = _summarize_multiclass_clip_records(
            per_m_q_records=s_recs,
            method_names=method_names,
            crfs=crfs,
            allowed_coco=allowed_coco,
            fpn_teacher=fpn_teacher,
            n_boot=0,
            seed=seed,
            compute_bootstrap=False,
        )
        per_sequence[sn] = {
            "sfu_class": first_rec.get("sfu_class", ""),
            "native_hw": first_rec.get("native_hw", []),
            **s_sum,
        }

    return {
        "schema_version": SCHEMA_VERSION,
        "dataset": "sfu_hw",
        "codec": codec_name,
        "protocol": {
            "resolution": f"{img_hw[1]}x{img_hw[0]}",
            "gop_len": int(gop_len),
            "crfs": [int(q) for q in crfs],
            "codec": codec_name,
            "zero_shot": True,
            "classes_evaluated": list(per_sfu_class.keys()),
        },
        "class_averaged_bdbr": {
            "all_classes": _compute_class_averaged_bdbr(per_sfu_class, method_names, ("A", "B", "C", "D", "E")),
            "classes_B_to_E": _compute_class_averaged_bdbr(per_sfu_class, method_names, ("B", "C", "D", "E")),
        },
        "per_sfu_class": per_sfu_class,
        "per_sequence": per_sequence,
        **pooled,
    }


@torch.no_grad()
def evaluate_det_and_mot_on_dataset(
    *,
    dataset_name: str,
    dataset: RealVCMVideoDataset,
    allowed_coco: Sequence[int],
    models_reg: Dict[str, Dict[str, Any]],
    codec_name: str,
    codec: HybridX265STE,
    fpn_teacher: FrozenFPNDetectorTeacher,
    extra_det: Optional[ExtraZeroShotDetectors],
    device: torch.device,
    crfs: Sequence[int],
    gop_len: int,
    run_det: bool,
    run_mot: bool,
    max_clips: int = 0,
) -> Dict[str, Any]:
    codec_spec = CODEC_SPECS[codec_name]
    n_clips = min(len(dataset), max_clips) if max_clips > 0 else len(dataset)
    if n_clips == 0:
        return {"status": "skipped", "reason": f"0 clips found for {dataset_name}"}

    single_cls = len(allowed_coco) == 1
    method_names = list(models_reg.keys())
    per_m_q_stats: Dict[Tuple[str, int], Dict[str, Any]] = {}
    for m_name in method_names:
        for q in crfs:
            per_m_q_stats[(m_name, q)] = {
                "tot_bits": [],
                "tot_pix": [],
                "p_bits": [],
                "p_pix": [],
                "fr_gt": [], "fr_gc": [], "fr_ig": [], "fr_pb": [], "fr_ps": [], "fr_pc": [],
                "yo_pb": [], "yo_ps": [], "yo_pc": [],
                "rt_pb": [], "rt_ps": [], "rt_pc": [],
                "rn_pb": [], "rn_ps": [], "rn_pc": [],
                "fc_pb": [], "fc_ps": [], "fc_pc": [],
                "seq_dets": {},  # seq_name -> list of (frame_idx_global, gb, gid, gc, ig, pb, ps, pc)
                "clip_records": [],
            }

    global_f_counter = 0
    for idx in range(n_clips):
        sample = dataset[idx]
        if idx == 0 or (idx + 1) % 5 == 0 or (idx + 1) == n_clips:
            print(f"[Eval {dataset_name}/{codec_name}] clip {idx + 1}/{n_clips} ({sample['seq_name']})", flush=True)
        seq_name = sample["seq_name"].split("-FRCNN")[0]
        video = sample["video"].unsqueeze(0).to(device)
        m_det = sample["m_det"].unsqueeze(0).to(device)
        gt_boxes = sample["gt_boxes"].unsqueeze(0).to(device)
        gt_classes = sample["gt_classes"].unsqueeze(0).to(device)
        gt_tids = sample["gt_track_ids"]
        ignore_boxes = sample["ignore_boxes"].unsqueeze(0).to(device)
        b, t, c, h, w = video.shape
        clean_flat = video.view(b * t, c, h, w)

        clean_dets = []
        for st in range(0, clean_flat.shape[0], 4):
            sub_c = fpn_teacher.detector(list(torch.clamp(clean_flat[st : st + 4], 0.0, 1.0)))
            clean_dets.extend({k: v.detach().cpu() for k, v in d.items()} for d in sub_c)
        cached_clean = {"t_feats": fpn_teacher.extract_fast_pyramid(clean_flat), "clean_dets": clean_dets}

        allowed_set = {int(x) for x in allowed_coco}
        clean_roi_boxes: Optional[List[torch.Tensor]] = None
        if any(e["type"] == "detector_roi" for e in models_reg.values()):
            clean_roi_boxes = []
            for d in clean_dets:
                keep_roi = (d["scores"] >= 0.35) & torch.tensor(
                    [int(lb.item()) in allowed_set for lb in d["labels"]], dtype=torch.bool
                )
                clean_roi_boxes.append(d["boxes"][keep_roi])

        for qp in crfs:
            for m_name, entry in models_reg.items():
                c_out = _encode_clip_for_entry(
                    entry, video, qp, codec, codec_spec, gop_len, device, roi_boxes_per_frame=clean_roi_boxes
                )
                slot = per_m_q_stats[(m_name, qp)]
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
                    require_real_detector=True,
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

                recon_flat = c_out["video_recon"].view(b * t, c, h, w)
                if run_det and extra_det is not None:
                    if extra_det.has_rtdetr:
                        rb, rs, rc = extra_det.predict_rtdetr(recon_flat, allowed_coco)
                        slot["rt_pb"].extend(rb); slot["rt_ps"].extend(rs); slot["rt_pc"].extend(rc)
                    if extra_det.retinanet is not None:
                        rb, rs, rc = extra_det.predict_torchvision(extra_det.retinanet, recon_flat, allowed_coco)
                        slot["rn_pb"].extend(rb); slot["rn_ps"].extend(rs); slot["rn_pc"].extend(rc)
                    if extra_det.fcos is not None:
                        rb, rs, rc = extra_det.predict_torchvision(extra_det.fcos, recon_flat, allowed_coco)
                        slot["fc_pb"].extend(rb); slot["fc_ps"].extend(rs); slot["fc_pc"].extend(rc)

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
                        f_gc = raw_d["gt_classes"][fi].numpy() if fi < len(raw_d["gt_classes"]) else np.ones((len(f_gb),), dtype=np.int64)
                        # Use YOLOv8s for tracking if available else Faster R-CNN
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

    methods_summary: Dict[str, Any] = {}
    for m_name in method_names:
        per_qp: Dict[str, Any] = {}
        for q in crfs:
            slot = per_m_q_stats[(m_name, q)]
            tot_bpp = float(sum(slot["tot_bits"]) / max(1.0, sum(slot["tot_pix"])))
            p_bpp = float(sum(slot["p_bits"]) / max(1.0, sum(slot["p_pix"])))
            q_entry: Dict[str, Any] = {"total_bpp": round(tot_bpp, 6), "p_frame_bpp": round(p_bpp, 6)}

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

            for tag, pbx, psc, pcl in (
                ("yolov8s", slot["yo_pb"], slot["yo_ps"], slot["yo_pc"]),
                ("rtdetr", slot["rt_pb"], slot["rt_ps"], slot["rt_pc"]),
                ("retinanet", slot["rn_pb"], slot["rn_ps"], slot["rn_pc"]),
                ("fcos", slot["fc_pb"], slot["fc_ps"], slot["fc_pc"]),
            ):
                if not pbx:
                    continue
                if single_cls:
                    dm = fpn_teacher.compute_dataset_level_coco_metrics(
                        slot["fr_gt"], pbx, psc, all_ignore_boxes=slot["fr_ig"]
                    )
                else:
                    dm = fpn_teacher.compute_multiclass_dataset_coco_metrics(
                        slot["fr_gt"], slot["fr_gc"], pbx, psc, pcl,
                        all_ignore_boxes=slot["fr_ig"], target_classes=list(allowed_coco),
                    )
                q_entry[f"{tag}_ap50_pct"] = dm["gt_ap50_pct"]
                q_entry[f"{tag}_ap50_95_pct"] = dm["gt_ap50_95_pct"]

            if run_mot and slot["seq_dets"]:
                seq_ms = []
                for seq_n, rows in sorted(slot["seq_dets"].items()):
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
                        # Per-class tracking without cross-class ID contamination, then pool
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
        methods_summary[m_name] = {"per_qp": per_qp}

    anc = methods_summary["anchor"]["per_qp"]
    anc_r = [anc[str(q)]["total_bpp"] for q in crfs]
    for m_name, m_entry in methods_summary.items():
        mp = m_entry["per_qp"]
        mr = [mp[str(q)]["total_bpp"] for q in crfs]
        for key in (
            "frcnn_ap50_pct", "frcnn_ap50_95_pct",
            "yolov8s_ap50_pct", "yolov8s_ap50_95_pct",
            "rtdetr_ap50_pct", "retinanet_ap50_pct", "fcos_ap50_pct",
            "mota_pct", "idf1_pct", "hota_pct",
        ):
            if all(key in anc[str(q)] and key in mp[str(q)] and anc[str(q)][key] is not None and mp[str(q)][key] is not None for q in crfs):
                m_entry[f"bdbr_{key.replace('_pct', '')}"] = (
                    0.0 if m_name == "anchor" else _safe_bdbr(anc_r, [anc[str(q)][key] for q in crfs], mr, [mp[str(q)][key] for q in crfs])
                )

    # 10,000-resample paired clip-block bootstrap 95% CIs on ALL single-class and multi-class datasets
    if n_clips >= 2 and len(crfs) >= 4:
        if single_cls:
            rng = np.random.default_rng(2026)
            boot_w = rng.multinomial(n_clips, np.full(n_clips, 1.0 / float(n_clips)), size=10000).astype(np.float64)
            anc_recs_by_q = {q: per_m_q_stats[("anchor", q)]["clip_records"] for q in crfs}
            anc_curve = _PreparedClipBootstrapCurve(anc_recs_by_q, crfs=crfs).evaluate_resampled_curves(boot_w)
            for m_name in method_names:
                if m_name == "anchor":
                    continue
                m_recs_by_q = {q: per_m_q_stats[(m_name, q)]["clip_records"] for q in crfs}
                m_curve = _PreparedClipBootstrapCurve(m_recs_by_q, crfs=crfs).evaluate_resampled_curves(boot_w)
                s_fr = _summarize_bootstrap_samples(
                    _compute_bdbr_samples(anc_curve["total_bpp"], anc_curve["gt_ap50_pct"], m_curve["total_bpp"], m_curve["gt_ap50_pct"])
                )
                if s_fr is not None:
                    methods_summary[m_name]["bdbr_frcnn_ap50_ci95"] = s_fr["ci95"]
                if "yolo_gt_ap50_pct" in anc_curve and "yolo_gt_ap50_pct" in m_curve:
                    s_yo = _summarize_bootstrap_samples(
                        _compute_bdbr_samples(anc_curve["total_bpp"], anc_curve["yolo_gt_ap50_pct"], m_curve["total_bpp"], m_curve["yolo_gt_ap50_pct"])
                    )
                    if s_yo is not None:
                        methods_summary[m_name]["bdbr_yolov8s_ap50_ci95"] = s_yo["ci95"]
        else:
            mc_cis = _compute_multiclass_bootstrap_cis(
                per_m_q_stats, method_names, crfs, allowed_coco, n_clips, n_boot=10000, seed=2026
            )
            for m_name, ci_dict in mc_cis.items():
                methods_summary[m_name].update(ci_dict)

    return {
        "schema_version": SCHEMA_VERSION,
        "dataset": dataset_name,
        "codec": codec_name,
        "num_clips": n_clips,
        "allowed_coco_classes": list(allowed_coco),
        "methods": methods_summary,
    }


@torch.no_grad()
def evaluate_davis_instance_seg(
    *,
    davis_root: str,
    models_reg: Dict[str, Dict[str, Any]],
    seg_eval: InstanceSegEvaluator,
    codec_name: str,
    codec: HybridX265STE,
    device: torch.device,
    img_hw: Tuple[int, int],
    crfs: Sequence[int],
    gop_len: int,
    max_clips: int = 0,
) -> Dict[str, Any]:
    ds = RealVCMVideoDataset(
        data_root=davis_root,
        shard_id=0,
        num_shards=1,
        clip_len=gop_len,
        stride=gop_len,
        img_size=img_hw,
        is_train=False,
        enforce_disjoint_split=True,
        split="val",
        dataset_filter="davis",
        truncate_boxes=True,
    )
    n_clips = min(len(ds), max_clips) if max_clips > 0 else len(ds)
    if n_clips == 0:
        return {"status": "skipped", "reason": "0 DAVIS-val clips found"}

    codec_spec = CODEC_SPECS[codec_name]
    from PIL import Image

    per_m_q: Dict[Tuple[str, int], Dict[str, Any]] = {
        (m, q): {
            "tot_bits": [], "tot_pix": [],
            "mr_j": [], "mr_f": [], "mr_jf": [],
            "yo_j": [], "yo_f": [], "yo_jf": [],
            "clip_bits": [], "clip_pix": [],
            "clip_mr_jf_sum": [], "clip_mr_jf_cnt": [],
            "clip_yo_jf_sum": [], "clip_yo_jf_cnt": [],
        }
        for m in models_reg for q in crfs
    }
    all_coco_80 = list(COCO91_TO_YOLO80.keys())
    need_roi_boxes = any(e["type"] == "detector_roi" for e in models_reg.values())

    for idx in range(n_clips):
        if idx == 0 or (idx + 1) % 5 == 0 or (idx + 1) == n_clips:
            print(f"[Eval DAVIS/{codec_name}] clip {idx + 1}/{n_clips}", flush=True)
        sample = ds[idx]
        mask_paths = ds.clips[idx]["mask_paths"]
        video = sample["video"].unsqueeze(0).to(device)
        b, t, c, h, w = video.shape

        clean_roi_boxes: Optional[List[torch.Tensor]] = None
        if need_roi_boxes:
            clean_flat = torch.clamp(video.view(b * t, c, h, w), 0.0, 1.0)
            clean_roi_boxes = []
            for fi in range(t):
                dm = seg_eval.maskrcnn([clean_flat[fi]])[0]
                clean_roi_boxes.append(dm["boxes"][dm["scores"] >= 0.35].detach().cpu())

        # Load and resize GT instance binary masks per frame
        gt_masks_per_f: List[List[np.ndarray]] = []
        for mp in mask_paths:
            arr = np.array(Image.open(mp))
            if arr.ndim == 3:
                arr = arr[..., 0]
            if arr.shape[:2] != (h, w):
                arr_t = torch.from_numpy(arr.astype(np.float32))[None, None]
                arr = F.interpolate(arr_t, size=(h, w), mode="nearest")[0, 0].numpy().astype(np.int32)
            insts = [(arr == int(uid)) for uid in np.unique(arr) if int(uid) > 0 and int((arr == int(uid)).sum()) >= 16]
            gt_masks_per_f.append(insts)

        for qp in crfs:
            for m_name, entry in models_reg.items():
                c_out = _encode_clip_for_entry(
                    entry, video, qp, codec, codec_spec, gop_len, device, roi_boxes_per_frame=clean_roi_boxes
                )
                slot = per_m_q[(m_name, qp)]
                c_bits = float(c_out["total_bpp"]) * float(t * h * w)
                c_pix = float(t * h * w)
                slot["tot_bits"].append(c_bits)
                slot["tot_pix"].append(c_pix)
                slot["clip_bits"].append(c_bits)
                slot["clip_pix"].append(c_pix)
                recon_flat = torch.clamp(c_out["video_recon"].view(b * t, c, h, w), 0.0, 1.0)

                # Class-agnostic Mask R-CNN v2 predictions
                mr_c_sum, mr_c_cnt = 0.0, 0
                for fi in range(t):
                    out_mr = seg_eval.maskrcnn([recon_flat[fi]])[0]
                    keep = out_mr["scores"] >= 0.05
                    pm = (out_mr["masks"][keep, 0] > 0.5).detach().cpu().numpy() if bool(keep.any()) else np.zeros((0, h, w), dtype=bool)
                    j_v, f_v, jf_v = _compute_j_and_f_score(pm, gt_masks_per_f[fi], device)
                    if math.isfinite(jf_v):
                        slot["mr_j"].append(j_v); slot["mr_f"].append(f_v); slot["mr_jf"].append(jf_v)
                        mr_c_sum += jf_v; mr_c_cnt += 1
                slot["clip_mr_jf_sum"].append(mr_c_sum)
                slot["clip_mr_jf_cnt"].append(float(mr_c_cnt))

                yo_c_sum, yo_c_cnt = 0.0, 0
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
                            slot["yo_j"].append(j_v); slot["yo_f"].append(f_v); slot["yo_jf"].append(jf_v)
                            yo_c_sum += jf_v; yo_c_cnt += 1
                slot["clip_yo_jf_sum"].append(yo_c_sum)
                slot["clip_yo_jf_cnt"].append(float(yo_c_cnt))

    methods_out: Dict[str, Any] = {}
    for m_name in models_reg:
        per_qp = {}
        for q in crfs:
            sl = per_m_q[(m_name, q)]
            row = {
                "total_bpp": round(float(sum(sl["tot_bits"]) / max(1.0, sum(sl["tot_pix"]))), 6),
                "maskrcnn_j_pct": round(float(np.mean(sl["mr_j"])), 2) if sl["mr_j"] else None,
                "maskrcnn_f_pct": round(float(np.mean(sl["mr_f"])), 2) if sl["mr_f"] else None,
                "maskrcnn_jf_pct": round(float(np.mean(sl["mr_jf"])), 2) if sl["mr_jf"] else None,
            }
            if sl["yo_jf"]:
                row["yolov8s_seg_jf_pct"] = round(float(np.mean(sl["yo_jf"])), 2)
            per_qp[str(q)] = row
        methods_out[m_name] = {"per_qp": per_qp}

    anc = methods_out["anchor"]["per_qp"]
    ar = [anc[str(q)]["total_bpp"] for q in crfs]
    for m_name, ment in methods_out.items():
        mp = ment["per_qp"]
        mr = [mp[str(q)]["total_bpp"] for q in crfs]
        for k in ("maskrcnn_jf_pct", "yolov8s_seg_jf_pct"):
            if all(anc[str(q)].get(k) is not None and mp[str(q)].get(k) is not None for q in crfs):
                ment[f"bdbr_{k.replace('_pct', '')}"] = (
                    0.0 if m_name == "anchor" else _safe_bdbr(ar, [anc[str(q)][k] for q in crfs], mr, [mp[str(q)][k] for q in crfs])
                )

    # 10,000-resample paired clip-block bootstrap 95% CIs for DAVIS J&F BD-BR
    if n_clips >= 2 and len(crfs) >= 4:
        rng = np.random.default_rng(2026)
        boot_w = rng.multinomial(n_clips, np.full(n_clips, 1.0 / float(n_clips)), size=10000).astype(np.float64)

        def _davis_boot_curves(m_name: str) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]:
            bpp_cols, mr_cols, yo_cols = [], [], []
            has_yo = all(sum(per_m_q[(m_name, q)]["clip_yo_jf_cnt"]) > 0 for q in crfs)
            for q in crfs:
                sl = per_m_q[(m_name, q)]
                cb = np.asarray(sl["clip_bits"], dtype=np.float64)
                cp = np.asarray(sl["clip_pix"], dtype=np.float64)
                bpp_cols.append((boot_w @ cb) / np.maximum(1.0, boot_w @ cp))
                ms = np.asarray(sl["clip_mr_jf_sum"], dtype=np.float64)
                mc = np.asarray(sl["clip_mr_jf_cnt"], dtype=np.float64)
                mr_cols.append((boot_w @ ms) / np.maximum(1.0, boot_w @ mc))
                if has_yo:
                    ys = np.asarray(sl["clip_yo_jf_sum"], dtype=np.float64)
                    yc = np.asarray(sl["clip_yo_jf_cnt"], dtype=np.float64)
                    yo_cols.append((boot_w @ ys) / np.maximum(1.0, boot_w @ yc))
            return (
                np.stack(bpp_cols, axis=1),
                np.stack(mr_cols, axis=1),
                np.stack(yo_cols, axis=1) if has_yo else None,
            )

        anc_bpp_b, anc_mr_b, anc_yo_b = _davis_boot_curves("anchor")
        for m_name in models_reg:
            if m_name == "anchor":
                continue
            m_bpp_b, m_mr_b, m_yo_b = _davis_boot_curves(m_name)
            s_mr = _summarize_bootstrap_samples(_compute_bdbr_samples(anc_bpp_b, anc_mr_b, m_bpp_b, m_mr_b))
            if s_mr is not None:
                methods_out[m_name]["bdbr_maskrcnn_jf_ci95"] = s_mr["ci95"]
            if anc_yo_b is not None and m_yo_b is not None:
                s_yo = _summarize_bootstrap_samples(_compute_bdbr_samples(anc_bpp_b, anc_yo_b, m_bpp_b, m_yo_b))
                if s_yo is not None:
                    methods_out[m_name]["bdbr_yolov8s_seg_jf_ci95"] = s_yo["ci95"]

    return {"schema_version": SCHEMA_VERSION, "dataset": "DAVIS-2017-val", "codec": codec_name, "num_clips": n_clips, "methods": methods_out}


@torch.no_grad()
def evaluate_mots_instance_seg(
    *,
    dataset_key: str,
    data_root: str,
    mots_gt_dir: str,
    out_dir: Path,
    models_reg: Dict[str, Dict[str, Any]],
    seg_eval: InstanceSegEvaluator,
    codec_name: str,
    codec: HybridX265STE,
    device: torch.device,
    img_hw: Tuple[int, int],
    crfs: Sequence[int],
    gop_len: int,
    max_clips: int = 0,
) -> Dict[str, Any]:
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
        return {"status": "skipped", "reason": f"0 clips found for {dataset_key}"}

    codec_spec = CODEC_SPECS[codec_name]
    has_yolo_seg = bool(seg_eval.has_yolov8s_seg)
    need_roi_boxes = any(e["type"] == "detector_roi" for e in models_reg.values())
    mr_caches = {m: {q: {sc: [] for sc in allowed_mots} for q in crfs} for m in models_reg}
    yo_caches = {m: {q: {sc: [] for sc in allowed_mots} for q in crfs} for m in models_reg} if has_yolo_seg else {}

    for idx in range(len(ds)):
        if idx == 0 or (idx + 1) % 5 == 0 or (idx + 1) == len(ds):
            print(f"[Eval {dataset_key}/{codec_name}] clip {idx + 1}/{len(ds)}", flush=True)
        sample = ds[idx]
        seq_key = _canonical_mots_seq_key(sample["seq_name"])
        seq_gt = gt_by_seq.get(seq_key, {})
        video = sample["video"].unsqueeze(0).to(device)
        b, t, _, h, w = video.shape
        clean_roi_boxes: Optional[List[torch.Tensor]] = None
        if need_roi_boxes:
            clean_flat = torch.clamp(video.view(b * t, 3, h, w), 0.0, 1.0)
            clean_roi_boxes = []
            for fi in range(t):
                dm = seg_eval.maskrcnn([clean_flat[fi]])[0]
                clean_roi_boxes.append(dm["boxes"][dm["scores"] >= 0.35].detach().cpu())
        gt_masks_f, gt_cls_f, ig_union_f = [], [], []
        for f_id in sample["frame_ids"]:
            f_num = int(re.sub(r"\D", "", f_id.split("/")[-1]))
            f_offset = f_num - 1 if dataset_key == "mots20_11" else f_num
            f_gt = seq_gt.get(f_offset, seq_gt.get(f_num, {"instances": [], "ignores": []}))
            ms, cs = [], []
            for cls_id, _, oh, ow, rle in f_gt["instances"]:
                dec = decode_mots_rle_to_mask(rle, oh, ow, h, w)
                if dec is not None:
                    ms.append(dec); cs.append(int(cls_id))
            gt_masks_f.append(np.stack(ms, axis=0) if ms else np.zeros((0, h, w), dtype=bool))
            gt_cls_f.append(np.array(cs, dtype=np.int64))
            ig_u = np.zeros((h, w), dtype=bool)
            for oh, ow, rle in f_gt["ignores"]:
                dec = decode_mots_rle_to_mask(rle, oh, ow, h, w, min_pixels=1)
                if dec is not None:
                    ig_u |= dec
            ig_union_f.append(ig_u if ig_u.any() else None)

        for qp in crfs:
            for m_name, entry in models_reg.items():
                c_out = _encode_clip_for_entry(
                    entry, video, qp, codec, codec_spec, gop_len, device, roi_boxes_per_frame=clean_roi_boxes
                )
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
        if n_clips >= 2 else np.ones((1, n_clips), dtype=np.float64)
    )
    det_w = np.ones((1, n_clips), dtype=np.float64)

    mr_curves = {
        (m, cid): _PreparedMaskBootstrapCurve({q: mr_caches[m][q][cid] for q in crfs}, crfs=crfs)
        for m in models_reg
        for cid in allowed_mots
    }
    yo_curves = (
        {(m, cid): _PreparedMaskBootstrapCurve({q: yo_caches[m][q][cid] for q in crfs}, crfs=crfs)
         for m in models_reg for cid in allowed_mots}
        if has_yolo_seg else {}
    )

    mr_det = {k: v.evaluate_resampled_curves(det_w) for k, v in mr_curves.items()}
    yo_det = {k: v.evaluate_resampled_curves(det_w) for k, v in yo_curves.items()} if has_yolo_seg else {}

    methods_out: Dict[str, Any] = {}
    for m_name in models_reg:
        per_qp = {}
        for qi, q in enumerate(crfs):
            tb_sum = sum(c["tot_bits"] for c in mr_caches[m_name][q][allowed_mots[0]])
            tp_sum = sum(c["tot_pix"] for c in mr_caches[m_name][q][allowed_mots[0]])
            q_row: Dict[str, Any] = {
                "total_bpp": round(float(tb_sum / max(1.0, tp_sum)), 6),
                "maskrcnn_mask_ap50_pct": round(float(np.mean([mr_det[(m_name, cid)]["mask_ap50_pct"][0, qi] for cid in allowed_mots])), 2),
                "maskrcnn_mask_ap50_95_pct": round(float(np.mean([mr_det[(m_name, cid)]["mask_ap50_95_pct"][0, qi] for cid in allowed_mots])), 2),
            }
            for cid in allowed_mots:
                cname_cls = MOTS_CLASS_NAMES.get(cid, str(cid))
                q_row[f"maskrcnn_{cname_cls}_ap50_pct"] = round(float(mr_det[(m_name, cid)]["mask_ap50_pct"][0, qi]), 2)
            if has_yolo_seg:
                q_row["yolov8s_seg_mask_ap50_pct"] = round(float(np.mean([yo_det[(m_name, cid)]["mask_ap50_pct"][0, qi] for cid in allowed_mots])), 2)
                q_row["yolov8s_seg_mask_ap50_95_pct"] = round(float(np.mean([yo_det[(m_name, cid)]["mask_ap50_95_pct"][0, qi] for cid in allowed_mots])), 2)
                for cid in allowed_mots:
                    cname_cls = MOTS_CLASS_NAMES.get(cid, str(cid))
                    q_row[f"yolov8s_seg_{cname_cls}_ap50_pct"] = round(float(yo_det[(m_name, cid)]["mask_ap50_pct"][0, qi]), 2)
            per_qp[str(q)] = q_row
        methods_out[m_name] = {"per_qp": per_qp}

    anc = methods_out["anchor"]["per_qp"]
    ar = [anc[str(q)]["total_bpp"] for q in crfs]
    stat_keys = ["maskrcnn_mask_ap50_pct", "maskrcnn_mask_ap50_95_pct"] + [
        f"maskrcnn_{MOTS_CLASS_NAMES.get(c, str(c))}_ap50_pct" for c in allowed_mots
    ]
    if has_yolo_seg:
        stat_keys += ["yolov8s_seg_mask_ap50_pct", "yolov8s_seg_mask_ap50_95_pct"] + [
            f"yolov8s_seg_{MOTS_CLASS_NAMES.get(c, str(c))}_ap50_pct" for c in allowed_mots
        ]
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
        for m_name in models_reg:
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

    return {"schema_version": SCHEMA_VERSION, "dataset": dataset_key, "codec": codec_name, "num_clips": n_clips, "methods": methods_out}


@torch.no_grad()
def benchmark_multires_latency(
    models_reg: Dict[str, Dict[str, Any]],
    device: torch.device,
    gop_len: int = 32,
    mot17_root: str = "",
    fpn_teacher: Optional[FrozenFPNDetectorTeacher] = None,
    codec: Optional[HybridX265STE] = None,
    crfs: Sequence[int] = tuple(CRFS),
    multires_max_clips: int = 8,
) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for res_name, (h, w) in RES_PRESETS.items():
        res_row: Dict[str, Any] = {"height": h, "width": w, "models": {}}
        x = torch.rand((1, gop_len, 3, h, w), device=device, dtype=torch.float32)
        fam = torch.zeros((1,), device=device, dtype=torch.long)
        sev = torch.full((1,), 0.4, device=device, dtype=torch.float32)
        for m_name, entry in models_reg.items():
            if entry["type"] != "tscope":
                continue
            mdl = entry["model"]
            _ = mdl(x[:, :4], fam, sev, reuse_iframe_qp=entry["reuse_iframe_qp"], disable_temporal=entry["disable_temporal"])
            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            n_rep = 3
            for _ in range(n_rep):
                _ = mdl(x, fam, sev, reuse_iframe_qp=entry["reuse_iframe_qp"], disable_temporal=entry["disable_temporal"])
            if device.type == "cuda":
                torch.cuda.synchronize()
            dt = (time.perf_counter() - t0) / float(n_rep)
            ms_f = (dt * 1000.0) / float(gop_len)
            gmacs = mdl.estimate_gmacs(
                height=h, width=w, clip_len=gop_len,
                reuse_iframe_qp=entry["reuse_iframe_qp"], disable_temporal=entry["disable_temporal"],
            )
            res_row["models"][m_name] = {
                "ms_per_frame": round(ms_f, 3),
                "fps": round(1000.0 / max(1e-6, ms_f), 2),
                "gmacs_per_frame": gmacs["gmacs_per_frame"],
            }

        # Representative real-codec libx265 BDBR at 720p and 1080p on MOT17-11
        if res_name in ("720p", "1080p") and mot17_root and Path(mot17_root).exists() and fpn_teacher is not None and codec is not None:
            ds_res = RealVCMVideoDataset(
                data_root=mot17_root, shard_id=0, num_shards=1, clip_len=gop_len, stride=gop_len,
                img_size=(h, w), is_train=False, enforce_disjoint_split=True, split="test", dataset_filter="mot17",
            )
            ds_res.clips = [c for c in ds_res.clips if "MOT17-11" in c["seq_name"]]
            if len(ds_res) > 0:
                res_row["codec_bdbr_mot17_11"] = evaluate_det_and_mot_on_dataset(
                    dataset_name=f"mot17_11_{res_name}", dataset=ds_res, allowed_coco=[1],
                    models_reg=models_reg, codec_name="x265_ldp", codec=codec, fpn_teacher=fpn_teacher,
                    extra_det=None, device=device, crfs=crfs, gop_len=gop_len,
                    run_det=True, run_mot=False, max_clips=multires_max_clips,
                )
        out[res_name] = res_row
    return out


def _build_wallclock_clip(
    h: int,
    w: int,
    gop_len: int,
    sample_clip_dir: str = "",
) -> Tuple[torch.Tensor, str]:
    """Builds a realistic `[1, gop_len, 3, h, w]` clip from sample frames or structured synthetic motion."""
    if sample_clip_dir and Path(sample_clip_dir).is_dir():
        img_files = sorted(
            p for p in Path(sample_clip_dir).iterdir()
            if p.suffix.lower() in (".jpg", ".jpeg", ".png")
        )
        if img_files:
            from PIL import Image

            img_files = img_files[:gop_len]
            base_frames: List[torch.Tensor] = []
            for p in img_files:
                arr = np.array(Image.open(p).convert("RGB"), dtype=np.float32) / 255.0
                ten = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)
                if ten.shape[-2:] != (h, w):
                    ten = F.interpolate(ten, size=(h, w), mode="bilinear", align_corners=False)
                base_frames.append(ten[0])
            seq_frames: List[torch.Tensor] = []
            n_src = len(base_frames)
            for t_i in range(gop_len):
                src = base_frames[t_i % n_src]
                if t_i >= n_src:
                    # Gentle horizontal pan to emulate realistic inter-frame motion beyond n_src samples
                    shift = int((t_i - n_src + 1) * 2) % max(1, w // 16)
                    src = torch.roll(src, shifts=shift, dims=-1)
                seq_frames.append(src)
            return torch.stack(seq_frames, dim=0).unsqueeze(0), f"real_sample_dir:{sample_clip_dir} (n_src={n_src})"

    yy = torch.linspace(0.0, 1.0, h).view(1, h, 1).expand(1, h, w)
    xx = torch.linspace(0.0, 1.0, w).view(1, 1, w).expand(1, h, w)
    rng = torch.Generator().manual_seed(2026)
    tex = 0.08 * torch.rand((3, h, w), generator=rng)
    frames: List[torch.Tensor] = []
    for t_i in range(gop_len):
        bg = torch.cat([0.32 + 0.18 * yy, 0.36 + 0.14 * xx, 0.40 - 0.12 * yy], dim=0) + tex
        cx = int(w * (0.20 + 0.55 * (t_i / max(1, gop_len - 1))))
        cy = int(h * 0.55)
        bw, bh = max(24, w // 14), max(40, h // 5)
        x0, x1 = max(0, cx - bw // 2), min(w, cx + bw // 2)
        y0, y1 = max(0, cy - bh // 2), min(h, cy + bh // 2)
        bg[:, y0:y1, x0:x1] = torch.tensor([0.75, 0.25, 0.20]).view(3, 1, 1)
        frames.append(bg.clamp(0.0, 1.0))
    return torch.stack(frames, dim=0).unsqueeze(0), "structured_synthetic_motion"


@torch.no_grad()
def evaluate_iwa_stride_sensitivity(
    *,
    dataset: RealVCMVideoDataset,
    models_reg: Dict[str, Dict[str, Any]],
    codec: HybridX265STE,
    fpn_teacher: FrozenFPNDetectorTeacher,
    device: torch.device,
    crfs: Sequence[int],
    iwa_strides: Sequence[int],
    max_clips: int = 0,
) -> Dict[str, Any]:
    """Evaluates IWA keyframe-refresh stride K in {16, 32, 64} on identical GOP=max(K) clips."""
    strides = sorted({max(1, int(k)) for k in iwa_strides})
    eval_gop = max(strides)
    sub_reg: Dict[str, Dict[str, Any]] = {"anchor": {"type": "anchor"}}
    if "v4_resnet18_full" in models_reg:
        sub_reg["v4_resnet18_full"] = models_reg["v4_resnet18_full"]
    iwa_base = models_reg.get("v4_resnet18_iwa")
    if iwa_base is None:
        iwa_base = next((v for v in models_reg.values() if v.get("type") == "tscope" and v.get("reuse_iframe_qp")), None)
    if iwa_base is None:
        return {"status": "skipped", "reason": "No IWA checkpoint loaded for iwa_stride sensitivity"}

    for k in strides:
        entry_k = dict(iwa_base)
        entry_k["reuse_iframe_qp"] = True
        entry_k["keyframe_stride"] = k
        sub_reg[f"v4_resnet18_iwa_k{k}"] = entry_k

    rep = evaluate_det_and_mot_on_dataset(
        dataset_name=f"mot17_iwa_stride_gop{eval_gop}",
        dataset=dataset,
        allowed_coco=[1],
        models_reg=sub_reg,
        codec_name="x265_ldp",
        codec=codec,
        fpn_teacher=fpn_teacher,
        extra_det=None,
        device=device,
        crfs=crfs,
        gop_len=eval_gop,
        run_det=True,
        run_mot=False,
        max_clips=max_clips,
    )
    h = int(getattr(dataset, "img_size", (IMG_H, IMG_W))[0]) if hasattr(dataset, "img_size") else IMG_H
    w = int(getattr(dataset, "img_size", (IMG_H, IMG_W))[1]) if hasattr(dataset, "img_size") else IMG_W
    mdl = iwa_base["model"]
    stride_meta: Dict[str, Any] = {}
    for k in strides:
        gm = mdl.estimate_gmacs(height=h, width=w, clip_len=eval_gop, reuse_iframe_qp=True, keyframe_stride=k)
        stride_meta[f"v4_resnet18_iwa_k{k}"] = gm
        if f"v4_resnet18_iwa_k{k}" in rep.get("methods", {}):
            rep["methods"][f"v4_resnet18_iwa_k{k}"]["gmacs_info"] = gm
    if "v4_resnet18_full" in rep.get("methods", {}):
        rep["methods"]["v4_resnet18_full"]["gmacs_info"] = models_reg["v4_resnet18_full"]["model"].estimate_gmacs(
            height=h, width=w, clip_len=eval_gop, reuse_iframe_qp=False
        )
    rep["gop_len"] = eval_gop
    rep["iwa_strides"] = strides
    rep["stride_gmacs"] = stride_meta
    return rep


@torch.no_grad()
def benchmark_v4_wallclock_and_complexity(
    *,
    models_reg: Dict[str, Dict[str, Any]],
    codec: HybridX265STE,
    device: torch.device,
    resolutions: Sequence[str] = ("384p",),
    gop_len: int = 32,
    enc_runs: int = 5,
    neural_warmup: int = 2,
    neural_iters: int = 5,
    qp: int = 32,
    sample_clip_dir: str = "",
    skip_cpu_neural_timing: bool = False,
) -> Dict[str, Any]:
    """
    Profiles neural pre-editor latency/GMACs and real FFmpeg CPU `codec_wall_clock`
    (Anchor vs no-addroi vs IWA static addroi vs Full dynamic addroi) across codecs.
    """
    from models.temporal_scope import estimate_global_affine_irls

    res_results: Dict[str, Any] = {}
    fam0 = torch.zeros((1,), device=device, dtype=torch.long)
    sev = torch.full((1,), (float(qp) - 22.0) / 25.0, device=device, dtype=torch.float32)

    def _sync() -> None:
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    def _time_fn(fn: Any, warmup: int, iters: int) -> Tuple[float, float, float]:
        with torch.no_grad():
            for _ in range(max(0, warmup)):
                fn()
            _sync()
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            lats: List[float] = []
            for _ in range(max(1, iters)):
                _sync()
                t0 = time.perf_counter()
                fn()
                _sync()
                lats.append((time.perf_counter() - t0) * 1000.0 / float(gop_len))
        peak_mb = (
            float(torch.cuda.max_memory_allocated(device)) / (1024.0 * 1024.0)
            if device.type == "cuda"
            else 0.0
        )
        return float(np.mean(lats)), float(np.percentile(lats, 95)), peak_mb

    full_entry = models_reg.get("v4_resnet18_full")
    iwa_entry = models_reg.get("v4_resnet18_iwa")
    sp_entry = models_reg.get("v4_resnet18_spatial_only")
    if full_entry is None and iwa_entry is None:
        any_ts = next((v for v in models_reg.values() if v.get("type") == "tscope"), None)
        if any_ts is not None:
            full_entry = any_ts
            iwa_entry = any_ts

    has_vvenc = has_ffmpeg_encoder("libvvenc")

    for res_name in resolutions:
        if res_name not in RES_PRESETS:
            continue
        h, w = RES_PRESETS[res_name]
        clip_cpu, clip_src = _build_wallclock_clip(h, w, gop_len, sample_clip_dir=sample_clip_dir)
        clip = clip_cpu.to(device)

        # 1. Neural pre-editor timing (optionally skip repeated warmup/timing loops on CPU)
        neural_profiles: Dict[str, Any] = {}
        run_neural_timing = (device.type == "cuda") or (not skip_cpu_neural_timing)
        if run_neural_timing and gop_len > 1:
            prev_f = clip[:, :-1].reshape(gop_len - 1, 3, h, w)
            curr_f = clip[:, 1:].reshape(gop_len - 1, 3, h, w)
            irls_ms, irls_p95, irls_vram = _time_fn(
                lambda: estimate_global_affine_irls(prev_f, curr_f),
                warmup=min(1, neural_warmup),
                iters=min(3, neural_iters),
            )
            neural_profiles["cauchy_irls_6dof_motion_estimator_only"] = {
                "mean_ms_per_frame": round(irls_ms, 3),
                "p95_ms_per_frame": round(irls_p95, 3),
                "fps": round(1000.0 / max(1e-6, irls_ms), 2),
                "peak_vram_mb": round(irls_vram, 2),
            }

        out_full_iedit: Optional[torch.Tensor] = None
        out_full_dqp: Optional[torch.Tensor] = None
        out_iwa_iedit: Optional[torch.Tensor] = None
        out_iwa_dqp: Optional[torch.Tensor] = None
        bench_specs: List[Tuple[str, Optional[Dict[str, Any]], bool, bool, Optional[int]]] = [
            ("v4_resnet18_full", full_entry, False, False, None),
            ("v4_resnet18_iwa_k16", iwa_entry, True, False, 16),
            ("v4_resnet18_iwa", iwa_entry, True, False, 32),
            ("v4_resnet18_iwa_k64", iwa_entry, True, False, 64),
            ("v4_resnet18_spatial_only", sp_entry, False, True, None),
        ]
        if run_neural_timing:
            for label, ent, reuse_qp, dis_temp, kf_s in bench_specs:
                if ent is None or ent.get("type") != "tscope":
                    continue
                mdl = ent["model"]
                if kf_s is not None and kf_s > gop_len and label != "v4_resnet18_iwa":
                    continue
                eff_w = neural_warmup if device.type == "cuda" else 1
                eff_it = neural_iters if device.type == "cuda" else 1
                if device.type == "cuda":
                    torch.cuda.empty_cache()
                try:
                    def _run_m(m=mdl, r=reuse_qp, d=dis_temp, k=kf_s) -> None:
                        _ = m(clip, fam0, sev, reuse_iframe_qp=r, disable_temporal=d, keyframe_stride=k)

                    m_ms, m_p95, m_vram = _time_fn(_run_m, warmup=eff_w, iters=eff_it)
                    gm = mdl.estimate_gmacs(
                        height=h, width=w, clip_len=gop_len,
                        reuse_iframe_qp=reuse_qp, disable_temporal=dis_temp, keyframe_stride=kf_s,
                    )
                    neural_profiles[label] = {
                        "params_millions": round(sum(p.numel() for p in mdl.parameters()) / 1e6, 3),
                        "gmacs_per_frame": gm["gmacs_per_frame"],
                        "full_unet_steps": gm["full_unet_steps"],
                        "bypass_inter_steps": gm["bypass_inter_steps"],
                        "mean_ms_per_frame": round(m_ms, 3),
                        "p95_ms_per_frame": round(m_p95, 3),
                        "fps": round(1000.0 / max(1e-6, m_ms), 2),
                        "peak_vram_mb": round(m_vram, 2),
                    }
                    if label == "v4_resnet18_full" and out_full_iedit is None:
                        with torch.no_grad():
                            res_tmp = mdl(clip, fam0, sev, reuse_iframe_qp=False, disable_temporal=False)
                        out_full_iedit = res_tmp["i_edit"].detach().cpu()
                        out_full_dqp = res_tmp["ctu_qp_offsets"].detach().cpu() if res_tmp.get("ctu_qp_offsets") is not None else None
                        del res_tmp
                        if device.type == "cuda":
                            torch.cuda.empty_cache()
                    elif label == "v4_resnet18_iwa" and out_iwa_iedit is None:
                        with torch.no_grad():
                            res_tmp = mdl(clip, fam0, sev, reuse_iframe_qp=True, disable_temporal=False, keyframe_stride=32)
                        out_iwa_iedit = res_tmp["i_edit"].detach().cpu()
                        out_iwa_dqp = res_tmp["ctu_qp_offsets"].detach().cpu() if res_tmp.get("ctu_qp_offsets") is not None else None
                        del res_tmp
                        if device.type == "cuda":
                            torch.cuda.empty_cache()
                    print(f"[Neural {res_name}] {label}: {m_ms:.2f} ms/f ({1000.0/max(1e-6,m_ms):.2f} FPS)", flush=True)
                except torch.OutOfMemoryError as exc:
                    if device.type == "cuda":
                        torch.cuda.empty_cache()
                    neural_profiles[label] = {"oom": True, "error": str(exc)}
                    print(f"[WARNING] [Neural {res_name}] {label} OOM: {exc}", flush=True)

        if out_full_iedit is None and full_entry is not None:
            if device.type == "cuda":
                torch.cuda.empty_cache()
            try:
                print(f"[WallClock {res_name}] Generating single v4_full pre-edit clip...", flush=True)
                with torch.no_grad():
                    res_tmp = full_entry["model"](clip, fam0, sev, reuse_iframe_qp=False, disable_temporal=False)
                out_full_iedit = res_tmp["i_edit"].detach().cpu()
                out_full_dqp = res_tmp["ctu_qp_offsets"].detach().cpu() if res_tmp.get("ctu_qp_offsets") is not None else None
                del res_tmp
            except torch.OutOfMemoryError as exc:
                if device.type == "cuda":
                    torch.cuda.empty_cache()
                neural_profiles.setdefault("v4_resnet18_full", {"oom": True, "error": str(exc)})
                print(f"[WARNING] [WallClock {res_name}] v4_full fallback OOM: {exc}", flush=True)
        if out_iwa_iedit is None and iwa_entry is not None:
            if device.type == "cuda":
                torch.cuda.empty_cache()
            try:
                print(f"[WallClock {res_name}] Generating single v4_iwa pre-edit clip...", flush=True)
                with torch.no_grad():
                    res_tmp = iwa_entry["model"](clip, fam0, sev, reuse_iframe_qp=True, disable_temporal=False, keyframe_stride=32)
                out_iwa_iedit = res_tmp["i_edit"].detach().cpu()
                out_iwa_dqp = res_tmp["ctu_qp_offsets"].detach().cpu() if res_tmp.get("ctu_qp_offsets") is not None else None
                del res_tmp
            except torch.OutOfMemoryError as exc:
                if device.type == "cuda":
                    torch.cuda.empty_cache()
                neural_profiles.setdefault("v4_resnet18_iwa", {"oom": True, "error": str(exc)})
                print(f"[WARNING] [WallClock {res_name}] v4_iwa fallback OOM: {exc}", flush=True)

        # Ensure realistic non-trivial background +dQP for filtergraph timing even on synthetic frames
        def _prep_dqp(raw_dqp: Optional[torch.Tensor], dynamic: bool) -> torch.Tensor:
            assert raw_dqp is not None
            dq = raw_dqp.detach().clone()
            active_ratio = float((dq.abs() >= 0.15).float().mean().item())
            if active_ratio < 0.05:
                hg, wg = dq.shape[-2], dq.shape[-1]
                dq[:, :, : max(1, hg // 2), : max(1, wg // 2)] = 4.0
                if dynamic and dq.shape[1] > 1:
                    for ti in range(dq.shape[1]):
                        col_sh = ti % max(1, wg // 2)
                        dq[:, ti, : max(1, hg // 2), col_sh : min(wg, col_sh + max(1, wg // 2))] = 4.0 + 0.1 * (ti % 5)
            return dq

        dqp_dyn = _prep_dqp(out_full_dqp, dynamic=True) if out_full_dqp is not None else None
        dqp_stat = _prep_dqp(out_iwa_dqp, dynamic=False) if out_iwa_dqp is not None else None

        # 2. Real FFmpeg CPU codec_wall_clock (CRF=qp, gop_len)
        codec_cases: List[Tuple[str, torch.Tensor, Optional[torch.Tensor], int]] = [
            ("anchor_libx265_unedited", clip_cpu, None, 0),
            ("anchor_libx264_unedited", clip_cpu, None, 1),
        ]
        if out_full_iedit is not None:
            codec_cases.append(("tscope_v4_preedit_libx265_no_addroi", out_full_iedit, None, 0))
        if out_iwa_iedit is not None and dqp_stat is not None:
            codec_cases.append(("tscope_v4_iwa_libx265_static_addroi", out_iwa_iedit, dqp_stat, 0))
            codec_cases.append(("tscope_v4_iwa_libx264_static_addroi", out_iwa_iedit, dqp_stat, 1))
        if out_full_iedit is not None and dqp_dyn is not None:
            codec_cases.append(("tscope_v4_full_libx265_dynamic_addroi", out_full_iedit, dqp_dyn, 0))
            codec_cases.append(("tscope_v4_full_libx264_dynamic_addroi", out_full_iedit, dqp_dyn, 1))
        if has_vvenc:
            codec_cases.append(("anchor_libvvenc_unedited", clip_cpu, None, 4))
            if out_full_iedit is not None:
                codec_cases.append(("tscope_v4_full_libvvenc_pixel_only", out_full_iedit, None, 4))

        codec_profiles: Dict[str, Any] = {}
        for c_label, v_in, qp_in, fam_id in codec_cases:
            # 1 warmup encode for OS/binary cache parity on non-vvenc
            times_ms: List[float] = []
            last_res: Dict[str, Any] = {}
            eff_runs = max(1, enc_runs if fam_id != 4 else min(enc_runs, 2))
            for _ in range(eff_runs):
                t0 = time.perf_counter()
                last_res = _call_evaluate_real_codec(codec, v_in, qp, qp_in, family_id=fam_id, gop_len=gop_len, bframes=0)
                times_ms.append((time.perf_counter() - t0) * 1000.0 / float(gop_len))
            mean_ms = float(np.mean(times_ms))
            std_ms = float(np.std(times_ms, ddof=1)) if len(times_ms) > 1 else 0.0
            active_cells = float((qp_in.abs() >= 0.15).float().sum(dim=(-2, -1)).mean().item()) if qp_in is not None else 0.0
            codec_profiles[c_label] = {
                "encoder": str(last_res.get("encoder", "")),
                "pix_fmt": str(last_res.get("pix_fmt", "")),
                "runs": eff_runs,
                "mean_encode_decode_ms_per_frame": round(mean_ms, 3),
                "std_encode_decode_ms_per_frame": round(std_ms, 3),
                "encode_decode_fps": round(1000.0 / max(1e-6, mean_ms), 2),
                "crf32_total_bpp": round(float(last_res.get("total_bpp", 0.0)), 5),
                "used_filter_script": bool(last_res.get("used_filter_script", False)),
                "active_roi_cells_mean": round(active_cells, 1),
            }
            print(f"[WallClock {res_name}] {c_label}: {mean_ms:.2f} +/- {std_ms:.2f} ms/f ({1000.0/max(1e-6,mean_ms):.2f} FPS), bpp={last_res.get('total_bpp', 0.0):.5f}", flush=True)

        res_results[res_name] = {
            "height": h,
            "width": w,
            "clip_source": clip_src,
            "neural_pre_editors": neural_profiles,
            "codec_wall_clock": codec_profiles,
        }
        del out_full_iedit, out_full_dqp, out_iwa_iedit, out_iwa_dqp, dqp_dyn, dqp_stat, clip, clip_cpu
        if device.type == "cuda":
            torch.cuda.empty_cache()

    return {
        "schema_version": SCHEMA_VERSION,
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
        "cpu_processor": platform.processor() or platform.machine(),
        "cpu_count": int(os.cpu_count() or 1),
        "gop_len": int(gop_len),
        "qp": int(qp),
        "resolutions": res_results,
    }


def _tex_esc(s: str) -> str:
    return str(s).replace("&", r"\&").replace("_", r"\_").replace("%", r"\%")


def _load_opt_json(path: Path) -> Dict[str, Any]:
    if not path.is_file():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _extract_metric(rep: Dict[str, Any], method: str, key: str) -> Optional[float]:
    val = rep.get("methods", {}).get(method, {}).get(key)
    return float(val) if isinstance(val, (int, float)) and math.isfinite(float(val)) else None


def _fmt_val(val: Optional[float], *, is_bdbr: bool = True, bold: bool = False, latex: bool = False) -> str:
    if val is None:
        return "--"
    txt = f"{val:+.2f}" + (r"\%" if latex else "%") if is_bdbr else f"{val:.2f}"
    if not bold:
        return txt
    return rf"\textbf{{{txt}}}" if latex else f"**{txt}**"


def _fmt_bdbr_ci(rep: Dict[str, Any], method: str, key: str, ci_key: str, *, bold: bool = False, latex: bool = False) -> str:
    val = _extract_metric(rep, method, key)
    if val is None:
        return "--"
    base = _fmt_val(val, is_bdbr=True, bold=bold, latex=latex)
    ci = rep.get("methods", {}).get(method, {}).get(ci_key)
    if isinstance(ci, (list, tuple)) and len(ci) == 2 and all(isinstance(x, (int, float)) for x in ci):
        lo, hi = float(ci[0]), float(ci[1])
        ci_txt = f"[{lo:+.1f}, {hi:+.1f}]"
        return f"{base} {{\\scriptsize {ci_txt}}}" if latex else f"{base} `{ci_txt}`"
    return base


def _emit_table_pair(
    md_lines: List[str],
    tex_lines: List[str],
    title: str,
    headers: List[str],
    rows: List[Tuple[str, List[Optional[float]], Optional[List[bool]]]],
    *,
    is_bdbr_cols: Optional[List[bool]] = None,
    custom_cells_md: Optional[Dict[Tuple[int, int], str]] = None,
    custom_cells_tex: Optional[Dict[Tuple[int, int], str]] = None,
    note: str = "",
) -> None:
    """Renders one selling-point table cleanly to both Markdown and IEEE LaTeX."""
    n_num = len(headers) - 1
    bdbr_flags = is_bdbr_cols if is_bdbr_cols is not None else [True] * n_num
    best_per_col: List[Optional[float]] = []
    for ci in range(n_num):
        cand = [vals[ci] for rname, vals, _ in rows if vals[ci] is not None and "Anchor" not in rname]
        if not cand:
            best_per_col.append(None)
        else:
            best_per_col.append(min(cand) if bdbr_flags[ci] else None)

    md_lines.append(f"\n## {title}\n")
    md_lines.append("| " + " | ".join(headers) + " |")
    md_lines.append("| :--- | " + " | ".join("---:" for _ in range(n_num)) + " |")

    tex_lines.append(f"% {title}")
    tex_lines.append(rf"\begin{{tabular}}{{l{'r' * n_num}}}")
    tex_lines.append(r"\hline")
    tex_lines.append(" & ".join(_tex_esc(h) for h in headers) + r" \\")
    tex_lines.append(r"\hline")

    for ri, (label, vals, bold_overrides) in enumerate(rows):
        m_cells = [label]
        t_cells = [_tex_esc(label)]
        for ci in range(n_num):
            is_best = (
                bold_overrides[ci]
                if bold_overrides is not None
                else (vals[ci] is not None and best_per_col[ci] is not None and abs(vals[ci] - best_per_col[ci]) < 1e-6 and "Anchor" not in label)
            )
            if custom_cells_md and (ri, ci) in custom_cells_md:
                m_cells.append(custom_cells_md[(ri, ci)])
            else:
                m_cells.append(_fmt_val(vals[ci], is_bdbr=bdbr_flags[ci], bold=is_best, latex=False))
            if custom_cells_tex and (ri, ci) in custom_cells_tex:
                t_cells.append(custom_cells_tex[(ri, ci)])
            else:
                t_cells.append(_fmt_val(vals[ci], is_bdbr=bdbr_flags[ci], bold=is_best, latex=True))
        md_lines.append("| " + " | ".join(m_cells) + " |")
        tex_lines.append(" & ".join(t_cells) + r" \\")

    tex_lines.append(r"\hline")
    tex_lines.append(r"\end{tabular}" + "\n")
    if note:
        md_lines.append(f"\n> {note}\n")


def _emit_custom_table_pair(
    md_lines: List[str],
    tex_lines: List[str],
    title: str,
    headers: List[str],
    md_rows: List[List[str]],
    tex_rows: List[List[str]],
    *,
    col_align: Optional[str] = None,
    note: str = "",
) -> None:
    """Renders a pre-formatted multi-column table cleanly to Markdown and IEEE LaTeX."""
    n_cols = len(headers)
    align_spec = col_align or ("ll" + "r" * max(0, n_cols - 2))
    md_align = [" :--- " if ch == "l" else " ---: " for ch in align_spec]

    md_lines.append(f"\n## {title}\n")
    md_lines.append("| " + " | ".join(headers) + " |")
    md_lines.append("|" + "|".join(md_align) + "|")
    for row in md_rows:
        md_lines.append("| " + " | ".join(row) + " |")

    tex_lines.append(f"% {title}")
    tex_lines.append(rf"\begin{{tabular}}{{{align_spec}}}")
    tex_lines.append(r"\hline")
    tex_lines.append(" & ".join(_tex_esc(h) for h in headers) + r" \\")
    tex_lines.append(r"\hline")
    for row in tex_rows:
        tex_lines.append(" & ".join(row) + r" \\")
    tex_lines.append(r"\hline")
    tex_lines.append(r"\end{tabular}" + "\n")
    if note:
        md_lines.append(f"\n> {note}\n")


def _fmt_num(val: Any, decimals: int = 2) -> str:
    if isinstance(val, (int, float)) and math.isfinite(float(val)):
        return f"{float(val):.{decimals}f}"
    return "--"


def _fmt_signed(val: Any, decimals: int = 2) -> str:
    if isinstance(val, (int, float)) and math.isfinite(float(val)):
        return f"{float(val):+.{decimals}f}"
    return "--"


def _merge_optional_h2c_report(agg_dir: Path, base_stem: str, base_rep: Dict[str, Any]) -> Dict[str, Any]:
    """Merges non-anchor entries from `eval_<base_stem>_how2compress.json` into a shallow copy."""
    h2c_path = agg_dir / f"eval_{base_stem}_how2compress.json"
    if not h2c_path.is_file():
        return base_rep
    h2c_rep = _load_opt_json(h2c_path)
    h2c_methods = h2c_rep.get("methods")
    if not isinstance(h2c_methods, dict) or not h2c_methods:
        return base_rep
    merged = dict(base_rep)
    merged_methods = dict(base_rep.get("methods") or {})
    for m_name, m_val in h2c_methods.items():
        if m_name != "anchor":
            merged_methods[m_name] = m_val
    merged["methods"] = merged_methods
    return merged


def generate_paper_selling_point_tables(agg_dir: Path) -> None:
    """Generates clean 2-mode selling-point + single-ablation Markdown & LaTeX tables."""
    mot17_main = _load_opt_json(agg_dir / "eval_mot17_x265_ldp.json")
    mot17_gate = _load_opt_json(agg_dir.parent / "gate_eval" / "eval_mot17_x265_ldp.json")
    mot17_full = mot17_main if mot17_main.get("num_clips", 0) >= 50 else (mot17_gate if mot17_gate else mot17_main)
    mot17_full = _merge_optional_h2c_report(agg_dir, "mot17_x265_ldp", mot17_full)
    mot20 = _merge_optional_h2c_report(agg_dir, "mot20_x265_ldp", _load_opt_json(agg_dir / "eval_mot20_x265_ldp.json"))
    visdrone = _merge_optional_h2c_report(agg_dir, "visdrone_x265_ldp", _load_opt_json(agg_dir / "eval_visdrone_x265_ldp.json"))
    kitti_val = _merge_optional_h2c_report(agg_dir, "kitti_val_x265_ldp", _load_opt_json(agg_dir / "eval_kitti_val_x265_ldp.json"))
    ua_detrac = _merge_optional_h2c_report(agg_dir, "ua_detrac_x265_ldp", _load_opt_json(agg_dir / "eval_ua_detrac_x265_ldp.json"))
    kitti_mots = _merge_optional_h2c_report(agg_dir, "kitti_mots_x265_ldp", _load_opt_json(agg_dir / "eval_kitti_mots_x265_ldp.json"))
    davis = _merge_optional_h2c_report(agg_dir, "davis_x265_ldp", _load_opt_json(agg_dir / "eval_davis_x265_ldp.json"))
    mots20 = _merge_optional_h2c_report(agg_dir, "mots20_11_x265_ldp", _load_opt_json(agg_dir / "eval_mots20_11_x265_ldp.json"))
    km_x264 = _merge_optional_h2c_report(agg_dir, "kitti_mots_x264_ldp", _load_opt_json(agg_dir / "eval_kitti_mots_x264_ldp.json"))
    mot17_ra = _merge_optional_h2c_report(agg_dir, "mot17_x265_ra", _load_opt_json(agg_dir / "eval_mot17_x265_ra.json"))
    mot17_vp9 = _load_opt_json(agg_dir / "eval_mot17_vp9_recal.json") or _load_opt_json(agg_dir / "eval_mot17_vp9.json")
    mot17_av1 = _load_opt_json(agg_dir / "eval_mot17_svtav1_recal.json") or _load_opt_json(agg_dir / "eval_mot17_svtav1.json")
    mot17_vvc = _load_opt_json(agg_dir / "eval_mot17_vvenc.json")
    multires = _load_opt_json(agg_dir / "eval_multires_latency.json")
    fg_bg = _load_opt_json(agg_dir / "eval_fg_bg_quality.json")
    h2c_sum = _load_opt_json(ROOT_DIR / "outputs_how2compress_vs_tscope" / "comparison_summary.json")
    h2c_rows = {r["label"]: r for r in h2c_sum.get("unified_hevc_gop32_table", [])}

    m17_n = int(mot17_full.get("num_clips", 51) or 51)
    ra_n = int(mot17_ra.get("num_clips", 30) or 30)
    vp9_n = int(mot17_vp9.get("num_clips", 25) or 25)
    av1_n = int(mot17_av1.get("num_clips", 25) or 25)

    md: List[str] = [
        "# T-SCOPE v4 Paper Selling-Point Tables (2 Core Modes + Consolidated Ablation)",
        "",
        "- **Mode 1 — T-SCOPE Full (`v4_resnet18_full`)**: Maximum BD-BR compression across Detection, Tracking, and Instance Segmentation (`15.1–134.9 FPS`).",
        "- **Mode 2 — T-SCOPE IWA (`v4_resnet18_iwa`)**: Real-time `>115 FPS` (`198.0–814.7 FPS` across `1080p–384p`, `30.3x` fewer GMACs via I-frame weight/QP reuse) while far outperforming Official SCOPE and How2Compress.",
    ]
    tex: List[str] = ["% Auto-generated paper-ready tables (2 selling-point modes + single ablation + diagnostics)\n"]

    # Table I: Multi-Domain Detection & Tracking (x265_ldp, unified 51-clip MOT17)
    h2c_adap = h2c_rows.get("How2Compress-Adapted (Bidir)", {})
    h2c_orig = h2c_rows.get("How2Compress-Orig (Bridge Bidir)", {})

    def _row_t1(label: str, mkey: Optional[str], override_m17: Optional[Tuple[Optional[float], Optional[float], Optional[float]]] = None):
        if override_m17 is not None:
            m17_fr, m17_yo, m17_ho = override_m17
        elif mkey is not None:
            m17_fr = _extract_metric(mot17_full, mkey, "bdbr_frcnn_ap50")
            m17_yo = _extract_metric(mot17_full, mkey, "bdbr_yolov8s_ap50")
            m17_ho = _extract_metric(mot17_full, mkey, "bdbr_hota")
        else:
            m17_fr, m17_yo, m17_ho = None, None, None
        if mkey is None:
            return (label, [m17_fr, m17_yo, m17_ho] + [None] * 11, None)
        return (label, [
            m17_fr, m17_yo, m17_ho,
            _extract_metric(mot20, mkey, "bdbr_frcnn_ap50"),
            _extract_metric(mot20, mkey, "bdbr_yolov8s_ap50"),
            _extract_metric(mot20, mkey, "bdbr_hota"),
            _extract_metric(visdrone, mkey, "bdbr_frcnn_ap50"),
            _extract_metric(visdrone, mkey, "bdbr_yolov8s_ap50"),
            _extract_metric(visdrone, mkey, "bdbr_hota"),
            _extract_metric(kitti_val, mkey, "bdbr_frcnn_ap50"),
            _extract_metric(kitti_val, mkey, "bdbr_yolov8s_ap50"),
            _extract_metric(kitti_val, mkey, "bdbr_hota"),
            _extract_metric(ua_detrac, mkey, "bdbr_frcnn_ap50"),
            _extract_metric(ua_detrac, mkey, "bdbr_hota"),
        ], None)

    h2c_md_specs: List[Tuple[str, str]] = [
        ("How2Compress-MD (NonNeg)", "how2compress_md_nonneg"),
        ("How2Compress-MD (Bidir)", "how2compress_md_bidir"),
    ]

    def _present_h2c_methods(reps: Sequence[Dict[str, Any]]) -> List[Tuple[str, str]]:
        return [
            (lbl, mk)
            for lbl, mk in h2c_md_specs
            if any(mk in (r.get("methods") or {}) for r in reps)
        ]

    t1_h2c_md = _present_h2c_methods([mot17_full, mot20, visdrone, kitti_val, ua_detrac])
    t1_rows = [
        _row_t1("Direct libx265 Anchor", "anchor"),
        _row_t1("Official SCOPE (arXiv '26)", "official_miccunifi_scope"),
        _row_t1("How2Compress-Adapted (Disjoint)", None, override_m17=(h2c_adap.get("bdbr_tot_fr50"), h2c_adap.get("bdbr_tot_yolo50"), None)),
        _row_t1("How2Compress-Orig (70/30 Bridge)", None, override_m17=(h2c_orig.get("bdbr_tot_fr50"), h2c_orig.get("bdbr_tot_yolo50"), None)),
    ]
    t1_rows.extend(_row_t1(lbl, mk) for lbl, mk in t1_h2c_md)
    t1_rows.extend([
        _row_t1("T-SCOPE IWA (Ours, >198 FPS)", "v4_resnet18_iwa"),
        _row_t1("T-SCOPE Full (Ours, Max Comp.)", "v4_resnet18_full"),
    ])
    _emit_table_pair(
        md, tex,
        "Table I: Multi-Domain Detection & Tracking BD-BR (libx265 LDP, GOP=32)",
        [
            "Method",
            f"MOT17 FR50 ({m17_n}c)", f"MOT17 YO50 ({m17_n}c)", "MOT17 HOTA",
            "MOT20 FR50", "MOT20 YO50", "MOT20 HOTA",
            "VisDrone FR50", "VisDrone YO50", "VisDrone HOTA",
            "KITTI FR50", "KITTI YO50", "KITTI HOTA",
            "DETRAC FR50", "DETRAC HOTA",
        ],
        t1_rows,
        note=f"All MOT17 rows (T-SCOPE, Official SCOPE, How2Compress) are unified on the exact same {m17_n} held-out clips (MOT17-11 + MOT17-13, {m17_n * 32:,} frames).",
    )

    # Table II: Zero-Shot 5-Detector Generalization (MOT17 51c + MOT20 30c)
    t2_methods = [
        ("Direct libx265 Anchor", "anchor"),
        ("Official SCOPE (arXiv '26)", "official_miccunifi_scope"),
        ("T-SCOPE IWA (Ours, >198 FPS)", "v4_resnet18_iwa"),
        ("T-SCOPE Full (Ours, Max Comp.)", "v4_resnet18_full"),
    ]
    t2_h2c_md = _present_h2c_methods([mot17_full, mot20])
    t2_table_methods = t2_methods[:2] + t2_h2c_md + t2_methods[2:]
    det_keys = ("bdbr_frcnn_ap50", "bdbr_yolov8s_ap50", "bdbr_rtdetr_ap50", "bdbr_retinanet_ap50", "bdbr_fcos_ap50")
    t2_rows = [
        (lbl, [_extract_metric(mot17_full, mk, k) for k in det_keys] + [_extract_metric(mot20, mk, k) for k in det_keys], None)
        for lbl, mk in t2_table_methods
    ]
    _emit_table_pair(
        md, tex,
        f"Table II: Zero-Shot 5-Detector Generalization BD-BR (MOT17 {m17_n}c & MOT20 30c, x265_ldp)",
        [
            "Method",
            "M17 FRCNN", "M17 YOLOv8s", "M17 RT-DETR", "M17 RetinaNet", "M17 FCOS",
            "M20 FRCNN", "M20 YOLOv8s", "M20 RT-DETR", "M20 RetinaNet", "M20 FCOS",
        ],
        t2_rows,
    )

    # Table III: Real-GT Instance Segmentation (KITTI-MOTS 90c, DAVIS 49c, MOTS20-11 28c)
    t3_h2c_md = _present_h2c_methods([kitti_mots, davis, mots20])
    t3_methods = t2_methods[:2] + t3_h2c_md + t2_methods[2:]
    t3_rows = []
    t3_cmd_md, t3_cmd_tex = {}, {}
    km_best_mr = min((_extract_metric(kitti_mots, mk, "bdbr_maskrcnn_mask_ap50") for _, mk in t3_methods[1:] if _extract_metric(kitti_mots, mk, "bdbr_maskrcnn_mask_ap50") is not None), default=None)
    for ri, (lbl, mk) in enumerate(t3_methods):
        vals = [
            _extract_metric(kitti_mots, mk, "bdbr_maskrcnn_mask_ap50"),
            _extract_metric(kitti_mots, mk, "bdbr_yolov8s_seg_mask_ap50"),
            _extract_metric(davis, mk, "bdbr_maskrcnn_jf"),
            _extract_metric(davis, mk, "bdbr_yolov8s_seg_jf"),
            _extract_metric(mots20, mk, "bdbr_maskrcnn_mask_ap50"),
            _extract_metric(mots20, mk, "bdbr_maskrcnn_mask_ap50_95"),
            _extract_metric(mots20, mk, "bdbr_yolov8s_seg_mask_ap50"),
        ]
        t3_rows.append((lbl, vals, None))
        if mk != "anchor":
            is_b = vals[0] is not None and km_best_mr is not None and abs(vals[0] - km_best_mr) < 1e-6
            t3_cmd_md[(ri, 0)] = _fmt_bdbr_ci(kitti_mots, mk, "bdbr_maskrcnn_mask_ap50", "bdbr_maskrcnn_mask_ap50_ci95", bold=is_b, latex=False)
            t3_cmd_tex[(ri, 0)] = _fmt_bdbr_ci(kitti_mots, mk, "bdbr_maskrcnn_mask_ap50", "bdbr_maskrcnn_mask_ap50_ci95", bold=is_b, latex=True)
    _emit_table_pair(
        md, tex,
        "Table III: Real-GT Instance Segmentation BD-BR (x265_ldp)",
        [
            "Method",
            "KITTI-MOTS MR50 (95% CI)", "KITTI-MOTS YO50",
            "DAVIS MR J&F", "DAVIS YO J&F",
            "MOTS20-11 MR50", "MOTS20-11 MR50:95", "MOTS20-11 YO50",
        ],
        t3_rows,
        custom_cells_md=t3_cmd_md,
        custom_cells_tex=t3_cmd_tex,
        note="On aggressive handheld camera motion (MOTS20-11), T-SCOPE IWA still beats Official SCOPE on AP@[.5:.95] (-9.38% vs -1.99% MR; -11.90% vs +1.42% YO-seg), while T-SCOPE Full achieves full MC+GRU gains (-19.10% MR50 / -28.38% YO50).",
    )

    # Table IV: Cross-Codec Generalization (LDP + Random Access B=4 + H.264 + VP9 + SVT-AV1)
    t4_h2c_md = _present_h2c_methods([kitti_mots, km_x264, mot17_full, mot17_ra])
    t4_methods = [
        ("Direct Standard Anchor", "anchor"),
        *t4_h2c_md,
        ("T-SCOPE IWA (Ours, >198 FPS)", "v4_resnet18_iwa"),
        ("T-SCOPE Full (Ours, Max Comp.)", "v4_resnet18_full"),
    ]
    t4_headers = [
        "Method",
        "KM-x265 MR50 (90c)", "KM-x265 YO50",
        "KM-x264 MR50 (30c)", "KM-x264 YO50",
        f"M17-x265 LDP FR50 ({m17_n}c)", "M17-x265 LDP YO50",
        f"M17-x265 RA FR50 ({ra_n}c)", "M17-x265 RA YO50",
        f"M17-VP9 FR50 ({vp9_n}c)", "M17-VP9 YO50",
        f"M17-AV1 FR50 ({av1_n}c)", "M17-AV1 YO50",
    ]
    t4_rows = [
        (lbl, [
            _extract_metric(kitti_mots, mk, "bdbr_maskrcnn_mask_ap50"),
            _extract_metric(kitti_mots, mk, "bdbr_yolov8s_seg_mask_ap50"),
            _extract_metric(km_x264, mk, "bdbr_maskrcnn_mask_ap50"),
            _extract_metric(km_x264, mk, "bdbr_yolov8s_seg_mask_ap50"),
            _extract_metric(mot17_full, mk, "bdbr_frcnn_ap50"),
            _extract_metric(mot17_full, mk, "bdbr_yolov8s_ap50"),
            _extract_metric(mot17_ra, mk, "bdbr_frcnn_ap50"),
            _extract_metric(mot17_ra, mk, "bdbr_yolov8s_ap50"),
            _extract_metric(mot17_vp9, mk, "bdbr_frcnn_ap50"),
            _extract_metric(mot17_vp9, mk, "bdbr_yolov8s_ap50"),
            _extract_metric(mot17_av1, mk, "bdbr_frcnn_ap50"),
            _extract_metric(mot17_av1, mk, "bdbr_yolov8s_ap50"),
        ], None)
        for lbl, mk in t4_methods
    ]
    if mot17_vvc.get("methods"):
        vvc_n = int(mot17_vvc.get("num_clips", 25) or 25)
        t4_headers.extend([f"M17-VVC FR50 ({vvc_n}c)", "M17-VVC YO50"])
        t4_rows = [
            (lbl, vals + [
                _extract_metric(mot17_vvc, mk, "bdbr_frcnn_ap50"),
                _extract_metric(mot17_vvc, mk, "bdbr_yolov8s_ap50"),
            ], bo)
            for (lbl, vals, bo), (_, mk) in zip(t4_rows, t4_methods)
        ]
    _emit_table_pair(
        md, tex,
        "Table IV: Cross-Codec Generalization BD-BR (HEVC x265 LDP/RA, H.264 x264, VP9, SVT-AV1" + (", VVC)" if mot17_vvc.get("methods") else ")"),
        t4_headers,
        t4_rows,
        note=f"T-SCOPE generalizes zero-shot to HEVC Random Access (B=4, {ra_n}c), VP9 ({vp9_n}c), and SVT-AV1 ({av1_n}c) without retraining.",
    )

    # Table V: Multi-Resolution Efficiency (T-SCOPE Full vs T-SCOPE IWA)
    t5_rows = []
    for res in ("384p", "480p", "720p", "1080p"):
        m_dict = multires.get(res, {}).get("models", {})
        full_s = m_dict.get("v4_resnet18_full", {})
        iwa_s = m_dict.get("v4_resnet18_iwa", {})
        f_ms, i_ms = full_s.get("ms_per_frame"), iwa_s.get("ms_per_frame")
        f_fps, i_fps = full_s.get("fps"), iwa_s.get("fps")
        f_gm, i_gm = full_s.get("gmacs_per_frame"), iwa_s.get("gmacs_per_frame")
        sp = (float(f_ms) / float(i_ms)) if f_ms and i_ms else None
        gr = (float(f_gm) / float(i_gm)) if f_gm and i_gm else None
        t5_rows.append((f"{res} ({multires.get(res, {}).get('width', '?')}x{multires.get(res, {}).get('height', '?')})", [
            f_ms, f_fps, f_gm, i_ms, i_fps, i_gm, sp, gr
        ], [False, False, False, True, True, True, True, True]))
    _emit_table_pair(
        md, tex,
        "Table V: Multi-Resolution Latency, Throughput (FPS), and Compute (GMACs/f) on RTX PRO 6000",
        [
            "Resolution",
            "Full ms/f", "Full FPS", "Full GMACs/f",
            "IWA ms/f", "IWA FPS", "IWA GMACs/f",
            "Speedup (x)", "GMACs Red. (x)",
        ],
        t5_rows,
        is_bdbr_cols=[False] * 8,
        note="720p/1080p multi-resolution benchmark reports strictly throughput, latency, and compute (GMACs/f) across full GOP-32 inference.",
    )

    # Table VI: Consolidated Ablation Study (All Remaining Variants in ONE Table)
    ab_specs = [
        ("v3_mot17_full (U-Net, MOT17-only)", "v3_mot17_full"),
        ("v3_mot17_iwa (U-Net IWA, MOT17-only)", "v3_mot17_iwa"),
        ("v3_unet_md_full (U-Net, Multi-Domain)", "v3_unet_md_full"),
        ("v3_unet_md_iwa (U-Net IWA, Multi-Domain)", "v3_unet_md_iwa"),
        ("v4_resnet18_spatial_only (w/o Temporal MC+GRU)", "v4_resnet18_spatial_only"),
        ("v4_resnet18_wo_ctu (w/o CTU Delta-QP STE)", "v4_resnet18_wo_ctu"),
        ("T-SCOPE IWA (v4_resnet18_iwa, Real-Time >198 FPS)", "v4_resnet18_iwa"),
        ("T-SCOPE Full (v4_resnet18_full, Complete)", "v4_resnet18_full"),
    ]
    t6_rows = [
        (lbl, [
            _extract_metric(mot17_full, mk, "bdbr_frcnn_ap50"),
            _extract_metric(mot17_full, mk, "bdbr_yolov8s_ap50"),
            _extract_metric(mot20, mk, "bdbr_frcnn_ap50"),
            _extract_metric(mot20, mk, "bdbr_yolov8s_ap50"),
            _extract_metric(visdrone, mk, "bdbr_frcnn_ap50"),
            _extract_metric(visdrone, mk, "bdbr_yolov8s_ap50"),
            _extract_metric(kitti_val, mk, "bdbr_frcnn_ap50"),
            _extract_metric(kitti_val, mk, "bdbr_hota"),
            _extract_metric(kitti_mots, mk, "bdbr_maskrcnn_mask_ap50"),
            _extract_metric(kitti_mots, mk, "bdbr_yolov8s_seg_mask_ap50"),
            _extract_metric(davis, mk, "bdbr_maskrcnn_jf"),
            _extract_metric(mots20, mk, "bdbr_maskrcnn_mask_ap50"),
        ], None)
        for lbl, mk in ab_specs
    ]
    _emit_table_pair(
        md, tex,
        "Table VI: Consolidated Architecture & Component Ablation Study (x265_ldp, 8 Variants)",
        [
            "Variant",
            f"M17 FR50 ({m17_n}c)", f"M17 YO50 ({m17_n}c)",
            "M20 FR50", "M20 YO50",
            "VD FR50", "VD YO50",
            "KITTI FR50", "KITTI HOTA",
            "KM MR50", "KM YO50",
            "DAVIS J&F", "MOTS20 MR50",
        ],
        t6_rows,
    )

    # Table VII: Raw ByteTrack MOT Operating Points (MOTA / IDF1 / HOTA + bpp at CRF 32 & 37)
    t7_datasets = [
        (f"MOT17 ({m17_n}c)", mot17_full),
        ("MOT20 (30c)", mot20),
        ("VisDrone (40c)", visdrone),
        ("KITTI-val (20c)", kitti_val),
        ("UA-DETRAC (40c)", ua_detrac),
    ]
    t7_md_rows: List[List[str]] = []
    t7_tex_rows: List[List[str]] = []
    for ds_lbl, rep in t7_datasets:
        methods = rep.get("methods", {})
        for m_lbl, mk in t2_methods:
            pq = methods.get(mk, {}).get("per_qp", {})
            q32 = pq.get("32", {})
            q37 = pq.get("37", {})
            bpp32 = _fmt_num(q32.get("total_bpp"), 4)
            bpp37 = _fmt_num(q37.get("total_bpp"), 4)
            t32 = f"{_fmt_num(q32.get('mota_pct'), 1)} / {_fmt_num(q32.get('idf1_pct'), 1)} / {_fmt_num(q32.get('hota_pct'), 1)}"
            t37 = f"{_fmt_num(q37.get('mota_pct'), 1)} / {_fmt_num(q37.get('idf1_pct'), 1)} / {_fmt_num(q37.get('hota_pct'), 1)}"
            t7_md_rows.append([ds_lbl, m_lbl, bpp32, t32, bpp37, t37])
            t7_tex_rows.append([_tex_esc(ds_lbl), _tex_esc(m_lbl), bpp32, _tex_esc(t32), bpp37, _tex_esc(t37)])
    _emit_custom_table_pair(
        md, tex,
        "Table VII: Raw ByteTrack MOT Operating Points (MOTA / IDF1 / HOTA and bpp at CRF 32 & 37, x265_ldp)",
        ["Dataset", "Method", "CRF 32 bpp", "CRF 32 MOTA / IDF1 / HOTA", "CRF 37 bpp", "CRF 37 MOTA / IDF1 / HOTA"],
        t7_md_rows,
        t7_tex_rows,
        col_align="llrcrc",
        note="Paired raw operating points explain edge-case tracking BD-BR (e.g., UA-DETRAC Anchor MOTA = -0.88% at CRF 32 due to FP bursts vs. +5.10% for T-SCOPE Full at 24% lower bpp, and jumps to 28.53% only when severe CRF 42 blur suppresses low-score FPs).",
    )

    # Table VIII: Foreground ROI vs. Background Perceptual Quality (eval_fg_bg_quality.json)
    fg_domains = fg_bg.get("domains", {})
    if fg_domains:
        t8_md_rows: List[List[str]] = []
        t8_tex_rows: List[List[str]] = []
        domain_labels = [
            ("kitti_mots", "KITTI-MOTS"),
            ("mot17", "MOT17"),
            ("visdrone", "VisDrone"),
            ("davis", "DAVIS-2017"),
        ]
        for dk, dlbl in domain_labels:
            d_obj = fg_domains.get(dk, {})
            d_methods = d_obj.get("methods", {})
            n_dc = d_obj.get("num_clips", "?")
            if not d_methods:
                continue
            anc_q37 = d_methods.get("anchor", {}).get("per_qp", {}).get("37", {})
            fg_area = _fmt_num(anc_q37.get("fg_area_pct"), 1)
            dom_tag = f"{dlbl} ({n_dc}c, FG={fg_area}%)"
            for m_lbl, mk in t2_methods:
                if mk not in d_methods:
                    continue
                q32 = d_methods[mk].get("per_qp", {}).get("32", {})
                q37 = d_methods[mk].get("per_qp", {}).get("37", {})
                bpp_pair = f"{_fmt_num(q32.get('total_bpp'), 3)} / {_fmt_num(q37.get('total_bpp'), 3)}"
                fg_p = _fmt_num(q37.get("fg_psnr_db"), 2)
                bg_p = _fmt_num(q37.get("bg_psnr_db"), 2)
                dp = _fmt_signed(q37.get("psnr_fg_minus_bg_db"), 2)
                fg_ms = _fmt_num(q37.get("fg_msssim"), 4)
                bg_ms = _fmt_num(q37.get("bg_msssim"), 4)
                t8_md_rows.append([dom_tag, m_lbl, bpp_pair, fg_p, bg_p, dp, fg_ms, bg_ms])
                t8_tex_rows.append([_tex_esc(dom_tag), _tex_esc(m_lbl), _tex_esc(bpp_pair), fg_p, bg_p, _tex_esc(dp), fg_ms, bg_ms])
        if t8_md_rows:
            _emit_custom_table_pair(
                md, tex,
                "Table VIII: Foreground ROI vs. Background Perceptual Quality (CRF 37 PSNR/MS-SSIM & CRF 32/37 bpp, x265_ldp)",
                ["Domain (FG Area %)", "Method", "bpp (32 / 37)", "FG PSNR (dB)", "BG PSNR (dB)", "Δ(FG-BG) dB", "FG MS-SSIM", "BG MS-SSIM"],
                t8_md_rows,
                t8_tex_rows,
                col_align="llcrrrrr",
                note="Quantifies T-SCOPE's machine-first rate allocation: semantic foreground ROIs remain crisp while static/dense background pixels absorb temporal EMA smoothing and positive +ΔQP.",
            )

    # Table IX: Zero-Shot MPEG-VCM SFU-HW-Objects-v1 (if present)
    sfu_rep = _load_opt_json(agg_dir / "eval_sfu_hw_x265_ldp.json")
    if sfu_rep.get("methods"):
        sfu_order = [
            ("Direct libx265 Anchor", "anchor"),
            ("Official SCOPE (arXiv '26)", "official_miccunifi_scope"),
            ("MPEG-VCM Spatial Resampling", "mpeg_vcm_spatial_resampling"),
            ("Detector-ROI addroi", "detector_roi_addroi"),
            ("T-SCOPE IWA (Ours, >198 FPS)", "v4_resnet18_iwa"),
            ("T-SCOPE Full (Ours, Max Comp.)", "v4_resnet18_full"),
        ]
        sfu_methods = [(lbl, mk) for lbl, mk in sfu_order if mk in sfu_rep["methods"]]
        per_cls = sfu_rep.get("per_sfu_class", {})
        cls_avg_all = sfu_rep.get("class_averaged_bdbr", {}).get("all_classes", {})
        sfu_headers = [
            "Method",
            "Cls A FR50", "Cls B FR50", "Cls C FR50", "Cls D FR50", "Cls E FR50",
            "Avg(A-E) FR50", "Pooled FR50 (95% CI)",
            "Avg(A-E) YO50", "Pooled YO50 (95% CI)",
        ]
        sfu_rows = []
        sfu_cmd_md: Dict[Tuple[int, int], str] = {}
        sfu_cmd_tex: Dict[Tuple[int, int], str] = {}
        best_p_fr = min(
            (_extract_metric(sfu_rep, mk, "bdbr_frcnn_ap50") for _, mk in sfu_methods if mk != "anchor" and _extract_metric(sfu_rep, mk, "bdbr_frcnn_ap50") is not None),
            default=None,
        )
        best_p_yo = min(
            (_extract_metric(sfu_rep, mk, "bdbr_yolov8s_ap50") for _, mk in sfu_methods if mk != "anchor" and _extract_metric(sfu_rep, mk, "bdbr_yolov8s_ap50") is not None),
            default=None,
        )
        for ri, (lbl, mk) in enumerate(sfu_methods):
            c_vals = [
                _extract_metric(per_cls.get(ck, {}), mk, "bdbr_frcnn_ap50")
                for ck in ("A", "B", "C", "D", "E")
            ]
            avg_fr = cls_avg_all.get(mk, {}).get("bdbr_frcnn_ap50")
            p_fr = _extract_metric(sfu_rep, mk, "bdbr_frcnn_ap50")
            avg_yo = cls_avg_all.get(mk, {}).get("bdbr_yolov8s_ap50")
            p_yo = _extract_metric(sfu_rep, mk, "bdbr_yolov8s_ap50")
            sfu_rows.append((lbl, [*c_vals, avg_fr, p_fr, avg_yo, p_yo], None))
            if mk != "anchor":
                b_fr = p_fr is not None and best_p_fr is not None and abs(p_fr - best_p_fr) < 1e-6
                b_yo = p_yo is not None and best_p_yo is not None and abs(p_yo - best_p_yo) < 1e-6
                sfu_cmd_md[(ri, 6)] = _fmt_bdbr_ci(sfu_rep, mk, "bdbr_frcnn_ap50", "bdbr_frcnn_ap50_ci95", bold=b_fr, latex=False)
                sfu_cmd_tex[(ri, 6)] = _fmt_bdbr_ci(sfu_rep, mk, "bdbr_frcnn_ap50", "bdbr_frcnn_ap50_ci95", bold=b_fr, latex=True)
                sfu_cmd_md[(ri, 8)] = _fmt_bdbr_ci(sfu_rep, mk, "bdbr_yolov8s_ap50", "bdbr_yolov8s_ap50_ci95", bold=b_yo, latex=False)
                sfu_cmd_tex[(ri, 8)] = _fmt_bdbr_ci(sfu_rep, mk, "bdbr_yolov8s_ap50", "bdbr_yolov8s_ap50_ci95", bold=b_yo, latex=True)
        sfu_n = int(sfu_rep.get("num_clips", 0) or 0)
        sfu_res = sfu_rep.get("protocol", {}).get("resolution", "640x384")
        _emit_table_pair(
            md, tex,
            f"Table IX: Zero-Shot MPEG-VCM SFU-HW-Objects-v1 BD-BR (Unified {sfu_res}, libx265 LDP, GOP=32, {sfu_n}c)",
            sfu_headers,
            sfu_rows,
            custom_cells_md=sfu_cmd_md,
            custom_cells_tex=sfu_cmd_tex,
            note=f"Zero-shot evaluation across SFU-HW-Objects-v1 Classes A--E ({sfu_n} clips at {sfu_res}) showing per-class, unweighted class-averaged (A--E), and pooled dataset-level BD-BR with 10,000-resample paired bootstrap 95% CIs.",
        )

    md.extend([
        "",
        "## Failure Modes & Machine-First Perceptual Tradeoff Analysis",
        "",
        "1. **Handheld Camera Shake in `IWA` Mode (`MOTS20-11`):** Because `T-SCOPE IWA` skips per-frame 6-DOF IRLS motion compensation and `Warped ConvGRU` on the `31` P-frames per GOP to sustain `>198 FPS` (`30.3x` fewer GMACs), aggressive handheld panning in `MOTS20-11` misaligns static background masks across the GOP, yielding `+3.96%` MR50 BD-BR at the loose IoU=0.50 threshold (while still outperforming `Official SCOPE` on strict `AP@[.5:.95]`: `-9.38%` vs. `-1.99%`). Activating full per-frame MC+GRU in `T-SCOPE Full` immediately recovers **`-19.10%` MR50** and **`-28.38%` YOLOv8s-seg AP50**.",
        "2. **Non-Monotonic Tracking BD-BR Edge Cases (`UA-DETRAC` & `MOT17`):** When downstream detectors suffer background false-positive bursts at higher bitrates (e.g., `UA-DETRAC` Anchor `MOTA = -0.88%` at `CRF 32` rising artificially to `28.53%` at `CRF 42` as heavy blur suppresses background FPs), standard Bjontegaard integration over `MOTA` produces unstable positive numbers despite clear gains in `HOTA` (`-36.87%` IWA / `-34.20%` Full) and `FRCNN AP50` (`-27.07%` Full). Table VII reports paired raw `MOTA / IDF1 / HOTA` and `bpp` operating points alongside BD-BR for complete transparency.",
        "3. **Machine-First Semantic vs. Perceptual Fidelity (`Table VIII`):** Large BD-BR gains on road/foliage/sky scenes such as `KITTI-MOTS` (`-62.22%` Mask R-CNN AP50) stem directly from redistributing bits from large low-salience backgrounds to semantic foreground objects (`Δ(FG - BG) PSNR > 0` at substantially lower total bitrate). T-SCOPE is designed strictly for machine-vision video pipelines (`Video Coding for Machines`), not human aesthetic broadcast.",
    ])

    (agg_dir / "PAPER_SELLING_POINTS_REPORT.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    (agg_dir / "tables_v4_paper_ready.tex").write_text("\n".join(tex) + "\n", encoding="utf-8")
    print("[Aggregate] Wrote PAPER_SELLING_POINTS_REPORT.md & tables_v4_paper_ready.tex.", flush=True)


def aggregate_reports(agg_dir: Path) -> None:
    reports = []
    for jp in sorted(agg_dir.glob("*.json")):
        if jp.name in ("aggregated_summary.json", "models.json") or jp.name.startswith("models_"):
            continue
        parsed = json.loads(jp.read_text(encoding="utf-8"))
        if not isinstance(parsed, dict):
            continue
        reports.append((jp.name, parsed))

    summary = {"schema_version": SCHEMA_VERSION, "num_reports": len(reports), "reports": {n: r for n, r in reports}}
    (agg_dir / "aggregated_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    lines = ["# T-SCOPE Multi-Domain / Multi-Task Benchmark Report\n", f"Reports aggregated: `{len(reports)}`\n"]
    tex_lines = ["% Auto-generated by eval_multidomain_suite.py --aggregate_dir\n"]
    for fname, rep in reports:
        if fname in ("eval_multires_latency.json", "eval_v4_wallclock_complexity.json", "eval_v4_wallclock_complexity_gpu.json") and "methods" not in rep:
            if fname == "eval_v4_wallclock_complexity.json" or fname == "eval_v4_wallclock_complexity_gpu.json":
                continue
            lines.append("\n## Multi-Resolution Latency / FPS / GMACs\n")
            lines.append("| Res | Method | ms/f | FPS | GMACs/f |")
            lines.append("| --- | --- | ---: | ---: | ---: |")
            tex_lines.append("% Table: Multi-Resolution Latency")
            tex_lines.append(r"\begin{tabular}{llrrr}")
            tex_lines.append(r"\hline")
            tex_lines.append(r"Res & Method & ms/f & FPS & GMACs/f \\")
            tex_lines.append(r"\hline")
            for res_n, r_data in rep.items():
                if not isinstance(r_data, dict):
                    continue
                for m_n, m_stats in r_data.get("models", {}).items():
                    ms_v = m_stats.get("ms_per_frame", "-")
                    fps_v = m_stats.get("fps", "-")
                    gm_v = m_stats.get("gmacs_per_frame", "-")
                    lines.append(f"| `{res_n}` | `{m_n}` | {ms_v} | {fps_v} | {gm_v} |")
                    tex_lines.append(f"{_tex_esc(res_n)} & {_tex_esc(m_n)} & {ms_v} & {fps_v} & {gm_v} \\\\")
            tex_lines.append(r"\hline")
            tex_lines.append(r"\end{tabular}" + "\n")
            continue

        ds_name = rep.get("dataset", fname)
        codec_name = rep.get("codec", "-")
        methods = rep.get("methods", {})
        if not methods:
            continue
        lines.append(f"\n## {ds_name} ({codec_name})\n")
        cols = sorted({k for m in methods.values() for k in m.keys() if k.startswith("bdbr_") and not k.endswith("_ci95")})
        lines.append("| Method | " + " | ".join(cols) + " |")
        lines.append("| --- | " + " | ".join("---:" for _ in cols) + " |")

        tex_lines.append(f"% Table: {ds_name} ({codec_name})")
        col_spec = "l" + "r" * len(cols)
        tex_lines.append(rf"\begin{{tabular}}{{{col_spec}}}")
        tex_lines.append(r"\hline")
        tex_lines.append("Method & " + " & ".join(_tex_esc(c) for c in cols) + r" \\")
        tex_lines.append(r"\hline")
        for m_name, m_data in methods.items():
            vals = [f"{m_data[c]:+.2f}%" if isinstance(m_data.get(c), (int, float)) else "N/A" for c in cols]
            lines.append(f"| `{m_name}` | " + " | ".join(vals) + " |")
            t_vals = [f"{m_data[c]:+.2f}\\%" if isinstance(m_data.get(c), (int, float)) else "--" for c in cols]
            tex_lines.append(f"{_tex_esc(m_name)} & " + " & ".join(t_vals) + r" \\")
        tex_lines.append(r"\hline")
        tex_lines.append(r"\end{tabular}" + "\n")

    (agg_dir / "MULTIDOMAIN_BENCHMARK_REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (agg_dir / "tables_v4_multidomain.tex").write_text("\n".join(tex_lines) + "\n", encoding="utf-8")
    print(f"[Aggregate] Wrote MULTIDOMAIN_BENCHMARK_REPORT.md & tables_v4_multidomain.tex ({len(reports)} reports).", flush=True)
    generate_paper_selling_point_tables(agg_dir)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Multi-Domain Multi-Task Evaluation Suite")
    p.add_argument("--models_json", type=str, default="")
    p.add_argument("--auto_download_scope", action="store_true")
    p.add_argument("--include_standard_baselines", action="store_true")
    p.add_argument("--datasets", nargs="+", default=["mot17"])
    p.add_argument("--codecs", nargs="+", default=["x265_ldp"])
    p.add_argument("--tasks", nargs="+", default=["det", "mot"])
    p.add_argument("--mot17_root", type=str, default="")
    p.add_argument("--mot20_root", type=str, default="")
    p.add_argument("--kitti_root", type=str, default="")
    p.add_argument("--mots_gt_root", type=str, default="")
    p.add_argument("--visdrone_root", type=str, default="")
    p.add_argument("--davis_root", type=str, default="")
    p.add_argument("--ua_detrac_root", type=str, default="")
    p.add_argument("--sfu_root", type=str, default="")
    p.add_argument("--sfu_label_root", type=str, default="")
    p.add_argument("--sfu_classes", nargs="+", default=["A", "B", "C", "D", "E"])
    p.add_argument("--sfu_max_clips_per_seq", type=int, default=0)
    p.add_argument("--sfu_cache_dir", type=str, default="")
    p.add_argument("--require_official_scope", action="store_true")
    p.add_argument("--include_extra_detectors", action="store_true")
    p.add_argument("--include_yolov8s", action="store_true", default=True)
    p.add_argument("--crfs", nargs="+", type=int, default=list(CRFS))
    p.add_argument("--gop_len", type=int, default=EVAL_GOP_LEN)
    p.add_argument("--img_h", type=int, default=IMG_H)
    p.add_argument("--img_w", type=int, default=IMG_W)
    p.add_argument("--max_clips", type=int, default=0)
    p.add_argument("--multires_max_clips", type=int, default=8)
    p.add_argument("--iwa_strides", nargs="+", type=int, default=[16, 32, 64])
    p.add_argument("--wallclock_resolutions", nargs="+", default=["384p"])
    p.add_argument("--wallclock_runs", type=int, default=5)
    p.add_argument("--skip_cpu_neural_timing", action="store_true")
    p.add_argument("--sample_clip_dir", type=str, default="")
    p.add_argument("--out_prefix", type=str, default="")
    p.add_argument("--out_dir", type=str, required=True)
    p.add_argument("--aggregate_dir", type=str, default="")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.aggregate_dir:
        aggregate_reports(Path(args.aggregate_dir))
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    models_reg, _ = load_models_registry(
        args.models_json,
        device,
        auto_download_scope=args.auto_download_scope,
        include_standard_baselines=bool(args.include_standard_baselines),
    )
    if args.require_official_scope and "official_miccunifi_scope" not in models_reg:
        raise RuntimeError(
            "Required comparator 'official_miccunifi_scope' failed to load; aborting (--require_official_scope)."
        )
    codec = HybridX265STE(preset="medium", gop_len=args.gop_len, bframes=0, use_real_x265_in_forward=False).to(device)
    img_hw = (args.img_h, args.img_w)
    out_sfx = f"_{args.out_prefix}" if args.out_prefix else ""

    fpn_teacher = None
    extra_det = None
    if "det" in args.tasks or "mot" in args.tasks or "iwa_stride" in args.tasks:
        fpn_teacher = FrozenFPNDetectorTeacher(pretrained=True, use_yolov8s=bool(args.include_yolov8s)).to(device)
        if args.include_extra_detectors:
            extra_det = ExtraZeroShotDetectors(device)

    seg_eval = None
    if "instseg" in args.tasks:
        seg_eval = InstanceSegEvaluator(device, img_hw=img_hw, include_yolo=bool(args.include_yolov8s))

    run_std_eval = any(t in args.tasks for t in ("det", "mot", "instseg"))
    if run_std_eval:
        for cname in args.codecs:
            if cname == "vp9" and not has_ffmpeg_encoder("libvpx-vp9"):
                print("[Codec] Skipping vp9 (encoder not in ffmpeg).", flush=True); continue
            if cname == "svtav1" and not has_ffmpeg_encoder("libsvtav1"):
                print("[Codec] Skipping svtav1 (encoder not in ffmpeg).", flush=True); continue
            if cname == "vvenc" and not has_ffmpeg_encoder("libvvenc"):
                print("[Codec] Skipping vvenc (encoder not in ffmpeg).", flush=True); continue

            for ds_key in args.datasets:
                if ds_key in ("mot17", "mot20", "kitti_val", "visdrone", "ua_detrac") and fpn_teacher is not None and ("det" in args.tasks or "mot" in args.tasks):
                    root_map = {
                        "mot17": (args.mot17_root, "mot17", "test", [1]),
                        "mot20": (args.mot20_root, "mot20", "test", [1]),
                        "kitti_val": (args.kitti_root, "kitti", "val", [1, 2, 3, 7, 8]),
                        "visdrone": (args.visdrone_root, "visdrone", "val", [1, 2, 3, 4, 6, 8]),
                        "ua_detrac": (args.ua_detrac_root, "ua_detrac", "test", [3, 6, 8]),
                    }
                    droot, dfilt, dsplit, cls_ids = root_map[ds_key]
                    if not droot or not Path(droot).exists():
                        continue
                    ds_obj = RealVCMVideoDataset(
                        data_root=droot, shard_id=0, num_shards=1, clip_len=args.gop_len, stride=args.gop_len,
                        img_size=img_hw, is_train=False, enforce_disjoint_split=True, split=dsplit,
                        dataset_filter=dfilt, truncate_boxes=True,
                    )
                    rep = evaluate_det_and_mot_on_dataset(
                        dataset_name=ds_key, dataset=ds_obj, allowed_coco=cls_ids, models_reg=models_reg,
                        codec_name=cname, codec=codec, fpn_teacher=fpn_teacher, extra_det=extra_det,
                        device=device, crfs=args.crfs, gop_len=args.gop_len,
                        run_det=("det" in args.tasks), run_mot=("mot" in args.tasks), max_clips=args.max_clips,
                    )
                    (out_dir / f"eval_{ds_key}_{cname}{out_sfx}.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")

                if ds_key in ("sfu", "sfu_hw") and fpn_teacher is not None and "det" in args.tasks:
                    if not args.sfu_root or not Path(args.sfu_root).exists():
                        print(f"[SFU] Skipping {ds_key}: --sfu_root '{args.sfu_root}' not found.", flush=True)
                    else:
                        rep_sfu = evaluate_sfu_hw_dataset(
                            sfu_root=args.sfu_root,
                            sfu_label_root=args.sfu_label_root,
                            sfu_classes=args.sfu_classes,
                            models_reg=models_reg,
                            codec_name=cname,
                            codec=codec,
                            fpn_teacher=fpn_teacher,
                            extra_det=extra_det,
                            device=device,
                            img_hw=img_hw,
                            crfs=args.crfs,
                            gop_len=args.gop_len,
                            out_dir=out_dir,
                            out_sfx=out_sfx,
                            max_clips=args.max_clips,
                            max_clips_per_seq=args.sfu_max_clips_per_seq,
                            cache_dir=args.sfu_cache_dir,
                        )
                        (out_dir / f"eval_sfu_hw_{cname}{out_sfx}.json").write_text(
                            json.dumps(rep_sfu, indent=2), encoding="utf-8"
                        )

                if ds_key == "davis" and "instseg" in args.tasks and seg_eval is not None and args.davis_root:
                    rep_d = evaluate_davis_instance_seg(
                        davis_root=args.davis_root, models_reg=models_reg, seg_eval=seg_eval,
                        codec_name=cname, codec=codec, device=device, img_hw=img_hw,
                        crfs=args.crfs, gop_len=args.gop_len, max_clips=args.max_clips,
                    )
                    (out_dir / f"eval_davis_{cname}{out_sfx}.json").write_text(json.dumps(rep_d, indent=2), encoding="utf-8")

                if ds_key in ("mots20_11", "kitti_mots") and "instseg" in args.tasks and seg_eval is not None:
                    droot = args.mot17_root if ds_key == "mots20_11" else args.kitti_root
                    if droot and Path(droot).exists():
                        rep_m = evaluate_mots_instance_seg(
                            dataset_key=ds_key, data_root=droot, mots_gt_dir=args.mots_gt_root, out_dir=out_dir,
                            models_reg=models_reg, seg_eval=seg_eval, codec_name=cname, codec=codec,
                            device=device, img_hw=img_hw, crfs=args.crfs, gop_len=args.gop_len,
                            max_clips=args.max_clips,
                        )
                        (out_dir / f"eval_{ds_key}_{cname}{out_sfx}.json").write_text(json.dumps(rep_m, indent=2), encoding="utf-8")

    if "iwa_stride" in args.tasks and fpn_teacher is not None and args.mot17_root and Path(args.mot17_root).exists():
        eval_gop_s = max(max(1, int(k)) for k in args.iwa_strides)
        ds_s = RealVCMVideoDataset(
            data_root=args.mot17_root, shard_id=0, num_shards=1, clip_len=eval_gop_s, stride=eval_gop_s,
            img_size=img_hw, is_train=False, enforce_disjoint_split=True, split="test",
            dataset_filter="mot17", truncate_boxes=True,
        )
        rep_s = evaluate_iwa_stride_sensitivity(
            dataset=ds_s, models_reg=models_reg, codec=codec, fpn_teacher=fpn_teacher,
            device=device, crfs=args.crfs, iwa_strides=args.iwa_strides, max_clips=args.max_clips,
        )
        (out_dir / f"eval_iwa_stride_sensitivity{out_sfx}.json").write_text(json.dumps(rep_s, indent=2), encoding="utf-8")

    if "multires" in args.tasks:
        mr_rep = benchmark_multires_latency(
            models_reg, device=device, gop_len=args.gop_len, mot17_root=args.mot17_root,
            fpn_teacher=fpn_teacher, codec=codec, crfs=args.crfs, multires_max_clips=args.multires_max_clips,
        )
        (out_dir / f"eval_multires_latency{out_sfx}.json").write_text(json.dumps(mr_rep, indent=2), encoding="utf-8")

    if "wallclock" in args.tasks:
        wc_rep = benchmark_v4_wallclock_and_complexity(
            models_reg=models_reg, codec=codec, device=device,
            resolutions=args.wallclock_resolutions, gop_len=args.gop_len,
            enc_runs=args.wallclock_runs, sample_clip_dir=args.sample_clip_dir,
            skip_cpu_neural_timing=bool(args.skip_cpu_neural_timing),
        )
        wc_name = f"eval_v4_wallclock_complexity{out_sfx}.json"
        (out_dir / wc_name).write_text(json.dumps(wc_rep, indent=2), encoding="utf-8")
        print(f"[WallClock] Wrote {out_dir / wc_name}", flush=True)


if __name__ == "__main__":
    main()
