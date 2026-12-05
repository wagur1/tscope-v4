#!/usr/bin/env python3
"""
Generate T-SCOPE v4 Multi-Domain Qualitative Figure (fig_v4_qualitative_multidomain.png/.pdf)
and Side-by-Side 2x2 Comparison Videos + GitHub-Ready GIFs (< 3.8 MB) across:
  - MOT17-test (Faster R-CNN R50-FPN v2)
  - KITTI-MOTS-val (Mask R-CNN R50-FPN v2 instance masks)
  - VisDrone2019-VID-val (Zero-Shot YOLOv8s drone detection)
  - DAVIS-2017-val (Mask R-CNN class-agnostic / COCO instance masks)
"""

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from models.frozen_detector_fpn import FrozenFPNDetectorTeacher
from models.model_factory import load_tscope_checkpoint
from scripts.eval_instance_segmentation import InstanceSegEvaluator
from scripts.eval_multidomain_suite import KITTI_MOTS_VAL_SEQS, _canonical_mots_seq_key
from scripts.experiment_protocol import EVAL_GOP_LEN, IMG_H, IMG_W
from scripts.kaggle_shard_runner import _call_evaluate_real_codec
from vcm_datasets.vcm_video_datasets import RealVCMVideoDataset
from video_codecs.hybrid_x265_ste import HybridX265STE


MASK_PALETTE = [
    (34, 197, 94),    # Emerald
    (56, 189, 248),   # Sky
    (250, 204, 21),   # Amber
    (244, 114, 182),  # Pink
    (167, 139, 250),  # Violet
    (251, 146, 60),   # Orange
    (45, 212, 191),   # Teal
]


def _load_font(size: int = 14) -> ImageFont.ImageFont:
    for cand in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "C:/Windows/Fonts/arialbd.ttf",
    ):
        if Path(cand).is_file():
            try:
                return ImageFont.truetype(cand, size=size)
            except Exception:
                pass
    return ImageFont.load_default()


def _to_uint8_hwc(img_chw: torch.Tensor) -> np.ndarray:
    arr = (img_chw.detach().cpu().clamp(0.0, 1.0).permute(1, 2, 0).numpy() * 255.0).round()
    return np.clip(arr, 0, 255).astype(np.uint8)


def _colorize_heatmap(map_hw: np.ndarray, cmap_name: str = "YlOrRd") -> np.ndarray:
    cmap = matplotlib.colormaps[cmap_name]
    rgba = cmap(np.clip(map_hw, 0.0, 1.0))
    return (rgba[:, :, :3] * 255.0).round().astype(np.uint8)


def _overlay_dqp_grid(img_hwc: np.ndarray, dqp_qg: np.ndarray, max_dqp: float = 7.14) -> np.ndarray:
    h, w, _ = img_hwc.shape
    dqp_t = torch.from_numpy(dqp_qg).float().unsqueeze(0).unsqueeze(0)
    up = F.interpolate(dqp_t, size=(h, w), mode="nearest").squeeze().numpy()
    norm = np.clip(up / max(max_dqp, 1e-6), 0.0, 1.0)
    heat = _colorize_heatmap(norm, "YlOrRd").astype(np.float32)
    base = img_hwc.astype(np.float32)
    alpha = 0.50 * (norm > 0.02)[..., None]
    blend = base * (1.0 - alpha) + heat * alpha
    return np.clip(blend.round(), 0, 255).astype(np.uint8)


def _draw_boxes_pil(
    arr_hwc: np.ndarray,
    boxes: np.ndarray,
    color: Tuple[int, int, int],
    width: int = 2,
) -> np.ndarray:
    im = Image.fromarray(arr_hwc)
    draw = ImageDraw.Draw(im)
    for box in boxes:
        x1, y1, x2, y2 = [float(v) for v in box]
        draw.rectangle([x1, y1, x2, y2], outline=color, width=width)
    return np.asarray(im)


def _draw_masks_pil(
    arr_hwc: np.ndarray,
    masks: np.ndarray,
    tint_override: Optional[Tuple[int, int, int]] = None,
) -> np.ndarray:
    if masks is None or len(masks) == 0:
        return arr_hwc
    canvas = arr_hwc.astype(np.float32).copy()
    h, w, _ = canvas.shape
    for i, m in enumerate(masks):
        m_bool = m.astype(bool)
        if not m_bool.any():
            continue
        col = np.array(tint_override if tint_override else MASK_PALETTE[i % len(MASK_PALETTE)], dtype=np.float32)
        canvas[m_bool] = canvas[m_bool] * 0.58 + col * 0.42
        # 1.5px bright contour via max_pool2d
        m_t = torch.from_numpy(m_bool.astype(np.float32))[None, None]
        dil = F.max_pool2d(m_t, kernel_size=3, stride=1, padding=1).squeeze().numpy() > 0.5
        edge = dil & (~m_bool)
        canvas[edge] = np.clip(col * 1.15, 0, 255)
    return np.clip(canvas.round(), 0, 255).astype(np.uint8)


def _stamp_banner(
    arr_hwc: np.ndarray,
    text: str,
    fg_color: Tuple[int, int, int],
    font: ImageFont.ImageFont,
) -> np.ndarray:
    im = Image.fromarray(arr_hwc)
    draw = ImageDraw.Draw(im, "RGBA")
    draw.rectangle([0, 0, arr_hwc.shape[1], 24], fill=(15, 23, 42, 215))
    draw.text((8, 4), text, fill=fg_color, font=font)
    return np.asarray(im)


def _write_mp4_and_gif(
    frames_hwc: List[np.ndarray],
    out_mp4: Path,
    out_gif: Path,
    fps_mp4: int = 10,
    max_gif_mb: float = 3.8,
) -> float:
    if not frames_hwc:
        return 0.0
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    out_gif.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        for i, arr in enumerate(frames_hwc):
            Image.fromarray(arr).save(td_p / f"f_{i:04d}.png")
        subprocess.run(
            [
                "ffmpeg", "-y", "-loglevel", "error",
                "-framerate", str(fps_mp4),
                "-i", str(td_p / "f_%04d.png"),
                "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18",
                str(out_mp4),
            ],
            check=True,
        )
        # Try clean palette-based GIF encodings until strictly below max_gif_mb
        for scale_w, fps_g in [(780, 8), (680, 7), (600, 6), (520, 6)]:
            pal_path = td_p / f"pal_{scale_w}.png"
            vf_pal = f"fps={fps_g},scale={scale_w}:-1:flags=lanczos,palettegen=stats_mode=diff:max_colors=192"
            vf_use = f"fps={fps_g},scale={scale_w}:-1:flags=lanczos[x];[x][1:v]paletteuse=dither=bayer:bayer_scale=3:diff_mode=rectangle"
            subprocess.run(
                ["ffmpeg", "-y", "-loglevel", "error", "-i", str(out_mp4), "-vf", vf_pal, str(pal_path)],
                check=True,
            )
            subprocess.run(
                ["ffmpeg", "-y", "-loglevel", "error", "-i", str(out_mp4), "-i", str(pal_path), "-lavfi", vf_use, str(out_gif)],
                check=True,
            )
            sz_mb = out_gif.stat().st_size / (1024 * 1024)
            if sz_mb <= max_gif_mb:
                return round(sz_mb, 2)
    return round(out_gif.stat().st_size / (1024 * 1024), 2)


@torch.no_grad()
def _infer_overlay_for_domain(
    domain_key: str,
    recon_btchw: torch.Tensor,
    frcnn_teacher: FrozenFPNDetectorTeacher,
    seg_eval: InstanceSegEvaluator,
    yolo_det: Optional[Any],
    score_thr: float = 0.58,
) -> Tuple[List[Dict[str, Any]], str]:
    flat = torch.clamp(recon_btchw[0], 0.0, 1.0)
    t_len, _, h, w = flat.shape
    per_frame: List[Dict[str, Any]] = []

    if domain_key == "mot17":
        for st in range(0, t_len, 4):
            dets = frcnn_teacher.detector(list(flat[st : st + 4]))
            for d in dets:
                m = (d["labels"].detach().cpu() == 1) & (d["scores"].detach().cpu() >= score_thr)
                b = d["boxes"].detach().cpu().numpy()[m.numpy()]
                per_frame.append({"kind": "box", "boxes": b, "count": int(len(b))})
        return per_frame, "FRCNN"

    if domain_key == "visdrone" and yolo_det is not None:
        pad_h = (32 - (h % 32)) % 32
        pad_w = (32 - (w % 32)) % 32
        imgsz = (h + pad_h, w + pad_w)
        for st in range(0, t_len, 8):
            sub = flat[st : st + 8]
            if pad_h > 0 or pad_w > 0:
                sub = F.pad(sub, (0, pad_w, 0, pad_h), mode="replicate")
            res = yolo_det.predict(source=sub, imgsz=imgsz, conf=0.40, verbose=False)
            for r in res:
                bx = r.boxes.xyxy.detach().cpu().numpy()
                per_frame.append({"kind": "box", "boxes": bx, "count": int(len(bx))})
        return per_frame, "YOLOv8s"

    # KITTI-MOTS (Car + Ped) or DAVIS (general foreground COCO classes) via Mask R-CNN
    mask_thr = score_thr if domain_key == "kitti_mots" else max(0.55, score_thr - 0.03)
    for st in range(0, t_len, 4):
        preds = seg_eval.maskrcnn(list(flat[st : st + 4]))
        for d in preds:
            lab = d["labels"].detach().cpu().numpy()
            sc = d["scores"].detach().cpu().numpy()
            keep = sc >= mask_thr
            if domain_key == "kitti_mots":
                keep &= np.isin(lab, [1, 3])  # COCO person + car
            if not np.any(keep):
                per_frame.append({"kind": "mask", "masks": np.zeros((0, h, w), dtype=bool), "count": 0})
            else:
                idx_t = torch.from_numpy(np.where(keep)[0]).to(d["masks"].device)
                ms = (d["masks"][idx_t, 0] >= 0.50).cpu().numpy().astype(bool)
                per_frame.append({"kind": "mask", "masks": ms, "count": int(len(ms))})
    return per_frame, "Mask R-CNN"


def _render_overlay(arr_hwc: np.ndarray, ov: Dict[str, Any], box_color: Tuple[int, int, int]) -> np.ndarray:
    if ov["kind"] == "mask":
        return _draw_masks_pil(arr_hwc, ov["masks"])
    return _draw_boxes_pil(arr_hwc, ov["boxes"], color=box_color, width=2)


def _gt_matched_count(
    domain_key: str,
    ov_frame: Dict[str, Any],
    gt_boxes_t: torch.Tensor,
    gt_fg_mask_t: np.ndarray,
) -> int:
    valid_gt = gt_boxes_t[gt_boxes_t[:, 0] >= 0.0].detach().cpu().numpy()
    if ov_frame["kind"] == "box":
        preds = ov_frame["boxes"]
        if len(preds) == 0 or len(valid_gt) == 0:
            return 0
        matched = 0
        for p in preds:
            ix1 = np.maximum(valid_gt[:, 0], p[0])
            iy1 = np.maximum(valid_gt[:, 1], p[1])
            ix2 = np.minimum(valid_gt[:, 2], p[2])
            iy2 = np.minimum(valid_gt[:, 3], p[3])
            inter = np.maximum(0.0, ix2 - ix1) * np.maximum(0.0, iy2 - iy1)
            area_p = max(1e-6, (p[2] - p[0]) * (p[3] - p[1]))
            area_g = np.maximum(1e-6, (valid_gt[:, 2] - valid_gt[:, 0]) * (valid_gt[:, 3] - valid_gt[:, 1]))
            iou = inter / np.maximum(1e-6, area_p + area_g - inter)
            if float(iou.max()) >= 0.35:
                matched += 1
        return matched
    # Instance segmentation mask matching against pixel-exact GT FG union (or GT boxes for KITTI)
    masks = ov_frame["masks"]
    if len(masks) == 0:
        return 0
    matched = 0
    has_fg = bool(gt_fg_mask_t.any())
    for m in masks:
        m_area = max(1, int(m.sum()))
        if has_fg:
            overlap = float((m & gt_fg_mask_t).sum()) / float(m_area)
            if overlap >= 0.25:
                matched += 1
        elif len(valid_gt) > 0:
            ys, xs = np.where(m)
            bx = np.array([xs.min(), ys.min(), xs.max() + 1, ys.max() + 1], dtype=np.float32)
            ix1 = np.maximum(valid_gt[:, 0], bx[0])
            iy1 = np.maximum(valid_gt[:, 1], bx[1])
            ix2 = np.minimum(valid_gt[:, 2], bx[2])
            iy2 = np.minimum(valid_gt[:, 3], bx[3])
            inter = np.maximum(0.0, ix2 - ix1) * np.maximum(0.0, iy2 - iy1)
            if float(inter.max()) > 0.0:
                matched += 1
    return matched


def _pick_best_t_show(
    domain_key: str,
    sample: Dict[str, Any],
    anc_ov: List[Dict[str, Any]],
    full_ov: List[Dict[str, Any]],
    gop_len: int,
) -> Tuple[int, int, int]:
    t_len = len(anc_ov)
    gt_boxes = sample["gt_boxes"]
    gt_masks = (sample["m_attn"][:, 0].detach().cpu().numpy() > 0.5)
    p_candidates = [t for t in range(4, max(5, t_len - 4)) if (t % max(1, gop_len)) != 0]
    if not p_candidates:
        p_candidates = list(range(t_len))

    scored: List[Tuple[bool, float, int, int, int]] = []
    for t in p_candidates:
        anc_tp = _gt_matched_count(domain_key, anc_ov[t], gt_boxes[t], gt_masks[t])
        full_tp = _gt_matched_count(domain_key, full_ov[t], gt_boxes[t], gt_masks[t])
        both_ge3 = (anc_tp >= 3) and (full_tp >= 3)
        score = min(anc_tp, full_tp) + 0.5 * (anc_tp + full_tp) - 0.3 * abs(anc_ov[t]["count"] - full_ov[t]["count"])
        scored.append((both_ge3, score, t, anc_tp, full_tp))
    scored.sort(key=lambda r: (r[0], r[1]), reverse=True)
    _, _, best_t, best_anc_tp, best_full_tp = scored[0]
    return best_t, best_anc_tp, best_full_tp


def _pick_dataset_clip(
    domain_key: str,
    root_path: Path,
    kitti_mots_dir: Optional[Path],
    num_frames: int,
) -> Optional[Tuple[Dict[str, Any], str]]:
    if not root_path.exists():
        return None
    for try_len in ([num_frames] if domain_key != "davis" else [num_frames, 48, 32]):
        extra = {}
        if domain_key == "kitti_mots" and kitti_mots_dir is not None and kitti_mots_dir.is_dir():
            extra["kitti_mots_mask_root"] = str(kitti_mots_dir)
        split = "test" if domain_key == "mot17" else "val"
        ds_filter = "kitti" if domain_key == "kitti_mots" else domain_key
        ds = RealVCMVideoDataset(
            str(root_path),
            0, 1,
            try_len, try_len,
            (IMG_H, IMG_W),
            is_train=False,
            enforce_disjoint_split=(domain_key != "kitti_mots"),
            split=split,
            dataset_filter=ds_filter,
            truncate_boxes=True,
            **extra,
        )
        if domain_key == "kitti_mots":
            val_set = set(KITTI_MOTS_VAL_SEQS)
            ds.clips = [c for c in ds.clips if _canonical_mots_seq_key(c["seq_name"]) in val_set]
        if len(ds) == 0:
            continue

        prefs = {
            "mot17": ("MOT17-11", "MOT17-13"),
            "kitti_mots": ("0006", "0007", "0018", "0010", "0002"),
            "visdrone": ("uav0000086", "uav0000182", "uav0000305"),
            "davis": ("breakdance", "parkour", "car-roundabout", "blackswan"),
        }[domain_key]

        cand_indices: List[int] = []
        for pref in prefs:
            for idx, c in enumerate(ds.clips):
                if pref.lower() in str(c.get("seq_name", "")).lower():
                    cand_indices.append(idx)
        if not cand_indices:
            cand_indices = list(range(len(ds)))
        if len(cand_indices) > 16:
            pick = np.linspace(0, len(cand_indices) - 1, 16, dtype=int).tolist()
            cand_indices = [cand_indices[i] for i in pick]

        best_sample = None
        best_rank = (-1.0, -1.0)
        for idx in cand_indices:
            cand = ds[idx]
            gt_cnts = (cand["gt_boxes"][:, :, 0] >= 0.0).sum(dim=-1).float()
            fg_frac = float((cand["m_attn"][:, 0] > 0.5).float().mean().item())
            if domain_key == "davis":
                # Prefer rich action clips without exceeding 45% crowded area
                ge3 = float((gt_cnts >= 1).sum().item())
                med = 1.0 - abs(fg_frac - 0.18)
            else:
                ge3 = float((gt_cnts >= 3).sum().item())
                med = float(gt_cnts.median().item())
            if (ge3, med) > best_rank:
                best_rank = (ge3, med)
                best_sample = cand
        if best_sample is not None:
            return best_sample, str(best_sample.get("seq_name", domain_key))
    return None


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser(description="Generate T-SCOPE v4 Multi-Domain Qualitative Grid & GIF/MP4 Demos")
    parser.add_argument("--mot17_root", type=str, default="")
    parser.add_argument("--kitti_root", type=str, default="")
    parser.add_argument("--kitti_mots_root", type=str, default="")
    parser.add_argument("--visdrone_root", type=str, default="")
    parser.add_argument("--davis_root", type=str, default="")
    parser.add_argument("--ckpt_full", type=str, default="release_ckpts_v4/v4_resnet18_full_tscope.pt")
    parser.add_argument("--ckpt_iwa", type=str, default="release_ckpts_v4/v4_resnet18_iwa_gop_qp_reuse.pt")
    parser.add_argument("--out_dir", type=str, default="outputs_v4_multidomain/qualitative_demos")
    parser.add_argument("--fig_dir", type=str, default="docs/figures")
    parser.add_argument("--crf", type=int, default=37)
    parser.add_argument("--gop_len", type=int, default=EVAL_GOP_LEN)
    parser.add_argument("--num_frames", type=int, default=64)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Viz-v4] Device={device}, CRF={args.crf}, num_frames={args.num_frames}, GOP={args.gop_len}", flush=True)

    model_full, _ = load_tscope_checkpoint(Path(args.ckpt_full), device=device)
    model_iwa, _ = load_tscope_checkpoint(Path(args.ckpt_iwa), device=device)
    codec = HybridX265STE(use_real_x265_in_forward=True, preset="medium").to(device)
    frcnn_teacher = FrozenFPNDetectorTeacher(pretrained=True, use_yolov8s=False).to(device).eval()
    seg_eval = InstanceSegEvaluator(device=device, img_hw=(IMG_H, IMG_W), include_yolo=False).eval()

    yolo_det = None
    try:
        from ultralytics import YOLO
        yolo_det = YOLO("yolov8s.pt")
        yolo_det.model.to(device).eval()
    except Exception as exc:
        print(f"[Viz-v4] Warning: YOLOv8s unavailable ({exc}); VisDrone will fall back to FRCNN.", flush=True)

    font_hdr = _load_font(13)
    font_top = _load_font(14)

    out_dir = Path(args.out_dir)
    fig_dir = Path(args.fig_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    fam0 = torch.tensor([0], device=device, dtype=torch.long)
    sev = torch.tensor([(args.crf - 22.0) / 25.0], device=device, dtype=torch.float32)

    domain_specs = [
        ("mot17", "MOT17 (Ped Det)", args.mot17_root),
        ("kitti_mots", "KITTI-MOTS (InstSeg)", args.kitti_root),
        ("visdrone", "VisDrone (ZS YOLOv8s)", args.visdrone_root),
        ("davis", "DAVIS-2017 (Video Seg)", args.davis_root),
    ]

    panel_rows: List[Dict[str, Any]] = []
    summary: Dict[str, Any] = {}

    for d_key, d_title, d_root in domain_specs:
        if not d_root:
            continue
        picked = _pick_dataset_clip(
            d_key,
            Path(d_root),
            Path(args.kitti_mots_root) if args.kitti_mots_root else None,
            args.num_frames,
        )
        if picked is None:
            print(f"[Viz-v4] Skipping {d_key}: 0 clips found under {d_root}", flush=True)
            continue
        sample, seq_name = picked
        video = sample["video"].unsqueeze(0).to(device)
        t_len = video.shape[1]
        print(f"[Viz-v4] Processing {d_key} ({seq_name}, T={t_len})...", flush=True)

        pred_full = model_full(video, fam0, sev, reuse_iframe_qp=False, disable_temporal=False)
        pred_iwa = model_iwa(video, fam0, sev, reuse_iframe_qp=True, disable_temporal=False)

        anc_out = _call_evaluate_real_codec(codec, video, args.crf, None, family_id=0, gop_len=args.gop_len, bframes=0)
        full_out = _call_evaluate_real_codec(codec, pred_full["i_edit"], args.crf, pred_full["ctu_qp_offsets"], family_id=0, gop_len=args.gop_len, bframes=0)
        iwa_out = _call_evaluate_real_codec(codec, pred_iwa["i_edit"], args.crf, pred_iwa["ctu_qp_offsets"], family_id=0, gop_len=args.gop_len, bframes=0)

        anc_ov, detector_name = _infer_overlay_for_domain(d_key, anc_out["video_recon"], frcnn_teacher, seg_eval, yolo_det)
        full_ov, _ = _infer_overlay_for_domain(d_key, full_out["video_recon"], frcnn_teacher, seg_eval, yolo_det)
        iwa_ov, _ = _infer_overlay_for_domain(d_key, iwa_out["video_recon"], frcnn_teacher, seg_eval, yolo_det)

        t_show, anc_tp_show, full_tp_show = _pick_best_t_show(d_key, sample, anc_ov, full_ov, args.gop_len)
        print(f"[Viz-v4] Selected dynamic t_show={t_show} for {d_key} (GT-matched TP: anc={anc_tp_show}, full={full_tp_show})", flush=True)

        anc_bpp = float(anc_out["total_bpp"])
        full_bpp = float(full_out["total_bpp"])
        iwa_bpp = float(iwa_out["total_bpp"])
        full_sav = (full_bpp / max(anc_bpp, 1e-9) - 1.0) * 100.0
        iwa_sav = (iwa_bpp / max(anc_bpp, 1e-9) - 1.0) * 100.0
        mean_dqp = float(pred_full["ctu_qp_offsets"][0].mean().item())

        # Static 5-column showcase frame at t_show
        orig_arr = _to_uint8_hwc(video[0, t_show])
        edit_arr = _to_uint8_hwc(pred_full["i_edit"][0, t_show])
        dqp_arr = _overlay_dqp_grid(edit_arr, pred_full["ctu_qp_offsets"][0, t_show].detach().cpu().numpy())
        anc_arr = _render_overlay(_to_uint8_hwc(anc_out["video_recon"][0, t_show]), anc_ov[t_show], (245, 158, 11))
        full_arr = _render_overlay(_to_uint8_hwc(full_out["video_recon"][0, t_show]), full_ov[t_show], (34, 197, 94))

        panel_rows.append({
            "domain": d_title,
            "seq": seq_name,
            "t": t_show,
            "detector": detector_name,
            "anc_cnt": anc_ov[t_show]["count"],
            "full_cnt": full_ov[t_show]["count"],
            "anc_bpp": anc_bpp,
            "full_bpp": full_bpp,
            "full_sav": full_sav,
            "imgs": [orig_arr, edit_arr, dqp_arr, anc_arr, full_arr],
        })

        # Build 2x2 MP4 + GitHub GIF
        frames_2x2: List[np.ndarray] = []
        ftypes = anc_out.get("frame_types", ["I" if i % args.gop_len == 0 else "P" for i in range(t_len)])
        for t_i in range(t_len):
            tl = _render_overlay(_to_uint8_hwc(anc_out["video_recon"][0, t_i]), anc_ov[t_i], (245, 158, 11))
            tl = _stamp_banner(tl, f"Anchor x265 CRF={args.crf} | {anc_bpp:.4f} bpp | {detector_name}={anc_ov[t_i]['count']}", (253, 186, 116), font_hdr)

            dqp_raw = pred_full["ctu_qp_offsets"][0, t_i].detach().cpu().numpy()
            tr = _overlay_dqp_grid(_to_uint8_hwc(pred_full["i_edit"][0, t_i]), dqp_raw)
            tr = _stamp_banner(tr, f"T-SCOPE Pre-Edit + Halo-Guarded 16x16 dQP (avg=+{float(dqp_raw.mean()):.2f})", (125, 211, 252), font_hdr)

            bl = _render_overlay(_to_uint8_hwc(iwa_out["video_recon"][0, t_i]), iwa_ov[t_i], (45, 212, 191))
            bl = _stamp_banner(bl, f"T-SCOPE IWA (>198 FPS) | {iwa_bpp:.4f} bpp ({iwa_sav:+.1f}%) | {detector_name}={iwa_ov[t_i]['count']}", (94, 234, 212), font_hdr)

            br = _render_overlay(_to_uint8_hwc(full_out["video_recon"][0, t_i]), full_ov[t_i], (34, 197, 94))
            br = _stamp_banner(br, f"T-SCOPE Full (Max Comp.) | {full_bpp:.4f} bpp ({full_sav:+.1f}%) | {detector_name}={full_ov[t_i]['count']}", (134, 239, 172), font_hdr)

            top_row = np.concatenate([tl, tr], axis=1)
            bot_row = np.concatenate([bl, br], axis=1)
            grid = np.concatenate([top_row, bot_row], axis=0)

            # Global top HUD bar (28px)
            hud = Image.new("RGB", (grid.shape[1], 28), (15, 23, 42))
            hd = ImageDraw.Draw(hud)
            ftype_lbl = "I-FRAME" if ftypes[t_i] == "I" else "P-FRAME"
            hd.text(
                (12, 6),
                f"T-SCOPE v4 Multi-Domain Demo  |  {d_title}: {seq_name}  |  Frame {t_i + 1:02d}/{t_len:02d} [{ftype_lbl}]  |  yuv420p GOP={args.gop_len}",
                fill=(248, 250, 252),
                font=font_top,
            )
            frames_2x2.append(np.concatenate([np.asarray(hud), grid], axis=0))

        mp4_path = out_dir / f"demo_v4_{d_key}_crf{args.crf}.mp4"
        gif_path = fig_dir / f"demo_v4_{d_key}_crf{args.crf}.gif"
        gif_mb = _write_mp4_and_gif(frames_2x2, mp4_path, gif_path)
        summary[d_key] = {
            "domain_title": d_title,
            "seq_name": seq_name,
            "num_frames": t_len,
            "t_show": int(t_show),
            "anc_tp_at_t_show": int(anc_tp_show),
            "full_tp_at_t_show": int(full_tp_show),
            "crf": args.crf,
            "detector": detector_name,
            "anchor_total_bpp": round(anc_bpp, 5),
            "tscope_iwa_total_bpp": round(iwa_bpp, 5),
            "tscope_iwa_rate_delta_pct": round(iwa_sav, 2),
            "tscope_full_total_bpp": round(full_bpp, 5),
            "tscope_full_rate_delta_pct": round(full_sav, 2),
            "mean_bg_dqp": round(mean_dqp, 2),
            "gif_file": gif_path.name,
            "gif_mb": gif_mb,
            "mp4_file": mp4_path.name,
        }
        print(f"[Viz-v4] Saved {mp4_path.name} + {gif_path.name} ({gif_mb:.2f} MB) | Anchor={anc_bpp:.4f} IWA={iwa_bpp:.4f} ({iwa_sav:+.1f}%) Full={full_bpp:.4f} ({full_sav:+.1f}%)", flush=True)

    # Render static 4x5 publication qualitative grid
    if panel_rows:
        col_titles = [
            "Clean Input",
            r"Pre-Edited $I_{\mathrm{edit},t}$ (Full)",
            r"16$\times$16 QG $\Delta\mathrm{QP}$ Guard",
            f"Anchor x265 (CRF={args.crf})",
            f"T-SCOPE Full (CRF={args.crf})",
        ]
        n_r = len(panel_rows)
        fig, axes = plt.subplots(n_r, 5, figsize=(16.5, 2.25 * n_r), dpi=260, constrained_layout=True)
        if n_r == 1:
            axes = np.expand_dims(axes, axis=0)
        for r_i, row in enumerate(panel_rows):
            for c_i in range(5):
                ax = axes[r_i, c_i]
                ax.imshow(row["imgs"][c_i])
                ax.set_xticks([])
                ax.set_yticks([])
                if r_i == 0:
                    ax.set_title(col_titles[c_i], fontsize=10.2, fontweight="bold", pad=6, color="#0F172A")
                if c_i == 0:
                    ax.set_ylabel(f"{row['domain']}\n{row['seq']} (t={row['t']})", fontsize=8.8, fontweight="bold", color="#0F172A")
                if c_i == 3:
                    ax.set_xlabel(f"{row['anc_bpp']:.4f} bpp | {row['detector']}={row['anc_cnt']}", fontsize=8.6, color="#334155")
                elif c_i == 4:
                    ax.set_xlabel(
                        f"{row['full_bpp']:.4f} bpp ({row['full_sav']:+.1f}%) | {row['detector']}={row['full_cnt']}",
                        fontsize=8.6,
                        fontweight="bold",
                        color="#0F766E",
                    )

        fig.savefig(fig_dir / "fig_v4_qualitative_multidomain.png", dpi=180, bbox_inches="tight", facecolor="#FFFFFF")
        fig.savefig(fig_dir / "fig_v4_qualitative_multidomain.pdf", dpi=180, bbox_inches="tight", facecolor="#FFFFFF")
        plt.close(fig)
        print(f"[Viz-v4] Saved static grid -> {fig_dir / 'fig_v4_qualitative_multidomain.png'}", flush=True)

    (out_dir / "qualitative_v4_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("[Viz-v4] Completed all qualitative figures and GIF/MP4 demos.", flush=True)


if __name__ == "__main__":
    main()
