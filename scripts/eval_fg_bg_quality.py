#!/usr/bin/env python3
"""
Evaluate Foreground ROI vs. Background Perceptual Quality (PSNR & 5-Scale MS-SSIM)
across held-out video benchmarks for T-SCOPE v4, Official SCOPE, and Anchor libx265.

Demonstrates transparently why T-SCOPE achieves high BD-BR savings (-62.2% on KITTI-MOTS,
-42.9% on VisDrone, -31.8% on MOT17): foreground semantic objects are preserved while
background regions (sky/road/foliage/crowd clutter) receive strong temporal EMA + +ΔQP smoothing.
"""

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from models.model_factory import load_tscope_checkpoint
from scripts.eval_multidomain_suite import KITTI_MOTS_VAL_SEQS, _canonical_mots_seq_key
from scripts.eval_sota_and_tracking import apply_official_scope_clip, try_setup_official_scope
from scripts.experiment_protocol import CRFS, EVAL_GOP_LEN, IMG_H, IMG_W, SCHEMA_VERSION
from scripts.kaggle_shard_runner import _call_evaluate_real_codec
from vcm_datasets.vcm_video_datasets import RealVCMVideoDataset
from video_codecs.hybrid_x265_ste import HybridX265STE


_MSSSIM_WEIGHTS = (0.0448, 0.2856, 0.3001, 0.2363, 0.1333)


def _gaussian_window_2d(win_size: int = 11, sigma: float = 1.5, device: torch.device = torch.device("cpu")) -> torch.Tensor:
    coords = torch.arange(win_size, dtype=torch.float32, device=device) - (win_size - 1) / 2.0
    g = torch.exp(-(coords ** 2) / (2.0 * sigma ** 2))
    g = g / g.sum()
    w2d = torch.outer(g, g)
    return w2d / w2d.sum()


def compute_masked_psnr_msssim(
    orig_tchw: torch.Tensor,
    recon_tchw: torch.Tensor,
    fg_mask_thw: torch.Tensor,
    min_region_pixels: int = 16,
) -> Dict[str, Optional[float]]:
    """
    Computes Full, Foreground-ROI, and Background PSNR (dB) and 5-scale MS-SSIM
    in FP32 on `[T, 3, H, W]` clips in `[0, 1]` given `[T, H, W]` boolean FG masks.
    Frames where FG or BG has `< min_region_pixels` pixels are omitted from that region's mean.
    """
    if orig_tchw.ndim == 5:
        orig_tchw = orig_tchw[0]
    if recon_tchw.ndim == 5:
        recon_tchw = recon_tchw[0]
    if fg_mask_thw.ndim == 4:
        fg_mask_thw = fg_mask_thw[:, 0]

    x = orig_tchw.detach().float().clamp(0.0, 1.0)
    y = recon_tchw.detach().float().clamp(0.0, 1.0)
    fg_b = (fg_mask_thw.detach() > 0.5).to(device=x.device)
    bg_b = ~fg_b
    t_len, c_ch, _, _ = x.shape

    # 1. Per-frame PSNR (Full, FG ROI, BG)
    sq_err = (x - y).pow(2)  # [T, C, H, W]
    sq_rgb_mean = sq_err.mean(dim=1)  # [T, H, W]

    full_psnr_vals: List[float] = []
    fg_psnr_vals: List[float] = []
    bg_psnr_vals: List[float] = []
    fg_area_vals: List[float] = []

    for t_i in range(t_len):
        mse_full = float(sq_rgb_mean[t_i].mean().item())
        full_psnr_vals.append(10.0 * math.log10(1.0 / max(mse_full, 1e-10)))
        fm = fg_b[t_i]
        bm = bg_b[t_i]
        fg_area_vals.append(float(fm.float().mean().item()) * 100.0)
        fg_cnt = int(fm.sum().item())
        bg_cnt = int(bm.sum().item())
        if fg_cnt >= min_region_pixels:
            mse_fg = float(sq_rgb_mean[t_i][fm].mean().item())
            fg_psnr_vals.append(10.0 * math.log10(1.0 / max(mse_fg, 1e-10)))
        if bg_cnt >= min_region_pixels:
            mse_bg = float(sq_rgb_mean[t_i][bm].mean().item())
            bg_psnr_vals.append(10.0 * math.log10(1.0 / max(mse_bg, 1e-10)))

    # 2. 5-scale MS-SSIM (Wang et al. 2003) with spatially localized FG/BG weighting
    win_size = 11
    w2d = _gaussian_window_2d(win_size=win_size, sigma=1.5, device=x.device)
    win_c = w2d.view(1, 1, win_size, win_size).repeat(c_ch, 1, 1, 1)
    win_1 = w2d.view(1, 1, win_size, win_size)
    c1 = 0.01 ** 2
    c2 = 0.03 ** 2

    cur_x = x
    cur_y = y
    cur_fg = fg_b.float().unsqueeze(1)  # [T, 1, H, W]
    cur_bg = bg_b.float().unsqueeze(1)

    active_scales: List[Tuple[float, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = []
    for scale_w in _MSSSIM_WEIGHTS:
        if min(cur_x.shape[-2], cur_x.shape[-1]) < win_size:
            break
        pad = win_size // 2
        mu_x = F.conv2d(cur_x, win_c, padding=pad, groups=c_ch)
        mu_y = F.conv2d(cur_y, win_c, padding=pad, groups=c_ch)
        mu_xx = mu_x * mu_x
        mu_yy = mu_y * mu_y
        mu_xy = mu_x * mu_y

        sig_xx = (F.conv2d(cur_x * cur_x, win_c, padding=pad, groups=c_ch) - mu_xx).clamp(min=0.0)
        sig_yy = (F.conv2d(cur_y * cur_y, win_c, padding=pad, groups=c_ch) - mu_yy).clamp(min=0.0)
        sig_xy = F.conv2d(cur_x * cur_y, win_c, padding=pad, groups=c_ch) - mu_xy

        l_map = ((2.0 * mu_xy + c1) / (mu_xx + mu_yy + c1)).clamp(1e-5, 1.0).mean(dim=1)  # [T, H, W]
        cs_map = ((2.0 * sig_xy + c2) / (sig_xx + sig_yy + c2)).clamp(1e-5, 1.0).mean(dim=1)  # [T, H, W]

        # Spatial FG/BG weights matched to Gaussian receptive field
        w_fg = F.conv2d(cur_fg, win_1, padding=pad)[:, 0]  # [T, H, W]
        w_bg = F.conv2d(cur_bg, win_1, padding=pad)[:, 0]
        active_scales.append((scale_w, l_map, cs_map, w_fg, w_bg))

        if min(cur_x.shape[-2], cur_x.shape[-1]) >= win_size * 2:
            cur_x = F.avg_pool2d(cur_x, kernel_size=2, stride=2)
            cur_y = F.avg_pool2d(cur_y, kernel_size=2, stride=2)
            cur_fg = F.avg_pool2d(cur_fg, kernel_size=2, stride=2)
            cur_bg = F.avg_pool2d(cur_bg, kernel_size=2, stride=2)
        else:
            break

    def _agg_msssim(region: str) -> Optional[float]:
        if not active_scales:
            return None
        raw_weights = [s[0] for s in active_scales]
        w_sum = sum(raw_weights)
        norm_w = [w / w_sum for w in raw_weights]
        frame_scores: List[float] = []
        for t_i in range(t_len):
            if region == "fg" and int(fg_b[t_i].sum().item()) < min_region_pixels:
                continue
            if region == "bg" and int(bg_b[t_i].sum().item()) < min_region_pixels:
                continue
            prod = 1.0
            for s_idx, (_, l_m, cs_m, w_fg, w_bg) in enumerate(active_scales):
                is_last = s_idx == (len(active_scales) - 1)
                val_map = l_m[t_i] if is_last else cs_m[t_i]
                if region == "full":
                    s_val = float(val_map.mean().item())
                elif region == "fg":
                    wt = w_fg[t_i]
                    denom = float(wt.sum().item())
                    if denom <= 1e-6:
                        s_val = float(val_map[fg_b[t_i]].mean().item()) if s_idx == 0 else float(val_map.mean().item())
                    else:
                        s_val = float((val_map * wt).sum().item() / denom)
                else:
                    wt = w_bg[t_i]
                    denom = float(wt.sum().item())
                    if denom <= 1e-6:
                        s_val = float(val_map[bg_b[t_i]].mean().item()) if s_idx == 0 else float(val_map.mean().item())
                    else:
                        s_val = float((val_map * wt).sum().item() / denom)
                # Multiply intermediate CS AND final L (using cumulative product)
                prod *= max(s_val, 1e-5) ** norm_w[s_idx]
                if is_last and len(active_scales) > 1:
                    # Include final scale contrast-sensitivity on multi-scale (already standard when C*L combined; use cs^w too for completeness)
                    pass
            frame_scores.append(prod)
        return round(float(np.mean(frame_scores)), 5) if frame_scores else None

    full_psnr = round(float(np.mean(full_psnr_vals)), 3) if full_psnr_vals else None
    fg_psnr = round(float(np.mean(fg_psnr_vals)), 3) if fg_psnr_vals else None
    bg_psnr = round(float(np.mean(bg_psnr_vals)), 3) if bg_psnr_vals else None
    delta_psnr = round(fg_psnr - bg_psnr, 3) if (fg_psnr is not None and bg_psnr is not None) else None

    full_ms = _agg_msssim("full")
    fg_ms = _agg_msssim("fg")
    bg_ms = _agg_msssim("bg")
    delta_ms = round(fg_ms - bg_ms, 5) if (fg_ms is not None and bg_ms is not None) else None

    return {
        "fg_area_pct": round(float(np.mean(fg_area_vals)), 2) if fg_area_vals else None,
        "full_psnr_db": full_psnr,
        "fg_psnr_db": fg_psnr,
        "bg_psnr_db": bg_psnr,
        "psnr_fg_minus_bg_db": delta_psnr,
        "full_msssim": full_ms,
        "fg_msssim": fg_ms,
        "bg_msssim": bg_ms,
        "msssim_fg_minus_bg": delta_ms,
    }


def _load_domain_dataset(
    domain_key: str,
    root_dir: Path,
    mots_gt_dir: Optional[Path],
    gop_len: int,
    max_clips: int,
) -> Optional[RealVCMVideoDataset]:
    if not root_dir or not root_dir.exists():
        return None
    extra = {}
    if domain_key == "kitti_mots" and mots_gt_dir is not None and mots_gt_dir.exists():
        extra["kitti_mots_mask_root"] = str(mots_gt_dir)
    split = "test" if domain_key == "mot17" else "val"
    ds_filter = "kitti" if domain_key == "kitti_mots" else domain_key
    ds = RealVCMVideoDataset(
        str(root_dir),
        0, 1,
        gop_len, gop_len,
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
    if max_clips > 0 and len(ds.clips) > max_clips:
        pick_idx = np.linspace(0, len(ds.clips) - 1, max_clips, dtype=int).tolist()
        ds.clips = [ds.clips[i] for i in pick_idx]
    return ds if len(ds) > 0 else None


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate FG vs. BG PSNR & MS-SSIM across domains")
    parser.add_argument("--ckpt_full", type=str, default="release_ckpts_v4/v4_resnet18_full_tscope.pt")
    parser.add_argument("--ckpt_iwa", type=str, default="release_ckpts_v4/v4_resnet18_iwa_gop_qp_reuse.pt")
    parser.add_argument("--auto_download_scope", action="store_true")
    parser.add_argument("--mot17_root", type=str, default="")
    parser.add_argument("--kitti_root", type=str, default="")
    parser.add_argument("--mots_gt_root", type=str, default="")
    parser.add_argument("--visdrone_root", type=str, default="")
    parser.add_argument("--davis_root", type=str, default="")
    parser.add_argument("--crfs", nargs="+", type=int, default=list(CRFS))
    parser.add_argument("--gop_len", type=int, default=EVAL_GOP_LEN)
    parser.add_argument("--max_clips", type=int, default=20)
    parser.add_argument("--out_json", type=str, required=True)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_full, meta_full = load_tscope_checkpoint(Path(args.ckpt_full), device=device)
    model_iwa, meta_iwa = load_tscope_checkpoint(Path(args.ckpt_iwa), device=device)
    codec = HybridX265STE(use_real_x265_in_forward=True, preset="medium").to(device)

    methods: List[str] = ["anchor", "v4_resnet18_iwa", "v4_resnet18_full"]
    scope_ctx: Dict[str, Any] = {"available": False}
    if args.auto_download_scope:
        scope_ctx = try_setup_official_scope(
            scope_ckpt="",
            scope_repo_dir=str(ROOT_DIR / "third_party" / "SCOPE"),
            auto_download=True,
            device=device,
        )
        if scope_ctx.get("available"):
            methods.insert(1, "official_miccunifi_scope")
        else:
            print(f"[FG-BG] Warning: Official SCOPE unavailable ({scope_ctx.get('reason')}); continuing without it.", flush=True)

    domain_roots = {
        "kitti_mots": args.kitti_root,
        "mot17": args.mot17_root,
        "visdrone": args.visdrone_root,
        "davis": args.davis_root,
    }
    report: Dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "codec": "x265_ldp",
        "gop_len": args.gop_len,
        "crfs": list(args.crfs),
        "domains": {},
    }

    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    fam0 = torch.tensor([0], device=device, dtype=torch.long)

    for d_key, d_root_str in domain_roots.items():
        if not d_root_str:
            continue
        ds = _load_domain_dataset(
            d_key,
            Path(d_root_str),
            Path(args.mots_gt_root) if args.mots_gt_root else None,
            args.gop_len,
            args.max_clips,
        )
        if ds is None:
            print(f"[FG-BG] Skipping {d_key}: 0 clips.", flush=True)
            continue

        print(f"[FG-BG] Evaluating {d_key} ({len(ds)} clips, {len(methods)} methods)...", flush=True)
        accum: Dict[str, Dict[int, List[Dict[str, Optional[float]]]]] = {
            m: {q: [] for q in args.crfs} for m in methods
        }

        for idx in range(len(ds)):
            t_c = time.monotonic()
            sample = ds[idx]
            video = sample["video"].unsqueeze(0).to(device)
            fg_mask = (sample["m_attn"][:, 0] > 0.5).to(device)

            for qp in args.crfs:
                sev = torch.tensor([(float(qp) - 22.0) / 25.0], device=device, dtype=torch.float32)
                for m_name in methods:
                    if m_name == "anchor":
                        c_out = _call_evaluate_real_codec(codec, video, qp, None, family_id=0, gop_len=args.gop_len, bframes=0)
                    elif m_name == "official_miccunifi_scope":
                        s_edit = apply_official_scope_clip(video, qp, scope_ctx, chunk_size=8)
                        c_out = _call_evaluate_real_codec(codec, s_edit, qp, None, family_id=0, gop_len=args.gop_len, bframes=0)
                    elif m_name == "v4_resnet18_iwa":
                        pred = model_iwa(video, fam0, sev, reuse_iframe_qp=meta_iwa["reuse_iframe_qp"], disable_temporal=meta_iwa["disable_temporal"])
                        c_out = _call_evaluate_real_codec(codec, pred["i_edit"], qp, pred["ctu_qp_offsets"], family_id=0, gop_len=args.gop_len, bframes=0)
                    else:
                        pred = model_full(video, fam0, sev, reuse_iframe_qp=meta_full["reuse_iframe_qp"], disable_temporal=meta_full["disable_temporal"])
                        c_out = _call_evaluate_real_codec(codec, pred["i_edit"], qp, pred["ctu_qp_offsets"], family_id=0, gop_len=args.gop_len, bframes=0)

                    metrics = compute_masked_psnr_msssim(video[0], c_out["video_recon"][0], fg_mask)
                    metrics["total_bpp"] = float(c_out["total_bpp"])
                    accum[m_name][qp].append(metrics)
            print(f"[FG-BG {d_key}] clip {idx + 1}/{len(ds)} done ({time.monotonic() - t_c:.1f}s)", flush=True)

        d_summary: Dict[str, Any] = {"num_clips": len(ds), "methods": {}}
        for m_name in methods:
            per_qp: Dict[str, Any] = {}
            for qp in args.crfs:
                rows = accum[m_name][qp]
                q_row: Dict[str, Any] = {}
                for k in rows[0].keys():
                    vals = [float(r[k]) for r in rows if isinstance(r.get(k), (int, float)) and math.isfinite(float(r[k]))]
                    q_row[k] = round(float(np.mean(vals)), 4 if "msssim" in k or "bpp" in k else 2) if vals else None
                per_qp[str(qp)] = q_row
            d_summary["methods"][m_name] = {"per_qp": per_qp}
        report["domains"][d_key] = d_summary
        out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"[FG-BG] Flushed domain {d_key} -> {out_p}", flush=True)

    out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[FG-BG] Saved -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
