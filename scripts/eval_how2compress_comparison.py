#!/usr/bin/env python3
"""
Two-Version How2Compress (Wu et al., ACM MM 2025) vs. T-SCOPE v3 Benchmark & Comparison Suite.

Modes:
  1. `--mode original`:
     Faithful reproduction of upstream `wyhallenwu/how2compress` (`MobileVitV2`, 5 emphasis levels,
     `QP_MAPPING={0:45,1:41,2:37,3:34,4:30}`, `mb_ssim`, `get_adjusted_labels`, `loss_fn_det`
     including upstream softmax-before-CE, 1-frame chunks, 70/30 per-sequence split, probing
     `AppEncCudaEM` NVENC binary with logged `libx264` I-frame `addroi` fallback) PLUS a controlled
     diagnostic bridge evaluating the original checkpoint on T-SCOPE's 32-frame `libx265` GOP split.
  2. `--mode adapted`:
     Fair 1-to-1 adaptation under T-SCOPE v3's `schema_version=3` contract:
       - Strict sequence-disjoint split (`train: MOT17-02/04/05/10`, `val: MOT17-09`,
         `test: MOT17-11/13` = 51 contiguous 32-frame GOPs = 1,632 frames at 640x384 `yuv420p`).
       - Fixes upstream double-softmax cross-entropy bug; vectorizes label adjustment with 1-cell
         halo protection around GT pedestrian boxes; removes YOLOv8s from training supervision so
         YOLOv8s remains strictly unseen zero-shot; uses real `HybridX265STE` feedback.
       - Evaluates both `nonneg` (`[0, +7.14]`) and `bidir` (`[-7.14, +7.14]`) `addroi` mappings
         across `libx265` (and optional `--eval_x264` `libx264`) at `CRF in {27, 32, 37, 42}` with
         Faster R-CNN v2, Zero-Shot YOLOv8s, 10k-resample clip-block bootstrap 95% CIs, ByteTrack
         (`MOTA`/`IDF1`/`HOTA`/`IDSW`), and GPU/CPU complexity profiling.
  3. `--mode compare`:
     Merges Original + Adapted JSON outputs with T-SCOPE v3 verified JSON reports, performs
     `anchor_x265` parity verification, and emits `comparison_summary.json`,
     `HOW2COMPRESS_VS_TSCOPE_REPORT.md`, and `table_how2compress_comparison.tex`.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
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
from scripts.kaggle_shard_runner import (
    _call_evaluate_real_codec,
    _construct_real_dataset,
    _safe_find_mounted_dataset,
)
from scripts.merge_shards import (
    _PreparedClipBootstrapCurve,
    _compute_bdbr_samples,
    _summarize_bootstrap_samples,
    bjontegaard_delta_rate,
)
from video_codecs.hybrid_x265_ste import HybridX265STE


# Upstream How2Compress constants (wyhallenwu/how2compress)
ORIG_QP_MAPPING: Dict[int, int] = {0: 45, 1: 41, 2: 37, 3: 34, 4: 30}
ORIG_QPS: List[int] = [30, 34, 37, 41, 45]
ORIG_REWARD_MAPPING: List[float] = [1.0, 1.3, 1.6, 1.9, 2.2]
ORIG_THRESHOLD_INSIDE: float = 0.991
ORIG_THRESHOLD_OUTSIDE: float = 0.947
HOW2COMPRESS_REPO_URL: str = "https://github.com/wyhallenwu/how2compress.git"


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


def emphasis_levels_to_dqp(
    levels: torch.Tensor,
    mode: str = "nonneg",
    max_pos_dqp: float = 7.14,
    max_neg_dqp: float = -7.14,
    base_qp: float = 37.0,
) -> torch.Tensor:
    """
    Maps 5-level How2Compress emphasis predictions `{0..4}` (or continuous expected level in `[0, 4]`)
    into spatial `Delta-QP` offsets compatible with `HybridX265STE` / `ffmpeg addroi`.
      - Level 4 = highest importance (lowest QP); Level 0 = background (highest QP).
      - `nonneg`: `[0.0, +max_pos_dqp]` strictly non-negative background coarsening (foreground 0.0).
      - `bidir`: `[max_neg_dqp, +max_pos_dqp]` centered at level 2 -> `0.0` (clamped to `[-9.18, +7.14]`).
      - `orig_constqp_offset`: `target_qp(level) - base_qp` via linear interpolation of `ORIG_QP_MAPPING`.
    """
    lvl = levels.float().clamp(0.0, 4.0)
    if mode == "nonneg":
        dqp = float(max_pos_dqp) * (4.0 - lvl) / 4.0
        return dqp.clamp(0.0, float(max_pos_dqp))
    if mode == "bidir":
        centered = (2.0 - lvl) / 2.0  # +1.0 at level 0, 0.0 at level 2, -1.0 at level 4
        dqp = torch.where(
            centered >= 0.0,
            centered * float(max_pos_dqp),
            centered * abs(float(max_neg_dqp)),
        )
        return dqp.clamp(-9.18, 7.14)
    if mode == "orig_constqp_offset":
        xp = torch.tensor([0.0, 1.0, 2.0, 3.0, 4.0], device=lvl.device, dtype=torch.float32)
        qp_vals = torch.tensor([45.0, 41.0, 37.0, 34.0, 30.0], device=lvl.device, dtype=torch.float32)
        idx_lo = torch.clamp(torch.floor(lvl).long(), 0, 3)
        frac = lvl - idx_lo.float()
        target_qp = qp_vals[idx_lo] * (1.0 - frac) + qp_vals[idx_lo + 1] * frac
        return (target_qp - float(base_qp)).clamp(-9.18, 7.14)
    raise ValueError(f"Unsupported emphasis_levels_to_dqp mode: {mode!r}")


def _gaussian_window_2d(win_size: int = 11, sigma: float = 1.5, channels: int = 3, device: torch.device = torch.device("cpu"), dtype: torch.dtype = torch.float32) -> torch.Tensor:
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
    Computes per-macroblock (`16x16`) SSIM in `[0, 1]` matching `how2compress/src/utils/cals.py::mb_ssim`,
    using pure PyTorch so execution is self-contained even without `pytorch_msssim`.

    Args:
        recon: `[B, 3, H, W]` in `[0, 1]`
        clean: `[B, 3, H, W]` in `[0, 1]`
    Returns:
        `[B, mb_h * mb_w]` float32 tensor of block SSIM scores.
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
    # [B, C, mb_h, mb_w, bs, bs] -> [B * mb_h * mb_w, C, bs, bs]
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
    ssim_map = ((2.0 * mu1_mu2 + c1) * (2.0 * sigma12 + c2)) / ((mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2) + 1e-12)
    ssim_per_blk = ssim_map.mean(dim=(1, 2, 3)).clamp(0.0, 1.0)
    return ssim_per_blk.view(b, mb_h * mb_w)


def _sample_exp_offset(span: int, reverse: bool, lam: float = 0.3, generator: Optional[torch.Generator] = None, device: torch.device = torch.device("cpu")) -> int:
    if span <= 1:
        return 0
    gen_dev = generator.device if generator is not None else device
    w = torch.arange(span, dtype=torch.float32, device=gen_dev)
    if reverse:
        w = float(span - 1) - w
    probs = torch.exp(-lam * w)
    probs = probs / probs.sum()
    return int(torch.multinomial(probs, num_samples=1, replacement=True, generator=generator).item())


def build_fg_macroblock_mask(
    gt_boxes_batch: Sequence[torch.Tensor],
    mb_h: int,
    mb_w: int,
    img_h: int,
    img_w: int,
    halo_cells: int = 0,
    device: torch.device = torch.device("cpu"),
) -> torch.Tensor:
    """
    Rasterizes pixel-space GT boxes `[N, 4]` (ignoring `-1` padded sentinels) onto `[B, mb_h, mb_w]`,
    optionally adding a `halo_cells`-wide max-pool guard ring.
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
            x1 = max(0, min(mb_w - 1, int(math.floor(float(row[0]) * sx))))
            y1 = max(0, min(mb_h - 1, int(math.floor(float(row[1]) * sy))))
            x2 = max(x1 + 1, min(mb_w, int(math.ceil(float(row[2]) * sx))))
            y2 = max(y1 + 1, min(mb_h, int(math.ceil(float(row[3]) * sy))))
            mask[i, 0, y1:y2, x1:x2] = 1.0
    if halo_cells > 0:
        k = 2 * int(halo_cells) + 1
        mask = F.max_pool2d(mask, kernel_size=k, stride=1, padding=int(halo_cells))
    return mask[:, 0] > 0.5


def vectorized_adjust_emphasis_labels(
    gt_boxes_batch: Sequence[torch.Tensor],
    emp_indices: torch.Tensor,
    ssim_diffs: torch.Tensor,
    mb_h: int,
    mb_w: int,
    img_h: int,
    img_w: int,
    threshold_inside: float = ORIG_THRESHOLD_INSIDE,
    threshold_outside: float = ORIG_THRESHOLD_OUTSIDE,
    explore_prob: float = 0.0,
    halo_cells: int = 0,
    rng: Optional[torch.Generator] = None,
) -> torch.Tensor:
    """
    Vectorized PyTorch replica of upstream `MobileVitV2.get_adjusted_labels` (`src/model/hgmodel.py:193-301`):
      - Inside foreground box (+ optional halo): if `ssim < threshold_inside`, increase quality level (+1 or sampled).
      - Outside foreground box: if `ssim > threshold_outside`, lower quality level (-1 or sampled);
        otherwise increase quality level (+1).
    """
    b = len(gt_boxes_batch)
    n_mb = mb_h * mb_w
    if emp_indices.shape != (b, n_mb) or ssim_diffs.shape != (b, n_mb):
        raise ValueError(
            f"Shape mismatch: expected ({b}, {n_mb}), got emp={tuple(emp_indices.shape)}, ssim={tuple(ssim_diffs.shape)}"
        )
    device = emp_indices.device
    fg_mask = build_fg_macroblock_mask(
        gt_boxes_batch, mb_h=mb_h, mb_w=mb_w, img_h=img_h, img_w=img_w, halo_cells=halo_cells, device=device
    ).view(b, n_mb)

    curr = emp_indices.long().clamp(0, 4)
    in_low_ssim = fg_mask & (ssim_diffs < float(threshold_inside))
    out_high_ssim = (~fg_mask) & (ssim_diffs > float(threshold_outside))
    out_low_ssim = (~fg_mask) & (~(ssim_diffs > float(threshold_outside)))

    adjusted = curr.clone()
    # Deterministic +/-1 update first
    adjusted = torch.where(in_low_ssim, (curr + 1).clamp(0, 4), adjusted)
    adjusted = torch.where(out_high_ssim, (curr - 1).clamp(0, 4), adjusted)
    adjusted = torch.where(out_low_ssim, (curr + 1).clamp(0, 4), adjusted)

    # Optional stochastic exploration matching upstream `sample_choices`
    if explore_prob > 0.0:
        rand_dev = rng.device if rng is not None else device
        rand_u = torch.rand((b, n_mb), generator=rng, device=rand_dev).to(device)
        exp_in = in_low_ssim & (rand_u < float(explore_prob))
        exp_out = out_high_ssim & (rand_u < float(explore_prob))
        for bi in range(b):
            for idx in torch.nonzero(exp_in[bi], as_tuple=False).view(-1).tolist():
                lb = int(curr[bi, idx].item())
                step = _sample_exp_offset(5 - lb, reverse=True, generator=rng, device=device)
                adjusted[bi, idx] = max(lb, min(4, lb + step))
            for idx in torch.nonzero(exp_out[bi], as_tuple=False).view(-1).tolist():
                ub = int(curr[bi, idx].item())
                val = _sample_exp_offset(ub + 1, reverse=False, generator=rng, device=device)
                adjusted[bi, idx] = max(0, min(ub, val))

    return adjusted.long()


class How2CompressAdaptedModel(nn.Module):
    """
    Fair 1-to-1 adaptation of How2Compress's MobileViTV2 macroblock emphasis predictor:
      - Fixes upstream's double-softmax cross-entropy bug by keeping raw `logits` separate from `probs`.
      - Accepts optional `backbone_override` for fast offline unit testing without HuggingFace downloads.
    """

    def __init__(
        self,
        pretrain_model: str = "apple/mobilevitv2-1.0-imagenet1k-256",
        resize_factor: int = 4,
        in_channels: int = 512,
        backbone_override: Optional[nn.Module] = None,
    ) -> None:
        super().__init__()
        self.resize_factor = int(resize_factor)
        self.in_channels = int(in_channels)
        if backbone_override is not None:
            self.backbone = backbone_override
        else:
            from transformers import MobileViTV2Model

            self.backbone = MobileViTV2Model.from_pretrained(pretrain_model)
        self.head = nn.Conv2d(self.in_channels, 5, kernel_size=1, stride=1, padding=0)

    def forward(self, images: torch.Tensor, mb_hw: Tuple[int, int]) -> Dict[str, torch.Tensor]:
        mb_h, mb_w = int(mb_hw[0]), int(mb_hw[1])
        target_hw = (max(16, mb_h * self.resize_factor), max(16, mb_w * self.resize_factor))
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
        }

    def compute_loss(
        self,
        logits: torch.Tensor,
        adjusted_indices: torch.Tensor,
        reward_weights: torch.Tensor,
        fg_mask: Optional[torch.Tensor] = None,
        rate_weight: float = 0.0,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        b, p, mb_h, mb_w = logits.shape
        logits_flat = logits.permute(0, 2, 3, 1).reshape(b * mb_h * mb_w, p)
        targets_flat = adjusted_indices.reshape(b * mb_h * mb_w).long()
        ce_loss = F.cross_entropy(logits_flat, targets_flat, weight=reward_weights, reduction="mean")
        rate_loss = torch.zeros((), device=logits.device, dtype=logits.dtype)
        if rate_weight > 0.0:
            probs = F.softmax(logits, dim=1)
            level_weights = torch.arange(5, device=logits.device, dtype=logits.dtype).view(1, 5, 1, 1)
            exp_lvl = (probs * level_weights).sum(dim=1) / 4.0  # [B, mb_h, mb_w] in [0, 1]
            bg_mask = (1.0 - fg_mask.float()) if fg_mask is not None else torch.ones_like(exp_lvl)
            rate_loss = float(rate_weight) * (bg_mask * exp_lvl).mean()
        total = ce_loss + rate_loss
        return total, {"ce_loss": float(ce_loss.item()), "rate_loss": float(rate_loss.item()), "total_loss": float(total.item())}


def probe_app_enc_cuda_em(h2c_repo_dir: Path, device_id: int = 0) -> Dict[str, Any]:
    """
    Probes upstream `src/tools/AppEncCudaEM` NVENC binary on a tiny synthetic 1-frame 320x192 YUV clip.
    Never crashes if missing or incompatible (e.g., Windows, CPU-only, or Colab NVENC/glibc mismatch);
    returns explicit backend selection for provenance.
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
        subprocess.run(["git", "clone", "--depth", "1", HOW2COMPRESS_REPO_URL, str(repo)], check=True)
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
    """
    Encodes a single frame `[3, H, W]` into 1-frame H.264 bitstream via `AppEncCudaEM` (when probed OK)
    or `ffmpeg libx264 -g 1` fallback, returning `(recon_chw, packet_bytes)`.
    """
    _, h, w = frame_chw.shape
    if probe_info.get("available"):
        rgb_np = (frame_chw.clamp(0.0, 1.0).permute(1, 2, 0).detach().cpu().numpy() * 255.0).round().astype(np.uint8)
        import cv2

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
                [
                    "ffmpeg", "-y", "-loglevel", "error",
                    "-i", str(out_p), "-f", "rawvideo", "-pix_fmt", "rgb24", str(raw_out),
                ],
                check=True,
            )
            dec_np = np.fromfile(str(raw_out), dtype=np.uint8).reshape(h, w, 3)
            recon = torch.from_numpy(dec_np).to(device=frame_chw.device, dtype=frame_chw.dtype) / 255.0
            return recon.permute(2, 0, 1).contiguous(), pkt_bytes

    # Standard-compliant libx264 1-frame I-only fallback using exact same macroblock QP offsets
    dqp = None
    if levels_hw is not None:
        dqp = emphasis_levels_to_dqp(levels_hw.unsqueeze(0), mode="orig_constqp_offset", base_qp=float(base_qp))
    clip = frame_chw.unsqueeze(0).unsqueeze(0)  # [1, 1, 3, H, W]
    enc = _call_evaluate_real_codec(codec, clip, base_qp, dqp, family_id=1, gop_len=1, bframes=0)
    return enc["video_recon"][0, 0], int(sum(enc["packet_sizes"]))


@torch.no_grad()
def _collect_detections_for_clip(
    fpn_teacher: FrozenFPNDetectorTeacher,
    clean_video: torch.Tensor,
    recon_video: torch.Tensor,
    m_det: torch.Tensor,
    gt_boxes: torch.Tensor,
    ignore_boxes: torch.Tensor,
    cached_clean_info: Dict[str, Any],
) -> Dict[str, Any]:
    acc = fpn_teacher.evaluate_task_accuracy(
        clean_video,
        recon_video,
        m_det,
        gt_boxes=gt_boxes,
        ignore_boxes=ignore_boxes,
        require_real_detector=True,
        return_raw_detections=True,
        cached_clean_info=cached_clean_info,
    )
    return acc["raw_detections"]


def _summarize_sota_and_tracking(
    clip_records: Dict[Tuple[str, int], List[Dict[str, Any]]],
    seq_frame_dets: Dict[Tuple[str, int, str], List[Tuple[int, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]]],
    active_methods: Sequence[str],
    anchor_name: str,
    crfs: Sequence[int],
    bootstrap_resamples: int,
    run_tracking: bool = True,
) -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any]]:
    """
    Computes exact `eval_sota_and_tracking.py`-compatible AP@50, AP@50:95, YOLOv8s zero-shot AP,
    PCHIP Total/P-frame BDBR, 10k paired clip-block bootstrap 95% CIs, per-sequence MOT17-11/13 BDBR,
    and ByteTrack MOTA/IDF1/HOTA/IDSW metrics.
    """
    num_clips = len(clip_records[(anchor_name, crfs[0])])
    rng = np.random.default_rng(2026)
    boot_w = (
        rng.multinomial(num_clips, np.full(num_clips, 1.0 / float(num_clips)), size=bootstrap_resamples).astype(np.float64)
        if (bootstrap_resamples > 0 and num_clips >= 2)
        else None
    )

    methods_out: Dict[str, Any] = {}
    boot_curves: Dict[str, Optional[Dict[str, np.ndarray]]] = {}
    for m_name in active_methods:
        boot_curves[m_name] = (
            _PreparedClipBootstrapCurve({q: clip_records[(m_name, q)] for q in crfs}, crfs).evaluate_resampled_curves(boot_w)
            if boot_w is not None
            else None
        )
        pqp: Dict[str, Any] = {}
        for q in crfs:
            recs = clip_records[(m_name, q)]
            tot_bits = sum(sum(int(s) * 8 for s in r["packet_sizes"]) for r in recs)
            tot_pix = sum(len(r["frame_ids"]) * int(r["height"]) * int(r["width"]) for r in recs)
            p_bits = sum(sum(int(s) * 8 for s, ft in zip(r["packet_sizes"], r["frame_types"]) if ft != "I") for r in recs)
            p_pix = sum(sum(1 for ft in r["frame_types"] if ft != "I") * int(r["height"]) * int(r["width"]) for r in recs)
            all_gt = [torch.tensor(b, dtype=torch.float32).reshape(-1, 4) for r in recs for b in r["raw_detections"]["gt_boxes"]]
            all_ig = [torch.tensor(b, dtype=torch.float32).reshape(-1, 4) for r in recs for b in r["raw_detections"]["ignore_boxes"]]
            all_pb = [torch.tensor(b, dtype=torch.float32).reshape(-1, 4) for r in recs for b in r["raw_detections"]["pred_boxes"]]
            all_ps = [torch.tensor(s, dtype=torch.float32) for r in recs for s in r["raw_detections"]["pred_scores"]]
            coco_m = FrozenFPNDetectorTeacher.compute_dataset_level_coco_metrics(all_gt, all_pb, all_ps, all_ignore_boxes=all_ig)
            row_q: Dict[str, Any] = {
                "total_bpp": round(tot_bits / max(1, tot_pix), 5),
                "p_frame_bpp": round(p_bits / max(1, p_pix), 5) if p_pix > 0 else None,
                **coco_m,
            }
            if all("yolo_pred_boxes" in r["raw_detections"] for r in recs):
                all_yb = [torch.tensor(b, dtype=torch.float32).reshape(-1, 4) for r in recs for b in r["raw_detections"]["yolo_pred_boxes"]]
                all_ys = [torch.tensor(s, dtype=torch.float32) for r in recs for s in r["raw_detections"]["yolo_pred_scores"]]
                y_m = FrozenFPNDetectorTeacher.compute_dataset_level_coco_metrics(all_gt, all_yb, all_ys, all_ignore_boxes=all_ig)
                row_q["yolo_gt_ap50_pct"] = y_m["gt_ap50_pct"]
                row_q["yolo_gt_ap50_95_pct"] = y_m["gt_ap50_95_pct"]
            pqp[str(q)] = row_q
        methods_out[m_name] = {"per_qp": pqp}

    anc = methods_out[anchor_name]["per_qp"]
    ar = [anc[str(q)]["total_bpp"] for q in crfs]
    ap = [anc[str(q)]["p_frame_bpp"] for q in crfs]
    a50 = [anc[str(q)]["gt_ap50_pct"] for q in crfs]
    a95 = [anc[str(q)]["gt_ap50_95_pct"] for q in crfs]
    has_yolo = all("yolo_gt_ap50_pct" in anc[str(q)] for q in crfs)
    ay50 = [anc[str(q)]["yolo_gt_ap50_pct"] for q in crfs] if has_yolo else []
    ay95 = [anc[str(q)]["yolo_gt_ap50_95_pct"] for q in crfs] if has_yolo else []

    for m_name, entry in methods_out.items():
        mpqp = entry["per_qp"]
        mr = [mpqp[str(q)]["total_bpp"] for q in crfs]
        mp = [mpqp[str(q)]["p_frame_bpp"] for q in crfs]
        m50 = [mpqp[str(q)]["gt_ap50_pct"] for q in crfs]
        m95 = [mpqp[str(q)]["gt_ap50_95_pct"] for q in crfs]
        is_anc = m_name == anchor_name
        entry["bdbr_tot_gt_ap50_pct"] = 0.0 if is_anc else _safe_bdbr(ar, a50, mr, m50)
        entry["bdbr_p_gt_ap50_pct"] = 0.0 if is_anc else (_safe_bdbr(ap, a50, mp, m50) if all(x is not None for x in ap + mp) else None)
        entry["bdbr_tot_gt_ap50_95_pct"] = 0.0 if is_anc else _safe_bdbr(ar, a95, mr, m95)
        entry["bdbr_p_gt_ap50_95_pct"] = 0.0 if is_anc else (_safe_bdbr(ap, a95, mp, m95) if all(x is not None for x in ap + mp) else None)

        if has_yolo and all("yolo_gt_ap50_pct" in mpqp[str(q)] for q in crfs):
            my50 = [mpqp[str(q)]["yolo_gt_ap50_pct"] for q in crfs]
            my95 = [mpqp[str(q)]["yolo_gt_ap50_95_pct"] for q in crfs]
            entry["bdbr_tot_yolo_gt_ap50_pct"] = 0.0 if is_anc else _safe_bdbr(ar, ay50, mr, my50)
            entry["bdbr_p_yolo_gt_ap50_pct"] = 0.0 if is_anc else (_safe_bdbr(ap, ay50, mp, my50) if all(x is not None for x in ap + mp) else None)
            entry["bdbr_tot_yolo_gt_ap50_95_pct"] = 0.0 if is_anc else _safe_bdbr(ar, ay95, mr, my95)

        if boot_curves[anchor_name] is not None and boot_curves[m_name] is not None and not is_anc:
            ci50 = _summarize_bootstrap_samples(
                _compute_bdbr_samples(
                    boot_curves[anchor_name]["total_bpp"],
                    boot_curves[anchor_name]["gt_ap50_pct"],
                    boot_curves[m_name]["total_bpp"],
                    boot_curves[m_name]["gt_ap50_pct"],
                )
            )
            entry["bdbr_tot_gt_ap50_ci95"] = ci50["ci95"] if ci50 else None
            if "yolo_gt_ap50_pct" in boot_curves[anchor_name] and "yolo_gt_ap50_pct" in boot_curves[m_name]:
                ci_y = _summarize_bootstrap_samples(
                    _compute_bdbr_samples(
                        boot_curves[anchor_name]["total_bpp"],
                        boot_curves[anchor_name]["yolo_gt_ap50_pct"],
                        boot_curves[m_name]["total_bpp"],
                        boot_curves[m_name]["yolo_gt_ap50_pct"],
                    )
                )
                entry["bdbr_tot_yolo_gt_ap50_ci95"] = ci_y["ci95"] if ci_y else None

    # Per-sequence disaggregation (e.g., MOT17-11 vs MOT17-13)
    per_seq_out: Dict[str, Any] = {}
    seq_names = sorted({r["frame_ids"][0].split("/")[0] for r in clip_records[(anchor_name, crfs[0])] if r.get("frame_ids")})
    for seq_name in seq_names:
        seq_methods: Dict[str, Any] = {}
        for m_name in active_methods:
            spqp: Dict[str, Any] = {}
            for q in crfs:
                s_recs = [r for r in clip_records[(m_name, q)] if r["frame_ids"] and r["frame_ids"][0].split("/")[0] == seq_name]
                tot_bits = sum(sum(int(s) * 8 for s in r["packet_sizes"]) for r in s_recs)
                tot_pix = sum(len(r["frame_ids"]) * int(r["height"]) * int(r["width"]) for r in s_recs)
                all_gt = [torch.tensor(b, dtype=torch.float32).reshape(-1, 4) for r in s_recs for b in r["raw_detections"]["gt_boxes"]]
                all_ig = [torch.tensor(b, dtype=torch.float32).reshape(-1, 4) for r in s_recs for b in r["raw_detections"]["ignore_boxes"]]
                all_pb = [torch.tensor(b, dtype=torch.float32).reshape(-1, 4) for r in s_recs for b in r["raw_detections"]["pred_boxes"]]
                all_ps = [torch.tensor(s, dtype=torch.float32) for r in s_recs for s in r["raw_detections"]["pred_scores"]]
                coco_m = FrozenFPNDetectorTeacher.compute_dataset_level_coco_metrics(all_gt, all_pb, all_ps, all_ignore_boxes=all_ig)
                spqp[str(q)] = {"total_bpp": round(tot_bits / max(1, tot_pix), 5), **coco_m}
            seq_methods[m_name] = {"per_qp": spqp}
        s_anc = seq_methods[anchor_name]["per_qp"]
        s_ar = [s_anc[str(q)]["total_bpp"] for q in crfs]
        s_a50 = [s_anc[str(q)]["gt_ap50_pct"] for q in crfs]
        for m_name, s_entry in seq_methods.items():
            s_mp = s_entry["per_qp"]
            s_mr = [s_mp[str(q)]["total_bpp"] for q in crfs]
            s_m50 = [s_mp[str(q)]["gt_ap50_pct"] for q in crfs]
            s_entry["bdbr_tot_gt_ap50_pct"] = 0.0 if m_name == anchor_name else _safe_bdbr(s_ar, s_a50, s_mr, s_m50)
        per_seq_out[seq_name] = seq_methods

    # ByteTrack Tracking metrics
    tracking_out: Dict[str, Any] = {}
    if run_tracking and seq_frame_dets:
        seqs_present = sorted({k[2] for k in seq_frame_dets})
        for m_name in active_methods:
            per_qp_trk: Dict[str, Any] = {}
            for q in crfs:
                seq_summaries = []
                per_seq_q: Dict[str, Any] = {}
                for seq_name in seqs_present:
                    frames_data = sorted(seq_frame_dets.get((m_name, q, seq_name), []), key=lambda row: row[0])
                    if not frames_data:
                        continue
                    tracker = ByteTrackerKalman()
                    gb_seq, gid_seq, ig_seq, tb_seq, tid_seq = [], [], [], [], []
                    for _, gb_np, gid_np, ig_np, pb_np, ps_np in frames_data:
                        trk_boxes, trk_ids = tracker.update(pb_np, ps_np)
                        gb_seq.append(gb_np)
                        gid_seq.append(gid_np)
                        ig_seq.append(ig_np)
                        tb_seq.append(trk_boxes)
                        tid_seq.append(trk_ids)
                    seq_m = compute_mot_tracking_metrics(gb_seq, gid_seq, tb_seq, tid_seq, ignore_boxes_seq=ig_seq)
                    per_seq_q[seq_name] = {k: v for k, v in seq_m.items() if k != "hota_per_alpha"}
                    seq_summaries.append(seq_m)
                pooled = pool_mot_tracking_summaries(seq_summaries)
                pooled["total_bpp"] = methods_out[m_name]["per_qp"][str(q)]["total_bpp"]
                pooled["p_frame_bpp"] = methods_out[m_name]["per_qp"][str(q)]["p_frame_bpp"]
                pooled["per_sequence"] = per_seq_q
                per_qp_trk[str(q)] = pooled
            tracking_out[m_name] = {"per_qp": per_qp_trk}

        anc_trk = tracking_out[anchor_name]["per_qp"]
        ar_t = [anc_trk[str(q)]["total_bpp"] for q in crfs]
        a_mota = [anc_trk[str(q)]["mota_pct"] for q in crfs]
        a_idf1 = [anc_trk[str(q)]["idf1_pct"] for q in crfs]
        a_hota = [anc_trk[str(q)]["hota_pct"] for q in crfs]
        for m_name, t_entry in tracking_out.items():
            mpqp = t_entry["per_qp"]
            mr_t = [mpqp[str(q)]["total_bpp"] for q in crfs]
            m_mota = [mpqp[str(q)]["mota_pct"] for q in crfs]
            m_idf1 = [mpqp[str(q)]["idf1_pct"] for q in crfs]
            m_hota = [mpqp[str(q)]["hota_pct"] for q in crfs]
            is_anc = m_name == anchor_name
            t_entry["bdbr_tot_mota_pct"] = 0.0 if is_anc else (_safe_bdbr(ar_t, a_mota, mr_t, m_mota) if all(x is not None for x in a_mota + m_mota) else None)
            t_entry["bdbr_tot_idf1_pct"] = 0.0 if is_anc else (_safe_bdbr(ar_t, a_idf1, mr_t, m_idf1) if all(x is not None for x in a_idf1 + m_idf1) else None)
            t_entry["bdbr_tot_hota_pct"] = 0.0 if is_anc else (_safe_bdbr(ar_t, a_hota, mr_t, m_hota) if all(x is not None for x in a_hota + m_hota) else None)

    return methods_out, per_seq_out, tracking_out


@torch.no_grad()
def evaluate_predictor_on_tscope_protocol(
    predictor_variants: List[Tuple[str, nn.Module, str]],
    data_root: str,
    codec: HybridX265STE,
    fpn_teacher: FrozenFPNDetectorTeacher,
    device: torch.device,
    img_hw: Tuple[int, int] = (IMG_H, IMG_W),
    gop_len: int = EVAL_GOP_LEN,
    bframes: int = 0,
    family_id: int = 0,
    bootstrap_resamples: int = 10000,
    run_tracking: bool = True,
) -> Dict[str, Any]:
    """
    Evaluates one or more `(method_label, model_instance, dqp_mode)` predictors against `anchor_x265`/`anchor_x264`
    on T-SCOPE v3's exact held-out MOT17 32-frame GOP test split (`MOT17-11` + `MOT17-13`, 51 GOPs, 1,632 frames).
    """
    dataset = _construct_real_dataset(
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
    if len(dataset) == 0:
        raise RuntimeError(f"No held-out MOT17 test clips found at {data_root}")

    anchor_name = "anchor_x265" if family_id == 0 else "anchor_x264"
    active_methods = [anchor_name] + [lbl for lbl, _, _ in predictor_variants]
    clip_records: Dict[Tuple[str, int], List[Dict[str, Any]]] = {(m, q): [] for m in active_methods for q in CRFS}
    seq_frame_dets: Dict[Tuple[str, int, str], List[Tuple[int, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]]] = {}

    mb_hw = (img_hw[0] // 16, img_hw[1] // 16)
    t0 = time.perf_counter()

    for idx in range(len(dataset)):
        sample = dataset[idx]
        seq_name = sample["seq_name"].split("-FRCNN")[0]
        video = sample["video"].unsqueeze(0).to(device)
        m_det = sample["m_det"].unsqueeze(0).to(device)
        gt_boxes = sample["gt_boxes"].unsqueeze(0).to(device)
        ignore_boxes = sample["ignore_boxes"].unsqueeze(0).to(device)
        gt_tids = sample.get("gt_track_ids")
        b, t, c, h, w = video.shape
        clean_flat = video.view(b * t, c, h, w)

        clean_dets = []
        for st in range(0, clean_flat.shape[0], 4):
            sub_cd = fpn_teacher.detector(list(torch.clamp(clean_flat[st : st + 4], 0.0, 1.0)))
            clean_dets.extend({k: v.detach().cpu() for k, v in d.items()} for d in sub_cd)
        cached_clean_info = {"t_feats": fpn_teacher.extract_fast_pyramid(clean_flat), "clean_dets": clean_dets}

        # Precompute levels once per clip per unique model (How2Compress is CRF-agnostic per model!)
        cached_levels: Dict[int, torch.Tensor] = {}
        for _, model_inst, _ in predictor_variants:
            mid = id(model_inst)
            if mid not in cached_levels:
                model_inst.eval()
                if isinstance(model_inst, How2CompressAdaptedModel):
                    pred = model_inst(clean_flat, mb_hw)
                    lvls = pred["levels"]
                else:
                    # Upstream MobileVitV2 interface (`set_output_size`)
                    if hasattr(model_inst, "set_output_size"):
                        model_inst.set_output_size(mb_hw)
                    x_in = F.interpolate(clean_flat, size=(mb_hw[0] * 4, mb_hw[1] * 4), mode="bilinear", align_corners=False)
                    ems_idx, _, _ = model_inst(x_in)
                    lvls = ems_idx.view(t, mb_hw[0], mb_hw[1])
                cached_levels[mid] = lvls.unsqueeze(0).detach()

        for qp in CRFS:
            encoded_by_method: Dict[str, Dict[str, Any]] = {}
            encoded_by_method[anchor_name] = _call_evaluate_real_codec(
                codec, video, qp, None, family_id=family_id, gop_len=gop_len, bframes=bframes
            )
            for lbl, model_inst, dqp_mode in predictor_variants:
                lvls_clip = cached_levels[id(model_inst)]
                dqp_map = emphasis_levels_to_dqp(lvls_clip, mode=dqp_mode, base_qp=float(qp))
                encoded_by_method[lbl] = _call_evaluate_real_codec(
                    codec, video, qp, dqp_map, family_id=family_id, gop_len=gop_len, bframes=bframes
                )

            for m_name, c_out in encoded_by_method.items():
                raw_d = _collect_detections_for_clip(
                    fpn_teacher, video, c_out["video_recon"], m_det, gt_boxes, ignore_boxes, cached_clean_info
                )
                raw_keys = ["gt_boxes", "ignore_boxes", "pred_boxes", "pred_scores"]
                if "yolo_pred_boxes" in raw_d:
                    raw_keys.extend(["yolo_pred_boxes", "yolo_pred_scores"])
                clip_records[(m_name, qp)].append(
                    {
                        "frame_ids": sample["frame_ids"],
                        "packet_sizes": c_out["packet_sizes"],
                        "frame_types": c_out["frame_types"],
                        "height": h,
                        "width": w,
                        "raw_detections": {k: [v.tolist() for v in raw_d[k]] for k in raw_keys},
                    }
                )
                if run_tracking and gt_tids is not None:
                    gt_f_cpu = gt_boxes[0].detach().cpu()
                    tids_cpu = gt_tids.detach().cpu()
                    for f_i, fid_str in enumerate(sample["frame_ids"]):
                        f_num = int(fid_str.split("/")[-1])
                        v_mask = gt_f_cpu[f_i][:, 0] >= 0.0
                        seq_frame_dets.setdefault((m_name, qp, seq_name), []).append(
                            (
                                f_num,
                                raw_d["gt_boxes"][f_i].numpy(),
                                tids_cpu[f_i][v_mask].numpy().astype(np.int64),
                                raw_d["ignore_boxes"][f_i].numpy(),
                                raw_d["pred_boxes"][f_i].numpy(),
                                raw_d["pred_scores"][f_i].numpy(),
                            )
                        )

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        if (idx + 1) % 5 == 0 or (idx + 1) == len(dataset):
            print(f"[Eval fam={family_id}] Clip {idx + 1}/{len(dataset)} ({time.perf_counter() - t0:.1f}s)", flush=True)

    methods_out, per_seq_out, tracking_out = _summarize_sota_and_tracking(
        clip_records, seq_frame_dets, active_methods, anchor_name, CRFS, bootstrap_resamples, run_tracking=run_tracking
    )
    return {
        "anchor": anchor_name,
        "codec": "libx265" if family_id == 0 else "libx264",
        "num_clips": len(dataset),
        "methods": methods_out,
        "per_sequence": per_seq_out,
        "tracking": tracking_out,
    }


def _build_upstream_mobilevit_model(h2c_repo_dir: Path, device: torch.device) -> Tuple[nn.Module, str]:
    """
    Imports upstream `MobileVitV2` directly from `wyhallenwu/how2compress/src/model/hgmodel.py` when cloned,
    preserving upstream's exact `loss_fn_det` (including softmax-before-cross-entropy) for faithful reproduction.
    """
    repo_str = str(Path(h2c_repo_dir).resolve())
    if (Path(h2c_repo_dir) / "src" / "model" / "hgmodel.py").is_file():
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

    # Fallback faithful replica if `--no_clone` is used offline
    class _FaithfulOriginalFallback(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            from transformers import MobileViTV2Model

            self.model = MobileViTV2Model.from_pretrained("apple/mobilevitv2-1.0-imagenet1k-256")
            self.output_size: Optional[Tuple[int, int]] = None
            self.conv = nn.Conv2d(512, 5, 1, 1, 0)

        def set_output_size(self, size: Tuple[int, int]) -> None:
            self.output_size = size

        def forward(self, images: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, List[Any]]:
            assert self.output_size is not None
            outputs = self.model(images)
            ems_map = F.interpolate(outputs.last_hidden_state, self.output_size, mode="bilinear")
            ems_map = F.softmax(self.conv(ems_map), dim=1)
            _, idx = torch.max(ems_map, dim=1)
            idx_flat = idx.view(images.shape[0], -1)
            probs_flat = ems_map.permute(0, 2, 3, 1).reshape(images.shape[0], -1, 5)
            return idx_flat, probs_flat, []

        def loss_fn_det(self, _idx, probs_flat, reward_mapping, weight_mAP, map_50_95_val, adjusted_indices):
            loss1 = -torch.log(torch.clamp(torch.tensor(float(map_50_95_val), device=probs_flat.device), 0.01, 0.99)) * weight_mAP
            loss2 = F.cross_entropy(probs_flat.reshape(-1, 5), adjusted_indices.reshape(-1).long(), reward_mapping, reduction="mean") * 5.0
            return loss1 + loss2, float(loss1.item()), float(loss2.item())

    return _FaithfulOriginalFallback().to(device), "faithful_inline_fallback"


def run_original_how2compress(args: argparse.Namespace, device: torch.device) -> Dict[str, Any]:
    """
    Mode 1: Faithful How2Compress Original reproduction + Diagnostic Bridge to T-SCOPE's 32-frame GOP HEVC split.
    """
    h2c_dir = Path(args.h2c_repo_dir)
    repo_info = _ensure_h2c_repo(h2c_dir, auto_clone=not args.no_clone)
    probe_info = probe_app_enc_cuda_em(h2c_dir, device_id=0)
    print(f"[Original Mode] Repo={repo_info} | Encoder probe={probe_info}", flush=True)

    fpn_teacher = FrozenFPNDetectorTeacher(pretrained=True, use_yolov8s=True).to(device)
    if not fpn_teacher.use_torchvision or not fpn_teacher.use_yolov8s or fpn_teacher.yolo_wrapper is None:
        raise RuntimeError("Original mode requires both Faster R-CNN v2 and YOLOv8s (`ultralytics`) on Colab.")

    codec = HybridX265STE(use_real_x265_in_forward=True, preset="medium").to(device)
    codec_fast = HybridX265STE(use_real_x265_in_forward=True, preset="ultrafast").to(device)

    sequences = [s.strip() for s in args.orig_sequences.split(",") if s.strip()]
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    orig_seq_results: Dict[str, Any] = {}
    trained_models: Dict[str, nn.Module] = {}

    # Load full sequences at 640x384 (16:9, divisible by 16) using RealVCMVideoDataset (`clip_len=1, stride=1`)
    full_ds = _construct_real_dataset(
        data_root=args.data_root,
        shard_id=0,
        num_shards=1,
        clip_len=1,
        stride=1,
        img_hw=(args.img_h, args.img_w),
        is_train=False,
        enforce_disjoint_split=False,
        split=None,
    )
    seq_to_indices: Dict[str, List[int]] = {}
    for i, meta in enumerate(full_ds.clips):
        sname = meta["seq_name"].split("-FRCNN")[0]
        if sname in sequences:
            seq_to_indices.setdefault(sname, []).append(i)

    mb_h, mb_w = args.img_h // 16, args.img_w // 16
    reward_weights = torch.exp(torch.tensor(ORIG_REWARD_MAPPING, dtype=torch.float32, device=device))

    for seq_name in sequences:
        idxs = seq_to_indices.get(seq_name, [])
        if not idxs:
            print(f"[Original Mode] Warning: sequence {seq_name} not found under {args.data_root}", flush=True)
            continue
        split_at = int(0.70 * len(idxs))
        train_idxs = idxs[:split_at]
        val_idxs = idxs[split_at:]
        if args.orig_max_frames > 0:
            train_idxs = train_idxs[: args.orig_max_frames]
            val_idxs = val_idxs[: max(8, args.orig_max_frames // 2)]

        model, model_src = _build_upstream_mobilevit_model(h2c_dir, device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.orig_lr)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, args.orig_epochs * max(1, len(train_idxs) // args.orig_batch_size)), eta_min=1e-6)
        perm_rng = torch.Generator().manual_seed(2026)
        gpu_rng = torch.Generator(device=device).manual_seed(2026) if device.type == "cuda" else torch.Generator().manual_seed(2026)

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
                x_res = F.interpolate(images, size=(mb_h * 4, mb_w * 4), mode="bilinear", align_corners=False)

                ems_idx, ems_probs, _ = model(x_res)
                levels_grid = ems_idx.view(images.shape[0], mb_h, mb_w)

                # Encode 1-frame H.264 chunks (NVENC AppEncCudaEM or libx264 fallback)
                with torch.no_grad():
                    recons = []
                    for bi in range(images.shape[0]):
                        rec_f, _ = _encode_single_frame_h264(images[bi], levels_grid[bi], base_qp=37, probe_info=probe_info, codec=codec_fast, device_id=0)
                        recons.append(rec_f)
                    recon_batch = torch.stack(recons, dim=0)

                    ssim_diffs = compute_mb_ssim_per_block(recon_batch, images, block_size=16)
                    explore = max(0.8 - 0.1 * step, 0.1)
                    adj = vectorized_adjust_emphasis_labels(
                        gts_l, ems_idx.detach(), ssim_diffs, mb_h, mb_w, args.img_h, args.img_w,
                        threshold_inside=ORIG_THRESHOLD_INSIDE, threshold_outside=ORIG_THRESHOLD_OUTSIDE,
                        explore_prob=explore, halo_cells=0, rng=gpu_rng,
                    )

                    # Second encode with adjusted labels for YOLOv8s mAP reward (faithful to train_mb_det.py)
                    recons2 = []
                    adj_grid = adj.view(images.shape[0], mb_h, mb_w)
                    for bi in range(images.shape[0]):
                        rec_f2, _ = _encode_single_frame_h264(images[bi], adj_grid[bi], base_qp=37, probe_info=probe_info, codec=codec_fast, device_id=0)
                        recons2.append(rec_f2)
                    recon_batch2 = torch.stack(recons2, dim=0)

                    y_res = fpn_teacher.yolo_wrapper.predict(source=recon_batch2, imgsz=max(args.img_h, args.img_w), conf=0.01, classes=[0], verbose=False)
                    y_boxes = [r.boxes.xyxy.detach().cpu() for r in y_res]
                    y_scores = [r.boxes.conf.detach().cpu() for r in y_res]
                    y_coco = FrozenFPNDetectorTeacher.compute_dataset_level_coco_metrics(gts_l, y_boxes, y_scores)
                    map50_95_val = float(y_coco["gt_ap50_95_pct"]) / 100.0 if math.isfinite(y_coco["gt_ap50_95_pct"]) else 0.3

                # Upstream MobileVitV2.loss_fn_det expects `ems_map_v` (already softmaxed -> preserves upstream bug)
                if model_src == "upstream_src_model_hgmodel":
                    class _MockMAP:
                        map50_95 = map50_95_val

                    loss, _, _ = model.loss_fn_det(ems_idx, ems_probs, reward_weights, torch.tensor([10.0], device=device), _MockMAP(), adj)
                else:
                    loss, _, _ = model.loss_fn_det(ems_idx, ems_probs, reward_weights, torch.tensor([10.0], device=device), map50_95_val, adj)

                loss = loss.mean()
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                scheduler.step()
                ep_losses.append(float(loss.item()))
                step += 1
            print(f"[Original Mode | {seq_name}] Epoch {ep + 1}/{args.orig_epochs} | mean_loss={np.mean(ep_losses):.4f}", flush=True)

        ckpt_path = ckpt_dir / f"how2compress_orig_{seq_name}.pt"
        torch.save({"state_dict": model.state_dict(), "sequence": seq_name, "model_src": model_src}, ckpt_path)
        trained_models[seq_name] = model

        # Evaluate on 30% held-out frames of this sequence vs Uniform 1-frame H.264 anchor QP in {30,34,37,41,45}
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
                sub = F.interpolate(val_tensor[st : st + 16], size=(mb_h * 4, mb_w * 4), mode="bilinear", align_corners=False)
                ems_idx, _, _ = model(sub)
                pred_levels_list.append(ems_idx.view(-1, mb_h, mb_w))
        val_levels = torch.cat(pred_levels_list, dim=0)

        # Evaluate How2Compress Original (adaptive QP per frame) vs Uniform QP anchors
        h2c_bytes = 0
        h2c_recons = []
        for fi in range(val_tensor.shape[0]):
            rec_f, nbytes = _encode_single_frame_h264(val_tensor[fi], val_levels[fi], base_qp=37, probe_info=probe_info, codec=codec, device_id=0)
            h2c_bytes += nbytes
            h2c_recons.append(rec_f)
        h2c_recon_t = torch.stack(h2c_recons, dim=0)
        h2c_bpp = round((h2c_bytes * 8.0) / float(val_tensor.shape[0] * args.img_h * args.img_w), 5)

        @torch.no_grad()
        def _eval_detectors_on_frames(frames_t: torch.Tensor) -> Dict[str, float]:
            fr_pb, fr_ps, y_pb, y_ps = [], [], [], []
            for st in range(0, frames_t.shape[0], 4):
                dets = fpn_teacher.detector(list(frames_t[st : st + 4].clamp(0.0, 1.0)))
                for d in dets:
                    m = (d["labels"] == 1) & (d["scores"] >= 0.01)
                    fr_pb.append(d["boxes"][m].detach().cpu())
                    fr_ps.append(d["scores"][m].detach().cpu())
                y_res = fpn_teacher.yolo_wrapper.predict(source=frames_t[st : st + 4].clamp(0.0, 1.0), imgsz=max(args.img_h, args.img_w), conf=0.01, classes=[0], verbose=False)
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

        h2c_acc = _eval_detectors_on_frames(h2c_recons_t := h2c_recon_t)
        uni_curves: Dict[str, Any] = {}
        for uqp in ORIG_QPS:
            ubytes = 0
            urecons = []
            for fi in range(val_tensor.shape[0]):
                rec_u, nb_u = _encode_single_frame_h264(val_tensor[fi], None, base_qp=uqp, probe_info=probe_info, codec=codec, device_id=0)
                ubytes += nb_u
                urecons.append(rec_u)
            u_bpp = round((ubytes * 8.0) / float(val_tensor.shape[0] * args.img_h * args.img_w), 5)
            u_acc = _eval_detectors_on_frames(torch.stack(urecons, dim=0))
            uni_curves[str(uqp)] = {"total_bpp": u_bpp, **u_acc}

        # Bitrate saving vs Uniform QP=30 (upstream primary comparison baseline)
        bpp_q30 = uni_curves["30"]["total_bpp"]
        rate_saving_vs_qp30_pct = round((1.0 - h2c_bpp / max(1e-9, bpp_q30)) * 100.0, 2)
        orig_seq_results[seq_name] = {
            "val_frames_count": len(val_idxs),
            "ckpt_path": str(ckpt_path),
            "ckpt_sha256": sha256_file(ckpt_path),
            "how2compress_original": {"total_bpp": h2c_bpp, "rate_saving_vs_qp30_pct": rate_saving_vs_qp30_pct, **h2c_acc},
            "uniform_h264_anchor": uni_curves,
        }
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # Diagnostic Bridge: evaluate trained Original checkpoint (MOT17-11 model, or first available) on T-SCOPE 32-frame libx265 GOPs
    bridge_report: Dict[str, Any] = {}
    if trained_models:
        bridge_seq = "MOT17-11" if "MOT17-11" in trained_models else next(iter(trained_models))
        bridge_model = trained_models[bridge_seq]
        bridge_report = evaluate_predictor_on_tscope_protocol(
            predictor_variants=[
                ("how2compress_orig_bridge_bidir", bridge_model, "bidir"),
                ("how2compress_orig_bridge_nonneg", bridge_model, "nonneg"),
            ],
            data_root=args.data_root,
            codec=codec,
            fpn_teacher=fpn_teacher,
            device=device,
            img_hw=(args.img_h, args.img_w),
            gop_len=args.gop_len,
            bframes=args.bframes,
            family_id=0,
            bootstrap_resamples=args.bootstrap_resamples,
            run_tracking=True,
        )
        bridge_report["source_checkpoint_sequence"] = bridge_seq

    report = {
        "schema_version": SCHEMA_VERSION,
        "mode": "original",
        "provenance": {
            "h2c_repo": repo_info,
            "encoder_probe": probe_info,
            "img_h": args.img_h,
            "img_w": args.img_w,
            "orig_sequences": sequences,
            "orig_epochs": args.orig_epochs,
            "orig_lr": args.orig_lr,
            "yolo_substitute": "yolov8s_coco_class0 (upstream private best_MOT_1920.pt unavailable)",
            "upstream_double_softmax_preserved": True,
        },
        "original_single_frame_protocol": orig_seq_results,
        "diagnostic_bridge_tscope_libx265_gop32": bridge_report,
    }
    out_json = out_dir / "how2compress_original_report.json"
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[Original Mode] Saved report -> {out_json}", flush=True)
    return report


def train_adapted_how2compress(
    args: argparse.Namespace,
    fpn_teacher: FrozenFPNDetectorTeacher,
    device: torch.device,
) -> Tuple[How2CompressAdaptedModel, Path, List[Dict[str, Any]]]:
    """
    Fair 1-to-1 How2Compress training under T-SCOPE v3 disjoint splits:
      - Train: MOT17-02, MOT17-04, MOT17-05, MOT17-10 (`clip_len=4, stride=8`)
      - Val:   MOT17-09 (`clip_len=4, stride=4`) for best-checkpoint selection
      - Teacher: frozen Faster R-CNN / GT pedestrian boxes only (YOLOv8s never seen during training!)
    """
    torch.manual_seed(2026)
    np.random.seed(2026)

    train_ds = _construct_real_dataset(
        data_root=args.data_root, shard_id=0, num_shards=1,
        clip_len=TRAIN_CLIP_LEN, stride=TRAIN_CLIP_LEN * 2,
        img_hw=(args.img_h, args.img_w), is_train=True, enforce_disjoint_split=True, split="train",
    )
    val_ds = _construct_real_dataset(
        data_root=args.data_root, shard_id=0, num_shards=1,
        clip_len=TRAIN_CLIP_LEN, stride=TRAIN_CLIP_LEN,
        img_hw=(args.img_h, args.img_w), is_train=False, enforce_disjoint_split=True, split="val",
    )
    if len(train_ds) == 0 or len(val_ds) == 0:
        raise RuntimeError(f"Disjoint MOT17 train/val clips missing at {args.data_root} (train={len(train_ds)}, val={len(val_ds)})")

    model = How2CompressAdaptedModel(resize_factor=4).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.adapted_lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, args.adapted_epochs), eta_min=1e-6)

    codec_train = HybridX265STE(use_real_x265_in_forward=True, preset="ultrafast").to(device)
    codec_val = HybridX265STE(use_real_x265_in_forward=True, preset="medium").to(device)
    reward_weights = torch.exp(torch.tensor(ORIG_REWARD_MAPPING, dtype=torch.float32, device=device))

    mb_h, mb_w = args.img_h // 16, args.img_w // 16
    rng = np.random.default_rng(2026)
    torch_rng = torch.Generator(device=device).manual_seed(2026) if device.type == "cuda" else torch.Generator().manual_seed(2026)

    out_dir = Path(args.output_dir)
    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    best_ckpt_path = ckpt_dir / "how2compress_adapted_best.pt"
    best_val_loss = float("inf")
    history: List[Dict[str, Any]] = []

    val_indices = list(range(0, len(val_ds), max(1, len(val_ds) // 16)))[:16]

    for epoch in range(1, args.adapted_epochs + 1):
        model.train()
        order = rng.permutation(len(train_ds))
        if args.adapted_max_clips_per_epoch > 0:
            order = order[: args.adapted_max_clips_per_epoch]

        ep_losses: List[float] = []
        ep_ce: List[float] = []
        ep_rate: List[float] = []
        t0 = time.perf_counter()

        for step_i, ds_idx in enumerate(order.tolist()):
            sample = train_ds[int(ds_idx)]
            video = sample["video"].unsqueeze(0).to(device)  # [1, T, 3, H, W]
            gt_all = sample["gt_boxes"]  # [T, max_boxes, 4]
            b, t, c, h, w = video.shape
            clean_flat = video.view(b * t, c, h, w)
            gt_list = [gt_all[fi][gt_all[fi][:, 0] >= 0.0] for fi in range(t)]
            qp = int(CRFS[step_i % len(CRFS)])

            pred = model(clean_flat, (mb_h, mb_w))
            dqp_map = emphasis_levels_to_dqp(pred["levels"].unsqueeze(0).detach(), mode="nonneg")
            with torch.no_grad():
                enc = _call_evaluate_real_codec(codec_train, video, qp, dqp_map, family_id=0, gop_len=t, bframes=0)
                recon_flat = enc["video_recon"].view(b * t, c, h, w)
                ssim_diffs = compute_mb_ssim_per_block(recon_flat, clean_flat, block_size=16)

            explore = max(0.5 * (1.0 - float(epoch - 1) / max(1, args.adapted_epochs)), 0.05)
            adj = vectorized_adjust_emphasis_labels(
                gt_list, pred["levels"].view(t, -1).detach(), ssim_diffs,
                mb_h, mb_w, h, w,
                threshold_inside=ORIG_THRESHOLD_INSIDE,
                threshold_outside=ORIG_THRESHOLD_OUTSIDE,
                explore_prob=explore,
                halo_cells=1,
                rng=torch_rng,
            )
            fg_mask = build_fg_macroblock_mask(gt_list, mb_h, mb_w, h, w, halo_cells=1, device=device)
            loss, l_stats = model.compute_loss(pred["logits"], adj, reward_weights, fg_mask=fg_mask, rate_weight=args.adapted_rate_weight)

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()

            ep_losses.append(l_stats["total_loss"])
            ep_ce.append(l_stats["ce_loss"])
            ep_rate.append(l_stats["rate_loss"])

        scheduler.step()

        # Validation on disjoint MOT17-09 at CRF=32
        model.eval()
        val_losses: List[float] = []
        val_aps: List[float] = []
        val_bpps: List[float] = []
        with torch.no_grad():
            for v_idx in val_indices:
                v_sample = val_ds[int(v_idx)]
                v_vid = v_sample["video"].unsqueeze(0).to(device)
                v_gt = v_sample["gt_boxes"].unsqueeze(0).to(device)
                v_ig = v_sample["ignore_boxes"].unsqueeze(0).to(device)
                v_md = v_sample["m_det"].unsqueeze(0).to(device)
                v_t = v_vid.shape[1]
                v_flat = v_vid.view(v_t, 3, args.img_h, args.img_w)
                v_gt_list = [v_sample["gt_boxes"][fi][v_sample["gt_boxes"][fi][:, 0] >= 0.0] for fi in range(v_t)]

                v_pred = model(v_flat, (mb_h, mb_w))
                v_dqp = emphasis_levels_to_dqp(v_pred["levels"].unsqueeze(0), mode="nonneg")
                v_enc = _call_evaluate_real_codec(codec_val, v_vid, 32, v_dqp, family_id=0, gop_len=v_t, bframes=0)
                v_ssim = compute_mb_ssim_per_block(v_enc["video_recon"].view(v_t, 3, args.img_h, args.img_w), v_flat, block_size=16)
                v_adj = vectorized_adjust_emphasis_labels(
                    v_gt_list, v_pred["levels"].view(v_t, -1), v_ssim,
                    mb_h, mb_w, args.img_h, args.img_w, explore_prob=0.0, halo_cells=1,
                )
                v_fg = build_fg_macroblock_mask(v_gt_list, mb_h, mb_w, args.img_h, args.img_w, halo_cells=1, device=device)
                _, v_stats = model.compute_loss(v_pred["logits"], v_adj, reward_weights, fg_mask=v_fg, rate_weight=args.adapted_rate_weight)
                val_losses.append(v_stats["total_loss"])
                val_bpps.append(float(v_enc["total_bpp"]))
                acc_v = fpn_teacher.evaluate_task_accuracy(v_vid, v_enc["video_recon"], v_md, gt_boxes=v_gt, ignore_boxes=v_ig, require_real_detector=True)
                if math.isfinite(acc_v.get("gt_ap50_pct", float("nan"))):
                    val_aps.append(float(acc_v["gt_ap50_pct"]))

        mean_val_loss = float(np.mean(val_losses))
        row_hist = {
            "epoch": epoch,
            "train_loss": round(float(np.mean(ep_losses)), 4),
            "train_ce": round(float(np.mean(ep_ce)), 4),
            "train_rate": round(float(np.mean(ep_rate)), 4),
            "val_loss": round(mean_val_loss, 4),
            "val_frcnn_ap50_pct": round(float(np.mean(val_aps)), 3) if val_aps else None,
            "val_crf32_bpp": round(float(np.mean(val_bpps)), 5),
            "elapsed_s": round(time.perf_counter() - t0, 1),
        }
        history.append(row_hist)
        print(f"[Adapted Train] Epoch {epoch}/{args.adapted_epochs} | {row_hist}", flush=True)

        if mean_val_loss < best_val_loss:
            best_val_loss = mean_val_loss
            torch.save({"state_dict": model.state_dict(), "epoch": epoch, "val_loss": mean_val_loss}, best_ckpt_path)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    best_ckpt = torch.load(best_ckpt_path, map_location=device, weights_only=True)
    model.load_state_dict(best_ckpt["state_dict"], strict=True)
    model.eval()
    return model, best_ckpt_path, history


@torch.no_grad()
def profile_how2compress_complexity(
    model: How2CompressAdaptedModel,
    codec: HybridX265STE,
    device: torch.device,
    img_hw: Tuple[int, int] = (IMG_H, IMG_W),
    gop_len: int = EVAL_GOP_LEN,
) -> Dict[str, Any]:
    h, w = img_hw
    mb_hw = (h // 16, w // 16)
    gen = torch.Generator().manual_seed(2026)
    clip = torch.clamp(0.25 + 0.50 * torch.rand((1, gop_len, 3, h, w), generator=gen), 0.0, 1.0).to(device)
    flat = clip.view(gop_len, 3, h, w)

    def _sync() -> None:
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    for _ in range(3):
        model(flat, mb_hw)
    _sync()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    lat_ms: List[float] = []
    for _ in range(12):
        _sync()
        t0 = time.perf_counter()
        out = model(flat, mb_hw)
        _sync()
        lat_ms.append((time.perf_counter() - t0) * 1000.0 / float(gop_len))
    peak_mb = float(torch.cuda.max_memory_allocated(device)) / (1024.0 * 1024.0) if device.type == "cuda" else 0.0
    gmacs = _estimate_tensor_gmacs(model, lambda: model(flat, mb_hw), gop_len)
    params_m = sum(p.numel() for p in model.parameters()) / 1e6

    dqp_nonneg = emphasis_levels_to_dqp(out["levels"].unsqueeze(0), mode="nonneg")
    t_enc = []
    last_bpp = 0.0
    for _ in range(3):
        t0 = time.perf_counter()
        c_res = _call_evaluate_real_codec(codec, clip, 32, dqp_nonneg, family_id=0, gop_len=gop_len, bframes=0)
        t_enc.append((time.perf_counter() - t0) * 1000.0 / float(gop_len))
        last_bpp = float(c_res["total_bpp"])
    enc_ms = float(np.mean(t_enc))

    return {
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
        "neural": {
            "params_millions": round(params_m, 3),
            "gmacs_per_frame": gmacs,
            "mean_ms_per_frame": round(float(np.mean(lat_ms)), 3),
            "p95_ms_per_frame": round(float(np.percentile(lat_ms, 95)), 3),
            "fps": round(1000.0 / max(1e-6, float(np.mean(lat_ms))), 2),
            "peak_vram_mb": round(peak_mb, 2),
        },
        "codec_wall_clock_libx265_crf32": {
            "mean_encode_decode_ms_per_frame": round(enc_ms, 3),
            "encode_decode_fps": round(1000.0 / max(1e-6, enc_ms), 2),
            "crf32_total_bpp": round(last_bpp, 5),
        },
    }


def run_adapted_how2compress(args: argparse.Namespace, device: torch.device) -> Dict[str, Any]:
    """
    Mode 2: Fair 1-to-1 adapted How2Compress under T-SCOPE v3's `schema_version=3` contract.
    """
    fpn_teacher = FrozenFPNDetectorTeacher(pretrained=True, use_yolov8s=True).to(device)
    if not fpn_teacher.use_torchvision or fpn_teacher.detector is None:
        raise RuntimeError("Adapted mode requires Faster R-CNN ResNet50-FPN v2.")

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.adapted_ckpt and Path(args.adapted_ckpt).is_file():
        ckpt_path = Path(args.adapted_ckpt)
        model = How2CompressAdaptedModel(resize_factor=4).to(device)
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
        model.load_state_dict(ckpt.get("state_dict", ckpt), strict=True)
        model.eval()
        history: List[Dict[str, Any]] = []
    else:
        model, ckpt_path, history = train_adapted_how2compress(args, fpn_teacher, device)

    codec = HybridX265STE(use_real_x265_in_forward=True, preset="medium").to(device)
    hevc_eval = evaluate_predictor_on_tscope_protocol(
        predictor_variants=[
            ("how2compress_adapted_nonneg", model, "nonneg"),
            ("how2compress_adapted_bidir", model, "bidir"),
        ],
        data_root=args.data_root,
        codec=codec,
        fpn_teacher=fpn_teacher,
        device=device,
        img_hw=(args.img_h, args.img_w),
        gop_len=args.gop_len,
        bframes=args.bframes,
        family_id=0,
        bootstrap_resamples=args.bootstrap_resamples,
        run_tracking=True,
    )

    avc_eval: Optional[Dict[str, Any]] = None
    if args.eval_x264:
        avc_eval = evaluate_predictor_on_tscope_protocol(
            predictor_variants=[
                ("how2compress_adapted_nonneg_x264", model, "nonneg"),
                ("how2compress_adapted_bidir_x264", model, "bidir"),
            ],
            data_root=args.data_root,
            codec=codec,
            fpn_teacher=fpn_teacher,
            device=device,
            img_hw=(args.img_h, args.img_w),
            gop_len=args.gop_len,
            bframes=args.bframes,
            family_id=1,
            bootstrap_resamples=args.bootstrap_resamples,
            run_tracking=False,
        )

    complexity = profile_how2compress_complexity(model, codec, device, img_hw=(args.img_h, args.img_w), gop_len=args.gop_len)

    report = {
        "schema_version": SCHEMA_VERSION,
        "mode": "adapted",
        "provenance": {
            "img_h": args.img_h,
            "img_w": args.img_w,
            "gop_len": args.gop_len,
            "bframes": args.bframes,
            "crfs": list(CRFS),
            "train_split": ["MOT17-02", "MOT17-04", "MOT17-05", "MOT17-10"],
            "val_split": ["MOT17-09"],
            "test_split": ["MOT17-11", "MOT17-13"],
            "ckpt_path": str(ckpt_path),
            "ckpt_sha256": sha256_file(ckpt_path),
            "adapted_epochs": args.adapted_epochs,
            "adapted_lr": args.adapted_lr,
            "adapted_rate_weight": args.adapted_rate_weight,
            "double_softmax_fixed": True,
            "yolov8s_strictly_unseen_zeroshot": True,
            "bdbr_interpolator": CODEC_CONFIGURATION["bitrate_accounting"],
        },
        "training_history": history,
        "hevc_libx265_eval": hevc_eval,
        "avc_libx264_eval": avc_eval,
        "complexity": complexity,
    }
    out_json = out_dir / "how2compress_adapted_report.json"
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[Adapted Mode] Saved report -> {out_json}", flush=True)
    return report


def _fmt_pct(val: Optional[float]) -> str:
    if val is None or not math.isfinite(float(val)):
        return "--"
    v = float(val)
    return f"{v:+.2f}%"


def _fmt_ci(ci: Optional[Sequence[float]]) -> str:
    if not ci or len(ci) != 2:
        return ""
    return f"[{float(ci[0]):+.1f}, {float(ci[1]):+.1f}]"


def _check_anchor_parity(
    tscope_methods: Dict[str, Any],
    adapted_methods: Optional[Dict[str, Any]],
) -> Dict[str, Any]:
    if not adapted_methods or "anchor_x265" not in tscope_methods or "anchor_x265" not in adapted_methods:
        return {"checked": False, "reason": "Anchor missing in one of the reports"}
    t_anc = tscope_methods["anchor_x265"]["per_qp"]
    a_anc = adapted_methods["anchor_x265"]["per_qp"]
    max_bpp_diff = 0.0
    max_ap50_diff = 0.0
    for q in CRFS:
        qs = str(q)
        if qs in t_anc and qs in a_anc:
            max_bpp_diff = max(max_bpp_diff, abs(float(t_anc[qs]["total_bpp"]) - float(a_anc[qs]["total_bpp"])))
            max_ap50_diff = max(max_ap50_diff, abs(float(t_anc[qs]["gt_ap50_pct"]) - float(a_anc[qs]["gt_ap50_pct"])))
    passed = max_bpp_diff <= 0.002 and max_ap50_diff <= 0.5
    return {
        "checked": True,
        "passed": passed,
        "max_total_bpp_diff": round(max_bpp_diff, 6),
        "max_frcnn_ap50_diff_pp": round(max_ap50_diff, 3),
    }


def generate_comparison_report(args: argparse.Namespace) -> Dict[str, Any]:
    """
    Mode 3: Zero-drift merge of How2Compress Original, How2Compress Adapted, and verified T-SCOPE v3 JSONs.
    Writes `comparison_summary.json`, `HOW2COMPRESS_VS_TSCOPE_REPORT.md`, and `table_how2compress_comparison.tex`.
    """
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    orig_path = Path(args.orig_json) if args.orig_json else (out_dir / "how2compress_original_report.json")
    adapt_path = Path(args.adapted_json) if args.adapted_json else (out_dir / "how2compress_adapted_report.json")
    orig_data = json.loads(orig_path.read_text(encoding="utf-8")) if orig_path.is_file() else None
    adapt_data = json.loads(adapt_path.read_text(encoding="utf-8")) if adapt_path.is_file() else None

    tscope_sota_p = Path(args.tscope_sota_json)
    tscope_trk_p = Path(args.tscope_tracking_json)
    tscope_cmp_p = Path(args.tscope_complexity_json)
    tscope_sota = json.loads(tscope_sota_p.read_text(encoding="utf-8")) if tscope_sota_p.is_file() else {}
    tscope_trk = json.loads(tscope_trk_p.read_text(encoding="utf-8")) if tscope_trk_p.is_file() else {}
    tscope_cmp = json.loads(tscope_cmp_p.read_text(encoding="utf-8")) if tscope_cmp_p.is_file() else {}

    tscope_methods = (tscope_sota.get("external_sota_baselines") or {}).get("methods") or {}
    adapt_hevc = (adapt_data or {}).get("hevc_libx265_eval") or {}
    adapt_methods = adapt_hevc.get("methods") or {}
    orig_bridge = (orig_data or {}).get("diagnostic_bridge_tscope_libx265_gop32") or {}
    orig_bridge_methods = orig_bridge.get("methods") or {}

    anchor_parity = _check_anchor_parity(tscope_methods, adapt_methods or orig_bridge_methods)

    # Assemble unified Main HEVC Table rows
    unified_rows: List[Dict[str, Any]] = []
    def _push_row(label: str, paradigm: str, entry: Dict[str, Any]) -> None:
        if not entry:
            return
        unified_rows.append(
            {
                "label": label,
                "paradigm": paradigm,
                "bdbr_tot_fr50": entry.get("bdbr_tot_gt_ap50_pct"),
                "bdbr_tot_fr50_ci95": entry.get("bdbr_tot_gt_ap50_ci95"),
                "bdbr_p_fr50": entry.get("bdbr_p_gt_ap50_pct"),
                "bdbr_tot_fr95": entry.get("bdbr_tot_gt_ap50_95_pct"),
                "bdbr_p_fr95": entry.get("bdbr_p_gt_ap50_95_pct"),
                "bdbr_tot_yolo50": entry.get("bdbr_tot_yolo_gt_ap50_pct"),
                "bdbr_tot_yolo95": entry.get("bdbr_tot_yolo_gt_ap50_95_pct"),
            }
        )

    _push_row("Direct libx265 Anchor", "Standard HEVC 4:2:0", tscope_methods.get("anchor_x265") or adapt_methods.get("anchor_x265"))
    _push_row("Official SCOPE (arXiv 2026)", "Image Pre-Editor", tscope_methods.get("official_miccunifi_scope"))
    _push_row("Detector-ROI addroi (Oracle)", "Codec QG Only", tscope_methods.get("detector_roi_codec_addroi"))
    _push_row("How2Compress-Orig (Bridge Bidir)", "ACM MM '25 (Original->GOP32)", orig_bridge_methods.get("how2compress_orig_bridge_bidir"))
    _push_row("How2Compress-Orig (Bridge NonNeg)", "ACM MM '25 (Original->GOP32)", orig_bridge_methods.get("how2compress_orig_bridge_nonneg"))
    _push_row("How2Compress-Adapted (Bidir)", "ACM MM '25 (Disjoint Bidir)", adapt_methods.get("how2compress_adapted_bidir"))
    _push_row("How2Compress-Adapted (NonNeg)", "ACM MM '25 (Disjoint NonNeg)", adapt_methods.get("how2compress_adapted_nonneg"))
    _push_row("T-SCOPE IWA-Bypass (Ours)", "Keyframe + P-Bypass", tscope_methods.get("tscope_iwa_gop_qp_reuse"))
    _push_row("T-SCOPE Full (Ours)", "MC + GRU + QG P-Carry", tscope_methods.get("tscope_full"))

    # Tracking rows
    tscope_trk_methods = tscope_trk.get("mot17_tracking_metrics") or {}
    adapt_trk = adapt_hevc.get("tracking") or {}
    orig_trk = orig_bridge.get("tracking") or {}
    tracking_rows: List[Dict[str, Any]] = []
    for lbl, src in [
        ("Direct libx265 Anchor", tscope_trk_methods.get("anchor_x265") or adapt_trk.get("anchor_x265")),
        ("How2Compress-Orig (Bridge Bidir)", orig_trk.get("how2compress_orig_bridge_bidir")),
        ("How2Compress-Adapted (Bidir)", adapt_trk.get("how2compress_adapted_bidir")),
        ("How2Compress-Adapted (NonNeg)", adapt_trk.get("how2compress_adapted_nonneg")),
        ("T-SCOPE IWA-Bypass (Ours)", tscope_trk_methods.get("tscope_iwa_gop_qp_reuse")),
        ("T-SCOPE Full (Ours)", tscope_trk_methods.get("tscope_full")),
    ]:
        if src:
            q27 = (src.get("per_qp") or {}).get("27", {})
            tracking_rows.append(
                {
                    "label": lbl,
                    "crf27_mota": q27.get("mota_pct"),
                    "crf27_hota": q27.get("hota_pct"),
                    "crf27_idsw": q27.get("idsw"),
                    "bdbr_mota": src.get("bdbr_tot_mota_pct"),
                    "bdbr_idf1": src.get("bdbr_tot_idf1_pct"),
                    "bdbr_hota": src.get("bdbr_tot_hota_pct"),
                }
            )

    summary = {
        "schema_version": SCHEMA_VERSION,
        "anchor_parity_check": anchor_parity,
        "unified_hevc_gop32_table": unified_rows,
        "tracking_table": tracking_rows,
        "original_single_frame_protocol": (orig_data or {}).get("original_single_frame_protocol"),
        "adapted_per_sequence": adapt_hevc.get("per_sequence"),
        "adapted_avc_libx264": (adapt_data or {}).get("avc_libx264_eval"),
        "adapted_complexity": (adapt_data or {}).get("complexity"),
        "tscope_complexity": (tscope_cmp.get("complexity_runtime_table") or {}).get("neural_pre_editors"),
    }
    (out_dir / "comparison_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Generate Markdown report
    md_lines = [
        "# How2Compress (ACM MM '25) vs. T-SCOPE v3 — Báo cáo So sánh Định lượng",
        "",
        f"- **Anchor Parity Check (`anchor_x265`):** `{anchor_parity}`",
        "",
        "## 1. Bảng Chính: Tương thích chuẩn `libx265` GOP=32 trên Held-Out MOT17 (1.632 khung hình, 640×384)",
        "",
        "| Method | Paradigm | Tot BDBR FR50 (95% CI) | P-Frame BDBR FR50 | Tot BDBR FR50:95 | Tot BDBR YOLOv8s AP@50 (ZS) | Tot BDBR YOLOv8s AP@50:95 |",
        "| :--- | :--- | :--- | :--- | :--- | :--- | :--- |",
    ]
    for r in unified_rows:
        ci_s = f" `{_fmt_ci(r['bdbr_tot_fr50_ci95'])}`" if r.get("bdbr_tot_fr50_ci95") else ""
        md_lines.append(
            f"| **{r['label']}** | {r['paradigm']} | {_fmt_pct(r['bdbr_tot_fr50'])}{ci_s} | {_fmt_pct(r['bdbr_p_fr50'])} | "
            f"{_fmt_pct(r['bdbr_tot_fr95'])} | {_fmt_pct(r['bdbr_tot_yolo50'])} | {_fmt_pct(r['bdbr_tot_yolo95'])} |"
        )

    if orig_data and orig_data.get("original_single_frame_protocol"):
        md_lines.extend([
            "",
            "## 2. Kết quả How2Compress Nguyên bản (1-frame H.264, 70/30 per-sequence split)",
            f"- **Encoder backend:** `{(orig_data.get('provenance') or {}).get('encoder_probe', {}).get('backend', 'unknown')}`",
            "",
            "| Sequence | How2Compress bpp | Uniform QP=30 bpp | ΔRate vs QP=30 | FRCNN AP@50 | YOLOv8s AP@50 |",
            "| :--- | :--- | :--- | :--- | :--- | :--- |",
        ])
        for sq, sd in orig_data["original_single_frame_protocol"].items():
            ho = sd["how2compress_original"]
            uq30 = sd["uniform_h264_anchor"]["30"]
            md_lines.append(
                f"| `{sq}` | {ho['total_bpp']:.5f} | {uq30['total_bpp']:.5f} | {ho['rate_saving_vs_qp30_pct']:+.2f}% | "
                f"{ho['frcnn_ap50_pct']:.2f} | {ho['yolo_ap50_pct']:.2f} |"
            )

    if tracking_rows:
        md_lines.extend([
            "",
            "## 3. Multi-Object Tracking (`ByteTrack` trên MOT17 GOP=32)",
            "",
            "| Method | CRF27 MOTA | CRF27 HOTA | CRF27 IDSW | Tot BDBR MOTA | Tot BDBR IDF1 | Tot BDBR HOTA |",
            "| :--- | :--- | :--- | :--- | :--- | :--- | :--- |",
        ])
        for tr in tracking_rows:
            md_lines.append(
                f"| **{tr['label']}** | {tr['crf27_mota']}% | {tr['crf27_hota']}% | {tr['crf27_idsw']} | "
                f"{_fmt_pct(tr['bdbr_mota'])} | {_fmt_pct(tr['bdbr_idf1'])} | {_fmt_pct(tr['bdbr_hota'])} |"
            )

    md_lines.extend([
        "",
        "## 4. Khác biệt Kỹ thuật giữa How2Compress Nguyên bản vs. Adapted vs. T-SCOPE",
        "1. **Double-Softmax Cross-Entropy (upstream bug):** `src/model/hgmodel.py` gọi `F.softmax` ở `forward()` rồi truyền xác suất vào `F.cross_entropy`. Bản `Original` giữ nguyên lỗi này; bản `Adapted` sửa sang raw logits.",
        "2. **Chống rò rỉ dữ liệu & Teacher:** Bản `Original` tách 70/30 ngay trong `MOT17-11/13` và dùng `YOLOv8` làm teacher; bản `Adapted` tách chặt `02/04/05/10` train / `09` val / `11/13` test và chỉ dùng Faster R-CNN v2 để `YOLOv8s` giữ chuẩn zero-shot.",
        "3. **Không gian thao tác:** `How2Compress` chỉ chỉnh `ΔQP` từng frame (không bù chuyển động `6-DOF Cauchy-IRLS`, không làm mịn nền `EMA`, không `Smoothstep STE`), nên trên 31 P-frame không triệt tiêu được nhiễu cảm biến nền như `T-SCOPE`.",
    ])
    (out_dir / "HOW2COMPRESS_VS_TSCOPE_REPORT.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    # Generate IEEEtran LaTeX table + BibTeX
    tex_lines = [
        "% Auto-generated by scripts/eval_how2compress_comparison.py",
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Direct Comparison Against How2Compress (Wu \textit{et al.}, ACM MM 2025) on Held-Out \texttt{MOT17} ($640\times 384$, \texttt{yuv420p}, $\mathrm{GOP}=32$, $\mathrm{CRF}\in\{27,32,37,42\}$).}",
        r"\label{tab:how2compress_comparison}",
        r"\resizebox{\textwidth}{!}{%",
        r"\footnotesize",
        r"\begin{tabular}{llccccc}",
        r"\toprule",
        r"\textbf{Method} & \textbf{Paradigm} & \textbf{Tot BDBR FR50} & \textbf{P-BDBR FR50} & \textbf{Tot BDBR FR50:95} & \textbf{YOLO AP@50 (ZS)} & \textbf{YOLO AP@50:95 (ZS)} \\",
        r"\midrule",
    ]
    for r in unified_rows:
        lbl_tex = r["label"].replace("_", r"\_")
        par_tex = r["paradigm"].replace("_", r"\_")
        tex_lines.append(
            f"{lbl_tex} & {par_tex} & {_fmt_pct(r['bdbr_tot_fr50'])} & {_fmt_pct(r['bdbr_p_fr50'])} & "
            f"{_fmt_pct(r['bdbr_tot_fr95'])} & {_fmt_pct(r['bdbr_tot_yolo50'])} & {_fmt_pct(r['bdbr_tot_yolo95'])} \\\\"
        )
    tex_lines.extend([
        r"\bottomrule",
        r"\end{tabular}%",
        r"}",
        r"\end{table*}",
        "",
        "% BibTeX entry for How2Compress (ACM MM 2025):",
        "% @inproceedings{wu2025how2compress,",
        "%   author    = {Wu, Yuheng and Nguyen, Thanh-Tung and Liebe, Lucas and Tau, Nhat-Quang and Campos, Pablo Espinosa and Cheng, Jinghan and Lee, Dongman},",
        "%   title     = {How2Compress: Scalable and Efficient Edge Video Analytics via Adaptive Granular Video Compression},",
        "%   booktitle = {Proc. 33rd ACM Int. Conf. Multimedia (MM '25)},",
        "%   pages     = {12006--12015},",
        "%   year      = {2025},",
        "%   doi       = {10.1145/3746027.3754922}",
        "% }",
    ])
    (out_dir / "table_how2compress_comparison.tex").write_text("\n".join(tex_lines) + "\n", encoding="utf-8")
    print(f"[Compare Mode] Generated comparison_summary.json, HOW2COMPRESS_VS_TSCOPE_REPORT.md, table_how2compress_comparison.tex in {out_dir}", flush=True)
    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Benchmark How2Compress (Original & Adapted) vs. T-SCOPE v3")
    parser.add_argument("--mode", type=str, required=True, choices=["original", "adapted", "compare", "all"])
    parser.add_argument("--data_root", type=str, default="", help="MOT17 root directory (auto-detects Kaggle/Colab mount if omitted)")
    parser.add_argument("--h2c_repo_dir", type=str, default="/tmp/how2compress", help="Clone path for wyhallenwu/how2compress")
    parser.add_argument("--no_clone", action="store_true", default=False, help="Skip git clone of wyhallenwu/how2compress")
    parser.add_argument("--output_dir", type=str, default="./outputs_how2compress_vs_tscope")

    parser.add_argument("--img_h", type=int, default=IMG_H)
    parser.add_argument("--img_w", type=int, default=IMG_W)
    parser.add_argument("--gop_len", type=int, default=EVAL_GOP_LEN)
    parser.add_argument("--bframes", type=int, default=0)
    parser.add_argument("--bootstrap_resamples", type=int, default=10000)

    # Original mode params
    parser.add_argument("--orig_sequences", type=str, default="MOT17-11,MOT17-13")
    parser.add_argument("--orig_epochs", type=int, default=2)
    parser.add_argument("--orig_batch_size", type=int, default=8)
    parser.add_argument("--orig_lr", type=float, default=1e-3)
    parser.add_argument("--orig_max_frames", type=int, default=0, help="Optional cap per sequence for quick dry-run (0 = full)")

    # Adapted mode params
    parser.add_argument("--adapted_epochs", type=int, default=8)
    parser.add_argument("--adapted_lr", type=float, default=5e-4)
    parser.add_argument("--adapted_rate_weight", type=float, default=0.15)
    parser.add_argument("--adapted_max_clips_per_epoch", type=int, default=120)
    parser.add_argument("--adapted_ckpt", type=str, default="", help="Optional pretrained adapted checkpoint to skip training")
    parser.add_argument("--eval_x264", action="store_true", default=False, help="Also evaluate Adapted model on libx264 (AVC)")

    # Compare mode params
    parser.add_argument("--orig_json", type=str, default="")
    parser.add_argument("--adapted_json", type=str, default="")
    parser.add_argument("--tscope_sota_json", type=str, default=str(ROOT_DIR / "outputs_kaggle_pool" / "pulled_sota_00_kaggle" / "sota_and_tracking_report.json"))
    parser.add_argument("--tscope_tracking_json", type=str, default=str(ROOT_DIR / "outputs_kaggle_pool" / "pulled_sota_01_tracking" / "sota_and_tracking_report.json"))
    parser.add_argument("--tscope_complexity_json", type=str, default=str(ROOT_DIR / "outputs_kaggle_pool" / "preview_sota_03_complexity" / "sota_and_tracking_report.json"))
    return parser


def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()

    if args.mode in ("original", "adapted", "all"):
        data_root = (args.data_root or "").strip()
        if data_root.lower() in ("", "auto", "none"):
            mounted = _safe_find_mounted_dataset("mot17")
            data_root = str(mounted) if mounted is not None else str(ROOT_DIR / "data" / "MOT17_sample")
        args.data_root = data_root

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if args.mode in ("original", "all"):
        run_original_how2compress(args, device)
    if args.mode in ("adapted", "all"):
        run_adapted_how2compress(args, device)
    if args.mode in ("compare", "all"):
        generate_comparison_report(args)


if __name__ == "__main__":
    main()
