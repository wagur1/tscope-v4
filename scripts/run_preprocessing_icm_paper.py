#!/usr/bin/env python3
"""
Paper-Exact End-to-End Training & Evaluation Pipeline for PreprocessingICM
(Lu et al., IEEE TCSVT Dec. 2024; upstream `XingtongGe/PreprocessingICM`)
under the exact `tscope-v4` multi-domain evaluation contract.

Strict Paper-Fidelity Guarantees (Lu et al., IEEE TCSVT Vol. 34, No. 12, Dec. 2024):
  1. Architecture (`models/preprocessing_icm_paper.py`):
     - Exact upstream dual-branch `Preprocessor` (`1x1` branch + 4-stage U-Net `[32,64,128,256,512]`)
       with all 8 `Scaling_Net` QAL modules (`9,461,537` params total; `9,422,235` core NPP without QAL).
     - Strictly frame-by-frame spatial pre-processing (`ctu_qp_offsets=None`, zero temporal modules).
  2. Stage 1 — Learned Neural Codec Proxy Training (`--mode stage1` / `train` / `both`):
     - Trains Minnen et al. (NeurIPS 2018) `ImageCompressor(192, 192)` with variable-QP gain modulation
       on real target codec (`libx265` / `libx264` `yuv420p`, or `bpg` if installed) via Paper Eq. (2):
         `L_p = R_p + lambda_p(q) * MSE(Y_raw, X_real) + alpha_rate_cal * SmoothL1(R_p, R_real)`.
  3. Stage 2 — Hybrid Real-Codec / Learned-Proxy STE + Exact Faster R-CNN Task Loss (`--mode stage2` / `train` / `both`):
     - Optional Stage 2a fixed-QP (`QP=34`, QAL identity-locked) NPP warmup -> Stage 2b variable-QP
       (`QP in [25..44]`, all 8 QAL active), matching Lu et al.'s Stage 2 -> Stage 3 protocol.
     - Forward: real target codec (`libx265` 75% / `libx264` 25%, `yuv420p`, silenced `set_mempolicy` stderr).
     - Backward: learned `ImageCompressor(192, 192)` neural proxy STE (ZERO analytical DCT shortcut!).
     - Alternating proxy adaptation every `--proxy_update_every` steps on detached `(X_bar, X_real, R_real, qp)`.
     - Downstream Task Loss: Exact supervised Faster R-CNN R50-FPN v2 RPN + RoI loss
       (`loss_objectness + loss_rpn_box_reg + loss_classifier + loss_box_reg`) with 100%-frozen weights
       and BN/Dropout locked in `.eval()` (single teacher only: `use_yolov8s=False` strictly enforced;
       DAVIS frames receive clean pseudo-targets from the SAME frozen Faster R-CNN v2).
     - Exact Eq. (1) objective: `L = 1.0 * R_ste + lambda(q) * D_m(X_hat_ste, GT) + 0.5 * MSE(X_bar, X)`.
     - Optimizer: `Adam(lr=1e-4, weight_decay=1e-4)`, 500-step warmup (`ratio=1/3`), step decay (`x0.1`).
  4. Evaluation (`--mode eval` / `both`):
     - Exact `tscope-v4` contract: `640x384`, `yuv420p`, `GOP=32`, `CRF in {27, 32, 37, 42}`,
       monotonic `PCHIP BD-BR` + 10k paired clip-block bootstrap 95% CIs across
       `MOT17` (51c), `MOT20` (30c), `VisDrone` (40c), `KITTI-val` (20c), `KITTI-MOTS` (90c),
       `DAVIS` (49c), `UA-DETRAC` (40c), zero-shot `YOLOv8s`, `ByteTrack HOTA`, anchor parity check
       vs `outputs_v4_multidomain/eval_reports/`, complexity profiling, and incremental `--resume`.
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
from models.preprocessing_icm_paper import (
    FrozenFasterRCNNTaskLoss,
    HybridNeuralProxySTE,
    ImageCompressor,
    NeuralCodecProxyLoss,
    PreprocessingICMPaper,
    PreprocessingICMPaperLoss,
    QuietRealCodec,
    TRAIN_QP_GRID,
    has_bpg_tools,
    load_neural_proxy_checkpoint,
    load_preprocessing_icm_paper_checkpoint,
    qp_to_loss_lambda,
)
from scripts.eval_instance_segmentation import InstanceSegEvaluator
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
from scripts.run_preprocessing_icm_v4 import (
    DEFAULT_DATASET_MAX_CLIPS,
    DEFAULT_EVAL_DATASETS,
    check_anchor_parity,
    resolve_all_dataset_roots,
)
from vcm_datasets.multi_domain_dataset import BalancedMultiDomainVideoDataset, DEFAULT_DOMAIN_WEIGHTS
from vcm_datasets.vcm_video_datasets import RealVCMVideoDataset
from video_codecs.hybrid_x265_ste import has_ffmpeg_encoder


def _atomic_write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    tmp.replace(path)


def _update_ema(ema_model: nn.Module, model: nn.Module, decay: float) -> None:
    with torch.no_grad():
        for ema_p, src_p in zip(ema_model.parameters(), model.parameters()):
            ema_p.data.mul_(decay).add_(src_p.data, alpha=1.0 - decay)
        for ema_b, src_b in zip(ema_model.buffers(), model.buffers()):
            ema_b.data.copy_(src_b.data)


def _clip_grad_value_and_norm(params: Sequence[nn.Parameter], max_norm: float) -> float:
    grad_params = [p for p in params if p.grad is not None]
    if not grad_params:
        return 0.0
    total_norm = torch.nn.utils.clip_grad_norm_(grad_params, max_norm=float(max_norm))
    return float(total_norm.item())


class SyntheticLabeledVideoDataset(Dataset):
    """
    Deterministic synthetic moving-object dataset with exact `gt_boxes` and `gt_classes`
    for offline smoke & unit tests of Stage 1 proxy + Stage 2 Faster R-CNN RPN/RoI loss.
    """

    MAX_BOXES: int = 8

    def __init__(
        self,
        clip_len: int = 2,
        img_hw: Tuple[int, int] = (64, 96),
        num_clips: int = 8,
        seed: int = 1234,
    ) -> None:
        super().__init__()
        self.clip_len = int(clip_len)
        self.img_h, self.img_w = int(img_hw[0]), int(img_hw[1])
        self.num_clips = int(num_clips)
        self.seed = int(seed)

    def __len__(self) -> int:
        return self.num_clips

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        g = torch.Generator()
        g.manual_seed(self.seed + int(idx) * 37)
        t, h, w = self.clip_len, self.img_h, self.img_w

        bg = 0.25 + 0.25 * torch.rand((1, 3, h, w), generator=g)
        noise = 0.02 * torch.randn((t, 3, h, w), generator=g)
        video = torch.clamp(bg + noise, 0.0, 1.0)
        m_attn = torch.zeros((t, 1, h, w), dtype=torch.float32)
        m_det = torch.zeros((t, 1, h, w), dtype=torch.float32)
        gt_boxes = torch.full((t, self.MAX_BOXES, 4), -1.0, dtype=torch.float32)
        gt_classes = torch.full((t, self.MAX_BOXES), -1, dtype=torch.long)

        bh, bw = max(14, h // 3), max(14, w // 4)
        sy = int(torch.randint(4, max(5, h - bh - 4), (1,), generator=g).item())
        sx = int(torch.randint(4, max(5, w - bw - 4), (1,), generator=g).item())
        vy = int(torch.randint(-2, 3, (1,), generator=g).item())
        vx = int(torch.randint(1, 4, (1,), generator=g).item())
        tex = 0.65 + 0.30 * torch.rand((3, bh, bw), generator=g)

        for step in range(t):
            y0 = max(2, min(h - bh - 2, sy + step * vy))
            x0 = max(2, min(w - bw - 2, sx + step * vx))
            y1, x1 = y0 + bh, x0 + bw
            video[step, :, y0:y1, x0:x1] = tex
            m_attn[step, 0, y0:y1, x0:x1] = 1.0
            m_det[step, 0, max(0, y0 - 8) : min(h, y1 + 8), max(0, x0 - 8) : min(w, x1 + 8)] = 1.0
            gt_boxes[step, 0] = torch.tensor([float(x0), float(y0), float(x1), float(y1)], dtype=torch.float32)
            gt_classes[step, 0] = 1

        return {
            "video": video,
            "m_attn": m_attn,
            "m_det": m_det,
            "gt_boxes": gt_boxes,
            "gt_classes": gt_classes,
            "clip_id": torch.tensor(idx, dtype=torch.long),
            "domain_name": "synthetic",
        }


def build_multidomain_train_and_val(
    args: argparse.Namespace,
    roots: Dict[str, str],
) -> Tuple[BalancedMultiDomainVideoDataset, Dict[str, Dataset]]:
    """Constructs the exact `tscope-v4` 4-domain balanced training mixture & sequence-disjoint val splits."""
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
            print("[TrainData] Using synthetic labeled video fallback (--allow_synthetic_smoke).", flush=True)
            domain_ds["synthetic"] = SyntheticLabeledVideoDataset(
                clip_len=int(args.clip_len),
                img_hw=hw,
                num_clips=max(2, int(args.clips_per_epoch)),
                seed=int(args.seed),
            )
            val_ds["synthetic"] = SyntheticLabeledVideoDataset(
                clip_len=int(args.clip_len),
                img_hw=hw,
                num_clips=max(1, min(4, int(args.max_val_clips_per_domain))),
                seed=int(args.seed) + 999,
            )
        else:
            raise RuntimeError(
                "No real training domains resolved; verify dataset paths or pass --allow_synthetic_smoke."
            )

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


def _build_mmdet_step_scheduler(
    optimizer: torch.optim.Optimizer,
    total_steps: int,
    warmup_steps: int = 500,
    warmup_ratio: float = 1.0 / 3.0,
    decay_milestones: Tuple[float, ...] = (0.70, 0.90),
    gamma: float = 0.1,
) -> torch.optim.lr_scheduler.LambdaLR:
    """
    Upstream MMDetection constant/linear warmup + step decay (`x0.1`) schedule
    matching `mmdetection_variable/configs/fcos/fcos_x101_64x4d_fpn_gn-head_mstrain_640-800_2x_coco.py`.
    """
    eff_warmup = min(int(warmup_steps), max(1, total_steps // 10))
    ms_steps = [int(round(m * total_steps)) for m in decay_milestones]

    def _lr_lambda(step_i: int) -> float:
        if step_i < eff_warmup:
            return float(warmup_ratio) + (1.0 - float(warmup_ratio)) * (float(step_i + 1) / float(eff_warmup))
        mult = 1.0
        for ms in ms_steps:
            if step_i >= ms:
                mult *= float(gamma)
        return mult

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_lambda)


def _resolve_amp_settings(args: argparse.Namespace, device: torch.device) -> Tuple[bool, torch.dtype, bool]:
    use_bf16 = bool(
        device.type == "cuda"
        and torch.cuda.get_device_capability(device)[0] >= 8
        and torch.cuda.is_bf16_supported()
        and not args.disable_bf16
    )
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    use_amp = bool(device.type == "cuda" and not args.disable_amp)
    use_scaler = bool(use_amp and not use_bf16)
    return use_amp, amp_dtype, use_scaler


def _sample_batch_codec_family(rng: np.random.Generator, batch_size: int, codec_mode: str, device: torch.device) -> torch.Tensor:
    if codec_mode == "bpg":
        return torch.full((batch_size,), 4, device=device, dtype=torch.long)
    # Exact 75% libx265 (HEVC) + 25% libx264 (AVC) mixture matching tscope-v4
    fam_arr = [0 if float(rng.random()) < 0.75 else 1 for _ in range(batch_size)]
    return torch.tensor(fam_arr, device=device, dtype=torch.long)


# =============================================================================
# STAGE 1: Learned Neural Codec Proxy (`ImageCompressor`) Training (Paper Eq. 2)
# =============================================================================


def train_stage1_proxy(
    args: argparse.Namespace,
    roots: Dict[str, str],
) -> Dict[str, Any]:
    """
    Stage 1 (Lu et al., IEEE TCSVT 2024, Eq. 2):
    Trains the learned Minnen et al. `ImageCompressor(192, 192)` neural codec proxy
    to mimic the real target codec's reconstructions and bitrates across variable QPs `[25..44]`.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    start_wall = time.perf_counter()

    torch.manual_seed(int(args.seed))
    np.random.seed(int(args.seed))

    if args.train_codec_mode == "bpg" and not has_bpg_tools():
        raise RuntimeError("--train_codec_mode bpg requested but bpgenc/bpgdec not found in PATH.")

    train_ds_base, val_ds_map = build_multidomain_train_and_val(args, roots)
    # Stage 1 can optionally use a distinct clips-per-epoch count
    stage1_clips = int(args.stage1_clips_per_epoch) if int(args.stage1_clips_per_epoch) > 0 else int(args.clips_per_epoch)
    train_ds = BalancedMultiDomainVideoDataset(
        domain_datasets=train_ds_base.domain_datasets,
        domain_weights=train_ds_base.domain_probs,
        clips_per_epoch=stage1_clips,
        seed=int(args.seed) + 17,
    )

    proxy = ImageCompressor(
        out_channel_N=int(args.proxy_n),
        out_channel_M=int(args.proxy_m),
        variable_qp=True,
        use_grad_checkpoint=bool(args.grad_checkpoint),
    ).to(device)
    print(f"[Stage1] Learned Neural Codec Proxy ImageCompressor({args.proxy_n},{args.proxy_m}): {proxy.count_parameters()}", flush=True)

    real_codec = QuietRealCodec(
        preset=args.x265_preset,
        single_thread_ste=True,
    ).to(device)
    hybrid_ste = HybridNeuralProxySTE(
        proxy=proxy,
        real_codec=real_codec,
        train_codec_mode=args.train_codec_mode,
        proxy_chunk_size=int(args.proxy_chunk_size),
    ).to(device)
    proxy_criterion = NeuralCodecProxyLoss(
        base_lambda_q37=float(args.proxy_base_lambda),
        alpha_rate_cal=float(args.proxy_rate_cal),
    ).to(device)

    optimizer = torch.optim.Adam(proxy.parameters(), lr=float(args.proxy_lr))
    steps_per_epoch = max(1, math.ceil(len(train_ds) / max(1, int(args.stage1_batch_size))))
    total_steps = max(1, int(args.stage1_epochs) * steps_per_epoch)
    scheduler = _build_mmdet_step_scheduler(
        optimizer,
        total_steps=total_steps,
        warmup_steps=min(200, max(10, total_steps // 10)),
        warmup_ratio=1.0 / 3.0,
        decay_milestones=(0.75,),
        gamma=0.1,
    )

    use_amp, amp_dtype, use_scaler = _resolve_amp_settings(args, device)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    start_epoch = 1
    global_step = 0
    best_val = float("inf")
    history: List[Dict[str, Any]] = []

    latest_p = out_dir / "proxy_stage1_latest.pt"
    best_p = out_dir / "proxy_stage1_best.pt"
    if args.resume and latest_p.is_file():
        ckpt = torch.load(latest_p, map_location=device, weights_only=False)
        proxy.load_state_dict(ckpt["state_dict"], strict=True)
        if "optimizer_state_dict" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        if "scheduler_state_dict" in ckpt:
            scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        start_epoch = int(ckpt.get("epoch", 0)) + 1
        global_step = int(ckpt.get("global_step", 0))
        best_val = float(ckpt.get("best_val", best_val))
        history = list(ckpt.get("history", []))
        print(f"[Stage1 Resume] Loaded {latest_p} at epoch={start_epoch - 1}, best_val={best_val:.5f}", flush=True)

    has_real_tools = (has_bpg_tools() if args.train_codec_mode == "bpg" else (shutil.which("ffmpeg") is not None and shutil.which("ffprobe") is not None))
    use_real_codec = bool(has_real_tools and not args.disable_real_codec_in_train)
    if not use_real_codec:
        print("[Stage1] WARNING: Real codec unavailable or disabled; training proxy on self-reconstruction fallback.", flush=True)

    @torch.no_grad()
    def _eval_proxy_val() -> Dict[str, float]:
        if not val_ds_map:
            return {}
        proxy.eval()
        losses, psnrs, rate_maes, bpp_ps, bpp_rs = [], [], [], [], []
        for _, d_ds in val_ds_map.items():
            d_loader = DataLoader(d_ds, batch_size=max(1, int(args.val_batch_size)), shuffle=False)
            for vb in d_loader:
                v_vid = vb["video"].to(device)
                vn = v_vid.shape[0]
                v_fam = torch.full((vn,), 4 if args.train_codec_mode == "bpg" else 0, device=device, dtype=torch.long)
                for q_eval in (27, 37):
                    q_t = torch.full((vn,), float(q_eval), device=device, dtype=torch.float32)
                    if use_real_codec:
                        x_real, bpp_real, _ = hybrid_ste.encode_real_batch(v_vid, q_t, v_fam)
                    else:
                        x_real = v_vid
                        bpp_real = None
                    p_out = hybrid_ste(
                        v_vid,
                        qp=q_t,
                        family_id=v_fam,
                        use_real_codec=False,
                        add_quant_noise=False,
                    )
                    ls = proxy_criterion(
                        y_raw_recon=p_out["video_proxy_raw"],
                        x_real_target=x_real,
                        bpp_proxy=p_out["bpp_proxy"],
                        bpp_real=bpp_real,
                        qp=q_t,
                    )
                    losses.append(float(ls["loss_total"].item()))
                    psnrs.append(float(ls["psnr_vs_real"].item()))
                    rate_maes.append(float(ls["rate_mae"].item()))
                    bpp_ps.append(float(ls["bpp_proxy"].item()))
                    if bpp_real is not None:
                        bpp_rs.append(float(bpp_real.mean().item()))
        return {
            "val_loss": round(float(np.mean(losses)), 5) if losses else float("nan"),
            "val_psnr_vs_real": round(float(np.mean(psnrs)), 3) if psnrs else float("nan"),
            "val_rate_mae": round(float(np.mean(rate_maes)), 5) if rate_maes else float("nan"),
            "val_bpp_proxy": round(float(np.mean(bpp_ps)), 5) if bpp_ps else float("nan"),
            "val_bpp_real": round(float(np.mean(bpp_rs)), 5) if bpp_rs else float("nan"),
        }

    rng = np.random.default_rng(int(args.seed) + 303)
    qp_choices = list(TRAIN_QP_GRID)

    for epoch in range(start_epoch, int(args.stage1_epochs) + 1):
        train_ds.set_epoch(epoch)
        loader = DataLoader(
            train_ds,
            batch_size=int(args.stage1_batch_size),
            shuffle=False,
            num_workers=int(args.num_workers),
            pin_memory=(device.type == "cuda"),
        )
        proxy.train()
        hybrid_ste.set_proxy_trainable(True)
        t0 = time.perf_counter()
        ep_losses, ep_psnrs, ep_bpp_p, ep_bpp_r, ep_rmae = [], [], [], [], []

        for step_idx, batch in enumerate(loader):
            video = batch["video"].to(device, non_blocking=True)
            b = video.shape[0]
            q_val = int(qp_choices[int(rng.integers(0, len(qp_choices)))])
            qp_t = torch.full((b,), float(q_val), device=device, dtype=torch.float32)
            fam_t = _sample_batch_codec_family(rng, b, args.train_codec_mode, device)

            if use_real_codec:
                x_real, bpp_real, _ = hybrid_ste.encode_real_batch(video, qp_t, fam_t)
            else:
                x_real = video
                bpp_real = None

            optimizer.zero_grad(set_to_none=True)
            ctx = (
                torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp)
                if device.type == "cuda"
                else torch.amp.autocast("cpu", dtype=torch.bfloat16, enabled=False)
            )
            with ctx:
                p_out = hybrid_ste(
                    video,
                    qp=qp_t,
                    family_id=fam_t,
                    use_real_codec=False,
                    add_quant_noise=True,
                )
                ls = proxy_criterion(
                    y_raw_recon=p_out["video_proxy_raw"],
                    x_real_target=x_real,
                    bpp_proxy=p_out["bpp_proxy"],
                    bpp_real=bpp_real,
                    qp=qp_t,
                )

            loss_total = ls["loss_total"]
            if not bool(torch.isfinite(loss_total).item()):
                continue

            if scaler.is_enabled():
                prev_s = scaler.get_scale()
                scaler.scale(loss_total).backward()
                scaler.unscale_(optimizer)
                _clip_grad_value_and_norm(list(proxy.parameters()), max_norm=5.0)
                scaler.step(optimizer)
                scaler.update()
                step_taken = scaler.get_scale() >= prev_s
            else:
                loss_total.backward()
                _clip_grad_value_and_norm(list(proxy.parameters()), max_norm=5.0)
                optimizer.step()
                step_taken = True

            if step_taken:
                scheduler.step()
            global_step += 1

            ep_losses.append(float(loss_total.item()))
            ep_psnrs.append(float(ls["psnr_vs_real"].item()))
            ep_bpp_p.append(float(ls["bpp_proxy"].item()))
            ep_rmae.append(float(ls["rate_mae"].item()))
            if bpp_real is not None:
                ep_bpp_r.append(float(bpp_real.mean().item()))

            if (step_idx + 1) % max(1, int(args.log_every)) == 0:
                print(
                    f"[Stage1 Ep {epoch}/{args.stage1_epochs} Step {step_idx + 1}/{len(loader)}] "
                    f"loss={np.mean(ep_losses[-args.log_every:]):.4f} "
                    f"psnr_vs_real={np.mean(ep_psnrs[-args.log_every:]):.2f}dB "
                    f"bpp_p={np.mean(ep_bpp_p[-args.log_every:]):.4f} "
                    f"bpp_r={np.mean(ep_bpp_r[-args.log_every:]) if ep_bpp_r else float('nan'):.4f} "
                    f"rmae={np.mean(ep_rmae[-args.log_every:]):.4f} "
                    f"lr={optimizer.param_groups[0]['lr']:.2e}",
                    flush=True,
                )

        elapsed_s = time.perf_counter() - t0
        val_stats = _eval_proxy_val() if (epoch % max(1, int(args.val_every)) == 0 or epoch == int(args.stage1_epochs)) else {}
        mean_tr = float(np.mean(ep_losses)) if ep_losses else float("nan")
        cmp_val = val_stats.get("val_loss", mean_tr)
        is_best = bool(math.isfinite(cmp_val) and cmp_val < best_val)
        if is_best:
            best_val = cmp_val

        rec = {
            "epoch": epoch,
            "global_step": global_step,
            "train_loss": round(mean_tr, 5),
            "train_psnr_vs_real": round(float(np.mean(ep_psnrs)), 3) if ep_psnrs else None,
            "train_bpp_proxy": round(float(np.mean(ep_bpp_p)), 5) if ep_bpp_p else None,
            "train_bpp_real": round(float(np.mean(ep_bpp_r)), 5) if ep_bpp_r else None,
            "train_rate_mae": round(float(np.mean(ep_rmae)), 5) if ep_rmae else None,
            "val": val_stats,
            "elapsed_sec": round(elapsed_s, 1),
            "is_best": is_best,
        }
        history.append(rec)
        print(
            f"[Stage1 Ep {epoch}/{args.stage1_epochs}] train={rec['train_loss']} | "
            f"psnr_vs_real={rec['train_psnr_vs_real']}dB | rmae={rec['train_rate_mae']} | "
            f"val={val_stats} | time={elapsed_s:.1f}s",
            flush=True,
        )

        ckpt_payload = {
            "schema_version": SCHEMA_VERSION,
            "stage": "stage1_neural_proxy",
            "arch": "minnen2018_image_compressor_variable_qp",
            "out_channel_N": int(args.proxy_n),
            "out_channel_M": int(args.proxy_m),
            "variable_qp": True,
            "train_codec_mode": args.train_codec_mode,
            "epoch": epoch,
            "global_step": global_step,
            "best_val": best_val,
            "state_dict": proxy.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "history": history,
        }
        torch.save(ckpt_payload, latest_p)
        if is_best or not best_p.is_file():
            torch.save(
                {
                    "schema_version": SCHEMA_VERSION,
                    "stage": "stage1_neural_proxy",
                    "out_channel_N": int(args.proxy_n),
                    "out_channel_M": int(args.proxy_m),
                    "variable_qp": True,
                    "epoch": epoch,
                    "best_val": best_val,
                    "state_dict": proxy.state_dict(),
                },
                best_p,
            )

        _atomic_write_json(
            out_dir / "stage1_metrics.json",
            {
                "schema_version": SCHEMA_VERSION,
                "stage": "stage1_neural_proxy",
                "proxy_params": proxy.count_parameters(),
                "epochs_completed": epoch,
                "best_val": None if not math.isfinite(best_val) else round(best_val, 5),
                "total_elapsed_sec": round(time.perf_counter() - start_wall, 1),
                "history": history,
            },
        )

    if device.type == "cuda":
        torch.cuda.empty_cache()

    return {
        "proxy_ckpt": str(best_p if best_p.is_file() else latest_p),
        "best_val": None if not math.isfinite(best_val) else round(best_val, 5),
        "history": history,
    }


# =============================================================================
# STAGE 2: Paper-Exact NPP + QAL Training with Hybrid Learned-Proxy STE,
#          Alternating Proxy Adaptation & Frozen Faster R-CNN RPN+RoI Task Loss
# =============================================================================


def train_stage2_npp(
    args: argparse.Namespace,
    roots: Dict[str, str],
    proxy_ckpt_override: Optional[Path] = None,
) -> Dict[str, Any]:
    """
    Stage 2 (Lu et al., IEEE TCSVT 2024, Stage 2 fixed-QP -> Stage 3 variable-QP QAL):
      - Hybrid Forward Real-Codec (`libx265`/`libx264`/`bpg`) / Backward Learned `ImageCompressor` STE.
      - Alternating Proxy Adaptation every `--proxy_update_every` steps.
      - Exact Frozen Single-Teacher Faster R-CNN R50-FPN v2 RPN + RoI task loss (`use_yolov8s=False`).
      - Exact Paper Eq. (1): `L = 1.0 * R_ste + lambda(q) * D_m(X_hat_ste, GT) + 0.5 * MSE(X_bar, X)`.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    train_start_wall = time.perf_counter()

    torch.manual_seed(int(args.seed) + 7)
    np.random.seed(int(args.seed) + 7)

    train_ds, val_ds_map = build_multidomain_train_and_val(args, roots)

    model = PreprocessingICMPaper(
        init_identity=True,
        use_grad_checkpoint=bool(args.grad_checkpoint),
        use_qal=True,
    ).to(device)
    params_info = model.count_parameters()
    print(f"[Stage2] PreprocessingICMPaper + 8x QAL Scaling_Net: {params_info}", flush=True)

    ema_model = copy.deepcopy(model).to(device)
    ema_model.eval()
    for p in ema_model.parameters():
        p.requires_grad_(False)

    # Load Stage 1 pretrained learned neural codec proxy
    resolved_proxy_path = proxy_ckpt_override or (Path(args.proxy_ckpt) if args.proxy_ckpt else None)
    if resolved_proxy_path is None:
        for cand in (out_dir / "proxy_latest.pt", out_dir / "proxy_stage1_best.pt", out_dir / "proxy_stage1_latest.pt"):
            if cand.is_file():
                resolved_proxy_path = cand
                break

    if resolved_proxy_path is not None and resolved_proxy_path.is_file():
        proxy, proxy_meta = load_neural_proxy_checkpoint(resolved_proxy_path, device=device)
        print(f"[Stage2] Loaded Stage 1 neural proxy from {resolved_proxy_path} ({proxy_meta['params']})", flush=True)
    else:
        print("[Stage2] Initializing fresh ImageCompressor neural proxy (no Stage 1 checkpoint found).", flush=True)
        proxy = ImageCompressor(
            out_channel_N=int(args.proxy_n),
            out_channel_M=int(args.proxy_m),
            variable_qp=True,
            use_grad_checkpoint=bool(args.grad_checkpoint),
        ).to(device)
        proxy_meta = {"ckpt_path": None, "params": proxy.count_parameters()}

    real_codec = QuietRealCodec(
        preset=args.x265_preset,
        single_thread_ste=True,
    ).to(device)
    hybrid_ste = HybridNeuralProxySTE(
        proxy=proxy,
        real_codec=real_codec,
        train_codec_mode=args.train_codec_mode,
        proxy_chunk_size=int(args.proxy_chunk_size),
    ).to(device)

    # Single frozen Faster R-CNN ResNet50-FPN v2 task-loss teacher (zero YOLOv8s leakage!)
    task_loss_fn = FrozenFasterRCNNTaskLoss(
        pretrained=bool(args.use_pretrained_fpn),
        use_grad_checkpoint=True,
        det_chunk_size=int(args.det_chunk_size),
    ).to(device)

    rd_criterion = PreprocessingICMPaperLoss(
        w_rate=float(args.w_rate),
        w_task=float(args.w_task),
        beta_pre=float(args.beta_pre),
    ).to(device)
    proxy_criterion = NeuralCodecProxyLoss(
        base_lambda_q37=float(args.proxy_base_lambda),
        alpha_rate_cal=float(args.proxy_rate_cal),
    ).to(device)

    # Exact upstream optimizer: Adam(lr=1e-4, weight_decay=1e-4)
    npp_optimizer = torch.optim.Adam(
        model.parameters(),
        lr=float(args.lr),
        weight_decay=float(args.weight_decay),
    )
    proxy_optimizer = torch.optim.Adam(
        proxy.parameters(),
        lr=float(args.proxy_adapt_lr),
    )

    total_stage2_epochs = int(args.stage2a_epochs) + int(args.stage2b_epochs)
    if total_stage2_epochs <= 0:
        raise ValueError("stage2a_epochs + stage2b_epochs must be >= 1")
    steps_per_epoch = max(1, math.ceil(len(train_ds) / max(1, int(args.batch_size))))
    total_steps = max(1, total_stage2_epochs * steps_per_epoch)
    npp_scheduler = _build_mmdet_step_scheduler(
        npp_optimizer,
        total_steps=total_steps,
        warmup_steps=500,
        warmup_ratio=1.0 / 3.0,
        decay_milestones=(0.70, 0.90),
        gamma=0.1,
    )

    use_amp, amp_dtype, use_scaler = _resolve_amp_settings(args, device)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)
    proxy_scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)
    if device.type == "cuda":
        cc = torch.cuda.get_device_capability(device)
        print(
            f"[Stage2 AMP] device={torch.cuda.get_device_name(device)} cc={cc[0]}.{cc[1]} "
            f"use_amp={use_amp} amp_dtype={amp_dtype} grad_scaler={scaler.is_enabled()} "
            f"grad_checkpoint={args.grad_checkpoint}",
            flush=True,
        )

    start_epoch = 1
    global_step = 0
    proxy_adapt_steps = 0
    best_val_raw = float("inf")
    best_val_ema = float("inf")
    history: List[Dict[str, Any]] = []

    latest_ckpt = out_dir / "latest.pt"
    if args.resume and latest_ckpt.is_file():
        ckpt = torch.load(latest_ckpt, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["state_dict"], strict=True)
        if isinstance(ckpt.get("ema_state_dict"), dict):
            ema_model.load_state_dict(ckpt["ema_state_dict"], strict=True)
        else:
            ema_model.load_state_dict(ckpt["state_dict"], strict=True)
        if isinstance(ckpt.get("npp_optimizer_state_dict"), dict):
            npp_optimizer.load_state_dict(ckpt["npp_optimizer_state_dict"])
        if isinstance(ckpt.get("npp_scheduler_state_dict"), dict):
            npp_scheduler.load_state_dict(ckpt["npp_scheduler_state_dict"])
        if isinstance(ckpt.get("proxy_optimizer_state_dict"), dict):
            proxy_optimizer.load_state_dict(ckpt["proxy_optimizer_state_dict"])
        if (out_dir / "proxy_latest.pt").is_file():
            p_raw = torch.load(out_dir / "proxy_latest.pt", map_location=device, weights_only=False)
            proxy.load_state_dict(p_raw["state_dict"], strict=True)
        start_epoch = int(ckpt.get("epoch", 0)) + 1
        global_step = int(ckpt.get("global_step", 0))
        proxy_adapt_steps = int(ckpt.get("proxy_adapt_steps", 0))
        best_val_raw = float(ckpt.get("best_val_raw", best_val_raw))
        best_val_ema = float(ckpt.get("best_val_ema", best_val_ema))
        history = list(ckpt.get("history", []))
        print(f"[Stage2 Resume] Loaded {latest_ckpt} at epoch={start_epoch - 1}, global_step={global_step}", flush=True)

    has_real_tools = (has_bpg_tools() if args.train_codec_mode == "bpg" else (shutil.which("ffmpeg") is not None and shutil.which("ffprobe") is not None))
    use_real_codec = bool(has_real_tools and not args.disable_real_codec_in_train)

    @torch.no_grad()
    def _evaluate_val(eval_net: PreprocessingICMPaper) -> Tuple[float, Dict[str, Any]]:
        if not val_ds_map:
            return float("nan"), {}
        eval_net.eval()
        proxy.eval()
        per_dom: Dict[str, Any] = {}
        losses_all: List[float] = []
        val_qps = (27, 37) if args.fast_val else tuple(CRFS)
        for d_name, d_ds in val_ds_map.items():
            d_losses, d_bpps, d_tasks = [], [], []
            d_loader = DataLoader(d_ds, batch_size=max(1, int(args.val_batch_size)), shuffle=False)
            for vb in d_loader:
                v_vid = vb["video"].to(device)
                v_gb = vb["gt_boxes"].to(device) if "gt_boxes" in vb else None
                v_gc = vb["gt_classes"].to(device) if "gt_classes" in vb else None
                v_md = vb["m_det"].to(device) if "m_det" in vb else None
                vn = v_vid.shape[0]
                v_fam = torch.full((vn,), 4 if args.train_codec_mode == "bpg" else 0, device=device, dtype=torch.long)
                for q_eval in val_qps:
                    q_t = torch.full((vn,), float(q_eval), device=device, dtype=torch.float32)
                    v_out = eval_net(v_vid, qp=q_t)
                    c_out = hybrid_ste(
                        v_out["i_edit"],
                        qp=q_t,
                        family_id=v_fam,
                        use_real_codec=use_real_codec,
                        add_quant_noise=False,
                    )
                    t_out = task_loss_fn(
                        video_recon=c_out["video_recon"],
                        video_orig=v_vid,
                        loss_lambda=v_out["loss_lambda"],
                        gt_boxes=v_gb,
                        gt_classes=v_gc,
                        m_det=v_md,
                        domain_names=[d_name] * vn,
                    )
                    rd_out = rd_criterion(
                        i_orig=v_vid,
                        i_edit=v_out["i_edit"],
                        rate_bpp_ste=c_out["rate_bpp"],
                        task_loss_weighted=t_out["loss_task_weighted"],
                    )
                    val_item = float(rd_out["loss_total"].item())
                    if math.isfinite(val_item):
                        d_losses.append(val_item)
                        d_bpps.append(float(rd_out["mean_bpp"].item()))
                        d_tasks.append(float(t_out["loss_task_raw"].item()))
            m_l = float(np.mean(d_losses)) if d_losses else float("nan")
            m_b = float(np.mean(d_bpps)) if d_bpps else float("nan")
            m_t = float(np.mean(d_tasks)) if d_tasks else float("nan")
            per_dom[d_name] = {
                "val_loss": round(m_l, 5) if math.isfinite(m_l) else None,
                "val_bpp": round(m_b, 5) if math.isfinite(m_b) else None,
                "val_task": round(m_t, 5) if math.isfinite(m_t) else None,
            }
            if math.isfinite(m_l):
                losses_all.append(m_l)
        return (float(np.mean(losses_all)) if losses_all else float("nan")), per_dom

    rng = np.random.default_rng(int(args.seed) + 505)
    qp_choices = list(TRAIN_QP_GRID)
    max_train_sec = float(args.max_train_hours) * 3600.0 if float(args.max_train_hours) > 0.0 else float("inf")
    stopped_by_time_budget = False

    for epoch in range(start_epoch, total_stage2_epochs + 1):
        elapsed_total = time.perf_counter() - train_start_wall
        if elapsed_total >= max_train_sec:
            print(
                f"[Stage2 Budget] Stopping before epoch {epoch} ({elapsed_total / 3600.0:.2f}h >= "
                f"{args.max_train_hours:.2f}h budget).",
                flush=True,
            )
            stopped_by_time_budget = True
            break

        in_stage2a = epoch <= int(args.stage2a_epochs)
        stage_tag = "stage2a_fixed_qp" if in_stage2a else "stage2b_variable_qal"
        model.set_qal_enabled(not in_stage2a)
        ema_model.use_qal = not in_stage2a
        if epoch == int(args.stage2a_epochs) + 1 and int(args.stage2a_epochs) > 0:
            # Reset best validation tracking when entering Stage 2b variable-QP QAL
            best_val_raw = float("inf")
            best_val_ema = float("inf")

        train_ds.set_epoch(epoch)
        loader = DataLoader(
            train_ds,
            batch_size=int(args.batch_size),
            shuffle=False,
            num_workers=int(args.num_workers),
            pin_memory=(device.type == "cuda"),
        )

        model.train()
        proxy.train()  # Keep uniform noise quantization active in proxy backward pass (exact upstream!)
        hybrid_ste.set_proxy_trainable(False)

        t0 = time.perf_counter()
        ep_losses, ep_rates, ep_tasks, ep_pres, ep_p_losses = [], [], [], [], []
        ep_by_domain: Dict[str, List[float]] = {}

        for step_idx, batch in enumerate(loader):
            video = batch["video"].to(device, non_blocking=True)
            gt_boxes = batch["gt_boxes"].to(device, non_blocking=True) if "gt_boxes" in batch else None
            gt_classes = batch["gt_classes"].to(device, non_blocking=True) if "gt_classes" in batch else None
            m_det = batch["m_det"].to(device, non_blocking=True) if "m_det" in batch else None
            domain_names = [str(dn) for dn in batch.get("domain_name", ["unknown"] * video.shape[0])]
            b = video.shape[0]

            # Upstream resnet.py:661 samples one QP per batch (or fixed mid QP=34 during Stage 2a)
            q_val = int(args.stage2a_qp) if in_stage2a else int(qp_choices[int(rng.integers(0, len(qp_choices)))])
            qp_t = torch.full((b,), float(q_val), device=device, dtype=torch.float32)
            fam_t = _sample_batch_codec_family(rng, b, args.train_codec_mode, device)

            # ---- (A) NPP + QAL update step (proxy frozen, real codec forward / proxy backward STE) ----
            hybrid_ste.set_proxy_trainable(False)
            proxy.train()
            npp_optimizer.zero_grad(set_to_none=True)

            ctx = (
                torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp)
                if device.type == "cuda"
                else torch.amp.autocast("cpu", dtype=torch.bfloat16, enabled=False)
            )
            with ctx:
                out_npp = model(video, qp=qp_t)
                ste_out = hybrid_ste(
                    out_npp["i_edit"],
                    qp=qp_t,
                    family_id=fam_t,
                    use_real_codec=use_real_codec,
                    add_quant_noise=True,
                )
            # Supervised Faster R-CNN RPN+RoI task loss & Eq. (1) RD objective strictly in fp32
            task_out = task_loss_fn(
                video_recon=ste_out["video_recon"],
                video_orig=video,
                loss_lambda=out_npp["loss_lambda"],
                gt_boxes=gt_boxes,
                gt_classes=gt_classes,
                m_det=m_det,
                domain_names=domain_names,
            )
            rd_out = rd_criterion(
                i_orig=video,
                i_edit=out_npp["i_edit"],
                rate_bpp_ste=ste_out["rate_bpp"],
                task_loss_weighted=task_out["loss_task_weighted"],
            )

            loss_total = rd_out["loss_total"]
            if bool(torch.isfinite(loss_total).item()):
                if scaler.is_enabled():
                    prev_s = scaler.get_scale()
                    scaler.scale(loss_total).backward()
                    scaler.unscale_(npp_optimizer)
                    _clip_grad_value_and_norm(list(model.parameters()), max_norm=1.0)
                    scaler.step(npp_optimizer)
                    scaler.update()
                    step_taken = scaler.get_scale() >= prev_s
                else:
                    loss_total.backward()
                    _clip_grad_value_and_norm(list(model.parameters()), max_norm=1.0)
                    npp_optimizer.step()
                    step_taken = True

                if step_taken:
                    npp_scheduler.step()
                global_step += 1
                eff_decay = min(float(args.ema_decay), float(1 + global_step) / float(10 + global_step))
                _update_ema(ema_model, model, decay=eff_decay)

                l_val = float(loss_total.item())
                ep_losses.append(l_val)
                ep_rates.append(float(rd_out["mean_bpp"].item()))
                ep_tasks.append(float(task_out["loss_task_raw"].item()))
                ep_pres.append(float(rd_out["mse_pre"].item()))
                for dn in domain_names:
                    ep_by_domain.setdefault(dn, []).append(l_val)

            # ---- (B) Alternating Proxy Adaptation step on detached (X_bar, X_real, R_real, qp) ----
            if (
                int(args.proxy_update_every) > 0
                and global_step > 0
                and (global_step % int(args.proxy_update_every) == 0)
            ):
                hybrid_ste.set_proxy_trainable(True)
                proxy.train()
                proxy_optimizer.zero_grad(set_to_none=True)
                x_bar_det = out_npp["i_edit"].detach()
                x_real_det = ste_out["video_real"].detach()
                bpp_real_det = ste_out["bpp_real"].detach() if use_real_codec else None

                with ctx:
                    p_adapt_out = hybrid_ste(
                        x_bar_det,
                        qp=qp_t,
                        family_id=fam_t,
                        use_real_codec=False,
                        add_quant_noise=True,
                    )
                    p_ls = proxy_criterion(
                        y_raw_recon=p_adapt_out["video_proxy_raw"],
                        x_real_target=x_real_det,
                        bpp_proxy=p_adapt_out["bpp_proxy"],
                        bpp_real=bpp_real_det,
                        qp=qp_t,
                    )
                p_loss_t = p_ls["loss_total"]
                if bool(torch.isfinite(p_loss_t).item()):
                    if proxy_scaler.is_enabled():
                        proxy_scaler.scale(p_loss_t).backward()
                        proxy_scaler.unscale_(proxy_optimizer)
                        _clip_grad_value_and_norm(list(proxy.parameters()), max_norm=5.0)
                        proxy_scaler.step(proxy_optimizer)
                        proxy_scaler.update()
                    else:
                        p_loss_t.backward()
                        _clip_grad_value_and_norm(list(proxy.parameters()), max_norm=5.0)
                        proxy_optimizer.step()
                    proxy_adapt_steps += 1
                    ep_p_losses.append(float(p_loss_t.item()))
                hybrid_ste.set_proxy_trainable(False)

            if (step_idx + 1) % max(1, int(args.log_every)) == 0 and ep_losses:
                print(
                    f"[Stage2 Ep {epoch}/{total_stage2_epochs} ({stage_tag}) Step {step_idx + 1}/{len(loader)}] "
                    f"loss={np.mean(ep_losses[-args.log_every:]):.4f} "
                    f"bpp={np.mean(ep_rates[-args.log_every:]):.4f} "
                    f"D_m={np.mean(ep_tasks[-args.log_every:]):.4f} "
                    f"mse_pre={np.mean(ep_pres[-args.log_every:]):.5f} "
                    f"p_adapt={np.mean(ep_p_losses[-max(1, args.log_every // max(1, args.proxy_update_every)):]) if ep_p_losses else float('nan'):.4f} "
                    f"lr={npp_optimizer.param_groups[0]['lr']:.2e}",
                    flush=True,
                )

        elapsed_s = time.perf_counter() - t0
        mean_tr_loss = float(np.mean(ep_losses)) if ep_losses else float("nan")
        mean_tr_bpp = float(np.mean(ep_rates)) if ep_rates else float("nan")
        mean_tr_task = float(np.mean(ep_tasks)) if ep_tasks else float("nan")
        per_dom_tr = {k: round(float(np.mean(v)), 5) for k, v in sorted(ep_by_domain.items())}

        val_raw = float("nan")
        val_ema = float("nan")
        per_dom_val_ema: Dict[str, Any] = {}
        is_best_raw = False
        is_best_ema = False

        if (epoch % max(1, int(args.val_every)) == 0) or (epoch == total_stage2_epochs):
            if device.type == "cuda":
                torch.cuda.empty_cache()
            val_ema, per_dom_val_ema = _evaluate_val(ema_model)
            val_raw, _ = _evaluate_val(model)
            if device.type == "cuda":
                torch.cuda.empty_cache()
            cmp_ema = val_ema if math.isfinite(val_ema) else mean_tr_loss
            cmp_raw = val_raw if math.isfinite(val_raw) else mean_tr_loss
            if math.isfinite(cmp_ema) and cmp_ema < best_val_ema:
                best_val_ema = cmp_ema
                is_best_ema = True
            if math.isfinite(cmp_raw) and cmp_raw < best_val_raw:
                best_val_raw = cmp_raw
                is_best_raw = True
        elif not val_ds_map and math.isfinite(mean_tr_loss):
            if mean_tr_loss < best_val_ema:
                best_val_ema = mean_tr_loss
                is_best_ema = True
            if mean_tr_loss < best_val_raw:
                best_val_raw = mean_tr_loss
                is_best_raw = True

        ep_rec = {
            "epoch": epoch,
            "stage": stage_tag,
            "global_step": global_step,
            "proxy_adapt_steps": proxy_adapt_steps,
            "train_loss": round(mean_tr_loss, 5) if math.isfinite(mean_tr_loss) else None,
            "train_bpp": round(mean_tr_bpp, 5) if math.isfinite(mean_tr_bpp) else None,
            "train_task": round(mean_tr_task, 5) if math.isfinite(mean_tr_task) else None,
            "proxy_adapt_loss": round(float(np.mean(ep_p_losses)), 5) if ep_p_losses else None,
            "per_domain_train_loss": per_dom_tr,
            "val_loss_ema": round(val_ema, 5) if math.isfinite(val_ema) else None,
            "val_loss_raw": round(val_raw, 5) if math.isfinite(val_raw) else None,
            "per_domain_val_ema": per_dom_val_ema,
            "elapsed_sec": round(elapsed_s, 1),
            "is_best_ema": is_best_ema,
            "is_best_raw": is_best_raw,
        }
        history.append(ep_rec)
        print(
            f"[Stage2 Ep {epoch}/{total_stage2_epochs} {stage_tag}] train={ep_rec['train_loss']} | "
            f"bpp={ep_rec['train_bpp']} | D_m={ep_rec['train_task']} | "
            f"val_ema={ep_rec['val_loss_ema']} | val_raw={ep_rec['val_loss_raw']} | time={elapsed_s:.1f}s",
            flush=True,
        )

        # Save checkpoints cleanly
        ckpt_base_meta = {
            "schema_version": SCHEMA_VERSION,
            "arch": "preprocessing_icm_paper_qal",
            "upstream_repo": "XingtongGe/PreprocessingICM",
            "upstream_paper": "Lu et al., IEEE TCSVT Vol. 34, No. 12, pp. 13556-13568, Dec. 2024",
            "out_channels": list(model.out_channels),
            "use_qal": bool(model.use_qal),
            "epoch": epoch,
            "stage": stage_tag,
            "global_step": global_step,
            "proxy_adapt_steps": proxy_adapt_steps,
            "use_yolov8s_in_training": False,
            "teacher": "fasterrcnn_resnet50_fpn_v2_supervised_rpn_roi",
            "codec_proxy": f"minnen2018_image_compressor_{args.proxy_n}_{args.proxy_m}",
        }
        torch.save(
            {
                **ckpt_base_meta,
                "best_val": min(best_val_ema, best_val_raw),
                "best_val_ema": best_val_ema,
                "best_val_raw": best_val_raw,
                "state_dict": model.state_dict(),
                "ema_state_dict": ema_model.state_dict(),
                "npp_optimizer_state_dict": npp_optimizer.state_dict(),
                "npp_scheduler_state_dict": npp_scheduler.state_dict(),
                "proxy_optimizer_state_dict": proxy_optimizer.state_dict(),
                "history": history,
            },
            latest_ckpt,
        )
        torch.save(
            {
                "schema_version": SCHEMA_VERSION,
                "stage": stage_tag,
                "out_channel_N": int(args.proxy_n),
                "out_channel_M": int(args.proxy_m),
                "variable_qp": True,
                "epoch": epoch,
                "proxy_adapt_steps": proxy_adapt_steps,
                "state_dict": proxy.state_dict(),
            },
            out_dir / "proxy_latest.pt",
        )
        if is_best_ema or not (out_dir / "best_ema.pt").is_file():
            torch.save(
                {**ckpt_base_meta, "best_val": best_val_ema, "state_dict": ema_model.state_dict(), "ema_state_dict": ema_model.state_dict()},
                out_dir / "best_ema.pt",
            )
        if is_best_raw or not (out_dir / "best_raw.pt").is_file():
            torch.save(
                {**ckpt_base_meta, "best_val": best_val_raw, "state_dict": model.state_dict()},
                out_dir / "best_raw.pt",
            )

        _atomic_write_json(
            out_dir / "train_metrics.json",
            {
                "schema_version": SCHEMA_VERSION,
                "arch": "preprocessing_icm_paper_qal",
                "params": params_info,
                "proxy_meta": proxy_meta,
                "domain_probs": train_ds.domain_probs,
                "epochs_completed": epoch,
                "stopped_by_time_budget": stopped_by_time_budget,
                "best_val_ema": None if not math.isfinite(best_val_ema) else round(best_val_ema, 5),
                "best_val_raw": None if not math.isfinite(best_val_raw) else round(best_val_raw, 5),
                "history": history,
            },
        )

    if device.type == "cuda":
        torch.cuda.empty_cache()

    best_ckpt = (out_dir / "best_ema.pt") if (best_val_ema <= best_val_raw and (out_dir / "best_ema.pt").is_file()) else (out_dir / "best_raw.pt")
    if not best_ckpt.is_file():
        best_ckpt = latest_ckpt
    return {
        "out_dir": str(out_dir),
        "best_ckpt": str(best_ckpt),
        "best_val_ema": None if not math.isfinite(best_val_ema) else round(best_val_ema, 5),
        "best_val_raw": None if not math.isfinite(best_val_raw) else round(best_val_raw, 5),
        "proxy_adapt_steps": proxy_adapt_steps,
        "stopped_by_time_budget": stopped_by_time_budget,
        "history": history,
    }


# =============================================================================
# EVALUATION: Exact `tscope-v4` Multi-Domain Benchmark Suite + Complexity + Parity
# =============================================================================


@torch.no_grad()
def benchmark_preprocessing_icm_paper_complexity(
    model: PreprocessingICMPaper,
    device: torch.device,
    gop_len: int = EVAL_GOP_LEN,
    resolutions: Optional[Sequence[str]] = None,
    timed_reps: int = 3,
) -> Dict[str, Any]:
    """Profiles params, analytical & FlopCounter GMACs/frame, ms/frame, FPS, and peak VRAM."""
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
        eff_chunk = max(1, min(8, int(round(8.0 * float(384 * 640) / max(1.0, float(h * w))))))
        x = torch.rand((1, gop_len, 3, h, w), device=device, dtype=torch.float32)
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
        "arch": "preprocessing_icm_paper_qal",
        "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        "gop_len": int(gop_len),
        "params": params_info,
        "resolutions": per_res,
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


def write_paper_summary_reports(out_dir: Path, summary: Dict[str, Any]) -> None:
    """Writes `preprocessing_icm_paper_summary.json`, `PREPROCESSING_ICM_PAPER_REPORT.md`, and `table_preprocessing_icm_paper.tex`."""
    _atomic_write_json(out_dir / "preprocessing_icm_paper_summary.json", summary)

    comp = summary.get("complexity", {})
    params = comp.get("params", {})
    res384 = comp.get("resolutions", {}).get("384p", {})
    benchmarks = summary.get("benchmarks", {})

    md = [
        "# Paper-Exact PreprocessingICM (Lu et al., IEEE TCSVT Dec. 2024) — T-SCOPE v4 Report",
        "",
        "## Paper-Exact Protocol & Fidelity",
        f"- **Upstream Reference:** `{summary['upstream_fidelity']['repo']}` ({summary['upstream_fidelity']['paper']})",
        f"- **Preprocessor + QAL:** Dual-branch `1x1` + 4-stage U-Net `[32, 64, 128, 256, 512]` + 8 `Scaling_Net` QAL (`{params.get('total', 0):,}` params = `{params.get('params_millions', '--')}M`, spatial-only, `ctu_qp_offsets=None`).",
        f"- **Learned Neural Codec Proxy:** `{summary['upstream_fidelity']['neural_codec_proxy']}` (Stage 1 Eq. 2 + Stage 2 Hybrid Real-Codec / Proxy STE + alternating adaptation).",
        f"- **Task Loss & RD Objective:** `{summary['upstream_fidelity']['task_loss']}` with `{summary['upstream_fidelity']['rd_objective']}` (`use_yolov8s=False` strictly enforced during training).",
        f"- **Compute (`640x384`, GOP=32):** `{res384.get('gmacs_per_frame', '--')} GMACs/f`, `{res384.get('ms_per_frame', '--')} ms/f`, `{res384.get('fps', '--')} FPS` on `{comp.get('device', 'cpu')}`.",
        "",
        "## Multi-Domain Benchmark Results (`preprocessing_icm_paper` vs `anchor`)",
        "",
        "| Dataset | Codec | Clips | FR50 BD-BR | YO50 BD-BR | HOTA BD-BR | MR50 BD-BR | J&F BD-BR |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    tex = [
        "% Auto-generated by scripts/run_preprocessing_icm_paper.py",
        r"\begin{tabular}{llrrrrrr}",
        r"\hline",
        r"Dataset & Codec & Clips & FR50 & YO50 & HOTA & MR50 & J\&F \\",
        r"\hline",
    ]

    for key, rep in sorted(benchmarks.items()):
        if rep.get("status") == "skipped":
            md.append(f"| `{key}` | -- | 0 | skipped ({rep.get('reason', '')}) | -- | -- | -- | -- |")
            continue
        m = rep.get("methods", {}).get("preprocessing_icm_paper", {})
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
        tex.append(
            f"{ds_esc} & {c_esc} & {n_c} & "
            f"{fr_t} & {yo_t} & {ho_t} & {mr_t} & {jf_t} \\\\"
        )

    tex.extend([r"\hline", r"\end{tabular}", ""])
    (out_dir / "PREPROCESSING_ICM_PAPER_REPORT.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    (out_dir / "table_preprocessing_icm_paper.tex").write_text("\n".join(tex), encoding="utf-8")


def evaluate_preprocessing_icm_paper_suite(
    args: argparse.Namespace,
    roots: Dict[str, str],
    ckpt_path: Optional[Path] = None,
    stage1_summary: Optional[Dict[str, Any]] = None,
    stage2_summary: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Evaluates paper-exact PreprocessingICM across the full `tscope-v4` multi-domain suite."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    img_hw = (int(args.img_h), int(args.img_w))

    resolved_ckpt = ckpt_path or (Path(args.eval_ckpt) if args.eval_ckpt else None)
    if resolved_ckpt is None:
        for cand in (out_dir / "best_ema.pt", out_dir / "best_raw.pt", out_dir / "latest.pt"):
            if cand.is_file():
                resolved_ckpt = cand
                break

    if resolved_ckpt is not None and resolved_ckpt.is_file():
        model, ckpt_meta = load_preprocessing_icm_paper_checkpoint(resolved_ckpt, device=device, prefer_ema=True)
        print(f"[Eval] Loaded PreprocessingICMPaper checkpoint: {resolved_ckpt} (epoch={ckpt_meta.get('epoch')})", flush=True)
    elif args.allow_untrained_eval:
        model = PreprocessingICMPaper(init_identity=True).to(device).eval()
        ckpt_meta = {"ckpt_path": None, "arch": "preprocessing_icm_paper_qal", "weight_source": "init_identity"}
        print("[Eval] Using untrained identity-init PreprocessingICMPaper (--allow_untrained_eval).", flush=True)
    else:
        raise FileNotFoundError(
            f"No PreprocessingICMPaper checkpoint found in {out_dir}; run --mode train/both or pass --eval_ckpt."
        )

    models_reg: Dict[str, Dict[str, Any]] = {
        "anchor": {"type": "anchor"},
        "preprocessing_icm_paper": {
            "type": "tscope",
            "model": model,
            "meta": ckpt_meta,
            "reuse_iframe_qp": False,
            "disable_temporal": True,
            "use_ctu_qp": False,
        },
    }

    complexity = benchmark_preprocessing_icm_paper_complexity(
        model,
        device=device,
        gop_len=int(args.gop_len),
        resolutions=["384p"] if args.fast_complexity else None,
        timed_reps=1 if args.fast_complexity else 3,
    )
    _atomic_write_json(out_dir / "eval_complexity_preprocessing_icm_paper.json", complexity)

    # QuietRealCodec keeps exact anchor bit-parity (`single_thread_ste=False`, `preset="medium"`)
    # while silencing container `set_mempolicy` stderr spam via capture_output=True
    codec = QuietRealCodec(
        preset="medium",
        gop_len=int(args.gop_len),
        bframes=0,
        single_thread_ste=False,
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
            "method": "preprocessing_icm_paper",
            "upstream_fidelity": {
                "repo": "https://github.com/XingtongGe/PreprocessingICM",
                "paper": "Lu et al., Preprocessing Enhanced Image Compression for Machine Vision, IEEE TCSVT Vol. 34, No. 12, pp. 13556-13568, Dec. 2024",
                "architecture": "Dual-branch 1x1 + 4-stage UNet [32,64,128,256,512] + 8 Scaling_Net QAL (9,461,537 params)",
                "neural_codec_proxy": f"Minnen2018 ImageCompressor({args.proxy_n},{args.proxy_m}) variable-QP + Stage 1 Eq.(2) + Stage 2 hybrid real-codec STE + alternating proxy adaptation",
                "task_loss": "Frozen Faster R-CNN ResNet50-FPN v2 supervised RPN+RoI loss (loss_objectness+loss_rpn_box_reg+loss_classifier+loss_box_reg)",
                "rd_objective": f"{args.w_rate}*R_ste + {args.w_task}*lambda(q)*D_m + {args.beta_pre}*MSE(X_bar,X)",
                "temporal_alignment": False,
                "ctu_delta_qp": False,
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
            "stage1_proxy": stage1_summary,
            "stage2_npp": stage2_summary,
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
                if cached.get("methods", {}).get("preprocessing_icm_paper") is not None:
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
                    write_paper_summary_reports(out_dir, _build_master_summary())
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
                write_paper_summary_reports(out_dir, _build_master_summary())

            elif ds_key == "davis":
                droot = roots["davis"]
                if not droot or not Path(droot).exists():
                    rep = {"schema_version": SCHEMA_VERSION, "dataset": "DAVIS-2017-val", "codec": cname, "status": "skipped", "reason": "davis root not mounted"}
                    benchmarks[rep_key] = rep
                    _atomic_write_json(rep_file, rep)
                    write_paper_summary_reports(out_dir, _build_master_summary())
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
                write_paper_summary_reports(out_dir, _build_master_summary())

            elif ds_key in ("kitti_mots", "mots20_11"):
                droot = roots["mot17"] if ds_key == "mots20_11" else roots["kitti"]
                if not droot or not Path(droot).exists():
                    rep = {"schema_version": SCHEMA_VERSION, "dataset": ds_key, "codec": cname, "status": "skipped", "reason": f"{ds_key} base video root not mounted"}
                    benchmarks[rep_key] = rep
                    _atomic_write_json(rep_file, rep)
                    write_paper_summary_reports(out_dir, _build_master_summary())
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
                write_paper_summary_reports(out_dir, _build_master_summary())

    master = _build_master_summary()
    write_paper_summary_reports(out_dir, master)
    return master


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Paper-Exact PreprocessingICM (Lu et al., IEEE TCSVT Dec. 2024) — Stage 1 Proxy + Stage 2 Hybrid STE + Eval"
    )
    p.add_argument("--mode", type=str, default="both", choices=["stage1", "stage2", "train", "eval", "both"])
    p.add_argument("--out_dir", type=str, required=True)
    p.add_argument("--cache_dir", type=str, default="/tmp/vcm_preproc_icm_paper_cache")

    # Dataset roots & discovery
    p.add_argument("--auto_discover_datasets", action="store_true")
    p.add_argument("--search_roots", nargs="+", default=["/content/datasets", "/kaggle/input"])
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

    # Stage 1 Neural Codec Proxy (`ImageCompressor(192, 192)`)
    p.add_argument("--proxy_n", type=int, default=192)
    p.add_argument("--proxy_m", type=int, default=192)
    p.add_argument("--stage1_epochs", type=int, default=6)
    p.add_argument("--stage1_clips_per_epoch", type=int, default=1200)
    p.add_argument("--stage1_batch_size", type=int, default=4)
    p.add_argument("--proxy_lr", type=float, default=1e-4)
    p.add_argument("--proxy_base_lambda", type=float, default=512.0)
    p.add_argument("--proxy_rate_cal", type=float, default=0.5)
    p.add_argument("--proxy_chunk_size", type=int, default=8)
    p.add_argument("--proxy_ckpt", type=str, default="")

    # Stage 2 NPP + QAL + Alternating Proxy Adaptation + Exact Faster R-CNN Task Loss
    p.add_argument("--stage2a_epochs", type=int, default=2)
    p.add_argument("--stage2a_qp", type=int, default=34)
    p.add_argument("--stage2b_epochs", type=int, default=14)
    p.add_argument("--clips_per_epoch", type=int, default=1600)
    p.add_argument("--batch_size", type=int, default=4)
    p.add_argument("--val_batch_size", type=int, default=4)
    p.add_argument("--max_val_clips_per_domain", type=int, default=24)
    p.add_argument("--val_every", type=int, default=2)
    p.add_argument("--fast_val", action="store_true")
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--weight_decay", type=float, default=1e-4)
    p.add_argument("--ema_decay", type=float, default=0.999)
    p.add_argument("--proxy_update_every", type=int, default=5)
    p.add_argument("--proxy_adapt_lr", type=float, default=5e-5)

    # Exact Paper Eq. (1) RD objective weights (`fcos_head.py:253-289`)
    p.add_argument("--w_rate", type=float, default=1.0)
    p.add_argument("--w_task", type=float, default=1.0)
    p.add_argument("--beta_pre", type=float, default=0.5)

    # Codec & Video config
    p.add_argument("--train_codec_mode", type=str, default="ldp", choices=["ldp", "intra", "bpg"])
    p.add_argument("--x265_preset", type=str, default="ultrafast")
    p.add_argument("--disable_real_codec_in_train", action="store_true")
    p.add_argument("--img_h", type=int, default=IMG_H)
    p.add_argument("--img_w", type=int, default=IMG_W)
    p.add_argument("--clip_len", type=int, default=TRAIN_CLIP_LEN)
    p.add_argument("--det_chunk_size", type=int, default=4)
    p.add_argument("--use_pretrained_fpn", action="store_true", default=True)
    p.add_argument("--no_pretrained_fpn", dest="use_pretrained_fpn", action="store_false")
    p.add_argument("--grad_checkpoint", action="store_true")
    p.add_argument("--disable_amp", action="store_true")
    p.add_argument("--disable_bf16", action="store_true")
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--log_every", type=int, default=50)
    p.add_argument("--seed", type=int, default=2026)

    # Resume & budget guard
    p.add_argument("--resume", action="store_true")
    p.add_argument("--max_train_hours", type=float, default=0.0)

    # Evaluation protocol (exact tscope-v4 parity)
    p.add_argument("--eval_ckpt", type=str, default="")
    p.add_argument("--datasets", nargs="+", default=list(DEFAULT_EVAL_DATASETS))
    p.add_argument("--codecs", nargs="+", default=["x265_ldp"])
    p.add_argument("--crfs", nargs="+", type=int, default=list(CRFS))
    p.add_argument("--gop_len", type=int, default=EVAL_GOP_LEN)
    p.add_argument("--max_clips", type=int, default=0)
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
    stage1_res: Optional[Dict[str, Any]] = None
    stage2_res: Optional[Dict[str, Any]] = None
    proxy_ckpt: Optional[Path] = Path(args.proxy_ckpt) if args.proxy_ckpt else None
    best_ckpt: Optional[Path] = Path(args.eval_ckpt) if args.eval_ckpt else None

    if args.mode in ("stage1", "train", "both"):
        stage1_res = train_stage1_proxy(args, roots)
        proxy_ckpt = Path(stage1_res["proxy_ckpt"])

    if args.mode in ("stage2", "train", "both"):
        stage2_res = train_stage2_npp(args, roots, proxy_ckpt_override=proxy_ckpt)
        best_ckpt = Path(stage2_res["best_ckpt"])

    if args.mode in ("eval", "both"):
        return evaluate_preprocessing_icm_paper_suite(
            args,
            roots,
            ckpt_path=best_ckpt,
            stage1_summary=stage1_res,
            stage2_summary=stage2_res,
        )
    return {"stage1": stage1_res, "stage2": stage2_res}


if __name__ == "__main__":
    main()
