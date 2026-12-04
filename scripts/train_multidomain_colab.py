#!/usr/bin/env python3
"""
Standalone Multi-Domain T-SCOPE Trainer for Google Colab / Multi-GPU Linux (`tscope-v4`).
Trains either:
  - `v3_unet` (`TemporalSCOPE`, base_ch=48)
  - `v4_resnet18` (`TemporalSCOPEv4Pretrained`, ImageNet ResNet18 + Motion FiLM + ConvGRU)
across 4 strictly sequence-disjoint video domains (`MOT17`, `KITTI`/`KITTI-MOTS`,
`VisDrone2019-VID`, `DAVIS-2017`) using ONLY a single frozen `Faster R-CNN ResNet50-FPN v2`
teacher (`use_yolov8s=False` enforced) so all downstream detectors remain 100% zero-shot.
"""
import argparse
import copy
import json
import math
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, Subset

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from losses.vcm_temporal_loss import VCMTemporalPreEditLoss
from models.frozen_detector_fpn import FrozenFPNDetectorTeacher
from models.model_factory import SUPPORTED_ARCHS, build_tscope_model
from scripts.experiment_protocol import IMG_H, IMG_W, SCHEMA_VERSION, TRAIN_CLIP_LEN, VARIANT_CONFIGS
from scripts.kaggle_shard_runner import _call_codec_ste, _call_criterion, _is_batch_output_finite
from vcm_datasets.multi_domain_dataset import BalancedMultiDomainVideoDataset, DEFAULT_DOMAIN_WEIGHTS
from vcm_datasets.vcm_video_datasets import RealVCMVideoDataset
from video_codecs.hybrid_x265_ste import HybridX265STE


def _update_ema(ema_model: nn.Module, model: nn.Module, decay: float) -> None:
    with torch.no_grad():
        for ema_p, src_p in zip(ema_model.parameters(), model.parameters()):
            ema_p.data.mul_(decay).add_(src_p.data, alpha=1.0 - decay)
        for ema_b, src_b in zip(ema_model.buffers(), model.buffers()):
            ema_b.data.copy_(src_b.data)


def _select_batch_forward(
    *,
    model: nn.Module,
    codec_ste: HybridX265STE,
    fpn_teacher: FrozenFPNDetectorTeacher,
    criterion: VCMTemporalPreEditLoss,
    video: torch.Tensor,
    m_attn: torch.Tensor,
    m_det: torch.Tensor,
    family_id: torch.Tensor,
    severity: torch.Tensor,
    preset_cfg: Dict[str, Any],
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
            out_d = model(
                video,
                family_id,
                severity,
                reuse_iframe_qp=preset_cfg["reuse_iframe_qp"],
                disable_temporal=preset_cfg["disable_temporal"],
            )
            qp_ste = out_d["ctu_qp_offsets"].float() if preset_cfg["max_delta_qp"] > 0 else None
            codec_out = _call_codec_ste(codec_ste, out_d["i_edit"], severity, qp_ste, family_id=family_id)
            i_recon_flat = codec_out["video_recon"].view(b * t, 3, h, w)
            with torch.no_grad():
                teacher_fpn = fpn_teacher.extract_fpn_features(i_clean_flat)
            student_fpn = fpn_teacher.extract_fpn_features(i_recon_flat)
            loss_d = _call_criterion(
                criterion,
                i_edit=out_d["i_edit"],
                i_recon=codec_out["video_recon"],
                attn_map=out_d["attn_map"],
                eff_attn_map=out_d.get("eff_attn_map"),
                delta_obj=out_d["delta_obj"],
                delta_bg=out_d["delta_bg"],
                rate_proxy_bpp=codec_out["rate_proxy_bpp"],
                m_attn=m_attn,
                m_det=m_det,
                teacher_fpn_feats=teacher_fpn,
                student_fpn_feats=student_fpn,
                i_frame_bpp_proxy=codec_out.get("i_frame_bpp_proxy"),
                p_frame_bpp_proxy=codec_out.get("p_frame_bpp_proxy"),
                ctu_qp_offsets=out_d.get("ctu_qp_offsets"),
                i_orig=video,
                aligned_prev_edit=out_d.get("aligned_prev_edit"),
                aligned_prev_orig=out_d.get("aligned_prev_orig"),
                warp_valid_mask=out_d.get("warp_valid_mask"),
            )
        return out_d, loss_d

    out, losses = _pass(amp_on=use_amp)
    used_fp32 = False
    if use_amp and not _is_batch_output_finite(out, losses):
        del out, losses
        out, losses = _pass(amp_on=False)
        used_fp32 = True
    return out, losses, used_fp32


def build_multidomain_train_and_val(args: argparse.Namespace) -> Tuple[BalancedMultiDomainVideoDataset, Dict[str, Dataset]]:
    domain_ds: Dict[str, Dataset] = {}
    val_ds: Dict[str, Dataset] = {}
    hw = (args.img_h, args.img_w)
    stride_tr = max(1, args.clip_len // 2)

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
            clip_len=args.clip_len,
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
            print(f"[Data] Train domain '{key}': {len(ds_tr)} clips", flush=True)

        if key in ("mot17", "visdrone", "davis"):
            ds_v = RealVCMVideoDataset(
                data_root=str(rpath),
                shard_id=0,
                num_shards=1,
                clip_len=args.clip_len,
                stride=args.clip_len * 2,
                img_size=hw,
                is_train=False,
                enforce_disjoint_split=True,
                split="val",
                dataset_filter=dfilter,
                truncate_boxes=True,
            )
            if len(ds_v) > 0:
                if len(ds_v) > args.max_val_clips_per_domain:
                    idxs = np.linspace(0, len(ds_v) - 1, args.max_val_clips_per_domain, dtype=int).tolist()
                    ds_v = Subset(ds_v, idxs)
                val_ds[key] = ds_v
                print(f"[Data] Val domain '{key}': {len(ds_v)} clips", flush=True)

    _add_domain("mot17", args.mot17_root, "mot17")
    _add_domain("kitti", args.kitti_root, "kitti", kitti_mots=args.kitti_mots_root or None)
    _add_domain("visdrone", args.visdrone_root, "visdrone")
    _add_domain("davis", args.davis_root, "davis")

    if not domain_ds:
        if args.allow_synthetic_smoke:
            from scripts.kaggle_shard_runner import ShardedVideoClipDataset

            print("[Data] Using synthetic smoke fallback dataset (--allow_synthetic_smoke).", flush=True)
            domain_ds["synthetic"] = ShardedVideoClipDataset(
                data_root="",
                shard_id=0,
                num_shards=1,
                clip_len=args.clip_len,
                img_size=hw,
                total_virtual_clips=max(16, args.clips_per_epoch),
            )
            val_ds["synthetic"] = ShardedVideoClipDataset(
                data_root="",
                shard_id=0,
                num_shards=1,
                clip_len=args.clip_len,
                img_size=hw,
                total_virtual_clips=8,
            )
        else:
            raise RuntimeError("No real training domains resolved; verify dataset paths.")

    weights = copy.deepcopy(DEFAULT_DOMAIN_WEIGHTS)
    if args.domain_weights_json:
        weights.update(json.loads(args.domain_weights_json))

    balanced_train = BalancedMultiDomainVideoDataset(
        domain_datasets=domain_ds,
        domain_weights=weights,
        clips_per_epoch=args.clips_per_epoch,
        seed=args.seed,
    )
    return balanced_train, val_ds


def train_multidomain(args: argparse.Namespace) -> Dict[str, Any]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    preset_cfg = VARIANT_CONFIGS[args.variant]
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    drive_dir = Path(args.drive_backup_dir) if args.drive_backup_dir else None
    if drive_dir is not None:
        drive_dir.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    train_ds, val_ds_map = build_multidomain_train_and_val(args)

    model = build_tscope_model(
        arch=args.arch,
        base_ch=48,
        num_families=2,
        cond_dim=64,
        qg_size=16,
        max_delta_qp=preset_cfg["max_delta_qp"],
        pretrained_backbone=bool(args.pretrained_backbone),
    ).to(device)

    ema_model = copy.deepcopy(model).to(device)
    ema_model.eval()
    for p in ema_model.parameters():
        p.requires_grad_(False)

    codec_ste = HybridX265STE(
        preset=args.x265_preset,
        use_real_x265_in_forward=bool(preset_cfg["use_real_x265_ste"] and args.enable_x265_ste),
        single_thread_ste=True,
    ).to(device)

    # Strictly enforce F04 single frozen Faster R-CNN teacher only!
    fpn_teacher = FrozenFPNDetectorTeacher(
        pretrained=bool(args.use_pretrained_fpn),
        use_yolov8s=False,
    ).to(device)

    criterion = VCMTemporalPreEditLoss(
        lambda_temp_bg=preset_cfg["lambda_temp_bg"],
        lambda_temp_obj=preset_cfg["lambda_temp_obj"],
    ).to(device)

    if hasattr(model, "parameter_groups"):
        param_groups = model.parameter_groups(args.lr, backbone_lr_mult=args.backbone_lr_mult)
    else:
        param_groups = [{"params": list(model.parameters()), "lr": float(args.lr)}]

    optimizer = torch.optim.AdamW(param_groups, lr=args.lr, weight_decay=1e-4)

    use_bf16 = bool(
        device.type == "cuda"
        and torch.cuda.get_device_capability(device)[0] >= 8
        and not args.disable_bf16
    )
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    use_amp = bool(device.type == "cuda" and not args.disable_amp)
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and not use_bf16))

    steps_per_epoch = max(1, math.ceil(len(train_ds) / max(1, args.batch_size)))
    total_steps = max(1, args.epochs * steps_per_epoch)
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
    if args.resume_ckpt and Path(args.resume_ckpt).is_file():
        ckpt = torch.load(args.resume_ckpt, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["state_dict"])
        if "ema_state_dict" in ckpt:
            ema_model.load_state_dict(ckpt["ema_state_dict"])
        if "optimizer_state_dict" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        if "scheduler_state_dict" in ckpt:
            scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        start_epoch = int(ckpt.get("epoch", 0)) + 1
        global_step = int(ckpt.get("global_step", (start_epoch - 1) * steps_per_epoch))
        best_val = float(ckpt.get("best_val", best_val))
        history = list(ckpt.get("history", []))
        print(f"[Resume] Loaded {args.resume_ckpt} at epoch={start_epoch - 1} step={global_step}", flush=True)

    @torch.no_grad()
    def _evaluate_val(eval_net: nn.Module) -> Tuple[float, Dict[str, Any]]:
        if not val_ds_map:
            return float("nan"), {}
        eval_net.eval()
        per_dom: Dict[str, Any] = {}
        losses_all: List[float] = []
        for d_name, d_ds in val_ds_map.items():
            d_losses: List[float] = []
            fg_recalls: List[float] = []
            d_loader = DataLoader(d_ds, batch_size=max(1, args.val_batch_size), shuffle=False)
            for vb in d_loader:
                v_vid = vb["video"].to(device)
                v_att = vb["m_attn"].to(device)
                v_det = vb["m_det"].to(device)
                vn, vt, _, vh, vw = v_vid.shape
                for sev_val in (0.2, 0.6):
                    v_sev = torch.full((vn,), sev_val, device=device, dtype=torch.float32)
                    v_fam = torch.zeros((vn,), device=device, dtype=torch.long)
                    v_out = eval_net(
                        v_vid,
                        v_fam,
                        v_sev,
                        reuse_iframe_qp=preset_cfg["reuse_iframe_qp"],
                        disable_temporal=preset_cfg["disable_temporal"],
                    )
                    v_qp = v_out["ctu_qp_offsets"] if preset_cfg["max_delta_qp"] > 0 else None
                    v_cod = _call_codec_ste(codec_ste, v_out["i_edit"], v_sev, v_qp, family_id=v_fam)
                    v_tea = fpn_teacher.extract_fpn_features(v_vid.view(vn * vt, 3, vh, vw))
                    v_stu = fpn_teacher.extract_fpn_features(
                        v_cod["video_recon"].view(vn * vt, 3, vh, vw)
                    )
                    v_ls = _call_criterion(
                        criterion,
                        i_edit=v_out["i_edit"],
                        i_recon=v_cod["video_recon"],
                        attn_map=v_out["attn_map"],
                        eff_attn_map=v_out.get("eff_attn_map"),
                        delta_obj=v_out["delta_obj"],
                        delta_bg=v_out["delta_bg"],
                        rate_proxy_bpp=v_cod["rate_proxy_bpp"],
                        m_attn=v_att,
                        m_det=v_det,
                        teacher_fpn_feats=v_tea,
                        student_fpn_feats=v_stu,
                        i_frame_bpp_proxy=v_cod.get("i_frame_bpp_proxy"),
                        p_frame_bpp_proxy=v_cod.get("p_frame_bpp_proxy"),
                        ctu_qp_offsets=v_out.get("ctu_qp_offsets"),
                        i_orig=v_vid,
                        aligned_prev_edit=v_out.get("aligned_prev_edit"),
                        aligned_prev_orig=v_out.get("aligned_prev_orig"),
                        warp_valid_mask=v_out.get("warp_valid_mask"),
                    )
                    d_losses.append(float(v_ls["loss_total"].item()))
                    fg_mask = v_att > 0.5
                    if bool(fg_mask.any()):
                        rec = float((v_out["attn_map"][fg_mask] >= 0.5).float().mean().item())
                        fg_recalls.append(rec)
            m_loss = float(np.mean(d_losses)) if d_losses else float("nan")
            m_rec = float(np.mean(fg_recalls)) if fg_recalls else float("nan")
            per_dom[d_name] = {"val_loss": round(m_loss, 5), "fg_attn_recall": round(m_rec, 4)}
            if math.isfinite(m_loss):
                losses_all.append(m_loss)
        return (float(np.mean(losses_all)) if losses_all else float("nan")), per_dom

    rng = np.random.default_rng(args.seed + 101)
    has_ffmpeg = shutil.which("ffmpeg") is not None
    for epoch in range(start_epoch, args.epochs + 1):
        use_real_ste_ep = bool(
            preset_cfg["use_real_x265_ste"]
            and args.enable_x265_ste
            and (epoch >= args.ste_start_epoch)
            and has_ffmpeg
        )
        codec_ste.use_real_x265 = use_real_ste_ep
        stage_name = "real_ste" if use_real_ste_ep else "proxy"
        if epoch == args.ste_start_epoch and args.ste_start_epoch > 1:
            # Select final best_ema strictly on Stage 2 real-codec validation loss
            best_val = float("inf")

        train_ds.set_epoch(epoch)
        loader = DataLoader(
            train_ds,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            pin_memory=(device.type == "cuda"),
        )

        # Optional epoch-0 backbone freeze for pretrained encoder warmup
        if hasattr(model, "freeze_backbone") and hasattr(model, "unfreeze_backbone"):
            if epoch <= args.backbone_freeze_epochs:
                model.freeze_backbone()
            else:
                model.unfreeze_backbone()

        model.train()
        t0 = time.perf_counter()
        ep_losses: List[float] = []
        ep_by_domain: Dict[str, List[float]] = {}
        fp32_fallbacks = 0

        for step_idx, batch in enumerate(loader):
            video = batch["video"].to(device, non_blocking=True)
            m_attn = batch["m_attn"].to(device, non_blocking=True)
            m_det = batch["m_det"].to(device, non_blocking=True)
            b = video.shape[0]

            # 75% libx265 (family 0), 25% libx264 (family 1)
            fam_arr = [0 if float(rng.random()) < 0.75 else 1 for _ in range(b)]
            family_id = torch.tensor(fam_arr, device=device, dtype=torch.long)
            sev_arr = rng.uniform(0.05, 0.95, size=(b,)).astype(np.float32)
            severity = torch.from_numpy(sev_arr).to(device)

            optimizer.zero_grad(set_to_none=True)
            out, losses, used_fp32 = _select_batch_forward(
                model=model,
                codec_ste=codec_ste,
                fpn_teacher=fpn_teacher,
                criterion=criterion,
                video=video,
                m_attn=m_attn,
                m_det=m_det,
                family_id=family_id,
                severity=severity,
                preset_cfg=preset_cfg,
                use_amp=use_amp,
                amp_dtype=amp_dtype,
            )
            if used_fp32:
                fp32_fallbacks += 1

            loss_total = losses["loss_total"]
            if not bool(torch.isfinite(loss_total).item()):
                continue

            if scaler.is_enabled():
                scaler.scale(loss_total).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss_total.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()

            scheduler.step()
            global_step += 1
            eff_decay = min(float(args.ema_decay), float(1 + global_step) / float(10 + global_step))
            _update_ema(ema_model, model, decay=eff_decay)

            l_val = float(loss_total.item())
            ep_losses.append(l_val)
            d_names = batch.get("domain_name", ["unknown"] * b)
            for dn in d_names:
                ep_by_domain.setdefault(str(dn), []).append(l_val)

            if (step_idx + 1) % max(1, args.log_every) == 0:
                print(
                    f"[Ep {epoch}/{args.epochs} ({stage_name}) Step {step_idx + 1}/{len(loader)}] "
                    f"loss={np.mean(ep_losses[-args.log_every:]):.4f} "
                    f"lr={optimizer.param_groups[0]['lr']:.2e}",
                    flush=True,
                )

        elapsed_s = time.perf_counter() - t0
        mean_train_loss = float(np.mean(ep_losses)) if ep_losses else float("nan")
        per_dom_train = {k: round(float(np.mean(v)), 5) for k, v in sorted(ep_by_domain.items())}

        val_loss = float("nan")
        per_dom_val: Dict[str, Any] = {}
        is_best = False
        if (epoch % max(1, args.val_every) == 0) or (epoch == args.epochs):
            val_loss, per_dom_val = _evaluate_val(ema_model)
            cmp_metric = val_loss if math.isfinite(val_loss) else mean_train_loss
            if math.isfinite(cmp_metric) and cmp_metric < best_val:
                best_val = cmp_metric
                is_best = True
        elif not val_ds_map and math.isfinite(mean_train_loss) and mean_train_loss < best_val:
            best_val = mean_train_loss
            is_best = True

        recalls_str = ", ".join(
            f"{dk}:{dv.get('fg_attn_recall')}" for dk, dv in sorted(per_dom_val.items())
        )
        ep_rec = {
            "epoch": epoch,
            "stage": stage_name,
            "global_step": global_step,
            "train_loss": round(mean_train_loss, 5),
            "per_domain_train_loss": per_dom_train,
            "val_loss": None if not math.isfinite(val_loss) else round(val_loss, 5),
            "per_domain_val": per_dom_val,
            "elapsed_sec": round(elapsed_s, 1),
            "fp32_fallbacks": fp32_fallbacks,
            "is_best": is_best,
        }
        history.append(ep_rec)
        print(
            f"[Epoch {epoch}/{args.epochs} {stage_name}] train={mean_train_loss:.4f} | val={ep_rec['val_loss']} | "
            f"fg_recall=[{recalls_str}] | time={elapsed_s:.1f}s | per_dom={per_dom_train}",
            flush=True,
        )

        ckpt_payload = {
            "schema_version": SCHEMA_VERSION,
            "arch": args.arch,
            "variant": args.variant,
            "base_ch": 48,
            "max_delta_qp": preset_cfg["max_delta_qp"],
            "reuse_iframe_qp": preset_cfg["reuse_iframe_qp"],
            "disable_temporal": preset_cfg["disable_temporal"],
            "epoch": epoch,
            "global_step": global_step,
            "best_val": best_val,
            "state_dict": model.state_dict(),
            "ema_state_dict": ema_model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "history": history,
        }
        latest_p = out_dir / "latest.pt"
        torch.save(ckpt_payload, latest_p)
        if is_best or not (out_dir / "best_ema.pt").exists():
            torch.save(
                {
                    "schema_version": SCHEMA_VERSION,
                    "arch": args.arch,
                    "variant": args.variant,
                    "base_ch": 48,
                    "max_delta_qp": preset_cfg["max_delta_qp"],
                    "reuse_iframe_qp": preset_cfg["reuse_iframe_qp"],
                    "disable_temporal": preset_cfg["disable_temporal"],
                    "epoch": epoch,
                    "best_val": best_val,
                    "state_dict": ema_model.state_dict(),
                    "ema_state_dict": ema_model.state_dict(),
                },
                out_dir / "best_ema.pt",
            )

        metrics_payload = {
            "schema_version": SCHEMA_VERSION,
            "arch": args.arch,
            "variant": args.variant,
            "domain_probs": train_ds.domain_probs,
            "epochs_completed": epoch,
            "best_val": None if not math.isfinite(best_val) else round(best_val, 5),
            "history": history,
        }
        (out_dir / "train_metrics.json").write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")

        if drive_dir is not None:
            for fname in ("latest.pt", "best_ema.pt", "train_metrics.json"):
                src = out_dir / fname
                if src.is_file():
                    shutil.copy2(src, drive_dir / fname)

    return {"out_dir": str(out_dir), "best_val": best_val, "history": history}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Multi-Domain T-SCOPE v3/v4 Trainer")
    p.add_argument("--arch", type=str, default="v4_resnet18", choices=list(SUPPORTED_ARCHS))
    p.add_argument(
        "--variant",
        type=str,
        default="full_tscope",
        choices=["full_tscope", "iwa_gop_qp_reuse", "wo_ctu_delta_qp", "spatial_only_scope"],
    )
    p.add_argument("--mot17_root", type=str, default="")
    p.add_argument("--kitti_root", type=str, default="")
    p.add_argument("--kitti_mots_root", type=str, default="")
    p.add_argument("--visdrone_root", type=str, default="")
    p.add_argument("--davis_root", type=str, default="")
    p.add_argument("--domain_weights_json", type=str, default="")
    p.add_argument("--out_dir", type=str, required=True)
    p.add_argument("--drive_backup_dir", type=str, default="")
    p.add_argument("--resume_ckpt", type=str, default="")
    p.add_argument("--epochs", type=int, default=16)
    p.add_argument("--clips_per_epoch", type=int, default=1600)
    p.add_argument("--ste_start_epoch", type=int, default=7)
    p.add_argument("--batch_size", type=int, default=4)
    p.add_argument("--val_batch_size", type=int, default=4)
    p.add_argument("--max_val_clips_per_domain", type=int, default=24)
    p.add_argument("--val_every", type=int, default=2)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--backbone_lr_mult", type=float, default=0.2)
    p.add_argument("--backbone_freeze_epochs", type=int, default=1)
    p.add_argument("--ema_decay", type=float, default=0.999)
    p.add_argument("--img_h", type=int, default=IMG_H)
    p.add_argument("--img_w", type=int, default=IMG_W)
    p.add_argument("--clip_len", type=int, default=TRAIN_CLIP_LEN)
    p.add_argument("--enable_x265_ste", action="store_true")
    p.add_argument("--x265_preset", type=str, default="ultrafast")
    p.add_argument("--pretrained_backbone", action="store_true", default=True)
    p.add_argument("--no_pretrained_backbone", dest="pretrained_backbone", action="store_false")
    p.add_argument("--use_pretrained_fpn", action="store_true", default=True)
    p.add_argument("--no_pretrained_fpn", dest="use_pretrained_fpn", action="store_false")
    p.add_argument("--allow_synthetic_smoke", action="store_true")
    p.add_argument("--disable_amp", action="store_true")
    p.add_argument("--disable_bf16", action="store_true")
    p.add_argument("--num_workers", type=int, default=2)
    p.add_argument("--log_every", type=int, default=100)
    p.add_argument("--seed", type=int, default=2026)
    return p.parse_args()


if __name__ == "__main__":
    train_multidomain(parse_args())
