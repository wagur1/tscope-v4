"""Model factory & unified checkpoint loader for T-SCOPE v3 U-Net and v4 Pretrained ResNet18."""
from pathlib import Path
from typing import Any, Dict, Optional, Tuple
import torch
import torch.nn as nn

from models.temporal_scope import TemporalSCOPE
from models.temporal_scope_v4 import TemporalSCOPEv4Pretrained
from scripts.experiment_protocol import VARIANT_CONFIGS


SUPPORTED_ARCHS = ("v3_unet", "v4_resnet18")


def build_tscope_model(arch: str = "v3_unet", **kwargs: Any) -> nn.Module:
    """Builds either `TemporalSCOPE` (`v3_unet`) or `TemporalSCOPEv4Pretrained` (`v4_resnet18`)."""
    arch_key = (arch or "v3_unet").strip().lower()
    if arch_key in ("v3_unet", "v3", "unet"):
        valid_keys = {
            "base_ch",
            "num_families",
            "cond_dim",
            "max_obj_res",
            "max_bg_res",
            "qg_size",
            "max_delta_qp",
            "keyframe_stride",
        }
        filtered = {k: v for k, v in kwargs.items() if k in valid_keys}
        return TemporalSCOPE(**filtered)
    if arch_key in ("v4_resnet18", "v4", "resnet18"):
        valid_keys = {
            "base_ch",
            "num_families",
            "cond_dim",
            "max_obj_res",
            "max_bg_res",
            "qg_size",
            "max_delta_qp",
            "keyframe_stride",
            "pretrained_backbone",
            "freeze_bn",
        }
        filtered = {k: v for k, v in kwargs.items() if k in valid_keys}
        return TemporalSCOPEv4Pretrained(**filtered)
    raise ValueError(f"Unsupported T-SCOPE arch={arch!r}; expected one of {SUPPORTED_ARCHS}")


def _infer_arch_from_state_dict(state_dict: Dict[str, torch.Tensor]) -> str:
    if any(k.startswith("backbone_conv1.") or k.startswith("p16_proj.") for k in state_dict.keys()):
        return "v4_resnet18"
    return "v3_unet"


def load_tscope_checkpoint(
    ckpt_path: Path,
    device: torch.device,
    override_variant: Optional[str] = None,
    prefer_ema: bool = True,
) -> Tuple[nn.Module, Dict[str, Any]]:
    """
    Loads either a legacy `release_ckpts/` v3 soup checkpoint or a v3/v4 multi-domain checkpoint.
    Returns `(eval_model, metadata_dict)` including resolved `arch`, `variant`, `reuse_iframe_qp`,
    `disable_temporal`, and `max_delta_qp`.
    """
    path = Path(ckpt_path)
    if not path.is_file():
        raise FileNotFoundError(f"Missing T-SCOPE checkpoint: {path}")

    raw = torch.load(path, map_location=device, weights_only=False)
    if isinstance(raw, dict):
        if prefer_ema and isinstance(raw.get("ema_state_dict"), dict):
            state_dict = raw["ema_state_dict"]
            weight_source = "ema_state_dict"
        elif isinstance(raw.get("state_dict"), dict):
            state_dict = raw["state_dict"]
            weight_source = "state_dict"
        elif isinstance(raw.get("model_state_dict"), dict):
            state_dict = raw["model_state_dict"]
            weight_source = "model_state_dict"
        else:
            state_dict = raw
            weight_source = "raw_state_dict"
        meta_in = dict(raw)
    else:
        raise ValueError(f"Unsupported checkpoint payload type in {path}: {type(raw)}")

    arch = str(meta_in.get("arch") or _infer_arch_from_state_dict(state_dict))
    variant = str(override_variant or meta_in.get("variant") or "full_tscope")
    if variant not in VARIANT_CONFIGS:
        # Infer variant from legacy soup filename if present
        stem_l = path.stem.lower()
        variant = "full_tscope"
        for cand_v in VARIANT_CONFIGS:
            if cand_v in stem_l:
                variant = cand_v
                break
    v_cfg = VARIANT_CONFIGS[variant]
    max_delta_qp = float(meta_in.get("max_delta_qp", v_cfg["max_delta_qp"]))
    reuse_iframe_qp = bool(meta_in.get("reuse_iframe_qp", v_cfg["reuse_iframe_qp"]))
    disable_temporal = bool(meta_in.get("disable_temporal", v_cfg["disable_temporal"]))
    base_ch = int(meta_in.get("base_ch", 48))

    model = build_tscope_model(
        arch=arch,
        base_ch=base_ch,
        num_families=2,
        cond_dim=64,
        qg_size=16,
        max_delta_qp=max_delta_qp,
        pretrained_backbone=False,
    ).to(device)
    model.load_state_dict(state_dict, strict=True)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    meta_out: Dict[str, Any] = {
        "ckpt_path": str(path),
        "arch": arch,
        "variant": variant,
        "weight_source": weight_source,
        "base_ch": base_ch,
        "max_delta_qp": max_delta_qp,
        "reuse_iframe_qp": reuse_iframe_qp,
        "disable_temporal": disable_temporal,
        "epoch": meta_in.get("epoch"),
    }
    return model, meta_out
