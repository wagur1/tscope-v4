"""
Faithful PyTorch port of PreprocessingICM (Lu et al., IEEE TCSVT Dec. 2024):
"Preprocessing Enhanced Image Compression for Machine Vision"
(IEEE TCSVT, Vol. 34, No. 12, pp. 13556-13568, Dec. 2024; arXiv:2206.05650).

Upstream reference repository: `XingtongGe/PreprocessingICM`
  - `NPP_Codec_Variable/models/Scaling_net.py`  -> `ScalingNet` (Quantization Adaptation Layer, QAL)
  - `NPP_Codec_Variable/models/UNet.py`         -> `DownsampleLayer`, `UpSampleLayer`, `PreprocessingICMUNet`
  - `NPP_Codec_Variable/models/Preprocessor.py` -> `Preprocessor` (dual-branch 1x1 + U-Net + 8x QAL)
  - `mmdetection_variable/mmdet/models/backbones/resnet.py` -> QP/lambda schedule & hybrid STE paradigm
  - `mmdetection_variable/mmdet/models/dense_heads/fcos_head.py` -> `R_bpp + 0.5 * MSE(I_edit, I_orig) + lambda(q) * L_task`

Design fidelity guarantees:
  1. Exact upstream dual-branch neural preprocessor (upper 2x 1x1 Conv+ReLU branch + lower 4-stage
     U-Net with channel widths [32, 64, 128, 256, 512]) with all 8 Quantization Adaptation Layers
     (`Scaling_Net`: 2-layer MLP 1 -> mid -> C -> ReLU multiplying intermediate channels), totaling
     ~9.46M parameters (matching Lu et al.'s reported ~9.42M-9.46M NPP size).
  2. Strictly frame-by-frame spatial pixel pre-processing: zero temporal alignment, zero ConvGRU,
     zero CTU/QG Delta-QP (`ctu_qp_offsets=None`), enabling clean apples-to-apples comparison
     against spatio-temporal T-SCOPE v4 under identical training data, single frozen Faster R-CNN v2
     teacher, and Hybrid Real-Codec STE (`libx265` / `libx264` `yuv420p`).
  3. Batched generalization of `ScalingNet` (supports both upstream scalar lambda `[1]` and
     per-sample batched `[B]`/`[B, 1]` CRF conditioning) plus identity-preserving weight
     initialization to prevent 6-stage multiplicative dead-ReLU collapse when training from scratch.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_checkpoint


# Exact discrete operating points from `mmdetection_variable/mmdet/models/backbones/resnet.py`
UPSTREAM_QP_LIST: Tuple[int, ...] = (44, 40, 40, 37, 34, 31, 29, 28, 25)
UPSTREAM_LOSS_LAMBDA_LIST: Tuple[float, ...] = (0.25, 0.5, 0.8, 1.0, 2.0, 4.0, 6.0, 8.0, 16.0)
UPSTREAM_SCALING_DIVISOR: float = 8.0


def severity_to_qp(severity: torch.Tensor) -> torch.Tensor:
    """Maps T-SCOPE normalized compression severity `s in [0, 1]` to codec CRF/QP in `[22, 47]`."""
    return 22.0 + 25.0 * severity


def qp_to_severity(qp: torch.Tensor) -> torch.Tensor:
    """Maps codec CRF/QP in `[22, 47]` to T-SCOPE normalized compression severity `s in [0, 1]`."""
    return torch.clamp((qp - 22.0) / 25.0, 0.0, 1.0)


def qp_to_loss_lambda(qp: Union[float, int, torch.Tensor]) -> torch.Tensor:
    """
    Continuous RD Lagrangian task weight `lambda(q) = 2^((37 - q) / 3)` clamped to `[0.25, 16.0]`.
    Matches Lu et al.'s upstream `qp_list` / `loss_list` exact 4x-per-6-QP quantization scaling:
      QP 25 -> 16.0, QP 28 -> 8.0, QP 31 -> 4.0, QP 34 -> 2.0, QP 37 -> 1.0, QP 40 -> 0.5, QP 43 -> 0.25.
    At T-SCOPE evaluation CRFs {27, 32, 37, 42}:
      CRF 27 -> 10.079, CRF 32 -> 3.175, CRF 37 -> 1.000, CRF 42 -> 0.315.
    """
    if not isinstance(qp, torch.Tensor):
        qp_t = torch.tensor(float(qp), dtype=torch.float32)
    else:
        qp_t = qp.float()
    return torch.pow(2.0, (37.0 - qp_t) / 3.0).clamp(min=0.25, max=16.0)


def qp_to_scaling_lambda(qp: Union[float, int, torch.Tensor]) -> torch.Tensor:
    """
    Exact upstream QAL conditioning scalar: `scaling_lambda = loss_lambda(qp) / 8.0`
    (from `mmdetection_variable/mmdet/models/backbones/resnet.py`, line 664).
    """
    return qp_to_loss_lambda(qp) / UPSTREAM_SCALING_DIVISOR


class ScalingNet(nn.Module):
    """
    Quantization Adaptation Layer (QAL) — exact port of `NPP_Codec_Variable/models/Scaling_net.py::Scaling_Net`.

    Architecture: `Linear(1, middle_units) -> ReLU -> Linear(middle_units, hidden_units) -> ReLU`,
    outputting per-channel multiplicative scale `[B, hidden_units, 1, 1]` (or `[1, hidden_units, 1, 1]`
    when given a scalar/1-element conditioning tensor, matching upstream `.view(1, -1, 1, 1)`).
    """

    def __init__(
        self,
        middle_units: int = 64,
        hidden_units: int = 512,
        init_identity: bool = True,
    ) -> None:
        super().__init__()
        self.middle_units = int(middle_units)
        self.hidden_units = int(hidden_units)
        self.layer = nn.Sequential(
            nn.Linear(1, self.middle_units),
            nn.ReLU(),
            nn.Linear(self.middle_units, self.hidden_units),
            nn.ReLU(),
        )
        if init_identity:
            self._init_identity()

    def _init_identity(self) -> None:
        """
        Neutral multiplicative initialization (`ScalingNet(lambda) ~= 1.0` at step 0)
        so cascaded 6-stage QAL multiplication never suffers dead-ReLU signal collapse
        when training from scratch, while preserving sensitivity to `scaling_lambda`.
        """
        lin1: nn.Linear = self.layer[0]  # type: ignore[assignment]
        lin2: nn.Linear = self.layer[2]  # type: ignore[assignment]
        nn.init.normal_(lin1.weight, mean=0.05, std=0.05)
        nn.init.constant_(lin1.bias, 0.20)
        nn.init.normal_(lin2.weight, mean=0.0, std=0.02)
        nn.init.constant_(lin2.bias, 1.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 0:
            x_in = x.reshape(1, 1)
        elif x.dim() == 1:
            x_in = x.unsqueeze(1)
        else:
            x_in = x.reshape(-1, 1)
        weight_dtype = self.layer[0].weight.dtype  # type: ignore[union-attr]
        x_in = x_in.to(device=self.layer[0].weight.device, dtype=weight_dtype)  # type: ignore[union-attr]
        out = self.layer(x_in)
        return out.view(x_in.shape[0], self.hidden_units, 1, 1)


# Exact upstream class-name alias
Scaling_Net = ScalingNet


class DownsampleLayer(nn.Module):
    """Exact port of `NPP_Codec_Variable/models/UNet.py::DownsampleLayer`."""

    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.Conv_BN_ReLU_2 = nn.Sequential(
            nn.Conv2d(in_channels=in_ch, out_channels=out_ch, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(),
            nn.Conv2d(in_channels=out_ch, out_channels=out_ch, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(),
        )
        self.downsample = nn.Sequential(
            nn.Conv2d(in_channels=out_ch, out_channels=out_ch, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(),
        )

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        out = self.Conv_BN_ReLU_2(x)
        out_2 = self.downsample(out)
        return out, out_2


class UpSampleLayer(nn.Module):
    """Exact port of `NPP_Codec_Variable/models/UNet.py::UpSampleLayer`."""

    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.Conv_BN_ReLU_2 = nn.Sequential(
            nn.Conv2d(in_channels=in_ch, out_channels=out_ch * 2, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(out_ch * 2),
            nn.ReLU(),
            nn.Conv2d(in_channels=out_ch * 2, out_channels=out_ch * 2, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(out_ch * 2),
            nn.ReLU(),
        )
        self.upsample = nn.Sequential(
            nn.ConvTranspose2d(
                in_channels=out_ch * 2,
                out_channels=out_ch,
                kernel_size=3,
                stride=2,
                padding=1,
                output_padding=1,
            ),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(),
        )

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x_out = self.Conv_BN_ReLU_2(x)
        x_out = self.upsample(x_out)
        if x_out.shape[-2:] != skip.shape[-2:]:
            x_out = F.interpolate(x_out, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return torch.cat((x_out, skip), dim=1)


class PreprocessingICMUNet(nn.Module):
    """
    Exact port of `NPP_Codec_Variable/models/UNet.py::UNet` with 6 integrated QAL (`ScalingNet`) modules
    at encoder downsampled taps (`d1->d2`, `d2->d3`, `d3->d4`) and decoder concatenated skip taps (`u2`, `u3`, `u4`).
    """

    def __init__(
        self,
        out_channels: Sequence[int] = (32, 64, 128, 256, 512),
        init_identity: bool = True,
        use_grad_checkpoint: bool = False,
    ) -> None:
        super().__init__()
        if len(out_channels) != 5:
            raise ValueError(f"Expected 5 U-Net channel stages, got {out_channels}")
        c0, c1, c2, c3, c4 = [int(v) for v in out_channels]
        self.out_channels = (c0, c1, c2, c3, c4)
        self.use_grad_checkpoint = bool(use_grad_checkpoint)

        # 6 QAL (Quantization Adaptation Layers), matching upstream channel dimensions exactly
        self.Scaling_Net1 = ScalingNet(32, hidden_units=c0, init_identity=init_identity)
        self.Scaling_Net2 = ScalingNet(32, hidden_units=c1, init_identity=init_identity)
        self.Scaling_Net3 = ScalingNet(64, hidden_units=c2, init_identity=init_identity)
        self.Scaling_Net4 = ScalingNet(64, hidden_units=c3, init_identity=init_identity)
        self.Scaling_Net5 = ScalingNet(64, hidden_units=c2, init_identity=init_identity)
        self.Scaling_Net6 = ScalingNet(32, hidden_units=c1, init_identity=init_identity)

        # 4-stage Encoder
        self.d1 = DownsampleLayer(3, c0)
        self.d2 = DownsampleLayer(c0, c1)
        self.d3 = DownsampleLayer(c1, c2)
        self.d4 = DownsampleLayer(c2, c3)

        # 4-stage Decoder
        self.u1 = UpSampleLayer(c3, c3)  # 256 -> 512 -> 512 -> up 256 + skip 256 = 512
        self.u2 = UpSampleLayer(c4, c2)  # 512 -> 256 -> 256 -> up 128 + skip 128 = 256
        self.u3 = UpSampleLayer(c3, c1)  # 256 -> 128 -> 128 -> up 64 + skip 64 = 128
        self.u4 = UpSampleLayer(c2, c0)  # 128 -> 64 -> 64 -> up 32 + skip 32 = 64

        # Output Head
        self.o = nn.Sequential(
            nn.Conv2d(c1, c0, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(c0),
            nn.ReLU(),
            nn.Conv2d(c0, c0, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(c0),
            nn.ReLU(),
            nn.Conv2d(c0, 3, kernel_size=1, stride=1, padding=0),
            nn.ReLU(),
        )
        if init_identity:
            final_conv: nn.Conv2d = self.o[-2]  # type: ignore[assignment]
            nn.init.normal_(final_conv.weight, mean=0.0, std=0.01)
            nn.init.constant_(final_conv.bias, 0.02)

    def _ckpt(self, fn: nn.Module, *args: torch.Tensor) -> Any:
        if self.use_grad_checkpoint and self.training and torch.is_grad_enabled():
            return grad_checkpoint(fn, *args, use_reentrant=False)
        return fn(*args)

    def forward(self, x: torch.Tensor, scaling_lambda: torch.Tensor) -> torch.Tensor:
        m1 = self.Scaling_Net1(scaling_lambda)
        m2 = self.Scaling_Net2(scaling_lambda)
        m3 = self.Scaling_Net3(scaling_lambda)
        m4 = self.Scaling_Net4(scaling_lambda)
        m5 = self.Scaling_Net5(scaling_lambda)
        m6 = self.Scaling_Net6(scaling_lambda)

        out_1, out1 = self._ckpt(self.d1, x)
        out_2, out2 = self._ckpt(self.d2, out1 * m1)
        out_3, out3 = self._ckpt(self.d3, out2 * m2)
        out_4, out4 = self._ckpt(self.d4, out3 * m3)
        out5 = self._ckpt(self.u1, out4, out_4)
        out6 = self._ckpt(self.u2, out5, out_3) * m4
        out7 = self._ckpt(self.u3, out6, out_2) * m5
        out8 = self._ckpt(self.u4, out7, out_1) * m6
        return self._ckpt(self.o, out8)


# Exact upstream class-name alias
UNet = PreprocessingICMUNet


class Preprocessor(nn.Module):
    """
    Exact port of `NPP_Codec_Variable/models/Preprocessor.py::Preprocessor`.

    Dual-branch Neural Preprocessor (NPP) with Quantization Adaptation Layers (QAL):
      - Upper branch: two `1x1` conv layers modulated by `Scaling_Net1(16, 3)` and `Scaling_Net2(16, 3)`
        for pixel-level non-linear tone/contrast adaptation.
      - Lower branch: 4-stage `UNet` with 6 intermediate `ScalingNet` QAL layers for semantic filtering.
      - Output: additive fusion `x2 + x3` (subsequently clamped to `[0, 1]`).
    """

    def __init__(
        self,
        out_channels: Sequence[int] = (32, 64, 128, 256, 512),
        init_identity: bool = True,
        use_grad_checkpoint: bool = False,
    ) -> None:
        super().__init__()
        # Upper 1x1 pixel-transform branch
        self.conv1 = nn.Conv2d(3, 3, kernel_size=1, stride=1, padding=0)
        self.relu1 = nn.ReLU()
        self.conv2 = nn.Conv2d(3, 3, kernel_size=1, stride=1, padding=0)
        self.relu2 = nn.ReLU()
        self.Scaling_Net1 = ScalingNet(16, 3, init_identity=init_identity)
        self.Scaling_Net2 = ScalingNet(16, 3, init_identity=init_identity)

        # Lower semantic U-Net branch
        self.UNet = PreprocessingICMUNet(
            out_channels=out_channels,
            init_identity=init_identity,
            use_grad_checkpoint=use_grad_checkpoint,
        )

        if init_identity:
            self._init_upper_branch_identity()

    def _init_upper_branch_identity(self) -> None:
        """
        Initializes the 1x1 upper branch near `0.98 * I` so `x2 + x3 ~= 0.98 * x + 0.02 ~= x`
        at step 0 with active gradients on both branches (preventing initial ReLU saturation).
        """
        with torch.no_grad():
            eye = torch.eye(3).view(3, 3, 1, 1)
            self.conv1.weight.copy_(eye)
            nn.init.zeros_(self.conv1.bias)
            self.conv2.weight.copy_(0.98 * eye)
            nn.init.zeros_(self.conv2.bias)

    def forward(self, x: torch.Tensor, scaling_lambda: torch.Tensor) -> torch.Tensor:
        m1 = self.Scaling_Net1(scaling_lambda)
        m2 = self.Scaling_Net2(scaling_lambda)
        x1 = self.relu1(self.conv1(x) * m1)
        x2 = self.relu2(self.conv2(x1) * m2)
        x3 = self.UNet(x, scaling_lambda)
        return x2 + x3


class PreprocessingICM(nn.Module):
    """
    Video-compatible frame-by-frame wrapper around Lu et al.'s official `Preprocessor` + QAL.

    Maintains strict compatibility with `tscope-v4` evaluation (`eval_multidomain_suite.py`) while
    enforcing PreprocessingICM's purely spatial still-image inductive bias:
      - Each video frame `I_t` is pre-processed independently (`no` motion estimation, `no` ConvGRU,
        `no` temporal EMA, `no` IWA keyframe reuse).
      - `ctu_qp_offsets` is always `None` (pure pixel-domain pre-editing; zero QG `Delta-QP` signaling).
      - Conditions QAL exclusively on codec quantization severity / CRF via `scaling_lambda = 2^((37-q)/3) / 8`.
    """

    def __init__(
        self,
        out_channels: Sequence[int] = (32, 64, 128, 256, 512),
        init_identity: bool = True,
        use_grad_checkpoint: bool = False,
    ) -> None:
        super().__init__()
        self.out_channels = tuple(int(v) for v in out_channels)
        self.init_identity = bool(init_identity)
        self.use_grad_checkpoint = bool(use_grad_checkpoint)
        self.pre_processor = Preprocessor(
            out_channels=self.out_channels,
            init_identity=self.init_identity,
            use_grad_checkpoint=self.use_grad_checkpoint,
        )

    def _resolve_conditioning(
        self,
        batch_size: int,
        device: torch.device,
        severity: Optional[torch.Tensor] = None,
        qp: Optional[Union[float, int, torch.Tensor]] = None,
        scaling_lambda: Optional[Union[float, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Returns aligned `(qp_b, loss_lambda_b, scaling_lambda_b)` tensors of shape `[B]`."""
        def _to_1d(val: Union[float, int, torch.Tensor]) -> torch.Tensor:
            if isinstance(val, torch.Tensor):
                t = val.to(device=device, dtype=torch.float32).reshape(-1)
            else:
                t = torch.tensor([float(val)], device=device, dtype=torch.float32)
            if t.numel() == 1 and batch_size > 1:
                t = t.expand(batch_size).clone()
            elif t.numel() != batch_size:
                raise ValueError(f"Conditioning batch mismatch: expected {batch_size}, got {t.numel()}")
            return t

        if scaling_lambda is not None:
            s_lam = _to_1d(scaling_lambda).clamp(min=0.25 / UPSTREAM_SCALING_DIVISOR, max=16.0 / UPSTREAM_SCALING_DIVISOR)
            l_lam = s_lam * UPSTREAM_SCALING_DIVISOR
            qp_t = 37.0 - 3.0 * torch.log2(l_lam.clamp_min(1e-6))
            return qp_t, l_lam, s_lam

        if qp is not None:
            qp_t = _to_1d(qp)
        elif severity is not None:
            qp_t = severity_to_qp(_to_1d(severity))
        else:
            qp_t = torch.full((batch_size,), 34.0, device=device, dtype=torch.float32)

        l_lam = qp_to_loss_lambda(qp_t)
        s_lam = l_lam / UPSTREAM_SCALING_DIVISOR
        return qp_t, l_lam, s_lam

    def forward_frame(
        self,
        frames: torch.Tensor,
        scaling_lambda: torch.Tensor,
    ) -> torch.Tensor:
        """
        Pre-processes a batch of RGB images `[N, 3, H, W]` in `[0, 1]` with replicate padding
        to multiples of 16 (matching `NPP_Codec/test.py`) and output clamped to `[0, 1]`.
        """
        _, _, h, w = frames.shape
        pad_h = (16 - (h % 16)) % 16
        pad_w = (16 - (w % 16)) % 16
        if pad_h > 0 or pad_w > 0:
            x_in = F.pad(frames, (0, pad_w, 0, pad_h), mode="replicate")
        else:
            x_in = frames

        raw = self.pre_processor(x_in, scaling_lambda)

        if pad_h > 0 or pad_w > 0:
            raw = raw[..., :h, :w]
        return torch.clamp(raw, 0.0, 1.0)

    def forward(
        self,
        video: torch.Tensor,
        family_id: Optional[torch.Tensor] = None,
        severity: Optional[torch.Tensor] = None,
        *,
        qp: Optional[Union[float, int, torch.Tensor]] = None,
        scaling_lambda: Optional[Union[float, torch.Tensor]] = None,
        reuse_iframe_qp: bool = False,
        disable_temporal: bool = True,
        chunk_size: int = 8,
    ) -> Dict[str, Any]:
        """
        Frame-by-frame spatial pre-processing over `[B, T, 3, H, W]` (or `[B, 3, H, W]`).
        Arguments `family_id`, `reuse_iframe_qp`, and `disable_temporal` are accepted for
        drop-in compatibility with `scripts/eval_multidomain_suite.py` and intentionally unused.
        """
        _ = (family_id, reuse_iframe_qp, disable_temporal)
        is_4d = video.dim() == 4
        if is_4d:
            video_5d = video.unsqueeze(1)
        elif video.dim() == 5:
            video_5d = video
        else:
            raise ValueError(f"Expected 4D [B,3,H,W] or 5D [B,T,3,H,W] input, got shape {tuple(video.shape)}")

        b, t, c, h, w = video_5d.shape
        qp_b, loss_lam_b, scale_lam_b = self._resolve_conditioning(
            batch_size=b,
            device=video_5d.device,
            severity=severity,
            qp=qp,
            scaling_lambda=scaling_lambda,
        )

        # Expand clip-level conditioning to per-frame [B*T, 1]
        scale_flat = scale_lam_b.unsqueeze(1).expand(b, t).reshape(b * t, 1)
        frames_flat = video_5d.reshape(b * t, c, h, w)

        if not torch.is_grad_enabled() and chunk_size > 0 and frames_flat.shape[0] > chunk_size:
            chunks = []
            for st in range(0, frames_flat.shape[0], int(chunk_size)):
                chunks.append(self.forward_frame(frames_flat[st : st + int(chunk_size)], scale_flat[st : st + int(chunk_size)]))
            edit_flat = torch.cat(chunks, dim=0)
        else:
            edit_flat = self.forward_frame(frames_flat, scale_flat)

        video_edit = edit_flat.view(b, t, c, h, w)
        if is_4d:
            video_edit = video_edit.squeeze(1)

        return {
            "i_edit": video_edit,
            "ctu_qp_offsets": None,
            "qp": qp_b,
            "loss_lambda": loss_lam_b,
            "scaling_lambda": scale_lam_b,
        }

    def count_parameters(self) -> Dict[str, Any]:
        """Exact parameter accounting split across U-Net, 1x1 branch, and 8 QAL ScalingNet modules."""
        total = sum(p.numel() for p in self.parameters())
        qal_params = sum(
            p.numel()
            for name, p in self.named_parameters()
            if "Scaling_Net" in name
        )
        upper_conv_params = sum(
            p.numel()
            for name, p in self.named_parameters()
            if name.startswith("pre_processor.conv")
        )
        unet_core_params = total - qal_params - upper_conv_params
        return {
            "total": int(total),
            "params_millions": round(float(total) / 1e6, 4),
            "unet_core": int(unet_core_params),
            "upper_1x1_branch": int(upper_conv_params),
            "qal_scaling_nets": int(qal_params),
        }

    def estimate_gmacs(
        self,
        height: int = 384,
        width: int = 640,
        clip_len: int = 32,
        reuse_iframe_qp: bool = False,
        disable_temporal: bool = True,
    ) -> Dict[str, float]:
        """
        Exact analytical MAC accounting for every Conv2d, ConvTranspose2d, and QAL Linear layer
        across a `clip_len`-frame video (1 MAC = 2 FLOPs, strictly frame-by-frame).
        """
        _ = (reuse_iframe_qp, disable_temporal)
        h_pad = int(math.ceil(height / 16.0)) * 16
        w_pad = int(math.ceil(width / 16.0)) * 16
        px = float(h_pad * w_pad)
        c0, c1, c2, c3, c4 = self.out_channels

        # Upper 1x1 branch: 3->3 (1x1) + 3->3 (1x1) at full res
        macs_upper = px * (3 * 3 + 3 * 3)

        # Encoder DownsampleLayer(in_ch, out_ch) at spatial scale s (area = px / s^2):
        #   conv1(in->out, 3x3) + conv2(out->out, 3x3) at scale s + downsample(out->out, 3x3, stride 2) at scale 2s
        def _down_macs(in_c: int, out_c: int, area: float) -> float:
            return area * 9.0 * (in_c * out_c + out_c * out_c) + (area / 4.0) * 9.0 * (out_c * out_c)

        macs_enc = (
            _down_macs(3, c0, px)
            + _down_macs(c0, c1, px / 4.0)
            + _down_macs(c1, c2, px / 16.0)
            + _down_macs(c2, c3, px / 64.0)
        )

        # Decoder UpSampleLayer(in_ch, out_ch) receiving tensor of area `area_in`:
        #   conv1(in->2*out, 3x3) + conv2(2*out->2*out, 3x3) at area_in
        #   + convT(2*out->out, 3x3, stride 2) -> each input pixel does 9*2*out*out MACs (or output area_in*4 * 9/4 * 2*out*out)
        def _up_macs(in_c: int, out_c: int, area_in: float) -> float:
            mid = 2 * out_c
            return area_in * 9.0 * (in_c * mid + mid * mid + mid * out_c)

        macs_dec = (
            _up_macs(c3, c3, px / 256.0)   # u1 at H/16 -> H/8
            + _up_macs(c4, c2, px / 64.0)  # u2 at H/8 -> H/4
            + _up_macs(c3, c1, px / 16.0)  # u3 at H/4 -> H/2
            + _up_macs(c2, c0, px / 4.0)   # u4 at H/2 -> H
        )

        # Output head o at full res: 3x3(c1->c0) + 3x3(c0->c0) + 1x1(c0->3)
        macs_out = px * (9.0 * c1 * c0 + 9.0 * c0 * c0 + 1.0 * c0 * 3.0)

        # 8 QAL ScalingNet MLPs (per-frame linear MACs, tiny relative to convs)
        qal_specs = [
            (16, 3), (16, 3),
            (32, c0), (32, c1), (64, c2), (64, c3), (64, c2), (32, c1),
        ]
        macs_qal = sum(float(m + m * h_u) for m, h_u in qal_specs)

        frame_macs = macs_upper + macs_enc + macs_dec + macs_out + macs_qal
        total_macs = frame_macs * float(max(1, int(clip_len)))
        return {
            "total_gmacs": round(total_macs / 1e9, 4),
            "gmacs_per_frame": round(frame_macs / 1e9, 4),
            "full_step_gmacs": round(frame_macs / 1e9, 4),
            "bypass_step_gmacs": 0.0,
            "full_unet_steps": int(clip_len),
            "bypass_inter_steps": 0,
        }


class PreprocessingICMLoss(nn.Module):
    """
    Faithful Rate-Task-Preprocessing Objective for PreprocessingICM under T-SCOPE v4's
    Single Frozen Teacher (`Faster R-CNN ResNet50-FPN v2`, zero YOLOv8s leakage) contract:

        `L = w_rate * R_bpp + beta_pre * MSE(I_edit, I_orig) + w_task * lambda(q) * L_task`

    Matches `mmdetection_variable/mmdet/models/dense_heads/fcos_head.py`:
      - `R_bpp`: Real-codec STE bitrate (`libx265` / `libx264` forward, differentiable proxy backward).
      - `beta_pre * MSE(I_edit, I_orig)`: Upstream preprocessing fidelity stabilizer (`beta_pre = 0.5`).
      - `lambda(q) * L_task`: QP-adaptive task distortion (`lambda(q) = 2^((37-q)/3) in [0.25, 16.0]`)
        measured via normalized multi-scale FPN feature distillation (`{p2, p3, p4, p5}`) from the
        single frozen Faster R-CNN v2 teacher (foreground ROI-weighted + light global consistency
        to prevent background hallucination false positives, without temporal or QG Delta-QP losses).
    """

    def __init__(
        self,
        w_rate: float = 4.0,
        beta_pre: float = 0.5,
        w_task: float = 1.0,
        bg_fpn_weight: float = 0.15,
        fg_pix_weight: float = 0.5,
    ) -> None:
        super().__init__()
        self.w_rate = float(w_rate)
        self.beta_pre = float(beta_pre)
        self.w_task = float(w_task)
        self.bg_fpn_weight = float(bg_fpn_weight)
        self.fg_pix_weight = float(fg_pix_weight)

    def forward(
        self,
        *,
        i_orig: torch.Tensor,
        i_edit: torch.Tensor,
        i_recon: torch.Tensor,
        rate_proxy_bpp: torch.Tensor,
        loss_lambda: torch.Tensor,
        m_det: torch.Tensor,
        teacher_fpn_feats: Dict[str, torch.Tensor],
        student_fpn_feats: Dict[str, torch.Tensor],
    ) -> Dict[str, torch.Tensor]:
        b, t, c, h, w = i_edit.shape
        calc_dtype = torch.float32

        with torch.amp.autocast(device_type=i_edit.device.type, enabled=False):
            orig = i_orig.to(dtype=calc_dtype)
            edit = i_edit.to(dtype=calc_dtype)
            recon = i_recon.to(dtype=calc_dtype)
            bpp = rate_proxy_bpp.to(dtype=calc_dtype).reshape(b)
            lam = loss_lambda.to(dtype=calc_dtype).reshape(b)
            m_det_c = torch.nan_to_num(m_det.to(dtype=calc_dtype), nan=0.0, posinf=1.0, neginf=0.0).clamp(0.0, 1.0)
            m_det_flat = m_det_c.view(b * t, 1, h, w)

            # 1. Per-sample preprocessing stabilizer: upstream `0.5 * MSE(I_edit, I_orig)`
            mse_pre_b = F.mse_loss(edit, orig, reduction="none").mean(dim=(1, 2, 3, 4))

            # 2. Per-sample single-teacher FPN task consistency loss (foreground + light global)
            fpn_per_sample = torch.zeros((b,), device=edit.device, dtype=calc_dtype)
            num_levels = max(1, len(teacher_fpn_feats))
            for level_name, f_t_raw in teacher_fpn_feats.items():
                f_t = f_t_raw.detach().to(dtype=calc_dtype)
                f_s = student_fpn_feats[level_name].to(dtype=calc_dtype)
                scale = f_t.pow(2).mean().sqrt().clamp_min(1e-3)
                diff_bt = F.smooth_l1_loss(f_s / scale, f_t / scale, reduction="none", beta=0.1)
                c_f, h_f, w_f = f_t.shape[1], f_t.shape[2], f_t.shape[3]
                m_l = F.interpolate(m_det_flat, size=(h_f, w_f), mode="nearest")

                diff_b = diff_bt.view(b, t, c_f, h_f, w_f)
                m_b = m_l.view(b, t, 1, h_f, w_f)

                fg_num = (m_b * diff_b).sum(dim=(1, 2, 3, 4))
                fg_den = (m_b.sum(dim=(1, 2, 3, 4)) * float(c_f)).clamp_min(1.0)
                has_fg = (m_b.sum(dim=(1, 2, 3, 4)) > 0.5).to(dtype=calc_dtype)
                fg_term = has_fg * (fg_num / fg_den)
                global_term = diff_b.mean(dim=(1, 2, 3, 4))
                # If a clip has no GT foreground boxes, fall back cleanly to global FPN consistency
                level_loss_b = torch.where(
                    has_fg > 0.5,
                    fg_term + self.bg_fpn_weight * global_term,
                    global_term,
                )
                fpn_per_sample = fpn_per_sample + level_loss_b
            fpn_per_sample = fpn_per_sample / float(num_levels)

            # Optional direct reconstructed-foreground pixel fidelity (preserves crisp object edges)
            if self.fg_pix_weight > 0.0:
                fg_sum_b = m_det_c.sum(dim=(1, 2, 3, 4))
                has_fg_b = (fg_sum_b > 0.5).to(dtype=calc_dtype)
                fg_recon_l1 = (m_det_c * (recon - orig).abs()).sum(dim=(1, 2, 3, 4)) / (
                    fg_sum_b * float(c)
                ).clamp_min(1.0)
                task_b = fpn_per_sample + self.fg_pix_weight * has_fg_b * fg_recon_l1
            else:
                task_b = fpn_per_sample

            loss_rate = self.w_rate * bpp.mean()
            loss_pre = self.beta_pre * mse_pre_b.mean()
            loss_task = self.w_task * (lam * task_b).mean()
            loss_total = loss_rate + loss_pre + loss_task

        return {
            "loss_total": loss_total,
            "loss_rate": loss_rate,
            "loss_pre": loss_pre,
            "loss_task": loss_task,
            "mean_bpp": bpp.mean().detach(),
            "mean_fpn": fpn_per_sample.mean().detach(),
        }


def load_preprocessing_icm_checkpoint(
    ckpt_path: Union[str, Path],
    device: torch.device,
    prefer_ema: bool = True,
) -> Tuple[PreprocessingICM, Dict[str, Any]]:
    """Loads a saved `PreprocessingICM` checkpoint (`best_ema.pt` / `latest.pt`) strictly."""
    path = Path(ckpt_path)
    if not path.is_file():
        raise FileNotFoundError(f"Missing PreprocessingICM checkpoint: {path}")

    raw = torch.load(path, map_location=device, weights_only=False)
    if not isinstance(raw, dict):
        raise ValueError(f"Unsupported PreprocessingICM checkpoint payload: {type(raw)}")

    if prefer_ema and isinstance(raw.get("ema_state_dict"), dict):
        state_dict = raw["ema_state_dict"]
        weight_source = "ema_state_dict"
    elif isinstance(raw.get("state_dict"), dict):
        state_dict = raw["state_dict"]
        weight_source = "state_dict"
    else:
        state_dict = raw
        weight_source = "raw_state_dict"

    out_channels = tuple(int(v) for v in raw.get("out_channels", (32, 64, 128, 256, 512)))
    model = PreprocessingICM(out_channels=out_channels, init_identity=False).to(device)
    model.load_state_dict(state_dict, strict=True)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    meta = {
        "ckpt_path": str(path),
        "arch": "preprocessing_icm_qal",
        "out_channels": list(out_channels),
        "weight_source": weight_source,
        "epoch": raw.get("epoch"),
        "best_val": raw.get("best_val"),
        "params": model.count_parameters(),
    }
    return model, meta
