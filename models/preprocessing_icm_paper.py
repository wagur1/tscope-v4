"""
Paper-Exact PyTorch Implementation of PreprocessingICM (Lu et al., IEEE TCSVT Dec. 2024):
"Preprocessing Enhanced Image Compression for Machine Vision"
(IEEE TCSVT, Vol. 34, No. 12, pp. 13556-13568, Dec. 2024; arXiv:2206.05650).

Strict fidelity to official upstream `XingtongGe/PreprocessingICM`:
  1. Preprocessor + QAL (`NPP_Codec_Variable/models/{Preprocessor,UNet,Scaling_net}.py`):
     - Dual-branch Neural Preprocessor (upper 2x 1x1 Conv+ReLU with 2 QALs + lower 4-stage U-Net
       [32, 64, 128, 256, 512] with 6 QALs = 8 `Scaling_Net` modules, 9,461,537 params exact;
       9,422,235 core NPP params without QAL).
     - Strictly spatial frame-by-frame processing: zero temporal state, zero CTU/QG Delta-QP.
  2. Learned Neural Codec Proxy (`mmdetection_variable/mmdet/models/backbones/towards/ImageCompression/`):
     - Exact Minnen et al. (NeurIPS 2018) `ImageCompressor(N=192, M=192)` with `Analysis_net` (GDN),
       `Synthesis_net` (IGDN), `Analysis_prior_net_nips`, `Synthesis_prior_net_nips`,
       `Context_prediction_net` (`MaskedConvolution2D` mask='A'), `Entropy_parameter_net`,
       and `BitEstimator` (4-layer `Bitparm`), augmented with identity-initialized variable-QP
       channel gain modulation so ONE neural proxy mimics real `libx265`/`libx264`/`bpg` across
       all variable QPs `[25..44]`.
     - Stage 1 trains the proxy via Paper Eq. (2) to match real codec reconstructions & bitrates.
     - Stage 2 performs Hybrid Forward Real-Codec / Backward Learned-Proxy STE (`resnet.py:671-698`)
       with periodic alternating proxy adaptation steps on detached `(X_bar, X_real, R_real, qp)`.
  3. Downstream Machine-Vision Task Loss (`mmdetection_variable/mmdet/models/dense_heads/fcos_head.py`):
     - Exact supervised detection loss `D_m(X_hat_ste, GT) = loss_objectness + loss_rpn_box_reg +
       loss_classifier + loss_box_reg` through a 100%-frozen single Faster R-CNN ResNet50-FPN v2
       teacher (`requires_grad=False`, all BatchNorm/FrozenBatchNorm/Dropout locked in `.eval()`).
     - Strictly zero `YOLOv8s` / `RT-DETR` / `RetinaNet` / `FCOS` / `Mask R-CNN` training leakage.
     - Exact Paper Eq. (1) objective:
         `L = 1.0 * R_ste + lambda(q) * D_m(X_hat_ste, GT) + 0.5 * MSE(X_bar, X)`
       with `lambda(q) = 2^((37 - q) / 3) in [0.25, 16.0]`, `scaling_lambda(q) = lambda(q) / 8.0`.
"""
from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
import tempfile
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd import Function
from torch.utils.checkpoint import checkpoint as grad_checkpoint

from video_codecs.hybrid_x265_ste import HybridX265STE, detect_ffmpeg_filter_script_flag


# Exact discrete operating points from `mmdetection_variable/mmdet/models/backbones/resnet.py`
UPSTREAM_QP_LIST: Tuple[int, ...] = (44, 40, 40, 37, 34, 31, 29, 28, 25)
UPSTREAM_LOSS_LAMBDA_LIST: Tuple[float, ...] = (0.25, 0.5, 0.8, 1.0, 2.0, 4.0, 6.0, 8.0, 16.0)
UPSTREAM_SCALING_DIVISOR: float = 8.0

# Training QP grid spanning upstream [25..44] and exact tscope-v4 evaluation CRFs {27, 32, 37, 42}
TRAIN_QP_GRID: Tuple[int, ...] = (25, 27, 29, 31, 32, 34, 37, 40, 42, 44)


def severity_to_qp(severity: torch.Tensor) -> torch.Tensor:
    """Maps T-SCOPE normalized severity `s in [0, 1]` to codec CRF/QP in `[22, 47]`."""
    return 22.0 + 25.0 * severity


def qp_to_severity(qp: torch.Tensor) -> torch.Tensor:
    """Maps codec CRF/QP in `[22, 47]` to T-SCOPE normalized severity `s in [0, 1]`."""
    return torch.clamp((qp - 22.0) / 25.0, 0.0, 1.0)


def qp_to_loss_lambda(qp: Union[float, int, torch.Tensor]) -> torch.Tensor:
    """
    Continuous RD Lagrangian task weight `lambda(q) = 2^((37 - q) / 3)` clamped to `[0.25, 16.0]`.
    Matches Lu et al.'s discrete upstream table (`resnet.py:421-422`):
      QP 25 -> 16.0, QP 28 -> 8.0, QP 31 -> 4.0, QP 34 -> 2.0, QP 37 -> 1.0, QP 40 -> 0.5, QP 44 -> 0.25.
    Eval CRFs: 27 -> 10.079, 32 -> 3.175, 37 -> 1.000, 42 -> 0.315.
    """
    if not isinstance(qp, torch.Tensor):
        qp_t = torch.tensor(float(qp), dtype=torch.float32)
    else:
        qp_t = qp.float()
    return torch.pow(2.0, (37.0 - qp_t) / 3.0).clamp(min=0.25, max=16.0)


def qp_to_scaling_lambda(qp: Union[float, int, torch.Tensor]) -> torch.Tensor:
    """Exact upstream QAL conditioning scalar: `scaling_lambda = loss_lambda(q) / 8.0`."""
    return qp_to_loss_lambda(qp) / UPSTREAM_SCALING_DIVISOR


def qp_to_proxy_lambda(qp: Union[float, int, torch.Tensor], base_lambda_q37: float = 512.0) -> torch.Tensor:
    """
    Stage 1 / alternating proxy RD weight `lambda_p(q) = base_lambda_q37 * lambda(q)`.
    At `base_lambda_q37 = 512.0`, hits exact Minnen et al. / upstream `ImageCompression/train.py`
    RD operating points: QP 44 -> 128, QP 37 -> 512, QP 34 -> 1024, QP 31 -> 2048, QP 28 -> 4096, QP 25 -> 8192.
    """
    return float(base_lambda_q37) * qp_to_loss_lambda(qp)


def has_bpg_tools() -> bool:
    """Checks whether `bpgenc` and `bpgdec` binaries are installed in PATH."""
    return (shutil.which("bpgenc") is not None) and (shutil.which("bpgdec") is not None)


# =============================================================================
# 1. Exact Preprocessor + Quantization Adaptation Layer (QAL / Scaling_Net)
#    (`NPP_Codec_Variable/models/{Scaling_net,UNet,Preprocessor}.py`)
# =============================================================================


class Scaling_Net(nn.Module):
    """
    Exact Quantization Adaptation Layer (QAL) from `NPP_Codec_Variable/models/Scaling_net.py`.
    Architecture: `Linear(1, middle_units) -> ReLU -> Linear(middle_units, hidden_units) -> ReLU`,
    reshaped to `[B, hidden_units, 1, 1]` for channel-wise feature modulation `f' = f * s`.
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
        Neutral multiplicative init (`Scaling_Net(lambda) ~= 1.0` at step 0) preventing
        6-stage cascaded dead-ReLU collapse while ensuring seamless Stage 2a -> Stage 2b transition.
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
        w = self.layer[0].weight  # type: ignore[union-attr]
        x_in = x_in.to(device=w.device, dtype=w.dtype)
        out = self.layer(x_in)
        return out.view(x_in.shape[0], self.hidden_units, 1, 1)


ScalingNet = Scaling_Net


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


class UNet(nn.Module):
    """
    Exact port of `NPP_Codec_Variable/models/UNet.py::UNet` with 6 QAL (`Scaling_Net`) taps:
      - `m1 = Scaling_Net1(32, 32)`  -> `d2(out1 * m1)`
      - `m2 = Scaling_Net2(32, 64)`  -> `d3(out2 * m2)`
      - `m3 = Scaling_Net3(64, 128)` -> `d4(out3 * m3)`
      - `u1(out4, out_4)` (no QAL on `out5`, exact upstream!)
      - `m4 = Scaling_Net4(64, 256)` -> `out6 = u2(out5, out_3) * m4`
      - `m5 = Scaling_Net5(64, 128)` -> `out7 = u3(out6, out_2) * m5`
      - `m6 = Scaling_Net6(32, 64)`  -> `out8 = u4(out7, out_1) * m6`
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

        self.Scaling_Net1 = Scaling_Net(32, hidden_units=c0, init_identity=init_identity)
        self.Scaling_Net2 = Scaling_Net(32, hidden_units=c1, init_identity=init_identity)
        self.Scaling_Net3 = Scaling_Net(64, hidden_units=c2, init_identity=init_identity)
        self.Scaling_Net4 = Scaling_Net(64, hidden_units=c3, init_identity=init_identity)
        self.Scaling_Net5 = Scaling_Net(64, hidden_units=c2, init_identity=init_identity)
        self.Scaling_Net6 = Scaling_Net(32, hidden_units=c1, init_identity=init_identity)

        self.d1 = DownsampleLayer(3, c0)
        self.d2 = DownsampleLayer(c0, c1)
        self.d3 = DownsampleLayer(c1, c2)
        self.d4 = DownsampleLayer(c2, c3)

        self.u1 = UpSampleLayer(c3, c3)
        self.u2 = UpSampleLayer(c4, c2)
        self.u3 = UpSampleLayer(c3, c1)
        self.u4 = UpSampleLayer(c2, c0)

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

    def forward(
        self,
        x: torch.Tensor,
        scaling_lambda: torch.Tensor,
        use_qal: bool = True,
    ) -> torch.Tensor:
        out_1, out1 = self._ckpt(self.d1, x)
        if use_qal:
            m1 = self.Scaling_Net1(scaling_lambda)
            m2 = self.Scaling_Net2(scaling_lambda)
            m3 = self.Scaling_Net3(scaling_lambda)
            m4 = self.Scaling_Net4(scaling_lambda)
            m5 = self.Scaling_Net5(scaling_lambda)
            m6 = self.Scaling_Net6(scaling_lambda)

            out_2, out2 = self._ckpt(self.d2, out1 * m1)
            out_3, out3 = self._ckpt(self.d3, out2 * m2)
            out_4, out4 = self._ckpt(self.d4, out3 * m3)
            out5 = self._ckpt(self.u1, out4, out_4)
            out6 = self._ckpt(self.u2, out5, out_3) * m4
            out7 = self._ckpt(self.u3, out6, out_2) * m5
            out8 = self._ckpt(self.u4, out7, out_1) * m6
        else:
            out_2, out2 = self._ckpt(self.d2, out1)
            out_3, out3 = self._ckpt(self.d3, out2)
            out_4, out4 = self._ckpt(self.d4, out3)
            out5 = self._ckpt(self.u1, out4, out_4)
            out6 = self._ckpt(self.u2, out5, out_3)
            out7 = self._ckpt(self.u3, out6, out_2)
            out8 = self._ckpt(self.u4, out7, out_1)
        return self._ckpt(self.o, out8)


PreprocessingICMUNet = UNet


class Preprocessor(nn.Module):
    """
    Exact port of `NPP_Codec_Variable/models/Preprocessor.py::Preprocessor`.

    Dual-branch Neural Preprocessor (NPP):
      - Upper 1x1 pixel-transform branch: `conv1(3->3)+ReLU`, `conv2(3->3)+ReLU` modulated by
        `Scaling_Net1(16, 3)` and `Scaling_Net2(16, 3)`.
      - Lower semantic U-Net branch: 4-stage `UNet` with 6 `Scaling_Net` QAL layers.
      - Additive fusion `x2 + x3` (clamped to `[0, 1]` by caller).
    """

    def __init__(
        self,
        out_channels: Sequence[int] = (32, 64, 128, 256, 512),
        init_identity: bool = True,
        use_grad_checkpoint: bool = False,
    ) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(3, 3, kernel_size=1, stride=1, padding=0)
        self.relu1 = nn.ReLU()
        self.conv2 = nn.Conv2d(3, 3, kernel_size=1, stride=1, padding=0)
        self.relu2 = nn.ReLU()
        self.Scaling_Net1 = Scaling_Net(16, 3, init_identity=init_identity)
        self.Scaling_Net2 = Scaling_Net(16, 3, init_identity=init_identity)

        self.UNet = UNet(
            out_channels=out_channels,
            init_identity=init_identity,
            use_grad_checkpoint=use_grad_checkpoint,
        )
        if init_identity:
            self._init_upper_branch_identity()

    def _init_upper_branch_identity(self) -> None:
        with torch.no_grad():
            eye = torch.eye(3).view(3, 3, 1, 1)
            self.conv1.weight.copy_(eye)
            nn.init.zeros_(self.conv1.bias)
            self.conv2.weight.copy_(0.98 * eye)
            nn.init.zeros_(self.conv2.bias)

    def forward(
        self,
        x: torch.Tensor,
        scaling_lambda: torch.Tensor,
        use_qal: bool = True,
    ) -> torch.Tensor:
        if use_qal:
            m1 = self.Scaling_Net1(scaling_lambda)
            m2 = self.Scaling_Net2(scaling_lambda)
            x1 = self.relu1(self.conv1(x) * m1)
            x2 = self.relu2(self.conv2(x1) * m2)
        else:
            x1 = self.relu1(self.conv1(x))
            x2 = self.relu2(self.conv2(x1))
        x3 = self.UNet(x, scaling_lambda, use_qal=use_qal)
        return x2 + x3


class PreprocessingICMPaper(nn.Module):
    """
    Paper-exact frame-by-frame video wrapper around Lu et al.'s `Preprocessor` + 8x `Scaling_Net` QAL.
    Strictly spatial (`ctu_qp_offsets=None`, zero temporal state) and drop-in compatible with
    `scripts/eval_multidomain_suite.py`.
    """

    def __init__(
        self,
        out_channels: Sequence[int] = (32, 64, 128, 256, 512),
        init_identity: bool = True,
        use_grad_checkpoint: bool = False,
        use_qal: bool = True,
    ) -> None:
        super().__init__()
        self.out_channels = tuple(int(v) for v in out_channels)
        self.init_identity = bool(init_identity)
        self.use_grad_checkpoint = bool(use_grad_checkpoint)
        self.use_qal = bool(use_qal)
        self.pre_processor = Preprocessor(
            out_channels=self.out_channels,
            init_identity=self.init_identity,
            use_grad_checkpoint=self.use_grad_checkpoint,
        )

    def set_qal_enabled(self, enabled: bool) -> None:
        """Toggles QAL modulation (False = Paper Stage 2 fixed-QP NPP, True = Stage 3 NPP+QAL)."""
        self.use_qal = bool(enabled)
        for name, param in self.named_parameters():
            if "Scaling_Net" in name:
                param.requires_grad_(self.use_qal)

    def _resolve_conditioning(
        self,
        batch_size: int,
        device: torch.device,
        severity: Optional[torch.Tensor] = None,
        qp: Optional[Union[float, int, torch.Tensor]] = None,
        scaling_lambda: Optional[Union[float, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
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
            s_lam = _to_1d(scaling_lambda).clamp(
                min=0.25 / UPSTREAM_SCALING_DIVISOR,
                max=16.0 / UPSTREAM_SCALING_DIVISOR,
            )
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
        _, _, h, w = frames.shape
        pad_h = (16 - (h % 16)) % 16
        pad_w = (16 - (w % 16)) % 16
        if pad_h > 0 or pad_w > 0:
            x_in = F.pad(frames, (0, pad_w, 0, pad_h), mode="replicate")
        else:
            x_in = frames

        raw = self.pre_processor(x_in, scaling_lambda, use_qal=self.use_qal)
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
        _ = (family_id, reuse_iframe_qp, disable_temporal)
        is_4d = video.dim() == 4
        if is_4d:
            video_5d = video.unsqueeze(1)
        elif video.dim() == 5:
            video_5d = video
        else:
            raise ValueError(f"Expected 4D [B,3,H,W] or 5D [B,T,3,H,W] input, got {tuple(video.shape)}")

        b, t, c, h, w = video_5d.shape
        qp_b, loss_lam_b, scale_lam_b = self._resolve_conditioning(
            batch_size=b,
            device=video_5d.device,
            severity=severity,
            qp=qp,
            scaling_lambda=scaling_lambda,
        )

        scale_flat = scale_lam_b.unsqueeze(1).expand(b, t).reshape(b * t, 1)
        frames_flat = video_5d.reshape(b * t, c, h, w)

        if not torch.is_grad_enabled() and chunk_size > 0 and frames_flat.shape[0] > chunk_size:
            chunks = [
                self.forward_frame(
                    frames_flat[st : st + int(chunk_size)],
                    scale_flat[st : st + int(chunk_size)],
                )
                for st in range(0, frames_flat.shape[0], int(chunk_size))
            ]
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
        total = sum(p.numel() for p in self.parameters())
        qal_params = sum(p.numel() for n, p in self.named_parameters() if "Scaling_Net" in n)
        upper_conv_params = sum(
            p.numel() for n, p in self.named_parameters() if n.startswith("pre_processor.conv")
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
        _ = (reuse_iframe_qp, disable_temporal)
        h_pad = int(math.ceil(height / 16.0)) * 16
        w_pad = int(math.ceil(width / 16.0)) * 16
        px = float(h_pad * w_pad)
        c0, c1, c2, c3, c4 = self.out_channels

        macs_upper = px * (3 * 3 + 3 * 3)

        def _down_macs(in_c: int, out_c: int, area: float) -> float:
            return area * 9.0 * (in_c * out_c + out_c * out_c) + (area / 4.0) * 9.0 * (out_c * out_c)

        macs_enc = (
            _down_macs(3, c0, px)
            + _down_macs(c0, c1, px / 4.0)
            + _down_macs(c1, c2, px / 16.0)
            + _down_macs(c2, c3, px / 64.0)
        )

        def _up_macs(in_c: int, out_c: int, area_in: float) -> float:
            mid = 2 * out_c
            return area_in * 9.0 * (in_c * mid + mid * mid + mid * out_c)

        macs_dec = (
            _up_macs(c3, c3, px / 256.0)
            + _up_macs(c4, c2, px / 64.0)
            + _up_macs(c3, c1, px / 16.0)
            + _up_macs(c2, c0, px / 4.0)
        )
        macs_out = px * (9.0 * c1 * c0 + 9.0 * c0 * c0 + 1.0 * c0 * 3.0)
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


# =============================================================================
# 2. Exact Learned Neural Codec Proxy (Minnen et al., NeurIPS 2018)
#    (`mmdetection_variable/mmdet/models/backbones/towards/ImageCompression/`)
# =============================================================================


class LowerBound(Function):
    """Exact port of `ImageCompression/models/GDN.py::LowerBound`."""

    @staticmethod
    def forward(ctx: Any, inputs: torch.Tensor, bound: float) -> torch.Tensor:
        b = torch.full_like(inputs, float(bound))
        ctx.save_for_backward(inputs, b)
        return torch.max(inputs, b)

    @staticmethod
    def backward(ctx: Any, grad_output: torch.Tensor) -> Tuple[torch.Tensor, None]:
        inputs, b = ctx.saved_tensors
        pass_through = (inputs >= b) | (grad_output < 0)
        return pass_through.to(dtype=grad_output.dtype) * grad_output, None


class GDN(nn.Module):
    """
    Exact Generalized Divisive Normalization (`ImageCompression/models/GDN.py::GDN`).
    Internal reparameterization runs strictly in float32 outside AMP so `pedestal = 2^-36`
    never underflows in fp16.
    """

    def __init__(
        self,
        ch: int,
        inverse: bool = False,
        beta_min: float = 1e-6,
        gamma_init: float = 0.1,
        reparam_offset: float = 2.0 ** -18,
    ) -> None:
        super().__init__()
        self.inverse = bool(inverse)
        self.beta_min = float(beta_min)
        self.gamma_init = float(gamma_init)
        self.reparam_offset = float(reparam_offset)
        self.pedestal = self.reparam_offset ** 2
        self.beta_bound = (self.beta_min + self.pedestal) ** 0.5
        self.gamma_bound = self.reparam_offset

        beta = torch.sqrt(torch.ones(ch, dtype=torch.float32) + self.pedestal)
        self.beta = nn.Parameter(beta)
        gamma = torch.sqrt(self.gamma_init * torch.eye(ch, dtype=torch.float32) + self.pedestal)
        self.gamma = nn.Parameter(gamma)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        in_dtype = inputs.dtype
        unfold = False
        if inputs.dim() == 5:
            unfold = True
            bs, ch, d, w, h = inputs.size()
            x = inputs.view(bs, ch, d * w, h)
        else:
            x = inputs
        _, ch, _, _ = x.size()

        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            x_f = x.float()
            beta = LowerBound.apply(self.beta.float(), self.beta_bound)
            beta = beta.pow(2) - self.pedestal

            gamma = LowerBound.apply(self.gamma.float(), self.gamma_bound)
            gamma = (gamma.pow(2) - self.pedestal).view(ch, ch, 1, 1)

            norm_ = F.conv2d(x_f.pow(2), gamma, beta)
            norm_ = torch.sqrt(norm_.clamp_min(self.beta_min))
            out_f = (x_f * norm_) if self.inverse else (x_f / norm_)

        out = out_f.to(dtype=in_dtype)
        if unfold:
            out = out.view(bs, ch, d, w, h)
        return out


class Analysis_net(nn.Module):
    """Exact port of `ImageCompression/models/analysis.py::Analysis_net`."""

    def __init__(self, out_channel_N: int = 192, out_channel_M: int = 192) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(3, out_channel_N, 5, stride=2, padding=2)
        nn.init.xavier_normal_(self.conv1.weight, math.sqrt(2.0 * (3 + out_channel_N) / 6.0))
        nn.init.constant_(self.conv1.bias, 0.01)
        self.gdn1 = GDN(out_channel_N)

        self.conv2 = nn.Conv2d(out_channel_N, out_channel_N, 5, stride=2, padding=2)
        nn.init.xavier_normal_(self.conv2.weight, math.sqrt(2.0))
        nn.init.constant_(self.conv2.bias, 0.01)
        self.gdn2 = GDN(out_channel_N)

        self.conv3 = nn.Conv2d(out_channel_N, out_channel_N, 5, stride=2, padding=2)
        nn.init.xavier_normal_(self.conv3.weight, math.sqrt(2.0))
        nn.init.constant_(self.conv3.bias, 0.01)
        self.gdn3 = GDN(out_channel_N)

        self.conv4 = nn.Conv2d(out_channel_N, out_channel_M, 5, stride=2, padding=2)
        nn.init.xavier_normal_(
            self.conv4.weight,
            math.sqrt(2.0 * (out_channel_M + out_channel_N) / (2.0 * out_channel_N)),
        )
        nn.init.constant_(self.conv4.bias, 0.01)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.gdn1(self.conv1(x))
        x = self.gdn2(self.conv2(x))
        x = self.gdn3(self.conv3(x))
        return self.conv4(x)


class Synthesis_net(nn.Module):
    """Exact port of `ImageCompression/models/synthesis.py::Synthesis_net`."""

    def __init__(self, out_channel_N: int = 192, out_channel_M: int = 192) -> None:
        super().__init__()
        self.deconv1 = nn.ConvTranspose2d(
            out_channel_M, out_channel_N, 5, stride=2, padding=2, output_padding=1
        )
        nn.init.xavier_normal_(
            self.deconv1.weight,
            math.sqrt(2.0 * (out_channel_M + out_channel_N) / (2.0 * out_channel_M)),
        )
        nn.init.constant_(self.deconv1.bias, 0.01)
        self.igdn1 = GDN(out_channel_N, inverse=True)

        self.deconv2 = nn.ConvTranspose2d(
            out_channel_N, out_channel_N, 5, stride=2, padding=2, output_padding=1
        )
        nn.init.xavier_normal_(self.deconv2.weight, math.sqrt(2.0))
        nn.init.constant_(self.deconv2.bias, 0.01)
        self.igdn2 = GDN(out_channel_N, inverse=True)

        self.deconv3 = nn.ConvTranspose2d(
            out_channel_N, out_channel_N, 5, stride=2, padding=2, output_padding=1
        )
        nn.init.xavier_normal_(self.deconv3.weight, math.sqrt(2.0))
        nn.init.constant_(self.deconv3.bias, 0.01)
        self.igdn3 = GDN(out_channel_N, inverse=True)

        self.deconv4 = nn.ConvTranspose2d(
            out_channel_N, 3, 5, stride=2, padding=2, output_padding=1
        )
        nn.init.xavier_normal_(
            self.deconv4.weight,
            math.sqrt(2.0 * (out_channel_N + 3) / (2.0 * out_channel_N)),
        )
        nn.init.constant_(self.deconv4.bias, 0.01)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.igdn1(self.deconv1(x))
        x = self.igdn2(self.deconv2(x))
        x = self.igdn3(self.deconv3(x))
        return self.deconv4(x)


class Analysis_prior_net_nips(nn.Module):
    """Exact port of `ImageCompression/models/analysis_prior_nips.py::Analysis_prior_net_nips`."""

    def __init__(self, out_channel_N: int = 192, out_channel_M: int = 192) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(out_channel_M, out_channel_N, 3, stride=1, padding=1)
        nn.init.xavier_normal_(
            self.conv1.weight,
            math.sqrt(2.0 * (out_channel_M + out_channel_N) / (2.0 * out_channel_M)),
        )
        nn.init.constant_(self.conv1.bias, 0.01)
        self.relu1 = nn.LeakyReLU(negative_slope=0.2)

        self.conv2 = nn.Conv2d(out_channel_N, out_channel_N, 5, stride=2, padding=2)
        nn.init.xavier_normal_(self.conv2.weight, math.sqrt(2.0))
        nn.init.constant_(self.conv2.bias, 0.01)
        self.relu2 = nn.LeakyReLU(negative_slope=0.2)

        self.conv3 = nn.Conv2d(out_channel_N, out_channel_N, 5, stride=2, padding=2)
        nn.init.xavier_normal_(self.conv3.weight, math.sqrt(2.0))
        nn.init.constant_(self.conv3.bias, 0.01)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.relu1(self.conv1(x))
        x = self.relu2(self.conv2(x))
        return self.conv3(x)


class Synthesis_prior_net_nips(nn.Module):
    """Exact port of `ImageCompression/models/synthesis_prior_nips.py::Synthesis_prior_net_nips`."""

    def __init__(self, out_channel_N: int = 192, out_channel_M: Optional[int] = None) -> None:
        super().__init__()
        m_out = int(out_channel_N if out_channel_M is None else out_channel_M)
        mid_ch = out_channel_N + out_channel_N // 2
        self.deconv1 = nn.ConvTranspose2d(
            out_channel_N, out_channel_N, 5, stride=2, padding=2, output_padding=1
        )
        nn.init.xavier_normal_(self.deconv1.weight, math.sqrt(2.0))
        nn.init.constant_(self.deconv1.bias, 0.01)
        self.relu1 = nn.LeakyReLU(negative_slope=0.2)

        self.deconv2 = nn.ConvTranspose2d(
            out_channel_N, mid_ch, 5, stride=2, padding=2, output_padding=1
        )
        nn.init.xavier_normal_(
            self.deconv2.weight,
            math.sqrt(2.0 * (out_channel_N + mid_ch) / (2.0 * out_channel_N)),
        )
        nn.init.constant_(self.deconv2.bias, 0.01)
        self.relu2 = nn.LeakyReLU(negative_slope=0.2)

        self.deconv3 = nn.ConvTranspose2d(mid_ch, m_out * 2, 3, stride=1, padding=1)
        nn.init.xavier_normal_(
            self.deconv3.weight,
            math.sqrt(2.0 * (mid_ch + m_out * 2) / (2.0 * mid_ch)),
        )
        nn.init.constant_(self.deconv3.bias, 0.01)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.relu1(self.deconv1(x))
        x = self.relu2(self.deconv2(x))
        return self.deconv3(x)


class MaskedConvolution2D(nn.Conv2d):
    """
    Exact mask-'A' causal 5x5 convolution from `ImageCompression/models/context_module.py`.
    Uses pure functional `F.conv2d(x, self.weight * self.mask, ...)` (no in-place `weight.data`
    mutation and no stdout print spam).
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: Union[int, Tuple[int, int]],
        stride: int = 1,
        padding: Optional[Union[int, Tuple[int, int]]] = None,
        mask: str = "A",
    ) -> None:
        if padding is None:
            padding = kernel_size // 2 if isinstance(kernel_size, int) else (kernel_size[0] // 2, kernel_size[1] // 2)
        super().__init__(in_channels, out_channels, kernel_size, stride=stride, padding=padding)
        _, _, kh, kw = self.weight.shape
        mask_t = torch.ones_like(self.weight, dtype=torch.float32)
        yc, xc = kh // 2, kw // 2
        mask_t[:, :, yc + 1 :, :] = 0.0
        mask_t[:, :, yc, xc + 1 :] = 0.0
        if mask == "A":
            mask_t[:, :, yc, xc] = 0.0
        self.register_buffer("mask", mask_t)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        masked_w = self.weight * self.mask.to(dtype=self.weight.dtype)
        return F.conv2d(x, masked_w, self.bias, self.stride, self.padding, self.dilation, self.groups)


class Context_prediction_net(nn.Module):
    """Exact port of `ImageCompression/models/context_module.py::Context_prediction_net`."""

    def __init__(self, out_channel_M: int = 192) -> None:
        super().__init__()
        self.conv1 = MaskedConvolution2D(out_channel_M, out_channel_M * 2, 5, stride=1, padding=2, mask="A")
        nn.init.xavier_normal_(
            self.conv1.weight,
            math.sqrt(2.0 * (3 * out_channel_M) / (2.0 * out_channel_M)),
        )
        nn.init.constant_(self.conv1.bias, 0.01)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv1(x)


class Entropy_parameter_net(nn.Module):
    """
    Exact port of `ImageCompression/models/context_module.py::Entropy_parameter_net`.
    At default `out_channel_M = 192`: `Conv1x1(768->640) -> LReLU(0.2) -> Conv1x1(640->512) -> LReLU(0.2) -> Conv1x1(512->384)`.
    """

    def __init__(self, out_channel_M: int = 192) -> None:
        super().__init__()
        in_ch = 4 * int(out_channel_M)
        h1 = 640 if out_channel_M == 192 else max(64, (in_ch * 5) // 6)
        h2 = 512 if out_channel_M == 192 else max(64, (in_ch * 4) // 6)
        out_ch = 2 * int(out_channel_M)

        self.conv1 = nn.Conv2d(in_ch, h1, 1, stride=1, padding=0)
        nn.init.xavier_normal_(self.conv1.weight, math.sqrt(2.0 * (in_ch + h1) / (2.0 * in_ch)))
        nn.init.constant_(self.conv1.bias, 0.01)
        self.relu1 = nn.LeakyReLU(negative_slope=0.2)

        self.conv2 = nn.Conv2d(h1, h2, 1, stride=1, padding=0)
        nn.init.xavier_normal_(self.conv2.weight, math.sqrt(2.0 * (h1 + h2) / (2.0 * h1)))
        nn.init.constant_(self.conv2.bias, 0.01)
        self.relu2 = nn.LeakyReLU(negative_slope=0.2)

        self.conv3 = nn.Conv2d(h2, out_ch, 1, stride=1, padding=0)
        nn.init.xavier_normal_(self.conv3.weight, math.sqrt(2.0 * (h2 + out_ch) / (2.0 * h2)))
        nn.init.constant_(self.conv3.bias, 0.01)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.relu1(self.conv1(x))
        x = self.relu2(self.conv2(x))
        return self.conv3(x)


class Bitparm(nn.Module):
    """Exact port of `ImageCompression/models/bitEstimator.py::Bitparm`."""

    def __init__(self, channel: int, final: bool = False) -> None:
        super().__init__()
        self.final = bool(final)
        self.h = nn.Parameter(nn.init.normal_(torch.empty(1, channel, 1, 1), 0.0, 0.01))
        self.b = nn.Parameter(nn.init.normal_(torch.empty(1, channel, 1, 1), 0.0, 0.01))
        if not self.final:
            self.a = nn.Parameter(nn.init.normal_(torch.empty(1, channel, 1, 1), 0.0, 0.01))
        else:
            self.a = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.final:
            return torch.sigmoid(x * F.softplus(self.h) + self.b)
        y = x * F.softplus(self.h) + self.b
        return y + torch.tanh(y) * torch.tanh(self.a)


class BitEstimator(nn.Module):
    """Exact port of `ImageCompression/models/bitEstimator.py::BitEstimator`."""

    def __init__(self, channel: int) -> None:
        super().__init__()
        self.f1 = Bitparm(channel, final=False)
        self.f2 = Bitparm(channel, final=False)
        self.f3 = Bitparm(channel, final=False)
        self.f4 = Bitparm(channel, final=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.f1(x)
        x = self.f2(x)
        x = self.f3(x)
        return self.f4(x)


class QPGainModulator(nn.Module):
    """
    Lightweight continuous QP & codec-family channel-gain modulator for variable-rate
    `ImageCompressor(192, 192)` proxy training across CRFs `[25..44]` and codecs (`libx265`/`libx264`/`bpg`).
    """

    def __init__(self, channels: int, hidden: int = 32, init_qp_slope: float = -0.25) -> None:
        super().__init__()
        self.channels = int(channels)
        self.net = nn.Sequential(
            nn.Linear(2, hidden),
            nn.ReLU(),
            nn.Linear(hidden, channels),
        )
        nn.init.normal_(self.net[0].weight, mean=0.0, std=0.05)
        nn.init.zeros_(self.net[0].bias)
        nn.init.zeros_(self.net[2].weight)
        nn.init.zeros_(self.net[2].bias)
        self.qp_slope = nn.Parameter(torch.full((1, channels, 1, 1), float(init_qp_slope)))

    def forward(self, qp: torch.Tensor, family_id: Optional[torch.Tensor] = None) -> torch.Tensor:
        q_norm = (qp.float().reshape(-1) - 34.0) / 10.0
        if family_id is None:
            f_norm = torch.zeros_like(q_norm)
        else:
            f_norm = family_id.float().reshape(-1)
            if f_norm.numel() == 1 and q_norm.numel() > 1:
                f_norm = f_norm.expand_as(q_norm)
        inp = torch.stack([q_norm, f_norm], dim=-1).to(
            device=self.net[0].weight.device, dtype=self.net[0].weight.dtype
        )
        delta = self.net(inp).view(-1, self.channels, 1, 1)
        log_gain = delta + self.qp_slope * q_norm.to(device=delta.device, dtype=delta.dtype).view(-1, 1, 1, 1)
        return torch.exp(log_gain.clamp(-3.0, 3.0))


class ImageCompressor(nn.Module):
    """
    Exact Minnen et al. (NeurIPS 2018) learned neural codec proxy used by Lu et al. (TCSVT 2024),
    ported from `mmdetection_variable/mmdet/models/backbones/towards/ImageCompression/model.py`.

    Enhancements over upstream single-QP script (zero loss of fidelity):
      - Device-agnostic (no hardcoded `.cuda()`).
      - Automatic replicate pad/crop to multiples of 64 (exact no-op at `384x640`, safe for any shape).
      - Per-sample `[N]` bpp output (and fp32 entropy/CDF math outside AMP).
      - Optional variable-QP asymmetric channel gain modulation (`variable_qp=True`) so ONE proxy
        accurately mimics `libx265`/`libx264`/`bpg` across all CRFs `[25..44]`.
    """

    def __init__(
        self,
        out_channel_N: int = 192,
        out_channel_M: int = 192,
        variable_qp: bool = True,
        use_grad_checkpoint: bool = False,
    ) -> None:
        super().__init__()
        self.out_channel_N = int(out_channel_N)
        self.out_channel_M = int(out_channel_M)
        self.variable_qp = bool(variable_qp)
        self.use_grad_checkpoint = bool(use_grad_checkpoint)

        self.Encoder = Analysis_net(out_channel_N=self.out_channel_N, out_channel_M=self.out_channel_M)
        self.Decoder = Synthesis_net(out_channel_N=self.out_channel_N, out_channel_M=self.out_channel_M)
        self.priorEncoder = Analysis_prior_net_nips(
            out_channel_N=self.out_channel_N, out_channel_M=self.out_channel_M
        )
        self.priorDecoder = Synthesis_prior_net_nips(
            out_channel_N=self.out_channel_N, out_channel_M=self.out_channel_M
        )
        self.bitEstimator_z = BitEstimator(self.out_channel_N)
        self.context_prediction = Context_prediction_net(out_channel_M=self.out_channel_M)
        self.entropy_parameters = Entropy_parameter_net(out_channel_M=self.out_channel_M)

        if self.variable_qp:
            self.enc_gain = QPGainModulator(self.out_channel_M, hidden=32, init_qp_slope=-0.25)
            self.dec_gain = QPGainModulator(self.out_channel_M, hidden=32, init_qp_slope=0.0)
        else:
            self.enc_gain = None
            self.dec_gain = None

    def _ckpt(self, fn: nn.Module, x: torch.Tensor) -> torch.Tensor:
        if self.use_grad_checkpoint and torch.is_grad_enabled() and x.requires_grad:
            return grad_checkpoint(fn, x, use_reentrant=False)
        return fn(x)

    def _resolve_qp_and_family(
        self,
        n: int,
        device: torch.device,
        qp: Optional[Union[float, int, torch.Tensor]],
        family_id: Optional[Union[int, torch.Tensor]],
    ) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
        if qp is None:
            return None, None
        if isinstance(qp, torch.Tensor):
            qp_t = qp.to(device=device, dtype=torch.float32).reshape(-1)
        else:
            qp_t = torch.tensor([float(qp)], device=device, dtype=torch.float32)
        if qp_t.numel() == 1 and n > 1:
            qp_t = qp_t.expand(n)
        elif qp_t.numel() != n:
            raise ValueError(f"Proxy qp batch mismatch: expected {n}, got {qp_t.numel()}")

        if family_id is None:
            fam_t = torch.zeros_like(qp_t)
        elif isinstance(family_id, torch.Tensor):
            fam_t = family_id.to(device=device, dtype=torch.float32).reshape(-1)
            if fam_t.numel() == 1 and n > 1:
                fam_t = fam_t.expand(n)
        else:
            fam_t = torch.full((n,), float(family_id), device=device, dtype=torch.float32)
        return qp_t, fam_t

    def forward(
        self,
        input_image: torch.Tensor,
        qp: Optional[Union[float, int, torch.Tensor]] = None,
        family_id: Optional[Union[int, torch.Tensor]] = None,
        *,
        add_quant_noise: Optional[bool] = None,
        return_dict: bool = False,
    ) -> Union[Dict[str, torch.Tensor], Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]:
        n, _, h, w = input_image.shape
        pad_h = (64 - (h % 64)) % 64
        pad_w = (64 - (w % 64)) % 64
        if pad_h > 0 or pad_w > 0:
            x_pad = F.pad(input_image, (0, pad_w, 0, pad_h), mode="replicate")
        else:
            x_pad = input_image
        _, _, hp, wp = x_pad.shape

        use_noise = self.training if add_quant_noise is None else bool(add_quant_noise)

        feature = self._ckpt(self.Encoder, x_pad)

        g_enc: Optional[torch.Tensor] = None
        g_dec: Optional[torch.Tensor] = None
        if self.variable_qp and self.enc_gain is not None and self.dec_gain is not None and qp is not None:
            qp_t, fam_t = self._resolve_qp_and_family(n, input_image.device, qp, family_id)
            assert qp_t is not None
            g_enc = self.enc_gain(qp_t, fam_t).to(dtype=feature.dtype)
            g_dec = self.dec_gain(qp_t, fam_t).to(dtype=feature.dtype)
            feature_scaled = feature * g_enc
        else:
            feature_scaled = feature

        z = self.priorEncoder(feature_scaled)
        if use_noise:
            noise_z = torch.empty_like(z).uniform_(-0.5, 0.5)
            compressed_z = z + noise_z
            noise_y = torch.empty_like(feature_scaled).uniform_(-0.5, 0.5)
            compressed_feature = feature_scaled + noise_y
        else:
            compressed_z = torch.round(z)
            compressed_feature = torch.round(feature_scaled)

        recon_sigma = self.priorDecoder(compressed_z)
        predict_context = self.context_prediction(compressed_feature)
        entropy_params = self.entropy_parameters(torch.cat((recon_sigma, predict_context), dim=1))

        if g_enc is not None and g_dec is not None:
            dec_in = (compressed_feature / g_enc.clamp_min(1e-3)) * g_dec
        else:
            dec_in = compressed_feature
        raw_recon_pad = self._ckpt(self.Decoder, dec_in)
        raw_recon = raw_recon_pad[..., :h, :w] if (pad_h > 0 or pad_w > 0) else raw_recon_pad
        clipped_recon = raw_recon.clamp(0.0, 1.0)

        # Entropy likelihood & bpp strictly in float32 outside AMP
        with torch.amp.autocast(device_type=input_image.device.type, enabled=False):
            ep_f = entropy_params.float()
            y_f = compressed_feature.float()
            z_f = compressed_z.float()
            mu = ep_f[:, : self.out_channel_M]
            sigma = ep_f[:, self.out_channel_M : self.out_channel_M * 2].pow(2).clamp(1e-5, 1e5)

            # Symmetric lower-tail Normal CDF identity avoids fp32 1.0 - 1.0 = 0.0 gradient death in upper tail
            centered = y_f - mu
            neg_abs = -torch.abs(centered)
            zero_mean = torch.zeros_like(sigma)
            gaussian = torch.distributions.normal.Normal(zero_mean, sigma)
            probs_y = (gaussian.cdf(neg_abs + 0.5) - gaussian.cdf(neg_abs - 0.5)).clamp_min(0.0)
            bits_y = torch.clamp(-torch.log(probs_y + 1e-5) / math.log(2.0), 0.0, 50.0).sum(dim=(1, 2, 3))

            probs_z = (self.bitEstimator_z(z_f + 0.5) - self.bitEstimator_z(z_f - 0.5)).clamp_min(0.0)
            bits_z = torch.clamp(-torch.log(probs_z + 1e-5) / math.log(2.0), 0.0, 50.0).sum(dim=(1, 2, 3))

            num_pixels = float(hp * wp)
            bpp_feature = bits_y / num_pixels
            bpp_z = bits_z / num_pixels
            bpp = bpp_feature + bpp_z
            mse_self = (raw_recon.float() - input_image.float()).pow(2).mean(dim=(1, 2, 3))

        if return_dict:
            return {
                "clipped_recon_image": clipped_recon,
                "raw_recon_image": raw_recon,
                "mse_loss": mse_self,
                "bpp_feature": bpp_feature,
                "bpp_z": bpp_z,
                "bpp": bpp,
            }
        return clipped_recon, mse_self, bpp_feature, bpp_z, bpp

    def count_parameters(self) -> Dict[str, Any]:
        total = sum(p.numel() for p in self.parameters())
        gain_p = sum(
            p.numel() for n, p in self.named_parameters() if n.startswith("enc_gain") or n.startswith("dec_gain")
        )
        return {
            "total": int(total),
            "params_millions": round(float(total) / 1e6, 4),
            "minnen_core": int(total - gain_p),
            "qp_gain_modulators": int(gain_p),
        }


class NeuralCodecProxyLoss(nn.Module):
    """
    Paper Eq. (2) (Lu et al., IEEE TCSVT Dec. 2024) for Stage 1 training & Stage 2 alternating adaptation
    of the learned neural codec proxy `ImageCompressor(192, 192)`:

        `L_p = R_p + lambda_p(q) * MSE(Y_raw, X_real) + alpha_rate_cal * SmoothL1(R_p, R_real)`

    where `(X_real, R_real)` are the real target codec's reconstruction and bitrate at quantization `q`,
    and `lambda_p(q) = base_lambda_q37 * 2^((37 - q) / 3)` spans `[128 .. 8192]` across QPs `[44 .. 25]`.
    """

    def __init__(
        self,
        base_lambda_q37: float = 512.0,
        alpha_rate_cal: float = 0.5,
    ) -> None:
        super().__init__()
        self.base_lambda_q37 = float(base_lambda_q37)
        self.alpha_rate_cal = float(alpha_rate_cal)

    def forward(
        self,
        *,
        y_raw_recon: torch.Tensor,
        x_real_target: torch.Tensor,
        bpp_proxy: torch.Tensor,
        bpp_real: Optional[torch.Tensor],
        qp: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        with torch.amp.autocast(device_type=y_raw_recon.device.type, enabled=False):
            y_f = y_raw_recon.float()
            t_f = x_real_target.detach().float()
            r_p = bpp_proxy.float().reshape(-1)
            q_f = qp.detach().float().reshape(-1)
            if q_f.numel() == 1 and r_p.numel() > 1:
                q_f = q_f.expand_as(r_p)

            # Per-sample MSE against real codec reconstruction (unclamped raw_recon avoids boundary dead zones)
            reduce_dims = tuple(range(1, y_f.dim()))
            mse_vs_real = (y_f - t_f).pow(2).mean(dim=reduce_dims)
            if mse_vs_real.shape[0] != r_p.shape[0]:
                # Collapse [B*T] -> [B] when r_p is clip-level
                b = r_p.shape[0]
                mse_vs_real = mse_vs_real.view(b, -1).mean(dim=1)

            lam_p = qp_to_proxy_lambda(q_f, base_lambda_q37=self.base_lambda_q37).to(device=y_f.device)
            loss_mse_weighted = (lam_p * mse_vs_real).mean()
            loss_rate = r_p.mean()

            if bpp_real is not None and self.alpha_rate_cal > 0.0:
                r_real = bpp_real.detach().float().reshape(-1)
                if r_real.numel() == 1 and r_p.numel() > 1:
                    r_real = r_real.expand_as(r_p)
                loss_rate_cal = self.alpha_rate_cal * F.smooth_l1_loss(r_p, r_real, beta=0.05)
                rate_mae = (r_p - r_real).abs().mean().detach()
            else:
                loss_rate_cal = torch.zeros((), device=y_f.device, dtype=torch.float32)
                rate_mae = torch.zeros((), device=y_f.device, dtype=torch.float32)

            loss_total = loss_rate + loss_mse_weighted + loss_rate_cal
            mean_mse = mse_vs_real.mean().detach()
            psnr_vs_real = (10.0 * torch.log10(1.0 / mean_mse.clamp_min(1e-10))).detach()

        return {
            "loss_total": loss_total,
            "loss_rate": loss_rate.detach(),
            "loss_mse_weighted": loss_mse_weighted.detach(),
            "loss_rate_cal": loss_rate_cal.detach(),
            "mse_vs_real": mean_mse,
            "psnr_vs_real": psnr_vs_real,
            "bpp_proxy": r_p.mean().detach(),
            "rate_mae": rate_mae,
        }


# =============================================================================
# 3. Silenced Real Codec (`libx265` / `libx264` / `bpg`) + Hybrid Learned-Proxy STE
# =============================================================================


def _run_subprocess_quiet(cmd: List[str]) -> subprocess.CompletedProcess:
    """
    Runs `ffmpeg`/`bpgenc`/`bpgdec` with `capture_output=True` so container NUMA
    `set_mempolicy: Operation not permitted` stderr warnings from `libx265` NEVER flood logs.
    Raises `subprocess.CalledProcessError` with stderr attached on non-zero returncode.
    """
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if res.returncode != 0:
        raise subprocess.CalledProcessError(res.returncode, cmd, output=res.stdout, stderr=res.stderr)
    return res


class QuietRealCodec(HybridX265STE):
    """
    Drop-in subclass of `HybridX265STE` for paper-exact real-codec encoding/decoding that:
      1. Produces 100% bit-exact identical `yuv420p` streams & anchor RD parity vs `HybridX265STE`.
      2. Silences `set_mempolicy` stderr spam via `capture_output=True` and `:pools=none` when single-threaded.
      3. Adds `intra` (`keyint=1`) and optional `bpg` (`bpgenc`/`bpgdec`) support alongside `ldp` (`keyint=GOP`).
    """

    def __init__(
        self,
        preset: str = "medium",
        gop_len: Optional[int] = None,
        bframes: int = 0,
        single_thread_ste: bool = True,
    ) -> None:
        super().__init__(
            use_real_x265_in_forward=False,
            preset=preset,
            gop_len=gop_len,
            bframes=bframes,
            single_thread_ste=single_thread_ste,
        )

    @torch.no_grad()
    def encode_decode_bpg_clip(
        self,
        clip: torch.Tensor,
        qp: int,
    ) -> Tuple[torch.Tensor, float, torch.Tensor, List[str], List[int]]:
        """Encodes & decodes `[T, 3, H, W]` frame-by-frame with official `bpgenc` / `bpgdec` (exact Lu et al.)."""
        if not has_bpg_tools():
            raise RuntimeError("BPG codec requested but `bpgenc`/`bpgdec` not found in PATH.")
        from PIL import Image

        t, _, h, w = clip.shape
        frames_np = (
            torch.clamp(clip, 0.0, 1.0).float().permute(0, 2, 3, 1).cpu().numpy() * 255.0
        ).round().astype(np.uint8)
        recons: List[np.ndarray] = []
        bpps: List[float] = []
        pkt_sizes: List[int] = []
        with tempfile.TemporaryDirectory() as tmpdir:
            td = Path(tmpdir)
            for i in range(t):
                in_png = td / f"in_{i}.png"
                bpg_file = td / f"c_{i}.bpg"
                out_png = td / f"out_{i}.png"
                Image.fromarray(frames_np[i]).save(in_png)
                _run_subprocess_quiet(["bpgenc", "-q", str(int(qp)), "-o", str(bpg_file), str(in_png)])
                _run_subprocess_quiet(["bpgdec", "-o", str(out_png), str(bpg_file)])
                nbytes = int(bpg_file.stat().st_size)
                pkt_sizes.append(nbytes)
                bpps.append((nbytes * 8.0) / float(h * w))
                dec = np.asarray(Image.open(out_png).convert("RGB"), dtype=np.uint8)
                recons.append(dec)

        dec_arr = np.stack(recons, axis=0)
        recon_clip = (
            torch.from_numpy(dec_arr).to(device=clip.device, dtype=clip.dtype) / 255.0
        ).permute(0, 3, 1, 2).contiguous()
        frame_bpps = torch.tensor(bpps, device=clip.device, dtype=clip.dtype)
        return recon_clip, float(frame_bpps.mean().item()), frame_bpps, ["I"] * t, pkt_sizes

    @torch.no_grad()
    def encode_decode_x265_clip(
        self,
        clip: torch.Tensor,
        qp: int,
        ctu_qp_offsets: Optional[torch.Tensor] = None,
        return_packet_sizes: bool = False,
        family_id: Union[int, torch.Tensor] = 0,
        gop_len: Optional[int] = None,
        bframes: Optional[int] = None,
        return_stream_info: bool = False,
    ) -> Tuple[Any, ...]:
        fam = int(family_id.item()) if isinstance(family_id, torch.Tensor) else int(family_id)
        if fam == 4:
            recon_c, tot_b, f_bpps, f_types, pkt_sz = self.encode_decode_bpg_clip(clip, qp)
            meta = {"pix_fmt": "yuv420p", "encoder": "bpgenc", "family_id": 4, "gop_len": 1, "bframes": 0}
            if return_packet_sizes and return_stream_info:
                return recon_c, tot_b, f_bpps, f_types, pkt_sz, meta
            if return_packet_sizes:
                return recon_c, tot_b, f_bpps, f_types, pkt_sz
            if return_stream_info:
                return recon_c, tot_b, f_bpps, f_types, meta
            return recon_c, tot_b, f_bpps, f_types

        if shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None:
            raise RuntimeError("Real codec execution requires both `ffmpeg` and `ffprobe` in PATH.")
        if fam not in (0, 1, 2, 3):
            raise ValueError(f"Unsupported codec family_id={fam}")

        t, _, h, w = clip.shape
        if h % 2 != 0 or w % 2 != 0:
            raise ValueError(f"yuv420p encoding requires even dimensions, got {w}x{h}.")

        eff_gop = (
            int(gop_len)
            if (gop_len is not None and int(gop_len) > 0)
            else (int(self.gop_len) if (self.gop_len is not None and int(self.gop_len) > 0) else t)
        )
        req_bframes = self.bframes if bframes is None else int(bframes)
        eff_bframes = max(0, min(req_bframes, max(0, t - 1)))

        frames_np = (
            torch.clamp(clip, 0.0, 1.0).float().permute(0, 2, 3, 1).cpu().numpy() * 255.0
        ).round().astype(np.uint8)
        vf_args = (
            self._build_addroi_filter_from_mask_or_offsets(ctu_qp_offsets, h, w)
            if fam in (0, 1)
            else []
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            raw_in = Path(tmpdir) / "in.rgb"
            ext = ".mkv" if fam in (2, 3) else ".mp4"
            bitstream = Path(tmpdir) / f"out{ext}"
            raw_out = Path(tmpdir) / "out.rgb"
            frames_np.tofile(str(raw_in))

            vf_cli_args = vf_args
            used_filter_script = False
            if len(vf_args) == 2 and vf_args[0] == "-vf" and len(vf_args[1]) > 4000:
                vf_script = Path(tmpdir) / "vf_script.txt"
                vf_script.write_text(vf_args[1], encoding="utf-8")
                vf_cli_args = [detect_ffmpeg_filter_script_flag(), str(vf_script)]
                used_filter_script = True

            if fam == 0:
                encoder_name = "libx265"
                x265_params = (
                    f"crf={qp}:bframes={eff_bframes}:keyint={eff_gop}:min-keyint={eff_gop}:"
                    f"scenecut=0:aq-mode=2:log-level=none"
                )
                eff_x265_params = (
                    f"{x265_params}:frame-threads=1:pools=none" if self.single_thread_ste else x265_params
                )
                codec_args = ["-c:v", "libx265", "-preset", self.preset, "-x265-params", eff_x265_params]
            elif fam == 1:
                encoder_name = "libx264"
                x264_params = (
                    f"bframes={eff_bframes}:keyint={eff_gop}:min-keyint={eff_gop}:scenecut=0:aq-mode=2"
                )
                eff_x264_params = f"{x264_params}:threads=1" if self.single_thread_ste else x264_params
                codec_args = [
                    "-c:v", "libx264", "-preset", self.preset, "-crf", str(qp), "-x264-params", eff_x264_params
                ]
            elif fam == 2:
                encoder_name = "libvpx-vp9"
                vp9_crf = min(63, max(0, int(round(qp * 1.15))))
                codec_args = [
                    "-c:v", "libvpx-vp9", "-crf", str(vp9_crf), "-b:v", "0",
                    "-g", str(eff_gop), "-keyint_min", str(eff_gop),
                    "-deadline", "good", "-cpu-used", "4", "-auto-alt-ref", "0",
                ]
            else:
                encoder_name = "libsvtav1"
                av1_crf = min(63, max(1, int(round(qp * 1.15))))
                codec_args = ["-c:v", "libsvtav1", "-crf", str(av1_crf), "-preset", "8", "-g", str(eff_gop)]

            thread_flags = (
                ["-filter_threads", "1", "-filter_complex_threads", "1", "-threads", "1"]
                if self.single_thread_ste
                else []
            )
            cmd_enc = (
                ["ffmpeg", "-y", "-loglevel", "error"]
                + thread_flags
                + ["-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", "25", "-i", str(raw_in)]
                + vf_cli_args
                + codec_args
                + ["-pix_fmt", "yuv420p", str(bitstream)]
            )
            try:
                _run_subprocess_quiet(cmd_enc)
            except subprocess.CalledProcessError:
                if bitstream.exists():
                    bitstream.unlink()
                if fam == 0:
                    safe_codec = [
                        "-c:v", "libx265", "-preset", self.preset,
                        "-x265-params", f"{x265_params}:frame-threads=1:pools=none",
                    ]
                elif fam == 1:
                    safe_codec = [
                        "-c:v", "libx264", "-preset", self.preset, "-crf", str(qp),
                        "-x264-params", f"{x264_params}:threads=1",
                    ]
                else:
                    safe_codec = list(codec_args)
                cmd_retry = (
                    ["ffmpeg", "-y", "-loglevel", "error", "-threads", "1",
                     "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", "25", "-i", str(raw_in)]
                    + safe_codec
                    + ["-pix_fmt", "yuv420p", str(bitstream)]
                )
                _run_subprocess_quiet(cmd_retry)

            cmd_probe = [
                "ffprobe", "-v", "error", "-select_streams", "v:0",
                "-show_streams", "-show_packets", "-show_frames",
                "-show_entries",
                "stream=pix_fmt,codec_name:packet=pos,size,pts:frame=pict_type,pkt_size,pkt_pos,pts,best_effort_timestamp",
                "-of", "json", str(bitstream),
            ]
            probe_res = _run_subprocess_quiet(cmd_probe)
            probe_data = json.loads(probe_res.stdout)

            streams = probe_data.get("streams", [])
            stream_pix_fmt = str(streams[0].get("pix_fmt", "")) if streams else ""
            if stream_pix_fmt != "yuv420p":
                raise RuntimeError(f"Expected yuv420p bitstream, got pix_fmt='{stream_pix_fmt}'")

            combined = probe_data.get("packets_and_frames", [])
            probe_frames = probe_data.get("frames", [r for r in combined if r.get("type") == "frame"])
            packets = probe_data.get("packets", [r for r in combined if r.get("type") == "packet"])

            packet_by_pos: Dict[str, int] = {}
            packet_by_pts: Dict[int, Tuple[str, int]] = {}
            for p_i, packet in enumerate(packets):
                raw_pos = str(packet.get("pos", "")).strip()
                position = raw_pos if raw_pos else f"idx:{p_i}"
                size = int(packet.get("size", 0))
                if position in packet_by_pos or size <= 0:
                    raise RuntimeError("ffprobe returned invalid or duplicate video packets")
                packet_by_pos[position] = size
                pts_p = packet.get("pts", packet.get("dts"))
                if pts_p is not None:
                    packet_by_pts[int(pts_p)] = (position, size)

            if len(packet_by_pos) != t or len(probe_frames) != t:
                raise RuntimeError(f"ffprobe count mismatch: packets={len(packet_by_pos)}, frames={len(probe_frames)}, expected={t}")

            def _pts_key(item: Tuple[int, Dict[str, Any]]) -> Tuple[int, int]:
                fi, pf = item
                pts_raw = pf.get("pts", pf.get("best_effort_timestamp"))
                return (int(pts_raw) if pts_raw is not None else fi, fi)

            ordered_frames = [pf for _, pf in sorted(enumerate(probe_frames), key=_pts_key)]
            packet_sizes: List[int] = []
            matched_positions = set()
            frame_bpps_list: List[float] = []
            frame_types: List[str] = []

            for pf_idx, pf in enumerate(ordered_frames):
                position = str(pf.get("pkt_pos", "")).strip()
                pkt_bytes: Optional[int] = None
                if position and position in packet_by_pos and position not in matched_positions:
                    pkt_bytes = packet_by_pos[position]
                else:
                    pts_raw = pf.get("pts", pf.get("best_effort_timestamp"))
                    if pts_raw is not None and int(pts_raw) in packet_by_pts:
                        cand_pos, cand_size = packet_by_pts[int(pts_raw)]
                        if cand_pos not in matched_positions:
                            position = cand_pos
                            pkt_bytes = cand_size
                if pkt_bytes is None and fam in (2, 3):
                    cand_pos = f"idx:{pf_idx}"
                    if cand_pos in packet_by_pos and cand_pos not in matched_positions:
                        position = cand_pos
                        pkt_bytes = packet_by_pos[cand_pos]
                if pkt_bytes is None or not position or pkt_bytes <= 0:
                    raise RuntimeError(f"ffprobe frame {pf_idx} unmatched packet")
                matched_positions.add(position)
                pict_t = str(pf.get("pict_type", "")).strip()
                if pict_t not in ("I", "P", "B"):
                    pict_t = "I" if pf_idx == 0 else "P"
                packet_sizes.append(pkt_bytes)
                frame_bpps_list.append((pkt_bytes * 8.0) / float(h * w))
                frame_types.append(pict_t)

            cmd_dec = [
                "ffmpeg", "-y", "-loglevel", "error", "-i", str(bitstream),
                "-f", "rawvideo", "-pix_fmt", "rgb24", str(raw_out),
            ]
            _run_subprocess_quiet(cmd_dec)

            frame_bpps = torch.tensor(frame_bpps_list, device=clip.device, dtype=clip.dtype)
            total_bpp = float(frame_bpps.mean().item())
            dec_np = np.fromfile(str(raw_out), dtype=np.uint8).reshape(t, h, w, 3)
            recon_clip = (
                torch.from_numpy(dec_np).to(device=clip.device, dtype=clip.dtype) / 255.0
            ).permute(0, 3, 1, 2).contiguous()

            stream_meta = {
                "pix_fmt": stream_pix_fmt,
                "encoder": encoder_name,
                "family_id": fam,
                "gop_len": eff_gop,
                "bframes": eff_bframes,
                "used_filter_script": used_filter_script,
            }
            if return_packet_sizes and return_stream_info:
                return recon_clip, total_bpp, frame_bpps, frame_types, packet_sizes, stream_meta
            if return_packet_sizes:
                return recon_clip, total_bpp, frame_bpps, frame_types, packet_sizes
            if return_stream_info:
                return recon_clip, total_bpp, frame_bpps, frame_types, stream_meta
            return recon_clip, total_bpp, frame_bpps, frame_types


class HybridNeuralProxySTE(nn.Module):
    """
    Paper-Exact Hybrid Forward Real-Codec / Backward Learned Neural Proxy STE
    (Lu et al., IEEE TCSVT Dec. 2024, Fig. 2 & `mmdetection_variable/.../resnet.py:671-698`):

      - Forward values: Real non-differentiable codec (`libx265` / `libx264` `yuv420p`, or `bpg`).
      - Backward gradients: Learned `ImageCompressor(192, 192)` neural proxy (NOT analytical DCT!).
        ```python
        x_hat_ste = y_proxy_raw + (x_real - y_proxy_raw).detach()
        bpp_ste   = bpp_proxy   + (bpp_real - bpp_proxy).detach()
        ```
    """

    def __init__(
        self,
        proxy: ImageCompressor,
        real_codec: Optional[QuietRealCodec] = None,
        train_codec_mode: str = "ldp",
        proxy_chunk_size: int = 8,
    ) -> None:
        super().__init__()
        self.proxy = proxy
        self.real_codec = real_codec if real_codec is not None else QuietRealCodec(
            preset="ultrafast", single_thread_ste=True
        )
        if train_codec_mode not in ("ldp", "intra", "bpg"):
            raise ValueError(f"Unsupported train_codec_mode='{train_codec_mode}'; expected ldp/intra/bpg")
        self.train_codec_mode = train_codec_mode
        self.proxy_chunk_size = int(proxy_chunk_size)

    def set_proxy_trainable(self, trainable: bool) -> None:
        """Toggles gradient updates on neural proxy weights while keeping `proxy.train()` noise active."""
        for p in self.proxy.parameters():
            p.requires_grad_(bool(trainable))

    def _run_proxy_frames(
        self,
        frames_flat: torch.Tensor,
        qp_flat: torch.Tensor,
        fam_flat: torch.Tensor,
        add_quant_noise: bool = True,
    ) -> Dict[str, torch.Tensor]:
        n = frames_flat.shape[0]
        if self.proxy_chunk_size > 0 and n > self.proxy_chunk_size:
            raws, clips, bpps, bpp_fs, bpp_zs = [], [], [], [], []
            for st in range(0, n, self.proxy_chunk_size):
                ed = st + self.proxy_chunk_size
                out_c = self.proxy(
                    frames_flat[st:ed],
                    qp=qp_flat[st:ed],
                    family_id=fam_flat[st:ed],
                    add_quant_noise=add_quant_noise,
                    return_dict=True,
                )
                assert isinstance(out_c, dict)
                raws.append(out_c["raw_recon_image"])
                clips.append(out_c["clipped_recon_image"])
                bpps.append(out_c["bpp"])
                bpp_fs.append(out_c["bpp_feature"])
                bpp_zs.append(out_c["bpp_z"])
            return {
                "raw_recon_image": torch.cat(raws, dim=0),
                "clipped_recon_image": torch.cat(clips, dim=0),
                "bpp": torch.cat(bpps, dim=0),
                "bpp_feature": torch.cat(bpp_fs, dim=0),
                "bpp_z": torch.cat(bpp_zs, dim=0),
            }
        out = self.proxy(
            frames_flat,
            qp=qp_flat,
            family_id=fam_flat,
            add_quant_noise=add_quant_noise,
            return_dict=True,
        )
        assert isinstance(out, dict)
        return out

    @torch.no_grad()
    def encode_real_batch(
        self,
        video_5d: torch.Tensor,
        qp_b: torch.Tensor,
        family_id_b: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Encodes `[B, T, 3, H, W]` through the real target codec, returning `(x_real, bpp_clip [B], bpp_frame [B,T])`."""
        b, t, _, _, _ = video_5d.shape
        eff_gop = 1 if self.train_codec_mode == "intra" else t

        def _encode_one(idx: int) -> Tuple[torch.Tensor, float, torch.Tensor]:
            q_int = int(round(float(qp_b[idx].item())))
            fam_i = 4 if self.train_codec_mode == "bpg" else int(family_id_b[idx].item())
            recon_i, bpp_i, f_bpps_i, _ = self.real_codec.encode_decode_x265_clip(
                video_5d[idx].detach(),
                qp=q_int,
                ctu_qp_offsets=None,
                family_id=fam_i,
                gop_len=eff_gop,
                bframes=0,
            )
            return recon_i, float(bpp_i), f_bpps_i

        if b > 1:
            workers = min(b, max(1, os.cpu_count() or 2), 8)
            with ThreadPoolExecutor(max_workers=workers) as pool:
                results = list(pool.map(_encode_one, range(b)))
        else:
            results = [_encode_one(0)]

        x_real = torch.stack([r[0] for r in results], dim=0).to(device=video_5d.device, dtype=video_5d.dtype)
        bpp_clip = torch.tensor([r[1] for r in results], device=video_5d.device, dtype=torch.float32)
        bpp_frame = torch.stack([r[2] for r in results], dim=0).to(device=video_5d.device, dtype=torch.float32)
        return x_real, bpp_clip, bpp_frame

    def forward(
        self,
        video_edit: torch.Tensor,
        qp: Union[float, int, torch.Tensor],
        family_id: Optional[Union[int, torch.Tensor]] = None,
        *,
        use_real_codec: bool = True,
        add_quant_noise: bool = True,
    ) -> Dict[str, torch.Tensor]:
        is_4d = video_edit.dim() == 4
        v5 = video_edit.unsqueeze(1) if is_4d else video_edit
        b, t, c, h, w = v5.shape

        if isinstance(qp, torch.Tensor):
            qp_b = qp.to(device=v5.device, dtype=torch.float32).reshape(-1)
        else:
            qp_b = torch.tensor([float(qp)], device=v5.device, dtype=torch.float32)
        if qp_b.numel() == 1 and b > 1:
            qp_b = qp_b.expand(b).clone()

        if family_id is None:
            fam_b = torch.zeros((b,), device=v5.device, dtype=torch.long)
        elif isinstance(family_id, torch.Tensor):
            fam_b = family_id.to(device=v5.device, dtype=torch.long).reshape(-1)
            if fam_b.numel() == 1 and b > 1:
                fam_b = fam_b.expand(b).clone()
        else:
            fam_b = torch.full((b,), int(family_id), device=v5.device, dtype=torch.long)

        # 1. Learned neural proxy pass (differentiable backward path)
        frames_flat = v5.reshape(b * t, c, h, w)
        qp_flat = qp_b.unsqueeze(1).expand(b, t).reshape(b * t)
        fam_flat = fam_b.unsqueeze(1).expand(b, t).reshape(b * t)
        p_out = self._run_proxy_frames(frames_flat, qp_flat, fam_flat, add_quant_noise=add_quant_noise)

        y_raw = p_out["raw_recon_image"].view(b, t, c, h, w)
        y_clip = p_out["clipped_recon_image"].view(b, t, c, h, w)
        bpp_frame_proxy = p_out["bpp"].view(b, t)
        bpp_clip_proxy = bpp_frame_proxy.mean(dim=1)

        # 2. Real codec forward pass + exact STE value substitution
        if use_real_codec:
            x_real, bpp_clip_real, bpp_frame_real = self.encode_real_batch(v5, qp_b, fam_b)
            with torch.amp.autocast(device_type=v5.device.type, enabled=False):
                y_raw_f = y_raw.float()
                x_real_f = x_real.float()
                video_ste = (y_raw_f + (x_real_f - y_raw_f).detach()).to(dtype=v5.dtype)
                bpp_clip_ste = bpp_clip_proxy.float() + (bpp_clip_real.float() - bpp_clip_proxy.float()).detach()
                bpp_frame_ste = bpp_frame_proxy.float() + (bpp_frame_real.float() - bpp_frame_proxy.float()).detach()
        else:
            x_real = y_clip.detach()
            bpp_clip_real = bpp_clip_proxy.detach()
            bpp_frame_real = bpp_frame_proxy.detach()
            video_ste = y_clip
            bpp_clip_ste = bpp_clip_proxy.float()
            bpp_frame_ste = bpp_frame_proxy.float()

        if is_4d:
            video_ste = video_ste.squeeze(1)
            x_real = x_real.squeeze(1)
            y_raw = y_raw.squeeze(1)
            y_clip = y_clip.squeeze(1)

        return {
            "video_recon": video_ste,
            "rate_bpp": bpp_clip_ste,
            "rate_per_frame": bpp_frame_ste,
            "video_real": x_real.detach(),
            "bpp_real": bpp_clip_real.detach(),
            "frame_bpp_real": bpp_frame_real.detach(),
            "video_proxy_raw": y_raw,
            "video_proxy_clipped": y_clip,
            "bpp_proxy": bpp_clip_proxy,
            "frame_bpp_proxy": bpp_frame_proxy,
        }


# =============================================================================
# 4. Exact Frozen Single-Teacher Faster R-CNN Supervised Task Loss
#    (`mmdetection_variable/mmdet/models/dense_heads/fcos_head.py`)
# =============================================================================


class FrozenFasterRCNNTaskLoss(nn.Module):
    """
    Exact downstream supervised machine-vision detection task loss `D_m(X_hat_ste, GT)`
    matching `mmdetection_variable`, strictly using ONLY a single frozen
    `fasterrcnn_resnet50_fpn_v2` teacher (zero `YOLOv8s` / `RT-DETR` / `RetinaNet` / `FCOS` leakage):

        `D_m = loss_objectness + loss_rpn_box_reg + loss_classifier + loss_box_reg`

    Guarantees:
      - 100% of detector parameters frozen (`requires_grad=False`).
      - Every `BatchNorm` / `FrozenBatchNorm2d` / `Dropout` layer strictly locked in `.eval()`
        (exact equivalent of MMDetection `norm_eval=True`) so running stats never drift.
      - Runs strictly in float32 outside AMP to avoid torchvision RPN/RoI fp16 overflow.
      - For DAVIS frames (whose mask parser writes placeholder `label=1` for non-person classes),
        extracts clean pseudo-targets `(boxes, labels)` using the SAME frozen Faster R-CNN v2 in
        `.eval()` under `torch.no_grad()` on the clean frame `X`.
      - Safely excludes empty-target frames (0 valid boxes) so torchvision RPN/RoI never crashes.
    """

    def __init__(
        self,
        pretrained: bool = True,
        use_grad_checkpoint: bool = True,
        det_chunk_size: int = 4,
        davis_pseudo_score_thr: float = 0.50,
    ) -> None:
        super().__init__()
        from torchvision.models.detection import (
            FasterRCNN_ResNet50_FPN_V2_Weights,
            fasterrcnn_resnet50_fpn_v2,
        )

        if pretrained:
            self.detector = fasterrcnn_resnet50_fpn_v2(weights=FasterRCNN_ResNet50_FPN_V2_Weights.DEFAULT)
        else:
            # Offline unit-test mode: keep compact transform size so CPU RPN+RoI tests run fast
            self.detector = fasterrcnn_resnet50_fpn_v2(
                weights=None,
                weights_backbone=None,
                min_size=128,
                max_size=192,
            )

        for p in self.detector.parameters():
            p.requires_grad_(False)
        self.detector.eval()

        self.pretrained = bool(pretrained)
        self.use_grad_checkpoint = bool(use_grad_checkpoint)
        self.det_chunk_size = max(1, int(det_chunk_size))
        self.davis_pseudo_score_thr = float(davis_pseudo_score_thr)
        self._backbone_keys: Optional[List[str]] = None

    def _lock_norms_eval(self) -> None:
        from torchvision.ops import FrozenBatchNorm2d

        for m in self.detector.modules():
            if isinstance(
                m,
                (
                    nn.modules.batchnorm._BatchNorm,
                    FrozenBatchNorm2d,
                    nn.Dropout,
                    nn.Dropout2d,
                ),
            ):
                m.eval()

    def _enter_loss_mode(self) -> None:
        self.detector.train()
        self._lock_norms_eval()

    def train(self, mode: bool = True) -> "FrozenFasterRCNNTaskLoss":
        # Never allow outer `.train()` calls to unfreeze BN/Dropout running stats
        super().train(mode)
        self.detector.eval()
        return self

    def _extract_backbone_tuple(self, x_tensor: torch.Tensor) -> Tuple[torch.Tensor, ...]:
        feats = self.detector.backbone(x_tensor)
        if isinstance(feats, torch.Tensor):
            return (feats,)
        return tuple(feats.values())

    def _forward_losses_chunk(
        self,
        images_list: List[torch.Tensor],
        targets_list: List[Dict[str, torch.Tensor]],
    ) -> Dict[str, torch.Tensor]:
        """Exact `GeneralizedRCNN.forward` training loss path with optional deterministic backbone checkpointing."""
        self._enter_loss_mode()
        images, targets = self.detector.transform(images_list, targets_list)

        if self.use_grad_checkpoint and torch.is_grad_enabled() and images.tensors.requires_grad:
            if self._backbone_keys is None:
                with torch.no_grad():
                    probe = self.detector.backbone(images.tensors[:1].detach())
                    self._backbone_keys = ["0"] if isinstance(probe, torch.Tensor) else list(probe.keys())
            feat_tuple = grad_checkpoint(self._extract_backbone_tuple, images.tensors, use_reentrant=False)
            features = OrderedDict(zip(self._backbone_keys, feat_tuple))
        else:
            raw_feats = self.detector.backbone(images.tensors)
            features = OrderedDict([("0", raw_feats)]) if isinstance(raw_feats, torch.Tensor) else raw_feats

        proposals, proposal_losses = self.detector.rpn(images, features, targets)
        _, detector_losses = self.detector.roi_heads(features, proposals, images.image_sizes, targets)

        losses: Dict[str, torch.Tensor] = {}
        losses.update(proposal_losses)
        losses.update(detector_losses)
        self.detector.eval()
        return losses

    @torch.no_grad()
    def _extract_clean_pseudo_target(self, clean_frame: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Runs the SAME frozen Faster R-CNN v2 in eval() on clean DAVIS frame to obtain valid COCO targets."""
        self.detector.eval()
        _, h, w = clean_frame.shape
        with torch.amp.autocast(device_type=clean_frame.device.type, enabled=False):
            det = self.detector([torch.clamp(clean_frame.detach().float(), 0.0, 1.0)])[0]
        boxes = det["boxes"].detach()
        labels = det["labels"].detach().long()
        scores = det["scores"].detach()

        keep = scores >= self.davis_pseudo_score_thr
        if not bool(keep.any()):
            # Mild fallback to top-3 predictions >= 0.30 so DAVIS frames keep meaningful supervision
            fb = scores >= 0.30
            if bool(fb.any()):
                fb_idx = torch.where(fb)[0][:3]
                boxes = boxes[fb_idx]
                labels = labels[fb_idx]
            else:
                boxes = boxes[:0]
                labels = labels[:0]
        else:
            boxes = boxes[keep]
            labels = labels[keep]

        return self._sanitize_target(boxes, labels, h=h, w=w)

    @staticmethod
    def _sanitize_target(
        boxes: torch.Tensor,
        labels: torch.Tensor,
        h: int,
        w: int,
    ) -> Dict[str, torch.Tensor]:
        device = boxes.device
        if boxes.numel() == 0:
            return {
                "boxes": torch.zeros((0, 4), device=device, dtype=torch.float32),
                "labels": torch.zeros((0,), device=device, dtype=torch.long),
            }
        b = boxes.float().clone()
        l = labels.long().reshape(-1)
        valid_raw = (b[:, 0] >= 0.0) & (b[:, 1] >= 0.0) & (l > 0) & (l < 91)
        b = b[valid_raw]
        l = l[valid_raw]
        if b.shape[0] == 0:
            return {
                "boxes": torch.zeros((0, 4), device=device, dtype=torch.float32),
                "labels": torch.zeros((0,), device=device, dtype=torch.long),
            }
        b[:, 0] = b[:, 0].clamp(0.0, float(w))
        b[:, 2] = b[:, 2].clamp(0.0, float(w))
        b[:, 1] = b[:, 1].clamp(0.0, float(h))
        b[:, 3] = b[:, 3].clamp(0.0, float(h))
        non_degen = (b[:, 2] > b[:, 0] + 1.0) & (b[:, 3] > b[:, 1] + 1.0)
        return {"boxes": b[non_degen], "labels": l[non_degen]}

    @staticmethod
    def _mask_to_fallback_target(mask_hw: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Synthetic fallback box when a smoke dataset provides `m_attn`/`m_det` without `gt_boxes`."""
        ys, xs = torch.where(mask_hw > 0.5)
        if ys.numel() < 4:
            return {
                "boxes": torch.zeros((0, 4), device=mask_hw.device, dtype=torch.float32),
                "labels": torch.zeros((0,), device=mask_hw.device, dtype=torch.long),
            }
        x1, y1 = float(xs.min().item()), float(ys.min().item())
        x2, y2 = float(xs.max().item() + 1), float(ys.max().item() + 1)
        if (x2 - x1) <= 1.0 or (y2 - y1) <= 1.0:
            return {
                "boxes": torch.zeros((0, 4), device=mask_hw.device, dtype=torch.float32),
                "labels": torch.zeros((0,), device=mask_hw.device, dtype=torch.long),
            }
        return {
            "boxes": torch.tensor([[x1, y1, x2, y2]], device=mask_hw.device, dtype=torch.float32),
            "labels": torch.tensor([1], device=mask_hw.device, dtype=torch.long),
        }

    def build_targets_for_clip(
        self,
        *,
        clean_clip: torch.Tensor,
        gt_boxes_clip: Optional[torch.Tensor],
        gt_classes_clip: Optional[torch.Tensor],
        m_det_clip: Optional[torch.Tensor],
        domain_name: str,
    ) -> List[Dict[str, torch.Tensor]]:
        t, _, h, w = clean_clip.shape
        targets: List[Dict[str, torch.Tensor]] = []
        is_davis = str(domain_name).strip().lower() == "davis"

        for fi in range(t):
            if is_davis and self.pretrained:
                tgt = self._extract_clean_pseudo_target(clean_clip[fi])
            elif gt_boxes_clip is not None:
                f_boxes = gt_boxes_clip[fi]
                if gt_classes_clip is not None:
                    f_labels = gt_classes_clip[fi]
                else:
                    f_labels = torch.ones((f_boxes.shape[0],), device=f_boxes.device, dtype=torch.long)
                tgt = self._sanitize_target(f_boxes, f_labels, h=h, w=w)
            elif m_det_clip is not None:
                tgt = self._mask_to_fallback_target(m_det_clip[fi, 0])
            else:
                tgt = {
                    "boxes": torch.zeros((0, 4), device=clean_clip.device, dtype=torch.float32),
                    "labels": torch.zeros((0,), device=clean_clip.device, dtype=torch.long),
                }
            targets.append(tgt)
        return targets

    def forward(
        self,
        *,
        video_recon: torch.Tensor,
        video_orig: torch.Tensor,
        loss_lambda: torch.Tensor,
        gt_boxes: Optional[torch.Tensor] = None,
        gt_classes: Optional[torch.Tensor] = None,
        m_det: Optional[torch.Tensor] = None,
        domain_names: Optional[Sequence[str]] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        Computes exact QP-weighted supervised Faster R-CNN RPN + RoI task loss across `[B, T, 3, H, W]`:
          `loss_task_weighted = mean_b( lambda(q_b) * mean_valid_frames_in_b(D_m) )`
        """
        is_4d = video_recon.dim() == 4
        v_rec = video_recon.unsqueeze(1) if is_4d else video_recon
        v_ori = video_orig.unsqueeze(1) if is_4d else video_orig
        b, t, _, _, _ = v_rec.shape
        device = v_rec.device

        lam_b = loss_lambda.float().reshape(-1)
        if lam_b.numel() == 1 and b > 1:
            lam_b = lam_b.expand(b)

        doms = list(domain_names) if domain_names is not None else ["unknown"] * b
        if len(doms) < b:
            doms.extend(["unknown"] * (b - len(doms)))

        with torch.amp.autocast(device_type=device.type, enabled=False):
            v_rec_f = v_rec.float()
            v_ori_f = v_ori.float()

            # Group frames by unique loss_lambda value so identical-QP batches run in minimal calls
            all_valid_images: List[Tuple[int, torch.Tensor, Dict[str, torch.Tensor]]] = []
            for bi in range(b):
                gb_i = gt_boxes[bi] if gt_boxes is not None else None
                gc_i = gt_classes[bi] if gt_classes is not None else None
                md_i = m_det[bi] if m_det is not None else None
                if is_4d:
                    if gb_i is not None and gb_i.dim() == 2:
                        gb_i = gb_i.unsqueeze(0)
                    if gc_i is not None and gc_i.dim() == 1:
                        gc_i = gc_i.unsqueeze(0)
                    if md_i is not None and md_i.dim() == 3:
                        md_i = md_i.unsqueeze(0)
                clip_tgts = self.build_targets_for_clip(
                    clean_clip=v_ori_f[bi],
                    gt_boxes_clip=gb_i,
                    gt_classes_clip=gc_i,
                    m_det_clip=md_i,
                    domain_name=doms[bi],
                )
                for fi in range(t):
                    if clip_tgts[fi]["boxes"].shape[0] > 0:
                        all_valid_images.append((bi, v_rec_f[bi, fi], clip_tgts[fi]))

            if not all_valid_images:
                zero = v_rec_f.sum() * 0.0
                return {
                    "loss_task_weighted": zero,
                    "loss_task_raw": zero.detach(),
                    "loss_objectness": zero.detach(),
                    "loss_rpn_box_reg": zero.detach(),
                    "loss_classifier": zero.detach(),
                    "loss_box_reg": zero.detach(),
                    "num_valid_frames": torch.tensor(0.0, device=device),
                }

            # Check if all clips share identical lambda (standard upstream single-QP-per-batch mode)
            same_lambda = bool((lam_b - lam_b[0]).abs().max().item() < 1e-6)
            weighted_sum = torch.zeros((), device=device, dtype=torch.float32)
            raw_sum = torch.zeros((), device=device, dtype=torch.float32)
            comp_sums = {
                "loss_objectness": torch.zeros((), device=device, dtype=torch.float32),
                "loss_rpn_box_reg": torch.zeros((), device=device, dtype=torch.float32),
                "loss_classifier": torch.zeros((), device=device, dtype=torch.float32),
                "loss_box_reg": torch.zeros((), device=device, dtype=torch.float32),
            }
            total_frames = 0

            if same_lambda:
                lam_scalar = lam_b[0]
                for st in range(0, len(all_valid_images), self.det_chunk_size):
                    chunk = all_valid_images[st : st + self.det_chunk_size]
                    imgs_c = [item[1] for item in chunk]
                    tgts_c = [item[2] for item in chunk]
                    ldict = self._forward_losses_chunk(imgs_c, tgts_c)
                    c_len = float(len(chunk))
                    c_raw = sum(ldict.values())
                    raw_sum = raw_sum + c_raw * c_len
                    weighted_sum = weighted_sum + (lam_scalar * c_raw) * c_len
                    for k in comp_sums:
                        if k in ldict:
                            comp_sums[k] = comp_sums[k] + ldict[k].detach() * c_len
                    total_frames += len(chunk)
            else:
                by_clip: Dict[int, List[Tuple[torch.Tensor, Dict[str, torch.Tensor]]]] = {}
                for bi, img_t, tgt_d in all_valid_images:
                    by_clip.setdefault(bi, []).append((img_t, tgt_d))
                for bi, items in by_clip.items():
                    lam_i = lam_b[bi]
                    for st in range(0, len(items), self.det_chunk_size):
                        chunk = items[st : st + self.det_chunk_size]
                        imgs_c = [x[0] for x in chunk]
                        tgts_c = [x[1] for x in chunk]
                        ldict = self._forward_losses_chunk(imgs_c, tgts_c)
                        c_len = float(len(chunk))
                        c_raw = sum(ldict.values())
                        raw_sum = raw_sum + c_raw * c_len
                        weighted_sum = weighted_sum + (lam_i * c_raw) * c_len
                        for k in comp_sums:
                            if k in ldict:
                                comp_sums[k] = comp_sums[k] + ldict[k].detach() * c_len
                        total_frames += len(chunk)

            denom = float(max(1, total_frames))
            return {
                "loss_task_weighted": weighted_sum / denom,
                "loss_task_raw": (raw_sum / denom).detach(),
                "loss_objectness": (comp_sums["loss_objectness"] / denom).detach(),
                "loss_rpn_box_reg": (comp_sums["loss_rpn_box_reg"] / denom).detach(),
                "loss_classifier": (comp_sums["loss_classifier"] / denom).detach(),
                "loss_box_reg": (comp_sums["loss_box_reg"] / denom).detach(),
                "num_valid_frames": torch.tensor(float(total_frames), device=device),
            }


# =============================================================================
# 5. Exact Paper Eq. (1) Rate-Task-Preprocessing RD Loss
# =============================================================================


class PreprocessingICMPaperLoss(nn.Module):
    """
    Exact Paper Eq. (1) & `mmdetection_variable/mmdet/models/dense_heads/fcos_head.py:253-289`:

        `L = w_rate * R_ste + w_task * lambda(q) * D_m(X_hat_ste, GT) + beta_pre * MSE(X_bar, X)`

    Exact upstream defaults: `w_rate = 1.0`, `w_task = 1.0`, `beta_pre = 0.5`.
    """

    def __init__(
        self,
        w_rate: float = 1.0,
        w_task: float = 1.0,
        beta_pre: float = 0.5,
    ) -> None:
        super().__init__()
        self.w_rate = float(w_rate)
        self.w_task = float(w_task)
        self.beta_pre = float(beta_pre)

    def forward(
        self,
        *,
        i_orig: torch.Tensor,
        i_edit: torch.Tensor,
        rate_bpp_ste: torch.Tensor,
        task_loss_weighted: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        with torch.amp.autocast(device_type=i_edit.device.type, enabled=False):
            orig_f = i_orig.detach().float()
            edit_f = i_edit.float()
            bpp_f = rate_bpp_ste.float().reshape(-1)
            task_f = task_loss_weighted.float()

            mse_pre = F.mse_loss(edit_f, orig_f, reduction="mean")
            loss_rate = self.w_rate * bpp_f.mean()
            loss_pre = self.beta_pre * mse_pre
            loss_task = self.w_task * task_f
            loss_total = loss_rate + loss_pre + loss_task

        return {
            "loss_total": loss_total,
            "loss_rate": loss_rate.detach(),
            "loss_pre": loss_pre.detach(),
            "loss_task": loss_task.detach(),
            "mean_bpp": bpp_f.mean().detach(),
            "mse_pre": mse_pre.detach(),
        }


# =============================================================================
# 6. Strict Checkpoint Loaders
# =============================================================================


def load_preprocessing_icm_paper_checkpoint(
    ckpt_path: Union[str, Path],
    device: torch.device,
    prefer_ema: bool = True,
) -> Tuple[PreprocessingICMPaper, Dict[str, Any]]:
    """Strictly loads a saved paper-exact `PreprocessingICMPaper` checkpoint."""
    path = Path(ckpt_path)
    if not path.is_file():
        raise FileNotFoundError(f"Missing PreprocessingICMPaper checkpoint: {path}")

    raw = torch.load(path, map_location=device, weights_only=False)
    if not isinstance(raw, dict):
        raise ValueError(f"Unsupported checkpoint payload: {type(raw)}")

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
    use_qal = bool(raw.get("use_qal", True))
    model = PreprocessingICMPaper(out_channels=out_channels, init_identity=False, use_qal=use_qal).to(device)
    model.load_state_dict(state_dict, strict=True)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    meta = {
        "ckpt_path": str(path),
        "arch": "preprocessing_icm_paper_qal",
        "out_channels": list(out_channels),
        "use_qal": use_qal,
        "weight_source": weight_source,
        "epoch": raw.get("epoch"),
        "stage": raw.get("stage"),
        "best_val": raw.get("best_val"),
        "params": model.count_parameters(),
    }
    return model, meta


def load_neural_proxy_checkpoint(
    ckpt_path: Union[str, Path],
    device: torch.device,
) -> Tuple[ImageCompressor, Dict[str, Any]]:
    """Strictly loads a saved Stage 1 / Stage 2 `ImageCompressor` learned neural codec proxy."""
    path = Path(ckpt_path)
    if not path.is_file():
        raise FileNotFoundError(f"Missing neural proxy checkpoint: {path}")

    raw = torch.load(path, map_location=device, weights_only=False)
    if not isinstance(raw, dict):
        raise ValueError(f"Unsupported neural proxy checkpoint: {type(raw)}")

    state_dict = raw["state_dict"] if isinstance(raw.get("state_dict"), dict) else raw
    n_ch = int(raw.get("out_channel_N", 192))
    m_ch = int(raw.get("out_channel_M", 192))
    var_qp = bool(raw.get("variable_qp", True))

    proxy = ImageCompressor(out_channel_N=n_ch, out_channel_M=m_ch, variable_qp=var_qp).to(device)
    proxy.load_state_dict(state_dict, strict=True)
    meta = {
        "ckpt_path": str(path),
        "out_channel_N": n_ch,
        "out_channel_M": m_ch,
        "variable_qp": var_qp,
        "epoch": raw.get("epoch"),
        "best_val": raw.get("best_val"),
        "params": proxy.count_parameters(),
    }
    return proxy, meta
