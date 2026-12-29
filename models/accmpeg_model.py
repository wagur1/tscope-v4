"""
Faithful PyTorch implementation of AccMPEG (Du et al., MLSys 2022) ported from the official
upstream repository (`KuntaiDu/AccMPEG`, branch `MLSys`):
  - `AccModel` (aliases: `AccMPEGModel`, `FCN`): MobileNetV2-SSD-Lite multi-scale feature +
    confidence pyramid (`3,700` channels) followed by the exact 3-layer `16x16` macroblock
    binary importance classifier (`3700 -> 16 -> 16 -> 2` with `BatchNorm2d` + `ReLU`),
    generalized cleanly from upstream's hardcoded `720x1280 -> (45, 80)` grid to arbitrary
    `16`-divisible resolutions (e.g., `384x640 -> (24, 40)` for `tscope-v4`), while keeping
    100% `state_dict` key parity (`strict=True`) with upstream `mb2-ssd-lite-mp-0_686.pth`
    and `COCO_detection_FPN_SSD_*.pth.best` checkpoints.
  - `compute_accgrad_labels`: Computes ground-truth `16x16` macroblock Accuracy Gradient
    (`AccGrad`) labels via the single frozen server-side `Faster R-CNN ResNet50-FPN v2`
    teacher (keeping `YOLOv8s` strictly unseen), supporting both:
      1. `paper_loss_grad` (MLSys '22 Eq. 1 + `train_COCO.py`):
         `AccGrad_B = sum_{i in B} || d L_det(D(X), D(H)) / d X_i |_{X=L} * (H_i - L_i) ||_1`
      2. `score_grad` (upstream `train_cityscape.py`):
         `AccGrad_B = sum_{i in B} || d (sum_k score_k(H)) / d H_i ||_1`
  - Upstream post-processing (`temporal_smooth_probs`, `dilate_binarize`, `postprocess_mask`)
    and binary 2-level macroblock `qp_matrix` -> `HybridX265STE` `ffmpeg addroi` bridge
    (`accmpeg_mask_to_qp_offsets`, `accmpeg_mask_to_abs_qp_matrix`).
"""
from __future__ import annotations

import math
from collections import namedtuple
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

# Upstream AccMPEG defaults (KuntaiDu/AccMPEG: batch_blackgen_roi.py & train_cityscape.py)
ACCMPEG_TILE_SIZE: int = 16
ACCMPEG_DEFAULT_BOUND: float = 0.2
ACCMPEG_DEFAULT_SMOOTH_FRAMES: int = 10
ACCMPEG_DEFAULT_CONV_SIZE: int = 1
ACCMPEG_DEFAULT_HIGH_QP: int = 30
ACCMPEG_DEFAULT_LOW_QP: int = 40
ACCMPEG_UPSTREAM_REPO_URL: str = "https://github.com/KuntaiDu/AccMPEG.git"
ACCMPEG_UPSTREAM_SSD_WEIGHT_REL: str = "downloaded_weight/mb2-ssd-lite-mp-0_686.pth"
ACCMPEG_UPSTREAM_CKPT_REL: str = (
    "maskgen_pths/"
    "COCO_detection_FPN_SSD_withconfidence_allclasses_new_unfreezebackbone_withoutclasscheck.pth.best"
)

# `HybridX265STE` exact `addroi` qoffset clamps: [-0.18 * 51, +0.14 * 51]
HYBRID_ADDROI_MIN_DQP: float = -0.18 * 51.0  # -9.18
HYBRID_ADDROI_MAX_DQP: float = 0.14 * 51.0   # +7.14

GraphPath = namedtuple("GraphPath", ["s0", "name", "s1"])


# ======================================================================================
# 1. Upstream MobileNetV2-SSD-Lite Backbone (`KuntaiDu/AccMPEG/maskgen/SSD/accmpegmodel.py`)
# ======================================================================================


def conv_bn(
    inp: int,
    oup: int,
    stride: int,
    use_batch_norm: bool = True,
    onnx_compatible: bool = False,
) -> nn.Sequential:
    relu_cls = nn.ReLU if onnx_compatible else nn.ReLU6
    if use_batch_norm:
        return nn.Sequential(
            nn.Conv2d(inp, oup, 3, stride, 1, bias=False),
            nn.BatchNorm2d(oup),
            relu_cls(inplace=True),
        )
    return nn.Sequential(
        nn.Conv2d(inp, oup, 3, stride, 1, bias=False),
        relu_cls(inplace=True),
    )


def conv_1x1_bn(
    inp: int,
    oup: int,
    use_batch_norm: bool = True,
    onnx_compatible: bool = False,
) -> nn.Sequential:
    relu_cls = nn.ReLU if onnx_compatible else nn.ReLU6
    if use_batch_norm:
        return nn.Sequential(
            nn.Conv2d(inp, oup, 1, 1, 0, bias=False),
            nn.BatchNorm2d(oup),
            relu_cls(inplace=True),
        )
    return nn.Sequential(
        nn.Conv2d(inp, oup, 1, 1, 0, bias=False),
        relu_cls(inplace=True),
    )


class InvertedResidual(nn.Module):
    """Exact MobileNetV2 InvertedResidual block matching `accmpegmodel.py`."""

    def __init__(
        self,
        inp: int,
        oup: int,
        stride: int,
        expand_ratio: float,
        use_batch_norm: bool = True,
        onnx_compatible: bool = False,
    ) -> None:
        super().__init__()
        relu_cls = nn.ReLU if onnx_compatible else nn.ReLU6
        self.stride = stride
        if stride not in (1, 2):
            raise ValueError(f"Expected stride in {{1, 2}}, got {stride}")

        hidden_dim = round(inp * expand_ratio)
        self.use_res_connect = self.stride == 1 and inp == oup

        if expand_ratio == 1:
            if use_batch_norm:
                self.conv = nn.Sequential(
                    nn.Conv2d(hidden_dim, hidden_dim, 3, stride, 1, groups=hidden_dim, bias=False),
                    nn.BatchNorm2d(hidden_dim),
                    relu_cls(inplace=True),
                    nn.Conv2d(hidden_dim, oup, 1, 1, 0, bias=False),
                    nn.BatchNorm2d(oup),
                )
            else:
                self.conv = nn.Sequential(
                    nn.Conv2d(hidden_dim, hidden_dim, 3, stride, 1, groups=hidden_dim, bias=False),
                    relu_cls(inplace=True),
                    nn.Conv2d(hidden_dim, oup, 1, 1, 0, bias=False),
                )
        else:
            if use_batch_norm:
                self.conv = nn.Sequential(
                    nn.Conv2d(inp, hidden_dim, 1, 1, 0, bias=False),
                    nn.BatchNorm2d(hidden_dim),
                    relu_cls(inplace=True),
                    nn.Conv2d(hidden_dim, hidden_dim, 3, stride, 1, groups=hidden_dim, bias=False),
                    nn.BatchNorm2d(hidden_dim),
                    relu_cls(inplace=True),
                    nn.Conv2d(hidden_dim, oup, 1, 1, 0, bias=False),
                    nn.BatchNorm2d(oup),
                )
            else:
                self.conv = nn.Sequential(
                    nn.Conv2d(inp, hidden_dim, 1, 1, 0, bias=False),
                    relu_cls(inplace=True),
                    nn.Conv2d(hidden_dim, hidden_dim, 3, stride, 1, groups=hidden_dim, bias=False),
                    relu_cls(inplace=True),
                    nn.Conv2d(hidden_dim, oup, 1, 1, 0, bias=False),
                )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.use_res_connect:
            return x + self.conv(x)
        return self.conv(x)


class MobileNetV2(nn.Module):
    """Exact 19-stage MobileNetV2 backbone matching `accmpegmodel.py` and `mb2-ssd-lite`."""

    def __init__(
        self,
        n_class: int = 1000,
        input_size: int = 224,
        width_mult: float = 1.0,
        dropout_ratio: float = 0.2,
        use_batch_norm: bool = True,
        onnx_compatible: bool = False,
    ) -> None:
        super().__init__()
        input_channel = 32
        last_channel = 1280
        inverted_residual_setting = [
            # t, c, n, s
            [1, 16, 1, 1],
            [6, 24, 2, 2],
            [6, 32, 3, 2],
            [6, 64, 4, 2],
            [6, 96, 3, 1],
            [6, 160, 3, 2],
            [6, 320, 1, 1],
        ]

        assert input_size % 32 == 0
        input_channel = int(input_channel * width_mult)
        self.last_channel = int(last_channel * width_mult) if width_mult > 1.0 else last_channel
        layers: List[nn.Module] = [
            conv_bn(3, input_channel, 2, use_batch_norm=use_batch_norm, onnx_compatible=onnx_compatible)
        ]
        for t, c, n, s in inverted_residual_setting:
            output_channel = int(c * width_mult)
            for i in range(n):
                layers.append(
                    InvertedResidual(
                        input_channel,
                        output_channel,
                        s if i == 0 else 1,
                        expand_ratio=t,
                        use_batch_norm=use_batch_norm,
                        onnx_compatible=onnx_compatible,
                    )
                )
                input_channel = output_channel
        layers.append(
            conv_1x1_bn(
                input_channel,
                self.last_channel,
                use_batch_norm=use_batch_norm,
                onnx_compatible=onnx_compatible,
            )
        )
        self.features = nn.Sequential(*layers)
        self.classifier = nn.Sequential(
            nn.Dropout(dropout_ratio),
            nn.Linear(self.last_channel, n_class),
        )
        self._initialize_weights()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = x.mean(3).mean(2)
        return self.classifier(x)

    def _initialize_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                n = m.kernel_size[0] * m.kernel_size[1] * m.out_channels
                m.weight.data.normal_(0, math.sqrt(2.0 / n))
                if m.bias is not None:
                    m.bias.data.zero_()
            elif isinstance(m, nn.BatchNorm2d):
                m.weight.data.fill_(1)
                m.bias.data.zero_()
            elif isinstance(m, nn.Linear):
                m.weight.data.normal_(0, 0.01)
                m.bias.data.zero_()


def SeperableConv2d(
    in_channels: int,
    out_channels: int,
    kernel_size: int = 1,
    stride: int = 1,
    padding: int = 0,
    onnx_compatible: bool = False,
) -> nn.Sequential:
    """Exact depthwise-separable SSD head block (preserving upstream spelling & structure)."""
    relu_cls = nn.ReLU if onnx_compatible else nn.ReLU6
    return nn.Sequential(
        nn.Conv2d(
            in_channels=in_channels,
            out_channels=in_channels,
            kernel_size=kernel_size,
            groups=in_channels,
            stride=stride,
            padding=padding,
        ),
        nn.BatchNorm2d(in_channels),
        relu_cls(),
        nn.Conv2d(in_channels=in_channels, out_channels=out_channels, kernel_size=1),
    )


class SSD(nn.Module):
    """MobileNetV2-SSD-Lite feature/confidence container matching `accmpegmodel.py` keys."""

    def __init__(
        self,
        num_classes: int,
        base_net: nn.Module,
        source_layer_indexes: List[Any],
        extras: nn.ModuleList,
        classification_headers: nn.ModuleList,
        regression_headers: nn.ModuleList,
    ) -> None:
        super().__init__()
        self.num_classes = int(num_classes)
        self.base_net = base_net
        self.source_layer_indexes = source_layer_indexes
        self.extras = extras
        self.classification_headers = classification_headers
        self.regression_headers = regression_headers
        self.source_layer_add_ons = nn.ModuleList(
            [
                t[1]
                for t in source_layer_indexes
                if isinstance(t, tuple) and not isinstance(t, GraphPath)
            ]
        )

    def compute_header(self, i: int, x: torch.Tensor) -> torch.Tensor:
        return self.classification_headers[i](x)

    def load(self, model_path: Union[str, Path]) -> None:
        state = torch.load(model_path, map_location="cpu", weights_only=False)
        self.load_state_dict(state, strict=True)


def create_mobilenetv2_ssd_lite(
    num_classes: int = 21,
    width_mult: float = 1.0,
    use_batch_norm: bool = True,
    onnx_compatible: bool = False,
) -> SSD:
    """Constructs the exact MobileNetV2-SSD-Lite backbone used in `KuntaiDu/AccMPEG`."""
    base_net = MobileNetV2(
        width_mult=width_mult,
        use_batch_norm=use_batch_norm,
        onnx_compatible=onnx_compatible,
    ).features

    source_layer_indexes = [
        GraphPath(14, "conv", 3),
        19,
    ]
    extras = nn.ModuleList(
        [
            InvertedResidual(1280, 512, stride=2, expand_ratio=0.2),
            InvertedResidual(512, 256, stride=2, expand_ratio=0.25),
            InvertedResidual(256, 256, stride=2, expand_ratio=0.5),
            InvertedResidual(256, 64, stride=2, expand_ratio=0.25),
        ]
    )

    regression_headers = nn.ModuleList(
        [
            SeperableConv2d(round(576 * width_mult), 6 * 4, kernel_size=3, padding=1, onnx_compatible=False),
            SeperableConv2d(1280, 6 * 4, kernel_size=3, padding=1, onnx_compatible=False),
            SeperableConv2d(512, 6 * 4, kernel_size=3, padding=1, onnx_compatible=False),
            SeperableConv2d(256, 6 * 4, kernel_size=3, padding=1, onnx_compatible=False),
            SeperableConv2d(256, 6 * 4, kernel_size=3, padding=1, onnx_compatible=False),
            nn.Conv2d(64, 6 * 4, kernel_size=1),
        ]
    )

    classification_headers = nn.ModuleList(
        [
            SeperableConv2d(round(576 * width_mult), 6 * num_classes, kernel_size=3, padding=1),
            SeperableConv2d(1280, 6 * num_classes, kernel_size=3, padding=1),
            SeperableConv2d(512, 6 * num_classes, kernel_size=3, padding=1),
            SeperableConv2d(256, 6 * num_classes, kernel_size=3, padding=1),
            SeperableConv2d(256, 6 * num_classes, kernel_size=3, padding=1),
            nn.Conv2d(64, 6 * num_classes, kernel_size=1),
        ]
    )

    return SSD(
        num_classes=num_classes,
        base_net=base_net,
        source_layer_indexes=source_layer_indexes,
        extras=extras,
        classification_headers=classification_headers,
        regression_headers=regression_headers,
    )


def _transfer_torchvision_mobilenetv2_weights(base_net: nn.Sequential) -> int:
    """
    Transfers ImageNet-pretrained `torchvision.models.mobilenet_v2` feature weights cleanly
    into `AccModel.model.base_net` (identical 19-stage MobileNetV2 Conv2d + BatchNorm2d topology).
    Returns the number of tensors copied.
    """
    from torchvision.models import MobileNet_V2_Weights, mobilenet_v2

    tv_feats = mobilenet_v2(weights=MobileNet_V2_Weights.DEFAULT).features
    src_layers = [m for m in tv_feats.modules() if isinstance(m, (nn.Conv2d, nn.BatchNorm2d))]
    dst_layers = [m for m in base_net.modules() if isinstance(m, (nn.Conv2d, nn.BatchNorm2d))]
    if len(src_layers) != len(dst_layers):
        raise RuntimeError(
            f"MobileNetV2 layer count mismatch: torchvision={len(src_layers)} vs accmpeg={len(dst_layers)}"
        )

    copied = 0
    with torch.no_grad():
        for src_m, dst_m in zip(src_layers, dst_layers):
            if type(src_m) is not type(dst_m):
                raise RuntimeError(f"Layer type mismatch: {type(src_m)} vs {type(dst_m)}")
            for key, src_t in src_m.state_dict().items():
                dst_sd = dst_m.state_dict()
                if key in dst_sd and dst_sd[key].shape == src_t.shape:
                    dst_sd[key].copy_(src_t)
                    copied += 1
    return copied


# ======================================================================================
# 2. Faithful AccModel (`KuntaiDu/AccMPEG/maskgen/SSD/accmpegmodel.py::FCN`)
# ======================================================================================


class AccModel(nn.Module):
    """
    Faithful AccMPEG `AccModel` (`KuntaiDu/AccMPEG/maskgen/SSD/accmpegmodel.py::FCN`):
      - Extracts 6 multi-scale MobileNetV2-SSD-Lite FPN feature maps (`576, 1280, 512, 256, 256, 64`
        = `2,944` ch) and 6 SSD classification confidence maps (`6 x 126 = 756` ch), totaling `3,700` ch.
      - Resizes all 12 multi-scale maps to the exact `16x16` macroblock grid `(H // 16, W // 16)`
        (matching upstream `(45, 80)` at `720x1280` and `(24, 40)` at `384x640`).
      - Runs the exact 3-layer macroblock classifier head `self.process` (`3700 -> 16 -> 16 -> 2`)
        outputting 2-class logits `[B, 2, mb_h, mb_w]` (class 0 = low quality / background,
        class 1 = high quality / AccGrad-critical foreground).
    """

    def __init__(
        self,
        num_classes: int = 21,
        width_mult: float = 1.0,
        tile_size: int = ACCMPEG_TILE_SIZE,
        freeze_backbone: bool = False,
        pretrained_ssd_path: Optional[Union[str, Path]] = None,
        pretrained_accmpeg_path: Optional[Union[str, Path]] = None,
        init_torchvision_backbone: bool = False,
        onnx_compatible: bool = False,
    ) -> None:
        super().__init__()
        self.num_classes = int(num_classes)
        self.width_mult = float(width_mult)
        self.tile_size = int(tile_size)
        self.backbone_frozen = bool(freeze_backbone)
        self.architecture = "SSD"
        self.init_source = "random"

        self.model = create_mobilenetv2_ssd_lite(
            num_classes=self.num_classes,
            width_mult=self.width_mult,
            use_batch_norm=True,
            onnx_compatible=onnx_compatible,
        )

        fpn_ch = round(576 * self.width_mult) + 1280 + 512 + 256 + 256 + 64
        conf_ch = 6 * (6 * self.num_classes)
        total_ch = fpn_ch + conf_ch  # 3700 when width_mult=1.0, num_classes=21

        self.process = nn.Sequential(
            nn.BatchNorm2d(total_ch),
            nn.Conv2d(total_ch, 16, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.BatchNorm2d(16),
            nn.Conv2d(16, 16, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.BatchNorm2d(16),
            nn.Conv2d(16, 2, 3, padding=1),
            nn.BatchNorm2d(2),
        )

        # Load weights in priority order: full upstream AccMPEG ckpt > upstream SSD-Lite > torchvision ImageNet
        if pretrained_accmpeg_path and Path(pretrained_accmpeg_path).is_file():
            self.load_upstream_accmpeg_checkpoint(pretrained_accmpeg_path)
        elif pretrained_ssd_path and Path(pretrained_ssd_path).is_file():
            self.load_upstream_ssd_weights(pretrained_ssd_path)
        elif init_torchvision_backbone:
            self.init_from_torchvision_mobilenet_v2()

        if self.backbone_frozen:
            self.set_freeze_backbone(True)

    def load_upstream_ssd_weights(self, ckpt_path: Union[str, Path]) -> None:
        """Loads official `KuntaiDu/AccMPEG/downloaded_weight/mb2-ssd-lite-mp-0_686.pth` (`strict=True`)."""
        self.model.load(ckpt_path)
        self.init_source = f"upstream_ssd:{Path(ckpt_path).name}"

    def load_upstream_accmpeg_checkpoint(self, ckpt_path: Union[str, Path]) -> None:
        """Loads official `KuntaiDu/AccMPEG/maskgen_pths/*.pth.best` (`strict=True`)."""
        state = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        if isinstance(state, dict) and "state_dict" in state:
            state = state["state_dict"]
        self.load_state_dict(state, strict=True)
        self.init_source = f"upstream_accmpeg:{Path(ckpt_path).name}"

    def init_from_torchvision_mobilenet_v2(self) -> int:
        """Initializes MobileNetV2 `base_net` from torchvision ImageNet weights when SSD-Lite file is absent."""
        n = _transfer_torchvision_mobilenetv2_weights(self.model.base_net)
        self.init_source = f"torchvision_mobilenet_v2_imagenet({n}_tensors)"
        return n

    def set_freeze_backbone(self, freeze: bool) -> None:
        self.backbone_frozen = bool(freeze)
        for p in self.model.parameters():
            p.requires_grad_(not self.backbone_frozen)

    def parameter_groups(self, lr: float, backbone_lr_mult: float = 0.1) -> List[Dict[str, Any]]:
        """Differential learning rates: full `lr` on `process` head, `lr * backbone_lr_mult` on SSD backbone."""
        head_params = [p for p in self.process.parameters() if p.requires_grad]
        backbone_params = [p for p in self.model.parameters() if p.requires_grad]
        groups: List[Dict[str, Any]] = []
        if head_params:
            groups.append({"params": head_params, "lr": float(lr)})
        if backbone_params:
            groups.append({"params": backbone_params, "lr": float(lr) * float(backbone_lr_mult)})
        return groups

    def _extract_ssd_pyramid(
        self, x: torch.Tensor, target_mb_hw: Tuple[int, int]
    ) -> torch.Tensor:
        confidences: List[torch.Tensor] = []
        fpn: List[torch.Tensor] = []
        start_layer_index = 0
        header_index = 0

        for end_layer_index in self.model.source_layer_indexes:
            if isinstance(end_layer_index, GraphPath):
                path = end_layer_index
                end_layer_index = end_layer_index.s0
                added_layer = None
            elif isinstance(end_layer_index, tuple):
                added_layer = end_layer_index[1]
                end_layer_index = end_layer_index[0]
                path = None
            else:
                added_layer = None
                path = None

            for layer in self.model.base_net[start_layer_index:end_layer_index]:
                x = layer(x)
            y = added_layer(x) if added_layer is not None else x

            if path is not None:
                sub = getattr(self.model.base_net[end_layer_index], path.name)
                for layer in sub[: path.s1]:
                    x = layer(x)
                y = x
                for layer in sub[path.s1 :]:
                    x = layer(x)
                end_layer_index += 1

            start_layer_index = end_layer_index
            confidence = self.model.compute_header(header_index, y)
            header_index += 1
            confidences.append(confidence)
            fpn.append(y)

        for layer in self.model.base_net[end_layer_index:]:
            x = layer(x)

        for layer in self.model.extras:
            x = layer(x)
            confidence = self.model.compute_header(header_index, x)
            header_index += 1
            confidences.append(confidence)
            fpn.append(x)

        # Match upstream `F.interpolate(i, (mb_h, mb_w))` (nearest-neighbor to exact macroblock grid)
        conf_cat = torch.cat([F.interpolate(t, size=target_mb_hw, mode="nearest") for t in confidences], dim=1)
        fpn_cat = torch.cat([F.interpolate(t, size=target_mb_hw, mode="nearest") for t in fpn], dim=1)
        return torch.cat([conf_cat, fpn_cat], dim=1)

    def forward(
        self,
        x: torch.Tensor,
        target_mb_hw: Optional[Tuple[int, int]] = None,
    ) -> torch.Tensor:
        """
        Args:
            x: Input frames `[B, 3, H, W]` in `[0, 1]`.
            target_mb_hw: Optional `(mb_h, mb_w)` override; defaults to `(H // tile_size, W // tile_size)`.
        Returns:
            Raw 2-class macroblock importance logits `[B, 2, mb_h, mb_w]`.
        """
        if x.dim() != 4:
            raise ValueError(f"AccModel.forward expects 4D tensor [B, 3, H, W], got {tuple(x.shape)}")
        _, _, h, w = x.shape
        mb_hw = (
            (int(target_mb_hw[0]), int(target_mb_hw[1]))
            if target_mb_hw is not None
            else (max(1, h // self.tile_size), max(1, w // self.tile_size))
        )

        if self.backbone_frozen:
            with torch.no_grad():
                fused = self._extract_ssd_pyramid(x, mb_hw)
        else:
            fused = self._extract_ssd_pyramid(x, mb_hw)

        return self.process(fused)

    @torch.no_grad()
    def predict_fg_prob(
        self,
        x: torch.Tensor,
        target_mb_hw: Optional[Tuple[int, int]] = None,
    ) -> torch.Tensor:
        """Returns foreground (high-AccGrad) probability map `[B, 1, mb_h, mb_w]` in `[0, 1]`."""
        logits = self.forward(x, target_mb_hw=target_mb_hw)
        return logits.softmax(dim=1)[:, 1:2, :, :]

    @torch.no_grad()
    def predict_clip_masks(
        self,
        video_btchw: torch.Tensor,
        *,
        bound: float = ACCMPEG_DEFAULT_BOUND,
        smooth_frames: int = ACCMPEG_DEFAULT_SMOOTH_FRAMES,
        conv_size: int = ACCMPEG_DEFAULT_CONV_SIZE,
        morph_postprocess: bool = False,
        target_mb_hw: Optional[Tuple[int, int]] = None,
        chunk_size: int = 16,
    ) -> Dict[str, torch.Tensor]:
        """
        Runs AccMPEG inference over a video clip `[B, T, 3, H, W]` (or `[T, 3, H, W]`), applying
        upstream temporal smoothing, `bound` thresholding, `conv_size` dilation, and optional
        3x3 morphological opening/closing.

        Returns dict with `[B, T, mb_h, mb_w]` tensors: `probs`, `smoothed_probs`, `binary_mask`.
        """
        squeezed = False
        if video_btchw.dim() == 4:
            video_btchw = video_btchw.unsqueeze(0)
            squeezed = True
        b, t, c, h, w = video_btchw.shape
        flat = video_btchw.reshape(b * t, c, h, w)

        probs_chunks: List[torch.Tensor] = []
        for st in range(0, flat.shape[0], max(1, int(chunk_size))):
            probs_chunks.append(self.predict_fg_prob(flat[st : st + chunk_size], target_mb_hw=target_mb_hw))
        probs_bt = torch.cat(probs_chunks, dim=0).view(b, t, 1, -1, probs_chunks[0].shape[-1])
        mb_h, mb_w = probs_chunks[0].shape[-2], probs_chunks[0].shape[-1]
        probs_bt = probs_bt.view(b, t, 1, mb_h, mb_w)

        smoothed_list: List[torch.Tensor] = []
        binary_list: List[torch.Tensor] = []
        for bi in range(b):
            p_clip = probs_bt[bi]  # [T, 1, mb_h, mb_w]
            sm_clip = temporal_smooth_probs(p_clip, smooth_frames=smooth_frames)
            bin_clip = (sm_clip > float(bound)).float()
            if int(conv_size) > 1:
                bin_clip = dilate_binarize(bin_clip, lower_bound=0.5, kernel_size=int(conv_size))
            if morph_postprocess:
                bin_clip = postprocess_mask(bin_clip, kernel_size=3)
            smoothed_list.append(sm_clip[:, 0])
            binary_list.append(bin_clip[:, 0])

        out = {
            "probs": probs_bt[:, :, 0],
            "smoothed_probs": torch.stack(smoothed_list, dim=0),
            "binary_mask": torch.stack(binary_list, dim=0),
        }
        if squeezed:
            out = {k: v[0] for k, v in out.items()}
        return out

    @torch.no_grad()
    def estimate_gmacs(self, height: int = 384, width: int = 640) -> Dict[str, float]:
        """Counts exact Conv2d/Linear MACs for a single `[1, 3, height, width]` forward pass."""
        total_macs = [0]
        hooks: List[Any] = []

        def _conv_hook(mod: nn.Conv2d, _inp: Any, out: torch.Tensor) -> None:
            out_h, out_w = int(out.shape[-2]), int(out.shape[-1])
            k_h, k_w = mod.kernel_size
            c_in_per_g = mod.in_channels // mod.groups
            total_macs[0] += int(out.shape[0]) * out_h * out_w * mod.out_channels * c_in_per_g * k_h * k_w

        def _lin_hook(mod: nn.Linear, _inp: Any, out: torch.Tensor) -> None:
            total_macs[0] += int(out.numel()) * mod.in_features

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                hooks.append(m.register_forward_hook(_conv_hook))
            elif isinstance(m, nn.Linear):
                hooks.append(m.register_forward_hook(_lin_hook))

        was_training = self.training
        self.eval()
        dev = next(self.parameters()).device
        try:
            dummy = torch.zeros((1, 3, int(height), int(width)), device=dev, dtype=torch.float32)
            _ = self.forward(dummy)
        finally:
            for h_obj in hooks:
                h_obj.remove()
            if was_training:
                self.train()

        params_m = sum(p.numel() for p in self.parameters()) / 1e6
        active_params_m = (
            sum(p.numel() for p in self.parameters())
            - sum(p.numel() for p in self.model.regression_headers.parameters())
        ) / 1e6
        return {
            "gmacs_per_frame": round(float(total_macs[0]) / 1e9, 4),
            "params_millions": round(float(params_m), 4),
            "inference_params_millions": round(float(active_params_m), 4),
        }

    def save(self, path: Union[str, Path]) -> None:
        torch.save(self.state_dict(), path)

    def load(self, path: Union[str, Path]) -> None:
        self.load_upstream_accmpeg_checkpoint(path)


# Ergonomic aliases matching both paper terminology (`AccModel`) and upstream class (`FCN`)
AccMPEGModel = AccModel
FCN = AccModel


# ======================================================================================
# 3. Faithful AccGrad Ground-Truth Label Generation (MLSys '22 Eq. 1 & train_cityscape.py)
# ======================================================================================


def _set_batchnorm_eval(module: nn.Module) -> None:
    """Keeps all BatchNorm layers in eval mode so frozen teacher running stats never mutate."""
    for m in module.modules():
        if isinstance(m, nn.modules.batchnorm._BatchNorm):
            m.eval()


def binarize_accgrad_map(
    accgrad_map: torch.Tensor,
    threshold: Optional[float] = 0.1,
    adaptive_quantile: Optional[float] = None,
    min_fg_frac: float = 0.0,
) -> torch.Tensor:
    """
    Thresholds continuous `16x16` macroblock `AccGrad` maps `[B, 1, mb_h, mb_w]` into
    binary `{0, 1}` high-vs-low quality macroblock labels.
      - If `adaptive_quantile` in `(0, 1)` is given, labels the top `(1 - q)` fraction per frame
        (only among strictly positive AccGrad entries so empty frames stay 0).
      - Otherwise uses fixed `threshold` (e.g., `0.1` on `[0, 1]`-normalized AccGrad as in
        `train_COCO.py`, or `3.0` on raw unnormalized `score_grad` as in `train_cityscape.py`).
    """
    if accgrad_map.dim() == 3:
        accgrad_map = accgrad_map.unsqueeze(1)
    b = accgrad_map.shape[0]
    out = torch.zeros_like(accgrad_map)
    for i in range(b):
        m = accgrad_map[i, 0]
        if float(m.max().item()) <= 1e-12:
            continue
        if adaptive_quantile is not None:
            q_val = float(torch.quantile(m.reshape(-1), float(adaptive_quantile)).item())
            bin_i = (m > max(q_val, 1e-12)).float()
        else:
            thr = 0.1 if threshold is None else float(threshold)
            bin_i = (m > thr).float()
            if min_fg_frac > 0.0 and float(bin_i.mean().item()) < float(min_fg_frac):
                q_val = float(torch.quantile(m.reshape(-1), max(0.0, 1.0 - float(min_fg_frac))).item())
                bin_i = (m >= max(q_val, 1e-12)).float()
        out[i, 0] = bin_i
    return out


def compute_accgrad_labels(
    hq_images: torch.Tensor,
    fpn_teacher: Any,
    *,
    lq_images: Optional[torch.Tensor] = None,
    gt_boxes_batch: Optional[Sequence[torch.Tensor]] = None,
    gt_classes_batch: Optional[Sequence[torch.Tensor]] = None,
    allowed_coco_classes: Optional[Sequence[int]] = None,
    mode: str = "paper_loss_grad",
    tile_size: int = ACCMPEG_TILE_SIZE,
    conf_thresh: float = 0.3,
    normalize: bool = True,
    binarize_threshold: float = 0.1,
    adaptive_quantile: Optional[float] = None,
    lq_blur_sigma: float = 2.0,
) -> Dict[str, torch.Tensor]:
    """
    Computes faithful `16x16` macroblock `AccGrad` sensitivity labels from the single frozen
    server-side `Faster R-CNN ResNet50-FPN v2` teacher (`fpn_teacher.detector`).

    Args:
        hq_images: Clean/high-quality input frames `[B, 3, H, W]` in `[0, 1]`.
        fpn_teacher: `FrozenFPNDetectorTeacher` instance (with `use_yolov8s=False` during training).
        lq_images: Optional low-quality compressed/degraded frames `[B, 3, H, W]` for `paper_loss_grad`.
                   If omitted in `paper_loss_grad`, constructs a deterministic low-quality reference
                   (heavy quantization/blur approximation matching high-QP degradation).
        gt_boxes_batch: Optional per-frame GT boxes `[N_i, 4]` (used only as fallback when
                        `Faster R-CNN` finds 0 pseudo-detections above `conf_thresh`).
        gt_classes_batch: Optional per-frame GT class IDs `[N_i]` aligned with `gt_boxes_batch`.
        allowed_coco_classes: Optional subset of COCO 1-based class IDs to focus sensitivity on.
        mode:
          - `"paper_loss_grad"` (MLSys '22 Eq. 1 + `train_COCO.py` + `fasterrcnn_resnet50.py::calc_loss`):
            Evaluates frozen Faster R-CNN v2 detection loss at `X = L` against clean pseudo-labels
            `D(H)`, backprops w.r.t. input pixels `X`, multiplies by `|H - L|` (Eq. 1), sums L1
            across RGB channels and pools over `16x16` macroblocks via stride-16 sum convolution.
          - `"score_grad"` (upstream `train_cityscape.py:88-151`):
            Backprops `sum(scores)` of frozen Faster R-CNN v2 in `eval()` mode w.r.t. `H`, takes
            pixel L1 gradient norm across RGB, and sums over `16x16` macroblocks via stride-16 conv.
        tile_size: Macroblock size (default `16`).
        conf_thresh: Pseudo-label confidence threshold (default `0.3`, matching `batch_train_cityscape.py`).
        normalize: If True, min-max normalizes each frame's AccGrad map to `[0, 1]` (matching `train_COCO.py`).

    Returns:
        Dict with:
          - `accgrad_map`: `[B, 1, H // tile_size, W // tile_size]` float32 tensor
          - `binary_target`: `[B, 1, H // tile_size, W // tile_size]` float32 binary `{0, 1}` tensor
          - `raw_max`: `[B]` float32 tensor of pre-normalization peak macroblock sensitivity
    """
    if hq_images.dim() != 4:
        raise ValueError(f"Expected 4D [B, 3, H, W] tensor, got {tuple(hq_images.shape)}")
    if mode not in ("paper_loss_grad", "score_grad"):
        raise ValueError(f"Unsupported AccGrad mode: {mode!r} (expected 'paper_loss_grad' or 'score_grad')")

    device = hq_images.device
    b, _, h, w = hq_images.shape
    ts = int(tile_size)
    mb_h, mb_w = max(1, h // ts), max(1, w // ts)
    pool_kernel = torch.ones((1, 1, ts, ts), device=device, dtype=torch.float32)

    hq = hq_images.detach().float().clamp(0.0, 1.0)
    if lq_images is not None:
        lq = lq_images.detach().float().clamp(0.0, 1.0)
    else:
        # High-QP low-quality surrogate (downscale+quantize+upscale) when explicit LQ frame not passed
        down_h, down_w = max(16, h // 4), max(16, w // 4)
        lq_small = F.interpolate(hq, size=(down_h, down_w), mode="bilinear", align_corners=False)
        lq_q = torch.round(lq_small * 16.0) / 16.0
        lq = F.interpolate(lq_q, size=(h, w), mode="bilinear", align_corners=False).clamp(0.0, 1.0)
        if lq_blur_sigma <= 0.0:
            # ImageNet mean reference fallback (matching `train_COCO.py:216`)
            mean_rgb = torch.tensor([0.485, 0.456, 0.406], device=device, dtype=torch.float32).view(1, 3, 1, 1)
            lq = mean_rgb.expand_as(hq).clone()

    detector = getattr(fpn_teacher, "detector", None)
    use_real_det = bool(getattr(fpn_teacher, "use_torchvision", False) and detector is not None)
    allowed_t = (
        torch.tensor(list(allowed_coco_classes), device=device, dtype=torch.long)
        if allowed_coco_classes
        else None
    )

    accgrad_list: List[torch.Tensor] = []
    raw_max_list: List[float] = []

    if use_real_det:
        # Ensure all detector parameters remain frozen (never accumulate weight gradients!)
        for p in detector.parameters():
            p.requires_grad_(False)

        for i in range(b):
            hi = hq[i : i + 1]
            li = lq[i : i + 1]

            if mode == "score_grad":
                detector.eval()
                x_var = hi.detach().clone().requires_grad_(True)
                with torch.enable_grad():
                    dets = detector([x_var[0]])
                    det0 = dets[0]
                    scores = det0["scores"]
                    labels = det0["labels"]
                    keep = scores >= float(conf_thresh)
                    if allowed_t is not None:
                        keep = keep & torch.isin(labels, allowed_t)
                    if bool(keep.any()):
                        scalar = scores[keep].sum()
                        grad_x = torch.autograd.grad(
                            scalar, x_var, retain_graph=False, create_graph=False, allow_unused=True
                        )[0]
                    else:
                        grad_x = None
                if grad_x is None:
                    sens = torch.zeros((1, 1, h, w), device=device, dtype=torch.float32)
                else:
                    sens = grad_x.detach().abs().sum(dim=1, keepdim=True)
            else:
                # mode == "paper_loss_grad": exact MLSys '22 Eq. 1
                # 1. Obtain frozen server-side teacher pseudo-labels D(H)
                detector.eval()
                with torch.no_grad():
                    hq_det = detector([hi[0]])[0]
                    sc = hq_det["scores"]
                    lb = hq_det["labels"]
                    bx = hq_det["boxes"]
                    keep = sc >= float(conf_thresh)
                    if allowed_t is not None:
                        keep = keep & torch.isin(lb, allowed_t)
                    # Filter degenerate zero-area boxes
                    if bool(keep.any()):
                        bx_k = bx[keep]
                        valid_wh = ((bx_k[:, 2] - bx_k[:, 0]) > 1.0) & ((bx_k[:, 3] - bx_k[:, 1]) > 1.0)
                        t_boxes = bx_k[valid_wh]
                        t_labels = lb[keep][valid_wh]
                    else:
                        t_boxes = torch.zeros((0, 4), device=device, dtype=torch.float32)
                        t_labels = torch.zeros((0,), device=device, dtype=torch.long)

                # Fallback to clean GT boxes when detector yields 0 high-confidence boxes
                if t_boxes.shape[0] == 0 and gt_boxes_batch is not None and i < len(gt_boxes_batch):
                    gb = gt_boxes_batch[i].detach().to(device=device, dtype=torch.float32).reshape(-1, 4)
                    vm = (gb[:, 0] >= 0.0) & ((gb[:, 2] - gb[:, 0]) > 1.0) & ((gb[:, 3] - gb[:, 1]) > 1.0)
                    t_boxes = gb[vm]
                    if gt_classes_batch is not None and i < len(gt_classes_batch):
                        gc = gt_classes_batch[i].detach().to(device=device, dtype=torch.long).reshape(-1)
                        t_labels = gc[vm].clamp(min=1)
                    else:
                        t_labels = torch.ones((t_boxes.shape[0],), device=device, dtype=torch.long)

                if t_boxes.shape[0] == 0:
                    sens = torch.zeros((1, 1, h, w), device=device, dtype=torch.float32)
                else:
                    # 2. Compute d L_det(D(X), hat_Y_H) / d X |_{X=L} keeping BN frozen in eval()
                    x_var = li.detach().clone().requires_grad_(True)
                    target = {"boxes": t_boxes.detach(), "labels": t_labels.detach()}
                    try:
                        detector.train()
                        _set_batchnorm_eval(detector)
                        with torch.enable_grad():
                            loss_dict = detector([x_var[0]], [target])
                            total_loss = sum(loss_dict.values())
                            grad_x = torch.autograd.grad(
                                total_loss, x_var, retain_graph=False, create_graph=False, allow_unused=True
                            )[0]
                    finally:
                        detector.eval()

                    if grad_x is None:
                        sens = torch.zeros((1, 1, h, w), device=device, dtype=torch.float32)
                    else:
                        # MLSys '22 Eq. 1: |d Acc / d X|_{X=L} * |H - L|
                        delta_hl = (hi - li).abs().clamp_min(1.0 / 255.0)
                        sens = (grad_x.detach().abs() * delta_hl).sum(dim=1, keepdim=True)

            # Pool pixel sensitivities into non-overlapping 16x16 macroblocks
            mb_map = F.conv2d(sens, pool_kernel, stride=ts)
            if mb_map.shape[-2:] != (mb_h, mb_w):
                mb_map = F.interpolate(mb_map, size=(mb_h, mb_w), mode="nearest")
            mx = float(mb_map.max().item())
            raw_max_list.append(mx)
            if normalize and mx > 1e-12:
                mn = float(mb_map.min().item())
                denom = max(mx - mn, 1e-12)
                mb_map = (mb_map - mn) / denom
            accgrad_list.append(mb_map)
    else:
        # Offline lightweight fallback when real torchvision Faster R-CNN weights are not loaded:
        # Computes genuine autograd input-gradient sensitivity via `fpn_teacher.extract_fast_pyramid`
        # (weighted inside GT boxes if provided, otherwise across the full FPN feature pyramid).
        for i in range(b):
            hi = hq[i : i + 1]
            li = lq[i : i + 1]
            x_var = (hi if mode == "score_grad" else li).detach().clone().requires_grad_(True)
            with torch.enable_grad():
                t_pyr = fpn_teacher.extract_fast_pyramid(hi.detach())
                s_pyr = fpn_teacher.extract_fast_pyramid(x_var)
                fg_spatial: Optional[torch.Tensor] = None
                if gt_boxes_batch is not None and i < len(gt_boxes_batch):
                    gb = gt_boxes_batch[i].detach().to(device=device, dtype=torch.float32).reshape(-1, 4)
                    vm = (gb[:, 0] >= 0.0) & ((gb[:, 2] - gb[:, 0]) > 1.0) & ((gb[:, 3] - gb[:, 1]) > 1.0)
                    if bool(vm.any()):
                        fg_spatial = torch.zeros((1, 1, h, w), device=device, dtype=torch.float32)
                        for box in gb[vm]:
                            x1 = max(0, min(w - 1, int(math.floor(float(box[0])))))
                            y1 = max(0, min(h - 1, int(math.floor(float(box[1])))))
                            x2 = max(x1 + 1, min(w, int(math.ceil(float(box[2])))))
                            y2 = max(y1 + 1, min(h, int(math.ceil(float(box[3])))))
                            fg_spatial[0, 0, y1:y2, x1:x2] = 1.0

                loss_terms: List[torch.Tensor] = []
                for k in t_pyr:
                    ft = t_pyr[k].detach()
                    fs = s_pyr[k]
                    diff_sq = (fs - ft).pow(2) if mode == "paper_loss_grad" else fs.pow(2)
                    if fg_spatial is not None:
                        w_lvl = F.interpolate(fg_spatial, size=fs.shape[-2:], mode="nearest")
                        loss_terms.append((diff_sq * (0.05 + w_lvl)).mean())
                    else:
                        loss_terms.append(diff_sq.mean())
                scalar = sum(loss_terms)
                grad_x = torch.autograd.grad(
                    scalar, x_var, retain_graph=False, create_graph=False, allow_unused=True
                )[0]

            if grad_x is None:
                sens = torch.zeros((1, 1, h, w), device=device, dtype=torch.float32)
            elif mode == "paper_loss_grad":
                delta_hl = (hi - li).abs().clamp_min(1.0 / 255.0)
                sens = (grad_x.detach().abs() * delta_hl).sum(dim=1, keepdim=True)
            else:
                sens = grad_x.detach().abs().sum(dim=1, keepdim=True)

            mb_map = F.conv2d(sens, pool_kernel, stride=ts)
            if mb_map.shape[-2:] != (mb_h, mb_w):
                mb_map = F.interpolate(mb_map, size=(mb_h, mb_w), mode="nearest")
            mx = float(mb_map.max().item())
            raw_max_list.append(mx)
            if normalize and mx > 1e-12:
                mn = float(mb_map.min().item())
                denom = max(mx - mn, 1e-12)
                mb_map = (mb_map - mn) / denom
            accgrad_list.append(mb_map)

    accgrad_map = torch.cat(accgrad_list, dim=0)
    binary_target = binarize_accgrad_map(
        accgrad_map,
        threshold=binarize_threshold,
        adaptive_quantile=adaptive_quantile,
    )
    return {
        "accgrad_map": accgrad_map,
        "binary_target": binary_target,
        "raw_max": torch.tensor(raw_max_list, device=device, dtype=torch.float32),
    }


def compute_accmpeg_loss(
    logits: torch.Tensor,
    accgrad_target: torch.Tensor,
    *,
    loss_mode: str = "weighted_ce",
    threshold: float = 0.1,
    pos_weight: float = 2.0,
    thresh_list: Sequence[float] = (0.1, 0.01),
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """
    Faithful AccMPEG training losses ported from `KuntaiDu/AccMPEG/utilities/loss_utils.py`:
      - `weighted_ce` (`train_cityscape.py::shifted_mse`):
        `CrossEntropyLoss(weight=[1.0, pos_weight])` on binary target `(accgrad > threshold)`.
      - `multi_thresh_ce` (`train_COCO.py::cross_entropy_thresh`):
        Sum of `CrossEntropyLoss(weight=[1.0, pos_weight])` across `thresh_list`.
    """
    if accgrad_target.dim() == 4:
        tgt = accgrad_target[:, 0]
    elif accgrad_target.dim() == 3:
        tgt = accgrad_target
    else:
        raise ValueError(f"Expected 3D or 4D target, got {tuple(accgrad_target.shape)}")

    cls_w = torch.tensor([1.0, float(pos_weight)], device=logits.device, dtype=logits.dtype)
    if loss_mode == "weighted_ce":
        bin_t = (tgt > float(threshold)).long()
        loss = F.cross_entropy(logits, bin_t, weight=cls_w)
        fg_frac = float(bin_t.float().mean().item())
    elif loss_mode == "multi_thresh_ce":
        losses = [
            F.cross_entropy(logits, (tgt > float(th)).long(), weight=cls_w)
            for th in thresh_list
        ]
        loss = sum(losses) / float(max(1, len(losses)))
        fg_frac = float((tgt > float(thresh_list[0])).float().mean().item())
    else:
        raise ValueError(f"Unsupported loss_mode: {loss_mode!r}")

    with torch.no_grad():
        pred_fg = (logits.softmax(dim=1)[:, 1] > ACCMPEG_DEFAULT_BOUND).float()
        pred_fg_frac = float(pred_fg.mean().item())

    return loss, {
        "loss": float(loss.item()),
        "target_fg_frac": round(fg_frac, 4),
        "pred_fg_frac": round(pred_fg_frac, 4),
    }


# ======================================================================================
# 4. Upstream Post-Processing & Binary 2-Level QP -> `HybridX265STE` `addroi` Bridge
# ======================================================================================


def temporal_smooth_probs(
    probs: torch.Tensor,
    smooth_frames: int = ACCMPEG_DEFAULT_SMOOTH_FRAMES,
) -> torch.Tensor:
    """
    Exact upstream temporal smoothing (`compress_blackgen_roi.py:173-180`):
    Splits sequence `[T, 1, mb_h, mb_w]` into chunks of `smooth_frames` and replaces each chunk
    with `0.5 * (chunk[0] + chunk[-1])`. When `smooth_frames <= 1`, returns an unmodified clone.
    """
    if probs.dim() != 4:
        raise ValueError(f"Expected 4D [T, 1, mb_h, mb_w] tensor, got {tuple(probs.shape)}")
    sf = int(smooth_frames)
    out = probs.clone()
    if sf <= 1 or out.shape[0] <= 1:
        return out
    t_len = out.shape[0]
    for st in range(0, t_len, sf):
        ed = min(t_len, st + sf)
        avg = 0.5 * (out[st : st + 1] + out[ed - 1 : ed])
        out[st:ed] = avg
    return out


def dilate_binarize(
    mask: torch.Tensor,
    lower_bound: float = 0.5,
    kernel_size: int = 1,
) -> torch.Tensor:
    """Exact upstream `utilities/mask_utils.py::dilate_binarize`."""
    binary = (mask > float(lower_bound)).float()
    k = int(kernel_size)
    if k <= 1:
        return binary
    if k % 2 == 0:
        raise ValueError(f"dilate_binarize requires odd kernel_size, got {k}")
    kernel = torch.ones((1, 1, k, k), device=mask.device, dtype=torch.float32)
    dilated = F.conv2d(binary, kernel, stride=1, padding=(k - 1) // 2)
    return (dilated > 0.5).float()


def postprocess_mask(mask: torch.Tensor, kernel_size: int = 3) -> torch.Tensor:
    """
    Exact upstream `utilities/mask_utils.py::postprocess_mask`:
    3x3 morphological opening (erode + dilate) to drop isolated speckles, followed by
    3x3 morphological closing (dilate + erode) to fill small holes.
    """
    k = int(kernel_size)
    if k <= 1:
        return (mask > 0.5).float()
    eps = 1e-5
    m = (mask > 0.5).float()
    kernel = torch.ones((1, 1, k, k), device=m.device, dtype=torch.float32)
    pad = (k - 1) // 2
    full_sum = float(k * k)

    # Opening: erode -> dilate
    m = F.conv2d(m, kernel, stride=1, padding=pad)
    m = ((m - full_sum).abs() < eps).float()
    m = F.conv2d(m, kernel, stride=1, padding=pad)
    m = (m > eps).float()

    # Closing: dilate -> erode
    m = F.conv2d(m, kernel, stride=1, padding=pad)
    m = (m > eps).float()
    m = F.conv2d(m, kernel, stride=1, padding=pad)
    m = ((m - full_sum).abs() < eps).float()
    return m


def accmpeg_mask_to_abs_qp_matrix(
    binary_mask: torch.Tensor,
    high_qp: int = ACCMPEG_DEFAULT_HIGH_QP,
    low_qp: int = ACCMPEG_DEFAULT_LOW_QP,
) -> torch.Tensor:
    """
    Exact upstream binary 2-level macroblock QP matrix (`compress_blackgen_roi.py:271-276`):
      - AccGrad-high foreground (`mask == 1`) -> `high_qp` (low QP / high quality, default `30`)
      - AccGrad-low background  (`mask == 0`) -> `low_qp`  (high QP / low quality, default `40`)
    """
    fg = binary_mask > 0.5
    return torch.where(
        fg,
        torch.full_like(binary_mask, int(high_qp), dtype=torch.int32),
        torch.full_like(binary_mask, int(low_qp), dtype=torch.int32),
    )


def accmpeg_mask_to_qp_offsets(
    binary_mask: torch.Tensor,
    *,
    qp_mode: str = "nonneg",
    bg_delta_qp: float = HYBRID_ADDROI_MAX_DQP,
    fg_delta_qp: float = 0.0,
    high_qp: int = ACCMPEG_DEFAULT_HIGH_QP,
    low_qp: int = ACCMPEG_DEFAULT_LOW_QP,
) -> torch.Tensor:
    """
    Bridges AccMPEG's binary 2-level `16x16` macroblock assignment (`1` = AccGrad-high foreground,
    `0` = AccGrad-low background) to `tscope-v4`'s `HybridX265STE` `ffmpeg addroi` `ctu_qp_offsets`
    tensor (`[B, T, H//16, W//16]` or `[T, H//16, W//16]`, clamped to `[-9.18, +7.14]`):

      - `qp_mode="nonneg"` (default, faithful non-negative background coarsening):
          * Foreground (`mask == 1`) -> `Delta-QP = 0.0` (exact base CRF, zero foreground degradation)
          * Background (`mask == 0`) -> `Delta-QP = +bg_delta_qp` (default `+7.14`, hitting
            `HybridX265STE`'s exact `+0.14 * 51` `addroi` qoffset cap)
      - `qp_mode="bidir_gap10"` (exact upstream `low_qp - high_qp = 10` QP separation within `addroi` bounds):
          * Background (`mask == 0`) -> `Delta-QP = +7.14`
          * Foreground (`mask == 1`) -> `Delta-QP = max(-9.18, 7.14 - (low_qp - high_qp))` (`-2.86` for gap=10)
      - `qp_mode="custom"`:
          * Foreground (`mask == 1`) -> `fg_delta_qp`, Background (`mask == 0`) -> `bg_delta_qp`,
            clamped to `[-9.18, +7.14]`.
    """
    fg = binary_mask > 0.5
    if qp_mode == "nonneg":
        fg_val = 0.0
        bg_val = max(0.0, min(HYBRID_ADDROI_MAX_DQP, float(bg_delta_qp)))
    elif qp_mode == "bidir_gap10":
        gap = max(0.0, float(low_qp) - float(high_qp))
        bg_val = HYBRID_ADDROI_MAX_DQP
        fg_val = max(HYBRID_ADDROI_MIN_DQP, bg_val - gap)
    elif qp_mode == "custom":
        fg_val = max(HYBRID_ADDROI_MIN_DQP, min(HYBRID_ADDROI_MAX_DQP, float(fg_delta_qp)))
        bg_val = max(HYBRID_ADDROI_MIN_DQP, min(HYBRID_ADDROI_MAX_DQP, float(bg_delta_qp)))
    else:
        raise ValueError(f"Unsupported qp_mode={qp_mode!r}; expected 'nonneg', 'bidir_gap10', or 'custom'")

    return torch.where(
        fg,
        torch.full_like(binary_mask, fg_val, dtype=torch.float32),
        torch.full_like(binary_mask, bg_val, dtype=torch.float32),
    )
