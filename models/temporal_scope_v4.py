"""T-SCOPE v4 Pretrained Multi-Domain Temporal Pre-Editor (`TemporalSCOPEv4Pretrained`)."""
from typing import Any, Dict, List, Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_checkpoint

from models.temporal_scope import (
    FiLMConvBlock,
    SeverityConditioner,
    TemporalConvGRUCell,
    estimate_global_affine_irls,
    gaussian_blur_5x5,
)


def _compute_smooth_bg_blur(
    i_t: torch.Tensor, bg_blur_strength: nn.Module, c: torch.Tensor
) -> torch.Tensor:
    blur_mild = gaussian_blur_5x5(i_t)
    blur_strong = F.interpolate(
        gaussian_blur_5x5(F.avg_pool2d(blur_mild, kernel_size=2, stride=2)),
        size=i_t.shape[-2:],
        mode="bilinear",
        align_corners=False,
    )
    blur_mix = bg_blur_strength(c).view(-1, 1, 1, 1)
    return (1.0 - blur_mix) * blur_mild + blur_mix * blur_strong


class TemporalSCOPEv4Pretrained(nn.Module):
    """
    Temporal Semantic & Motion Pre-Editor with ImageNet-Pretrained ResNet18 Semantic Encoder:
      - Pretrained `ResNet18` semantic pyramid (`H/2, H/4, H/8, H/16`) gives generalizable
        multi-class & zero-shot foreground semantics across street, driving, drone, and general objects.
      - Paired full-resolution `[I_t, diff_mc_t]` FiLM motion-detail stream + `H/4` `TemporalConvGRUCell`
        with 6-DOF Cauchy-IRLS affine camera motion compensation (`estimate_global_affine_irls`).
      - Full `IWA-Bypass` (`reuse_iframe_qp=True`) and `H//16 x W//16` CTU `addroi` Delta-QP controller,
        preserving 100% API parity with `TemporalSCOPE`.
    """

    def __init__(
        self,
        base_ch: int = 48,
        num_families: int = 2,
        cond_dim: int = 64,
        max_obj_res: float = 0.025,
        max_bg_res: float = 0.03,
        qg_size: int = 16,
        max_delta_qp: float = 4.0,
        keyframe_stride: int = 32,
        pretrained_backbone: bool = True,
        freeze_bn: bool = True,
    ) -> None:
        super().__init__()
        self.base_ch = base_ch
        self.num_families = num_families
        self.cond_dim = cond_dim
        self.max_obj_res = max_obj_res
        self.max_bg_res = max_bg_res
        self.qg_size = qg_size
        self.max_delta_qp = max_delta_qp
        self.keyframe_stride = max(1, int(keyframe_stride))
        self.pretrained_backbone = bool(pretrained_backbone)
        self.freeze_bn = bool(freeze_bn)

        self.conditioner = SeverityConditioner(
            num_families=num_families, family_emb_dim=8, cond_dim=cond_dim
        )

        # Pretrained ResNet18 semantic encoder (stem + layer1..3 -> up to H/16)
        from torchvision.models import ResNet18_Weights, resnet18

        weights = ResNet18_Weights.DEFAULT if self.pretrained_backbone else None
        backbone = resnet18(weights=weights)
        self.backbone_conv1 = backbone.conv1
        self.backbone_bn1 = backbone.bn1
        self.backbone_relu = backbone.relu
        self.backbone_maxpool = backbone.maxpool
        self.backbone_layer1 = backbone.layer1  # H/4, 64ch
        self.backbone_layer2 = backbone.layer2  # H/8, 128ch
        self.backbone_layer3 = backbone.layer3  # H/16, 256ch

        self.register_buffer(
            "imagenet_mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        )
        self.register_buffer(
            "imagenet_std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
        )

        # Semantic 1x1 projections into base_ch space
        self.p16_proj = nn.Sequential(
            nn.Conv2d(256, base_ch * 4, kernel_size=1),
            nn.GroupNorm(min(8, base_ch * 4), base_ch * 4),
            nn.GELU(),
        )
        self.p8_proj = nn.Sequential(
            nn.Conv2d(128, base_ch * 4, kernel_size=1),
            nn.GroupNorm(min(8, base_ch * 4), base_ch * 4),
            nn.GELU(),
        )
        self.p4_proj = nn.Sequential(
            nn.Conv2d(64, base_ch * 2, kernel_size=1),
            nn.GroupNorm(min(8, base_ch * 2), base_ch * 2),
            nn.GELU(),
        )

        # High-frequency full-resolution motion & spatial detail branch
        self.enc_full = FiLMConvBlock(6, base_ch, cond_dim, use_norm=False)
        self.down_m1 = nn.Conv2d(base_ch, base_ch, kernel_size=4, stride=2, padding=1)
        self.enc_m2 = FiLMConvBlock(base_ch, base_ch, cond_dim, use_norm=True)
        self.down_m2 = nn.Conv2d(base_ch, base_ch * 2, kernel_size=4, stride=2, padding=1)
        self.enc_m4 = FiLMConvBlock(base_ch * 2, base_ch * 2, cond_dim, use_norm=True)

        # Semantic + Motion Multi-Scale Fusion & Bottleneck ConvGRU at H/4
        self.ctx_fuse_h8 = FiLMConvBlock(base_ch * 8, base_ch * 4, cond_dim, use_norm=True)
        self.ctx_fuse_h4 = FiLMConvBlock(base_ch * 8, base_ch * 4, cond_dim, use_norm=True)
        self.temporal_gru = TemporalConvGRUCell(base_ch * 4)

        # FiLM Decoder (H/4 -> H/2 -> H)
        self.up2 = nn.Conv2d(base_ch * 4, base_ch * 2, kernel_size=3, padding=1)
        self.dec2 = FiLMConvBlock(
            base_ch * 2 + 64 + base_ch, base_ch * 2, cond_dim, use_norm=True
        )
        self.up1 = nn.Conv2d(base_ch * 2, base_ch, kernel_size=3, padding=1)
        self.dec1 = FiLMConvBlock(base_ch * 2, base_ch, cond_dim, use_norm=False)

        # Output prediction heads (identical contract to TemporalSCOPE)
        self.attn_head = nn.Conv2d(base_ch, 1, kernel_size=3, padding=1)
        self.attn_cond_bias = nn.Linear(cond_dim, 1)
        self.obj_res_head = nn.Conv2d(base_ch, 3, kernel_size=3, padding=1)
        self.bg_res_head = nn.Conv2d(base_ch, 3, kernel_size=3, padding=1)
        self.bg_blur_strength = nn.Sequential(
            nn.Linear(cond_dim, 16),
            nn.GELU(),
            nn.Linear(16, 1),
            nn.Sigmoid(),
        )
        self.bg_temporal_gate = nn.Conv2d(base_ch, 1, kernel_size=3, padding=1)
        nn.init.constant_(self.bg_temporal_gate.bias, 1.5)

        self.inter_refine = nn.Sequential(
            nn.Conv2d(7, 16, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(16, 4, kernel_size=3, padding=1),
        )
        nn.init.zeros_(self.inter_refine[-1].weight)
        nn.init.zeros_(self.inter_refine[-1].bias)

        self.last_forward_stats: Dict[str, Any] = {}

    def _backbone_modules(self) -> Tuple[nn.Module, ...]:
        return (
            self.backbone_conv1,
            self.backbone_bn1,
            self.backbone_relu,
            self.backbone_maxpool,
            self.backbone_layer1,
            self.backbone_layer2,
            self.backbone_layer3,
        )

    def freeze_backbone(self) -> None:
        """Freeze pretrained ResNet18 stem and layers 1..3 for stable warmup."""
        for mod in self._backbone_modules():
            for p in mod.parameters():
                p.requires_grad_(False)

    def unfreeze_backbone(self) -> None:
        """Unfreeze pretrained ResNet18 stem and layers 1..3 for joint fine-tuning."""
        for mod in self._backbone_modules():
            for p in mod.parameters():
                p.requires_grad_(True)

    def train(self, mode: bool = True) -> "TemporalSCOPEv4Pretrained":
        super().train(mode)
        if mode and self.freeze_bn:
            for mod in self._backbone_modules():
                for sub in mod.modules():
                    if isinstance(sub, nn.BatchNorm2d):
                        sub.eval()
        return self

    def parameter_groups(self, lr: float, backbone_lr_mult: float = 0.2) -> List[Dict[str, Any]]:
        """Separates backbone weights (differential LR) from new decoder/temporal/head weights."""
        backbone_ids = {id(p) for mod in self._backbone_modules() for p in mod.parameters()}
        backbone_params = [p for p in self.parameters() if id(p) in backbone_ids]
        head_params = [p for p in self.parameters() if id(p) not in backbone_ids]
        return [
            {"params": head_params, "lr": float(lr)},
            {"params": backbone_params, "lr": float(lr) * float(backbone_lr_mult)},
        ]

    def estimate_gmacs(
        self,
        height: int = 384,
        width: int = 640,
        clip_len: int = 32,
        reuse_iframe_qp: bool = False,
        disable_temporal: bool = False,
        keyframe_stride: Optional[int] = None,
    ) -> Dict[str, float]:
        """Analytical MAC accounting including ResNet18 encoder + motion branch vs IWA-Bypass."""
        c = self.base_ch
        px = float(height * width)
        # ResNet18 conv1 (7x7, 3->64 @ H/2) + layer1..3
        macs_resnet = (
            (px / 4.0) * (3 * 64 * 49)
            + (px / 16.0) * (4 * 64 * 64 * 9)
            + (px / 64.0) * (64 * 128 * 9 + 3 * 128 * 128 * 9 + 64 * 128)
            + (px / 256.0) * (128 * 256 * 9 + 3 * 256 * 256 * 9 + 128 * 256)
        )
        # Motion stream + projections + fusion
        macs_motion = (
            px * (6 * c * 9 + c * c * 9)
            + (px / 4.0) * (c * c * 16 + 2 * c * c * 9)
            + (px / 16.0) * (c * (2 * c) * 16 + 2 * (2 * c) * (2 * c) * 9)
            + (px / 64.0) * ((8 * c) * (4 * c) * 9 + (4 * c) * (4 * c) * 9)
            + (px / 16.0) * ((8 * c) * (4 * c) * 9 + (4 * c) * (4 * c) * 9)
        )
        macs_gru = 0.0 if disable_temporal else (px / 16.0) * ((8 * c) * (8 * c) * 9 + (8 * c) * (4 * c) * 9)
        macs_dec2 = (px / 4.0) * ((4 * c) * (2 * c) * 9 + (3 * c + 64) * (2 * c) * 9 + (2 * c) * (2 * c) * 9)
        macs_dec1 = px * ((2 * c) * c * 9 + (2 * c) * c * 9 + c * c * 9)
        macs_heads = px * (c * 8 * 9 + 75.0)
        full_step_macs = macs_resnet + macs_motion + macs_gru + macs_dec2 + macs_dec1 + macs_heads

        bypass_step_macs = (px / 4.0) * (7 * 16 * 9 + 16 * 4 * 9) + px * 90.0
        mc_pair_macs = 0.0 if (disable_temporal or clip_len <= 1) else px * 420.0

        kf_s = max(1, int(keyframe_stride or self.keyframe_stride))
        if reuse_iframe_qp and (not disable_temporal) and clip_len > 1:
            n_full = sum(1 for s in range(clip_len) if s % kf_s == 0)
            n_bypass = clip_len - n_full
        else:
            n_full = clip_len
            n_bypass = 0

        total_macs = n_full * full_step_macs + n_bypass * bypass_step_macs + max(0, clip_len - 1) * mc_pair_macs
        return {
            "total_gmacs": round(total_macs / 1e9, 4),
            "gmacs_per_frame": round((total_macs / max(1, clip_len)) / 1e9, 4),
            "full_step_gmacs": round(full_step_macs / 1e9, 4),
            "bypass_step_gmacs": round(bypass_step_macs / 1e9, 4),
            "full_unet_steps": int(n_full),
            "bypass_inter_steps": int(n_bypass),
        }

    def compute_ctu_qp_offsets(
        self,
        attn_map: torch.Tensor,
        reuse_iframe_across_gop: bool = False,
        disable_temporal: bool = False,
        halo_kernel: int = 3,
        keyframe_stride: Optional[int] = None,
    ) -> torch.Tensor:
        """Exact QG-level Delta-QP controller matching `TemporalSCOPE`."""
        squeezed = attn_map.dim() == 4
        if squeezed:
            attn_map = attn_map.unsqueeze(1)
        b, t, _, h, w = attn_map.shape
        attn_flat = attn_map.reshape(b * t, 1, h, w)
        if halo_kernel > 1:
            pad = halo_kernel // 2
            attn_guarded = F.max_pool2d(attn_flat, kernel_size=halo_kernel, stride=1, padding=pad)
        else:
            attn_guarded = attn_flat

        avg_qg = F.avg_pool2d(attn_guarded, kernel_size=self.qg_size, stride=self.qg_size)
        max_qg = F.max_pool2d(attn_guarded, kernel_size=self.qg_size, stride=self.qg_size)
        qg_attn = 0.50 * avg_qg + 0.50 * max_qg
        h_qg, w_qg = qg_attn.shape[-2], qg_attn.shape[-1]

        tau = 0.38
        bg_part = F.relu(tau - qg_attn) / tau
        dqp_frame = torch.clamp(self.max_delta_qp * (1.75 * bg_part), min=0.0, max=0.14 * 51.0)
        dqp_frame = dqp_frame.view(b, t, h_qg, w_qg)

        kf_s = max(1, int(keyframe_stride or self.keyframe_stride))
        if reuse_iframe_across_gop and t > 1:
            if t <= kf_s:
                out_qp = dqp_frame[:, 0:1].expand_as(dqp_frame)
            else:
                segs = []
                for start in range(0, t, kf_s):
                    end = min(t, start + kf_s)
                    segs.append(dqp_frame[:, start : start + 1].expand(b, end - start, h_qg, w_qg))
                out_qp = torch.cat(segs, dim=1)
            return out_qp.squeeze(1) if squeezed else out_qp

        if disable_temporal or t <= 1 or self.max_delta_qp <= 0.0:
            return dqp_frame.squeeze(1) if squeezed else dqp_frame

        qg_attn_t = qg_attn.view(b, t, h_qg, w_qg)
        max_qg_t = max_qg.view(b, t, h_qg, w_qg)
        out = [dqp_frame[:, 0]]
        prev_bg = dqp_frame[:, 0]
        for s in range(1, t):
            if s % kf_s == 0:
                prev_bg = dqp_frame[:, s]
                out.append(prev_bg)
                continue
            fg_score = torch.maximum(qg_attn_t[:, s], 0.90 * max_qg_t[:, s])
            fg_safe = 1.0 - torch.clamp((fg_score - 0.24) / 0.12, 0.0, 1.0)
            prev_smooth = 0.5 * prev_bg + 0.5 * F.avg_pool2d(
                prev_bg.unsqueeze(1), kernel_size=3, stride=1, padding=1, count_include_pad=False
            ).squeeze(1)
            prev_carry = torch.maximum(prev_bg, prev_smooth)
            curr = torch.clamp(
                torch.maximum(dqp_frame[:, s], fg_safe * prev_carry),
                min=0.0,
                max=0.14 * 51.0,
            )
            out.append(curr)
            prev_bg = torch.maximum(fg_safe * prev_bg, fg_safe * curr)

        out_qp = torch.stack(out, dim=1)
        return out_qp.squeeze(1) if squeezed else out_qp

    @staticmethod
    def _compute_motion_bg_confidence(
        diff_raw: torch.Tensor, valid_full: Optional[torch.Tensor]
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        diff_mag = diff_raw.abs().mean(dim=1, keepdim=True)
        motion_mag = gaussian_blur_5x5(diff_mag)
        v_mask = valid_full if valid_full is not None else torch.ones_like(motion_mag)
        raw_conf = v_mask * torch.exp(-28.0 * motion_mag) * torch.clamp(
            1.0 - motion_mag / 0.08, 0.0, 1.0
        )
        static_bg_conf = gaussian_blur_5x5(raw_conf)
        return motion_mag, torch.clamp(static_bg_conf, 0.0, 1.0)

    def _extract_resnet_semantics(
        self, i_t: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        x_norm = (i_t - self.imagenet_mean.to(dtype=i_t.dtype)) / self.imagenet_std.to(dtype=i_t.dtype)
        c1_h2 = self.backbone_relu(self.backbone_bn1(self.backbone_conv1(x_norm)))
        pooled = self.backbone_maxpool(c1_h2)
        c2_h4 = self.backbone_layer1(pooled)
        c3_h8 = self.backbone_layer2(c2_h4)
        c4_h16 = self.backbone_layer3(c3_h8)
        return c1_h2, c2_h4, c3_h8, c4_h16

    def forward_single_step(
        self,
        i_t: torch.Tensor,
        i_prev_warped: torch.Tensor,
        c: torch.Tensor,
        h_prev_warped: Optional[torch.Tensor] = None,
        bg_prev_warped: Optional[torch.Tensor] = None,
        eff_attn_prev_warped: Optional[torch.Tensor] = None,
        valid_full: Optional[torch.Tensor] = None,
        valid_h4: Optional[torch.Tensor] = None,
        sev_gate: Optional[torch.Tensor] = None,
        disable_temporal: bool = False,
    ) -> Tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        Optional[torch.Tensor],
        torch.Tensor,
    ]:
        diff_raw = i_t - i_prev_warped
        diff_valid = diff_raw * valid_full if valid_full is not None else diff_raw
        diff_mc_t = torch.sign(diff_valid) * F.relu(diff_valid.abs() - 0.012)
        x_in = torch.cat([i_t, diff_mc_t], dim=1)

        # Dual encoder: Pretrained ResNet18 semantics + Full-res FiLM motion/detail stream
        c1_h2, c2_h4, c3_h8, c4_h16 = self._extract_resnet_semantics(i_t)
        f_full = self.enc_full(x_in, c)
        m_h2 = self.enc_m2(self.down_m1(f_full), c)
        m_h4 = self.enc_m4(self.down_m2(m_h2), c)

        p16 = self.p16_proj(c4_h16)
        p8 = self.p8_proj(c3_h8)
        p4 = self.p4_proj(c2_h4)

        p16_up = F.interpolate(p16, size=p8.shape[-2:], mode="bilinear", align_corners=False)
        ctx_h8 = self.ctx_fuse_h8(torch.cat([p8, p16_up], dim=1), c)

        ctx_h8_up = F.interpolate(ctx_h8, size=p4.shape[-2:], mode="bilinear", align_corners=False)
        if m_h4.shape[-2:] != p4.shape[-2:]:
            m_h4_aligned = F.interpolate(m_h4, size=p4.shape[-2:], mode="bilinear", align_corners=False)
        else:
            m_h4_aligned = m_h4
        f3_ctx = self.ctx_fuse_h4(torch.cat([ctx_h8_up, p4, m_h4_aligned], dim=1), c)

        if disable_temporal:
            h_curr = self.temporal_gru(f3_ctx, None)
        else:
            h_in = (
                h_prev_warped * valid_h4
                if (h_prev_warped is not None and valid_h4 is not None)
                else h_prev_warped
            )
            h_curr = self.temporal_gru(f3_ctx, h_in)

        u2_up = F.interpolate(self.up2(h_curr), size=m_h2.shape[-2:], mode="bilinear", align_corners=False)
        c1_aligned = (
            F.interpolate(c1_h2, size=m_h2.shape[-2:], mode="bilinear", align_corners=False)
            if c1_h2.shape[-2:] != m_h2.shape[-2:]
            else c1_h2
        )
        u2 = self.dec2(torch.cat([u2_up, c1_aligned, m_h2], dim=1), c)

        u1_up = F.interpolate(self.up1(u2), size=f_full.shape[-2:], mode="bilinear", align_corners=False)
        u1 = self.dec1(torch.cat([u1_up, f_full], dim=1), c)

        attn_bias = self.attn_cond_bias(c).view(-1, 1, 1, 1)
        attn_logits = self.attn_head(u1) + attn_bias
        attn_t = torch.sigmoid(attn_logits)

        with torch.amp.autocast(device_type=i_t.device.type, enabled=False):
            u_sat = torch.clamp((attn_t.float() - 0.12) / 0.46, 0.0, 1.0)
            eff_hard = (u_sat * u_sat * (3.0 - 2.0 * u_sat)).to(dtype=i_t.dtype)
            eff_proxy = torch.sigmoid(2.0 * (attn_logits.float() + 0.65)).to(dtype=i_t.dtype)
            eff_attn_raw = eff_proxy + (eff_hard - eff_proxy).detach()

        motion_mag: Optional[torch.Tensor] = None
        static_bg_conf: Optional[torch.Tensor] = None
        if bg_prev_warped is not None or eff_attn_prev_warped is not None:
            motion_mag, static_bg_conf = self._compute_motion_bg_confidence(diff_raw, valid_full)

        if eff_attn_prev_warped is not None and static_bg_conf is not None:
            fg_override = torch.clamp((eff_attn_raw - 0.45) / 0.25, 0.0, 1.0)
            bg_lock_w = (
                0.70
                * static_bg_conf
                * (1.0 - fg_override)
                * torch.clamp(1.0 - eff_attn_prev_warped.detach(), 0.0, 1.0)
            )
            eff_attn_t = (1.0 - bg_lock_w) * eff_attn_raw + bg_lock_w * eff_attn_prev_warped.detach()
        else:
            eff_attn_t = eff_attn_raw

        s_gate = 1.0 if sev_gate is None else sev_gate
        delta_obj_t = (self.max_obj_res * s_gate) * eff_attn_t * torch.tanh(self.obj_res_head(u1))
        delta_bg_raw = self.max_bg_res * torch.tanh(self.bg_res_head(u1))

        i_obj_t = torch.clamp(i_t + delta_obj_t, 0.0, 1.0)
        blur_i_t = _compute_smooth_bg_blur(i_t, self.bg_blur_strength, c)

        if bg_prev_warped is not None and static_bg_conf is not None:
            bg_res_damp = 1.0 - 0.75 * static_bg_conf
            delta_bg_t = bg_res_damp * delta_bg_raw
            i_bg_spatial = torch.clamp(blur_i_t + delta_bg_t, 0.0, 1.0)
            gate_s = gaussian_blur_5x5(torch.sigmoid(self.bg_temporal_gate(u1)))
            temporal_weight = torch.clamp(0.90 * gate_s * static_bg_conf, 0.0, 0.92)
            i_bg_t = temporal_weight * bg_prev_warped + (1.0 - temporal_weight) * i_bg_spatial
        else:
            delta_bg_t = delta_bg_raw
            i_bg_t = torch.clamp(blur_i_t + delta_bg_t, 0.0, 1.0)

        i_edit_t = eff_attn_t * i_obj_t + (1.0 - eff_attn_t) * i_bg_t
        return i_edit_t, attn_t, eff_attn_t, delta_obj_t, delta_bg_t, h_curr, i_bg_t

    def forward_inter_bypass_step(
        self,
        i_t: torch.Tensor,
        i_prev_warped: torch.Tensor,
        c: torch.Tensor,
        attn_prev_warped: torch.Tensor,
        eff_attn_prev_warped: torch.Tensor,
        bg_prev_warped: torch.Tensor,
        valid_full: Optional[torch.Tensor] = None,
        sev_gate: Optional[torch.Tensor] = None,
    ) -> Tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        """Lightweight H/2 inter-frame P-bypass (>95% neural MAC savings)."""
        h, w = i_t.shape[-2], i_t.shape[-1]
        diff_raw = i_t - i_prev_warped
        diff_valid = diff_raw * valid_full if valid_full is not None else diff_raw
        diff_mc_t = torch.sign(diff_valid) * F.relu(diff_valid.abs() - 0.012)

        motion_mag, static_bg_conf = self._compute_motion_bg_confidence(diff_raw, valid_full)

        inp_full = torch.cat([i_t, diff_mc_t, eff_attn_prev_warped], dim=1)
        if h >= 4 and w >= 4:
            inp_half = F.avg_pool2d(inp_full, kernel_size=2, stride=2)
            ref_half = self.inter_refine(inp_half)
            ref_full = F.interpolate(ref_half, size=(h, w), mode="bilinear", align_corners=False)
        else:
            ref_full = self.inter_refine(inp_full)

        d_attn_logit = ref_full[:, :1]
        d_obj_raw = ref_full[:, 1:]

        with torch.amp.autocast(device_type=i_t.device.type, enabled=False):
            mot_promote = torch.clamp((motion_mag.float() - 0.045) / 0.08, 0.0, 1.0)
            base_raw = torch.maximum(attn_prev_warped.float(), 0.80 * mot_promote)
            base_prob = torch.nan_to_num(base_raw, nan=0.5, posinf=1.0 - 1e-4, neginf=1e-4).clamp(
                1e-4, 1.0 - 1e-4
            )
            attn_logits_fp32 = torch.logit(base_prob) + d_attn_logit.float()
            attn_t = torch.sigmoid(attn_logits_fp32).to(dtype=i_t.dtype)

            u_sat = torch.clamp((attn_t.float() - 0.12) / 0.46, 0.0, 1.0)
            eff_hard = (u_sat * u_sat * (3.0 - 2.0 * u_sat)).to(dtype=i_t.dtype)
            eff_proxy = torch.sigmoid(2.0 * (attn_logits_fp32 + 0.65)).to(dtype=i_t.dtype)
            eff_attn_t = eff_proxy + (eff_hard - eff_proxy).detach()

        s_gate = 1.0 if sev_gate is None else sev_gate
        delta_obj_t = (self.max_obj_res * s_gate) * eff_attn_t * torch.tanh(d_obj_raw)
        delta_bg_t = torch.zeros_like(i_t)

        i_obj_t = torch.clamp(i_t + delta_obj_t, 0.0, 1.0)
        blur_i_t = _compute_smooth_bg_blur(i_t, self.bg_blur_strength, c)
        temporal_weight = torch.clamp(0.90 * static_bg_conf, 0.0, 0.92)
        i_bg_t = temporal_weight * bg_prev_warped + (1.0 - temporal_weight) * blur_i_t
        i_edit_t = eff_attn_t * i_obj_t + (1.0 - eff_attn_t) * i_bg_t
        return i_edit_t, attn_t, eff_attn_t, delta_obj_t, delta_bg_t, i_bg_t

    def forward(
        self,
        video: torch.Tensor,
        family_id: torch.Tensor,
        severity: torch.Tensor,
        reuse_iframe_qp: bool = False,
        disable_temporal: bool = False,
        disable_mc: bool = False,
        keyframe_stride: Optional[int] = None,
    ) -> Dict[str, Optional[torch.Tensor]]:
        single_frame_input = video.dim() == 4
        if single_frame_input:
            video = video.unsqueeze(1)

        b, t, _, h, w = video.shape
        kf_s = max(1, int(keyframe_stride or self.keyframe_stride))
        c = self.conditioner(family_id, severity)
        sev_t = severity.to(device=video.device, dtype=video.dtype).reshape(-1)
        if sev_t.numel() == 1 and b > 1:
            sev_t = sev_t.expand(b)
        sev_gate = 0.30 + 0.70 * torch.clamp(sev_t.view(b, 1, 1, 1), 0.0, 1.0)

        use_motion_comp = (t > 1) and (not disable_temporal)
        aligned_prev_orig: Optional[torch.Tensor] = None
        warp_valid_mask: Optional[torch.Tensor] = None
        aligned_prev_edit: Optional[torch.Tensor] = None
        grid_full_pairs: Optional[torch.Tensor] = None
        grid_h4_pairs: Optional[torch.Tensor] = None
        valid_h4_pairs: Optional[torch.Tensor] = None
        is_static_pairs: Optional[torch.Tensor] = None
        st_mask_flat: Optional[torch.Tensor] = None

        if use_motion_comp:
            bt_pairs = b * (t - 1)
            prev_flat = video[:, :-1].reshape(bt_pairs, 3, h, w)
            curr_flat = video[:, 1:].reshape(bt_pairs, 3, h, w)
            with torch.no_grad():
                h4, w4 = max(1, h // 4), max(1, w // 4)
                if disable_mc:
                    thetas_flat = torch.zeros((bt_pairs, 2, 3), device=video.device, dtype=torch.float32)
                    thetas_flat[:, 0, 0] = 1.0
                    thetas_flat[:, 1, 1] = 1.0
                    is_static_flat = torch.ones((bt_pairs,), device=video.device, dtype=torch.bool)
                else:
                    thetas_flat, is_static_flat = estimate_global_affine_irls(prev_flat, curr_flat)

                grid_full_flat = F.affine_grid(
                    thetas_flat.to(dtype=video.dtype), size=(bt_pairs, 3, h, w), align_corners=False
                )
                grid_h4_flat = F.affine_grid(
                    thetas_flat.to(dtype=video.dtype),
                    size=(bt_pairs, self.base_ch * 4, h4, w4),
                    align_corners=False,
                )
                warped_orig = F.grid_sample(
                    prev_flat, grid_full_flat, mode="bilinear", padding_mode="border", align_corners=False
                )
                valid_raw = (
                    (grid_full_flat[..., 0].abs() <= 0.985) & (grid_full_flat[..., 1].abs() <= 0.985)
                ).to(dtype=video.dtype).unsqueeze(1)
                valid_h4_raw = (
                    (grid_h4_flat[..., 0].abs() <= 0.96) & (grid_h4_flat[..., 1].abs() <= 0.96)
                ).to(dtype=video.dtype).unsqueeze(1)
                st_mask_flat = is_static_flat.view(bt_pairs, 1, 1, 1)
                aligned_prev_orig = torch.where(st_mask_flat, prev_flat, warped_orig).view(
                    b, t - 1, 3, h, w
                )
                warp_valid_mask = torch.where(
                    st_mask_flat, torch.ones_like(valid_raw), valid_raw
                ).view(b, t - 1, 1, h, w)
                valid_h4_pairs = torch.where(
                    st_mask_flat, torch.ones_like(valid_h4_raw), valid_h4_raw
                ).view(b, t - 1, 1, h4, w4)
                grid_full_pairs = grid_full_flat.view(b, t - 1, h, w, 2)
                grid_h4_pairs = grid_h4_flat.view(b, t - 1, h4, w4, 2)
                is_static_pairs = is_static_flat.view(b, t - 1)

        edits, attns, eff_attns, d_objs, d_bgs = [], [], [], [], []
        h_prev: Optional[torch.Tensor] = None
        bg_prev: Optional[torch.Tensor] = None
        attn_prev: Optional[torch.Tensor] = None
        eff_attn_prev: Optional[torch.Tensor] = None

        use_ckpt = self.training and torch.is_grad_enabled() and t > 1
        full_unet_steps = 0
        bypass_inter_steps = 0

        def _warp_2d_map(
            tensor_2d: Optional[torch.Tensor],
            grid_2d: torch.Tensor,
            st_mask: torch.Tensor,
            all_static: bool,
            pad_mode: str = "border",
        ) -> Optional[torch.Tensor]:
            if tensor_2d is None or all_static:
                return tensor_2d
            return torch.where(
                st_mask,
                tensor_2d,
                F.grid_sample(
                    tensor_2d,
                    grid_2d.to(dtype=tensor_2d.dtype),
                    mode="bilinear",
                    padding_mode=pad_mode,
                    align_corners=False,
                ),
            )

        for step in range(t):
            i_t = video[:, step]
            is_keyframe = disable_temporal or (step == 0) or (
                reuse_iframe_qp and (step % kf_s == 0)
            )
            run_bypass = (
                reuse_iframe_qp
                and (not disable_temporal)
                and (step % kf_s != 0)
                and (attn_prev is not None)
                and (eff_attn_prev is not None)
                and (bg_prev is not None)
            )

            if disable_temporal or step == 0:
                i_prev_w = i_t
                valid_full_s: Optional[torch.Tensor] = None
                valid_h4_s: Optional[torch.Tensor] = None
                h_prev_w = None
                bg_prev_w = None
                attn_prev_w = None
                eff_attn_prev_w = None
            else:
                p_idx = step - 1
                assert aligned_prev_orig is not None and warp_valid_mask is not None
                assert (
                    is_static_pairs is not None
                    and grid_full_pairs is not None
                    and grid_h4_pairs is not None
                    and valid_h4_pairs is not None
                )
                i_prev_w = aligned_prev_orig[:, p_idx]
                valid_full_s = warp_valid_mask[:, p_idx]
                valid_h4_s = valid_h4_pairs[:, p_idx]
                all_static = bool(is_static_pairs[:, p_idx].all())
                st_step = is_static_pairs[:, p_idx].view(b, 1, 1, 1)
                grid_f = grid_full_pairs[:, p_idx]
                grid_4 = grid_h4_pairs[:, p_idx]

                h_prev_w = (
                    None
                    if run_bypass
                    else _warp_2d_map(h_prev, grid_4, st_step, all_static, pad_mode="zeros")
                )
                bg_prev_w = _warp_2d_map(bg_prev, grid_f, st_step, all_static, pad_mode="border")
                attn_prev_w = _warp_2d_map(attn_prev, grid_f, st_step, all_static, pad_mode="zeros")
                eff_attn_prev_w = _warp_2d_map(
                    eff_attn_prev, grid_f, st_step, all_static, pad_mode="zeros"
                )

            if run_bypass:
                assert attn_prev_w is not None and eff_attn_prev_w is not None and bg_prev_w is not None
                bypass_inter_steps += 1
                i_edit_t, attn_t, eff_attn_t, d_obj_t, d_bg_t, bg_prev = self.forward_inter_bypass_step(
                    i_t,
                    i_prev_w,
                    c,
                    attn_prev_w,
                    eff_attn_prev_w,
                    bg_prev_w,
                    valid_full_s,
                    sev_gate,
                )
            else:
                full_unet_steps += 1
                if is_keyframe and reuse_iframe_qp and step > 0:
                    h_prev_w = None
                if use_ckpt:
                    i_edit_t, attn_t, eff_attn_t, d_obj_t, d_bg_t, h_prev, bg_prev = grad_checkpoint(
                        self.forward_single_step,
                        i_t,
                        i_prev_w,
                        c,
                        h_prev_w,
                        bg_prev_w,
                        eff_attn_prev_w,
                        valid_full_s,
                        valid_h4_s,
                        sev_gate,
                        disable_temporal,
                        use_reentrant=False,
                    )
                else:
                    i_edit_t, attn_t, eff_attn_t, d_obj_t, d_bg_t, h_prev, bg_prev = self.forward_single_step(
                        i_t,
                        i_prev_w,
                        c,
                        h_prev_w,
                        bg_prev_w,
                        eff_attn_prev_w,
                        valid_full_s,
                        valid_h4_s,
                        sev_gate,
                        disable_temporal,
                    )

            attn_prev = attn_t
            eff_attn_prev = eff_attn_t
            edits.append(i_edit_t)
            attns.append(attn_t)
            eff_attns.append(eff_attn_t)
            d_objs.append(d_obj_t)
            d_bgs.append(d_bg_t)

        gmac_info = self.estimate_gmacs(
            height=h,
            width=w,
            clip_len=t,
            reuse_iframe_qp=reuse_iframe_qp,
            disable_temporal=disable_temporal,
            keyframe_stride=kf_s,
        )
        gmac_info["full_unet_steps"] = full_unet_steps
        gmac_info["bypass_inter_steps"] = bypass_inter_steps
        self.last_forward_stats = gmac_info

        i_edit = torch.stack(edits, dim=1)
        attn_map = torch.stack(attns, dim=1)
        eff_attn_map = torch.stack(eff_attns, dim=1)
        delta_obj = torch.stack(d_objs, dim=1)
        delta_bg = torch.stack(d_bgs, dim=1)
        ctu_qp_offsets = self.compute_ctu_qp_offsets(
            eff_attn_map,
            reuse_iframe_across_gop=reuse_iframe_qp,
            disable_temporal=disable_temporal,
            halo_kernel=3,
            keyframe_stride=kf_s,
        )

        if use_motion_comp:
            assert grid_full_pairs is not None and st_mask_flat is not None
            bt_pairs = b * (t - 1)
            prev_edit_flat = i_edit[:, :-1].reshape(bt_pairs, 3, h, w)
            warped_edit = F.grid_sample(
                prev_edit_flat,
                grid_full_pairs.reshape(bt_pairs, h, w, 2).to(dtype=i_edit.dtype),
                mode="bilinear",
                padding_mode="border",
                align_corners=False,
            )
            aligned_prev_edit = torch.where(st_mask_flat, prev_edit_flat, warped_edit).view(
                b, t - 1, 3, h, w
            )

        if single_frame_input:
            return {
                "i_edit": i_edit.squeeze(1),
                "attn_map": attn_map.squeeze(1),
                "eff_attn_map": eff_attn_map.squeeze(1),
                "delta_obj": delta_obj.squeeze(1),
                "delta_bg": delta_bg.squeeze(1),
                "ctu_qp_offsets": ctu_qp_offsets.squeeze(1),
                "aligned_prev_edit": None,
                "aligned_prev_orig": None,
                "warp_valid_mask": None,
            }

        return {
            "i_edit": i_edit,
            "attn_map": attn_map,
            "eff_attn_map": eff_attn_map,
            "delta_obj": delta_obj,
            "delta_bg": delta_bg,
            "ctu_qp_offsets": ctu_qp_offsets,
            "aligned_prev_edit": aligned_prev_edit,
            "aligned_prev_orig": aligned_prev_orig,
            "warp_valid_mask": warp_valid_mask,
        }
