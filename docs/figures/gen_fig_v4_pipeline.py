#!/usr/bin/env python3
"""Generate T-SCOPE v4 Multi-Domain Dual-Mode Pipeline Figure (PNG 300 DPI + PDF)."""

from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Polygon, Circle, Rectangle
from PIL import Image


def _load_sample_frames(fig_dir: Path) -> list[np.ndarray]:
    strip_path = fig_dir / "mot17_real_thumbs.jpg"
    if strip_path.is_file():
        strip = Image.open(strip_path).convert("RGB")
        tw = strip.width // 5
        th = strip.height
        if tw >= 64 and th >= 48:
            return [
                np.asarray(strip.crop((i * tw, 0, (i + 1) * tw, th)), dtype=np.float32) / 255.0
                for i in range(5)
            ]
    rng = np.random.default_rng(2026)
    return [np.clip(rng.uniform(0.3, 0.7, (96, 150, 3)), 0, 1).astype(np.float32) for _ in range(5)]


def _shear_image(ax, img, x0, y0, w, h, shear_y=2.4, zorder=5, border_col="#1F2937", lw=1.1):
    gh, gw = 96, 150
    pil_im = Image.fromarray((np.clip(img, 0.0, 1.0) * 255).astype(np.uint8)).resize(
        (gw, gh), Image.Resampling.LANCZOS
    )
    arr = np.asarray(pil_im, dtype=np.float32) / 255.0
    u = np.linspace(0.0, 1.0, gw + 1)
    v = np.linspace(0.0, 1.0, gh + 1)
    uu, vv = np.meshgrid(u, v)
    X = x0 + uu * w
    Y = (y0 + (1.0 - vv) * h) + uu * shear_y
    ax.pcolormesh(X, Y, arr, shading="flat", zorder=zorder, rasterized=True)
    outline = Polygon(
        [(x0, y0), (x0 + w, y0 + shear_y), (x0 + w, y0 + h + shear_y), (x0, y0 + h)],
        closed=True, facecolor="none", edgecolor=border_col, linewidth=lw, joinstyle="round", zorder=zorder + 0.2,
    )
    ax.add_patch(outline)


def _pill(ax, x, y, w, h, fc, ec, radius=1.2, lw=1.3, ls="-", zorder=3):
    patch = FancyBboxPatch(
        (x, y), w, h, boxstyle=f"round,pad=0.0,rounding_size={radius}",
        facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=zorder,
    )
    ax.add_patch(patch)


def _cuboid(ax, x, y, w, h, dx, dy, fc, tc, sc, ec="#2B3440", lw=0.95, zorder=5):
    ax.add_patch(Polygon([(x, y), (x + w, y), (x + w, y + h), (x, y + h)], closed=True, facecolor=fc, edgecolor=ec, lw=lw, joinstyle="round", zorder=zorder))
    ax.add_patch(Polygon([(x, y + h), (x + dx, y + h + dy), (x + w + dx, y + h + dy), (x + w, y + h)], closed=True, facecolor=tc, edgecolor=ec, lw=lw, joinstyle="round", zorder=zorder))
    ax.add_patch(Polygon([(x + w, y), (x + w + dx, y + dy), (x + w + dx, y + h + dy), (x + w, y + h)], closed=True, facecolor=sc, edgecolor=ec, lw=lw, joinstyle="round", zorder=zorder))


def _arrow(ax, p1, p2, col, lw=1.75, ls="-", style="-|>", rad=0.0, ms=10.5, zorder=7):
    conn = f"arc3,rad={rad}" if rad != 0.0 else "arc3"
    ax.add_patch(FancyArrowPatch(p1, p2, arrowstyle=style, color=col, linewidth=lw, linestyle=ls, connectionstyle=conn, mutation_scale=ms, zorder=zorder))


def _poly_arrow(ax, pts, col, lw=1.75, ls="-", ms=10.5, zorder=7):
    if len(pts) > 2:
        ax.plot([p[0] for p in pts[:-1]], [p[1] for p in pts[:-1]], color=col, linewidth=lw, linestyle=ls, solid_capstyle="round", solid_joinstyle="round", zorder=zorder)
    _arrow(ax, pts[-2], pts[-1], col=col, lw=lw, ls=ls, ms=ms, zorder=zorder)


def _dqp_heatmap(ax, x, y, w, h, zorder=6):
    ny, nx = 8, 12
    grid = np.ones((ny, nx), dtype=np.float32) * 0.82
    for cy, cx in [(4, 3), (4, 8)]:
        for dy in range(-2, 3):
            for dx in range(-1, 2):
                yy, xx = cy + dy, cx + dx
                if 0 <= yy < ny and 0 <= xx < nx:
                    dist = max(abs(dy) - 1, abs(dx))
                    grid[yy, xx] = 0.05 if dist <= 0 else min(grid[yy, xx], 0.28)
    cmap = plt.get_cmap("YlOrBr")
    rgb = cmap(grid)[..., :3]
    rgb[grid < 0.15] = [0.22, 0.49, 0.78]
    rgb[(grid >= 0.15) & (grid < 0.35)] = [0.70, 0.84, 0.94]
    cw, ch = w / nx, h / ny
    for r in range(ny):
        for c in range(nx):
            ax.add_patch(Rectangle((x + c * cw, y + (ny - 1 - r) * ch), cw, ch, facecolor=rgb[r, c], edgecolor="#FFFFFF", lw=0.32, zorder=zorder))
    ax.add_patch(Rectangle((x, y), w, h, facecolor="none", edgecolor="#334155", lw=0.95, zorder=zorder + 0.2))


def create_v4_pipeline(output_png: Path, output_pdf: Path) -> None:
    frames = _load_sample_frames(output_png.resolve().parent)

    plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial", "sans-serif"]
    plt.rcParams["mathtext.fontset"] = "stixsans"

    fig, ax = plt.subplots(figsize=(15.0, 8.4), dpi=300)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.set_aspect("auto")
    ax.axis("off")

    CANVAS_BG = "#F6F7F9"
    CANVAS_BD = "#94A3B8"
    COL_FWD = "#1E293B"
    COL_STE = "#B91C1C"
    COL_IWA = "#0F766E"
    COL_FULL = "#1D4ED8"
    COL_DQP = "#C2410C"

    # =========================================================================
    # PANEL (a): MULTI-DOMAIN HYBRID-STE TRAINING & DUAL-MODE DEPLOYMENT
    # =========================================================================
    _pill(ax, 1.5, 53.8, 97.0, 44.6, fc=CANVAS_BG, ec=CANVAS_BD, radius=2.6, lw=1.4, zorder=1)
    ax.text(
        50.0, 50.8,
        "(a) Multi-Domain Single-Teacher Hybrid-STE Training & Standard-Compliant Multi-Codec Deployment",
        ha="center", va="center", fontsize=10.2, fontweight="bold", color="#0F172A",
    )

    # 1. Input 4-Domain Video Stack
    for idx, (dx, dy) in enumerate([(0.0, 0.0), (2.2, 1.1), (4.4, 2.2)]):
        _shear_image(ax, frames[idx], x0=3.6 + dx, y0=71.2 - dy * 0.4, w=7.2, h=13.4, shear_y=2.4, zorder=4 + idx)
    ax.text(9.3, 66.4, r"4-Domain Input $\{I_t\}$", ha="center", va="center", fontsize=8.8, fontweight="bold", color="#0F172A")
    ax.text(9.3, 62.6, "MOT17 · KITTI-MOTS\nVisDrone · DAVIS (32f, 4:2:0)", ha="center", va="center", fontsize=7.0, color="#475569")

    # Legend in Panel (a) bottom-left
    _arrow(ax, (17.2, 63.0), (21.2, 63.0), col=COL_FWD, lw=1.7, ms=9)
    ax.text(21.7, 63.0, "Forward / Standard Bitstream", ha="left", va="center", fontsize=7.3, color="#1E293B")
    _arrow(ax, (17.2, 59.5), (21.2, 59.5), col=COL_STE, lw=1.7, ls="--", ms=9)
    ax.text(21.7, 59.5, "Hybrid STE Backward Grad", ha="left", va="center", fontsize=7.3, color=COL_STE)
    _arrow(ax, (17.2, 56.0), (21.2, 56.0), col=COL_IWA, lw=1.7, ls="--", ms=9)
    ax.text(21.7, 56.0, "IWA Mode (>198 FPS, -96.7% GMACs)", ha="left", va="center", fontsize=7.3, color=COL_IWA)

    _arrow(ax, (16.2, 79.0), (21.0, 79.0), col=COL_FWD, lw=1.9)

    # 2. T-SCOPE v4 Pre-Editor Container + Dual Selling-Point Mode Badges
    _pill(ax, 21.2, 66.8, 25.0, 28.8, fc="#FEF3C7", ec="#D97706", radius=1.8, lw=1.35, zorder=2)
    ax.text(33.7, 93.4, "T-SCOPE v4 Pre-Editor (7.83M)", ha="center", va="center", fontsize=8.7, fontweight="bold", color="#78350F", zorder=5)
    ax.text(33.7, 90.4, "ResNet-18 FiLM + IRLS + ConvGRU + Halo QG", ha="center", va="center", fontsize=6.9, color="#92400E", zorder=5)

    # Mode 1: T-SCOPE Full Badge
    _pill(ax, 22.3, 79.2, 22.8, 8.6, fc="#EFF6FF", ec=COL_FULL, radius=1.1, lw=1.35, zorder=4)
    ax.text(33.7, 84.9, "Mode 1: T-SCOPE Full (Max Compression)", ha="center", va="center", fontsize=7.1, fontweight="bold", color=COL_FULL, zorder=5)
    ax.text(33.7, 81.4, "MC + ConvGRU per frame · up to -62.2% BD-BR", ha="center", va="center", fontsize=6.5, color="#1E3A8A", zorder=5)

    # Mode 2: T-SCOPE IWA Badge
    _pill(ax, 22.3, 68.5, 22.8, 8.8, fc="#F0FDFA", ec=COL_IWA, radius=1.1, lw=1.35, zorder=4)
    ax.text(33.7, 74.3, "Mode 2: T-SCOPE IWA (Real-Time >198 FPS)", ha="center", va="center", fontsize=7.1, fontweight="bold", color=COL_IWA, zorder=5)
    ax.text(33.7, 70.8, "I-frame Key + P-Bypass · 198–815 FPS · 30.3x GMACs", ha="center", va="center", fontsize=6.4, color="#115E59", zorder=5)

    # 3. Coupled Codecs (Real Bitstream Top, Differentiable Proxy Bottom)
    _pill(ax, 51.2, 81.8, 20.2, 13.6, fc="#FFEDD5", ec="#EA580C", radius=1.4, lw=1.35, zorder=3)
    ax.text(61.3, 93.3, "Real 4:2:0 Standard Codecs", ha="center", va="center", fontsize=8.2, fontweight="bold", color="#7C2D12", zorder=5)
    _pill(ax, 52.4, 83.2, 17.8, 7.6, fc="#FFF7ED", ec="#C2410C", radius=0.8, lw=1.0, zorder=4)
    ax.text(61.3, 88.2, "HEVC (x265 LDP/RA) · H.264 (x264)", ha="center", va="center", fontsize=6.9, fontweight="bold", color="#9A3412", zorder=5)
    ax.text(61.3, 85.0, "Zero-Shot: VP9 & SVT-AV1 + addroi QG", ha="center", va="center", fontsize=6.7, color="#7C2D12", zorder=5)

    _pill(ax, 51.2, 62.8, 20.2, 13.0, fc="#E0F2FE", ec="#0284C7", radius=1.4, lw=1.35, zorder=3)
    ax.text(61.3, 73.7, "Differentiable Codec Proxy", ha="center", va="center", fontsize=8.2, fontweight="bold", color="#0C4A6E", zorder=5)
    ax.text(61.3, 69.8, "8x8 DCT + 16x16 MC + Smoothstep STE", ha="center", va="center", fontsize=6.9, color="#0369A1", zorder=5)
    ax.text(61.3, 65.5, r"Losses: $\mathcal{L}_{\mathrm{task}} + \mathcal{L}_{\mathrm{rate}} + \mathcal{L}_{\mathrm{bg}} + \mathcal{L}_{\mathrm{temp}}$", ha="center", va="center", fontsize=7.2, fontweight="bold", color="#0C4A6E", zorder=5)

    # Pre-Editor -> Codecs & STE bridge
    _poly_arrow(ax, [(46.2, 86.2), (48.4, 86.2), (48.4, 89.2), (51.0, 89.2)], col=COL_FWD, lw=1.85)
    _poly_arrow(ax, [(46.2, 82.0), (49.1, 82.0), (49.1, 85.2), (51.0, 85.2)], col=COL_DQP, lw=1.45, ls="--", ms=9)
    ax.text(48.6, 79.8, "addroi", ha="center", va="center", fontsize=6.5, fontweight="bold", color=COL_DQP)
    _poly_arrow(ax, [(46.2, 71.8), (48.4, 71.8), (48.4, 69.3), (51.0, 69.3)], col=COL_STE, lw=1.6, ls="--")
    _arrow(ax, (61.3, 81.6), (61.3, 76.0), col=COL_STE, lw=1.6, ls="--", style="<|-|>", ms=9)
    ax.text(64.5, 78.8, "STE", ha="center", va="center", fontsize=7.5, fontweight="bold", color=COL_STE, bbox=dict(boxstyle="round,pad=0.12", facecolor=CANVAS_BG, edgecolor="none"), zorder=8)

    # 4. Vision Task Analyzers (Right Green Container)
    _pill(ax, 76.2, 59.8, 20.6, 35.6, fc="#DCFCE7", ec="#16A34A", radius=1.6, lw=1.35, zorder=3)
    ax.text(86.5, 93.1, "Vision Task Analyzers", ha="center", va="center", fontsize=8.8, fontweight="bold", color="#14532D", zorder=5)

    _pill(ax, 77.6, 81.2, 17.8, 9.4, fc="#FEF2F2", ec="#DC2626", radius=1.0, lw=1.15, zorder=4)
    ax.text(86.5, 87.6, "Train: Single Frozen Teacher", ha="center", va="center", fontsize=7.4, fontweight="bold", color="#991B1B", zorder=5)
    ax.text(86.5, 83.8, "Faster R-CNN R50-FPN v2\n(use_yolov8s = False)", ha="center", va="center", fontsize=6.8, color="#7F1D1D", zorder=5)

    _pill(ax, 77.6, 61.8, 17.8, 17.2, fc="#F0FDF4", ec="#15803D", radius=1.0, lw=1.15, zorder=4)
    ax.text(86.5, 76.5, "Zero-Shot Eval (3 Tasks)", ha="center", va="center", fontsize=7.5, fontweight="bold", color="#14532D", zorder=5)
    ax.text(
        86.5, 68.8,
        "1. Det (5x): FRCNN · YOLOv8s\n   RT-DETR · RetinaNet · FCOS\n2. MOT: ByteTrack (HOTA/MOTA)\n3. InstSeg: Mask R-CNN & YOLO-seg",
        ha="center", va="center", fontsize=6.6, color="#166534", zorder=5,
    )

    _poly_arrow(ax, [(71.5, 88.6), (73.4, 88.6), (73.4, 71.5), (76.0, 71.5)], col=COL_FWD, lw=1.85)
    _poly_arrow(ax, [(71.5, 69.3), (74.5, 69.3), (74.5, 85.8), (77.4, 85.8)], col=COL_STE, lw=1.6, ls="--")

    # =========================================================================
    # PANEL (b): TWO-BRANCH SPATIO-TEMPORAL ARCHITECTURE (v4_resnet18)
    # =========================================================================
    _pill(ax, 1.5, 4.4, 97.0, 43.2, fc=CANVAS_BG, ec=CANVAS_BD, radius=2.6, lw=1.4, zorder=1)
    ax.text(
        50.0, 1.6,
        "(b) T-SCOPE v4 Two-Branch Spatio-Temporal Architecture (ResNet-18 FiLM + 6-DOF IRLS + Halo-Guarded QG)",
        ha="center", va="center", fontsize=10.2, fontweight="bold", color="#0F172A",
    )

    TEMP_F, TEMP_T, TEMP_S = "#9DC183", "#B9D6A3", "#769B5E"
    SPAT_F, SPAT_T, SPAT_S = "#6D94C5", "#96B7E0", "#4A6E9E"
    TEMP_ARR = "#3F6E2E"
    SPAT_ARR = "#1E40AF"

    # Legend top-right of Panel (b)
    _arrow(ax, (74.5, 44.6), (78.8, 44.6), col=TEMP_ARR, lw=1.7, ms=9)
    ax.text(79.4, 44.6, "Temporal / MC Stabilization", ha="left", va="center", fontsize=7.4, color="#1E293B")
    _arrow(ax, (74.5, 41.4), (78.8, 41.4), col=SPAT_ARR, lw=1.7, ms=9)
    ax.text(79.4, 41.4, "Spatial ResNet-18 FiLM U-Net", ha="left", va="center", fontsize=7.4, color="#1E293B")

    # Input Tensor Cuboids
    ax.text(8.4, 42.2, r"$[I_{t-1}, I_t]$", ha="center", va="center", fontsize=8.6, fontweight="bold", color="#0F172A")
    _cuboid(ax, 4.2, 23.6, 2.0, 11.4, 1.6, 1.9, SPAT_F, SPAT_T, SPAT_S, zorder=4)
    _cuboid(ax, 6.8, 22.6, 2.0, 11.4, 1.6, 1.9, "#CD8858", "#E0A67E", "#A16238", zorder=5)
    _cuboid(ax, 9.4, 21.6, 2.0, 11.4, 1.6, 1.9, SPAT_F, SPAT_T, SPAT_S, zorder=6)
    ax.text(7.2, 19.0, r"$H \times W \times 3$", ha="center", va="center", fontsize=7.4, color="#334155")

    # Identity skip line for Smoothstep FG Protection
    _poly_arrow(ax, [(10.4, 21.5), (10.4, 7.6), (74.6, 7.6), (74.6, 17.5)], col="#334155", lw=1.35, ms=9, zorder=5)
    ax.text(42.5, 9.2, r"Clean Foreground Identity Skip $I_t$ (Smoothstep STE Protection)", ha="center", va="center", fontsize=7.4, color="#334155")

    # UPPER BRANCH: Temporal MC + ConvGRU + BG EMA + IWA P-Bypass
    _poly_arrow(ax, [(13.2, 32.8), (16.4, 32.8), (16.4, 35.6), (19.0, 35.6)], col=TEMP_ARR, lw=1.8)
    _pill(ax, 19.2, 32.6, 9.8, 6.0, fc="#DCFCE7", ec="#3F6E2E", radius=0.8, lw=1.15, zorder=5)
    ax.text(24.1, 35.6, "6-DOF Cauchy-IRLS\n+ Coring (FP32)", ha="center", va="center", fontsize=7.3, fontweight="bold", color="#14532D", zorder=6)

    _arrow(ax, (29.1, 35.6), (32.2, 35.6), col=TEMP_ARR, lw=1.8)
    _cuboid(ax, 32.5, 31.2, 2.5, 8.6, 1.4, 1.7, TEMP_F, TEMP_T, TEMP_S, zorder=5)
    ax.text(34.3, 29.2, r"$\Delta I_{\mathrm{MC},t}$", ha="center", va="center", fontsize=7.7, fontweight="bold", color="#1E293B")

    _arrow(ax, (36.8, 35.6), (40.0, 35.6), col=TEMP_ARR, lw=1.8)
    _pill(ax, 40.2, 32.6, 10.0, 6.0, fc="#DCFCE7", ec="#3F6E2E", radius=0.8, lw=1.15, zorder=5)
    ax.text(45.2, 35.6, "Warped H/4\nConvGRU", ha="center", va="center", fontsize=7.4, fontweight="bold", color="#14532D", zorder=6)

    _arrow(ax, (50.3, 35.6), (53.4, 35.6), col=TEMP_ARR, lw=1.8)
    _cuboid(ax, 53.7, 32.0, 2.4, 7.0, 1.3, 1.6, TEMP_F, TEMP_T, TEMP_S, zorder=5)
    ax.text(55.4, 29.8, r"$H/4 \times W/4$", ha="center", va="center", fontsize=7.2, color="#334155")

    _arrow(ax, (57.7, 35.6), (60.8, 35.6), col=TEMP_ARR, lw=1.8)
    _pill(ax, 61.0, 32.6, 9.6, 6.0, fc="#DCFCE7", ec="#3F6E2E", radius=0.8, lw=1.15, zorder=5)
    ax.text(65.8, 35.6, "Locked\nBG EMA", ha="center", va="center", fontsize=7.4, fontweight="bold", color="#14532D", zorder=6)

    # Dashed Teal IWA P-Bypass Arc
    _arrow(ax, (24.1, 38.8), (65.8, 38.8), col=COL_IWA, lw=1.6, ls="--", rad=-0.17, ms=9.5, zorder=7)
    ax.text(
        45.0, 44.8,
        "IWA P-Bypass (30.3x lower GMACs, >198 FPS @ 1080p)",
        ha="center", va="center", fontsize=7.5, fontweight="bold", color=COL_IWA,
        bbox=dict(boxstyle="round,pad=0.14", facecolor=CANVAS_BG, edgecolor="none"), zorder=8,
    )

    # LOWER BRANCH: Spatial ImageNet ResNet-18 FiLM Decoder + 3x3 Halo Guard
    _poly_arrow(ax, [(13.2, 25.4), (16.4, 25.4), (16.4, 19.6), (19.0, 19.6)], col=SPAT_ARR, lw=1.8)
    _pill(ax, 19.2, 16.6, 9.8, 6.0, fc="#DBEAFE", ec=SPAT_ARR, radius=0.8, lw=1.15, zorder=5)
    ax.text(24.1, 19.6, "FiLM Cond\n" + r"$(f, s)$", ha="center", va="center", fontsize=7.4, fontweight="bold", color="#1E3A8A", zorder=6)

    _arrow(ax, (29.1, 19.6), (32.2, 19.6), col=SPAT_ARR, lw=1.8)
    _cuboid(ax, 32.5, 14.6, 2.2, 9.8, 1.4, 1.7, SPAT_F, SPAT_T, SPAT_S, zorder=5)
    _cuboid(ax, 36.4, 15.9, 2.5, 7.2, 1.3, 1.5, SPAT_F, SPAT_T, SPAT_S, zorder=6)
    ax.text(35.8, 12.4, "ImageNet ResNet-18\nFiLM Encoder", ha="center", va="center", fontsize=7.1, fontweight="bold", color="#1E3A8A")

    _arrow(ax, (45.2, 32.4), (45.2, 22.8), col="#334155", lw=1.45, ls="--", style="<|-|>", ms=8.5, zorder=6)

    _arrow(ax, (40.5, 19.6), (43.2, 19.6), col=SPAT_ARR, lw=1.8)
    _pill(ax, 43.4, 16.6, 8.2, 6.0, fc="#DBEAFE", ec=SPAT_ARR, radius=0.8, lw=1.15, zorder=5)
    ax.text(47.5, 19.6, "Decoder +\nSkip Fusion", ha="center", va="center", fontsize=7.3, fontweight="bold", color="#1E3A8A", zorder=6)

    _arrow(ax, (51.7, 19.6), (54.2, 19.6), col=SPAT_ARR, lw=1.8)
    _cuboid(ax, 54.5, 14.6, 2.3, 9.8, 1.4, 1.7, SPAT_F, SPAT_T, SPAT_S, zorder=5)
    ax.text(56.3, 12.4, r"$A_t^{\mathrm{eff}}, \Delta I_t$", ha="center", va="center", fontsize=7.4, color="#1E293B")

    _arrow(ax, (58.5, 19.6), (60.8, 19.6), col=SPAT_ARR, lw=1.8)
    _pill(ax, 61.0, 16.6, 9.6, 6.0, fc="#DBEAFE", ec=SPAT_ARR, radius=0.8, lw=1.15, zorder=5)
    ax.text(65.8, 19.6, "Smoothstep\n+ 3x3 Halo", ha="center", va="center", fontsize=7.3, fontweight="bold", color="#1E3A8A", zorder=6)

    # Merge Circle & Dual Outputs
    ax.add_patch(Circle((74.6, 19.6), radius=1.95, facecolor="#FFFFFF", edgecolor="#0F172A", lw=1.5, zorder=7))
    ax.text(74.6, 19.6, r"$\oplus$", ha="center", va="center", fontsize=12.5, fontweight="bold", color="#0F172A", zorder=8)
    _poly_arrow(ax, [(70.7, 35.6), (74.6, 35.6), (74.6, 21.8)], col=TEMP_ARR, lw=1.8)
    _arrow(ax, (70.7, 19.6), (72.5, 19.6), col=SPAT_ARR, lw=1.8)

    _poly_arrow(ax, [(76.6, 19.6), (80.0, 19.6), (80.0, 29.8), (83.2, 29.8)], col="#0F172A", lw=1.85)
    _shear_image(ax, frames[0], x0=83.8, y0=23.6, w=7.2, h=12.2, shear_y=2.4, zorder=6)
    ax.text(87.8, 21.0, r"Edited Frame $I_{\mathrm{edit},t}$", ha="center", va="center", fontsize=8.2, fontweight="bold", color="#0F172A")

    _poly_arrow(ax, [(65.8, 16.5), (65.8, 13.4), (83.4, 13.4)], col=COL_DQP, lw=1.7, ls="--")
    _dqp_heatmap(ax, 84.0, 9.8, 7.6, 6.8, zorder=6)
    ax.text(87.8, 7.8, r"40x24 QG $\Delta\mathrm{QP}\in[0,+7.14]$", ha="center", va="center", fontsize=7.6, fontweight="bold", color=COL_DQP)

    output_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_png, dpi=300, bbox_inches="tight", pad_inches=0.08, facecolor="#FFFFFF")
    fig.savefig(output_pdf, bbox_inches="tight", pad_inches=0.08, facecolor="#FFFFFF")
    plt.close(fig)
    print(f"Saved {output_png} and {output_pdf}")


if __name__ == "__main__":
    fig_dir = Path(__file__).resolve().parent
    create_v4_pipeline(
        fig_dir / "fig_v4_pipeline_overview.png",
        fig_dir / "fig_v4_pipeline_overview.pdf",
    )
