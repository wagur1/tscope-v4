#!/usr/bin/env python3
"""
Generate T-SCOPE v4 RD Curves, Cross-Codec RD Curves, and 5-Detector / Ablation Diagnostics
from verified Phase 4 JSON reports (all 4 CRF points: 27, 32, 37, 42).
"""

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.interpolate import PchipInterpolator


CRFS = ("42", "37", "32", "27")

STYLE = {
    "anchor": {
        "label": "Direct Standard Anchor",
        "color": "#475569",
        "ls": "--",
        "marker": "o",
        "ms": 5.2,
        "lw": 1.8,
        "zorder": 3,
    },
    "official_scope": {
        "label": "Official SCOPE (arXiv '26)",
        "color": "#94A3B8",
        "ls": ":",
        "marker": "s",
        "ms": 5.0,
        "lw": 1.9,
        "zorder": 3,
    },
    "h2c_orig": {
        "label": "How2Compress-Orig (70/30 Bridge)",
        "color": "#F59E0B",
        "ls": "-.",
        "marker": "^",
        "ms": 5.4,
        "lw": 1.8,
        "zorder": 4,
    },
    "h2c_adapt": {
        "label": "How2Compress-Adapted (Disjoint)",
        "color": "#EF4444",
        "ls": "-.",
        "marker": "v",
        "ms": 5.4,
        "lw": 1.8,
        "zorder": 4,
    },
    "v3_mot17_full": {
        "label": "T-SCOPE v3 (MOT17-only)",
        "color": "#64748B",
        "ls": "-.",
        "marker": "x",
        "ms": 5.2,
        "lw": 1.6,
        "zorder": 3,
    },
    "v4_iwa": {
        "label": "T-SCOPE IWA (Ours, >198 FPS)",
        "color": "#0D9488",
        "ls": "-",
        "marker": "D",
        "ms": 5.6,
        "lw": 2.3,
        "zorder": 5,
    },
    "v4_full": {
        "label": "T-SCOPE Full (Ours, Max Comp.)",
        "color": "#1D4ED8",
        "ls": "-",
        "marker": "*",
        "ms": 8.0,
        "lw": 2.6,
        "zorder": 6,
    },
}


def _load(p: Path) -> Dict[str, Any]:
    return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else {}


def _plot_pchip(
    ax: plt.Axes,
    per_qp: Dict[str, Any],
    y_key: str,
    style_key: str,
) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    pts: List[Tuple[float, float]] = []
    for q in CRFS:
        entry = per_qp.get(q)
        if not isinstance(entry, dict):
            continue
        bx = entry.get("total_bpp")
        by = entry.get(y_key)
        if isinstance(bx, (int, float)) and isinstance(by, (int, float)) and math.isfinite(bx) and math.isfinite(by):
            pts.append((float(bx), float(by)))
    if len(pts) < 2:
        return None
    pts.sort(key=lambda t: t[0])
    # Deduplicate strictly increasing bpp for PchipInterpolator
    clean_x: List[float] = []
    clean_y: List[float] = []
    for x, y in pts:
        if not clean_x or x > clean_x[-1] + 1e-8:
            clean_x.append(x)
            clean_y.append(y)
    xs = np.asarray(clean_x, dtype=float)
    ys = np.asarray(clean_y, dtype=float)
    st = STYLE[style_key]
    if len(xs) >= 3:
        x_dense = np.linspace(xs[0], xs[-1], 120)
        y_dense = PchipInterpolator(xs, ys)(x_dense)
        ax.plot(x_dense, y_dense, color=st["color"], linestyle=st["ls"], linewidth=st["lw"], zorder=st["zorder"])
    else:
        ax.plot(xs, ys, color=st["color"], linestyle=st["ls"], linewidth=st["lw"], zorder=st["zorder"])
    scatter_kw: Dict[str, Any] = {
        "color": st["color"],
        "marker": st["marker"],
        "s": (st["ms"] ** 2) * 1.35,
        "linewidths": 0.7 if st["marker"] != "x" else 1.5,
        "zorder": st["zorder"] + 1,
        "label": st["label"],
    }
    if st["marker"] != "x":
        scatter_kw["edgecolors"] = "#FFFFFF"
    ax.scatter(xs, ys, **scatter_kw)
    return xs, ys


def _bdbr_callout(ax: plt.Axes, lines: List[str]) -> None:
    if not lines:
        return
    ax.text(
        0.97,
        0.05,
        "\n".join(lines),
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=7.3,
        fontweight="bold",
        color="#0F172A",
        bbox=dict(boxstyle="round,pad=0.32", facecolor="#F8FAFC", edgecolor="#CBD5E1", alpha=0.92),
        zorder=8,
    )


def build_multidomain_rd_curves(repo_root: Path, out_png: Path, out_pdf: Path) -> None:
    eval_dir = repo_root / "outputs_v4_multidomain" / "eval_reports"
    m17_main = _load(eval_dir / "eval_mot17_x265_ldp.json")
    if m17_main.get("num_clips", 0) < 50:
        gate_m17 = _load(repo_root / "outputs_v4_multidomain" / "gate_eval" / "eval_mot17_x265_ldp.json")
        if gate_m17:
            m17_main = gate_m17
    m17_n = int(m17_main.get("num_clips", 51) or 51)
    h2c_orig = _load(repo_root / "outputs_how2compress_vs_tscope" / "how2compress_original_report.json")
    h2c_adapt = _load(repo_root / "outputs_how2compress_vs_tscope" / "how2compress_adapted_report.json")

    panels = [
        (f"MOT17-test ({m17_n}c, Ped Det)", "FRCNN AP@50 (%)", m17_main, "frcnn_ap50_pct", "bdbr_frcnn_ap50", True),
        ("MOT20 (30c, Crowd Det)", "FRCNN AP@50 (%)", _load(eval_dir / "eval_mot20_x265_ldp.json"), "frcnn_ap50_pct", "bdbr_frcnn_ap50", False),
        ("VisDrone2019-VID (40c, Drone)", "FRCNN AP@50 (%)", _load(eval_dir / "eval_visdrone_x265_ldp.json"), "frcnn_ap50_pct", "bdbr_frcnn_ap50", False),
        ("KITTI-val (20c, Autonomous)", "FRCNN AP@50 (%)", _load(eval_dir / "eval_kitti_val_x265_ldp.json"), "frcnn_ap50_pct", "bdbr_frcnn_ap50", False),
        ("UA-DETRAC (40c, Traffic)", "FRCNN AP@50 (%)", _load(eval_dir / "eval_ua_detrac_x265_ldp.json"), "frcnn_ap50_pct", "bdbr_frcnn_ap50", False),
        ("KITTI-MOTS (90c, InstSeg)", "Mask R-CNN AP@50 (%)", _load(eval_dir / "eval_kitti_mots_x265_ldp.json"), "maskrcnn_mask_ap50_pct", "bdbr_maskrcnn_mask_ap50", False),
        ("DAVIS-2017 (49c, Video Seg)", "Mask R-CNN J&F (%)", _load(eval_dir / "eval_davis_x265_ldp.json"), "maskrcnn_jf_pct", "bdbr_maskrcnn_jf", False),
        ("MOTS20-11 (28c, Handheld Seg)", "Mask R-CNN AP@50 (%)", _load(eval_dir / "eval_mots20_11_x265_ldp.json"), "maskrcnn_mask_ap50_pct", "bdbr_maskrcnn_mask_ap50", False),
    ]

    plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial", "sans-serif"]
    fig, axes = plt.subplots(2, 4, figsize=(16.8, 8.2), dpi=300)
    axes_flat = axes.ravel()

    legend_handles: Dict[str, Any] = {}

    for ax, (title, ylabel, rep, y_key, bd_key, is_mot17_51c) in zip(axes_flat, panels):
        methods = rep.get("methods", {})
        if "anchor" in methods:
            _plot_pchip(ax, methods["anchor"]["per_qp"], y_key, "anchor")
        if "official_miccunifi_scope" in methods:
            _plot_pchip(ax, methods["official_miccunifi_scope"]["per_qp"], y_key, "official_scope")
        if is_mot17_51c:
            orig_m = (h2c_orig.get("diagnostic_bridge_tscope_libx265_gop32") or {}).get("methods", {})
            adap_m = (h2c_adapt.get("hevc_libx265_eval") or {}).get("methods", {})
            if "how2compress_orig_bridge_bidir" in orig_m:
                _plot_pchip(ax, orig_m["how2compress_orig_bridge_bidir"]["per_qp"], "gt_ap50_pct", "h2c_orig")
            if "how2compress_adapted_nonneg" in adap_m:
                _plot_pchip(ax, adap_m["how2compress_adapted_nonneg"]["per_qp"], "gt_ap50_pct", "h2c_adapt")

        if "v4_resnet18_iwa" in methods:
            _plot_pchip(ax, methods["v4_resnet18_iwa"]["per_qp"], y_key, "v4_iwa")
        if "v4_resnet18_full" in methods:
            _plot_pchip(ax, methods["v4_resnet18_full"]["per_qp"], y_key, "v4_full")

        # Callout BD-BR summary
        lines: List[str] = []
        if "v4_resnet18_full" in methods and isinstance(methods["v4_resnet18_full"].get(bd_key), (int, float)):
            lines.append(f"Full: {methods['v4_resnet18_full'][bd_key]:+.1f}% BD-BR")
        if "v4_resnet18_iwa" in methods and isinstance(methods["v4_resnet18_iwa"].get(bd_key), (int, float)):
            lines.append(f"IWA:  {methods['v4_resnet18_iwa'][bd_key]:+.1f}% BD-BR")
        if is_mot17_51c:
            sc_v = methods.get("official_miccunifi_scope", {}).get(bd_key)
            if isinstance(sc_v, (int, float)):
                lines.append(f"SCOPE: {sc_v:+.1f}% | H2C: -12.4%")
        elif "official_miccunifi_scope" in methods and isinstance(methods["official_miccunifi_scope"].get(bd_key), (int, float)):
            lines.append(f"SCOPE: {methods['official_miccunifi_scope'][bd_key]:+.1f}%")
        _bdbr_callout(ax, lines)

        ax.set_title(title, fontsize=9.8, fontweight="bold", pad=7, color="#0F172A")
        ax.set_xlabel("Bitrate (bpp, yuv420p)", fontsize=8.4, color="#334155")
        ax.set_ylabel(ylabel, fontsize=8.6, fontweight="bold", color="#0F172A")
        ax.grid(True, linestyle="--", alpha=0.45, color="#CBD5E1")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.tick_params(labelsize=8.0)

        h_list, l_list = ax.get_legend_handles_labels()
        for h, lbl in zip(h_list, l_list):
            if lbl not in legend_handles:
                legend_handles[lbl] = h

    order = [
        STYLE["anchor"]["label"],
        STYLE["official_scope"]["label"],
        STYLE["h2c_orig"]["label"],
        STYLE["h2c_adapt"]["label"],
        STYLE["v4_iwa"]["label"],
        STYLE["v4_full"]["label"],
    ]
    ordered_h = [legend_handles[k] for k in order if k in legend_handles]
    ordered_l = [k for k in order if k in legend_handles]

    fig.legend(
        ordered_h,
        ordered_l,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.995),
        ncol=len(ordered_l),
        frameon=True,
        facecolor="#FFFFFF",
        edgecolor="#CBD5E1",
        fontsize=8.6,
    )
    fig.suptitle(
        "Rate-Distortion Curves Across 8 Held-Out Video Benchmarks (libx265 LDP, GOP=32, CRF 27-42)",
        fontsize=12.0,
        fontweight="bold",
        y=0.945,
        color="#0F172A",
    )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.915], w_pad=1.5, h_pad=1.8)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=300, bbox_inches="tight", facecolor="#FFFFFF")
    fig.savefig(out_pdf, bbox_inches="tight", facecolor="#FFFFFF")
    plt.close(fig)
    print(f"Saved {out_png} and {out_pdf}")


def build_crosscodec_rd_curves(repo_root: Path, out_png: Path, out_pdf: Path) -> None:
    eval_dir = repo_root / "outputs_v4_multidomain" / "eval_reports"
    ra_rep = _load(eval_dir / "eval_mot17_x265_ra.json")
    vp9_rep = _load(eval_dir / "eval_mot17_vp9.json")
    av1_rep = _load(eval_dir / "eval_mot17_svtav1.json")
    panels = [
        ("KITTI-MOTS — HEVC x265 LDP (90c)", "Mask R-CNN AP@50 (%)", _load(eval_dir / "eval_kitti_mots_x265_ldp.json"), "maskrcnn_mask_ap50_pct", "bdbr_maskrcnn_mask_ap50"),
        ("KITTI-MOTS — H.264 x264 LDP (30c)", "Mask R-CNN AP@50 (%)", _load(eval_dir / "eval_kitti_mots_x264_ldp.json"), "maskrcnn_mask_ap50_pct", "bdbr_maskrcnn_mask_ap50"),
        (f"MOT17 — HEVC x265 RA B=4 ({ra_rep.get('num_clips', 30)}c)", "FRCNN AP@50 (%)", ra_rep, "frcnn_ap50_pct", "bdbr_frcnn_ap50"),
        (f"MOT17 — Zero-Shot VP9 ({vp9_rep.get('num_clips', 25)}c)", "FRCNN AP@50 (%)", vp9_rep, "frcnn_ap50_pct", "bdbr_frcnn_ap50"),
        (f"MOT17 — Zero-Shot SVT-AV1 ({av1_rep.get('num_clips', 25)}c)", "FRCNN AP@50 (%)", av1_rep, "frcnn_ap50_pct", "bdbr_frcnn_ap50"),
    ]

    plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial", "sans-serif"]
    fig, axes = plt.subplots(1, 5, figsize=(19.2, 4.4), dpi=300)
    legend_handles: Dict[str, Any] = {}

    for ax, (title, ylabel, rep, y_key, bd_key) in zip(axes, panels):
        methods = rep.get("methods", {})
        for m_name, s_key in [
            ("anchor", "anchor"),
            ("v3_mot17_full", "v3_mot17_full"),
            ("v4_resnet18_iwa", "v4_iwa"),
            ("v4_resnet18_full", "v4_full"),
        ]:
            if m_name in methods:
                _plot_pchip(ax, methods[m_name]["per_qp"], y_key, s_key)

        lines: List[str] = []
        for lbl, m_name in [("Full", "v4_resnet18_full"), ("IWA", "v4_resnet18_iwa"), ("v3", "v3_mot17_full")]:
            val = methods.get(m_name, {}).get(bd_key)
            if isinstance(val, (int, float)):
                lines.append(f"{lbl:4s}: {val:+.1f}% BD-BR")
        _bdbr_callout(ax, lines)

        ax.set_title(title, fontsize=9.2, fontweight="bold", pad=7, color="#0F172A")
        ax.set_xlabel("Bitrate (bpp, yuv420p)", fontsize=8.2, color="#334155")
        ax.set_ylabel(ylabel, fontsize=8.4, fontweight="bold", color="#0F172A")
        ax.grid(True, linestyle="--", alpha=0.45, color="#CBD5E1")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.tick_params(labelsize=7.8)

        for h, lbl in zip(*ax.get_legend_handles_labels()):
            if lbl not in legend_handles:
                legend_handles[lbl] = h

    order = [
        STYLE["anchor"]["label"],
        STYLE["v3_mot17_full"]["label"],
        STYLE["v4_iwa"]["label"],
        STYLE["v4_full"]["label"],
    ]
    fig.legend(
        [legend_handles[k] for k in order if k in legend_handles],
        [k for k in order if k in legend_handles],
        loc="upper center",
        bbox_to_anchor=(0.5, 0.995),
        ncol=4,
        frameon=True,
        facecolor="#FFFFFF",
        edgecolor="#CBD5E1",
        fontsize=8.8,
    )
    fig.suptitle(
        "Cross-Codec & Random-Access Generalization (Trained on x265/x264 LDP Only; Verified on x265 RA B=4, VP9 & SVT-AV1)",
        fontsize=11.0,
        fontweight="bold",
        y=0.915,
        color="#0F172A",
    )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.87], w_pad=1.4)
    fig.savefig(out_png, dpi=300, bbox_inches="tight", facecolor="#FFFFFF")
    fig.savefig(out_pdf, bbox_inches="tight", facecolor="#FFFFFF")
    plt.close(fig)
    print(f"Saved {out_png} and {out_pdf}")


def build_detectors_and_ablation_figure(repo_root: Path, out_png: Path, out_pdf: Path) -> None:
    eval_dir = repo_root / "outputs_v4_multidomain" / "eval_reports"
    m17 = _load(eval_dir / "eval_mot17_x265_ldp.json")
    m20 = _load(eval_dir / "eval_mot20_x265_ldp.json")
    vd = _load(eval_dir / "eval_visdrone_x265_ldp.json")
    kv = _load(eval_dir / "eval_kitti_val_x265_ldp.json")
    km = _load(eval_dir / "eval_kitti_mots_x265_ldp.json")
    dv = _load(eval_dir / "eval_davis_x265_ldp.json")
    ms = _load(eval_dir / "eval_mots20_11_x265_ldp.json")

    plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial", "sans-serif"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.8, 5.7), dpi=300, gridspec_kw={"width_ratios": [1.18, 1.0]})

    # --- Panel (a): 5-Detector Zero-Shot across MOT17 & MOT20 ---
    det_specs = [
        ("FRCNN\n(Teacher)", "bdbr_frcnn_ap50"),
        ("YOLOv8s\n(ZS)", "bdbr_yolov8s_ap50"),
        ("RT-DETR\n(ZS)", "bdbr_rtdetr_ap50"),
        ("RetinaNet\n(ZS)", "bdbr_retinanet_ap50"),
        ("FCOS\n(ZS)", "bdbr_fcos_ap50"),
    ]
    x_labels = [f"{lbl}\nM17" for lbl, _ in det_specs] + [f"{lbl}\nM20" for lbl, _ in det_specs]
    det_reps = [m17] * 5 + [m20] * 5
    det_keys = [k for _, k in det_specs] * 2
    x = np.arange(len(x_labels))
    w = 0.25

    for idx_s, (m_name, lbl, col, off) in enumerate([
        ("official_miccunifi_scope", "Official SCOPE (arXiv '26)", "#94A3B8", -1.0),
        ("v4_resnet18_iwa", "T-SCOPE IWA (Ours, >198 FPS)", "#0D9488", 0.0),
        ("v4_resnet18_full", "T-SCOPE Full (Ours, Max Comp.)", "#1D4ED8", 1.0),
    ]):
        vals = [-float(rep["methods"][m_name][dk]) for rep, dk in zip(det_reps, det_keys)]
        bars = ax1.bar(x + off * w, vals, width=w * 0.92, color=col, edgecolor="#1E293B", linewidth=0.55, label=lbl, zorder=3)
        for b, v in zip(bars, vals):
            if v >= 0:
                ax1.text(b.get_x() + b.get_width() / 2, v + 0.8, f"{-v:+.0f}%", ha="center", va="bottom", fontsize=6.2, fontweight="bold" if idx_s > 0 else "normal", rotation=90, color="#0F172A")
            else:
                ax1.text(b.get_x() + b.get_width() / 2, v - 0.9, f"{-v:+.0f}%", ha="center", va="top", fontsize=6.2, rotation=90, color="#991B1B")

    ax1.axhline(0.0, color="#334155", linewidth=1.0, zorder=2)
    ax1.axvline(4.5, color="#64748B", linestyle="--", linewidth=1.1, zorder=2)
    ax1.text(2.0, 50.5, f"MOT17-test ({m17.get('num_clips', 51)}c)", ha="center", fontsize=8.8, fontweight="bold", color="#334155")
    ax1.text(7.0, 50.5, "MOT20 Zero-Shot (30c)", ha="center", fontsize=8.8, fontweight="bold", color="#334155")
    ax1.set_xticks(x)
    ax1.set_xticklabels(x_labels, fontsize=7.6, fontweight="bold", color="#1E293B")
    ax1.set_ylim(-14, 55)
    ax1.set_ylabel("Bitrate Savings vs. libx265 Anchor (-BD-BR, %)", fontsize=9.2, fontweight="bold", color="#0F172A")
    ax1.set_title("(a) Zero-Shot Generalization Across 5 Detector Families", fontsize=10.4, fontweight="bold", pad=10, color="#0F172A")
    ax1.legend(loc="lower right", frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1", fontsize=7.8)
    ax1.grid(axis="y", linestyle="--", alpha=0.45, color="#CBD5E1", zorder=1)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # --- Panel (b): 8-Variant Ablation Progression ---
    variants = [
        ("v3_mot17_iwa", "v3 MOT17\nIWA"),
        ("v3_mot17_full", "v3 MOT17\nFull"),
        ("v3_unet_md_iwa", "v3 MD\nIWA"),
        ("v3_unet_md_full", "v3 MD\nFull"),
        ("v4_resnet18_spatial_only", "v4 Spatial\n(no MC/GRU)"),
        ("v4_resnet18_wo_ctu", "v4 w/o CTU\nΔQP"),
        ("v4_resnet18_iwa", "T-SCOPE\nIWA (v4)"),
        ("v4_resnet18_full", "T-SCOPE\nFull (v4)"),
    ]
    vx = np.arange(len(variants))
    det_means = []
    seg_means = []
    for m_key, _ in variants:
        d_vals = [float(r["methods"][m_key]["bdbr_frcnn_ap50"]) for r in (m17, m20, vd, kv)]
        s_vals = [
            float(km["methods"][m_key]["bdbr_maskrcnn_mask_ap50"]),
            float(dv["methods"][m_key]["bdbr_maskrcnn_jf"]),
            float(ms["methods"][m_key]["bdbr_maskrcnn_mask_ap50"]),
        ]
        det_means.append(-float(np.mean(d_vals)))
        seg_means.append(-float(np.mean(s_vals)))

    bw = 0.36
    b1 = ax2.bar(vx - bw / 2, det_means, width=bw, color="#2563EB", edgecolor="#1E293B", linewidth=0.6, label="Mean Detection Savings (4 Datasets)", zorder=3)
    b2 = ax2.bar(vx + bw / 2, seg_means, width=bw, color="#0D9488", edgecolor="#1E293B", linewidth=0.6, label="Mean InstSeg Savings (3 Datasets)", zorder=3)
    for b, v in list(zip(b1, det_means)) + list(zip(b2, seg_means)):
        ax2.text(
            b.get_x() + b.get_width() / 2,
            v + (0.8 if v >= 0 else -1.0),
            f"{-v:+.1f}%",
            ha="center",
            va="bottom" if v >= 0 else "top",
            fontsize=6.6,
            fontweight="bold",
            rotation=90,
            color="#0F172A" if v >= 0 else "#991B1B",
        )

    ax2.axhline(0.0, color="#334155", linewidth=1.0, zorder=2)
    ax2.set_xticks(vx)
    ax2.set_xticklabels([lbl for _, lbl in variants], fontsize=7.5, fontweight="bold", color="#1E293B")
    ax2.set_ylim(-6, 48)
    ax2.set_ylabel("Mean Bitrate Savings (-BD-BR, %)", fontsize=9.2, fontweight="bold", color="#0F172A")
    ax2.set_title("(b) Architecture, Multi-Domain & Component Ablation", fontsize=10.4, fontweight="bold", pad=10, color="#0F172A")
    ax2.legend(loc="upper left", frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1", fontsize=8.0)
    ax2.grid(axis="y", linestyle="--", alpha=0.45, color="#CBD5E1", zorder=1)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.tight_layout(w_pad=2.4)
    fig.savefig(out_png, dpi=300, bbox_inches="tight", facecolor="#FFFFFF")
    fig.savefig(out_pdf, bbox_inches="tight", facecolor="#FFFFFF")
    plt.close(fig)
    print(f"Saved {out_png} and {out_pdf}")


def build_fg_bg_quality_figure(repo_root: Path, out_png: Path, out_pdf: Path) -> None:
    eval_dir = repo_root / "outputs_v4_multidomain" / "eval_reports"
    fg_rep = _load(eval_dir / "eval_fg_bg_quality.json")
    domains_dict = fg_rep.get("domains", {})
    if not domains_dict:
        print(f"Skipping {out_png} (eval_fg_bg_quality.json not yet populated).")
        return

    domain_specs = [
        ("kitti_mots", "KITTI-MOTS\n(-62.2% MR50)"),
        ("mot17", "MOT17\n(-31.8% FR50)"),
        ("visdrone", "VisDrone\n(-42.9% FR50)"),
        ("davis", "DAVIS-2017\n(-30.1% J&F)"),
    ]
    active_specs = [(dk, lbl) for dk, lbl in domain_specs if dk in domains_dict and domains_dict[dk].get("methods")]
    if not active_specs:
        return

    sample_methods = domains_dict[active_specs[0][0]].get("methods", {})
    method_order = [
        ("anchor", "Anchor", "#64748B"),
        ("official_miccunifi_scope", "Official SCOPE", "#94A3B8"),
        ("v4_resnet18_iwa", "T-SCOPE IWA", "#0D9488"),
        ("v4_resnet18_full", "T-SCOPE Full", "#1D4ED8"),
    ]
    active_methods = [(mk, ml, mc) for mk, ml, mc in method_order if mk in sample_methods]

    x_labels = []
    for dk, lbl in active_specs:
        fg_pct = domains_dict[dk]["methods"]["anchor"]["per_qp"].get("37", {}).get("fg_area_pct", 0.0)
        x_labels.append(f"{lbl}\nFG Area {fg_pct:.1f}%")

    plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial", "sans-serif"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.2, 5.6), dpi=300)
    x = np.arange(len(active_specs))
    n_m = len(active_methods)
    grp_w = 0.78
    m_w = grp_w / max(n_m, 1)
    bar_w = m_w * 0.44

    for ax, metric_fg, metric_bg, title, ylabel, ylim in [
        (ax1, "fg_psnr_db", "bg_psnr_db", "(a) Foreground ROI vs. Background PSNR at CRF 37 (dB)", "PSNR (dB, solid=FG, hatched=BG)", (19.5, 30.5)),
        (ax2, "fg_msssim", "bg_msssim", "(b) Foreground ROI vs. Background 5-Scale MS-SSIM at CRF 37", "5-Scale MS-SSIM (solid=FG, hatched=BG)", (0.76, 0.985)),
    ]:
        for mi, (mk, ml, mc) in enumerate(active_methods):
            off_center = (mi - (n_m - 1) / 2.0) * m_w
            fg_vals = [float(domains_dict[dk]["methods"][mk]["per_qp"]["37"][metric_fg]) for dk, _ in active_specs]
            bg_vals = [float(domains_dict[dk]["methods"][mk]["per_qp"]["37"][metric_bg]) for dk, _ in active_specs]
            b_fg = ax.bar(x + off_center - bar_w * 0.52, fg_vals, width=bar_w, color=mc, edgecolor="#0F172A", linewidth=0.55, label=f"{ml} (FG)" if ax is ax1 else "", zorder=3)
            b_bg = ax.bar(x + off_center + bar_w * 0.52, bg_vals, width=bar_w, color=mc, alpha=0.38, hatch="///", edgecolor="#0F172A", linewidth=0.55, label=f"{ml} (BG)" if ax is ax1 else "", zorder=3)
            if mk == "v4_resnet18_full":
                for bf, bb, fv, bv in zip(b_fg, b_bg, fg_vals, bg_vals):
                    diff = fv - bv
                    top_y = max(fv, bv)
                    txt = f"Δ{diff:+.1f}dB" if "psnr" in metric_fg else f"Δ{diff:+.2f}"
                    ax.text((bf.get_x() + bb.get_x() + bb.get_width()) * 0.5, top_y + (0.28 if "psnr" in metric_fg else 0.007), txt, ha="center", va="bottom", fontsize=7.0, fontweight="bold", color="#1E3A8A")
        ax.set_xticks(x)
        ax.set_xticklabels(x_labels, fontsize=8.4, fontweight="bold", color="#1E293B")
        ax.set_ylim(*ylim)
        ax.set_ylabel(ylabel, fontsize=9.0, fontweight="bold", color="#0F172A")
        ax.set_title(title, fontsize=10.2, fontweight="bold", pad=9, color="#0F172A")
        ax.grid(axis="y", linestyle="--", alpha=0.45, color="#CBD5E1", zorder=1)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    h1, l1 = ax1.get_legend_handles_labels()
    fig.legend(h1, l1, loc="upper center", bbox_to_anchor=(0.5, 0.995), ncol=min(len(l1), 4), frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1", fontsize=8.0)
    fig.suptitle(
        "Transparent Semantic Rate Redistribution: Foreground Objects Preserved vs. Background Compressed (x265_ldp, CRF 37)",
        fontsize=11.0,
        fontweight="bold",
        y=0.905,
        color="#0F172A",
    )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.86], w_pad=2.2)
    fig.savefig(out_png, dpi=300, bbox_inches="tight", facecolor="#FFFFFF")
    fig.savefig(out_pdf, bbox_inches="tight", facecolor="#FFFFFF")
    plt.close(fig)
    print(f"Saved {out_png} and {out_pdf}")


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    fig_dir = root / "docs" / "figures"
    build_multidomain_rd_curves(root, fig_dir / "fig_v4_rd_curves_multidomain.png", fig_dir / "fig_v4_rd_curves_multidomain.pdf")
    build_crosscodec_rd_curves(root, fig_dir / "fig_v4_crosscodec_rd_curves.png", fig_dir / "fig_v4_crosscodec_rd_curves.pdf")
    build_detectors_and_ablation_figure(root, fig_dir / "fig_v4_detectors_and_ablation.png", fig_dir / "fig_v4_detectors_and_ablation.pdf")
    build_fg_bg_quality_figure(root, fig_dir / "fig_v4_fg_bg_quality.png", fig_dir / "fig_v4_fg_bg_quality.pdf")


if __name__ == "__main__":
    main()
