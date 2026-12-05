#!/usr/bin/env python3
"""
Generate Head-to-Head Rate-Distortion Curve Comparison:
T-SCOPE v4 (Full & IWA) vs. Official SCOPE (arXiv '26) vs. How2Compress (ACM MM '25) vs. Direct libx265 Anchor
on the exact same held-out 51-clip MOT17-test benchmark (libx265 LDP, yuv420p, GOP=32, CRF 27-42).
"""

import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
from scipy.interpolate import PchipInterpolator

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from scripts.merge_shards import bjontegaard_delta_rate


CRFS = ("42", "37", "32", "27")


def _load(p: Path) -> Dict[str, Any]:
    if not p.is_file():
        raise FileNotFoundError(f"Missing required report JSON: {p}")
    return json.loads(p.read_text(encoding="utf-8"))


def _extract_pts(per_qp: Dict[str, Any], y_key: str) -> Tuple[np.ndarray, np.ndarray]:
    pts: List[Tuple[float, float]] = []
    for q in CRFS:
        row = per_qp[q]
        bx = float(row["total_bpp"])
        by = float(row[y_key])
        if not (math.isfinite(bx) and math.isfinite(by)):
            raise ValueError(f"Non-finite RD point at CRF {q} ({y_key}): {bx}, {by}")
        pts.append((bx, by))
    pts.sort(key=lambda t: t[0])
    return np.asarray([p[0] for p in pts]), np.asarray([p[1] for p in pts])


def _plot_log_pchip(
    ax: plt.Axes,
    xs: np.ndarray,
    ys: np.ndarray,
    *,
    label: str,
    color: str,
    ls: str,
    marker: str,
    ms: float,
    lw: float,
    zorder: int,
) -> None:
    log_x = np.log10(xs)
    x_dense = 10.0 ** np.linspace(log_x[0], log_x[-1], 160)
    y_dense = PchipInterpolator(log_x, ys)(np.log10(x_dense))
    ax.plot(x_dense, y_dense, color=color, linestyle=ls, linewidth=lw, zorder=zorder)
    ax.scatter(
        xs,
        ys,
        color=color,
        marker=marker,
        s=(ms ** 2) * 1.45,
        edgecolors="#FFFFFF",
        linewidths=0.75,
        zorder=zorder + 1,
        label=label,
    )


def create_sota_rd_comparison(
    v4_root: Path,
    v3_root: Optional[Path],
    out_png: Path,
    out_pdf: Path,
) -> None:
    gate_m17 = _load(v4_root / "outputs_v4_multidomain" / "gate_eval" / "eval_mot17_x265_ldp.json")["methods"]
    h2c_orig = _load(v4_root / "outputs_how2compress_vs_tscope" / "how2compress_original_report.json")["diagnostic_bridge_tscope_libx265_gop32"]["methods"]

    scope_candidates = [
        v4_root / "outputs_kaggle_pool" / "pulled_sota_00_kaggle" / "sota_and_tracking_report.json",
    ]
    if v3_root is not None:
        scope_candidates.append(v3_root / "outputs_kaggle_pool" / "pulled_sota_00_kaggle" / "sota_and_tracking_report.json")
    scope_path = next((p for p in scope_candidates if p.is_file()), None)
    if scope_path is None:
        raise FileNotFoundError("Missing pulled_sota_00_kaggle/sota_and_tracking_report.json for Official SCOPE 51c curve.")
    sota_m = _load(scope_path)["external_sota_baselines"]["methods"]

    # Unified curve registry: (label, per_qp, field_map, style)
    curves = [
        (
            "Direct libx265 Anchor",
            gate_m17["anchor"]["per_qp"],
            {"fr50": "frcnn_ap50_pct", "fr95": "frcnn_ap50_95_pct", "yo50": "yolov8s_ap50_pct"},
            dict(color="#475569", ls="--", marker="o", ms=5.4, lw=1.9, zorder=3),
        ),
        (
            "Official SCOPE (arXiv '26)",
            sota_m["official_miccunifi_scope"]["per_qp"],
            {"fr50": "gt_ap50_pct", "fr95": "gt_ap50_95_pct", "yo50": "yolo_gt_ap50_pct"},
            dict(color="#94A3B8", ls=":", marker="s", ms=5.2, lw=2.0, zorder=3),
        ),
        (
            "How2Compress (ACM MM '25)",
            h2c_orig["how2compress_orig_bridge_bidir"]["per_qp"],
            {"fr50": "gt_ap50_pct", "fr95": "gt_ap50_95_pct", "yo50": "yolo_gt_ap50_pct"},
            dict(color="#F59E0B", ls="-.", marker="^", ms=5.8, lw=2.1, zorder=4),
        ),
        (
            "T-SCOPE IWA (Ours, >198 FPS)",
            gate_m17["v4_resnet18_iwa"]["per_qp"],
            {"fr50": "frcnn_ap50_pct", "fr95": "frcnn_ap50_95_pct", "yo50": "yolov8s_ap50_pct"},
            dict(color="#0D9488", ls="-", marker="D", ms=5.8, lw=2.4, zorder=5),
        ),
        (
            "T-SCOPE Full (Ours, Max Comp.)",
            gate_m17["v4_resnet18_full"]["per_qp"],
            {"fr50": "frcnn_ap50_pct", "fr95": "frcnn_ap50_95_pct", "yo50": "yolov8s_ap50_pct"},
            dict(color="#1D4ED8", ls="-", marker="*", ms=8.4, lw=2.8, zorder=6),
        ),
    ]

    panels = [
        ("fr50", "(a) Faster R-CNN AP@50 (Teacher)", "Faster R-CNN AP@50 (%)", (38.0, 68.5), True),
        ("fr95", "(b) Faster R-CNN AP@50:95 (Strict IoU)", "Faster R-CNN AP@50:95 (%)", (20.0, 41.8), False),
        ("yo50", "(c) Zero-Shot YOLOv8s AP@50 (Unseen)", "YOLOv8s AP@50 (%)", (39.5, 63.0), True),
    ]

    plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial", "sans-serif"]
    fig, axes = plt.subplots(1, 3, figsize=(16.2, 5.25), dpi=300)
    legend_handles: Dict[str, Any] = {}

    # Anchor baseline per metric (matched to each repo report's exact anchor for clean BD-BR)
    anc_v4 = gate_m17["anchor"]["per_qp"]
    anc_sota = sota_m["anchor_x265"]["per_qp"]
    short_names = {
        "T-SCOPE Full (Ours, Max Comp.)": "T-SCOPE Full",
        "T-SCOPE IWA (Ours, >198 FPS)": "T-SCOPE IWA",
        "How2Compress (ACM MM '25)": "How2Compress",
        "Official SCOPE (arXiv '26)": "Official SCOPE",
    }

    for ax, (m_key, title, ylabel, ylim, show_arrow) in zip(axes, panels):
        bd_results: Dict[str, float] = {}
        anc_v4_x, anc_v4_y = _extract_pts(anc_v4, curves[0][2][m_key])
        anc_so_x, anc_so_y = _extract_pts(anc_sota, curves[1][2][m_key])

        plotted_pts: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
        for lbl, pqp, fmap, st in curves:
            xs, ys = _extract_pts(pqp, fmap[m_key])
            plotted_pts[lbl] = (xs, ys)
            _plot_log_pchip(ax, xs, ys, label=lbl, **st)
            if lbl != "Direct libx265 Anchor":
                if lbl.startswith("T-SCOPE"):
                    bd = bjontegaard_delta_rate(anc_v4_x, anc_v4_y, xs, ys)
                else:
                    bd = bjontegaard_delta_rate(anc_so_x, anc_so_y, xs, ys)
                bd_results[lbl] = float(bd)

        # Horizontal bitrate-saving callout arrow between Anchor and T-SCOPE Full at CRF 37 equal-AP level
        if show_arrow:
            fx, fy = plotted_pts["T-SCOPE Full (Ours, Max Comp.)"]
            ax_x, ax_y = plotted_pts["Direct libx265 Anchor"]
            y_mid = float(fy[1])  # CRF 37 equal-AP slice (open whitespace below H2C start)
            x_anc_eq = float(10.0 ** PchipInterpolator(ax_y, np.log10(ax_x))(y_mid))
            x_full_mid = float(fx[1])
            sav_pct = (x_full_mid / x_anc_eq - 1.0) * 100.0
            ax.annotate(
                "",
                xy=(x_full_mid * 1.02, y_mid),
                xytext=(x_anc_eq * 0.98, y_mid),
                arrowprops=dict(arrowstyle="<->", color="#1D4ED8", lw=1.5),
                zorder=7,
            )
            ax.text(
                x_anc_eq * 1.12,
                y_mid - 0.6,
                f"{sav_pct:+.1f}% rate\n@ equal AP",
                ha="left",
                va="center",
                fontsize=7.5,
                fontweight="bold",
                color="#1E3A8A",
                bbox=dict(boxstyle="round,pad=0.22", facecolor="#EFF6FF", edgecolor="#BFDBFE", alpha=0.94),
                zorder=8,
            )

        # BD-BR summary box bottom-right
        box_order = [
            "T-SCOPE Full (Ours, Max Comp.)",
            "T-SCOPE IWA (Ours, >198 FPS)",
            "How2Compress (ACM MM '25)",
            "Official SCOPE (arXiv '26)",
        ]
        lines = ["BD-BR vs. Anchor:"] + [
            f"  {short_names[k]:14s} {bd_results[k]:+6.2f}%" for k in box_order
        ]
        ax.text(
            0.97,
            0.04,
            "\n".join(lines),
            transform=ax.transAxes,
            ha="right",
            va="bottom",
            family="monospace",
            fontsize=7.3,
            fontweight="bold",
            color="#0F172A",
            bbox=dict(boxstyle="round,pad=0.35", facecolor="#F8FAFC", edgecolor="#CBD5E1", alpha=0.94),
            zorder=8,
        )

        ax.set_xscale("log")
        ax.set_xlim(0.011, 0.56)
        ticks = [0.015, 0.03, 0.06, 0.12, 0.25, 0.50]
        ax.set_xticks(ticks)
        ax.get_xaxis().set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:g}"))
        ax.xaxis.set_minor_formatter(mticker.NullFormatter())
        ax.set_ylim(*ylim)
        ax.set_title(title, fontsize=10.2, fontweight="bold", pad=8, color="#0F172A")
        ax.set_xlabel("Bitrate (bpp, yuv420p, log scale)", fontsize=8.8, color="#334155")
        ax.set_ylabel(ylabel, fontsize=9.2, fontweight="bold", color="#0F172A")
        ax.grid(True, which="major", linestyle="--", alpha=0.45, color="#CBD5E1", zorder=1)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.tick_params(labelsize=8.2)

        for h, lbl in zip(*ax.get_legend_handles_labels()):
            if lbl not in legend_handles:
                legend_handles[lbl] = h

    order = [c[0] for c in curves]
    fig.legend(
        [legend_handles[k] for k in order],
        order,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.995),
        ncol=5,
        frameon=True,
        facecolor="#FFFFFF",
        edgecolor="#CBD5E1",
        fontsize=8.2,
    )
    fig.suptitle(
        "Head-to-Head Rate-Distortion Comparison on Held-Out MOT17-test (51 Clips, libx265 LDP, GOP=32, CRF 27-42)",
        fontsize=11.8,
        fontweight="bold",
        y=0.92,
        color="#0F172A",
    )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.875], w_pad=2.0)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=300, bbox_inches="tight", facecolor="#FFFFFF")
    fig.savefig(out_pdf, bbox_inches="tight", facecolor="#FFFFFF")
    plt.close(fig)
    print(f"Saved {out_png} and {out_pdf}")


if __name__ == "__main__":
    v3_cand = ROOT_DIR.parent / "tscope-v3"
    create_sota_rd_comparison(
        ROOT_DIR,
        v3_cand if v3_cand.is_dir() else None,
        ROOT_DIR / "docs" / "figures" / "fig_v4_sota_rd_comparison.png",
        ROOT_DIR / "docs" / "figures" / "fig_v4_sota_rd_comparison.pdf",
    )
