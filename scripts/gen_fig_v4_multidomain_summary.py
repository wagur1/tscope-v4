#!/usr/bin/env python3
"""Generate T-SCOPE v4 Multi-Domain BD-BR & Multi-Resolution Throughput Summary Figure."""

import json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt


def _load(p: Path) -> dict:
    return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else {}


def _get_bdbr(rep: dict, method: str, key: str) -> float:
    val = rep.get("methods", {}).get(method, {}).get(key)
    return float(val) if isinstance(val, (int, float)) else np.nan


def create_summary_figure(repo_root: Path, out_png: Path, out_pdf: Path) -> None:
    eval_dir = repo_root / "outputs_v4_multidomain" / "eval_reports"
    mot17 = _load(eval_dir / "eval_mot17_x265_ldp.json")
    if mot17.get("num_clips", 0) < 50:
        gate_m17 = _load(repo_root / "outputs_v4_multidomain" / "gate_eval" / "eval_mot17_x265_ldp.json")
        if gate_m17:
            mot17 = gate_m17
    mot20 = _load(eval_dir / "eval_mot20_x265_ldp.json")
    visdrone = _load(eval_dir / "eval_visdrone_x265_ldp.json")
    kitti_val = _load(eval_dir / "eval_kitti_val_x265_ldp.json")
    ua_detrac = _load(eval_dir / "eval_ua_detrac_x265_ldp.json")
    kitti_mots = _load(eval_dir / "eval_kitti_mots_x265_ldp.json")
    davis = _load(eval_dir / "eval_davis_x265_ldp.json")
    mots20 = _load(eval_dir / "eval_mots20_11_x265_ldp.json")
    multires = _load(eval_dir / "eval_multires_latency.json")
    h2c_sum = _load(repo_root / "outputs_how2compress_vs_tscope" / "comparison_summary.json")
    h2c_rows = {r["label"]: r for r in h2c_sum.get("unified_hevc_gop32_table", [])}

    # Panel (a): 8 benchmarks primary BD-BR metric (%)
    scope_m17 = _get_bdbr(mot17, "official_miccunifi_scope", "bdbr_frcnn_ap50")
    if np.isnan(scope_m17):
        scope_m17 = h2c_rows.get("Official SCOPE (arXiv 2026)", {}).get("bdbr_tot_fr50", np.nan)
    h2c_m17 = h2c_rows.get("How2Compress-Orig (Bridge Bidir)", {}).get("bdbr_tot_fr50", np.nan)

    benchmarks = [
        ("MOT17\n(FR50)", float(scope_m17), float(h2c_m17), _get_bdbr(mot17, "v4_resnet18_iwa", "bdbr_frcnn_ap50"), _get_bdbr(mot17, "v4_resnet18_full", "bdbr_frcnn_ap50")),
        ("MOT20\n(FR50)", _get_bdbr(mot20, "official_miccunifi_scope", "bdbr_frcnn_ap50"), np.nan, _get_bdbr(mot20, "v4_resnet18_iwa", "bdbr_frcnn_ap50"), _get_bdbr(mot20, "v4_resnet18_full", "bdbr_frcnn_ap50")),
        ("VisDrone\n(FR50)", _get_bdbr(visdrone, "official_miccunifi_scope", "bdbr_frcnn_ap50"), np.nan, _get_bdbr(visdrone, "v4_resnet18_iwa", "bdbr_frcnn_ap50"), _get_bdbr(visdrone, "v4_resnet18_full", "bdbr_frcnn_ap50")),
        ("KITTI-val\n(FR50)", _get_bdbr(kitti_val, "official_miccunifi_scope", "bdbr_frcnn_ap50"), np.nan, _get_bdbr(kitti_val, "v4_resnet18_iwa", "bdbr_frcnn_ap50"), _get_bdbr(kitti_val, "v4_resnet18_full", "bdbr_frcnn_ap50")),
        ("UA-DETRAC\n(FR50)", _get_bdbr(ua_detrac, "official_miccunifi_scope", "bdbr_frcnn_ap50"), np.nan, _get_bdbr(ua_detrac, "v4_resnet18_iwa", "bdbr_frcnn_ap50"), _get_bdbr(ua_detrac, "v4_resnet18_full", "bdbr_frcnn_ap50")),
        ("KITTI-MOTS\n(MR50)", _get_bdbr(kitti_mots, "official_miccunifi_scope", "bdbr_maskrcnn_mask_ap50"), np.nan, _get_bdbr(kitti_mots, "v4_resnet18_iwa", "bdbr_maskrcnn_mask_ap50"), _get_bdbr(kitti_mots, "v4_resnet18_full", "bdbr_maskrcnn_mask_ap50")),
        ("DAVIS-17\n(J&F)", _get_bdbr(davis, "official_miccunifi_scope", "bdbr_maskrcnn_jf"), np.nan, _get_bdbr(davis, "v4_resnet18_iwa", "bdbr_maskrcnn_jf"), _get_bdbr(davis, "v4_resnet18_full", "bdbr_maskrcnn_jf")),
        ("MOTS20-11\n(MR50)", _get_bdbr(mots20, "official_miccunifi_scope", "bdbr_maskrcnn_mask_ap50"), np.nan, _get_bdbr(mots20, "v4_resnet18_iwa", "bdbr_maskrcnn_mask_ap50"), _get_bdbr(mots20, "v4_resnet18_full", "bdbr_maskrcnn_mask_ap50")),
    ]

    # Panel (b): Multi-res FPS
    res_keys = ["384p", "480p", "720p", "1080p"]
    full_fps = [float(multires[r]["models"]["v4_resnet18_full"]["fps"]) for r in res_keys]
    iwa_fps = [float(multires[r]["models"]["v4_resnet18_iwa"]["fps"]) for r in res_keys]
    full_gm = [float(multires[r]["models"]["v4_resnet18_full"]["gmacs_per_frame"]) for r in res_keys]
    iwa_gm = [float(multires[r]["models"]["v4_resnet18_iwa"]["gmacs_per_frame"]) for r in res_keys]

    plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial", "sans-serif"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.4, 5.8), dpi=300, gridspec_kw={"width_ratios": [1.55, 1.0]})

    # --- Panel (a): Grouped Bars of Bitrate Savings (-BD-BR, higher bar = better savings) ---
    labels = [b[0] for b in benchmarks]
    x = np.arange(len(labels))
    w = 0.21
    series = [
        ("Official SCOPE (arXiv '26)", [b[1] for b in benchmarks], "#94A3B8", -1.5),
        ("How2Compress-Orig (70/30)", [b[2] for b in benchmarks], "#F59E0B", -0.5),
        ("T-SCOPE IWA (Ours, >198 FPS)", [b[3] for b in benchmarks], "#0D9488", 0.5),
        ("T-SCOPE Full (Ours, Max Comp.)", [b[4] for b in benchmarks], "#1D4ED8", 1.5),
    ]
    ax1.axhline(0.0, color="#334155", linewidth=1.0, zorder=2)
    for name, vals, color, offset in series:
        for i, v in enumerate(vals):
            if np.isnan(v):
                continue
            sav = -v  # Positive height = bitrate savings (%)
            xpos = x[i] + offset * w
            ax1.bar(xpos, sav, width=w * 0.92, color=color, edgecolor="#1E293B", linewidth=0.6, zorder=3, label=name if i == 0 or (name.startswith("How2") and i == 0) else "")
            if sav >= 0:
                ax1.text(xpos, sav + 1.2, f"{v:+.0f}%", ha="center", va="bottom", fontsize=6.5, fontweight="bold" if "T-SCOPE" in name else "normal", color="#0F172A", rotation=90)
            else:
                ax1.text(xpos, sav - 1.4, f"{v:+.0f}%", ha="center", va="top", fontsize=6.5, color="#991B1B", rotation=90)

    # Deduplicate legend handles cleanly
    handles, leg_labels = ax1.get_legend_handles_labels()
    by_lbl = dict(zip(leg_labels, handles))
    ax1.legend(by_lbl.values(), by_lbl.keys(), loc="upper left", frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1", fontsize=8.0)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8.5, fontweight="bold", color="#1E293B")
    ax1.set_ylim(-14, 78)
    ax1.set_ylabel("Bitrate Savings vs. libx265 Anchor (-BD-BR, %)", fontsize=9.5, fontweight="bold", color="#0F172A")
    ax1.set_title("(a) 8-Benchmark Multi-Domain BD-BR Savings (x265 LDP, GOP=32)", fontsize=10.5, fontweight="bold", pad=10, color="#0F172A")
    ax1.grid(axis="y", linestyle="--", alpha=0.45, color="#CBD5E1", zorder=1)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # --- Panel (b): Multi-Resolution Throughput & Real-Time >115 FPS Target ---
    rx = np.arange(len(res_keys))
    ax2.plot(rx, iwa_fps, marker="o", markersize=8, linewidth=2.4, color="#0D9488", label="T-SCOPE IWA (GOP QP Reuse, 30.3x < GMACs)", zorder=4)
    ax2.plot(rx, full_fps, marker="s", markersize=7.5, linewidth=2.2, color="#1D4ED8", label="T-SCOPE Full (Per-Frame MC+GRU)", zorder=4)
    ax2.axhline(115.0, color="#DC2626", linestyle="--", linewidth=1.5, label="Real-Time Target (>115 FPS)", zorder=3)
    ax2.set_yscale("log")
    ax2.set_ylim(6.0, 2300)
    ax2.set_xticks(rx)
    ax2.set_xticklabels(["384p\n(640x384)", "480p\n(848x480)", "720p\n(1280x720)", "1080p\n(1920x1088)"], fontsize=8.5, fontweight="bold", color="#1E293B")
    ax2.set_ylabel("GPU Throughput (FPS, log scale)", fontsize=9.5, fontweight="bold", color="#0F172A")
    ax2.set_title("(b) Multi-Resolution Throughput on RTX PRO 6000", fontsize=10.5, fontweight="bold", pad=10, color="#0F172A")
    ax2.grid(True, which="both", linestyle="--", alpha=0.4, color="#CBD5E1", zorder=1)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    for i in range(len(res_keys)):
        spd = iwa_fps[i] / full_fps[i]
        ax2.text(rx[i], iwa_fps[i] * 1.18, f"{iwa_fps[i]:.1f} FPS\n({iwa_gm[i]:.1f}G | {spd:.1f}x)", ha="center", va="bottom", fontsize=7.1, fontweight="bold", color="#0F766E")
        ax2.text(rx[i], full_fps[i] * 0.72, f"{full_fps[i]:.1f} FPS\n({full_gm[i]:.0f}G)", ha="center", va="top", fontsize=7.0, fontweight="bold", color="#1E3A8A")

    ax2.legend(loc="lower left", frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1", fontsize=7.7)

    fig.tight_layout(w_pad=2.5)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=300, bbox_inches="tight", facecolor="#FFFFFF")
    fig.savefig(out_pdf, bbox_inches="tight", facecolor="#FFFFFF")
    plt.close(fig)
    print(f"Saved {out_png} and {out_pdf}")


if __name__ == "__main__":
    root = Path(__file__).resolve().parent.parent
    create_summary_figure(
        root,
        root / "docs" / "figures" / "fig_v4_multidomain_comparison.png",
        root / "docs" / "figures" / "fig_v4_multidomain_comparison.pdf",
    )
