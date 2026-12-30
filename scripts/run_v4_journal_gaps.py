#!/usr/bin/env python3
"""
Resumable Colab / Kaggle Runner for T-SCOPE v4 Core Journal-Gap Evaluations (`eval-only`, zero retraining).

Jobs executed via `scripts/eval_multidomain_suite.py`:
  1. `vp9_recal`        : MOT17 (51c), VP9 recalibrated CRFs {40,48,55,61}
  2. `svtav1_recal`     : MOT17 (51c), SVT-AV1 recalibrated CRFs {38,46,54,62}
  3. `vvenc`            : MOT17 (25c default), H.266/VVC (`libvvenc`, QP {27,32,37,42})
  4. `baselines_parity` : MOT17 (51c), libx265 LDP with MPEG-VCM Spatial Resampling & Detector-ROI addroi
  5. `ci_all_domains`   : VisDrone (40c), KITTI-val (20c), UA-DETRAC (40c), DAVIS-2017 (49c) with 10k bootstrap CIs
  6. `iwa_stride`       : MOT17 (25c, GOP=64), IWA keyframe-refresh stride K in {16, 32, 64}
  7. `wallclock_gpu`    : GPU neural latency + CPU FFmpeg codec_wall_clock (384p--1080p)
  8. `sfu_hw`           : Zero-shot MPEG-VCM SFU-HW-Objects-v1 (Classes A--E, unified 640x384, libx265 LDP)

Example:
  python scripts/run_v4_journal_gaps.py \
      --mot17_root /content/datasets/mot17 \
      --visdrone_root /content/datasets/visdrone \
      --kitti_root /content/datasets/kitti \
      --davis_root /content/datasets/davis \
      --ua_detrac_root /content/datasets/ua_detrac \
      --out_dir outputs_v4_journal_gaps \
      --drive_sync_dir /content/drive/MyDrive/tscope_v4_journal_gaps
"""
import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Optional

ROOT_DIR = Path(__file__).resolve().parent.parent
ALL_JOBS = (
    "vp9_recal",
    "svtav1_recal",
    "vvenc",
    "baselines_parity",
    "ci_all_domains",
    "iwa_stride",
    "wallclock_gpu",
    "sfu_hw",
)


def _write_models_json(ckpt_dir: Path, out_path: Path) -> Path:
    specs = [
        ("v4_resnet18_full", "v4_resnet18_full_tscope.pt", "full_tscope"),
        ("v4_resnet18_iwa", "v4_resnet18_iwa_gop_qp_reuse.pt", "iwa_gop_qp_reuse"),
        ("v4_resnet18_wo_ctu", "v4_resnet18_wo_ctu_delta_qp.pt", "wo_ctu_delta_qp"),
        ("v4_resnet18_spatial_only", "v4_resnet18_spatial_only_scope.pt", "spatial_only_scope"),
    ]
    entries = []
    for name, fname, variant in specs:
        p = ckpt_dir / fname
        entries.append({"name": name, "ckpt_path": str(p), "variant": variant})
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(entries, indent=2), encoding="utf-8")
    return out_path


def _write_core_models_json(ckpt_dir: Path, out_path: Path) -> Path:
    """Compact 2-mode registry (Full + IWA) for fast cross-codec / baseline / stride runs."""
    specs = [
        ("v4_resnet18_full", "v4_resnet18_full_tscope.pt", "full_tscope"),
        ("v4_resnet18_iwa", "v4_resnet18_iwa_gop_qp_reuse.pt", "iwa_gop_qp_reuse"),
    ]
    entries = [
        {"name": name, "ckpt_path": str(ckpt_dir / fname), "variant": variant}
        for name, fname, variant in specs
    ]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(entries, indent=2), encoding="utf-8")
    return out_path


def _sync_outputs(src_dir: Path, drive_sync_dir: Optional[str]) -> None:
    if not drive_sync_dir:
        return
    dst = Path(drive_sync_dir)
    dst.mkdir(parents=True, exist_ok=True)
    shutil.copytree(src_dir, dst, dirs_exist_ok=True)
    print(f"[Sync] Copied {src_dir} -> {dst}", flush=True)


def _run_cmd(cmd: List[str], dry_run: bool) -> None:
    print("[Cmd]", " ".join(cmd), flush=True)
    if dry_run:
        return
    subprocess.run(cmd, check=True, cwd=str(ROOT_DIR))


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Resumable T-SCOPE v4 Core Journal-Gap Runner")
    p.add_argument("--jobs", nargs="+", default=list(ALL_JOBS), choices=list(ALL_JOBS))
    p.add_argument(
        "--ci_domains",
        nargs="+",
        default=["visdrone", "kitti_val", "ua_detrac", "davis"],
        choices=["visdrone", "kitti_val", "ua_detrac", "davis"],
    )
    p.add_argument("--ckpt_dir", type=str, default=str(ROOT_DIR / "release_ckpts_v4"))
    p.add_argument("--out_dir", type=str, default=str(ROOT_DIR / "outputs_v4_multidomain" / "eval_reports"))
    p.add_argument("--drive_sync_dir", type=str, default="")
    p.add_argument("--mot17_root", type=str, default="")
    p.add_argument("--visdrone_root", type=str, default="")
    p.add_argument("--kitti_root", type=str, default="")
    p.add_argument("--davis_root", type=str, default="")
    p.add_argument("--ua_detrac_root", type=str, default="")
    p.add_argument("--sfu_root", type=str, default="")
    p.add_argument("--sfu_label_root", type=str, default="")
    p.add_argument("--sfu_classes", nargs="+", default=["A", "B", "C", "D", "E"])
    p.add_argument("--sfu_max_clips_per_seq", type=int, default=0)
    p.add_argument("--skip_official_scope", action="store_true")
    p.add_argument("--vvenc_max_clips", type=int, default=25)
    p.add_argument("--iwa_stride_max_clips", type=int, default=25)
    p.add_argument("--wallclock_runs", type=int, default=5)
    p.add_argument("--sample_clip_dir", type=str, default="")
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--dry_run", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ci_dir = out_dir / "ci_refresh"
    ckpt_dir = Path(args.ckpt_dir)
    suite = str(ROOT_DIR / "scripts" / "eval_multidomain_suite.py")
    py = sys.executable

    models_core = _write_core_models_json(ckpt_dir, out_dir / "models_v4_core.json")
    models_all = _write_models_json(ckpt_dir, out_dir / "models_v4_all.json")
    models_empty = out_dir / "models_empty.json"
    models_empty.write_text("[]\n", encoding="utf-8")

    def _done(path: Path) -> bool:
        return path.is_file() and path.stat().st_size > 200 and not args.overwrite

    for job in args.jobs:
        if job == "vp9_recal":
            target = out_dir / "eval_mot17_vp9_recal.json"
            if _done(target):
                print(f"[Skip] {job}: {target} exists.", flush=True)
                continue
            if not args.mot17_root:
                print("[Skip] vp9_recal requires --mot17_root.", flush=True)
                continue
            _run_cmd([
                py, suite,
                "--models_json", str(models_core),
                "--datasets", "mot17", "--codecs", "vp9", "--tasks", "det", "mot",
                "--mot17_root", args.mot17_root,
                "--out_prefix", "recal", "--out_dir", str(out_dir),
            ], args.dry_run)

        elif job == "svtav1_recal":
            target = out_dir / "eval_mot17_svtav1_recal.json"
            if _done(target):
                print(f"[Skip] {job}: {target} exists.", flush=True)
                continue
            if not args.mot17_root:
                print("[Skip] svtav1_recal requires --mot17_root.", flush=True)
                continue
            _run_cmd([
                py, suite,
                "--models_json", str(models_core),
                "--datasets", "mot17", "--codecs", "svtav1", "--tasks", "det", "mot",
                "--mot17_root", args.mot17_root,
                "--out_prefix", "recal", "--out_dir", str(out_dir),
            ], args.dry_run)

        elif job == "vvenc":
            target = out_dir / "eval_mot17_vvenc.json"
            if _done(target):
                print(f"[Skip] {job}: {target} exists.", flush=True)
                continue
            if not args.mot17_root:
                print("[Skip] vvenc requires --mot17_root.", flush=True)
                continue
            _run_cmd([
                py, suite,
                "--models_json", str(models_core),
                "--datasets", "mot17", "--codecs", "vvenc", "--tasks", "det", "mot",
                "--mot17_root", args.mot17_root,
                "--max_clips", str(args.vvenc_max_clips),
                "--out_dir", str(out_dir),
            ], args.dry_run)

        elif job == "baselines_parity":
            target = out_dir / "eval_mot17_x265_ldp_baselines_parity.json"
            if _done(target):
                print(f"[Skip] {job}: {target} exists.", flush=True)
                continue
            if not args.mot17_root:
                print("[Skip] baselines_parity requires --mot17_root.", flush=True)
                continue
            _run_cmd([
                py, suite,
                "--models_json", str(models_empty),
                "--include_standard_baselines",
                "--datasets", "mot17", "--codecs", "x265_ldp", "--tasks", "det", "mot",
                "--mot17_root", args.mot17_root,
                "--out_prefix", "baselines_parity", "--out_dir", str(out_dir),
            ], args.dry_run)

        elif job == "ci_all_domains":
            ci_dir.mkdir(parents=True, exist_ok=True)
            ds_specs: Dict[str, tuple] = {
                "visdrone": (args.visdrone_root, ["--visdrone_root", args.visdrone_root], ["det"], 40),
                "kitti_val": (args.kitti_root, ["--kitti_root", args.kitti_root], ["det"], 20),
                "ua_detrac": (args.ua_detrac_root, ["--ua_detrac_root", args.ua_detrac_root], ["det"], 40),
                "davis": (args.davis_root, ["--davis_root", args.davis_root], ["instseg"], 0),
            }
            for ds_k in args.ci_domains:
                droot, root_args, tasks, cap = ds_specs[ds_k]
                target = ci_dir / f"eval_{ds_k}_x265_ldp.json"
                if _done(target):
                    print(f"[Skip] ci_all_domains/{ds_k}: {target} exists.", flush=True)
                    continue
                if not droot:
                    print(f"[Skip] ci_all_domains/{ds_k}: dataset root not provided.", flush=True)
                    continue
                cmd_ci = [
                    py, suite,
                    "--models_json", str(models_core),
                    "--datasets", ds_k, "--codecs", "x265_ldp", "--tasks", *tasks,
                    *root_args, "--out_dir", str(ci_dir),
                ]
                if cap > 0:
                    cmd_ci.extend(["--max_clips", str(cap)])
                _run_cmd(cmd_ci, args.dry_run)

        elif job == "iwa_stride":
            target = out_dir / "eval_iwa_stride_sensitivity.json"
            if _done(target):
                print(f"[Skip] {job}: {target} exists.", flush=True)
                continue
            if not args.mot17_root:
                print("[Skip] iwa_stride requires --mot17_root.", flush=True)
                continue
            _run_cmd([
                py, suite,
                "--models_json", str(models_core),
                "--datasets", "mot17", "--codecs", "x265_ldp", "--tasks", "iwa_stride",
                "--iwa_strides", "16", "32", "64",
                "--mot17_root", args.mot17_root,
                "--max_clips", str(args.iwa_stride_max_clips),
                "--out_dir", str(out_dir),
            ], args.dry_run)

        elif job == "wallclock_gpu":
            target = out_dir / "eval_v4_wallclock_complexity_gpu.json"
            if _done(target):
                print(f"[Skip] {job}: {target} exists.", flush=True)
                continue
            cmd = [
                py, suite,
                "--models_json", str(models_all),
                "--tasks", "wallclock",
                "--wallclock_resolutions", "384p", "480p", "720p", "1080p",
                "--wallclock_runs", str(args.wallclock_runs),
                "--out_prefix", "gpu", "--out_dir", str(out_dir),
            ]
            if args.sample_clip_dir:
                cmd.extend(["--sample_clip_dir", args.sample_clip_dir])
            _run_cmd(cmd, args.dry_run)

        elif job == "sfu_hw":
            target = out_dir / "eval_sfu_hw_x265_ldp.json"
            if _done(target):
                print(f"[Skip] {job}: {target} exists.", flush=True)
                continue
            if not args.sfu_root:
                print("[Skip] sfu_hw requires --sfu_root.", flush=True)
                continue
            norm_cls = [str(c).strip().upper().replace("CLASS", "").strip(" _") for c in args.sfu_classes if str(c).strip()]
            sfu_cache_dir = out_dir / "sfu_cache"
            base_sfu_cmd = [
                py, suite,
                "--models_json", str(models_core),
                "--include_standard_baselines",
                "--datasets", "sfu_hw", "--codecs", "x265_ldp", "--tasks", "det",
                "--sfu_root", args.sfu_root,
                "--sfu_cache_dir", str(sfu_cache_dir),
                "--out_dir", str(out_dir),
            ]
            if args.sfu_label_root:
                base_sfu_cmd.extend(["--sfu_label_root", args.sfu_label_root])
            if args.sfu_max_clips_per_seq > 0:
                base_sfu_cmd.extend(["--sfu_max_clips_per_seq", str(args.sfu_max_clips_per_seq)])
            if not args.skip_official_scope:
                base_sfu_cmd.extend(["--auto_download_scope", "--require_official_scope"])

            # Class-by-class resumable pass with immediate Drive sync after each HEVC class
            for cls_tag in norm_cls:
                cls_json = out_dir / f"eval_sfu_hw_class{cls_tag}_x265_ldp.json"
                if _done(cls_json):
                    print(f"[Skip] sfu_hw/Class{cls_tag}: {cls_json} exists.", flush=True)
                    continue
                _run_cmd([*base_sfu_cmd, "--sfu_classes", cls_tag], args.dry_run)
                if not args.dry_run:
                    _sync_outputs(out_dir, args.drive_sync_dir)

            # Final fast merge from cached per-class raw detections -> pooled + class-averaged + Table IX
            _run_cmd([*base_sfu_cmd, "--sfu_classes", *norm_cls], args.dry_run)

        if not args.dry_run:
            _sync_outputs(out_dir, args.drive_sync_dir)

    print("[Done] Selected journal-gap jobs finished.", flush=True)


if __name__ == "__main__":
    main()
