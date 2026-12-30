"""
Validation tests for the two standalone Kaggle Web Part 2 Resume notebooks:
  1. `notebooks/kaggle_how2compress_v4/how2compress_v4_part2_resume_kaggle.ipynb`
  2. `notebooks/kaggle_accmpeg_v4/accmpeg_v4_part2_resume_kaggle.ipynb`

Verifies nbformat 4 schema, Python syntax (`ast.parse`), bit-exact LF-normalized SHA-256
embedded payload parity, CLI flag validity, `video_codecs/hybrid_x265_ste.py` stderr-capture
patching (`py_compile` + runtime behavior), mock `/kaggle/input/notebooks/ngynanhthuw/...`
Version-1 output discovery/staging (including skipping `accgrad_cache_v4.pt`), and How2Compress
2-step `x265_ldp` + `x264_ldp` report merging without losing `mot20`/`visdrone`.
"""
from __future__ import annotations

import ast
import base64
import contextlib
import gzip
import hashlib
import importlib.util
import io
import json
import os
import py_compile
import re
import shutil
import subprocess
import sys
import tempfile
import zlib
from pathlib import Path
from typing import Any, Dict, Iterable, List

import nbformat
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.eval_accmpeg_v4 import (
    build_arg_parser as build_accmpeg_arg_parser,
    generate_accmpeg_reports,
)
from scripts.eval_how2compress_v4 import (
    build_arg_parser as build_h2c_arg_parser,
    generate_v4_comparison_report,
)
from scripts.experiment_protocol import SCHEMA_VERSION

H2C_PART2_NB = ROOT / "notebooks" / "kaggle_how2compress_v4" / "how2compress_v4_part2_resume_kaggle.ipynb"
ACC_PART2_NB = ROOT / "notebooks" / "kaggle_accmpeg_v4" / "accmpeg_v4_part2_resume_kaggle.ipynb"
HYBRID_STE_SRC = ROOT / "video_codecs" / "hybrid_x265_ste.py"


def _load_nb(path: Path) -> Dict[str, Any]:
    assert path.is_file(), f"Missing notebook: {path}"
    nb = json.loads(path.read_text(encoding="utf-8"))
    nbformat.validate(nb)
    return nb


def _code_cells(nb: Dict[str, Any]) -> List[str]:
    return ["".join(c.get("source", [])) for c in nb["cells"] if c.get("cell_type") == "code"]


def _extract_defs_from_cell(cell_src: str, names: Iterable[str]) -> Dict[str, Any]:
    """Safely extracts top-level assignments & function defs by name from a notebook cell AST."""
    wanted = set(names)
    tree = ast.parse(cell_src)
    selected: List[ast.stmt] = []
    for node in tree.body:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            # Skip repo-dependent imports when testing standalone staging/patching helpers
            if isinstance(node, ast.ImportFrom) and node.module and node.module.startswith(("scripts.", "models.")):
                continue
            selected.append(node)
        elif isinstance(node, ast.FunctionDef) and node.name in wanted:
            selected.append(node)
        elif isinstance(node, ast.Assign):
            target_names = {t.id for t in node.targets if isinstance(t, ast.Name)}
            if target_names & wanted:
                selected.append(node)
    ns: Dict[str, Any] = {}
    mod = ast.Module(body=selected, type_ignores=[])
    ast.fix_missing_locations(mod)
    exec(compile(mod, "<nb_extract>", "exec"), ns)
    for nm in wanted:
        assert nm in ns, f"Expected symbol {nm!r} not extracted from cell"
    return ns


@pytest.mark.parametrize("nb_path", [H2C_PART2_NB, ACC_PART2_NB])
def test_notebooks_valid_nbformat4_and_all_code_cells_parse(nb_path: Path) -> None:
    nb = _load_nb(nb_path)
    assert nb["nbformat"] == 4
    assert len(nb["cells"]) >= 6

    code_sources = _code_cells(nb)
    assert len(code_sources) >= 5
    for idx, src in enumerate(code_sources):
        ast.parse(src, filename=f"{nb_path.name}:code_cell_{idx}")

    full_src = "\n".join("".join(c.get("source", [])) for c in nb["cells"])
    assert "https://github.com/wagur1/tscope-v4.git" in full_src
    assert "vcm_video_datasets.py" in full_src
    assert "_NON_DIGIT_RE.sub" in full_src
    assert "DOWNLOAD_DAVIS_IF_MISSING = False" in full_src
    for slug in (
        "ahmedsamir1598/mot17challenge",
        "ismailelbouknify/mot-20",
        "leducnhuan/kitti-tracking",
        "huseyincavus/visdrone2019-vid",
    ):
        assert slug in full_src


def test_how2compress_part2_embedded_payload_and_cli_contract() -> None:
    nb = _load_nb(H2C_PART2_NB)
    code_sources = _code_cells(nb)
    full_src = "\n".join(code_sources)

    # Exact LF-normalized SHA-256 parity with local scripts/eval_how2compress_v4.py
    sha_m = re.search(r'EMBEDDED_EVAL_HOW2COMPRESS_V4_SHA256\s*=\s*"([0-9a-f]{64})"', full_src)
    assert sha_m is not None
    expected_sha = sha_m.group(1)
    b64_m = re.search(r"EMBEDDED_EVAL_HOW2COMPRESS_V4_GZ_B64\s*=\s*\((.*?)\)", full_src, flags=re.DOTALL)
    assert b64_m is not None
    b64_str = "".join(re.findall(r'"([A-Za-z0-9+/=]+)"', b64_m.group(1)))
    decoded = gzip.decompress(base64.b64decode(b64_str))
    disk_lf = (ROOT / "scripts" / "eval_how2compress_v4.py").read_bytes().replace(b"\r\n", b"\n")
    assert hashlib.sha256(decoded).hexdigest() == expected_sha
    assert decoded.replace(b"\r\n", b"\n") == disk_lf

    # Verify CLI flags against build_arg_parser()
    parser = build_h2c_arg_parser()
    valid_flags = set()
    for act in parser._actions:
        valid_flags.update(act.option_strings)

    checked_flags = 0
    for src in code_sources:
        if "eval_how2compress_v4.py" not in src or "EMBEDDED_EVAL_HOW2COMPRESS_V4" in src:
            continue
        for m in re.finditer(r'"(--[a-zA-Z0-9_]+)"', src):
            assert m.group(1) in valid_flags, f"Unknown How2Compress CLI flag: {m.group(1)}"
            checked_flags += 1
    assert checked_flags >= 15

    # Verify V1 checkpoint dataset slug is documented in Cell 0
    assert "ngynanhthuw/t-scope-v4-how2compress-v1-checkpoints" in "".join(nb["cells"][0]["source"])
    # Verify Mode 1 is skipped and Step A runs x265_ldp WITHOUT --eval_x264, exporting before Step B
    assert '"--mode", "original"' not in full_src
    step_a_cell = next(s for s in code_sources if "cmd_disj_x265" in s)
    step_b_cell = next(s for s in code_sources if "cmd_disj_x264" in s)
    assert '"--disjoint_ckpt"' in step_a_cell
    assert '"--resume"' in step_a_cell
    assert '"--eval_x264"' not in step_a_cell
    assert "run_mode3_compare_and_export" in step_a_cell
    assert "how2compress_v4_results_bundle" in step_a_cell
    assert '"--disjoint_ckpt"' in step_b_cell
    assert '"--eval_x264"' in step_b_cell
    assert '"--resume"' in step_b_cell
    assert "run_mode3_compare_and_export" in step_b_cell


def test_accmpeg_part2_embedded_payloads_and_cli_contract() -> None:
    nb = _load_nb(ACC_PART2_NB)
    code_sources = _code_cells(nb)
    full_src = "\n".join(code_sources)

    embed_cell = next(s for s in code_sources if "EMBEDDED_FILES" in s)
    ns = _extract_defs_from_cell(embed_cell, ["EMBEDDED_FILES"])
    embedded = ns["EMBEDDED_FILES"]
    for rel_p in ("models/accmpeg_model.py", "scripts/eval_accmpeg_v4.py"):
        assert rel_p in embedded
        exp_sha, b64_payload = embedded[rel_p]
        raw = zlib.decompress(base64.b64decode(b64_payload))
        disk_lf = (ROOT / rel_p).read_bytes().replace(b"\r\n", b"\n")
        assert hashlib.sha256(raw).hexdigest() == exp_sha
        assert raw.replace(b"\r\n", b"\n") == disk_lf

    # Verify CLI flags against build_arg_parser()
    parser = build_accmpeg_arg_parser()
    valid_flags = set()
    for act in parser._actions:
        valid_flags.update(act.option_strings)

    checked_flags = 0
    for src in code_sources:
        tree = ast.parse(src)
        for node in ast.walk(tree):
            if isinstance(node, ast.List) and "eval_accmpeg_v4.py" in ast.unparse(node):
                for elt in node.elts:
                    if isinstance(elt, ast.Constant) and isinstance(elt.value, str) and elt.value.startswith("--"):
                        assert elt.value in valid_flags, f"Unknown AccMPEG CLI flag: {elt.value}"
                        checked_flags += 1
    assert checked_flags >= 10

    # Verify V1 checkpoint dataset slug is documented in Cell 0
    assert "ngynanhthuw/t-scope-v4-accmpeg-v1-checkpoints" in "".join(nb["cells"][0]["source"])
    # Verify Part 2 skips train_and_eval, clones KuntaiDu/AccMPEG, runs x264_ldp eval only, and zips bundle
    assert "train_and_eval" not in full_src
    assert "https://github.com/KuntaiDu/AccMPEG.git" in full_src
    eval_cell = next(s for s in code_sources if "cmd_x264" in s)
    assert '"--mode", "eval"' in eval_cell
    assert '"--codecs", "x264_ldp"' in eval_cell
    assert '"--skip_existing"' in eval_cell
    assert '"--upstream_repo_dir"' in eval_cell
    assert "generate_accmpeg_reports" in eval_cell
    assert "accmpeg_v4_results_bundle" in full_src


@pytest.mark.parametrize("nb_path", [H2C_PART2_NB, ACC_PART2_NB])
def test_hybrid_x265_ste_stderr_patch_compiles_and_suppresses_spam(nb_path: Path) -> None:
    nb = _load_nb(nb_path)
    boot_cell = next(s for s in _code_cells(nb) if "def patch_hybrid_x265_ste_stderr" in s)
    ns = _extract_defs_from_cell(boot_cell, ["patch_hybrid_x265_ste_stderr"])
    patch_fn = ns["patch_hybrid_x265_ste_stderr"]

    with tempfile.TemporaryDirectory() as td:
        tmp_path = Path(td)
        ste_copy = tmp_path / "hybrid_x265_ste.py"
        shutil.copy2(HYBRID_STE_SRC, ste_copy)

        # First patch returns True and compiles cleanly
        assert patch_fn(ste_copy) is True
        py_compile.compile(str(ste_copy), doraise=True)
        patched_txt = ste_copy.read_text(encoding="utf-8")
        for var_name in ("cmd_enc", "cmd_retry1", "cmd_retry2", "cmd_dec"):
            assert f"_run_ffmpeg_quiet({var_name})" in patched_txt
            assert f"subprocess.run({var_name}, check=True)" not in patched_txt

        # Second call is cleanly idempotent
        assert patch_fn(ste_copy) is False

        # Load patched module and verify runtime behavior of _run_ffmpeg_quiet:
        # (1) silent stderr on rc=0 (no set_mempolicy spam!)
        # (2) prints stderr AND re-raises CalledProcessError on rc!=0
        spec = importlib.util.spec_from_file_location("patched_hybrid_x265_ste_test", ste_copy)
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        run_quiet = mod._run_ffmpeg_quiet

        buf_ok = io.StringIO()
        with contextlib.redirect_stderr(buf_ok):
            res = run_quiet([sys.executable, "-c", "import sys; sys.stderr.write('set_mempolicy: Operation not permitted\\n')"])
        assert res.returncode == 0
        assert buf_ok.getvalue() == ""

        buf_err = io.StringIO()
        with contextlib.redirect_stderr(buf_err):
            with pytest.raises(subprocess.CalledProcessError):
                run_quiet([sys.executable, "-c", "import sys; sys.stderr.write('REAL_FFMPEG_ERROR\\n'); sys.exit(1)"])
        assert "REAL_FFMPEG_ERROR" in buf_err.getvalue()


@pytest.mark.parametrize(
    "mount_rel",
    [
        "notebooks/ngynanhthuw/t-scope-v4-how2compress-multi-domain/outputs_how2compress_v4",
        "datasets/ngynanhthuw/t-scope-v4-how2compress-v1-checkpoints/outputs_how2compress_v4",
        "t-scope-v4-how2compress-v1-checkpoints",
    ],
)
def test_how2compress_v1_staging_and_two_step_report_merge(mount_rel: str) -> None:
    nb = _load_nb(H2C_PART2_NB)
    stage_cell = next(s for s in _code_cells(nb) if "def stage_how2compress_v1_outputs" in s)
    merge_cell = next(s for s in _code_cells(nb) if "def merge_disjoint_report_x265_and_x264" in s)
    ns_stage = _extract_defs_from_cell(
        stage_cell,
        ["_PRUNE_IMAGE_DIRS", "_iter_pruned_files", "_is_valid_json_file", "stage_how2compress_v1_outputs"],
    )
    ns_merge = _extract_defs_from_cell(merge_cell, ["merge_disjoint_report_x265_and_x264"])
    stage_fn = ns_stage["stage_how2compress_v1_outputs"]
    merge_fn = ns_merge["merge_disjoint_report_x265_and_x264"]

    with tempfile.TemporaryDirectory() as td:
        tmp_path = Path(td)
        # Build mock /kaggle/input tree (including raw-frame dirs to confirm fast pruned walk)
        k_in = tmp_path / "kaggle_input"
        (k_in / "mot17challenge" / "MOT17" / "train" / "MOT17-11-FRCNN" / "img1").mkdir(parents=True)
        (k_in / "mot17challenge" / "MOT17" / "train" / "MOT17-11-FRCNN" / "img1" / "000001.jpg").write_bytes(b"img")

        v1_out = k_in / mount_rel
        (v1_out / "original" / "checkpoints").mkdir(parents=True)
        (v1_out / "disjoint_multidomain" / "checkpoints").mkdir(parents=True)

        # Original V1 artifacts
        orig_report = {
            "schema_version": SCHEMA_VERSION,
            "mode": "original",
            "leak_free": False,
            "diagnostic_bridge_multidomain_x265_ldp": {},
        }
        (v1_out / "original" / "how2compress_original_v4_report.json").write_text(json.dumps(orig_report), encoding="utf-8")
        (v1_out / "original" / "checkpoints" / "orig_best.pt").write_bytes(b"orig_ckpt")
        for ds in ("mot17", "mot20", "visdrone", "kitti_val"):
            (v1_out / "original" / f"eval_orig_bridge_{ds}_x265_ldp.json").write_text(
                json.dumps({"methods": {"how2compress_orig_bridge_orig_qp": {"bdbr_frcnn_ap50": -5.0}}}),
                encoding="utf-8",
            )

        # Disjoint V1 artifacts: trained best ckpt, history, 1 valid eval JSON + 1 truncated partial JSON
        (v1_out / "disjoint_multidomain" / "checkpoints" / "how2compress_disjoint_best.pt").write_bytes(b"BEST_PT_BYTES")
        (v1_out / "disjoint_multidomain" / "checkpoints" / "how2compress_disjoint_latest.pt").write_bytes(b"LATEST_SKIP")
        (v1_out / "disjoint_multidomain" / "train_history.json").write_text(
            json.dumps([{"epoch": 1, "val_loss": 0.42}]), encoding="utf-8"
        )
        (v1_out / "disjoint_multidomain" / "eval_how2compress_v4_mot17_x265_ldp.json").write_text(
            json.dumps({"methods": {"how2compress_v4_orig_qp": {"bdbr_frcnn_ap50": -8.5, "bdbr_yolov8s_ap50": -7.1, "bdbr_hota": -5.0}}}),
            encoding="utf-8",
        )
        (v1_out / "disjoint_multidomain" / "eval_how2compress_v4_mot20_x265_ldp.json").write_text(
            "{truncated_partial_json", encoding="utf-8"
        )

        out_root = tmp_path / "working_out"
        res = stage_fn(k_in, out_root)

        assert Path(res["best_ckpt"]).is_file()
        assert Path(res["best_ckpt"]).read_bytes() == b"BEST_PT_BYTES"
        assert (out_root / "disjoint_multidomain" / "train_history.json").is_file()
        assert (out_root / "original" / "how2compress_original_v4_report.json").is_file()
        assert (out_root / "original" / "checkpoints" / "orig_best.pt").is_file()
        for ds in ("mot17", "mot20", "visdrone", "kitti_val"):
            assert (out_root / "original" / f"eval_orig_bridge_{ds}_x265_ldp.json").is_file()
        assert res["copied_disjoint_eval_jsons"] == ["eval_how2compress_v4_mot17_x265_ldp.json"]
        assert len(res["skipped_corrupt_jsons"]) == 1
        assert not (out_root / "disjoint_multidomain" / "eval_how2compress_v4_mot20_x265_ldp.json").exists()

        # Simulate Step A completing all 4 x265_ldp JSONs, then Step B overwriting wrapper with only mot17+kitti_val
        disj_dir = out_root / "disjoint_multidomain"
        for ds, val in (("mot20", -6.2), ("visdrone", -4.8), ("kitti_val", -9.1)):
            (disj_dir / f"eval_how2compress_v4_{ds}_x265_ldp.json").write_text(
                json.dumps({"methods": {"how2compress_v4_orig_qp": {"bdbr_frcnn_ap50": val, "bdbr_yolov8s_ap50": val, "bdbr_hota": val}}}),
                encoding="utf-8",
            )
        for ds, val in (("mot17", -10.3), ("kitti_val", -11.4)):
            (disj_dir / f"eval_how2compress_v4_{ds}_x264_ldp.json").write_text(
                json.dumps({"methods": {"how2compress_v4_orig_qp": {"bdbr_frcnn_ap50": val}}}),
                encoding="utf-8",
            )
        # Overwritten wrapper from Step B (--eval_datasets mot17 kitti_val --eval_x264)
        partial_wrapper = {
            "schema_version": SCHEMA_VERSION,
            "mode": "disjoint_multidomain",
            "provenance": {"history": []},
            "evaluations": {
                "x265_ldp": {"mot17": {"methods": {}}, "kitti_val": {"methods": {}}},
                "x264_ldp": {"mot17": {"methods": {}}, "kitti_val": {"methods": {}}},
            },
        }
        (disj_dir / "how2compress_disjoint_multidomain_v4_report.json").write_text(
            json.dumps(partial_wrapper), encoding="utf-8"
        )

        merged_path = merge_fn(out_root)
        merged = json.loads(merged_path.read_text(encoding="utf-8"))
        assert sorted(merged["evaluations"]["x265_ldp"].keys()) == ["kitti_val", "mot17", "mot20", "visdrone"]
        assert sorted(merged["evaluations"]["x264_ldp"].keys()) == ["kitti_val", "mot17"]
        assert merged["provenance"]["history"] == [{"epoch": 1, "val_loss": 0.42}]

        # Verify Mode 3 compare preserves all 4 x265_ldp datasets + 2 x264_ldp datasets
        c_args = build_h2c_arg_parser().parse_args(
            [
                "--mode", "compare",
                "--output_dir", str(out_root),
                "--ref_eval_reports_dir", str(ROOT / "outputs_v4_multidomain" / "eval_reports"),
            ]
        )
        summary = generate_v4_comparison_report(c_args)
        assert sorted(summary["disjoint_x264_ldp"].keys()) == ["kitti_val", "mot17"]
        row = next(r for r in summary["multidomain_x265_ldp_table"] if r["label"] == "How2Compress-v4 (Disjoint OrigQP)")
        for ds in ("mot17", "mot20", "visdrone", "kitti_val"):
            assert row["datasets"][ds]["bdbr_frcnn_ap50"] is not None

        # Missing checkpoint fails fast with clear AssertionError
        with pytest.raises(AssertionError, match="how2compress_disjoint_best.pt"):
            stage_fn(tmp_path / "empty_input", tmp_path / "empty_out")


@pytest.mark.parametrize(
    "mount_rel",
    [
        "notebooks/ngynanhthuw/t-scope-v4-accmpeg-multi-domain/outputs_accmpeg_v4",
        "datasets/ngynanhthuw/t-scope-v4-accmpeg-v1-checkpoints/outputs_accmpeg_v4",
        "t-scope-v4-accmpeg-v1-checkpoints",
    ],
)
def test_accmpeg_v1_staging_skips_accgrad_cache_and_enforces_required_files(mount_rel: str) -> None:
    nb = _load_nb(ACC_PART2_NB)
    stage_cell = next(s for s in _code_cells(nb) if "def stage_accmpeg_v1_outputs" in s)
    ns = _extract_defs_from_cell(
        stage_cell,
        ["_PRUNE_IMAGE_DIRS", "_REQUIRED_X265_JSONS", "_is_valid_json_file", "_pick_preferred", "stage_accmpeg_v1_outputs"],
    )
    stage_fn = ns["stage_accmpeg_v1_outputs"]

    with tempfile.TemporaryDirectory() as td:
        tmp_path = Path(td)
        k_in = tmp_path / "kaggle_input"
        v1_out = k_in / mount_rel
        (v1_out / "checkpoints").mkdir(parents=True)
        (v1_out / "checkpoints" / "accmpeg_v4_best.pt").write_bytes(b"ACCMPEG_BEST_PT")
        # Huge training cache that MUST be skipped
        (v1_out / "accgrad_cache_v4.pt").write_bytes(b"HUGE_CACHE_DO_NOT_COPY")
        (v1_out / "accmpeg_v4_summary.json").write_text(
            json.dumps({"training": {"epochs": 10}, "complexity": {"fps": 120.0}}), encoding="utf-8"
        )
        (v1_out / "ACCMPEG_V4_REPORT.md").write_text("# V1 Report\n", encoding="utf-8")
        (v1_out / "table_accmpeg_v4.tex").write_text("% V1 TeX\n", encoding="utf-8")

        for ds in ("mot17", "mot20", "visdrone", "kitti_val"):
            (v1_out / f"eval_accmpeg_{ds}_x265_ldp.json").write_text(
                json.dumps({"dataset": ds, "codec": "x265_ldp", "methods": {"anchor": {}}}),
                encoding="utf-8",
            )

        out_dir = tmp_path / "working_accmpeg"
        res = stage_fn(k_in, out_dir)

        assert Path(res["best_ckpt"]) == out_dir / "checkpoints" / "accmpeg_v4_best.pt"
        assert Path(res["best_ckpt"]).read_bytes() == b"ACCMPEG_BEST_PT"
        assert (out_dir / "accmpeg_v4_summary.json").is_file()
        assert (out_dir / "ACCMPEG_V4_REPORT.md").is_file()
        assert (out_dir / "table_accmpeg_v4.tex").is_file()
        assert len(res["staged_x265_jsons"]) == 4
        # Confirm huge accgrad_cache_v4.pt was explicitly skipped!
        assert not (out_dir / "accgrad_cache_v4.pt").exists()
        assert any("accgrad_cache_v4.pt" in p for p in res["skipped_cache_files"])

        # Verify unified 6-eval re-aggregation (4 x265_ldp + 2 x264_ldp) preserves V1 training & complexity
        prev_sum = json.loads((out_dir / "accmpeg_v4_summary.json").read_text(encoding="utf-8"))
        for ds in ("mot17", "kitti_val"):
            (out_dir / f"eval_accmpeg_{ds}_x264_ldp.json").write_text(
                json.dumps({"dataset": ds, "codec": "x264_ldp", "num_clips": 20, "methods": {"anchor": {}, "accmpeg_nonneg": {"bdbr_frcnn_ap50": -6.5}}}),
                encoding="utf-8",
            )
        all_reports = {
            jp.stem.replace("eval_accmpeg_", ""): json.loads(jp.read_text(encoding="utf-8"))
            for jp in sorted(out_dir.glob("eval_accmpeg_*.json"))
        }
        merged_sum = generate_accmpeg_reports(
            out_dir,
            all_reports,
            train_meta=prev_sum.get("training"),
            complexity=prev_sum.get("complexity"),
            ref_reports_dir=ROOT / "outputs_v4_multidomain" / "eval_reports",
        )
        assert sorted(merged_sum["evaluations"].keys()) == [
            "kitti_val_x264_ldp",
            "kitti_val_x265_ldp",
            "mot17_x264_ldp",
            "mot17_x265_ldp",
            "mot20_x265_ldp",
            "visdrone_x265_ldp",
        ]
        assert merged_sum["training"] == {"epochs": 10}
        assert merged_sum["complexity"] == {"fps": 120.0}
        assert "## 2. H.264" in (out_dir / "ACCMPEG_V4_REPORT.md").read_text(encoding="utf-8")

        # Removing one required x265_ldp JSON must fail fast
        (v1_out / "eval_accmpeg_visdrone_x265_ldp.json").unlink()
        with pytest.raises(AssertionError, match="eval_accmpeg_visdrone_x265_ldp.json"):
            stage_fn(k_in, tmp_path / "working_missing_json")

        # Missing checkpoint must fail fast
        (v1_out / "checkpoints" / "accmpeg_v4_best.pt").unlink()
        with pytest.raises(AssertionError, match="accmpeg_v4_best.pt"):
            stage_fn(k_in, tmp_path / "working_missing_ckpt")
