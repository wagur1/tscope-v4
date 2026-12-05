"""Offline unit & real-codec integration tests for How2Compress vs. T-SCOPE v3 comparison suite."""
import json
import re
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.eval_how2compress_comparison import (
    How2CompressAdaptedModel,
    ORIG_REWARD_MAPPING,
    build_arg_parser,
    build_fg_macroblock_mask,
    compute_mb_ssim_per_block,
    emphasis_levels_to_dqp,
    generate_comparison_report,
    probe_app_enc_cuda_em,
    vectorized_adjust_emphasis_labels,
)
from scripts.experiment_protocol import CRFS, SCHEMA_VERSION
from video_codecs.hybrid_x265_ste import HybridX265STE


class _DummyMobileViTBackbone(nn.Module):
    """Lightweight offline stub returning [B, 64, H/4, W/4] features without HuggingFace downloads."""

    def __init__(self, out_channels: int = 64) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, out_channels, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class How2CompressComparisonTests(unittest.TestCase):
    def test_emphasis_levels_to_dqp_nonneg_and_bidir_exact_values(self):
        levels = torch.tensor([0, 1, 2, 3, 4], dtype=torch.long)
        nonneg = emphasis_levels_to_dqp(levels, mode="nonneg", max_pos_dqp=7.14)
        self.assertTrue(torch.allclose(nonneg, torch.tensor([7.14, 5.355, 3.57, 1.785, 0.0]), atol=1e-4))

        bidir = emphasis_levels_to_dqp(levels, mode="bidir", max_pos_dqp=7.14, max_neg_dqp=-7.14)
        self.assertTrue(torch.allclose(bidir, torch.tensor([7.14, 3.57, 0.0, -3.57, -7.14]), atol=1e-4))

        constqp_off = emphasis_levels_to_dqp(levels, mode="orig_constqp_offset", base_qp=37.0)
        self.assertTrue(torch.allclose(constqp_off, torch.tensor([8.0, 4.0, 0.0, -3.0, -7.0]).clamp(-9.18, 7.14), atol=1e-4))

    def test_vectorized_adjust_emphasis_labels_matches_upstream_rules(self):
        # 2x2 macroblocks over 32x32 image
        mb_h, mb_w, img_h, img_w = 2, 2, 32, 32
        # One box in top-left macroblock (0,0), plus a -1 padded sentinel row
        gt_boxes = [torch.tensor([[2.0, 2.0, 14.0, 14.0], [-1.0, -1.0, -1.0, -1.0]])]
        emp_indices = torch.tensor([[2, 2, 2, 4]], dtype=torch.long)
        # (0,0) inside low SSIM -> +1 -> 3
        # (0,1) outside high SSIM -> -1 -> 1
        # (1,0) outside low SSIM -> +1 -> 3
        # (1,1) outside high SSIM -> -1 -> 3
        ssim_diffs = torch.tensor([[0.90, 0.98, 0.80, 0.99]], dtype=torch.float32)

        adj = vectorized_adjust_emphasis_labels(
            gt_boxes, emp_indices, ssim_diffs, mb_h, mb_w, img_h, img_w,
            threshold_inside=0.991, threshold_outside=0.947, explore_prob=0.0, halo_cells=0,
        )
        self.assertEqual(adj.tolist(), [[3, 1, 3, 3]])

        # Verify halo_cells=1 dilates (0,0) to cover all 2x2 macroblocks
        halo_mask = build_fg_macroblock_mask(gt_boxes, mb_h, mb_w, img_h, img_w, halo_cells=1)
        self.assertTrue(bool(halo_mask.all().item()))

    def test_adapted_model_no_double_softmax_and_real_codec_roundtrip(self):
        torch.manual_seed(2026)
        model = How2CompressAdaptedModel(
            resize_factor=4,
            in_channels=64,
            backbone_override=_DummyMobileViTBackbone(out_channels=64),
        )
        clip = torch.rand(1, 2, 3, 128, 128)
        flat = clip.view(2, 3, 128, 128)
        mb_hw = (128 // 16, 128 // 16)
        out = model(flat, mb_hw)

        self.assertEqual(tuple(out["logits"].shape), (2, 5, 8, 8))
        self.assertEqual(tuple(out["levels"].shape), (2, 8, 8))
        # Ensure raw logits are NOT already softmax probabilities (sum across classes != 1 everywhere)
        logit_sums = out["logits"].sum(dim=1)
        self.assertFalse(torch.allclose(logit_sums, torch.ones_like(logit_sums), atol=1e-2))

        # Verify mb_ssim + loss decreases across 2 optimization steps
        ssim_blk = compute_mb_ssim_per_block(flat * 0.9, flat, block_size=16)
        self.assertEqual(tuple(ssim_blk.shape), (2, 64))
        self.assertTrue(bool(((ssim_blk >= 0.0) & (ssim_blk <= 1.0)).all().item()))

        targets = torch.full((2, 64), 3, dtype=torch.long)
        rw = torch.exp(torch.tensor(ORIG_REWARD_MAPPING, dtype=torch.float32))
        opt = torch.optim.AdamW(model.parameters(), lr=5e-3)
        losses = []
        for _ in range(3):
            o = model(flat, mb_hw)
            loss, _ = model.compute_loss(o["logits"], targets, rw, fg_mask=torch.zeros(2, 8, 8), rate_weight=0.1)
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(float(loss.item()))
        self.assertLess(losses[-1], losses[0])

        # Real ffmpeg libx265 (family_id=0) & libx264 (family_id=1) roundtrip with nonneg & bidir dQP
        if shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None:
            self.skipTest("ffmpeg/ffprobe unavailable")
        codec = HybridX265STE(use_real_x265_in_forward=True, preset="ultrafast")
        with torch.no_grad():
            lvls = model(flat, mb_hw)["levels"].unsqueeze(0)
            for mode in ("nonneg", "bidir"):
                dqp = emphasis_levels_to_dqp(lvls, mode=mode)
                for fam in (0, 1):
                    res = codec.evaluate_real_x265(clip, qp=32, ctu_qp_offsets=dqp, family_id=fam, gop_len=2, bframes=0)
                    self.assertEqual(tuple(res["video_recon"].shape), tuple(clip.shape))
                    self.assertGreater(float(res["total_bpp"]), 0.0)
                    self.assertEqual(res["pix_fmt"], "yuv420p")

    def test_probe_app_enc_cuda_em_graceful_fallback_on_missing_binary(self):
        with tempfile.TemporaryDirectory() as td:
            res = probe_app_enc_cuda_em(Path(td), device_id=0)
            self.assertFalse(res["available"])
            self.assertEqual(res["backend"], "libx264_constqp_addroi_fallback")
            self.assertTrue(bool(res["reason"]))

    def test_compare_mode_generates_valid_markdown_latex_json_from_real_tscope_reports(self):
        tscope_sota = ROOT / "outputs_kaggle_pool" / "pulled_sota_00_kaggle" / "sota_and_tracking_report.json"
        tscope_trk = ROOT / "outputs_kaggle_pool" / "pulled_sota_01_tracking" / "sota_and_tracking_report.json"
        tscope_cmp = ROOT / "outputs_kaggle_pool" / "preview_sota_03_complexity" / "sota_and_tracking_report.json"

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            if tscope_sota.is_file() and tscope_trk.is_file() and tscope_cmp.is_file():
                sota_data = json.loads(tscope_sota.read_text(encoding="utf-8"))
                real_anc = sota_data["external_sota_baselines"]["methods"]["anchor_x265"]
            else:
                real_anc = {
                    "per_qp": {
                        "27": {"total_bpp": 0.2030, "gt_ap50_pct": 64.30},
                        "32": {"total_bpp": 0.0927, "gt_ap50_pct": 60.20},
                        "37": {"total_bpp": 0.0418, "gt_ap50_pct": 52.30},
                        "42": {"total_bpp": 0.0180, "gt_ap50_pct": 41.01},
                    }
                }
                sota_fixture = {
                    "external_sota_baselines": {
                        "methods": {
                            "anchor_x265": real_anc,
                            "tscope_iwa_gop_qp_reuse": {
                                "bdbr_tot_gt_ap50_pct": -11.92,
                                "bdbr_tot_gt_ap50_ci95": [-18.91, -6.00],
                                "bdbr_p_gt_ap50_pct": -11.38,
                                "bdbr_tot_gt_ap50_95_pct": -8.24,
                                "bdbr_tot_yolo_gt_ap50_pct": -17.49,
                                "bdbr_tot_yolo_gt_ap50_95_pct": -15.10,
                            },
                            "tscope_full": {
                                "bdbr_tot_gt_ap50_pct": -8.87,
                                "bdbr_tot_gt_ap50_ci95": [-13.45, -4.38],
                                "bdbr_p_gt_ap50_pct": -8.40,
                                "bdbr_tot_gt_ap50_95_pct": -10.09,
                                "bdbr_tot_yolo_gt_ap50_pct": -21.87,
                                "bdbr_tot_yolo_gt_ap50_95_pct": -19.20,
                            },
                        }
                    }
                }
                trk_fixture = {
                    "mot17_tracking_metrics": {
                        "anchor_x265": {"per_qp": {"27": {"mota_pct": 39.0, "hota_pct": 44.0, "idsw": 210}}},
                        "tscope_full": {
                            "per_qp": {"27": {"mota_pct": 39.2, "hota_pct": 44.5, "idsw": 195}},
                            "bdbr_tot_mota_pct": 15.53,
                            "bdbr_tot_idf1_pct": -0.71,
                            "bdbr_tot_hota_pct": -2.22,
                        },
                    }
                }
                cmp_fixture = {"complexity_runtime_table": {"neural_pre_editors": {}}}
                tscope_sota = td_p / "tscope_sota.json"
                tscope_trk = td_p / "tscope_trk.json"
                tscope_cmp = td_p / "tscope_cmp.json"
                tscope_sota.write_text(json.dumps(sota_fixture), encoding="utf-8")
                tscope_trk.write_text(json.dumps(trk_fixture), encoding="utf-8")
                tscope_cmp.write_text(json.dumps(cmp_fixture), encoding="utf-8")

            fake_adapt = {
                "schema_version": SCHEMA_VERSION,
                "mode": "adapted",
                "hevc_libx265_eval": {
                    "methods": {
                        "anchor_x265": real_anc,
                        "how2compress_adapted_nonneg": {
                            "bdbr_tot_gt_ap50_pct": -4.2,
                            "bdbr_tot_gt_ap50_ci95": [-7.1, -1.3],
                            "bdbr_p_gt_ap50_pct": -3.8,
                            "bdbr_tot_gt_ap50_95_pct": -4.5,
                            "bdbr_tot_yolo_gt_ap50_pct": -5.1,
                            "bdbr_tot_yolo_gt_ap50_95_pct": -4.9,
                        },
                        "how2compress_adapted_bidir": {
                            "bdbr_tot_gt_ap50_pct": -2.1,
                            "bdbr_tot_gt_ap50_ci95": [-5.0, 0.8],
                            "bdbr_p_gt_ap50_pct": -1.7,
                            "bdbr_tot_gt_ap50_95_pct": -3.0,
                            "bdbr_tot_yolo_gt_ap50_pct": -2.4,
                            "bdbr_tot_yolo_gt_ap50_95_pct": -2.6,
                        },
                    },
                    "tracking": {
                        "how2compress_adapted_nonneg": {
                            "per_qp": {"27": {"mota_pct": 38.1, "hota_pct": 43.0, "idsw": 230}},
                            "bdbr_tot_mota_pct": 1.2,
                            "bdbr_tot_idf1_pct": -0.5,
                            "bdbr_tot_hota_pct": -0.8,
                        }
                    },
                },
            }
            adapt_json_p = td_p / "how2compress_adapted_report.json"
            adapt_json_p.write_text(json.dumps(fake_adapt), encoding="utf-8")

            parser = build_arg_parser()
            args = parser.parse_args([
                "--mode", "compare",
                "--output_dir", str(td_p),
                "--adapted_json", str(adapt_json_p),
                "--tscope_sota_json", str(tscope_sota),
                "--tscope_tracking_json", str(tscope_trk),
                "--tscope_complexity_json", str(tscope_cmp),
            ])
            summary = generate_comparison_report(args)
            self.assertEqual(summary["schema_version"], SCHEMA_VERSION)
            self.assertTrue(summary["anchor_parity_check"]["passed"])
            self.assertEqual(summary["anchor_parity_check"]["max_total_bpp_diff"], 0.0)

            md_text = (td_p / "HOW2COMPRESS_VS_TSCOPE_REPORT.md").read_text(encoding="utf-8")
            tex_text = (td_p / "table_how2compress_comparison.tex").read_text(encoding="utf-8")
            self.assertIn("How2Compress-Adapted (NonNeg)", md_text)
            self.assertIn("T-SCOPE Full (Ours)", md_text)
            self.assertIn(r"\begin{table*}", tex_text)
            self.assertIn("wu2025how2compress", tex_text)

    def test_colab_notebook_valid_nbformat_and_cli_contract(self):
        nb_path = ROOT / "notebooks" / "colab_how2compress_vs_tscope.ipynb"
        self.assertTrue(nb_path.is_file(), f"Missing Colab notebook: {nb_path}")
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        self.assertEqual(nb.get("nbformat"), 4)
        self.assertGreaterEqual(len(nb.get("cells", [])), 7)

        parser = build_arg_parser()
        valid_flags = set()
        for act in parser._actions:
            valid_flags.update(act.option_strings)

        joined_src = "\n".join("".join(c.get("source", [])) for c in nb["cells"])
        self.assertIn("eval_how2compress_comparison.py", joined_src)
        # Join backslash-continued shell commands so we only inspect flags passed to eval_how2compress_comparison.py
        normalized = joined_src.replace("\\\n", " ")
        for line in normalized.splitlines():
            if "eval_how2compress_comparison.py" in line:
                for m in re.finditer(r"(--[a-zA-Z0-9_]+)", line):
                    flag = m.group(1)
                    self.assertIn(flag, valid_flags, f"Notebook uses unknown CLI flag: {flag}")


if __name__ == "__main__":
    unittest.main()
