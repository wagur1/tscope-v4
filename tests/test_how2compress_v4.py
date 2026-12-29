"""Comprehensive unit & synthetic-video integration tests for How2Compress v4 (`scripts/eval_how2compress_v4.py`)."""
from __future__ import annotations

import base64
import gzip
import hashlib
import json
import re
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.eval_how2compress_v4 import (
    DISJOINT_BALANCED_CLASS_WEIGHTS,
    ORIG_REWARD_MAPPING,
    UPSTREAM_AUDIT_GAPS,
    VERIFIED_KAGGLE_SLUGS,
    How2CompressMobileViTV2,
    build_arg_parser,
    build_dual_exploration_transition_tables,
    build_fg_macroblock_mask,
    build_multidomain_disjoint_train_val,
    calibrate_pet_thresholds,
    check_anchor_parity,
    compute_mb_ssim_per_block,
    diagnose_double_softmax_vs_clean_logits,
    discover_kaggle_datasets,
    emphasis_levels_to_dqp,
    generate_v4_comparison_report,
    pixel_mask_to_fg_macroblock_mask,
    probe_app_enc_cuda_em,
    region_aware_dual_exploration,
    summarize_dataset_eval,
    train_disjoint_multidomain_how2compress,
)
from scripts.experiment_protocol import CRFS, SCHEMA_VERSION
from video_codecs.hybrid_x265_ste import HybridX265STE


class _DummyMobileViTV2Backbone(nn.Module):
    """Lightweight offline stub returning [B, 64, H/16, W/16] features without HuggingFace downloads."""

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


class How2CompressV4Tests(unittest.TestCase):
    def test_emphasis_levels_to_dqp_all_modes_and_crf_invariance(self):
        levels = torch.tensor([0, 1, 2, 3, 4], dtype=torch.long)

        # orig_qp_spacing is always centered at upstream QP=37 -> identical across all operating CRFs!
        expected_orig = torch.tensor([7.14, 4.0, 0.0, -3.0, -7.0])
        for crf in CRFS:
            dqp_orig = emphasis_levels_to_dqp(levels, mode="orig_qp_spacing", base_qp=float(crf))
            self.assertTrue(torch.allclose(dqp_orig, expected_orig, atol=1e-4))

        # orig_constqp_offset subtracts explicit base_qp (for 1-frame fixed-QP H.264)
        dqp_cqp = emphasis_levels_to_dqp(levels, mode="orig_constqp_offset", base_qp=37.0)
        self.assertTrue(torch.allclose(dqp_cqp, expected_orig, atol=1e-4))
        dqp_cqp45 = emphasis_levels_to_dqp(levels, mode="orig_constqp_offset", base_qp=45.0)
        self.assertTrue(torch.allclose(dqp_cqp45, torch.tensor([0.0, -4.0, -8.0, -9.18, -9.18]), atol=1e-4))

        # nonneg strictly coarsens background [0, +7.14]
        nonneg = emphasis_levels_to_dqp(levels, mode="nonneg", max_pos_dqp=7.14)
        self.assertTrue(torch.allclose(nonneg, torch.tensor([7.14, 5.355, 3.57, 1.785, 0.0]), atol=1e-4))

        # nonneg_orig_spacing preserves exact upstream (45-QP)/15 ratio inside [0, +7.14]
        nn_orig = emphasis_levels_to_dqp(levels, mode="nonneg_orig_spacing", max_pos_dqp=7.14)
        expected_nn_orig = torch.tensor([1.0, 11.0 / 15.0, 7.0 / 15.0, 4.0 / 15.0, 0.0]) * 7.14
        self.assertTrue(torch.allclose(nn_orig, expected_nn_orig, atol=1e-4))

        # bidir symmetric around level 2
        bidir = emphasis_levels_to_dqp(levels, mode="bidir", max_pos_dqp=7.14, max_neg_dqp=-7.14)
        self.assertTrue(torch.allclose(bidir, torch.tensor([7.14, 3.57, 0.0, -3.57, -7.14]), atol=1e-4))

    def test_pet_calibration_and_mb_ssim_monotonicity(self):
        torch.manual_seed(2026)
        clean = torch.rand(2, 3, 64, 64)
        mild_noisy = (clean + 0.02 * torch.randn_like(clean)).clamp(0.0, 1.0)
        heavy_noisy = (clean + 0.20 * torch.randn_like(clean)).clamp(0.0, 1.0)

        ssim_mild = compute_mb_ssim_per_block(mild_noisy, clean, block_size=16)
        ssim_heavy = compute_mb_ssim_per_block(heavy_noisy, clean, block_size=16)
        self.assertEqual(tuple(ssim_mild.shape), (2, 16))
        self.assertTrue(bool(((ssim_mild >= 0.0) & (ssim_mild <= 1.0)).all().item()))
        self.assertGreater(float(ssim_mild.mean().item()), float(ssim_heavy.mean().item()))

        fg_mask = torch.zeros((2, 16), dtype=torch.bool)
        fg_mask[:, :4] = True
        tau_in_m, tau_out_m = calibrate_pet_thresholds(ssim_mild, fg_masks=fg_mask, q_inside=0.85, q_outside=0.35)
        tau_in_h, tau_out_h = calibrate_pet_thresholds(ssim_heavy, fg_masks=fg_mask, q_inside=0.85, q_outside=0.35)
        self.assertGreater(tau_in_m, tau_out_m)
        self.assertGreater(tau_in_h, tau_out_h)
        # PET thresholds adapt downward when compression distortion is heavier!
        self.assertLess(tau_out_h, tau_out_m)

    def test_vectorized_region_aware_dual_exploration_deterministic_and_stochastic(self):
        mb_h, mb_w, img_h, img_w = 2, 2, 32, 32
        gt_boxes = [torch.tensor([[2.0, 2.0, 14.0, 14.0], [-1.0, -1.0, -1.0, -1.0]])]
        emp_indices = torch.tensor([[2, 2, 2, 4]], dtype=torch.long)
        # (0,0) FG low SSIM -> +1=3; (0,1) BG high SSIM -> -1=1; (1,0) BG low SSIM -> +1=3; (1,1) BG high SSIM -> -1=3
        ssim_diffs = torch.tensor([[0.90, 0.98, 0.80, 0.99]], dtype=torch.float32)

        adj = region_aware_dual_exploration(
            emp_indices=emp_indices,
            ssim_diffs=ssim_diffs,
            mb_h=mb_h,
            mb_w=mb_w,
            img_h=img_h,
            img_w=img_w,
            gt_boxes_batch=gt_boxes,
            threshold_inside=0.991,
            threshold_outside=0.947,
            explore_prob=0.0,
            halo_cells=0,
            raster_mode="tight_floor_ceil",
        )
        self.assertEqual(adj.tolist(), [[3, 1, 3, 3]])

        # Verify halo_cells=1 dilates (0,0) across all 2x2 macroblocks
        halo_mask = build_fg_macroblock_mask(gt_boxes, mb_h, mb_w, img_h, img_w, halo_cells=1)
        self.assertTrue(bool(halo_mask.all().item()))

        # Verify pixel_mask_to_fg_macroblock_mask matches box mask
        px_mask = torch.zeros((1, 1, 32, 32), dtype=torch.float32)
        px_mask[0, 0, 2:14, 2:14] = 1.0
        mb_from_px = pixel_mask_to_fg_macroblock_mask(px_mask, mb_h, mb_w, halo_cells=0)
        self.assertEqual(mb_from_px.long().tolist(), [[[1, 0], [0, 0]]])

        # Verify vectorized transition tables & stochastic exploration bounds + exponential bias
        up_p, dn_p = build_dual_exploration_transition_tables(num_levels=5, lam=0.3)
        self.assertTrue(torch.allclose(up_p.sum(dim=1), torch.ones(5), atol=1e-5))
        self.assertTrue(torch.allclose(dn_p.sum(dim=1), torch.ones(5), atol=1e-5))
        # Upward from level 1 prefers level 4 > level 3 > level 2 > level 1, and 0 prob for level 0
        self.assertEqual(float(up_p[1, 0].item()), 0.0)
        self.assertGreater(float(up_p[1, 4].item()), float(up_p[1, 1].item()))
        # Downward from level 3 prefers level 0 > level 1 > level 2 > level 3, and 0 prob for level 4
        self.assertEqual(float(dn_p[3, 4].item()), 0.0)
        self.assertGreater(float(dn_p[3, 0].item()), float(dn_p[3, 3].item()))

        rng = torch.Generator().manual_seed(42)
        emp_big = torch.full((64, 4), 2, dtype=torch.long)
        ssim_big = torch.tensor([[0.70, 0.99, 0.70, 0.99]]).expand(64, 4)
        fg_big = torch.tensor([[[True, False], [True, False]]]).expand(64, 2, 2)
        adj_st = region_aware_dual_exploration(
            emp_indices=emp_big,
            ssim_diffs=ssim_big,
            mb_h=2,
            mb_w=2,
            img_h=32,
            img_w=32,
            fg_mask=fg_big,
            threshold_inside=0.95,
            threshold_outside=0.90,
            explore_prob=1.0,
            rng=rng,
        )
        # FG blocks (cols 0,2) must only explore upward (>= 2, <= 4)
        self.assertTrue(bool(((adj_st[:, [0, 2]] >= 2) & (adj_st[:, [0, 2]] <= 4)).all().item()))
        # BG blocks (cols 1,3) must only explore downward (>= 0, <= 2)
        self.assertTrue(bool(((adj_st[:, [1, 3]] >= 0) & (adj_st[:, [1, 3]] <= 2)).all().item()))

    def test_model_forward_temporal_reuse_and_double_softmax_diagnostic(self):
        torch.manual_seed(2026)
        model = How2CompressMobileViTV2(
            resize_factor=16,
            in_channels=64,
            preserve_double_softmax=False,
            backbone_override=_DummyMobileViTV2Backbone(out_channels=64),
        )
        clip = torch.rand(1, 6, 3, 128, 128)
        mb_hw = (8, 8)
        out = model(clip[0], mb_hw)
        self.assertEqual(tuple(out["logits"].shape), (6, 5, 8, 8))
        self.assertEqual(tuple(out["levels"].shape), (6, 8, 8))
        # Raw logits must NOT be pre-softmaxed probabilities
        self.assertFalse(torch.allclose(out["logits"].sum(dim=1), torch.ones(6, 8, 8), atol=1e-2))

        # Temporal interval reuse (interval=3 -> frames 0,1,2 identical and 3,4,5 identical)
        lvls_reuse = model.predict_clip_levels(clip, mb_hw, temporal_interval=3)
        self.assertEqual(tuple(lvls_reuse.shape), (1, 6, 8, 8))
        self.assertTrue(torch.equal(lvls_reuse[:, 0], lvls_reuse[:, 1]))
        self.assertTrue(torch.equal(lvls_reuse[:, 0], lvls_reuse[:, 2]))
        self.assertTrue(torch.equal(lvls_reuse[:, 3], lvls_reuse[:, 4]))

        # Double-softmax diagnostic verifies clean logits strictly beat upstream double-softmax bug
        diag = diagnose_double_softmax_vs_clean_logits(steps=40, lr=0.15, seed=2026)
        self.assertGreater(diag["clean_logits"]["mean_grad_norm"], diag["upstream_double_softmax"]["mean_grad_norm"])
        self.assertLess(diag["clean_logits"]["final_loss"], diag["upstream_double_softmax"]["final_loss"])
        self.assertGreater(diag["upstream_double_softmax"]["theoretical_min_ce"], 0.85)
        self.assertEqual(diag["clean_logits"]["theoretical_min_ce"], 0.0)

        # Clean-logits train step reduces loss monotonically
        cw = torch.tensor(DISJOINT_BALANCED_CLASS_WEIGHTS, dtype=torch.float32)
        targets = torch.full((6, 64), 3, dtype=torch.long)
        opt = torch.optim.AdamW(model.parameters(), lr=5e-3)
        losses = []
        for _ in range(3):
            o = model(clip[0], mb_hw)
            loss, _ = model.compute_loss(o["logits"], targets, class_weights=cw, fg_mask=torch.zeros(6, 8, 8), rate_weight=0.05)
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(float(loss.item()))
        self.assertLess(losses[-1], losses[0])

    def test_real_codec_addroi_roundtrip_x265_and_x264(self):
        if shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None:
            self.skipTest("ffmpeg/ffprobe unavailable in PATH")
        torch.manual_seed(2026)
        # Rich textured synthetic video so QP changes clearly impact bitrate
        base = torch.rand(1, 1, 3, 128, 128)
        clip = (base + 0.05 * torch.randn(1, 4, 3, 128, 128)).clamp(0.0, 1.0)
        codec = HybridX265STE(use_real_x265_in_forward=True, preset="ultrafast", single_thread_ste=True)

        lvls_bg0 = torch.zeros((1, 4, 8, 8), dtype=torch.long)
        lvls_bg0[:, :, 2:6, 2:6] = 4
        lvls_all4 = torch.full((1, 4, 8, 8), 4, dtype=torch.long)

        for fam in (0, 1):  # 0=libx265 (HEVC), 1=libx264 (AVC)
            for mode in ("orig_qp_spacing", "nonneg"):
                dqp_roi = emphasis_levels_to_dqp(lvls_bg0, mode=mode)
                dqp_hi = emphasis_levels_to_dqp(lvls_all4, mode=mode)
                res_roi = codec.evaluate_real_x265(clip, qp=32, ctu_qp_offsets=dqp_roi, family_id=fam, gop_len=4, bframes=0)
                res_hi = codec.evaluate_real_x265(clip, qp=32, ctu_qp_offsets=dqp_hi, family_id=fam, gop_len=4, bframes=0)
                self.assertEqual(tuple(res_roi["video_recon"].shape), tuple(clip.shape))
                self.assertEqual(res_roi["pix_fmt"], "yuv420p")
                self.assertGreater(float(res_roi["total_bpp"]), 0.0)
                # Coarsening background (level 0) must use strictly lower bitrate than level 4 everywhere
                self.assertLess(float(res_roi["total_bpp"]), float(res_hi["total_bpp"]))

    def test_synthetic_disjoint_multidomain_train_smoke(self):
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            train_ds, val_ds, doms = build_multidomain_disjoint_train_val(
                dataset_roots={},
                img_hw=(128, 128),
                clip_len=2,
                clips_per_epoch=4,
                seed=2026,
                allow_synthetic_smoke=True,
            )
            self.assertEqual(doms, ["synthetic"])
            model, best_ckpt, meta = train_disjoint_multidomain_how2compress(
                train_ds=train_ds,
                val_ds=val_ds,
                out_dir=td_p,
                device=torch.device("cpu"),
                epochs=2,
                lr=1e-3,
                rate_weight=0.05,
                resize_factor=16,
                img_hw=(128, 128),
                crfs=(32, 37),
                dqp_train_mode="orig_qp_spacing",
                teacher_roi_source="gt",
                use_pretrained_fpn=False,
                backbone_override=_DummyMobileViTV2Backbone(out_channels=64),
                resume=False,
                seed=2026,
            )
            self.assertTrue(best_ckpt.is_file())
            self.assertTrue((td_p / "checkpoints" / "how2compress_disjoint_latest.pt").is_file())
            self.assertFalse(meta["use_yolov8s_in_training"])
            self.assertEqual(len(meta["history"]), 2)
            self.assertIn("32", meta["pet_thresholds_by_crf"])
            self.assertIn("37", meta["pet_thresholds_by_crf"])
            tau_in, tau_out = meta["pet_thresholds_by_crf"]["32"]
            self.assertGreater(tau_in, tau_out)
            # Confirm saved checkpoint loads strictly
            ck = torch.load(best_ckpt, map_location="cpu", weights_only=True)
            model.load_state_dict(ck["state_dict"], strict=True)

    def test_bdbr_schema_multiclass_bootstrap_anchor_parity_and_compare(self):
        # Build synthetic 4-clip multi-class RD stats across CRFS=[27,32,37,42] with 4 strictly distinct AP@50 points
        methods = ["anchor", "how2compress_v4_orig_qp"]
        per_m_q = {}
        gt_b = torch.tensor([[10.0, 10.0, 50.0, 50.0], [70.0, 20.0, 110.0, 60.0]], dtype=torch.float32)
        gt_c = torch.tensor([1, 3], dtype=torch.long)
        ig_b = torch.zeros((0, 4), dtype=torch.float32)
        fp_box = torch.tensor([[0.0, 80.0, 20.0, 100.0]], dtype=torch.float32)

        for m_name in methods:
            rate_mult = 1.0 if m_name == "anchor" else 0.85
            for qi, q in enumerate(CRFS):
                bpp = (0.20 / (1.8 ** qi)) * rate_mult
                n_clips = 4
                tot_pix = 2 * 128 * 128
                # Distinct monotonically decreasing AP@50 across CRFs by adding higher-scored FPs / dropping TPs:
                # qi=0: 2/2 TP, 0 FP -> AP50 = 100.0%
                # qi=1: 2/2 TP + 1 high-score FP on class 1 -> class 1 prec drops to 0.5 -> mAP50 ~ 75%
                # qi=2: drop class 3 TP + keep class 1 TP -> mAP50 = 50.0%
                # qi=3: drop class 3 TP + 1 high-score FP on class 1 -> mAP50 = 25.0%
                if qi == 0:
                    pb = gt_b.clone()
                    ps = torch.tensor([0.95, 0.90], dtype=torch.float32)
                    pc = torch.tensor([1, 3], dtype=torch.long)
                elif qi == 1:
                    pb = torch.cat([fp_box, gt_b], dim=0)
                    ps = torch.tensor([0.99, 0.85, 0.80], dtype=torch.float32)
                    pc = torch.tensor([1, 1, 3], dtype=torch.long)
                elif qi == 2:
                    pb = gt_b[:1].clone()
                    ps = torch.tensor([0.80], dtype=torch.float32)
                    pc = torch.tensor([1], dtype=torch.long)
                else:
                    pb = torch.cat([fp_box, gt_b[:1]], dim=0)
                    ps = torch.tensor([0.99, 0.70], dtype=torch.float32)
                    pc = torch.tensor([1, 1], dtype=torch.long)

                slot = {
                    "tot_bits": [bpp * tot_pix * (0.95 + 0.03 * ci) for ci in range(n_clips)],
                    "tot_pix": [float(tot_pix)] * n_clips,
                    "p_bits": [bpp * 0.9 * (tot_pix / 2.0) * (0.95 + 0.03 * ci) for ci in range(n_clips)],
                    "p_pix": [float(tot_pix / 2.0)] * n_clips,
                    "fr_gt": [gt_b] * (n_clips * 2),
                    "fr_gc": [gt_c] * (n_clips * 2),
                    "fr_ig": [ig_b] * (n_clips * 2),
                    "fr_pb": [pb] * (n_clips * 2),
                    "fr_ps": [ps] * (n_clips * 2),
                    "fr_pc": [pc] * (n_clips * 2),
                    "yo_pb": [pb] * (n_clips * 2),
                    "yo_ps": [ps] * (n_clips * 2),
                    "yo_pc": [pc] * (n_clips * 2),
                    "seq_dets": {
                        "seq0": [
                            (
                                fi,
                                gt_b.numpy(),
                                np.array([1, 2], dtype=np.int64),
                                gt_c.numpy(),
                                ig_b.numpy(),
                                pb.numpy(),
                                ps.numpy(),
                                pc.numpy(),
                            )
                            for fi in range(n_clips * 2)
                        ]
                    },
                    "clip_records": [
                        {
                            "frame_ids": [f"seq0/{ci * 2 + 1:06d}", f"seq0/{ci * 2 + 2:06d}"],
                            "height": 128,
                            "width": 128,
                            "packet_sizes": [
                                int(bpp * tot_pix * (0.95 + 0.03 * ci) / 16),
                                int(bpp * tot_pix * (0.95 + 0.03 * ci) / 16),
                            ],
                            "frame_types": ["I", "P"],
                            "raw_detections": {
                                "gt_boxes": [gt_b.tolist(), gt_b.tolist()],
                                "gt_classes": [gt_c.tolist(), gt_c.tolist()],
                                "ignore_boxes": [ig_b.tolist(), ig_b.tolist()],
                                "pred_boxes": [pb.tolist(), pb.tolist()],
                                "pred_scores": [ps.tolist(), ps.tolist()],
                                "pred_classes": [pc.tolist(), pc.tolist()],
                                "yolo_pred_boxes": [pb.tolist(), pb.tolist()],
                                "yolo_pred_scores": [ps.tolist(), ps.tolist()],
                                "yolo_pred_classes": [pc.tolist(), pc.tolist()],
                            },
                        }
                        for ci in range(n_clips)
                    ],
                }
                per_m_q[(m_name, q)] = slot

        rep = summarize_dataset_eval(
            dataset_name="kitti_val",
            codec_name="x265_ldp",
            allowed_coco=[1, 3],
            method_names=methods,
            per_m_q_stats=per_m_q,
            crfs=CRFS,
            num_clips=4,
            bootstrap_resamples=100,
            run_mot=True,
        )
        self.assertEqual(rep["schema_version"], SCHEMA_VERSION)
        h2c = rep["methods"]["how2compress_v4_orig_qp"]
        # 15% lower rate at identical accuracy -> ~ -15.0% BD-BR!
        self.assertIsNotNone(h2c["bdbr_frcnn_ap50"])
        self.assertAlmostEqual(float(h2c["bdbr_frcnn_ap50"]), -15.0, delta=0.5)
        self.assertAlmostEqual(float(h2c["bdbr_yolov8s_ap50"]), -15.0, delta=0.5)
        self.assertIn("bdbr_frcnn_ap50_ci95", h2c)
        self.assertEqual(len(h2c["bdbr_frcnn_ap50_ci95"]), 2)
        self.assertIn("hota_pct", h2c["per_qp"]["27"])

        # Anchor parity verification against real repo v4 report
        ref_mot17 = ROOT / "outputs_v4_multidomain" / "eval_reports" / "eval_mot17_x265_ldp.json"
        if ref_mot17.is_file():
            ref_obj = json.loads(ref_mot17.read_text(encoding="utf-8"))
            parity = check_anchor_parity(ref_obj, ref_mot17)
            self.assertTrue(parity["checked"])
            self.assertTrue(parity["passed"])
            self.assertEqual(parity["max_total_bpp_diff"], 0.0)
            self.assertEqual(parity["max_frcnn_ap50_diff_pp"], 0.0)

        # Compare mode report generation with both Original & Disjoint clearly labeled
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            (td_p / "original").mkdir(parents=True)
            (td_p / "disjoint_multidomain").mkdir(parents=True)
            fake_orig = {
                "schema_version": SCHEMA_VERSION,
                "mode": "original",
                "leak_free": False,
                "diagnostic_bridge_multidomain_x265_ldp": {
                    "mot17": {
                        "methods": {
                            "how2compress_orig_bridge_orig_qp": {
                                "bdbr_frcnn_ap50": -12.41,
                                "bdbr_yolov8s_ap50": -7.01,
                                "bdbr_hota": 9.83,
                            }
                        }
                    }
                },
            }
            fake_disj = {
                "schema_version": SCHEMA_VERSION,
                "mode": "disjoint_multidomain",
                "leak_free": True,
                "evaluations": {
                    "x265_ldp": {
                        "mot17": {
                            "methods": {
                                "how2compress_v4_orig_qp": {
                                    "bdbr_frcnn_ap50": -8.5,
                                    "bdbr_frcnn_ap50_ci95": [-12.1, -4.9],
                                    "bdbr_yolov8s_ap50": -7.2,
                                    "bdbr_hota": -5.1,
                                }
                            }
                        }
                    }
                },
            }
            (td_p / "original" / "how2compress_original_v4_report.json").write_text(
                json.dumps(fake_orig), encoding="utf-8"
            )
            (td_p / "disjoint_multidomain" / "how2compress_disjoint_multidomain_v4_report.json").write_text(
                json.dumps(fake_disj), encoding="utf-8"
            )
            parser = build_arg_parser()
            c_args = parser.parse_args(
                [
                    "--mode",
                    "compare",
                    "--output_dir",
                    str(td_p),
                    "--ref_eval_reports_dir",
                    str(ROOT / "outputs_v4_multidomain" / "eval_reports"),
                ]
            )
            summary = generate_v4_comparison_report(c_args)
            self.assertEqual(summary["schema_version"], SCHEMA_VERSION)
            self.assertEqual(len(summary["upstream_audit_gaps"]), len(UPSTREAM_AUDIT_GAPS))
            md_text = (td_p / "HOW2COMPRESS_V4_MULTIDOMAIN_REPORT.md").read_text(encoding="utf-8")
            tex_text = (td_p / "table_how2compress_v4_multidomain.tex").read_text(encoding="utf-8")
            self.assertIn("NON-DISJOINT", md_text)
            self.assertIn("Leak-Free", md_text)
            self.assertIn("How2Compress-v4 (Disjoint OrigQP)", md_text)
            self.assertIn(r"\begin{table*}", tex_text)
            self.assertIn("wu2025how2compress", tex_text)

    def test_recursive_kaggle_dataset_discovery_legacy_and_nested_layouts(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # Legacy layout: /kaggle/input/mot17challenge/...
            (root / "mot17challenge" / "MOT17" / "train" / "MOT17-11-FRCNN" / "img1").mkdir(parents=True)
            (root / "mot17challenge" / "MOT17" / "train" / "MOT17-11-FRCNN" / "gt").mkdir(parents=True)
            (root / "mot17challenge" / "MOT17" / "train" / "MOT17-11-FRCNN" / "gt" / "gt.txt").write_text("", encoding="utf-8")

            # Newer Kaggle layout: /kaggle/input/datasets/<owner>/<slug>/...
            (root / "datasets" / "ismailelbouknify" / "mot-20" / "MOT20" / "train" / "MOT20-01" / "img1").mkdir(parents=True)
            (root / "datasets" / "ismailelbouknify" / "mot-20" / "MOT20" / "train" / "MOT20-01" / "gt").mkdir(parents=True)
            (root / "datasets" / "ismailelbouknify" / "mot-20" / "MOT20" / "train" / "MOT20-01" / "gt" / "gt.txt").write_text("", encoding="utf-8")

            (root / "datasets" / "leducnhuan" / "kitti-tracking" / "training" / "image_02").mkdir(parents=True)
            (root / "datasets" / "leducnhuan" / "kitti-tracking" / "training" / "label_02").mkdir(parents=True)

            (root / "visdrone2019-vid" / "VisDrone2019-VID-train" / "sequences").mkdir(parents=True)
            (root / "visdrone2019-vid" / "VisDrone2019-VID-train" / "annotations").mkdir(parents=True)
            (root / "visdrone2019-vid" / "VisDrone2019-VID-val" / "sequences").mkdir(parents=True)
            (root / "visdrone2019-vid" / "VisDrone2019-VID-val" / "annotations").mkdir(parents=True)

            (root / "davis2017" / "DAVIS" / "JPEGImages" / "480p").mkdir(parents=True)
            (root / "davis2017" / "DAVIS" / "Annotations" / "480p").mkdir(parents=True)

            found = discover_kaggle_datasets(root)
            for k in ("mot17", "mot20", "kitti", "visdrone", "davis"):
                self.assertIn(k, found, f"Failed to discover {k}: {found}")

    def test_probe_app_enc_cuda_em_fallback(self):
        with tempfile.TemporaryDirectory() as td:
            res = probe_app_enc_cuda_em(Path(td), device_id=0)
            self.assertFalse(res["available"])
            self.assertEqual(res["backend"], "libx264_constqp_addroi_fallback")

    def test_kaggle_web_notebook_valid_standalone_and_bit_exact_payload(self):
        nb_path = ROOT / "notebooks" / "kaggle_how2compress_v4" / "how2compress_v4_kaggle.ipynb"
        script_path = ROOT / "scripts" / "eval_how2compress_v4.py"
        self.assertTrue(nb_path.is_file(), f"Missing Kaggle notebook: {nb_path}")

        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        self.assertEqual(nb.get("nbformat"), 4)
        self.assertGreaterEqual(len(nb.get("cells", [])), 8)
        for cell in nb["cells"]:
            self.assertIn(cell.get("cell_type"), ("markdown", "code"))
            self.assertIsInstance(cell.get("source"), list)

        full_src = "\n".join("".join(c.get("source", [])) for c in nb["cells"])
        # Verify exact Kaggle slugs from Phase 1 spec are documented
        for slug in (
            VERIFIED_KAGGLE_SLUGS["mot17"],
            VERIFIED_KAGGLE_SLUGS["mot20"],
            VERIFIED_KAGGLE_SLUGS["kitti"],
            VERIFIED_KAGGLE_SLUGS["visdrone"],
        ):
            self.assertIn(slug, full_src)

        # Verify standalone bootstrap clones tscope-v4, patches Py3.11 f-strings, & embeds bit-exact script
        self.assertIn("https://github.com/wagur1/tscope-v4.git", full_src)
        self.assertIn("vcm_video_datasets.py", full_src)
        sha_m = re.search(r'EMBEDDED_EVAL_HOW2COMPRESS_V4_SHA256\s*=\s*"([0-9a-f]{64})"', full_src)
        self.assertIsNotNone(sha_m, "Missing embedded SHA-256 constant in Kaggle notebook")
        expected_sha = sha_m.group(1)

        b64_block_m = re.search(
            r"EMBEDDED_EVAL_HOW2COMPRESS_V4_GZ_B64\s*=\s*\((.*?)\)", full_src, flags=re.DOTALL
        )
        self.assertIsNotNone(b64_block_m, "Missing embedded gzip+base64 script payload in Kaggle notebook")
        b64_str = "".join(re.findall(r'"([A-Za-z0-9+/=]+)"', b64_block_m.group(1)))
        decoded_bytes = gzip.decompress(base64.b64decode(b64_str))
        disk_bytes = script_path.read_bytes()
        self.assertEqual(hashlib.sha256(decoded_bytes).hexdigest(), expected_sha)
        self.assertEqual(
            decoded_bytes.replace(b"\r\n", b"\n"),
            disk_bytes.replace(b"\r\n", b"\n"),
            "Notebook embedded script drifted from scripts/eval_how2compress_v4.py",
        )

        # Verify every CLI flag passed to eval_how2compress_v4.py is valid
        parser = build_arg_parser()
        valid_flags = set()
        for act in parser._actions:
            valid_flags.update(act.option_strings)

        for cell in nb["cells"]:
            if cell.get("cell_type") != "code":
                continue
            src = "".join(cell.get("source", []))
            if "eval_how2compress_v4.py" not in src or "EMBEDDED_EVAL_HOW2COMPRESS_V4" in src:
                continue
            for m in re.finditer(r'"(--[a-zA-Z0-9_]+)"', src):
                flag = m.group(1)
                self.assertIn(flag, valid_flags, f"Notebook passes unknown CLI flag: {flag}")


if __name__ == "__main__":
    unittest.main()
