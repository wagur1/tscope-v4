"""
Comprehensive unit & synthetic-video smoke tests for the paper-exact
PreprocessingICM (Lu et al., IEEE TCSVT Dec. 2024; `XingtongGe/PreprocessingICM`)
implementation (`models/preprocessing_icm_paper.py` and `scripts/run_preprocessing_icm_paper.py`).
"""
from __future__ import annotations

import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from models.preprocessing_icm_paper import (
    Analysis_net,
    Analysis_prior_net_nips,
    BitEstimator,
    Context_prediction_net,
    Entropy_parameter_net,
    FrozenFasterRCNNTaskLoss,
    GDN,
    HybridNeuralProxySTE,
    ImageCompressor,
    MaskedConvolution2D,
    NeuralCodecProxyLoss,
    PreprocessingICMPaper,
    PreprocessingICMPaperLoss,
    Preprocessor,
    QuietRealCodec,
    Scaling_Net,
    Synthesis_net,
    Synthesis_prior_net_nips,
    UNet,
    UPSTREAM_LOSS_LAMBDA_LIST,
    UPSTREAM_QP_LIST,
    load_neural_proxy_checkpoint,
    load_preprocessing_icm_paper_checkpoint,
    qp_to_loss_lambda,
    qp_to_proxy_lambda,
    qp_to_scaling_lambda,
)
from scripts.experiment_protocol import CRFS, SCHEMA_VERSION
from scripts.run_preprocessing_icm_paper import (
    benchmark_preprocessing_icm_paper_complexity,
    evaluate_preprocessing_icm_paper_suite,
    parse_args,
    train_stage1_proxy,
    train_stage2_npp,
)
from scripts.run_preprocessing_icm_v4 import check_anchor_parity


class PreprocessingICMPaperTests(unittest.TestCase):
    def test_exact_preprocessor_and_qal_architecture(self) -> None:
        model = PreprocessingICMPaper(init_identity=True)
        self.assertIsInstance(model.pre_processor, Preprocessor)
        self.assertIsInstance(model.pre_processor.UNet, UNet)

        qal_modules = {
            name: mod
            for name, mod in model.named_modules()
            if isinstance(mod, Scaling_Net)
        }
        self.assertEqual(len(qal_modules), 8)
        expected_shapes = {
            "pre_processor.Scaling_Net1": (16, 3),
            "pre_processor.Scaling_Net2": (16, 3),
            "pre_processor.UNet.Scaling_Net1": (32, 32),
            "pre_processor.UNet.Scaling_Net2": (32, 64),
            "pre_processor.UNet.Scaling_Net3": (64, 128),
            "pre_processor.UNet.Scaling_Net4": (64, 256),
            "pre_processor.UNet.Scaling_Net5": (64, 128),
            "pre_processor.UNet.Scaling_Net6": (32, 64),
        }
        for name, (mid_u, hid_u) in expected_shapes.items():
            self.assertIn(name, qal_modules)
            self.assertEqual(qal_modules[name].middle_units, mid_u)
            self.assertEqual(qal_modules[name].hidden_units, hid_u)

        pinfo = model.count_parameters()
        self.assertEqual(pinfo["unet_core"], 9_422_211)
        self.assertEqual(pinfo["upper_1x1_branch"], 24)
        self.assertEqual(pinfo["qal_scaling_nets"], 39_302)
        self.assertEqual(pinfo["total"], 9_461_537)

        # Verify upstream discrete QP/lambda correspondence & proxy lambda schedule
        self.assertEqual(len(UPSTREAM_QP_LIST), len(UPSTREAM_LOSS_LAMBDA_LIST))
        for q_val, lam_val, p_lam in (
            (25, 16.0, 8192.0),
            (28, 8.0, 4096.0),
            (31, 4.0, 2048.0),
            (34, 2.0, 1024.0),
            (37, 1.0, 512.0),
            (40, 0.5, 256.0),
            (44, 0.25, 128.0),
        ):
            self.assertAlmostEqual(float(qp_to_loss_lambda(q_val).item()), lam_val, places=4)
            self.assertAlmostEqual(float(qp_to_scaling_lambda(q_val).item()), lam_val / 8.0, places=5)
            self.assertAlmostEqual(float(qp_to_proxy_lambda(q_val).item()), p_lam, places=2)

        # Verify multi-CRF QAL produces genuinely distinct outputs & frame-by-frame spatial independence
        model.eval()
        torch.manual_seed(42)
        x = torch.rand(1, 2, 3, 64, 96)
        with torch.no_grad():
            outs = {q: model(x, qp=q) for q in CRFS}
            for q in CRFS:
                self.assertIsNone(outs[q]["ctu_qp_offsets"])
                self.assertEqual(tuple(outs[q]["i_edit"].shape), (1, 2, 3, 64, 96))
            self.assertGreater(float((outs[27]["i_edit"] - outs[42]["i_edit"]).abs().max().item()), 1e-4)
            self.assertGreater(float((outs[27]["i_edit"] - outs[32]["i_edit"]).abs().max().item()), 1e-5)

            # Spatial-only: modifying frame 1 does NOT change frame 0
            x_mod = x.clone()
            x_mod[:, 1] = 1.0 - x_mod[:, 1]
            self.assertTrue(
                torch.allclose(model(x, qp=32)["i_edit"][:, 0], model(x_mod, qp=32)["i_edit"][:, 0], atol=1e-6)
            )

            # Stage 2a fixed-QP mode (`use_qal=False`) ignores QP variation cleanly
            model.set_qal_enabled(False)
            self.assertTrue(
                torch.allclose(model(x, qp=27)["i_edit"], model(x, qp=42)["i_edit"], atol=1e-6)
            )
            model.set_qal_enabled(True)

    def test_exact_minnen_image_compressor_proxy_architecture_padding_and_stage1_step(self) -> None:
        # 1. Verify full paper-exact ImageCompressor(192, 192) structure & param count
        proxy_full = ImageCompressor(out_channel_N=192, out_channel_M=192, variable_qp=True)
        self.assertIsInstance(proxy_full.Encoder, Analysis_net)
        self.assertIsInstance(proxy_full.Decoder, Synthesis_net)
        self.assertIsInstance(proxy_full.priorEncoder, Analysis_prior_net_nips)
        self.assertIsInstance(proxy_full.priorDecoder, Synthesis_prior_net_nips)
        self.assertIsInstance(proxy_full.context_prediction, Context_prediction_net)
        self.assertIsInstance(proxy_full.context_prediction.conv1, MaskedConvolution2D)
        self.assertIsInstance(proxy_full.entropy_parameters, Entropy_parameter_net)
        self.assertIsInstance(proxy_full.bitEstimator_z, BitEstimator)
        gdn_count = sum(1 for m in proxy_full.modules() if isinstance(m, GDN))
        self.assertEqual(gdn_count, 6)  # 3 GDN in Analysis_net + 3 IGDN in Synthesis_net

        # Verify Mask-'A' strict causality (center and future pixels are 0.0, past pixels are 1.0)
        mask = proxy_full.context_prediction.conv1.mask
        self.assertEqual(float(mask[0, 0, 2, 2].item()), 0.0)
        self.assertEqual(float(mask[0, 0, 2, 3:].sum().item()), 0.0)
        self.assertEqual(float(mask[0, 0, 3:, :].sum().item()), 0.0)
        self.assertEqual(float(mask[0, 0, 0, 0].item()), 1.0)
        self.assertEqual(float(mask[0, 0, 2, 1].item()), 1.0)

        # Verify Entropy_parameter_net exact 768 -> 640 -> 512 -> 384 widths
        self.assertEqual(proxy_full.entropy_parameters.conv1.in_channels, 768)
        self.assertEqual(proxy_full.entropy_parameters.conv1.out_channels, 640)
        self.assertEqual(proxy_full.entropy_parameters.conv2.out_channels, 512)
        self.assertEqual(proxy_full.entropy_parameters.conv3.out_channels, 384)
        self.assertGreater(proxy_full.count_parameters()["minnen_core"], 10_000_000)

        # 2. Verify arbitrary non-multiple-of-64 padding/cropping & variable-QP rate sensitivity (lightweight N=M=32)
        torch.manual_seed(13)
        proxy = ImageCompressor(out_channel_N=32, out_channel_M=32, variable_qp=True)
        x_odd = torch.rand(2, 3, 64, 96)  # 96 is NOT a multiple of 64!
        out_27 = proxy(x_odd, qp=torch.tensor([27.0, 27.0]), return_dict=True)
        out_42 = proxy(x_odd, qp=torch.tensor([42.0, 42.0]), return_dict=True)
        assert isinstance(out_27, dict) and isinstance(out_42, dict)
        self.assertEqual(tuple(out_27["clipped_recon_image"].shape), (2, 3, 64, 96))
        self.assertEqual(tuple(out_27["bpp"].shape), (2,))
        self.assertTrue(bool(torch.isfinite(out_27["bpp"]).all()))
        # Lower QP -> higher gain -> higher estimated bitrate at init
        self.assertGreater(float(out_27["bpp"].mean().item()), float(out_42["bpp"].mean().item()))

        # 3. Verify Stage 1 Eq. (2) training step decreases loss cleanly
        opt = torch.optim.Adam(proxy.parameters(), lr=1e-3)
        crit = NeuralCodecProxyLoss(base_lambda_q37=512.0, alpha_rate_cal=0.5)
        x_target = torch.clamp(x_odd + 0.02 * torch.randn_like(x_odd), 0.0, 1.0)
        qp_t = torch.tensor([34.0, 34.0])
        bpp_real_t = torch.tensor([0.25, 0.25])

        losses = []
        for _ in range(3):
            opt.zero_grad()
            po = proxy(x_odd, qp=qp_t, return_dict=True)
            assert isinstance(po, dict)
            ls = crit(
                y_raw_recon=po["raw_recon_image"],
                x_real_target=x_target,
                bpp_proxy=po["bpp"],
                bpp_real=bpp_real_t,
                qp=qp_t,
            )
            ls["loss_total"].backward()
            torch.nn.utils.clip_grad_norm_(proxy.parameters(), 5.0)
            opt.step()
            losses.append(float(ls["loss_total"].item()))
        self.assertTrue(all(np.isfinite(v) for v in losses))
        self.assertLess(losses[-1], losses[0])

    def test_stage2_hybrid_ste_exact_fasterrcnn_task_loss_and_alternating_proxy_adaptation(self) -> None:
        torch.manual_seed(21)
        model = PreprocessingICMPaper(out_channels=(8, 16, 32, 64, 128), init_identity=True)
        proxy = ImageCompressor(out_channel_N=32, out_channel_M=32, variable_qp=True)
        real_codec = QuietRealCodec(preset="ultrafast", single_thread_ste=True)
        hybrid_ste = HybridNeuralProxySTE(proxy=proxy, real_codec=real_codec, train_codec_mode="ldp")
        task_loss_fn = FrozenFasterRCNNTaskLoss(pretrained=False, use_grad_checkpoint=False, det_chunk_size=2)
        rd_crit = PreprocessingICMPaperLoss(w_rate=1.0, w_task=1.0, beta_pre=0.5)
        proxy_crit = NeuralCodecProxyLoss(base_lambda_q37=512.0, alpha_rate_cal=0.5)

        # Snapshot Faster R-CNN params and BN buffers to verify 100% immutability
        det_param_snap = {n: p.detach().clone() for n, p in task_loss_fn.detector.named_parameters()}
        det_bn_snap = {
            n: b.detach().clone()
            for n, b in task_loss_fn.detector.named_buffers()
            if "running_mean" in n or "running_var" in n
        }
        for p in task_loss_fn.detector.parameters():
            self.assertFalse(p.requires_grad)

        # Synthetic video clip [B=2, T=2, 3, 64, 96] with valid GT boxes on clip 0 and mixed empty frame on clip 1
        video = torch.rand(2, 2, 3, 64, 96)
        gt_boxes = torch.full((2, 2, 4, 4), -1.0)
        gt_classes = torch.full((2, 2, 4), -1, dtype=torch.long)
        gt_boxes[0, 0, 0] = torch.tensor([10.0, 12.0, 48.0, 52.0])
        gt_classes[0, 0, 0] = 1
        gt_boxes[0, 1, 0] = torch.tensor([14.0, 10.0, 52.0, 50.0])
        gt_classes[0, 1, 0] = 3
        gt_boxes[1, 0, 0] = torch.tensor([20.0, 15.0, 60.0, 55.0])
        gt_classes[1, 0, 0] = 1
        # Frame (1, 1) intentionally left empty (-1) to verify empty-target exclusion!

        has_ffmpeg = (shutil.which("ffmpeg") is not None) and (shutil.which("ffprobe") is not None)
        qp_b = torch.tensor([27.0, 42.0])
        fam_b = torch.tensor([0, 1], dtype=torch.long)

        # ---- Step A: NPP-only step (proxy frozen, real codec forward / neural proxy backward STE) ----
        npp_opt = torch.optim.Adam(model.parameters(), lr=1e-4, weight_decay=1e-4)
        proxy_opt = torch.optim.Adam(proxy.parameters(), lr=5e-5)

        npp_snap_before = {n: p.detach().clone() for n, p in model.named_parameters()}
        proxy_snap_before = {n: p.detach().clone() for n, p in proxy.named_parameters()}

        model.train()
        proxy.train()
        hybrid_ste.set_proxy_trainable(False)
        npp_opt.zero_grad()

        out_npp = model(video, qp=qp_b)
        ste_out = hybrid_ste(
            out_npp["i_edit"],
            qp=qp_b,
            family_id=fam_b,
            use_real_codec=has_ffmpeg,
            add_quant_noise=True,
        )
        if has_ffmpeg:
            # Verify exact straight-through forward identity: video_recon == video_real, rate_bpp == bpp_real
            self.assertTrue(torch.allclose(ste_out["video_recon"], ste_out["video_real"], atol=1e-6))
            self.assertTrue(torch.allclose(ste_out["rate_bpp"], ste_out["bpp_real"], atol=1e-6))
            self.assertGreater(float(ste_out["bpp_real"].min().item()), 0.0)

        task_out = task_loss_fn(
            video_recon=ste_out["video_recon"],
            video_orig=video,
            loss_lambda=out_npp["loss_lambda"],
            gt_boxes=gt_boxes,
            gt_classes=gt_classes,
            domain_names=["mot17", "kitti"],
        )
        self.assertEqual(float(task_out["num_valid_frames"].item()), 3.0)  # 4th frame was empty
        for k in ("loss_objectness", "loss_rpn_box_reg", "loss_classifier", "loss_box_reg"):
            self.assertTrue(bool(torch.isfinite(task_out[k]).item()), msg=f"Non-finite {k}")

        rd_out = rd_crit(
            i_orig=video,
            i_edit=out_npp["i_edit"],
            rate_bpp_ste=ste_out["rate_bpp"],
            task_loss_weighted=task_out["loss_task_weighted"],
        )
        rd_out["loss_total"].backward()

        # Verify gradients flow through neural proxy & Faster R-CNN back into ALL 8 QAL Scaling_Nets + 1x1 + UNet
        qal_params = [(n, p) for n, p in model.named_parameters() if "Scaling_Net" in n]
        self.assertEqual(len(qal_params), 32)
        for name, p in qal_params:
            self.assertIsNotNone(p.grad, msg=f"Missing grad on QAL {name}")
            self.assertTrue(bool(torch.isfinite(p.grad).all()), msg=f"Non-finite grad on QAL {name}")
            self.assertGreater(float(p.grad.abs().sum().item()), 0.0, msg=f"Zero grad on QAL {name}")
        self.assertGreater(float(model.pre_processor.conv1.weight.grad.abs().sum().item()), 0.0)

        npp_opt.step()

        # NPP params MUST change; Proxy params & Detector params & Detector BN stats MUST NOT change
        npp_delta = sum(float((p - npp_snap_before[n]).abs().sum().item()) for n, p in model.named_parameters())
        proxy_delta_after_npp = sum(float((p - proxy_snap_before[n]).abs().sum().item()) for n, p in proxy.named_parameters())
        self.assertGreater(npp_delta, 0.0)
        self.assertEqual(proxy_delta_after_npp, 0.0)
        for n, p in task_loss_fn.detector.named_parameters():
            self.assertTrue(torch.equal(p, det_param_snap[n]), msg=f"Detector param {n} drifted!")
        for n, b in task_loss_fn.detector.named_buffers():
            if n in det_bn_snap:
                self.assertTrue(torch.equal(b, det_bn_snap[n]), msg=f"Detector BN buffer {n} drifted!")

        # ---- Step B: Alternating Proxy Adaptation step (updates ONLY proxy params, NOT NPP params) ----
        npp_snap_mid = {n: p.detach().clone() for n, p in model.named_parameters()}
        hybrid_ste.set_proxy_trainable(True)
        proxy_opt.zero_grad()
        p_adapt = hybrid_ste(
            out_npp["i_edit"].detach(),
            qp=qp_b,
            family_id=fam_b,
            use_real_codec=False,
            add_quant_noise=True,
        )
        p_ls = proxy_crit(
            y_raw_recon=p_adapt["video_proxy_raw"],
            x_real_target=ste_out["video_real"].detach(),
            bpp_proxy=p_adapt["bpp_proxy"],
            bpp_real=ste_out["bpp_real"].detach() if has_ffmpeg else None,
            qp=qp_b,
        )
        p_ls["loss_total"].backward()
        proxy_opt.step()
        hybrid_ste.set_proxy_trainable(False)

        proxy_delta_after_adapt = sum(float((p - proxy_snap_before[n]).abs().sum().item()) for n, p in proxy.named_parameters())
        npp_delta_during_adapt = sum(float((p - npp_snap_mid[n]).abs().sum().item()) for n, p in model.named_parameters())
        self.assertGreater(proxy_delta_after_adapt, 0.0)
        self.assertEqual(npp_delta_during_adapt, 0.0)

        # Verify all-empty GT batch returns safe finite 0.0 task loss with zero crash
        empty_boxes = torch.full((1, 2, 4, 4), -1.0)
        empty_cls = torch.full((1, 2, 4), -1, dtype=torch.long)
        empty_out = task_loss_fn(
            video_recon=ste_out["video_recon"][:1],
            video_orig=video[:1],
            loss_lambda=out_npp["loss_lambda"][:1],
            gt_boxes=empty_boxes,
            gt_classes=empty_cls,
            domain_names=["mot17"],
        )
        self.assertEqual(float(empty_out["num_valid_frames"].item()), 0.0)
        self.assertEqual(float(empty_out["loss_task_weighted"].item()), 0.0)

    def test_end_to_end_synthetic_stage1_stage2_resume_and_eval_schema(self) -> None:
        empty_roots = {k: "" for k in ("mot17", "mot20", "kitti", "kitti_mots", "visdrone", "davis", "ua_detrac")}
        with tempfile.TemporaryDirectory() as td:
            out_d = Path(td) / "paper_run"

            # 1. Stage 1 proxy training (small N=M=32 for fast CPU smoke)
            args_s1 = parse_args([
                "--mode", "stage1",
                "--out_dir", str(out_d),
                "--proxy_n", "32",
                "--proxy_m", "32",
                "--stage1_epochs", "1",
                "--stage1_clips_per_epoch", "2",
                "--stage1_batch_size", "2",
                "--val_batch_size", "1",
                "--max_val_clips_per_domain", "1",
                "--val_every", "1",
                "--img_h", "64",
                "--img_w", "96",
                "--clip_len", "2",
                "--disable_amp",
                "--disable_bf16",
                "--num_workers", "0",
                "--log_every", "1",
                "--allow_synthetic_smoke",
            ])
            s1_res = train_stage1_proxy(args_s1, empty_roots)
            self.assertTrue((out_d / "proxy_stage1_best.pt").is_file())
            self.assertTrue((out_d / "stage1_metrics.json").is_file())
            loaded_proxy, p_meta = load_neural_proxy_checkpoint(s1_res["proxy_ckpt"], torch.device("cpu"))
            self.assertEqual(p_meta["out_channel_N"], 32)
            self.assertEqual(p_meta["out_channel_M"], 32)
            del loaded_proxy

            # 2. Stage 2a (fixed-QP, 1 ep) + Stage 2b (variable-QP QAL, 1 ep) + alternating proxy updates
            args_s2 = parse_args([
                "--mode", "stage2",
                "--out_dir", str(out_d),
                "--proxy_n", "32",
                "--proxy_m", "32",
                "--stage2a_epochs", "1",
                "--stage2b_epochs", "1",
                "--clips_per_epoch", "2",
                "--batch_size", "2",
                "--val_batch_size", "1",
                "--max_val_clips_per_domain", "1",
                "--val_every", "2",
                "--fast_val",
                "--proxy_update_every", "1",
                "--img_h", "64",
                "--img_w", "96",
                "--clip_len", "2",
                "--det_chunk_size", "2",
                "--no_pretrained_fpn",
                "--disable_amp",
                "--disable_bf16",
                "--num_workers", "0",
                "--log_every", "1",
                "--allow_synthetic_smoke",
            ])
            s2_res = train_stage2_npp(args_s2, empty_roots, proxy_ckpt_override=Path(s1_res["proxy_ckpt"]))
            self.assertTrue((out_d / "latest.pt").is_file())
            self.assertTrue((out_d / "best_ema.pt").is_file())
            self.assertTrue((out_d / "best_raw.pt").is_file())
            self.assertTrue((out_d / "proxy_latest.pt").is_file())
            self.assertTrue((out_d / "train_metrics.json").is_file())
            self.assertEqual([h["stage"] for h in s2_res["history"]], ["stage2a_fixed_qp", "stage2b_variable_qal"])
            self.assertGreater(int(s2_res["proxy_adapt_steps"]), 0)

            ckpt_raw = torch.load(out_d / "best_ema.pt", map_location="cpu", weights_only=False)
            self.assertFalse(ckpt_raw["use_yolov8s_in_training"])
            self.assertEqual(ckpt_raw["teacher"], "fasterrcnn_resnet50_fpn_v2_supervised_rpn_roi")
            reloaded, r_meta = load_preprocessing_icm_paper_checkpoint(out_d / "best_ema.pt", torch.device("cpu"))
            self.assertEqual(r_meta["params"]["total"], 9_461_537)
            del reloaded

            # 3. Resume Stage 2 to epoch 3 cleanly
            args_s2_res = parse_args([
                "--mode", "stage2",
                "--out_dir", str(out_d),
                "--proxy_n", "32",
                "--proxy_m", "32",
                "--stage2a_epochs", "1",
                "--stage2b_epochs", "2",
                "--clips_per_epoch", "2",
                "--batch_size", "2",
                "--val_batch_size", "1",
                "--max_val_clips_per_domain", "1",
                "--val_every", "3",
                "--fast_val",
                "--proxy_update_every", "1",
                "--img_h", "64",
                "--img_w", "96",
                "--clip_len", "2",
                "--det_chunk_size", "2",
                "--no_pretrained_fpn",
                "--disable_amp",
                "--disable_bf16",
                "--num_workers", "0",
                "--resume",
                "--allow_synthetic_smoke",
            ])
            s2_res2 = train_stage2_npp(args_s2_res, empty_roots)
            self.assertEqual([h["epoch"] for h in s2_res2["history"]], [1, 2, 3])

            # 4. Eval suite schema, complexity, anchor parity check & summary reports
            ref_dir = ROOT_DIR / "outputs_v4_multidomain" / "eval_reports"
            ref_mot17 = json.loads((ref_dir / "eval_mot17_x265_ldp.json").read_text(encoding="utf-8"))
            cached_eval = {
                "schema_version": SCHEMA_VERSION,
                "dataset": "mot17",
                "codec": "x265_ldp",
                "num_clips": ref_mot17["num_clips"],
                "methods": {
                    "anchor": ref_mot17["methods"]["anchor"],
                    "preprocessing_icm_paper": {
                        "per_qp": ref_mot17["methods"]["anchor"]["per_qp"],
                        "bdbr_frcnn_ap50": -18.50,
                        "bdbr_frcnn_ap50_ci95": [-20.1, -16.9],
                        "bdbr_yolov8s_ap50": -14.25,
                        "bdbr_yolov8s_ap50_ci95": [-16.0, -12.4],
                        "bdbr_hota": -12.10,
                    },
                },
            }
            (out_d / "eval_mot17_x265_ldp.json").write_text(json.dumps(cached_eval, indent=2), encoding="utf-8")

            parity = check_anchor_parity("mot17", "x265_ldp", cached_eval, ref_dir)
            self.assertTrue(parity["checked"] and parity["parity_ok"])

            args_eval = parse_args([
                "--mode", "eval",
                "--out_dir", str(out_d),
                "--datasets", "mot17", "ua_detrac",
                "--codecs", "x265_ldp",
                "--gop_len", "2",
                "--resume",
                "--fast_complexity",
                "--no_pretrained_fpn",
                "--no_yolov8s",
            ])
            master = evaluate_preprocessing_icm_paper_suite(
                args_eval,
                empty_roots,
                ckpt_path=out_d / "best_ema.pt",
                stage1_summary=s1_res,
                stage2_summary=s2_res2,
            )
            self.assertEqual(master["schema_version"], SCHEMA_VERSION)
            self.assertEqual(master["method"], "preprocessing_icm_paper")
            self.assertFalse(master["upstream_fidelity"]["training_use_yolov8s"])
            self.assertTrue(master["anchor_parity"]["mot17_x265_ldp"]["parity_ok"])
            self.assertEqual(master["benchmarks"]["ua_detrac_x265_ldp"]["status"], "skipped")
            self.assertGreater(master["complexity"]["resolutions"]["384p"]["gmacs_per_frame"], 49.0)
            self.assertTrue((out_d / "preprocessing_icm_paper_summary.json").is_file())
            self.assertTrue((out_d / "PREPROCESSING_ICM_PAPER_REPORT.md").is_file())
            self.assertTrue((out_d / "table_preprocessing_icm_paper.tex").is_file())
            self.assertIn("-18.50%", (out_d / "PREPROCESSING_ICM_PAPER_REPORT.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
