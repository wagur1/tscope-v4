"""
Comprehensive unit & smoke tests for the faithful PreprocessingICM (Lu et al., IEEE TCSVT Dec. 2024)
baseline and its standalone Kaggle CLI kernel package.
"""
from __future__ import annotations

import ast
import hashlib
import importlib.util
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from models.frozen_detector_fpn import FrozenFPNDetectorTeacher
from models.preprocessing_icm import (
    PreprocessingICM,
    PreprocessingICMLoss,
    Preprocessor,
    ScalingNet,
    Scaling_Net,
    UNet,
    UPSTREAM_LOSS_LAMBDA_LIST,
    UPSTREAM_QP_LIST,
    load_preprocessing_icm_checkpoint,
    qp_to_loss_lambda,
    qp_to_scaling_lambda,
    qp_to_severity,
    severity_to_qp,
)
from scripts.experiment_protocol import CRFS, SCHEMA_VERSION
from scripts.run_preprocessing_icm_v4 import (
    _is_valid_kitti_mots_dir,
    _is_valid_kitti_mots_rle_txt,
    benchmark_preprocessing_icm_complexity,
    check_anchor_parity,
    discover_datasets_under_root,
    evaluate_preprocessing_icm_suite,
    parse_args,
    resolve_all_dataset_roots,
    train_preprocessing_icm,
    write_summary_reports,
)
from video_codecs.hybrid_x265_ste import DifferentiableVideoProxy, HybridX265STE


class PreprocessingICMV4Tests(unittest.TestCase):
    def test_upstream_architecture_and_param_count(self) -> None:
        self.assertIs(Scaling_Net, ScalingNet)
        model = PreprocessingICM()
        self.assertIsInstance(model.pre_processor, Preprocessor)
        self.assertIsInstance(model.pre_processor.UNet, UNet)

        # Verify all 8 upstream QAL ScalingNet modules exist with exact upstream widths
        qal_modules = {
            name: mod
            for name, mod in model.named_modules()
            if isinstance(mod, ScalingNet)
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

        # Exact upstream parameter count (~9.42M core UNet + 39.3K QAL + 24 upper 1x1 = 9.46M)
        pinfo = model.count_parameters()
        self.assertEqual(pinfo["unet_core"], 9_422_211)
        self.assertEqual(pinfo["upper_1x1_branch"], 24)
        self.assertEqual(pinfo["qal_scaling_nets"], 39_302)
        self.assertEqual(pinfo["total"], 9_461_537)
        self.assertAlmostEqual(pinfo["params_millions"], 9.4615, places=4)

    def test_qal_multi_crf_conditioning_forward_backward_and_spatial_independence(self) -> None:
        # Check continuous RD lambda(q) matches Lu et al.'s discrete upstream schedule
        self.assertEqual(len(UPSTREAM_QP_LIST), len(UPSTREAM_LOSS_LAMBDA_LIST))
        for q_exact, lam_exact in ((25, 16.0), (28, 8.0), (31, 4.0), (34, 2.0), (37, 1.0), (40, 0.5), (44, 0.25)):
            self.assertAlmostEqual(float(qp_to_loss_lambda(q_exact).item()), lam_exact, places=4)
            self.assertAlmostEqual(float(qp_to_scaling_lambda(q_exact).item()), lam_exact / 8.0, places=5)

        crf_lams = [float(qp_to_loss_lambda(c).item()) for c in CRFS]
        self.assertEqual(crf_lams, sorted(crf_lams, reverse=True))
        self.assertAlmostEqual(float(severity_to_qp(qp_to_severity(torch.tensor(32.0))).item()), 32.0, places=5)

        torch.manual_seed(42)
        model = PreprocessingICM(init_identity=True)
        x = torch.rand(2, 2, 3, 64, 96)

        # Forward & backward across batched CRFs (27 and 42)
        qp_batch = torch.tensor([27.0, 42.0])
        out = model(x, qp=qp_batch)
        self.assertIsNone(out["ctu_qp_offsets"])
        self.assertEqual(tuple(out["i_edit"].shape), (2, 2, 3, 64, 96))
        self.assertTrue(bool(torch.isfinite(out["i_edit"]).all()))
        self.assertGreaterEqual(float(out["i_edit"].min().item()), 0.0)
        self.assertLessEqual(float(out["i_edit"].max().item()), 1.0)
        # Identity-preserving initialization starts close to input
        self.assertLess(float((out["i_edit"] - x).abs().mean().item()), 0.12)

        # Verify gradients flow through ALL 8 QAL ScalingNets, 1x1 branch, and UNet
        loss = (out["i_edit"] - 0.5).pow(2).mean()
        loss.backward()
        qal_params = [(n, p) for n, p in model.named_parameters() if "Scaling_Net" in n]
        self.assertEqual(len(qal_params), 32)
        for name, param in qal_params:
            self.assertIsNotNone(param.grad, msg=f"Missing grad on {name}")
            self.assertTrue(bool(torch.isfinite(param.grad).all()), msg=f"Non-finite grad on {name}")
            self.assertGreater(float(param.grad.abs().sum().item()), 0.0, msg=f"Zero grad on {name}")

        # Verify multi-CRF QAL produces genuinely distinct outputs at CRF 27 vs 42
        model.eval()
        with torch.no_grad():
            x1 = torch.rand(1, 2, 3, 64, 96)
            o27 = model(x1, qp=27)["i_edit"]
            o32 = model(x1, qp=32)["i_edit"]
            o37 = model(x1, qp=37)["i_edit"]
            o42 = model(x1, qp=42)["i_edit"]
            self.assertGreater(float((o27 - o42).abs().max().item()), 1e-4)
            self.assertGreater(float((o27 - o32).abs().max().item()), 1e-5)
            self.assertGreater(float((o32 - o37).abs().max().item()), 1e-5)

            # Verify strict spatial-only frame independence (changing frame 1 does NOT alter frame 0)
            x1_mod = x1.clone()
            x1_mod[:, 1] = 1.0 - x1_mod[:, 1]
            o_orig = model(x1, severity=torch.tensor([0.4]))["i_edit"]
            o_mod = model(x1_mod, severity=torch.tensor([0.4]))["i_edit"]
            self.assertTrue(torch.allclose(o_orig[:, 0], o_mod[:, 0], atol=1e-6))

            # Verify non-divisible-by-16 resolution pad/crop round-trip
            x_odd = torch.rand(1, 2, 3, 70, 100)
            o_odd = model(x_odd, qp=32)["i_edit"]
            self.assertEqual(tuple(o_odd.shape), (1, 2, 3, 70, 100))

    def test_gmacs_analytical_matches_flop_counter(self) -> None:
        from torch.utils.flop_counter import FlopCounterMode

        model = PreprocessingICM().eval()
        x = torch.rand(1, 1, 3, 128, 192)
        with torch.no_grad(), FlopCounterMode(display=False) as fc:
            _ = model(x, qp=32)
        fc_gmacs = float(fc.get_total_flops()) / 2e9
        ana_1 = model.estimate_gmacs(height=128, width=192, clip_len=1)
        ana_32 = model.estimate_gmacs(height=128, width=192, clip_len=32)

        rel_err = abs(ana_1["gmacs_per_frame"] - fc_gmacs) / max(1e-6, fc_gmacs)
        self.assertLess(rel_err, 0.01)
        self.assertAlmostEqual(ana_32["gmacs_per_frame"], ana_1["gmacs_per_frame"], places=4)
        self.assertAlmostEqual(ana_32["total_gmacs"], ana_1["gmacs_per_frame"] * 32.0, places=2)
        self.assertEqual(ana_32["bypass_inter_steps"], 0)
        self.assertEqual(ana_32["full_unet_steps"], 32)

    def test_training_step_proxy_ste_and_checkpoint_resume(self) -> None:
        torch.manual_seed(7)
        model = PreprocessingICM()
        proxy = DifferentiableVideoProxy()
        teacher = FrozenFPNDetectorTeacher(pretrained=False, use_yolov8s=False)
        criterion = PreprocessingICMLoss()
        opt = torch.optim.AdamW(model.parameters(), lr=2e-4)

        x = torch.rand(2, 2, 3, 64, 96)
        m_det = torch.zeros(2, 2, 1, 64, 96)
        m_det[:, :, :, 16:48, 24:72] = 1.0
        sev = torch.tensor([0.2, 0.8])
        fam = torch.tensor([0, 1], dtype=torch.long)

        losses_seq = []
        for _ in range(2):
            opt.zero_grad()
            out = model(x, fam, sev)
            cod = proxy(out["i_edit"], sev, None, family_id=fam)
            b, t, c, h, w = x.shape
            with torch.no_grad():
                tf = teacher.extract_fpn_features(x.view(b * t, c, h, w))
            sf = teacher.extract_fpn_features(cod["video_recon"].view(b * t, c, h, w))
            ls = criterion(
                i_orig=x,
                i_edit=out["i_edit"],
                i_recon=cod["video_recon"],
                rate_proxy_bpp=cod["rate_proxy_bpp"],
                loss_lambda=out["loss_lambda"],
                m_det=m_det,
                teacher_fpn_feats=tf,
                student_fpn_feats=sf,
            )
            ls["loss_total"].backward()
            opt.step()
            losses_seq.append(float(ls["loss_total"].item()))

        self.assertTrue(all(np.isfinite(v) for v in losses_seq))
        self.assertLess(losses_seq[1], losses_seq[0])

        # Real-codec HybridX265STE test if ffmpeg & ffprobe are present
        if shutil.which("ffmpeg") and shutil.which("ffprobe"):
            codec_ste = HybridX265STE(use_real_x265_in_forward=True, preset="ultrafast", single_thread_ste=True)
            out_s = model(x[:1], fam[:1], sev[:1])
            ste_res = codec_ste(out_s["i_edit"], sev[:1], None, family_id=fam[:1])
            self.assertEqual(tuple(ste_res["video_recon"].shape), (1, 2, 3, 64, 96))
            self.assertGreater(float(ste_res["rate_proxy_bpp"].item()), 0.0)
            ste_res["video_recon"].mean().backward()

        # End-to-end synthetic trainer + checkpoint save/reload + resume epoch 1 -> epoch 2
        with tempfile.TemporaryDirectory() as td:
            out_d = Path(td) / "preproc_run"
            args_ep1 = parse_args([
                "--mode", "train",
                "--out_dir", str(out_d),
                "--epochs", "1",
                "--clips_per_epoch", "6",
                "--ste_start_epoch", "2",
                "--batch_size", "2",
                "--val_batch_size", "2",
                "--val_every", "1",
                "--img_h", "64",
                "--img_w", "96",
                "--clip_len", "2",
                "--no_pretrained_fpn",
                "--disable_amp",
                "--disable_bf16",
                "--num_workers", "0",
                "--log_every", "2",
                "--allow_synthetic_smoke",
            ])
            empty_roots = {k: "" for k in ("mot17", "mot20", "kitti", "kitti_mots", "visdrone", "davis", "ua_detrac")}
            res1 = train_preprocessing_icm(args_ep1, empty_roots)
            self.assertTrue((out_d / "latest.pt").is_file())
            self.assertTrue((out_d / "best_ema.pt").is_file())
            self.assertTrue((out_d / "train_metrics.json").is_file())
            self.assertEqual(len(res1["history"]), 1)

            raw_ckpt = torch.load(out_d / "best_ema.pt", map_location="cpu", weights_only=False)
            self.assertFalse(raw_ckpt["use_yolov8s_in_training"])
            reloaded, meta = load_preprocessing_icm_checkpoint(out_d / "best_ema.pt", torch.device("cpu"))
            self.assertEqual(meta["arch"], "preprocessing_icm_qal")
            self.assertEqual(meta["params"]["total"], 9_461_537)
            with torch.no_grad():
                r_out = reloaded(x[:1], qp=32)
                self.assertEqual(tuple(r_out["i_edit"].shape), (1, 2, 3, 64, 96))

            # Resume cleanly to epoch 2
            args_ep2 = parse_args([
                "--mode", "train",
                "--out_dir", str(out_d),
                "--epochs", "2",
                "--clips_per_epoch", "6",
                "--ste_start_epoch", "3",
                "--batch_size", "2",
                "--val_batch_size", "2",
                "--val_every", "1",
                "--img_h", "64",
                "--img_w", "96",
                "--clip_len", "2",
                "--no_pretrained_fpn",
                "--disable_amp",
                "--disable_bf16",
                "--num_workers", "0",
                "--resume",
                "--allow_synthetic_smoke",
            ])
            res2 = train_preprocessing_icm(args_ep2, empty_roots)
            self.assertEqual(len(res2["history"]), 2)
            self.assertEqual([h["epoch"] for h in res2["history"]], [1, 2])

    def test_eval_schema_complexity_parity_and_reports(self) -> None:
        model = PreprocessingICM().eval()
        comp = benchmark_preprocessing_icm_complexity(
            model,
            device=torch.device("cpu"),
            gop_len=2,
            resolutions=["384p"],
            timed_reps=1,
        )
        self.assertEqual(comp["schema_version"], SCHEMA_VERSION)
        self.assertEqual(comp["params"]["total"], 9_461_537)
        self.assertIn("384p", comp["resolutions"])
        self.assertGreater(comp["resolutions"]["384p"]["gmacs_per_frame"], 49.0)
        self.assertGreater(comp["resolutions"]["384p"]["fps"], 0.0)

        # Anchor parity verification against published eval_mot17_x265_ldp.json
        ref_dir = ROOT_DIR / "outputs_v4_multidomain" / "eval_reports"
        ref_mot17 = ref_dir / "eval_mot17_x265_ldp.json"
        self.assertTrue(ref_mot17.is_file())
        ref_payload = json.loads(ref_mot17.read_text(encoding="utf-8"))
        exact_mock = {
            "schema_version": SCHEMA_VERSION,
            "dataset": "mot17",
            "codec": "x265_ldp",
            "num_clips": ref_payload["num_clips"],
            "methods": {
                "anchor": ref_payload["methods"]["anchor"],
                "preprocessing_icm": {
                    "per_qp": ref_payload["methods"]["anchor"]["per_qp"],
                    "bdbr_frcnn_ap50": -12.34,
                    "bdbr_frcnn_ap50_ci95": [-14.2, -10.5],
                    "bdbr_yolov8s_ap50": -11.10,
                    "bdbr_yolov8s_ap50_ci95": [-13.0, -9.2],
                    "bdbr_hota": -9.85,
                },
            },
        }
        parity_ok = check_anchor_parity("mot17", "x265_ldp", exact_mock, ref_dir)
        self.assertTrue(parity_ok["checked"])
        self.assertTrue(parity_ok["parity_ok"])
        self.assertEqual(parity_ok["max_abs_bpp_diff"], 0.0)

        # Drifted anchor must fail parity
        drifted = json.loads(json.dumps(exact_mock))
        drifted["methods"]["anchor"]["per_qp"]["27"]["total_bpp"] += 0.05
        parity_bad = check_anchor_parity("mot17", "x265_ldp", drifted, ref_dir)
        self.assertFalse(parity_bad["parity_ok"])

        with tempfile.TemporaryDirectory() as td:
            out_d = Path(td)
            # Pre-populate cached eval JSON to test --resume + graceful skip on unmounted datasets
            (out_d / "eval_mot17_x265_ldp.json").write_text(json.dumps(exact_mock, indent=2), encoding="utf-8")
            args_eval = parse_args([
                "--mode", "eval",
                "--out_dir", str(out_d),
                "--datasets", "mot17", "ua_detrac",
                "--codecs", "x265_ldp",
                "--gop_len", "2",
                "--resume",
                "--fast_complexity",
                "--allow_untrained_eval",
                "--no_pretrained_fpn",
                "--no_yolov8s",
            ])
            empty_roots = {k: "" for k in ("mot17", "mot20", "kitti", "kitti_mots", "visdrone", "davis", "ua_detrac")}
            master = evaluate_preprocessing_icm_suite(args_eval, empty_roots)
            self.assertEqual(master["schema_version"], SCHEMA_VERSION)
            self.assertEqual(master["benchmarks"]["mot17_x265_ldp"]["methods"]["preprocessing_icm"]["bdbr_frcnn_ap50"], -12.34)
            self.assertEqual(master["benchmarks"]["ua_detrac_x265_ldp"]["status"], "skipped")
            self.assertTrue(master["anchor_parity"]["mot17_x265_ldp"]["parity_ok"])
            self.assertTrue((out_d / "preprocessing_icm_v4_summary.json").is_file())
            self.assertTrue((out_d / "PREPROCESSING_ICM_V4_REPORT.md").is_file())
            self.assertTrue((out_d / "table_preprocessing_icm_v4.tex").is_file())

            md_txt = (out_d / "PREPROCESSING_ICM_V4_REPORT.md").read_text(encoding="utf-8")
            tex_txt = (out_d / "table_preprocessing_icm_v4.tex").read_text(encoding="utf-8")
            self.assertIn("-12.34%", md_txt)
            self.assertIn(r"-12.34\%", tex_txt)

    def test_kaggle_dataset_discovery_both_layouts(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            k_in = Path(td) / "kaggle_input"
            # Legacy `/kaggle/input/<slug>` layout for MOT17 & KITTI
            m17 = k_in / "mot17challenge" / "MOT17" / "train" / "MOT17-02-FRCNN"
            (m17 / "img1").mkdir(parents=True)
            (m17 / "gt").mkdir(parents=True)
            (m17 / "gt" / "gt.txt").write_text("1,1,10,10,20,40,1,1,1.0\n", encoding="utf-8")

            kitti = k_in / "kitti-tracking" / "kitti_tracking" / "training"
            (kitti / "image_02" / "0000").mkdir(parents=True)
            (kitti / "label_02").mkdir(parents=True)

            # Newer `/kaggle/input/datasets/<owner>/<slug>` layout for MOT20 & VisDrone
            m20 = k_in / "datasets" / "ismailelbouknify" / "mot-20" / "MOT20" / "train" / "MOT20-01"
            (m20 / "img1").mkdir(parents=True)
            (m20 / "gt").mkdir(parents=True)
            (m20 / "gt" / "gt.txt").write_text("1,1,10,10,20,40,1,1,1.0\n", encoding="utf-8")

            vd_base = k_in / "datasets" / "huseyincavus" / "visdrone2019-vid"
            for split_dir in ("VisDrone2019-VID-train", "VisDrone2019-VID-val"):
                (vd_base / split_dir / "sequences" / "uav00001").mkdir(parents=True)
                (vd_base / split_dir / "annotations").mkdir(parents=True)

            # DAVIS & UA-DETRAC
            davis = k_in / "davis2017" / "DAVIS"
            (davis / "JPEGImages" / "480p" / "bear").mkdir(parents=True)
            (davis / "Annotations" / "480p" / "bear").mkdir(parents=True)

            detrac = k_in / "ua-detrac"
            (detrac / "DETRAC-Test-Annotations-XML").mkdir(parents=True)
            (detrac / "Insight-MVT_Annotation_Test" / "MVI_20011").mkdir(parents=True)
            (detrac / "DETRAC-Test-Annotations-XML" / "MVI_20011.xml").write_text("<sequence/>", encoding="utf-8")

            found = discover_datasets_under_root([k_in])
            self.assertEqual(found["mot17"], m17.parent)
            self.assertEqual(found["mot20"], m20.parent)
            self.assertEqual(found["kitti"], kitti)
            self.assertEqual(found["visdrone"], vd_base)
            self.assertEqual(found["davis"], davis)
            self.assertEqual(found["ua_detrac"], detrac)

    def test_kitti_mots_discovery_rejects_calib_oxts_and_accepts_rle(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            k_in = Path(td) / "kaggle_input"
            kitti_root = k_in / "datasets" / "leducnhuan" / "kitti-tracking" / "kitti_tracking"

            # Training image_02 + label_02 + oxts
            (kitti_root / "training" / "image_02" / "0000").mkdir(parents=True)
            (kitti_root / "training" / "label_02").mkdir(parents=True)
            (kitti_root / "training" / "label_02" / "0000.txt").write_text(
                "0 0 Car 0 0 -1.5 100.0 150.0 200.0 250.0 1.5 1.6 4.0 1.0 1.5 10.0 0.1\n",
                encoding="utf-8",
            )
            (kitti_root / "training" / "label_02" / "0002.txt").write_text(
                "0 1 Pedestrian 0 0 -0.2 50.0 120.0 90.0 220.0 1.7 0.6 0.8 0.5 1.4 8.0 0.0\n",
                encoding="utf-8",
            )
            (kitti_root / "training" / "oxts").mkdir(parents=True)
            for seq in ("0000.txt", "0002.txt"):
                (kitti_root / "training" / "oxts" / seq).write_text(
                    "49.011212804408 8.4228850417969 112.83492279053 0.022447 1e-05 -1.221909\n",
                    encoding="utf-8",
                )

            # Testing calib files matching real Kaggle leducnhuan/kitti-tracking failure
            calib_dir = kitti_root / "testing" / "calib"
            calib_dir.mkdir(parents=True)
            for seq in ("0000.txt", "0002.txt"):
                (calib_dir / seq).write_text(
                    "P0: 7.215377e+02 0.000000e+00 6.095593e+02 0.000000e+00 "
                    "0.000000e+00 7.215377e+02 1.728540e+02 0.000000e+00\n",
                    encoding="utf-8",
                )

            self.assertFalse(_is_valid_kitti_mots_rle_txt(calib_dir / "0000.txt"))
            self.assertFalse(_is_valid_kitti_mots_rle_txt(kitti_root / "training" / "oxts" / "0000.txt"))
            self.assertFalse(_is_valid_kitti_mots_rle_txt(kitti_root / "training" / "label_02" / "0000.txt"))
            self.assertFalse(_is_valid_kitti_mots_dir(calib_dir))

            # Must discover KITTI training root while strictly NOT misclassifying calib/oxts/label_02 as kitti_mots
            found = discover_datasets_under_root([k_in])
            self.assertEqual(found["kitti"], kitti_root / "training")
            self.assertNotIn("kitti_mots", found)

            # resolve_all_dataset_roots must clear an explicit invalid kitti_mots_root pointing at testing/calib
            args_bad = parse_args([
                "--mode", "train",
                "--out_dir", str(Path(td) / "out"),
                "--cache_dir", str(Path(td) / "cache"),
                "--auto_discover_datasets",
                "--search_roots", str(k_in),
                "--kitti_mots_root", str(calib_dir),
            ])
            resolved_bad = resolve_all_dataset_roots(args_bad)
            self.assertEqual(resolved_bad["kitti"], str(kitti_root / "training"))
            self.assertEqual(resolved_bad["kitti_mots"], "")

            # Genuine KITTI-MOTS RLE instances_txt/{0000.txt,0002.txt} MUST be recognized
            mots_dir = Path(td) / "cache" / "mots_gt" / "kitti_mots" / "instances_txt"
            mots_dir.mkdir(parents=True)
            (mots_dir / "0000.txt").write_text("0 1000 1 375 1242 Wc:100O100\n", encoding="utf-8")
            (mots_dir / "0002.txt").write_text("0 2001 2 375 1242 aB3c4d\n", encoding="utf-8")

            self.assertTrue(_is_valid_kitti_mots_rle_txt(mots_dir / "0000.txt"))
            self.assertTrue(_is_valid_kitti_mots_rle_txt(mots_dir / "0002.txt"))
            self.assertTrue(_is_valid_kitti_mots_dir(mots_dir))

            found_with_mots = discover_datasets_under_root([k_in, Path(td) / "cache"])
            self.assertEqual(found_with_mots["kitti"], kitti_root / "training")
            self.assertEqual(found_with_mots["kitti_mots"], mots_dir)

    def test_stage_grad_checkpoint_trains_with_non_grad_input(self) -> None:
        torch.manual_seed(11)
        model = PreprocessingICM(init_identity=True, use_grad_checkpoint=True)
        model.train()
        x = torch.rand(2, 2, 3, 64, 96)  # requires_grad is False (standard DataLoader input)
        self.assertFalse(x.requires_grad)
        out = model(x, qp=torch.tensor([27.0, 42.0]))
        loss = (out["i_edit"] - 0.5).pow(2).mean()
        loss.backward()
        for name, param in model.named_parameters():
            self.assertIsNotNone(param.grad, msg=f"Missing grad on {name} under grad_checkpoint")
            self.assertTrue(bool(torch.isfinite(param.grad).all()), msg=f"Non-finite grad on {name}")
            self.assertGreater(float(param.grad.abs().sum().item()), 0.0, msg=f"Zero grad on {name}")

    def test_kaggle_cli_metadata_and_standalone_kernel_bootstrap(self) -> None:
        kdir = ROOT_DIR / "kaggle_kernels" / "preprocessing_icm_v4"
        meta_path = kdir / "kernel-metadata.json"
        kernel_path = kdir / "preprocessing_icm_v4_kernel.py"
        self.assertTrue(meta_path.is_file())
        self.assertTrue(kernel_path.is_file())

        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        self.assertEqual(meta["id"], "baooo25r/t-scope-v4-preprocessing-icm")
        self.assertEqual(meta["code_file"], "preprocessing_icm_v4_kernel.py")
        self.assertEqual(meta["language"], "python")
        self.assertEqual(meta["kernel_type"], "script")
        self.assertIs(meta["is_private"], True)
        self.assertIs(meta["enable_gpu"], True)
        self.assertIs(meta["enable_tpu"], False)
        self.assertIs(meta["enable_internet"], True)
        self.assertEqual(
            meta["dataset_sources"],
            [
                "ahmedsamir1598/mot17challenge",
                "ismailelbouknify/mot-20",
                "leducnhuan/kitti-tracking",
                "huseyincavus/visdrone2019-vid",
            ],
        )
        self.assertEqual(meta["competition_sources"], [])
        self.assertEqual(meta["kernel_sources"], [])
        self.assertEqual(meta["model_sources"], [])

        # Syntax check kernel script
        src = kernel_path.read_text(encoding="utf-8")
        ast.parse(src)

        # Load kernel module and verify embedded payloads materialize with exact live SHA-256 parity
        spec = importlib.util.spec_from_file_location("preproc_icm_v4_kernel_test", str(kernel_path))
        self.assertIsNotNone(spec)
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)

        self.assertEqual(mod.REPO_CLONE_URL, "https://github.com/wagur1/tscope-v4.git")
        with tempfile.TemporaryDirectory() as td:
            mat_dir = Path(td)
            mod.materialize_embedded_files(mat_dir)
            for rel in ("models/preprocessing_icm.py", "scripts/run_preprocessing_icm_v4.py"):
                live_bytes = (ROOT_DIR / rel).read_bytes().replace(b"\r\n", b"\n")
                mat_bytes = (mat_dir / rel).read_bytes().replace(b"\r\n", b"\n")
                self.assertEqual(
                    hashlib.sha256(mat_bytes).hexdigest(),
                    hashlib.sha256(live_bytes).hexdigest(),
                    msg=f"Embedded {rel} in kernel script is out of sync with live repo file",
                )

            cmd = mod.build_runner_command(mat_dir, mat_dir / "out", mat_dir / "cache")
            self.assertIn("--enable_x265_ste", cmd)
            self.assertIn("--auto_discover_datasets", cmd)
            self.assertIn("--auto_download_davis", cmd)
            self.assertIn("--resume", cmd)

            # Verify idempotent Python 3.10/3.11 runtime clone patcher for vcm_video_datasets.py
            mock_ds = mat_dir / "vcm_datasets" / "vcm_video_datasets.py"
            mock_ds.parent.mkdir(parents=True, exist_ok=True)
            mock_ds.write_text('x = f"a/{_NON_DIGIT_RE.sub("", path.stem)}"\n', encoding="utf-8")
            self.assertTrue(mod.patch_cloned_repo_for_py311(mat_dir))
            patched_src = mock_ds.read_text(encoding="utf-8")
            ast.parse(patched_src)
            self.assertFalse(mod.patch_cloned_repo_for_py311(mat_dir))  # idempotent second call


if __name__ == "__main__":
    unittest.main()
