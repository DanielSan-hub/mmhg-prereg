#!/usr/bin/env python
"""Run every scripts/run.py step on SYNTHETIC data with a FAKE S2Corr (CPU).

Tests the orchestration (manifest freeze, labels, E0 logic, profile, adapter
training with DataLoader workers, signatures, resumable utilities, E1 report,
dry-run mode, and the optional steps: seed replica, mixtures, open-vocabulary
diagnostic) without Detectron2. Not a scientific result.

  python tests/run_pipeline_fake.py --out /tmp/mmhg_fake
"""
import argparse
import json
import shutil
import sys
from pathlib import Path

import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts")); sys.path.insert(0, str(ROOT / "tests"))

import run  # noqa: E402
from mmhg import s2corr_bridge as B  # noqa: E402
from fake_s2corr import FakeS2Corr  # noqa: E402
from smoke_synthetic import make_dataset  # noqa: E402

from mmhg.manifest import CS7_NAMES as NAMES7, CS19_NAMES as NAMES19  # noqa: E402  (official order of both json files)


# optional sections of v2's configs/pilot.yaml (extras and open-vocabulary diagnostic), verbatim
V2_OPTIONAL = {
    "extras": {"replicas": [{"id": "photo_s1", "family": "photometric", "seed": 1}],
               "mixtures": [{"id": "uniform", "weights": {"photo_s0": 0.25, "blur_s0": 0.25, "scale_s0": 0.25, "combo_s0": 0.25}},
                            {"id": "joint_half", "weights": {"joint_s0": 0.5}}]},
    "ov_diagnostic": {"vocabulary_json": "datasets/cityscapes_19.json", "split": "V", "variants": ["clean", "shift:mixed"],
                      "max_images": 120, "strengths": {"joint_s0": [0.25, 0.75]}},
}


def fake_build_model(repo_root, config, weights, opts=(), device="cpu"):
    torch.manual_seed(0)
    model = FakeS2Corr(NAMES7, NAMES7)
    if weights:
        model.load_state_dict(torch.load(weights, map_location="cpu"))
    return model.to(device).eval(), None


def step(name, cfg_path, *extra):
    sys.argv = ["run.py", name, "--config", str(cfg_path), *extra]
    print(f"\n===== {name} {' '.join(extra)}", flush=True)
    try:
        run.main()
        return "ok"
    except SystemExit as e:
        return f"exit: {e}"
    except Exception as e:  # noqa: BLE001
        import traceback
        traceback.print_exc()
        return f"raised: {type(e).__name__}: {e}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/tmp/mmhg_fake")
    a = ap.parse_args()
    out = Path(a.out)
    if out.exists():
        shutil.rmtree(out)
    cs = out / "SYNTHETIC_cityscapes"
    make_dataset(cs, n_cities=8, per_city=12)
    repo = out / "fake_repo" / "datasets"; repo.mkdir(parents=True)
    (repo / "cityscapes_seen_7.json").write_text(json.dumps(NAMES7))
    (repo / "cityscapes_19.json").write_text(json.dumps(NAMES19))
    eva = out / "eva.pt"; eva.write_bytes(b"fake")
    # a "trained base": just the fake model's initial state saved to disk
    base = out / "base_T" / "model_final.pth"; base.parent.mkdir()
    torch.save(fake_build_model("", "", "")[0].state_dict(), base)

    cfg = yaml.safe_load(open(ROOT / "configs" / "prereg.yaml"))
    # the v2 steps with the OPTIONAL sections of v2 (not approved for the preregistered runs: tested here only so
    # that their code keeps working); no Cityscapes val in this synthetic dataset
    cfg.update(V2_OPTIONAL)
    cfg["adapters"]["baselines"] = [{"id": "joint_s0", "family": "mix", "seed": 0}]
    cfg["paths"].pop("verification", None)
    cfg["base"].update({"train_local_out": str(out / "base_T_local"), "train_drive_out": str(out / "base_T")})
    cfg["paths"].update({"s2corr_repo": str(out / "fake_repo"), "cityscapes_root": str(cs),
                         "cs7_labels": str(out / "cs7_labels"), "out": str(out / "runs"),
                         "manifest": str(out / "manifest.json"), "target_roots": [str(out / "targets" / "ACDC")]})
    cfg["base"].update({"weights": str(base), "eva_weights": str(eva), "device": "cpu"})
    cfg["manifest"]["n_probes"] = 16
    cfg["adapters"]["steps"] = 12
    cfg["e1"]["bootstrap"] = 200
    cfg_path = out / "fake.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg))

    B.build_model = fake_build_model
    res = {}
    res["manifest"] = step("manifest", cfg_path)
    h1 = json.loads((out / "manifest.json").read_text())["manifest_hash"]
    res["manifest_second_call_keeps_hash"] = (step("manifest", cfg_path) == "ok"
                                              and json.loads((out / "manifest.json").read_text())["manifest_hash"] == h1)
    res["labels"] = step("labels", cfg_path)
    res["e0_scratch"] = step("e0", cfg_path, "--weights", "")
    optional = ("train_extras", "collect_extras", "e1_report", "collect_ov", "ov_report")
    for s in ("train_adapters", "build_signatures", "collect_utilities", "e1_report"):
        res[f"dry_{s}"] = step(s, cfg_path, "--dry-run")
    for s in optional:
        res[f"dry_optional_{s}"] = step(s, cfg_path, "--dry-run")
    res["e0"] = step("e0", cfg_path)
    res["profile"] = step("profile", cfg_path)
    for s in ("train_adapters", "build_signatures", "collect_utilities", "e1_report"):
        res[s] = step(s, cfg_path)
    res["train_adapters_reuse"] = step("train_adapters", cfg_path)
    res["collect_utilities_resume"] = step("collect_utilities", cfg_path)
    plain = json.loads((out / "runs" / "e1_clean.json").read_text())
    for s in optional:
        res[f"optional_{s}"] = step(s, cfg_path)
    res["train_extras_reuse"] = step("train_extras", cfg_path)
    res["collect_extras_resume"] = step("collect_extras", cfg_path)
    res["collect_ov_resume"] = step("collect_ov", cfg_path)
    # the optional steps must leave the plan's numbers untouched and add their own sections
    full = json.loads((out / "runs" / "e1_clean.json").read_text())
    same = ("margin_pts", "decision", "decision_plan_rule", "best_fixed_on_V", "per_candidate", "split_half")
    res["extras_leave_e1_unchanged"] = all(plain[k] == full[k] for k in same) and "extras" not in plain
    ex = full.get("extras", {})
    res["extras_reported"] = bool("photo_s1" in ex.get("replicas", {}) and {"uniform", "joint_half"} <= set(ex.get("mixtures", {})))
    res["noise_control_available"] = bool(full["split_half"]["available"])
    res["condition_level_reported"] = "condition_level" in json.loads((out / "runs" / "e1_shift_mixed.json").read_text())
    prof = json.loads((out / "runs" / "profile_estimate.json").read_text())
    res["profile_optional_estimates"] = bool(prof["est_gpu_hours_extras"] > 0 and prof["est_gpu_hours_ov"] > 0
                                             and abs(prof["est_total"] - prof["est_gpu_hours_adapters"] - prof["est_gpu_hours_utilities"]) < 1e-12)
    ov = json.loads((out / "runs" / "ov_report_clean.json").read_text())
    res["ov_candidates"] = ov["candidates"]
    res["ov_strength_series"] = [(x["strength"], x["candidate"]) for x in ov["strength_series"].get("joint_s0", [])]
    res["ov_report_complete"] = bool(len(res["ov_strength_series"]) == 5 and ov["novel_with_gt"] == ["pole", "traffic sign", "terrain"]
                                     and "probe_prediction_share" in ov and "text_similarity" in ov
                                     and len(ov["candidates"]) == 10)
    ovs = json.loads((out / "runs" / "ov_report_shift_mixed.json").read_text())
    mid = [x for x in ovs["strength_series"].get("joint_s0", []) if 0 < x["strength"] < 1]
    res["ov_shift_variant_reported"] = bool(ovs["candidates"] == ov["candidates"] and ovs["n_images"] == ov["n_images"]
                                            and len(mid) == 3 and all("hmean_vs_best_end_ci95" in x for x in mid)
                                            and (out / "runs" / "ov_report_shift_mixed.md").exists())
    idx = json.loads((out / "runs" / "adapters" / "index.json").read_text())
    res["replica_trained_and_base_intact"] = bool("photo_s1" in idx and idx["_noop_unchanged_after_extras"] is True
                                                  and idx["_noop_unchanged_after_training"] is True)
    e0 = json.loads((out / "runs" / "e0_report.json").read_text())
    res["e0_passed"] = e0["passed"]; res["e0_comparison"] = e0["comparison"]
    res["e0_checks"] = e0["checks"]
    try:
        res["dry_report_banner"] = (out / "runs" / "dryrun" / "e1_clean.md").read_text().splitlines()[0]
        res["e1_clean_decision_FAKE"] = json.loads((out / "runs" / "e1_clean.json").read_text())["decision"]
    except FileNotFoundError as e:
        res["reports"] = f"raised: {e}"
    print("\n" + json.dumps(res, indent=1, default=str))
    bad = [k for k, v in res.items() if isinstance(v, str) and v.startswith(("exit", "raised"))]
    bad += [k for k in ("manifest_second_call_keeps_hash", "extras_leave_e1_unchanged", "extras_reported", "noise_control_available",
                        "condition_level_reported", "profile_optional_estimates", "ov_report_complete",
                        "ov_shift_variant_reported",
                        "replica_trained_and_base_intact") if res[k] is not True]
    if bad or not res["e0_passed"]:
        sys.exit(f"FAKE PIPELINE FAILED: {bad}")
    print("FAKE PIPELINE OK (synthetic data, fake model — not a scientific result)")


if __name__ == "__main__":
    main()
