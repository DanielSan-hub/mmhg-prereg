#!/usr/bin/env python
"""Every step of the preregistration runs, in the order of ./mmhg.sh, on SYNTHETIC data with a FAKE S²-Corr (CPU).

What it checks: the plumbing of scripts/run.py (files, resumes, frozen choices, the margin-check gate,
the verification lock, the guard on Cityscapes val), not any number. The fake model below goes through an
`inference_sliding_window` decorated with @torch.no_grad() that opens torch.cuda.amp.autocast(), like the
official code, so the gradient path through `__wrapped__` is exercised too. The chain runs twice: with J
(signatures.compute_j: true) and without J (false), so both branches of the selector and of the final report
are exercised. Numbers mean nothing.

  python tests/run_prereg_fake.py --out /tmp/mmhg_prereg_fake
"""
import argparse
import json
import os
import shutil
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts")); sys.path.insert(0, str(ROOT / "tests"))

import run  # noqa: E402
from mmhg import s2corr_bridge as B  # noqa: E402
from mmhg.guard import TargetAccessError  # noqa: E402
from mmhg.manifest import CS7_NAMES as NAMES7, CS19_NAMES as NAMES19  # noqa: E402
from fake_s2corr import FakeS2Corr  # noqa: E402
from smoke_synthetic import make_dataset  # noqa: E402


class FakeSW(FakeS2Corr):
    """FakeS2Corr whose eval path is an @torch.no_grad() inference_sliding_window with autocast around the head."""
    sliding_window = True

    def forward(self, batched_inputs):
        if not self.training and self.sliding_window:
            return self.inference_sliding_window(batched_inputs)
        return super().forward(batched_inputs)

    @torch.no_grad()
    def inference_sliding_window(self, batched_inputs):
        x = torch.stack([b["image"].to(self.device) for b in batched_inputs])
        with torch.cuda.amp.autocast():
            out = self._logits(x)
        h = batched_inputs[0].get("height", x.shape[-2]); w = batched_inputs[0].get("width", x.shape[-1])
        return [{"sem_seg": F.interpolate(out.float(), size=(h, w), mode="bilinear", align_corners=False)[0].sigmoid()}]


def fake_build_model(repo_root, config, weights, opts=(), device="cpu"):
    torch.manual_seed(0)
    model = FakeSW(NAMES7, NAMES7)
    if weights:
        model.load_state_dict(torch.load(weights, map_location="cpu"))
    return model.to(device).eval(), None


def make_val(root: Path, per_city=4, H=128, W=256):
    """Cityscapes-val layout (frankfurt, lindau, munster) with the same synthetic generator."""
    tmp = root.parent / "_val_tmp"
    make_dataset(tmp, n_cities=3, per_city=per_city, H=H, W=W, seed=1)
    for i, city in enumerate(B.CS_VAL_CITIES):
        for kind, suffix in (("leftImg8bit", "_leftImg8bit.png"), ("gtFine", "_gtFine_labelTrainIds.png")):
            src = tmp / kind / "train" / f"synthcity{i}"
            dst = root / kind / "val" / city
            dst.mkdir(parents=True, exist_ok=True)
            for f in sorted(src.glob(f"*{suffix}")):
                shutil.copyfile(f, dst / f.name.replace(f"synthcity{i}_", f"{city}_"))
    shutil.rmtree(tmp)


def step(name, cfg_path, *extra):
    sys.argv = ["run.py", name, "--config", str(cfg_path), *extra]
    print(f"\n===== {name} {' '.join(extra)}", flush=True)
    try:
        run.main()
        return "ok"
    except SystemExit as e:
        print(f"[step {name}] exit: {e}", flush=True)
        return f"exit: {e}"
    except Exception as e:  # noqa: BLE001
        import traceback
        traceback.print_exc()
        return f"raised: {type(e).__name__}: {e}"


PILOT = ("pairs", "regions", "pilot_block", "pilot_measure", "pilot_report")
MARGIN = ("collect_utilities", "e1_report")
FULL = ("train_full", "signatures", "collect_full", "centroids", "selector_dev", "block_test", "freeze",
        "collect_verification", "final_report")


def chain(out: Path, cs: Path, compute_j: bool) -> dict:
    out.mkdir(parents=True)
    repo = out / "fake_repo" / "datasets"; repo.mkdir(parents=True)
    (repo / "cityscapes_seen_7.json").write_text(json.dumps(NAMES7))
    (repo / "cityscapes_19.json").write_text(json.dumps(NAMES19))
    eva = out / "eva.pt"; eva.write_bytes(b"fake")
    base = out / "base_T" / "model_final.pth"; base.parent.mkdir()
    torch.save(fake_build_model("", "", "")[0].state_dict(), base)
    os.environ["MMHG_HOME"] = str(out)
    cfg = yaml.safe_load(open(ROOT / "configs" / "prereg.yaml"))
    cfg["paths"].update({"s2corr_repo": str(out / "fake_repo"), "cityscapes_root": str(cs),
                         "cs7_labels": str(out / "cs7_labels"), "out": str(out / "runs"),
                         "manifest": str(out / "manifests" / "cs7_v1.json"),
                         "verification": str(out / "manifests" / "verification_cs_val.json"),
                         "target_roots": [str(out / "targets")]})
    cfg["base"].update({"weights": str(base), "eva_weights": str(eva), "device": "cpu"})
    cfg["manifest"]["n_probes"] = 16
    cfg["adapters"].update({"steps": 12, "lr": 1.0e-2})        # a visible correction in 12 steps (fake only)
    cfg["pilot"].update({"n_probes": 6, "fd_images": 2})
    cfg["signatures"]["compute_j"] = compute_j
    cfg["e1"]["bootstrap"] = 200
    cfg["final"]["bootstrap"] = 200
    cfg["selector"]["centroid_images"] = 8
    cfg["verification"]["expected_images"] = 12
    cfg_path = out / "fake.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg))
    (out / "targets").mkdir()
    rd = out / "runs"
    res = {}
    # ---- data
    res["manifest"] = step("manifest", cfg_path)
    v = json.loads((out / "manifests" / "verification_cs_val.json").read_text())
    res["verification_list"] = v["n"] == 12 and v["cities"] == sorted(B.CS_VAL_CITIES)
    res["labels"] = step("labels", cfg_path)
    res["no_val_labels_written"] = not any(c in str(p) for p in (out / "cs7_labels").rglob("*.png") for c in B.CS_VAL_CITIES)
    # ---- stage `prova`: E0, profile, then every step as a dry run (few images, into runs/dryrun)
    res["e0"] = step("e0", cfg_path)
    res["profile"] = step("profile", cfg_path)
    res["dry_train_adapters"] = step("train_adapters", cfg_path, "--dry-run")
    for s in PILOT + MARGIN + FULL:
        res[f"dry_{s}"] = step(s, cfg_path, "--dry-run")
    res["dry_leaves_no_trace"] = not any((rd / d).exists() for d in ("pilot", "regions", "signatures", "full", "verification"))
    try:
        res["dry_val_stays_closed"] = json.loads((rd / "dryrun" / "verification" / "collect_meta.json").read_text())["n_images"] == 4
    except FileNotFoundError:
        res["dry_val_stays_closed"] = "dry verification missing"
    # ---- stage `regioni`
    res["pairs"] = step("pairs", cfg_path)
    res["pairs_frozen"] = step("pairs", cfg_path) == "ok"
    res["regions"] = step("regions", cfg_path)
    res["previews"] = len(list((rd / "regions" / "preview").glob("*.jpg"))) > 0
    # ---- stage `pilota`
    res["train_combo"] = step("train_adapters", cfg_path, "--only", "combo_s0")
    res["pilot_block"] = step("pilot_block", cfg_path)
    res["pilot_measure"] = step("pilot_measure", cfg_path)
    res["pilot_measure_resume"] = step("pilot_measure", cfg_path)
    res["pilot_report"] = step("pilot_report", cfg_path)
    pdec = json.loads((rd / "pilot" / "decision.json").read_text())
    res["pilot_decision_FAKE"] = pdec["decision"]
    pr = json.loads((rd / "pilot" / "report.json").read_text())
    res["pilot_code_check"] = {k: pr["code_check"][k] for k in ("n_points", "max_rel_err", "passed")}
    res["pilot_code_check_passed"] = pr["code_check"]["passed"] is True
    # ---- stage `margine`
    res["full_refused_before_e1"] = step("train_full", cfg_path).startswith("exit")
    res["train_library"] = step("train_adapters", cfg_path)
    idx = json.loads((rd / "adapters" / "index.json").read_text())
    res["combo_reused"] = bool(idx["combo_s0"].get("reused"))
    for s in MARGIN:
        res[s] = step(s, cfg_path)
    res["noise_gate_recorded"] = json.loads((rd / "e1_rule.json").read_text())["noise_gate"] is True
    e1 = json.loads((rd / "e1_clean.json").read_text())
    res["e1_decision_FAKE"] = e1["decision"]
    res["e1_gate_used"] = e1.get("decision_rule") == "plan + noise control"
    # ---- stage `completo` (the fake margin check rarely says CONTINUE: the gate is overridden and recorded)
    gate = [] if e1["decision"] == "CONTINUE" else ["--ignore-e1"]
    if gate:
        res["full_refused_without_continue"] = step("signatures", cfg_path).startswith("exit")
    for s in FULL[:6]:
        res[s] = step(s, cfg_path, *gate)
    res["override_recorded"] = (rd / "e1_gate_overridden.json").exists() or not gate
    res["signatures_resume"] = step("signatures", cfg_path, *gate)
    sm = json.loads((rd / "signatures" / "readouts_meta.json").read_text())
    res["signatures_has_j"] = sm["has_j"] is compute_j
    cm = json.loads((rd / "full" / "collect_meta.json").read_text())
    res["margin_rows_reused"] = sorted(cm["reused_from_margin_check"]) == sorted(c["id"] for c in cfg["adapters"]["library"])
    res["collect_full_resume"] = step("collect_full", cfg_path, *gate)
    # ---- stage `verifica`
    try:
        with run.guard(dict(cfg, _dry=False)):
            open(next((cs / "leftImg8bit" / "val").rglob("*.png")), "rb")
        res["guard_blocks_val"] = False
    except TargetAccessError:
        res["guard_blocks_val"] = True
    res["verification_refused_before_freeze"] = step("collect_verification", cfg_path, *gate).startswith("exit")
    res["freeze"] = step("freeze", cfg_path, *gate)
    sel = rd / "selector" / "models.pkl"
    saved = sel.read_bytes()
    sel.write_bytes(saved + b"x")
    res["verification_refused_after_change"] = step("collect_verification", cfg_path, *gate).startswith("exit")
    sel.write_bytes(saved)
    res["collect_verification"] = step("collect_verification", cfg_path, *gate)
    lock = json.loads((rd / "verification_lock.json").read_text())
    res["opened_once_recorded"] = bool(lock.get("opened_at"))
    res["refreeze_refused_after_opening"] = step("freeze", cfg_path, "--force", *gate).startswith("exit")
    res["final_report"] = step("final_report", cfg_path, *gate)
    fr = json.loads((rd / "final" / "report.json").read_text())
    res["final_hypotheses_FAKE"] = {k: v["verdict"] for k, v in fr["hypotheses"].items()}
    res["final_has_contrasts"] = len(fr["contrasts"]) >= 4
    res["final_j_branch"] = (fr["hypotheses"]["derivata"]["verdict"] != "non messa alla prova") is compute_j
    res["status"] = step("status", cfg_path)
    return res


MUST = ("verification_list", "no_val_labels_written", "dry_leaves_no_trace", "dry_val_stays_closed", "pairs_frozen",
        "previews", "pilot_code_check_passed", "full_refused_before_e1", "combo_reused", "noise_gate_recorded",
        "e1_gate_used", "override_recorded", "signatures_has_j", "margin_rows_reused", "guard_blocks_val",
        "verification_refused_before_freeze", "verification_refused_after_change", "opened_once_recorded",
        "refreeze_refused_after_opening", "final_has_contrasts", "final_j_branch")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/tmp/mmhg_prereg_fake")
    ap.add_argument("--only", choices=["with_J", "without_J"], default=None)
    a = ap.parse_args()
    out = Path(a.out)
    if out.exists():
        shutil.rmtree(out)
    cs = out / "SYNTHETIC_cityscapes"
    make_dataset(cs, n_cities=8, per_city=12, H=128, W=256)
    make_val(cs)
    B.build_model = fake_build_model
    allres, bad = {}, []
    for name, cj in (("with_J", True), ("without_J", False)):
        if a.only and name != a.only:
            continue
        res = chain(out / name, cs, cj)
        allres[name] = res
        bad += [f"{name}:{k}" for k, v in res.items() if isinstance(v, str) and v.startswith(("exit", "raised"))]
        bad += [f"{name}:{k}" for k in MUST if res.get(k) is not True]
        if "full_refused_without_continue" in res and res["full_refused_without_continue"] is not True:
            bad.append(f"{name}:full_refused_without_continue")
    print("\n" + json.dumps(allres, indent=1, default=str))
    if bad:
        sys.exit(f"FAKE PREREG PIPELINE FAILED: {bad}")
    print("FAKE PREREG PIPELINE OK (synthetic data, fake model — not a scientific result)")


if __name__ == "__main__":
    main()
