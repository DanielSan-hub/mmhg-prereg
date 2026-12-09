#!/usr/bin/env python
"""The steps of ./pozzi.sh on SYNTHETIC data with the FAKE S²-Corr (CPU). Plumbing only: numbers mean nothing.

The fake base gets one planted "register neuron" (MLP of visual block 1, hidden unit 0) that writes a large vector
into the few tokens where it fires: they become high-norm tokens. So the calibration must find that neuron, and the
correction must remove most of the sinks; the random control must not.

Also checked: the download step with --no-download (all files there / one missing), --tau-factor refused outside a
dry run, the rule registered before V and a changed rule refused, calibration on P only, the code check on the first
image, resume (rows already measured are skipped; a line cut by an interruption is recomputed), the report, the guard
on Cityscapes val and on Cityscape-Adverse val, a version stored at another resolution, nothing written in runs/.

  python tests/run_pozzi_fake.py --out /tmp/mmhg_pozzi_fake
"""
import argparse
import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np
import torch
import yaml
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts")); sys.path.insert(0, str(ROOT / "tests"))

import pozzi  # noqa: E402
import run  # noqa: E402
from mmhg import manifest as M  # noqa: E402
from mmhg import s2corr_bridge as B  # noqa: E402
from mmhg import sinks as S  # noqa: E402
from mmhg.guard import TargetAccessError  # noqa: E402
from mmhg.manifest import CS7_NAMES as NAMES7, CS19_NAMES as NAMES19  # noqa: E402
from fake_s2corr import FakeSW  # noqa: E402
from run_prereg_fake import make_val  # noqa: E402
from smoke_synthetic import make_dataset  # noqa: E402


def plant_sink(model):
    """Hidden unit 0 of block 1's MLP fires on few tokens and adds a large vector to them."""
    blk = model.sem_seg_head.predictor.clip_model.visual.blocks[1]
    fc1, fc2 = blk.mlp[0], blk.mlp[2]
    g = torch.Generator().manual_seed(5)
    d = fc1.in_features
    with torch.no_grad():
        u = torch.randn(d, generator=g)
        fc1.weight[0] = 8.0 * u / u.norm()             # fires on about 5% of the tokens of these synthetic images
        fc1.bias[0] = -9.0
        v = torch.randn(d, generator=g)
        fc2.weight[:, 0] = 120.0 * v / v.norm()
    return model


def fake_build_model(repo_root, config, weights, opts=(), device="cpu"):
    torch.manual_seed(0)
    model = FakeSW(NAMES7, NAMES7)
    if weights:
        model.load_state_dict(torch.load(weights, map_location="cpu"))
    return model.to(device).eval(), None


def make_adverse(adv: Path, cs: Path, ids):
    """Five versions of each V image; «snow» stored at half resolution (the step must resize it back)."""
    rng = np.random.default_rng(3)
    for iid in ids:
        city, stem = iid.split("/")
        im = np.asarray(Image.open(B.image_path(str(cs), iid)).convert("RGB")).astype(np.float32)
        H, W = im.shape[:2]
        vers = {"original": im, "night": im * 0.25, "foggy": 0.45 * im + 0.55 * 210,
                "snow": 0.7 * im + 70, "rainy": im + rng.normal(0, 25, im.shape)}
        for v, x in vers.items():
            p = adv / pozzi.rel_path(iid, v)
            p.parent.mkdir(parents=True, exist_ok=True)
            img = Image.fromarray(np.clip(x, 0, 255).astype(np.uint8))
            if v == "snow":
                img = img.resize((W // 2, H // 2), Image.BILINEAR)
            img.save(p)
    vdir = adv / "val" / "night" / "frankfurt"                     # must stay unreadable
    vdir.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.zeros((8, 8, 3), np.uint8)).save(vdir / "frankfurt_000000_000019_leftImg8bit.png")


def step(mod, name, cfg_path, *extra):
    sys.argv = [f"{mod.__name__}.py", name, "--config", str(cfg_path), *extra]
    print(f"\n===== {mod.__name__} {name} {' '.join(extra)}", flush=True)
    try:
        mod.main()
        return "ok"
    except SystemExit as e:
        if e.code in (None, 0):
            return "ok"
        print(f"[{name}] exit: {e}", flush=True)
        return f"exit: {e}"
    except Exception as e:  # noqa: BLE001
        import traceback
        traceback.print_exc()
        return f"raised: {type(e).__name__}: {e}"


def nrows(p: Path) -> int:
    return sum(1 for line in p.read_text().splitlines() if line.strip())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/tmp/mmhg_pozzi_fake")
    a = ap.parse_args()
    out = Path(a.out)
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    cs = out / "data" / "cityscapes"
    make_dataset(cs, n_cities=8, per_city=12, H=128, W=256)
    make_val(cs)
    B.build_model = fake_build_model
    repo = out / "fake_repo" / "datasets"; repo.mkdir(parents=True)
    (repo / "cityscapes_seen_7.json").write_text(json.dumps(NAMES7))
    (repo / "cityscapes_19.json").write_text(json.dumps(NAMES19))
    eva = out / "eva.pt"; eva.write_bytes(b"fake")
    base = out / "base_T" / "model_final.pth"; base.parent.mkdir()
    torch.manual_seed(0)
    torch.save(plant_sink(FakeSW(NAMES7, NAMES7)).state_dict(), base)
    os.environ["MMHG_HOME"] = str(out)
    cfg = yaml.safe_load(open(ROOT / "configs" / "prereg.yaml"))
    cfg["paths"].update({"s2corr_repo": str(out / "fake_repo"), "cityscapes_root": str(cs),
                         "cs7_labels": str(out / "cs7_labels"), "out": str(out / "runs" / "prereg_v1"),
                         "manifest": str(out / "manifests" / "cs7_v1.json"),
                         "verification": str(out / "manifests" / "verification_cs_val.json"),
                         "target_roots": [str(out / "targets")]})
    cfg["base"].update({"weights": str(base), "eva_weights": str(eva), "device": "cpu"})
    cfg["manifest"]["n_probes"] = 16
    cfg["verification"]["expected_images"] = 12
    cfg_path = out / "fake.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg))
    (out / "targets").mkdir()
    res = {"manifest": step(run, "manifest", cfg_path)}
    m = M.load_manifest(str(out / "manifests" / "cs7_v1.json"))
    V = list(m["splits"]["V"])
    adv = out / "data" / "cityscape_adverse"
    make_adverse(adv, cs, V)
    od = out / "runs" / "pozzi_v1"
    old_run = out / "runs" / "prereg_v1" / "e1_clean.json"           # a result of the preregistration: untouched
    old_run.parent.mkdir(parents=True, exist_ok=True)
    old_run.write_text('{"decision": "STOP"}')

    def snapshot():
        return sorted((str(p), p.stat().st_mtime_ns, p.stat().st_size) for p in (out / "runs" / "prereg_v1").rglob("*"))
    runs_before = snapshot()

    # ---- scarica
    res["scarica_all_there"] = step(pozzi, "scarica", cfg_path, "--no-download")
    res["download_record"] = json.loads((adv / "download_v.json").read_text())["n_files"] == 5 * len(V)
    victim = adv / pozzi.rel_path(V[0], "night")
    saved = victim.read_bytes(); victim.unlink()
    res["scarica_missing_refused"] = step(pozzi, "scarica", cfg_path, "--no-download").startswith("exit")
    res["misura_missing_refused"] = step(pozzi, "misura", cfg_path).startswith("exit")
    res["no_rule_before_images"] = not (od / "rule.json").exists()
    victim.write_bytes(saved)
    # ---- the threshold belongs to the rule: no override outside a dry run
    res["tau_refused"] = step(pozzi, "misura", cfg_path, "--tau-factor", "2").startswith("exit")
    # ---- dry run: few images, own folder
    res["dry_misura"] = step(pozzi, "misura", cfg_path, "--dry-run")
    res["dry_report"] = step(pozzi, "report", cfg_path, "--dry-run")
    res["dry_in_own_folder"] = (od / "dryrun" / "report.md").exists() and not (od / "rows.jsonl").exists()
    # ---- full run
    res["misura"] = step(pozzi, "misura", cfg_path)
    rule = json.loads((od / "rule.json").read_text())
    res["rule_is_code_rule"] = rule["rule"] == S.RULE
    calib = json.loads((od / "calib.json").read_text())["calib"]
    res["calib_lstar"] = calib["lstar"]
    res["calib_emerge"] = calib["emerge"]
    res["neurons_up_to_emergence"] = all(int(b) <= calib["emerge"] for b in calib["neurons"])
    res["calib_neurons"] = calib["neurons"]
    res["planted_neuron_found"] = 0 in calib["neurons"].get("1", [])
    res["control_same_blocks"] = (sorted(calib["control"]) == sorted(calib["neurons"])
                                  and all(len(calib["control"][b]) == len(calib["neurons"][b]) for b in calib["neurons"])
                                  and not any(set(calib["control"][b]) & set(calib["neurons"][b]) for b in calib["neurons"]))
    rp = od / "rows.jsonl"
    want = 5 * len(V)
    res["rows_complete"] = nrows(rp) == want
    res["misura_resume"] = step(pozzi, "misura", cfg_path)
    res["resume_adds_nothing"] = nrows(rp) == want
    lines = rp.read_text().splitlines()
    rp.write_text("\n".join(lines[:-1] + [lines[-1][: len(lines[-1]) // 2]]) + "\n")      # interrupted while writing
    res["misura_after_cut"] = step(pozzi, "misura", cfg_path)
    res["cut_line_recomputed"] = nrows(rp) == want and all(json.loads(x) for x in rp.read_text().splitlines())
    # ---- report
    res["report"] = step(pozzi, "report", cfg_path)
    rep = json.loads((od / "report.json").read_text())
    r = rep["results"]
    res["decision_FAKE"] = r["decision"]
    res["sizes"] = rep["meta"]["sizes"]
    res["snow_resized_recorded"] = rep["meta"]["sizes"]["snow"] == "128x64"
    res["sink_removed_by_fix"] = {c: round(d["sink_removed"], 3) for c, d in r["conditions"].items()}
    res["fix_removes_sinks"] = r["conditions"]["original"]["sink_removed"] > 0.5
    rows = [json.loads(x) for x in rp.read_text().splitlines()]
    sf_rand = np.mean([x["arms"]["rand"]["sink_frac"] for x in rows])
    sf_base = np.mean([x["arms"]["base"]["sink_frac"] for x in rows])
    res["control_keeps_sinks"] = bool(sf_rand > 0.5 * sf_base)
    res["has_colocation"] = all("err_in" in x["arms"]["base"] for x in rows)
    res["report_has_outcome"] = "ESITO:" in (od / "report.md").read_text()
    # ---- before any V measurement the rule may still change (the old one is kept aside), after it may not
    tmp = out / "rule_change"; tmp.mkdir()
    (tmp / "rule.json").write_text(json.dumps({"rule": {"x": 1}, "sha": "000000000000"}))
    try:
        pozzi._register_rule(tmp, S.RULE)
        res["rule_change_before_data_ok"] = (json.loads((tmp / "rule.json").read_text())["rule"] == S.RULE
                                             and len(list(tmp.glob("rule_superseded_*.json"))) == 1)
    except SystemExit as e:
        res["rule_change_before_data_ok"] = f"exit: {e}"
    # ---- a changed rule is refused once V rows exist
    rj = json.loads((od / "rule.json").read_text())
    rj2 = dict(rj, sha="000000000000")
    (od / "rule.json").write_text(json.dumps(rj2))
    res["changed_rule_refused"] = step(pozzi, "misura", cfg_path).startswith("exit")
    (od / "rule.json").write_text(json.dumps(rj))
    # ---- guards
    gcfg = run.load_cfg(str(cfg_path), argparse.Namespace(dry_run=False, weights=None))
    for name, path in (("guard_blocks_adverse_val", next((adv / "val").rglob("*.png"))),
                       ("guard_blocks_cityscapes_val", next((cs / "leftImg8bit" / "val").rglob("*.png")))):
        try:
            with pozzi.guard_of(gcfg, adv):
                Image.open(path)
            res[name] = False
        except TargetAccessError:
            res[name] = True
    res["prereg_runs_untouched"] = runs_before == snapshot() and len(runs_before) == 1
    print("\n" + json.dumps(res, indent=1, default=str))
    must = [k for k, v in res.items() if isinstance(v, bool)]
    bad = [k for k in must if res[k] is not True]
    bad += [k for k, v in res.items() if isinstance(v, str) and v.startswith(("exit", "raised"))
            and not k.endswith(("refused",))]
    if bad:
        sys.exit(f"FAKE POZZI FAILED: {bad}")
    print("FAKE POZZI OK (synthetic data, fake model — not a scientific result)")


if __name__ == "__main__":
    main()
