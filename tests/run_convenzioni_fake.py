#!/usr/bin/env python
"""The python steps of ./convenzioni.sh end to end on SYNTHETIC data with the FAKE S²-Corr (CPU, about a minute).

What it checks: the plumbing of scripts/convenzioni.py, not any number. Training of the concept base goes through a
stand-in for train_base_T.main (no Detectron2 here) that calls the fake model's training forward, whose loss is
fake_s2corr's F.binary_cross_entropy_with_logits: the masked loss is installed there exactly as it is in the
official module. Checked: dry run into its own folders; the concept base written next to the official one, which is
never touched; the loss counters (called, some pixels left out); no retraining once written; training and
measurement inside the guard (Cityscapes val cannot be opened); the measurement resumes after a crash without
duplicates; the rule and the setup are written before the first image and a changed rule is refused after data;
the report and its pasteable block; nothing written into runs/prereg_v1. Numbers mean nothing.

  python tests/run_convenzioni_fake.py --out /tmp/mmhg_conv_fake
"""
import argparse
import contextlib
import hashlib
import io
import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts")); sys.path.insert(0, str(ROOT / "tests"))

import convenzioni as CONV  # noqa: E402
import run as R  # noqa: E402
from mmhg import conventions as CV  # noqa: E402
from mmhg import manifest as M  # noqa: E402
from mmhg import s2corr_bridge as B  # noqa: E402
from mmhg.config import load_yaml  # noqa: E402
from mmhg.guard import TargetAccessError  # noqa: E402
from mmhg.manifest import CS7_NAMES as NAMES7, CS19_NAMES as NAMES19  # noqa: E402
from run_prereg_fake import fake_build_model, make_val, step as run_step  # noqa: E402
from smoke_synthetic import make_dataset  # noqa: E402

PROBE = {}          # what the stand-ins saw: val blocked inside training / measurement


def _val_file(cs: Path) -> Path:
    return sorted((cs / "leftImg8bit" / "val").rglob("*.png"))[0]


def fake_train_main():
    """Stands in for train_base_T.main: same arguments, same output files, a few SGD steps of the fake model on T."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--config"); ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--dry-run-iters", type=int, default=30); ap.add_argument("--resume", action="store_true")
    a, _ = ap.parse_known_args(sys.argv[1:])
    cfgm = load_yaml(a.config)
    b = cfgm["base"]
    local = Path(b["train_local_out"]) / ("dryrun" if a.dry_run else "")
    final = None if a.dry_run else Path(b["train_drive_out"])
    try:
        open(_val_file(Path(cfgm["paths"]["cityscapes_root"])), "rb").close()
        PROBE["train_val_open"] = "opened"
    except TargetAccessError:
        PROBE["train_val_open"] = "blocked"
    m = M.load_manifest(cfgm["paths"]["manifest"])
    model = fake_build_model("", "", "")[0].train()
    opt = torch.optim.SGD([p for p in model.parameters() if p.requires_grad], lr=0.5)
    ids = m["splits"]["T"][:8]
    for it in range(2 if a.dry_run else 4):
        batch = []
        for iid in ids[2 * it: 2 * it + 2]:
            img, lab = B.load_pair(cfgm["paths"]["cityscapes_root"], cfgm["paths"]["cs7_labels"], iid)
            batch.append({"image": torch.from_numpy(np.ascontiguousarray(img.transpose(2, 0, 1))).float(),
                          "sem_seg": torch.from_numpy(lab.astype(np.int64))})
        loss = model(batch)["loss_sem_seg"]
        opt.zero_grad(); loss.backward(); opt.step()
    local.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), local / "model_final.pth")
    summ = {"iterations": 4, "final_eval_V": {"sem_seg": {"mIoU": 41.0}}}
    (local / "base_T_summary.json").write_text(json.dumps(summ))
    if final is not None:
        final.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(local / "model_final.pth", final / "model_final.pth")
        (final / "base_T_summary.json").write_text(json.dumps(summ))


def conv_step(name, cfg_path, *extra, capture=False):
    sys.argv = ["convenzioni.py", name, "--config", str(cfg_path), *extra]
    print(f"\n===== convenzioni {name} {' '.join(extra)}", flush=True)
    buf = io.StringIO()
    try:
        with (contextlib.redirect_stdout(buf) if capture else contextlib.nullcontext()):
            CONV.main()
        r = "ok"
    except SystemExit as e:
        r = f"exit: {e}"
    except Exception as e:  # noqa: BLE001
        import traceback
        traceback.print_exc()
        r = f"raised: {type(e).__name__}: {e}"
    if capture:
        sys.stdout.write(buf.getvalue())
        return r, buf.getvalue()
    print(f"[{name}] {r}", flush=True)
    return r


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _tree(d: Path):
    return sorted((str(p.relative_to(d)), p.stat().st_size) for p in d.rglob("*") if p.is_file()) if d.exists() else []


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/tmp/mmhg_conv_fake")
    a = ap.parse_args()
    out = Path(a.out)
    if out.exists():
        shutil.rmtree(out)
    cs = out / "SYNTHETIC_cityscapes"
    make_dataset(cs, n_cities=8, per_city=12, H=128, W=256)
    make_val(cs)
    B.build_model = fake_build_model
    CONV.LOSS_MODULE = "fake_s2corr"
    CONV._train_main = fake_train_main
    entered = []
    real_guard = R.guard

    def spy_guard(cfg):
        import inspect
        entered.append(inspect.stack()[1].function)          # cmd_addestra / cmd_misura
        return real_guard(cfg)
    R.guard = spy_guard

    out.mkdir(parents=True, exist_ok=True)
    repo = out / "fake_repo" / "datasets"; repo.mkdir(parents=True)
    (repo / "cityscapes_seen_7.json").write_text(json.dumps(NAMES7))
    (repo / "cityscapes_19.json").write_text(json.dumps(NAMES19))
    eva = out / "eva.pt"; eva.write_bytes(b"fake")
    base = out / "base_T" / "model_final.pth"; base.parent.mkdir()
    torch.save(fake_build_model("", "", "")[0].state_dict(), base)
    (base.parent / "base_T_summary.json").write_text(json.dumps({"iterations": 4, "final_eval_V": {"sem_seg": {"mIoU": 42.0}}}))
    os.environ["MMHG_HOME"] = str(out)
    cfg = yaml.safe_load(open(ROOT / "configs" / "prereg.yaml"))
    cfg["paths"].update({"s2corr_repo": str(out / "fake_repo"), "cityscapes_root": str(cs),
                         "cs7_labels": str(out / "cs7_labels"), "out": str(out / "runs" / "prereg_v1"),
                         "manifest": str(out / "manifests" / "cs7_v1.json"),
                         "verification": str(out / "manifests" / "verification_cs_val.json"),
                         "target_roots": [str(out / "targets")]})
    cfg["base"].update({"weights": str(base), "eva_weights": str(eva), "device": "cpu",
                        "train_local_out": str(out / "base_T_local"), "train_drive_out": str(out / "base_T")})
    cfg["manifest"]["n_probes"] = 16
    cfg["verification"]["expected_images"] = 12
    cfg_path = out / "fake.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg))
    (out / "targets").mkdir()
    res = {}
    res["manifest"] = run_step("manifest", cfg_path)
    res["labels"] = run_step("labels", cfg_path)
    prereg_before = _tree(out / "runs" / "prereg_v1")
    o_sha = _sha(base)
    od = out / "runs" / "convenzioni_v1"
    kdir, klocal = out / "base_T_concetto", out / "base_T_concetto_local"

    # ---- prova (dry run)
    res["dry_addestra"] = conv_step("addestra", cfg_path, "--dry-run")
    mk = json.loads((klocal / "dryrun" / "concetto.json").read_text()) if (klocal / "dryrun" / "concetto.json").exists() else {}
    res["dry_marker"] = bool(mk.get("sessions")) and mk["sessions"][-1]["loss_calls"] > 0
    res["dry_misura"] = conv_step("misura", cfg_path, "--dry-run")
    res["dry_report"] = conv_step("report", cfg_path, "--dry-run")
    res["dry_stays_in_dryrun"] = (not kdir.exists() and set(p.name for p in od.iterdir()) == {"dryrun"}
                                  and (od / "dryrun" / "report.md").exists()
                                  and "DRY-RUN" in (od / "dryrun" / "report.md").read_text())

    # ---- addestra
    res["addestra"] = conv_step("addestra", cfg_path)
    j = json.loads((kdir / "concetto.json").read_text())
    s = j["sessions"][-1]
    res["masked_loss_used"] = s["loss_calls"] > 0 and 0 < s["kept"] < s["pixels"] and s["completed"]
    res["train_in_guard"] = PROBE.get("train_val_open") == "blocked"
    k_sha = _sha(kdir / "model_final.pth")
    res["official_base_untouched"] = _sha(base) == o_sha and k_sha != o_sha
    res["fake_F_restored"] = sys.modules["fake_s2corr"].F is torch.nn.functional
    res["addestra_again"] = conv_step("addestra", cfg_path)
    res["no_retrain"] = _sha(kdir / "model_final.pth") == k_sha and len(json.loads((kdir / "concetto.json").read_text())["sessions"]) == 1

    # ---- misura: crash after 6 images, then resume
    real_pi = CV.per_image
    calls = {"n": 0}

    def crashing(*args, **kw):
        calls["n"] += 1
        if calls["n"] == 1:
            try:
                open(_val_file(cs), "rb").close()
                PROBE["measure_val_open"] = "opened"
            except TargetAccessError:
                PROBE["measure_val_open"] = "blocked"
        if calls["n"] > 6:
            raise RuntimeError("simulated crash")
        return real_pi(*args, **kw)
    CV.per_image = crashing
    CONV.SAVE_EVERY = 4
    res["misura_crash"] = conv_step("misura", cfg_path)
    CV.per_image = real_pi
    rule_written = (od / "rule.json").exists() and (od / "setup.json").exists()
    n_after_crash = json.loads((od / "V_clean.json").read_text())["n"] if (od / "V_clean.json").exists() else -1
    res["rule_before_data"] = rule_written and n_after_crash == 4
    res["misura"] = conv_step("misura", cfg_path)
    m = M.load_manifest(str(out / "manifests" / "cs7_v1.json"))
    nV = len(m["splits"]["V"])
    ok = True
    for v in ("clean", "shift_mixed"):
        z = np.load(od / f"V_{v}.npz")
        ok &= len(z["ids"]) == nV and len(set(z["ids"].tolist())) == nV
    res["resume_no_duplicates"] = bool(ok)
    res["measure_in_guard"] = PROBE.get("measure_val_open") == "blocked"
    # a stand-in for the 19-class study's store of the same night (its candidate "0" = the base O): the report's
    # read-only code check must find the same confusion matrices
    c19 = out / "runs" / "prereg_v1" / "explore_classes19"
    c19.mkdir(parents=True, exist_ok=True)
    z = np.load(od / "V_clean.npz")
    cms19 = np.stack([z["cms"][:, CV.COLUMNS.index("O")], z["cms"][:, CV.COLUMNS.index("K")]], axis=1)[::-1]
    np.savez_compressed(c19 / "V_clean.npz", ids=z["ids"][::-1], groups=z["groups"][::-1], cms=cms19,
                        stats=np.zeros((len(z["ids"]), 2, 4, 19)))
    (c19 / "V_clean.json").write_text(json.dumps({"cols": ["0", "x"], "meta": {}, "n_images": len(z["ids"])}))
    prereg_before = _tree(out / "runs" / "prereg_v1")
    setup = json.loads((od / "setup.json").read_text())["setup"]
    res["text_hierarchy_registered"] = bool(setup["hierarchies"]["CC_testo"]) and setup["O_sha"] != setup["K_sha"]

    # ---- report
    r, txt = conv_step("report", cfg_path, capture=True)
    res["report"] = r
    blk = txt.split("===== REPORT (copia da qui)")[-1].split("===== fine del report")[0].strip().splitlines()
    rep = json.loads((od / "report.json").read_text())
    res["report_block"] = (0 < len(blk) <= 45 and rep["verdict"]["verdict"] in
                           ("MORTA", "VIVA", "MECCANISMO SÌ, REGOLA NO", "GRIGIA"))
    res["cross_check_classes19"] = any("Controllo con classi19 (clean" in x and "pixel diversi 0.000%" in x for x in blk)

    # ---- a rule changed after the data is refused
    real_rule = CV.RULE
    CV.RULE = {**real_rule, "gain_clean_pts": 2.0}
    res["rule_change_refused"] = (conv_step("misura", cfg_path).startswith("exit")
                                  and conv_step("report", cfg_path).startswith("exit"))
    CV.RULE = real_rule
    res["report_again"] = conv_step("report", cfg_path)

    res["guard_entered"] = entered.count("cmd_addestra") == 2 and entered.count("cmd_misura") >= 3
    res["prereg_untouched"] = _tree(out / "runs" / "prereg_v1") == prereg_before
    print("\n" + json.dumps(res, indent=1, default=str))
    bad = [k for k, v in res.items() if v is not True and v != "ok" and k not in ("misura_crash",)]
    if not str(res["misura_crash"]).startswith("raised: RuntimeError: simulated crash"):
        bad.append("misura_crash")
    if bad:
        sys.exit(f"FAKE CONVENZIONI FAILED: {bad}")
    print("FAKE CONVENZIONI OK (synthetic data, fake model — not a scientific result)")


if __name__ == "__main__":
    main()
