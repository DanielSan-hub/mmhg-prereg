#!/usr/bin/env python
"""The python steps of ./resto.sh end to end on SYNTHETIC data with the FAKE S²-Corr (CPU, about a minute).

What it checks: the plumbing of scripts/resto.py, not any number. The frozen per-class text choice is produced by
the real `classes19_text` step of scripts/run.py on the fake model, whose text encoder is changed a little so that
there is something to interpolate; Cityscape-Adverse is four altered copies of V (one at half size: the resize).
The fake model's scores are shaped by the test so that the rule has pixels to move, and the gate on R is forced
(first not passed, then passed), because the fake model decides nothing.
Checked: the dry run stays in its folder and never reads Cityscapes val; rule.json and setup.json are written
before the first image and scelte_R.json after R and before any other set; a crash resumes without duplicates;
stage A runs inside the guard (Cityscapes val and Cityscape-Adverse's val cannot be opened); with the gate not
passed `conferma apri-verifica` leaves Cityscapes val closed and the verdict is FERMA SU R; with the gate passed
`conferma` refuses without the consent, opens Cityscapes val once with it (apertura.json), refuses another
verification list; the text step skips with a note when the frozen choice is missing or foreign and runs otherwise;
a missing file of Cityscapes val is said in stage A and refused before the opening; the report, its pasteable
block (at most 40 lines) and the read-only check against classi19; a rule changed after
the data is refused by every step; nothing is written into runs/prereg_v1. Numbers mean nothing.

  python tests/run_resto_fake.py --out /tmp/mmhg_resto_fake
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
from PIL import Image, ImageFilter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts")); sys.path.insert(0, str(ROOT / "tests"))

import resto as RS  # noqa: E402
from mmhg import manifest as M  # noqa: E402
from mmhg import remainder as RM  # noqa: E402
from mmhg import s2corr_bridge as B  # noqa: E402
from mmhg.guard import TargetAccessError  # noqa: E402
from mmhg.manifest import CS7_NAMES as NAMES7, CS19_NAMES as NAMES19  # noqa: E402
from run_prereg_fake import fake_build_model, make_val, step as run_step  # noqa: E402
from smoke_synthetic import make_dataset  # noqa: E402

PROBE = {}          # what the stand-ins saw from inside a step
READ = []           # (set name, ids) of every dataset the steps built
GUARDS = []         # open_val of every guard the steps entered
FORCE = {"pass": None}
VERDICTS_B = ("TIENE", "TIENE CON ALLINEAMENTO", "TIENE SOLO IN PULITO", "PICCOLA", "NON TIENE")
TEXT_READINGS = ("CONFERMATA", "CONFERMATA SOLO IN PULITO", "CONFERMATA SOLO SOTTO DISTURBO", "NON CONFERMATA")


def resto_step(name, cfg_path, *extra, capture=False):
    sys.argv = ["resto.py", name, "--config", str(cfg_path), *extra]
    print(f"\n===== resto {name} {' '.join(extra)}", flush=True)
    buf = io.StringIO()
    try:
        with (contextlib.redirect_stdout(buf) if capture else contextlib.nullcontext()):
            RS.main()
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


def _tree(d: Path):
    return sorted((str(p.relative_to(d)), hashlib.sha256(p.read_bytes()).hexdigest())
                  for p in d.rglob("*") if p.is_file()) if d.exists() else []


def _n(p: Path) -> int:
    return RM.stored_n(p)


def _is_val(iid: str) -> bool:
    return B.cs_split_of(iid) == "val"


def make_adverse(cs: Path, adv: Path, ids):
    """Four altered copies of V in Cityscape-Adverse's layout; `rainy` at half size (the loader must resize)."""
    for iid in ids:
        city, stem = iid.split("/")
        im = Image.open(B.image_path(str(cs), iid)).convert("RGB")
        a = np.asarray(im, np.float32)
        rng = np.random.default_rng(int(hashlib.sha256(iid.encode()).hexdigest()[:8], 16))
        versions = {"night": Image.fromarray((a * 0.3).astype(np.uint8)),
                    "foggy": Image.fromarray((0.5 * a + 0.5 * 200).astype(np.uint8)),
                    "snow": Image.fromarray(np.clip(a + 60 * (rng.random(a.shape[:2]) > 0.9)[..., None], 0, 255).astype(np.uint8)),
                    "rainy": im.filter(ImageFilter.GaussianBlur(1)).resize((im.width // 2, im.height // 2))}
        for v, x in versions.items():
            p = adv / "train" / v / city / f"{stem}_leftImg8bit.png"
            p.parent.mkdir(parents=True, exist_ok=True)
            x.save(p)
    (adv / "val" / "night" / "frankfurt").mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (8, 8)).save(adv / "val" / "night" / "frankfurt" / "x_leftImg8bit.png")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/tmp/mmhg_resto_fake")
    a = ap.parse_args()
    out = Path(a.out)
    if out.exists():
        shutil.rmtree(out)
    cs = out / "SYNTHETIC_cityscapes"
    make_dataset(cs, n_cities=8, per_city=12, H=128, W=256)
    make_val(cs)
    B.build_model = fake_build_model

    # ---- spies and the forced gate
    real_dataset_of, real_guard_of, real_choices, real_pi = RS.dataset_of, RS.guard_of, RM.choices_on_R, RM.per_image

    def spy_dataset_of(cfg, name, ids, lut):
        READ.append((name, list(ids)))
        return real_dataset_of(cfg, name, ids, lut)

    def spy_guard_of(cfg, open_val=False):
        GUARDS.append(bool(open_val))
        return real_guard_of(cfg, open_val)

    def forced_choices(arr, names, seen):
        ch = real_choices(arr, names, seen)
        if FORCE["pass"] is not None:
            ch["gate"] = {**ch["gate"], "pass": FORCE["pass"], "forced_by_the_fake_test": True}
        return ch
    RS.dataset_of, RS.guard_of, RM.choices_on_R = spy_dataset_of, spy_guard_of, forced_choices

    out.mkdir(parents=True, exist_ok=True)
    repo = out / "fake_repo" / "datasets"; repo.mkdir(parents=True)
    (repo / "cityscapes_seen_7.json").write_text(json.dumps(NAMES7))
    (repo / "cityscapes_19.json").write_text(json.dumps(NAMES19))
    eva = out / "eva.pt"; eva.write_bytes(b"fake")
    base = out / "base_T" / "model_final.pth"; base.parent.mkdir()
    m0 = fake_build_model("", "", "")[0]
    with torch.no_grad():        # the official base fine-tunes part of the text encoder: a small, fixed change
        w = m0.sem_seg_head.predictor.clip_model.text.in_proj_weight
        w.add_(0.05 * torch.linspace(-1, 1, w.numel()).reshape(w.shape))
    torch.save(m0.state_dict(), base)
    o_sha = hashlib.sha256(base.read_bytes()).hexdigest()
    os.environ["MMHG_HOME"] = str(out)
    cfg = yaml.safe_load(open(ROOT / "configs" / "prereg.yaml"))
    cfg["paths"].update({"s2corr_repo": str(out / "fake_repo"), "cityscapes_root": str(cs),
                         "cs7_labels": str(out / "cs7_labels"), "out": str(out / "runs" / "prereg_v1"),
                         "manifest": str(out / "manifests" / "cs7_v1.json"),
                         "verification": str(out / "manifests" / "verification_cs_val.json"),
                         "target_roots": [str(out / "targets")]})
    cfg["base"].update({"weights": str(base), "eva_weights": str(eva), "device": "cpu"})
    cfg["manifest"]["n_probes"] = 16
    cfg["e1"]["bootstrap"] = 200
    cfg["verification"]["expected_images"] = 12
    cfg_path = out / "fake.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg))
    (out / "targets").mkdir()
    res = {}
    res["manifest"] = run_step("manifest", cfg_path)
    res["labels"] = run_step("labels", cfg_path)
    m = M.load_manifest(str(out / "manifests" / "cs7_v1.json"))
    Rids, Vids = list(m["splits"]["R"]), list(m["splits"]["V"])
    val_ids = [str(i) for i in json.loads((out / "manifests" / "verification_cs_val.json").read_text())["ids"]]
    nR, nV, nval = len(Rids), len(Vids), len(val_ids)
    adv = out / "cityscape_adverse"
    make_adverse(cs, adv, Vids)
    val_file = sorted((cs / "leftImg8bit" / "val").rglob("*.png"))[0]
    adv_val_file = sorted((adv / "val").rglob("*.png"))[0]
    # the frozen per-class text choice, written by the real step of 2026-12-09 on the fake model
    res["classes19_text"] = run_step("classes19_text", cfg_path)
    t19 = out / "runs" / "prereg_v1" / "explore_text19"
    res["text_choice_frozen"] = (t19 / "assign_clean.json").exists() and (t19 / "assign_shift_mixed.json").exists()
    prereg_t0 = _tree(out / "runs" / "prereg_v1")
    od = out / "runs" / "resto_v1"
    # the fake model's 19 scores are all alike, so the rule would never fire. From here on (test only) they are
    # shaped: in the left third of every image the seen classes are unsure and one new class (pole) stands out
    real_scores = B.scores
    seen19 = [NAMES19.index(n) for n in NAMES7]
    new19 = [c for c in range(len(NAMES19)) if c not in seen19]

    def shaped_scores(model, img, grad=False):
        p = real_scores(model, img, grad)
        if p.shape[0] != len(NAMES19):
            return p
        p, w = p.clone(), p.shape[-1] // 3
        p[seen19, :, :w] *= 0.1
        p[new19, :, :w] *= 0.02
        p[NAMES19.index("pole"), :, :w] = 0.08
        return p
    B.scores = shaped_scores

    # ================= prova (dry run): its own folder, Cityscapes val never read
    READ.clear(); GUARDS.clear()
    res["dry_sviluppo"] = resto_step("sviluppo", cfg_path, "--dry-run")
    res["dry_conferma"] = resto_step("conferma", cfg_path, "--dry-run")
    res["dry_testo"] = resto_step("testo", cfg_path, "--dry-run")
    r, txt = resto_step("report", cfg_path, "--dry-run", capture=True)
    res["dry_report"] = r
    res["dry_stays_in_dryrun"] = (set(p.name for p in od.iterdir()) == {"dryrun"}
                                  and "DRY-RUN" in (od / "dryrun" / "report.md").read_text()
                                  and not (od / "dryrun" / "apertura.json").exists())
    res["dry_all_sets"] = all(_n(od / "dryrun" / k) == 4 for k in RM.SETS) and \
        all(_n(od / "dryrun" / f"testo_{k}") == 4 for k in RM.TEXT_SETS)
    res["dry_val_never_read"] = bool(READ) and not any(_is_val(i) for _, ids in READ for i in ids) and not any(GUARDS)
    res["dry_block"] = "DRY-RUN" in txt.split("===== REPORT (copia da qui)")[-1]

    # ================= gate NOT passed
    FORCE["pass"] = False
    READ.clear(); GUARDS.clear()
    calls = {"n": 0, "crash_at": 7}

    def crashing(*args, **kw):
        calls["n"] += 1
        if calls["n"] == 1:
            for key, f in (("val", val_file), ("adverse_val", adv_val_file)):
                try:
                    open(f, "rb").close()
                    PROBE[key] = "opened"
                except TargetAccessError:
                    PROBE[key] = "blocked"
        if calls["n"] == calls["crash_at"]:
            raise RuntimeError("simulated crash")
        return real_pi(*args, **kw)
    RM.per_image = crashing
    RS.SAVE_EVERY = 4
    res["crash_in_R"] = resto_step("sviluppo", cfg_path)                    # dies at the 7th image of R
    res["rule_before_data"] = ((od / "rule.json").exists() and (od / "setup.json").exists()
                               and not (od / "scelte_R.json").exists() and _n(od / "R") == 4
                               and not (od / "V.json").exists())
    calls.update(n=0, crash_at=(nR - 4) + 3)                                # R resumes, then dies at the 3rd image of V
    res["crash_in_V"] = resto_step("sviluppo", cfg_path)
    res["choices_before_other_sets"] = ((od / "scelte_R.json").exists() and _n(od / "R") == nR
                                        and (od / "calib_V.json").exists() and _n(od / "V") == 0)
    scelte_bytes = (od / "scelte_R.json").read_bytes()
    RM.per_image = real_pi
    res["sviluppo"] = resto_step("sviluppo", cfg_path)
    ok = (od / "scelte_R.json").read_bytes() == scelte_bytes and not (od / "calib_R.json").exists()
    for k in RM.STAGE_A:
        z = np.load(od / f"{k}.npz")
        want = nR if k == "R" else nV
        ok &= len(z["ids"]) == want and len(set(z["ids"].tolist())) == want and (k == "R" or (od / f"calib_{k}.json").exists())
    res["resume_no_duplicates"] = bool(ok)
    res["stage_A_in_guard"] = PROBE.get("val") == "blocked" and PROBE.get("adverse_val") == "blocked"
    r, txt = resto_step("sviluppo", cfg_path, capture=True)
    res["sviluppo_again_nothing_recomputed"] = r == "ok" and txt.count("già completo") == len(RM.STAGE_A)
    r, txt = resto_step("conferma", cfg_path, "--apri-verifica", capture=True)
    res["gate_failed_val_stays_closed"] = (r == "ok" and "resta chiusa" in txt and not (od / "apertura.json").exists()
                                           and not (od / "val.json").exists())
    res["testo_dev_only"] = resto_step("testo", cfg_path)
    res["text_on_adverse_only"] = all(_n(od / f"testo_{k}") == nV for k in RM.ADVERSE_SETS) and \
        not any((od / f"testo_{k}.json").exists() for k in RM.STAGE_B)
    r, txt = resto_step("report", cfg_path, capture=True)
    blk = txt.split("===== REPORT (copia da qui)")[-1].split("===== fine del report")[0].strip().splitlines()
    rep = json.loads((od / "report.json").read_text())
    mv = rep["summaries"]["R"]["moved"]
    res["rule_moves_pixels_only_to_new"] = mv["share_of_pixels"] > 5 and mv["to_seen"] == 0 and \
        rep["summaries"]["R"]["deltas"]["resto"]["delta"] != 0
    res["alignment_not_clipped"] = all(abs(rep["summaries"][k]["b"]) < RM.RULE["align_clip"] for k in RM.STAGE_A) and \
        rep["summaries"]["R"]["b"] == 0.0
    res["report_gate_failed"] = (r == "ok" and rep["verdict"]["verdict"] == "FERMA SU R" and 0 < len(blk) <= 40
                                 and any("Cityscapes val non aperta" in x for x in blk)
                                 and rep["text_reading"]["verdict"] == "NON MISURATA SUI DATI FRESCHI")
    res["val_never_read_so_far"] = not any(_is_val(i) for _, ids in READ for i in ids) and not any(GUARDS)
    # a rule changed after the data is refused by every step
    real_rule = RM.RULE
    RM.RULE = {**real_rule, "gain_clean_pts": 2.0}
    res["rule_change_refused"] = all(resto_step(s, cfg_path, *x).startswith("exit") for s, x in
                                     (("sviluppo", ()), ("conferma", ("--apri-verifica",)), ("testo", ()), ("report", ())))
    RM.RULE = real_rule
    res["report_again"] = resto_step("report", cfg_path)

    # ================= gate passed (fresh start)
    shutil.rmtree(od)
    FORCE["pass"] = True
    READ.clear(); GUARDS.clear()
    res["sviluppo_pass"] = resto_step("sviluppo", cfg_path)
    r, txt = resto_step("report", cfg_path, capture=True)
    rep = json.loads((od / "report.json").read_text())
    res["report_dev_only"] = (r == "ok" and rep["verdict"]["verdict"].startswith("SOLO SVILUPPO")
                              and "Cityscapes val non ancora misurata" in txt)
    res["conferma_needs_consent"] = (resto_step("conferma", cfg_path).startswith("exit")
                                     and not (od / "apertura.json").exists() and not (od / "val.json").exists()
                                     and not any(GUARDS))
    vp = out / "manifests" / "verification_cs_val.json"
    saved = vp.read_bytes()
    j = json.loads(saved); j["ids"] = j["ids"][:-1]
    vp.write_text(json.dumps(j))
    res["other_verification_list_refused"] = (resto_step("conferma", cfg_path, "--apri-verifica").startswith("exit: Cityscapes val resta chiusa")
                                              and not (od / "apertura.json").exists() and not any(GUARDS))
    vp.write_bytes(saved)
    lab_file = sorted((cs / "gtFine" / "val").rglob("*_labelTrainIds.png"))[0]
    lab_file.rename(str(lab_file) + ".away")
    r, txt = resto_step("sviluppo", cfg_path, capture=True)
    res["missing_val_file_said_early"] = r == "ok" and "mancano i file di 1 immagini di Cityscapes val" in txt
    res["missing_val_file_refused"] = (resto_step("conferma", cfg_path, "--apri-verifica").startswith("exit: Cityscapes val resta chiusa")
                                       and not (od / "apertura.json").exists() and not any(GUARDS))
    Path(str(lab_file) + ".away").rename(lab_file)
    n_read = len(READ)
    res["conferma"] = resto_step("conferma", cfg_path, "--apri-verifica")
    opened = json.loads((od / "apertura.json").read_text()) if (od / "apertura.json").exists() else {}
    res["val_opened_once_recorded"] = bool(opened.get("opened_at")) and "apri-verifica" in opened.get("consent", "")
    res["stage_B_complete"] = _n(od / "val") == nval and _n(od / "val_shift") == nval and \
        (od / "calib_val.json").exists() and (od / "calib_val_shift.json").exists()
    res["val_read_only_in_stage_B"] = (not any(_is_val(i) for _, ids in READ[:n_read] for i in ids)
                                       and all(_is_val(i) for _, ids in READ[n_read:] for i in ids)
                                       and GUARDS[-1] is True and sum(GUARDS) >= 1)
    res["conferma_again"] = resto_step("conferma", cfg_path, "--apri-verifica")
    res["opening_not_rewritten"] = json.loads((od / "apertura.json").read_text()) == opened
    # the text step: a missing or a foreign frozen choice is a note, not an error
    ac = t19 / "assign_clean.json"
    kept = ac.read_bytes()
    ac.rename(t19 / "assign_clean.json.away")
    r1 = resto_step("testo", cfg_path)
    note1 = json.loads((od / "testo_nota.json").read_text())["note"] if (od / "testo_nota.json").exists() else ""
    (t19 / "assign_clean.json.away").rename(ac)
    j = json.loads(kept); j["hashes"] = {**j["hashes"], "text": "another encoder"}
    ac.write_text(json.dumps(j))
    r2 = resto_step("testo", cfg_path)
    note2 = json.loads((od / "testo_nota.json").read_text())["note"] if (od / "testo_nota.json").exists() else ""
    ac.write_bytes(kept)
    res["text_skips_with_a_note"] = (r1 == "ok" and "manca" in note1 and r2 == "ok" and "un altro codificatore" in note2
                                     and not any((od / f"testo_{k}.json").exists() for k in RM.TEXT_SETS))
    r, txt = resto_step("report", cfg_path, capture=True)
    res["note_in_report"] = r == "ok" and "Testo per classe: " in txt and "un altro codificatore" in txt
    res["testo"] = resto_step("testo", cfg_path)
    res["text_complete"] = (not (od / "testo_nota.json").exists()
                            and all(_n(od / f"testo_{k}") == nV for k in RM.ADVERSE_SETS)
                            and all(_n(od / f"testo_{k}") == nval for k in RM.STAGE_B))
    tm = json.loads((od / "testo_val_shift.json").read_text())["meta"]
    res["text_uses_frozen_routes"] = (tm["route"] == [str(e) for e in json.loads((t19 / "assign_shift_mixed.json").read_text())["routes"]["entropy_R"]]
                                      and json.loads((od / "testo_val.json").read_text())["meta"]["route"]
                                      == [str(e) for e in json.loads(kept)["routes"]["entropy_R"]]
                                      and tm["b"] == json.loads((od / "calib_val_shift.json").read_text())["b"])
    # stand-ins for the 19-class study's stores (its candidate "0" = the base O): the report's read-only check
    res["prereg_untouched_before_standins"] = _tree(out / "runs" / "prereg_v1") == prereg_t0
    c19 = out / "runs" / "prereg_v1" / "explore_classes19"
    c19.mkdir(parents=True, exist_ok=True)
    for k in ("R", "V"):
        z = np.load(od / f"{k}.npz")
        cms19 = np.stack([z["cms"][:, 0], z["cms"][:, RM.columns().index(RM.RULE_COL)]], axis=1)[::-1]
        np.savez_compressed(c19 / f"{k}_clean.npz", ids=z["ids"][::-1], groups=z["groups"][::-1], cms=cms19,
                            stats=np.zeros((len(z["ids"]), 2, 4, 19)))
        (c19 / f"{k}_clean.json").write_text(json.dumps({"cols": ["0", "x"], "meta": {}, "n_images": len(z["ids"])}))
    prereg_t1 = _tree(out / "runs" / "prereg_v1")
    r, txt = resto_step("report", cfg_path, capture=True)
    res["report"] = r
    blk = txt.split("===== REPORT (copia da qui)")[-1].split("===== fine del report")[0].strip().splitlines()
    rep = json.loads((od / "report.json").read_text())
    res["report_block"] = (0 < len(blk) <= 40 and rep["verdict"]["verdict"] in VERDICTS_B and rep["verdict"]["fresh"]
                           and blk[0] == f"Regola del resto · verdetto: {rep['verdict']['verdict']}"
                           and any("val pulito (dati freschi)" in x for x in blk)
                           and any("media delle 4 condizioni" in x for x in blk)
                           and any("Cityscapes val aperta il" in x for x in blk)
                           and (od / "breve.md").read_text().strip().splitlines() == blk)
    res["text_reading"] = rep["text_reading"]["verdict"] in TEXT_READINGS and \
        sum(x.startswith("  ") and "testo Δ" in x for x in blk) == len(RM.TEXT_SETS)
    res["cross_check_classes19"] = sum("Controllo con classi19" in x and "pixel diversi 0.000%" in x for x in blk) == 2
    res["all_sets_in_report"] = set(rep["summaries"]) == set(RM.SETS) and set(rep["text"]) == set(RM.TEXT_SETS) and \
        set(rep["adverse_mean"]) >= {"resto", "resto_al", "base_al"}
    res["full_report_has_rule"] = RM.RULE_TEXT in (od / "report.md").read_text()

    res["official_base_untouched"] = hashlib.sha256(base.read_bytes()).hexdigest() == o_sha
    res["prereg_untouched"] = _tree(out / "runs" / "prereg_v1") == prereg_t1
    RS.dataset_of, RS.guard_of, RM.choices_on_R, B.scores = real_dataset_of, real_guard_of, real_choices, real_scores
    print("\n" + json.dumps(res, indent=1, default=str))
    crashes = ("crash_in_R", "crash_in_V")
    bad = [k for k, v in res.items() if v is not True and v != "ok" and k not in crashes]
    bad += [k for k in crashes if not str(res[k]).startswith("raised: RuntimeError: simulated crash")]
    if bad:
        sys.exit(f"FAKE RESTO FAILED: {bad}")
    print("FAKE RESTO OK (synthetic data, fake model — not a scientific result)")


if __name__ == "__main__":
    main()
