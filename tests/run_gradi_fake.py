#!/usr/bin/env python
"""The python steps of ./gradi.sh end to end on SYNTHETIC data with the FAKE S²-Corr (CPU, about a minute).

What it checks: the plumbing of scripts/gradi.py, not any number. The fake model's scores are shaped by the test,
class by class and whatever names are asked, so that every image has fixed pixels of two or three classes, a band
the remainder rule gives to a class that is not in the description, and labels that say otherwise. In the fake
model the score of a class does not depend on the other names asked: the second pass must then change nothing
(gradi = gradi_punteggi, ridiviso = ridiviso_punteggi, quota = filtro, tetto = tetto_punteggi), which checks the restricted vocabulary and
the way its classes are mapped back. The gate on R is forced (first not passed, then passed).
Checked: the self-check of the second pass (and that wrong text embeddings switch it to the model's own encoding,
with the same stores); the dry run stays in its folder and never reads Cityscapes val; rule.json and setup.json
are written before the first image and scelte_R.json after R and before any other set; a crash resumes without
duplicates; stage A runs inside the guard; the model is left with its own vocabulary; with the gate not passed
`conferma apri-verifica` leaves Cityscapes val closed and the verdict is FERMA SU R; with the gate passed
`conferma` refuses without the consent and opens Cityscapes val once with it (recorded as a second opening); the
report, its pasteable block (at most 40 lines) and the read-only check against the stores of the remainder rule
(runs/resto_v1, written here by the real step of scripts/resto.py: 0 pixels of difference); a rule changed after
the data is refused by every step; nothing is written into runs/prereg_v1 or runs/resto_v1. Numbers mean nothing.

  python tests/run_gradi_fake.py --out /tmp/mmhg_gradi_fake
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

import gradi as GR  # noqa: E402
import resto as RS  # noqa: E402
import run as RUN  # noqa: E402
from mmhg import degrees as DG  # noqa: E402
from mmhg import manifest as M  # noqa: E402
from mmhg import remainder as RM  # noqa: E402
from mmhg import s2corr_bridge as B  # noqa: E402
from mmhg.guard import TargetAccessError  # noqa: E402
from mmhg.manifest import CS7_NAMES as NAMES7, CS19_NAMES as NAMES19  # noqa: E402
from run_prereg_fake import fake_build_model, make_val, step as run_step  # noqa: E402
from run_resto_fake import make_adverse  # noqa: E402
from smoke_synthetic import make_dataset  # noqa: E402

PROBE, READ, GUARDS, MODELS = {}, [], [], []
FORCE = {"pass": None}
READINGS = ("AGGIUNGE", "AGGIUNGE SOLO IN PULITO", "PICCOLA", "PEGGIORA", "NON AGGIUNGE")
K = {n: i for i, n in enumerate(DG.columns())}
ST = {n: i for i, n in enumerate(DG.STAT)}
SURE = ("car", "building", "bus", "road")     # the class that is sure in the last band, by image


def step(mod, name, cfg_path, *extra, capture=False):
    sys.argv = [f"{mod.__name__}.py", name, "--config", str(cfg_path), *extra]
    print(f"\n===== {mod.__name__} {name} {' '.join(extra)}", flush=True)
    buf = io.StringIO()
    try:
        with (contextlib.redirect_stdout(buf) if capture else contextlib.nullcontext()):
            mod.main()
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


def _is_val(iid: str) -> bool:
    return B.cs_split_of(iid) == "val"


def _vocab_restored() -> bool:
    return bool(MODELS) and all(list(B.predictor_of(m).test_class_texts) == list(NAMES7) and not B.predictor_of(m).cache
                                for m in MODELS)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/tmp/mmhg_gradi_fake")
    a = ap.parse_args()
    out = Path(a.out)
    if out.exists():
        shutil.rmtree(out)
    cs = out / "SYNTHETIC_cityscapes"
    make_dataset(cs, n_cities=8, per_city=12, H=128, W=256)
    make_val(cs)
    B.build_model = fake_build_model
    # ---- spies and the forced gate
    real_dataset_of, real_guard_of, real_choices, real_pi = RS.dataset_of, RS.guard_of, DG.choices_on_R, DG.per_image
    real_load, real_scores = RUN.load_model, B.scores

    def spy_dataset_of(cfg, name, ids, lut):
        READ.append((name, list(ids)))
        return real_dataset_of(cfg, name, ids, lut)

    def spy_guard_of(cfg, open_val=False):
        GUARDS.append(bool(open_val))
        return real_guard_of(cfg, open_val)

    def spy_load(cfg):
        MODELS.append(real_load(cfg))
        return MODELS[-1]

    def forced_choices(arr, names):
        ch = real_choices(arr, names)
        if FORCE["pass"] is not None:
            ch["gate"] = {**ch["gate"], "pass": FORCE["pass"], "forced_by_the_fake_test": True}
        return ch
    RS.dataset_of, RS.guard_of, DG.choices_on_R, RUN.load_model = spy_dataset_of, spy_guard_of, forced_choices, spy_load

    out.mkdir(parents=True, exist_ok=True)
    repo = out / "fake_repo" / "datasets"; repo.mkdir(parents=True)
    (repo / "cityscapes_seen_7.json").write_text(json.dumps(NAMES7))
    (repo / "cityscapes_19.json").write_text(json.dumps(NAMES19))
    eva = out / "eva.pt"; eva.write_bytes(b"fake")
    base = out / "base_T" / "model_final.pth"; base.parent.mkdir()
    torch.save(fake_build_model("", "", "")[0].state_dict(), base)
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

    # ---- the fake model's scores, shaped class by class whatever names are asked (four bands of columns):
    # pole sure by the remainder · road sure · a band the rule gives to truck without being sure · one sure class
    def shaped_scores(model, img, grad=False):
        p = real_scores(model, img, grad)
        names = [str(n) for n in B.predictor_of(model).test_class_texts]
        if len(names) != p.shape[0] or not set(names) <= set(NAMES19):
            return p
        p, w = p.clone(), p.shape[-1] // 4
        sure = SURE[int(np.asarray(img, np.float64).sum()) % len(SURE)]
        for k, n in enumerate(names):
            seen = n in NAMES7
            p[k, :, :w] = 0.4 if n == "pole" else p[k, :, :w] * (0.05 if seen else 0.02)
            p[k, :, w:2 * w] = 0.9 if n == "road" else p[k, :, w:2 * w] * 0.02
            p[k, :, 2 * w:3 * w] = {"truck": 0.06, "bus": 0.05}.get(n, 0.0) + p[k, :, 2 * w:3 * w] * (0.03 if seen else 0.001)
            p[k, :, 3 * w:] = 0.8 if n == sure else p[k, :, 3 * w:] * 0.02
        return p

    prereg_t0 = _tree(out / "runs" / "prereg_v1")
    od = out / "runs" / "gradi_v1"
    rod = out / "runs" / "resto_v1"

    # ================= the self-check of the second pass, on the unshaped fake model
    c0 = RUN.load_cfg(str(cfg_path))
    names19, seen = RUN._c19_names(c0)
    lut = B.trainid_lut(names19)
    model = real_load(c0)
    _, _, img0, _ = real_dataset_of(c0, "R", Rids[:1], lut)[0]
    vocab = GR.Vocab(model, names19)
    sc = GR.self_check(vocab, img0, seen, len(names19))
    res["self_check_passes_on_the_model"] = sc["inject"] is True and sc["d_full"] == 0 and sc["d_sub"] == 0 and vocab.inject
    idx = [0, 3, 5, 11, 17]
    full = vocab.scores(img0).clone()
    PROBE["restricted_vs_full"] = float((vocab.scores(img0, idx) - full[idx]).abs().max())
    res["restricted_scores_are_the_same_classes"] = PROBE["restricted_vs_full"] < 1e-5     # not the bits: other batch
    vocab.inject = False
    res["same_when_the_model_encodes_the_names"] = float((vocab.scores(img0, idx) - full[idx]).abs().max()) < 1e-5
    wrong = vocab.scores(img0, [0, 3, 5, 11, 16])
    res["another_class_is_another_score"] = float((wrong - full[idx]).abs().max()) > 1e-3
    res["vocabulary_left_full_and_cache_empty"] = (list(vocab.pr.test_class_texts) == list(names19) and not vocab.pr.cache)
    vocab.E = vocab.E.flip(0)                              # embeddings of the wrong classes
    sc_bad = GR.self_check(vocab, img0, seen, len(names19))
    res["wrong_embeddings_are_noticed"] = sc_bad["inject"] is False and sc_bad["d_full"] > GR.TOL and not vocab.inject
    del vocab, model
    B.scores = shaped_scores

    # ================= the remainder rule's own stage A (scripts/resto.py), for the read-only check of the report
    res["resto_sviluppo"] = step(RS, "sviluppo", cfg_path)
    resto_t0 = _tree(rod)
    res["resto_stores_exist"] = all(RM.stored_n(rod / k) > 0 for k in RM.STAGE_A)
    MODELS.clear()

    # ================= prova (dry run): its own folder, Cityscapes val never read
    READ.clear(); GUARDS.clear()
    res["dry_sviluppo"] = step(GR, "sviluppo", cfg_path, "--dry-run")
    res["dry_conferma"] = step(GR, "conferma", cfg_path, "--dry-run")
    r, txt = step(GR, "report", cfg_path, "--dry-run", capture=True)
    res["dry_report"] = r
    res["dry_stays_in_dryrun"] = (set(p.name for p in od.iterdir()) == {"dryrun"}
                                  and "DRY-RUN" in (od / "dryrun" / "report.md").read_text()
                                  and not (od / "dryrun" / "apertura.json").exists())
    res["dry_all_sets"] = all(RM.stored_n(od / "dryrun" / k) == 4 for k in DG.SETS)
    res["dry_val_never_read"] = bool(READ) and not any(_is_val(i) for _, ids in READ for i in ids) and not any(GUARDS)
    res["dry_block"] = "DRY-RUN" in txt.split("===== REPORT (copia da qui)")[-1]
    res["dry_self_check_recorded"] = json.loads((od / "dryrun" / "autocontrollo.json").read_text())["inject"] is True
    res["dry_cross_check"] = "Controllo con la run della regola del resto" in txt and "al massimo 0.0000%" in txt
    res["dry_vocabulary_restored"] = _vocab_restored()
    # the same dry run with the model encoding the names at every pass: the same stores
    kept = {k: np.load(od / "dryrun" / f"{k}.npz")["cms"].copy() for k in ("R", "V_snow")}
    shutil.rmtree(od / "dryrun"); (od / "dryrun").mkdir()
    (od / "dryrun" / "autocontrollo.json").write_text(json.dumps({"inject": False, "note": "forced by the fake test"}))
    res["dry_sviluppo_encoding"] = step(GR, "sviluppo", cfg_path, "--dry-run")
    res["encoding_gives_the_same_stores"] = all(np.array_equal(np.load(od / "dryrun" / f"{k}.npz")["cms"], v)
                                                for k, v in kept.items())
    shutil.rmtree(od)

    # ================= gate NOT passed
    FORCE["pass"] = False
    READ.clear(); GUARDS.clear(); MODELS.clear()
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
    DG.per_image = crashing
    GR.SAVE_EVERY = 4
    res["crash_in_R"] = step(GR, "sviluppo", cfg_path)                      # dies at the 7th image of R
    res["rule_before_data"] = ((od / "rule.json").exists() and (od / "setup.json").exists()
                               and (od / "autocontrollo.json").exists() and not (od / "scelte_R.json").exists()
                               and RM.stored_n(od / "R") == 4 and not (od / "V.json").exists())
    res["vocabulary_restored_after_a_crash"] = _vocab_restored()
    calls.update(n=0, crash_at=(nR - 4) + 3)                                # R resumes, then dies at the 3rd image of V
    res["crash_in_V"] = step(GR, "sviluppo", cfg_path)
    res["choices_before_other_sets"] = (od / "scelte_R.json").exists() and RM.stored_n(od / "R") == nR and RM.stored_n(od / "V") == 0
    scelte_bytes = (od / "scelte_R.json").read_bytes()
    DG.per_image = real_pi
    res["sviluppo"] = step(GR, "sviluppo", cfg_path)
    ok = (od / "scelte_R.json").read_bytes() == scelte_bytes
    same, quota, ceiling, asked, sizes, moved = True, True, True, 0, set(), 0
    for k in DG.STAGE_A:
        z = np.load(od / f"{k}.npz")
        want = nR if k == "R" else nV
        ok &= len(z["ids"]) == want and len(set(z["ids"].tolist())) == want
        cms = z["cms"]
        same &= np.array_equal(cms[:, K["gradi"]], cms[:, K["gradi_punteggi"]])
        quota &= np.array_equal(cms[:, K["quota"]], cms[:, K["filtro"]])
        quota &= np.array_equal(cms[:, K["ridiviso"]], cms[:, K["ridiviso_punteggi"]])
        if k in DG.ORACLE_SETS:
            ceiling &= np.array_equal(cms[:, K["tetto"]], cms[:, K["tetto_punteggi"]]) and cms[:, K["tetto"]].any()
        else:
            ceiling &= not cms[:, K["tetto"]].any() and not cms[:, K["tetto_punteggi"]].any()
        asked += int(z["stat"][:, ST["passaggio2"]].sum())
        sizes |= set(z["desc"].sum(1).tolist())
        moved += int(np.abs(cms[:, K["gradi"]] - cms[:, K["resto"]]).sum())
        ok &= int(z["stat"][:, ST["dp_micro"]].max()) <= 1
    res["resume_no_duplicates"] = bool(ok)
    res["second_pass_changes_nothing_in_the_fake"] = bool(same and quota and ceiling)
    res["second_pass_asked_on_every_image"] = asked == nR + 5 * nV
    res["descriptions_of_two_or_three_names"] = sizes == {2, 3}
    res["the_filter_moves_pixels"] = moved > 0
    res["stage_A_in_guard"] = PROBE.get("val") == "blocked" and PROBE.get("adverse_val") == "blocked"
    r, txt = step(GR, "sviluppo", cfg_path, capture=True)
    res["sviluppo_again_nothing_recomputed"] = r == "ok" and txt.count("già completo") == len(DG.STAGE_A)
    r, txt = step(GR, "conferma", cfg_path, "--apri-verifica", capture=True)
    res["gate_failed_val_stays_closed"] = (r == "ok" and "non si riapre" in txt and not (od / "apertura.json").exists()
                                           and not (od / "val.json").exists())
    r, txt = step(GR, "report", cfg_path, capture=True)
    blk = txt.split("===== REPORT (copia da qui)")[-1].split("===== fine del report")[0].strip().splitlines()
    rep = json.loads((od / "report.json").read_text())
    res["report_gate_failed"] = (r == "ok" and rep["verdict"]["verdict"].startswith("FERMA SU R (sviluppo: ")
                                 and rep["verdict"]["reading"] in READINGS and 0 < len(blk) <= 40
                                 and any("Cityscapes val non riaperta" in x for x in blk))
    res["cross_check_with_resto"] = (len(rep["meta"]["cross_check"]) == len(DG.STAGE_A)
                                     and all(c["frac_base"] == 0 and c["frac_rule"] == 0 and c["images"] in (nR, nV)
                                             for c in rep["meta"]["cross_check"])
                                     and sum("al massimo 0.0000%" in x for x in blk) == 1)
    d = rep["summaries"]["V"]["description"]
    res["description_readouts"] = 2 <= d["names_mean"] <= 3 and d["second_pass"] == 100 and d["score_change"] < 1e-6
    res["val_never_read_so_far"] = not any(_is_val(i) for _, ids in READ for i in ids) and not any(GUARDS)
    real_rule = DG.RULE
    DG.RULE = {**real_rule, "gain_clean_pts": 2.0}
    res["rule_change_refused"] = all(step(GR, s, cfg_path, *x).startswith("exit") for s, x in
                                     (("sviluppo", ()), ("conferma", ("--apri-verifica",)), ("report", ())))
    DG.RULE = real_rule
    res["report_again"] = step(GR, "report", cfg_path)

    # ================= gate passed (fresh start)
    shutil.rmtree(od)
    FORCE["pass"] = True
    READ.clear(); GUARDS.clear(); MODELS.clear()
    res["sviluppo_pass"] = step(GR, "sviluppo", cfg_path)
    r, txt = step(GR, "report", cfg_path, capture=True)
    rep = json.loads((od / "report.json").read_text())
    res["report_dev_only"] = (r == "ok" and rep["verdict"]["verdict"].startswith("SOLO SVILUPPO: ")
                              and rep["verdict"]["clean_set"] == "V" and "serve" not in rep["verdict"]["verdict"]
                              and "la fase B parte solo con" in txt)
    res["conferma_needs_consent"] = (step(GR, "conferma", cfg_path).startswith("exit")
                                     and not (od / "apertura.json").exists() and not (od / "val.json").exists()
                                     and not any(GUARDS))
    vp = out / "manifests" / "verification_cs_val.json"
    saved = vp.read_bytes()
    j = json.loads(saved); j["ids"] = j["ids"][:-1]
    vp.write_text(json.dumps(j))
    res["other_verification_list_refused"] = (step(GR, "conferma", cfg_path, "--apri-verifica").startswith("exit: Cityscapes val resta chiusa")
                                              and not (od / "apertura.json").exists() and not any(GUARDS))
    vp.write_bytes(saved)
    n_read = len(READ)
    res["conferma"] = step(GR, "conferma", cfg_path, "--apri-verifica")
    opened = json.loads((od / "apertura.json").read_text()) if (od / "apertura.json").exists() else {}
    res["val_opened_once_recorded"] = (bool(opened.get("opened_at")) and "apri-verifica" in opened.get("consent", "")
                                       and "SECONDA apertura" in opened.get("what", ""))
    res["stage_B_complete"] = RM.stored_n(od / "val") == nval and RM.stored_n(od / "val_shift") == nval
    res["val_read_only_in_stage_B"] = (not any(_is_val(i) for _, ids in READ[:n_read] for i in ids)
                                       and all(_is_val(i) for _, ids in READ[n_read:] for i in ids)
                                       and GUARDS[-1] is True and sum(GUARDS) >= 1)
    res["conferma_again"] = step(GR, "conferma", cfg_path, "--apri-verifica")
    res["opening_not_rewritten"] = json.loads((od / "apertura.json").read_text()) == opened
    z = np.load(od / "val.npz")
    res["ceiling_on_val_only_clean"] = bool(z["cms"][:, K["tetto"]].any()) and not np.load(od / "val_shift.npz")["cms"][:, K["tetto"]].any()
    r, txt = step(GR, "report", cfg_path, capture=True)
    res["report"] = r
    blk = txt.split("===== REPORT (copia da qui)")[-1].split("===== fine del report")[0].strip().splitlines()
    rep = json.loads((od / "report.json").read_text())
    res["report_block"] = (0 < len(blk) <= 40 and rep["verdict"]["verdict"] in READINGS and rep["verdict"]["fresh"]
                           and rep["verdict"]["clean_set"] == "val"
                           and blk[0] == f"Filtro per gradi · verdetto: {rep['verdict']['verdict']}"
                           and any("val pulito (dati freschi)" in x for x in blk)
                           and any("media delle 4 condizioni" in x for x in blk)
                           and any("seconda apertura" in x for x in blk)
                           and any("Secondo passaggio: testo già calcolato" in x for x in blk)
                           and (od / "breve.md").read_text().strip().splitlines() == blk)
    res["all_sets_in_report"] = set(rep["summaries"]) == set(DG.SETS) and set(rep["adverse_mean"]) >= {"gradi", "filtro", "resto-base"}
    res["full_report_has_rule"] = DG.RULE_TEXT in (od / "report.md").read_text()
    res["vocabulary_restored"] = _vocab_restored()

    res["official_base_untouched"] = hashlib.sha256(base.read_bytes()).hexdigest() == o_sha
    res["prereg_untouched"] = _tree(out / "runs" / "prereg_v1") == prereg_t0
    res["resto_untouched"] = _tree(rod) == resto_t0 and bool(resto_t0)
    RS.dataset_of, RS.guard_of, DG.choices_on_R, RUN.load_model, B.scores = (real_dataset_of, real_guard_of, real_choices,
                                                                           real_load, real_scores)
    print("\n" + json.dumps(res, indent=1, default=str))
    crashes = ("crash_in_R", "crash_in_V")
    bad = [k for k, v in res.items() if v is not True and v != "ok" and k not in crashes]
    bad += [k for k in crashes if not str(res[k]).startswith("raised: RuntimeError: simulated crash")]
    if bad:
        sys.exit(f"FAKE GRADI FAILED: {bad}")
    print("FAKE GRADI OK (synthetic data, fake model — not a scientific result)")


if __name__ == "__main__":
    main()
