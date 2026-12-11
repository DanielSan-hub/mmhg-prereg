#!/usr/bin/env python
"""Filtro per gradi: one check of the user's idea of 2026-12-11, built on the remainder rule. Exploratory, OUTSIDE
the preregistration of 2026-12-06: it trains nothing, writes nothing into runs/prereg_v1 or runs/resto_v1 and never
touches the base. The method, the columns and the reading are in mmhg/degrees.py; the user's steps in docs/GRADI.md.

Steps (./gradi.sh runs them in this order; `prova` = all of them with --dry-run on 4 images per set):
  sviluppo  stage A, development data only. rule.json and setup.json are written before any image is read. On the
            first image the second pass is checked against the model's own text path (autocontrollo.json). Then,
            for every image of R clean: a pass with the 19 names, the description, a pass with its names only
            and, on the clean sets, a pass with the names truly present (the ceiling). What is read on R is frozen
            in scelte_R.json (the gate); then V clean and V in the four Cityscape-Adverse versions. Cityscapes val
            cannot be opened (guard).
  conferma  stage B: Cityscapes val, clean and with the shift:mixed alterations. It is a SECOND opening (the first
            was for the remainder rule): it runs only with --apri-verifica (the user's consent) and only if the
            gate on R is passed.
  report    report.md / report.json and the block to paste in the thread (CPU, seconds). Works after any step.
Every step resumes where it stopped. Output: $MMHG_HOME/runs/gradi_v1.

  python scripts/gradi.py sviluppo|conferma|report --config configs/prereg.yaml [--dry-run] [--apri-verifica]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import resto as RS  # noqa: E402  (the sets, the images and the guard are the remainder rule's)
import run as R  # noqa: E402
from mmhg import conventions as CV  # noqa: E402
from mmhg import degrees as DG  # noqa: E402
from mmhg import manifest as M  # noqa: E402
from mmhg import remainder as RM  # noqa: E402

SAVE_EVERY = 20
TOL = 1e-3          # largest difference of a score between the stored text embeddings and the model's own path
LABEL = {"rule": "regola", "setup": "impostazione", "scelte_R": "scelte fissate su R"}
_now, _sha = RS._now, RS._sha


def out_dir(cfg) -> Path:
    d = Path(cfg["paths"]["out"]).parent / "gradi_v1"
    d = d / "dryrun" if cfg["_dry"] else d
    d.mkdir(parents=True, exist_ok=True)
    return d


# --------------------------------------------------------------------------- registration before the data
def _any_data(od: Path, skip=()) -> bool:
    return any(DG.SETS.get(jp.name[:-5]) is not None and jp.name[:-5] not in skip and RM.stored_n(od / jp.name[:-5]) > 0
               for jp in od.glob("*.json"))


def _register(od: Path, name: str, payload: dict, note: str, skip=()) -> str:
    """<name>.json is written before the data it governs. It may change while none of those data exist (the old one
    is kept aside); once a store holds a measurement, a different one is refused."""
    sha = _sha(payload)
    p = od / f"{name}.json"
    if p.exists():
        old = json.loads(p.read_text())
        if old.get("sha") == sha:
            return sha
        if _any_data(od, skip):
            sys.exit(f"{p}: quanto registrato ({old.get('sha')}) è diverso da quello di adesso ({sha}) e ci sono già "
                     "immagini misurate. Non si cambia dopo i dati: decide l'utente.")
        arch = od / f"{name}_superseded_{time.strftime('%Y%m%d_%H%M%S')}.json"
        os.replace(p, arch)
        print(f"[gradi] {LABEL[name]}: cambiata prima di qualsiasi misura che ne dipende; la precedente è in {arch.name}")
    R._write_json(p, {name: payload, "sha": sha, "written_at": _now(), "code": R.git_rev(str(ROOT)), "note": note})
    print(f"[gradi] {LABEL[name]}: registrata in {p} ({sha})")
    return sha


def _load_registered(od: Path, name: str) -> dict:
    p = od / f"{name}.json"
    if not p.exists():
        sys.exit(f"manca {p}: lancia prima ./gradi.sh sviluppo")
    return json.loads(p.read_text())


def _setup_record(cfg, m, names19, seen, rule_sha) -> dict:
    sets = {}
    for name in DG.SETS:
        try:
            ids = RS.set_ids(cfg, m, name)
        except (OSError, ValueError, KeyError) as e:
            if DG.SETS[name]["stage"] == "A":
                raise
            ids = None                                   # no verification list: stage B cannot run, stage A can
            print(f"[gradi] lista di verifica non leggibile ({type(e).__name__}): la fase B non potrà partire")
        sets[name] = {"n": len(ids), "ids_sha": _sha(ids)} if ids is not None else None
    return {"O_sha": R.file_sha256(cfg["base"]["weights"]), "names": names19, "seen": [names19[s] for s in seen],
            "sets": sets, "shift_seed": cfg["utilities"]["shift_seed"], "adverse_root": str(RS.adverse_root(cfg)),
            "rule_sha": rule_sha, "dry_run": cfg["_dry"]}


# --------------------------------------------------------------------------- the model asked with some names only
class Vocab:
    """The same model asked with the full vocabulary or with some of its names. The text embeddings of the 19
    names are computed once by the model's own function; a restricted vocabulary is the same rows (CLIP encodes
    each name by itself), put in the predictor's cache together with the matching list of names. If `inject` is
    False nothing is put in the cache and the model encodes the names it is given (slower, the official path)."""

    def __init__(self, model, names: list):
        import torch
        from mmhg import s2corr_bridge as B
        self.model, self.names, self.pr = model, list(names), B.predictor_of(model)
        B.set_vocabulary(model, self.names)
        with torch.no_grad():
            E = self.pr.get_text_embeds(self.names, self.pr.prompt_templates, self.pr.clip_model, None,
                                        cache_key="__mmhg_gradi")
        self.pr.cache.pop("__mmhg_gradi", None)
        if E.shape[0] != len(self.names):
            raise RuntimeError(f"text embeddings {tuple(E.shape)} for {len(self.names)} names")
        self.E = E.detach().clone()
        self.inject = True
        self.passes = 0

    def _set(self, idx):
        import torch
        self.pr.test_class_texts = self.pr.normalize_class_texts([self.names[i] for i in idx])
        self.pr.cache.clear()
        if self.inject:
            self.pr.cache["default"] = self.E[torch.as_tensor(list(idx), device=self.E.device, dtype=torch.long)]

    def scores(self, img, idx=None):
        """Scores [len(idx), H, W] of the model asked with the names idx (None = all of them, in order)."""
        from mmhg import s2corr_bridge as B
        idx = list(range(len(self.names))) if idx is None else [int(i) for i in idx]
        self._set(idx)
        try:
            p = B.scores(self.model, img)
        finally:
            self.pr.cache.clear()                        # nothing of a restricted vocabulary is left behind
            self.pr.test_class_texts = self.pr.normalize_class_texts(self.names)
        self.passes += 1
        if p.shape[0] != len(idx):
            raise RuntimeError(f"the model returned {p.shape[0]} classes for {len(idx)} names")
        return p


def self_check(vocab: Vocab, img, seen, C: int) -> dict:
    """Is the second pass the model's own answer? On one image: the full vocabulary with the stored embeddings
    against the model encoding the names itself; the same for a restricted vocabulary (the seen classes and three
    new ones); the model twice on the same input (noise of the hardware). If the stored embeddings move a score by
    more than TOL the run lets the model encode the names at every pass. Also how much asking fewer names changes
    the scores of the names that stay (the premise of the second pass)."""
    new = [c for c in range(C) if c not in set(seen)]
    idx = sorted(list(seen) + new[:3])
    vocab.inject = False
    own = vocab.scores(img).float().clone()
    own2 = vocab.scores(img).float()
    d_rep = float((own - own2).abs().max())
    sub_own = vocab.scores(img, idx).float().clone()
    vocab.inject = True
    d_full = float((vocab.scores(img).float() - own).abs().max())
    d_sub = float((vocab.scores(img, idx).float() - sub_own).abs().max())
    effect = (sub_own - own[idx]).abs()
    ok = bool(d_full <= max(TOL, 10 * d_rep) and d_sub <= max(TOL, 10 * d_rep))
    vocab.inject = ok
    return {"inject": ok, "d_full": d_full, "d_sub": d_sub, "d_repeat": d_rep, "tolerance": TOL,
            "subset": [vocab.names[i] for i in idx], "effect_mean": float(effect.mean()),
            "effect_max": float(effect.max()), "written_at": _now(),
            "note": "d_full, d_sub: differenza massima di un punteggio tra il testo già calcolato e quello che il "
                    "modello calcola da sé; effect: quanto cambiano i punteggi delle classi rimaste chiedendo meno nomi"}


def prepare_vocab(cfg, od, m, model, names19, seen, lut) -> Vocab:
    """The vocabulary helper, with the mode of the second pass decided once per output folder (autocontrollo.json)."""
    vocab = Vocab(model, names19)
    cp = od / "autocontrollo.json"
    if cp.exists():
        vocab.inject = bool(json.loads(cp.read_text())["inject"])
        return vocab
    ids = RS.set_ids(cfg, m, "R")[:1]
    _, _, img, _ = RS.dataset_of(cfg, "R", ids, lut)[0]
    sc = self_check(vocab, img, seen, len(names19))
    sc["image"] = ids[0]
    R._write_json(cp, sc)
    print(f"[gradi] autocontrollo del secondo passaggio su {ids[0]}: differenza massima {sc['d_full']:.1e} con i 19 "
          f"nomi e {sc['d_sub']:.1e} con {len(sc['subset'])} (stesso ingresso due volte: {sc['d_repeat']:.1e}); "
          f"chiedere meno nomi sposta i punteggi delle classi rimaste di {sc['effect_mean']:.4f} in media", flush=True)
    if not sc["inject"]:
        print("[gradi] ATTENZIONE: il testo già calcolato non dà gli stessi punteggi: a ogni passaggio i nomi li "
              "codifica il modello (più lento, stesso risultato)", flush=True)
    return vocab


# --------------------------------------------------------------------------- measurement
def measure_set(cfg, od, name, ids, vocab, lut, C, seen, meta):
    """Every image of a set: first pass, description, second pass (and the ceiling's pass on the clean sets);
    resumable. Returns (store, seconds, images done now)."""
    import torch
    oracle = name in DG.ORACLE_SETS
    st = DG.Store(od / name, C, {**meta, "set": name, "n_images": len(ids), "oracle": oracle})
    todo = [i for i in ids if not st.has(i)]
    tag = f"[gradi {name}]"
    if not todo:
        print(f"{tag} già completo ({len(ids)} immagini)")
        return st, 0.0, 0
    dev = next(vocab.model.parameters()).device
    t0, n0 = time.time(), vocab.passes
    for n, (iid, grp, img, lab) in enumerate(RS.loader_of(RS.dataset_of(cfg, name, todo, lut))):
        labt = torch.from_numpy(np.ascontiguousarray(lab)).to(dev)
        p1 = vocab.scores(img)
        st.add(iid, grp, DG.per_image(p1, labt, seen, lambda idx, img=img: vocab.scores(img, idx), oracle=oracle))
        del p1, labt
        if (n + 1) % SAVE_EVERY == 0:
            st.save()
            print(f"{tag} {len(ids) - len(todo) + n + 1}/{len(ids)} immagini ({time.time() - t0:.0f}s, "
                  f"{(vocab.passes - n0) / (n + 1):.1f} passaggi per immagine)", flush=True)
    st.save()
    dt = time.time() - t0
    print(f"{tag} {len(ids)}/{len(ids)} immagini ({dt:.0f}s)", flush=True)
    return st, dt, len(todo)


def _complete(od: Path, cfg, m, name: str) -> bool:
    try:
        return RM.stored_n(od / name) >= len(RS.set_ids(cfg, m, name)) > 0
    except (OSError, ValueError, KeyError):
        return False


def _estimate(cfg, m, tot_t, tot_n, names, what):
    if cfg["_dry"] and tot_n:
        full = 0
        for k in names:
            try:
                full += len(m["splits"]["V"]) if DG.SETS[k]["split"] == "V" else \
                    len(m["splits"]["R"]) if DG.SETS[k]["split"] == "R" else \
                    len(json.loads(Path(cfg["paths"]["verification"]).read_text())["ids"])
            except (OSError, ValueError, KeyError):
                pass
        print(f"[gradi] {tot_t / tot_n:.2f} s per immagine -> {what} su {full} immagini: circa "
              f"{tot_t / tot_n * full / 60:.0f} minuti", flush=True)


def cmd_sviluppo(cfg, a):
    from mmhg import s2corr_bridge as B
    od = out_dir(cfg)
    m = M.load_manifest(cfg["paths"]["manifest"])
    names19, seen = R._c19_names(cfg)
    C = len(names19)
    RS.check_adverse_files(cfg, RS.set_ids(cfg, m, "V"))
    rule_sha = _register(od, "rule", DG.rule_record(), "regola di lettura, scritta prima di leggere qualsiasi immagine")
    setup_sha = _register(od, "setup", _setup_record(cfg, m, names19, seen, rule_sha),
                          "pesi, vocabolario e liste di immagini, scritti prima di leggere qualsiasi immagine")
    meta = {"setup_sha": setup_sha}
    lut = B.trainid_lut(names19)
    tot_t, tot_n = 0.0, 0
    with RS.guard_of(cfg):
        model = R.load_model(cfg)
        try:
            vocab = prepare_vocab(cfg, od, m, model, names19, seen, lut)
            ids = RS.set_ids(cfg, m, "R")
            st, dt, n = measure_set(cfg, od, "R", ids, vocab, lut, C, seen, meta)
            tot_t += dt; tot_n += n
            choices = DG.choices_on_R(st.arrays(ids), names19)
            _register(od, "scelte_R", choices, "lette su R pulito e fissate prima di ogni altro insieme", skip=("R",))
            g = choices["gate"]
            print(f"[gradi] R pulito: base {choices['miou_base_R']:.2f}, resto {choices['miou_rule_R']:.2f}, gradi "
                  f"{choices['miou_main_R']:.2f}; gradi − resto {g['delta']:+.2f} (soglia per riaprire val "
                  f"+{g['threshold']:.2f}: {'superata' if g['pass'] else 'non superata'})", flush=True)
            for name in DG.STAGE_A:
                if name == "R":
                    continue
                _, dt, n = measure_set(cfg, od, name, RS.set_ids(cfg, m, name), vocab, lut, C, seen, meta)
                tot_t += dt; tot_n += n
            _estimate(cfg, m, tot_t, tot_n, DG.STAGE_A, "fase A")
        finally:
            B.set_vocabulary(model, R.source_names(cfg))
    print(f"[gradi] fase A completa: {od}")


def cmd_conferma(cfg, a):
    from mmhg import s2corr_bridge as B
    od = out_dir(cfg)
    m = M.load_manifest(cfg["paths"]["manifest"])
    names19, seen = R._c19_names(cfg)
    C = len(names19)
    setup_j = _load_registered(od, "setup")
    choices = _load_registered(od, "scelte_R")["scelte_R"]
    if _load_registered(od, "rule")["sha"] != _sha(DG.rule_record()):
        sys.exit("la regola nel codice non è quella registrata prima dei dati: decide l'utente.")
    missing = [k for k in DG.STAGE_A if not _complete(od, cfg, m, k)]
    if missing:
        sys.exit(f"la fase A non è completa (mancano {', '.join(missing)}): lancia prima ./gradi.sh sviluppo")
    if not cfg["_dry"]:
        g = choices["gate"]
        if not g["pass"]:
            print(f"[gradi] soglia su R non superata ({g['delta']:+.2f} contro +{g['threshold']:.2f}): Cityscapes val "
                  "non si riapre, la fase B non parte.")
            return
        if not a.apri_verifica:
            sys.exit("la fase B riapre Cityscapes val (seconda apertura): serve il consenso dell'utente, cioè "
                     "./gradi.sh conferma apri-verifica")
        if setup_j["setup"]["sets"].get("val") is None:
            sys.exit(f"la lista di verifica {cfg['paths']['verification']} non c'era alla registrazione: mi fermo")
        miss = RS.val_files_missing(cfg)
        if miss is None or miss:
            sys.exit("Cityscapes val resta chiusa: " + ("la lista di verifica non si legge" if miss is None else
                     f"mancano i file di {len(miss)} immagini (es. {miss[0]})"))
        for name in DG.STAGE_B:                      # every check comes before the opening is recorded
            if _sha(RS.set_ids(cfg, m, name)) != setup_j["setup"]["sets"][name]["ids_sha"]:
                sys.exit(f"Cityscapes val resta chiusa: la lista di {name} non è quella registrata prima dei dati")
        ap = od / "apertura.json"
        if not ap.exists():
            R._write_json(ap, {"opened_at": _now(), "what": "Cityscapes val, SECONDA apertura (la prima l'11 dicembre "
                               "per la regola del resto): per il filtro per gradi vale come indicazione, non come "
                               "conferma pulita", "consent": "flag --apri-verifica (scelta dell'utente)", "gate": g,
                               "code": R.git_rev(str(ROOT))})
            print(f"[gradi] Cityscapes val riaperta adesso: registrato in {ap}")
    else:
        print("DRY-RUN: la fase B usa 4 immagini di V al posto di Cityscapes val, che resta chiusa")
    meta = {"setup_sha": setup_j["sha"]}
    lut = B.trainid_lut(names19)
    tot_t, tot_n = 0.0, 0
    with RS.guard_of(cfg, open_val=not cfg["_dry"]):
        model = R.load_model(cfg)
        try:
            vocab = prepare_vocab(cfg, od, m, model, names19, seen, lut)
            for name in DG.STAGE_B:
                _, dt, n = measure_set(cfg, od, name, RS.set_ids(cfg, m, name), vocab, lut, C, seen, meta)
                tot_t += dt; tot_n += n
            _estimate(cfg, m, tot_t, tot_n, DG.STAGE_B, "fase B")
        finally:
            B.set_vocabulary(model, R.source_names(cfg))
    print(f"[gradi] fase B completa: {od}")


# --------------------------------------------------------------------------- report
def cross_check_resto(cfg, name: str, arr: dict, C: int):
    """Read-only code check against the run of the remainder rule (runs/resto_v1): on the same images the columns
    base and resto must be the confusion matrices stored there (base, resto@1)."""
    base = Path(cfg["paths"]["out"]).parent / "resto_v1" / name
    jp, zp = Path(str(base) + ".json"), Path(str(base) + ".npz")
    if not (jp.exists() and zp.exists()):
        return None
    try:
        cols = json.loads(jp.read_text())["meta"]["columns"]
        z = np.load(zp, allow_pickle=False)
        pos = {str(i): k for k, i in enumerate(z["ids"])}
        common = [i for i in arr["ids"] if i in pos]
        if not common or z["cms"].shape[-1] != C:
            return None
        mine = {i: k for k, i in enumerate(arr["ids"])}
        there, here = [pos[i] for i in common], [mine[i] for i in common]
        out = {"set": DG.SETS[name]["label"], "images": len(common)}
        for key, col_there, col_here in (("base", "base", "base"), ("rule", RM.RULE_COL, DG.RULE_COL)):
            x = z["cms"][there, cols.index(col_there)].sum(0)
            y = arr["cms"][here, arr["cols"].index(col_here)].sum(0)
            out[f"frac_{key}"] = (int(np.abs(x - y).sum()) // 2) / max(int(x.sum()), 1)
            out[f"miou_{key}_there"], out[f"miou_{key}_here"] = CV.miou(x, range(C)), CV.miou(y, range(C))
        return out
    except (OSError, ValueError, KeyError) as e:      # a check must never stop the report
        print(f"[gradi] controllo con resto_v1 saltato per {name}: {type(e).__name__}: {e}")
        return None


def cmd_report(cfg, a):
    od = out_dir(cfg)
    rj = _load_registered(od, "rule")
    if rj["sha"] != _sha(DG.rule_record()):
        sys.exit("la regola nel codice non è quella registrata prima dei dati: il report si legge solo con la regola "
                 f"registrata ({rj['sha']}). Decide l'utente.")
    sj = _load_registered(od, "setup")
    names19, seen = R._c19_names(cfg)
    if sj["setup"]["names"] != names19:
        sys.exit("il vocabolario della config non è quello della misura")
    C = len(names19)
    m = M.load_manifest(cfg["paths"]["manifest"])
    cj = od / "scelte_R.json"
    if not cj.exists():
        sys.exit(f"manca {cj}: R non è ancora stato misurato per intero (./gradi.sh sviluppo)")
    choices = json.loads(cj.read_text())["scelte_R"]
    n_boot = 200 if cfg["_dry"] else DG.RULE["n_boot"]
    arrs, summ, warnings, checks = {}, {}, [], []
    for name in DG.SETS:
        if RM.stored_n(od / name) == 0:
            continue
        ids = RS.set_ids(cfg, m, name)
        st = DG.Store(od / name, C, json.loads((od / f"{name}.json").read_text())["meta"])
        if st.meta.get("setup_sha") != sj["sha"]:
            sys.exit(f"{od / name}: misurato con un'altra registrazione ({st.meta.get('setup_sha')} invece di {sj['sha']})")
        have = [i for i in ids if st.has(i)]
        if len(have) < len(ids):
            warnings.append(f"{DG.SETS[name]['label']}: {len(have)} immagini su {len(ids)}, lasciato fuori dal report")
            continue
        arrs[name] = st.arrays(ids)
        summ[name] = DG.summarize(arrs[name], names19, seen, n_boot=n_boot, seed=DG.RULE["seed"])
        cc = cross_check_resto(cfg, name, arrs[name], C)
        if cc:
            checks.append(cc)
    if "R" not in summ:
        sys.exit("R non è completo: lancia ./gradi.sh sviluppo")
    adverse = DG.adverse_mean(arrs, names19, n_boot=n_boot, seed=DG.RULE["seed"])
    stage_b = all(k in summ for k in DG.STAGE_B)
    ver = DG.verdict(summ, adverse, choices, stage_b)
    opening = json.loads((od / "apertura.json").read_text()) if (od / "apertura.json").exists() else None
    fresh_note = None
    if not stage_b:
        fresh_note = ("Cityscapes val non riaperta: la soglia su R non è superata" if not choices["gate"]["pass"] else
                      "Cityscapes val non riaperta: la soglia su R è superata, la fase B parte solo con "
                      "./gradi.sh conferma apri-verifica (consenso dell'utente)")
    sc = od / "autocontrollo.json"
    meta = {"commit": R.git_rev(str(ROOT))[:10], "O_sha": sj["setup"]["O_sha"], "rule_sha": rj["sha"],
            "banner": R.banner(cfg), "warnings": warnings, "cross_check": checks, "opening": opening,
            "fresh_note": fresh_note, "self_check": json.loads(sc.read_text()) if sc.exists() else None}
    R._write_json(od / "report.json", {"note": "esplorativo, fuori dalla preregistrazione", "verdict": ver,
                                       "summaries": summ, "adverse_mean": adverse, "choices": choices, "meta": meta,
                                       "rule": rj["rule"], "written_at": _now()})
    (od / "report.md").write_text(DG.report_md(summ, adverse, ver, choices, names19, seen, meta))
    short = DG.short_md(summ, adverse, ver, names19, seen, meta)
    (od / "breve.md").write_text(short)
    print("\n===== REPORT (copia da qui)")
    print(short.rstrip())
    print("===== fine del report")
    print(f"questo blocco: {od / 'breve.md'} · report completo: {od / 'report.md'}"
          + (" (prova a secco, non è un risultato)" if cfg["_dry"] else ""))


# --------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["sviluppo", "conferma", "report"])
    ap.add_argument("--config", default=str(ROOT / "configs" / "prereg.yaml"))
    ap.add_argument("--dry-run", action="store_true", help="4 images per set, into the dryrun folder")
    ap.add_argument("--apri-verifica", action="store_true",
                    help="the user's consent to reopen Cityscapes val (stage B); without it `conferma` refuses")
    ap.add_argument("--weights", default=None, help=argparse.SUPPRESS)
    a = ap.parse_args()
    cfg = R.load_cfg(a.config, a)
    {"sviluppo": cmd_sviluppo, "conferma": cmd_conferma, "report": cmd_report}[a.step](cfg, a)


if __name__ == "__main__":
    main()
