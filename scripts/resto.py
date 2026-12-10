#!/usr/bin/env python
"""Regola del resto: first check of the direction chosen on 2026-12-10. Exploratory, OUTSIDE the preregistration of
2026-12-06: it trains nothing, writes nothing into runs/prereg_v1 and never touches the base. The rule, the columns
and the reading are in mmhg/remainder.py; the user's steps in docs/RESTO.md.

Steps (./resto.sh runs them in this order; `prova` = all of them with --dry-run on 4 images per set):
  sviluppo  stage A, development data only. rule.json and setup.json are written before any image is read. Then the
            base O with the 19-class vocabulary on R clean; what is read there is frozen in scelte_R.json (the gate,
            the confidence for the alignment, the references); then V clean and V in the four Cityscape-Adverse
            versions (night, foggy, snow, rainy), each after its label-free alignment shift is estimated on 64 of
            its images. Cityscapes val cannot be opened (guard).
  conferma  stage B, the fresh data: Cityscapes val (the verification list of the preregistration, never read so
            far), clean and with the shift:mixed alterations. It runs only with --apri-verifica (the user's consent)
            and only if the gate on R is passed; otherwise it says so and Cityscapes val stays closed.
  testo     separate confirmation of the per-class text mix frozen on R on 2026-12-09 (explore_text19/assign_*.json):
            one more forward pass per image on the four adverse versions of V and, if stage B ran, on Cityscapes val.
            If the frozen choice is not there the step says so and stops without an error.
  report    report.md / report.json and the block to paste in the thread (CPU, seconds). Works after any step.
Every step resumes where it stopped. Output: $MMHG_HOME/runs/resto_v1.

  python scripts/resto.py sviluppo|conferma|testo|report --config configs/prereg.yaml [--dry-run] [--apri-verifica]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import run as R  # noqa: E402
from mmhg import conventions as CV  # noqa: E402
from mmhg import manifest as M  # noqa: E402
from mmhg import remainder as RM  # noqa: E402

SAVE_EVERY = 20
TEXT_PREFIX = "testo_"


def _now():
    return time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime())


def _sha(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()[:16]


# --------------------------------------------------------------------------- paths, images
def out_dir(cfg) -> Path:
    d = Path(cfg["paths"]["out"]).parent / "resto_v1"
    d = d / "dryrun" if cfg["_dry"] else d
    d.mkdir(parents=True, exist_ok=True)
    return d


def adverse_root(cfg) -> Path:
    return Path(cfg["paths"]["cityscapes_root"]).parent / "cityscape_adverse"


def adverse_path(adv, iid: str, version: str) -> str:
    city, stem = iid.split("/")
    return os.path.join(str(adv), "train", version, city, f"{stem}_leftImg8bit.png")


def set_ids(cfg, m, name: str):
    """Image ids of a set. In a dry run four images of V stand in for Cityscapes val, which stays closed."""
    s = RM.SETS[name]
    if s["split"] == "verification":
        if cfg["_dry"]:
            return R.split_ids(cfg, m, "V")
        return [str(i) for i in json.loads(Path(cfg["paths"]["verification"]).read_text())["ids"]]
    return R.split_ids(cfg, m, s["split"])


class AdverseImages:
    """Map-style dataset of (image id, group, image, 19-class label): V in one Cityscape-Adverse version, with the
    labels of the original image (the edits keep the scene)."""

    def __init__(self, ids, adv, cs_root, lut, version):
        self.ids, self.adv, self.cs_root, self.lut, self.version = list(ids), str(adv), cs_root, lut, version

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, k):
        from PIL import Image
        from mmhg import s2corr_bridge as B
        iid = self.ids[k]
        im = Image.open(adverse_path(self.adv, iid, self.version)).convert("RGB")
        lab = self.lut[np.array(Image.open(B._gt19_path(self.cs_root, iid)), dtype=np.uint8)]
        if (im.height, im.width) != lab.shape:          # predictions must align with the labels
            im = im.resize((lab.shape[1], lab.shape[0]), Image.BILINEAR)
        return iid, M.sequence_of(iid), np.asarray(im), lab


def dataset_of(cfg, name: str, ids, lut):
    s = RM.SETS[name]
    if "adverse" in s:
        return AdverseImages(ids, adverse_root(cfg), cfg["paths"]["cityscapes_root"], lut, s["adverse"])
    return R.EvalImages(ids, cfg["paths"]["cityscapes_root"], cfg["paths"]["cs7_labels"], s["variant"],
                        cfg["utilities"]["shift_seed"], lut=lut)


def loader_of(ds):
    import torch
    nw = R.n_workers()
    return torch.utils.data.DataLoader(ds, batch_size=None, shuffle=False, num_workers=nw, collate_fn=R._keep,
                                       **({"prefetch_factor": 2} if nw > 0 else {}))


def guard_of(cfg, open_val: bool = False):
    """The targets and Cityscape-Adverse's val folder are always closed; Cityscapes val only opens in stage B."""
    from mmhg import s2corr_bridge as B
    from mmhg.guard import SourceOnlyGuard
    roots = list(cfg["paths"]["target_roots"]) + [str(adverse_root(cfg) / "val")]
    if not open_val:
        roots += B.verification_roots(cfg["paths"]["cityscapes_root"])
    return SourceOnlyGuard(roots)


def check_adverse_files(cfg, ids):
    adv = adverse_root(cfg)
    missing = [adverse_path(adv, i, v) for v in RM.ADVERSE for i in ids if not os.path.exists(adverse_path(adv, i, v))]
    if missing:
        sys.exit(f"mancano {len(missing)} immagini di Cityscape-Adverse in {adv} (es. {missing[0]}): sono quelle "
                 "scaricate dal controllo dei pozzi (./pozzi.sh scarica)")


def val_files_missing(cfg):
    """Files of Cityscapes val that stage B will read and that are not on disk. Existence only: nothing is opened.
    None if the verification list itself cannot be read."""
    from mmhg import s2corr_bridge as B
    root = cfg["paths"]["cityscapes_root"]
    try:
        ids = [str(i) for i in json.loads(Path(cfg["paths"]["verification"]).read_text())["ids"]]
    except (OSError, ValueError, KeyError):
        return None
    missing = []
    for i in ids:
        ok = os.path.exists(B.image_path(root, i))
        if ok:
            try:
                B._gt19_path(root, i)
            except FileNotFoundError:
                ok = False
        if not ok:
            missing.append(i)
    return missing


# --------------------------------------------------------------------------- registration before the data
def _any_data(od: Path, skip=()) -> bool:
    for jp in od.glob("*.json"):
        name = jp.name[:-5]
        if name in RM.SETS or (name.startswith(TEXT_PREFIX) and name[len(TEXT_PREFIX):] in RM.SETS):
            if name not in skip and RM.stored_n(od / name) > 0:
                return True
    return False


LABEL = {"rule": "regola", "setup": "impostazione", "scelte_R": "scelte fissate su R"}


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
        print(f"[resto] {LABEL[name]}: cambiata prima di qualsiasi misura che ne dipende; la precedente è in {arch.name}")
    R._write_json(p, {name: payload, "sha": sha, "written_at": _now(), "code": R.git_rev(str(ROOT)), "note": note})
    print(f"[resto] {LABEL[name]}: registrata in {p} ({sha})")
    return sha


def _load_registered(od: Path, name: str) -> dict:
    p = od / f"{name}.json"
    if not p.exists():
        sys.exit(f"manca {p}: lancia prima ./resto.sh sviluppo")
    return json.loads(p.read_text())


def _setup_record(cfg, m, names19, seen, rule_sha) -> dict:
    sets = {}
    for name in RM.SETS:
        try:
            ids = set_ids(cfg, m, name)
        except (OSError, ValueError, KeyError) as e:
            if RM.SETS[name]["stage"] == "A":
                raise
            ids = None                                   # no verification list: stage B cannot run, stage A can
            print(f"[resto] lista di verifica non leggibile ({type(e).__name__}): la fase B non potrà partire")
        sets[name] = {"n": len(ids), "ids_sha": _sha(ids)} if ids is not None else None
    return {"O_sha": R.file_sha256(cfg["base"]["weights"]), "names": names19, "seen": [names19[s] for s in seen],
            "sets": sets, "shift_seed": cfg["utilities"]["shift_seed"], "adverse_root": str(adverse_root(cfg)),
            "rule_sha": rule_sha, "dry_run": cfg["_dry"]}


# --------------------------------------------------------------------------- measurement
def calibrate(cfg, od, name, ids, model, lut, seen, conf_src) -> float:
    """The alignment shift b of a set, computed without labels on RULE['calib_images'] of its images (the source's
    confidence minus theirs, RM.align_shift) and written to calib_<set>.json before the set is measured."""
    from mmhg import s2corr_bridge as B
    cids = RM.calib_ids(ids, RM.RULE["calib_images"])
    key = {"ids_sha": _sha(cids), "conf_src": conf_src}
    cp = od / f"calib_{name}.json"
    if cp.exists():
        saved = json.loads(cp.read_text())
        if saved.get("key") == key:
            return float(saved["b"])
        if RM.stored_n(od / name) > 0:
            sys.exit(f"{cp}: l'allineamento registrato non corrisponde più e {name} ha già immagini misurate: mi fermo")
    hm = np.zeros(RM.NBM, np.int64)
    t0 = time.time()
    for iid, grp, img, lab in loader_of(dataset_of(cfg, name, cids, lut)):
        hm += RM.hist_m(B.scores(model, img), seen)
    b = round(RM.align_shift(hm, conf_src), 4)
    conf = RM.mean_confidence(hm)
    R._write_json(cp, {"key": key, "b": b, "confidence_source": conf_src, "confidence_here": conf,
                       "share_confident_here": RM.frac_confident(hm), "n_images": len(cids), "written_at": _now(),
                       "note": "le etichette non entrano nel calcolo: solo i punteggi della base su queste immagini"})
    print(f"[resto {name}] allineamento su {len(cids)} immagini, senza etichette: confidenza delle viste {conf:.2f} "
          f"contro {conf_src:.2f} su R, b = {b:+.2f} ({time.time() - t0:.0f}s)", flush=True)
    return b


def measure_set(cfg, od, name, ids, model, lut, C, seen, b, meta, prefix="", setup=None):
    """Every image of a set through the model and RM.per_image; resumable. Returns (store, seconds, images done now)."""
    import torch
    from mmhg import s2corr_bridge as B
    st = RM.Store(od / f"{prefix}{name}", C, {**meta, "set": name, "b": float(b), "n_images": len(ids)})
    todo = [i for i in ids if not st.has(i)]
    tag = f"[resto {prefix}{name}]"
    if not todo:
        print(f"{tag} già completo ({len(ids)} immagini)")
        return st, 0.0, 0
    dev = next(model.parameters()).device
    t0 = time.time()
    for n, (iid, grp, img, lab) in enumerate(loader_of(dataset_of(cfg, name, todo, lut))):
        labt = torch.from_numpy(np.ascontiguousarray(lab)).to(dev)
        if setup is not None:
            setup()
        p = B.scores(model, img)
        st.add(iid, grp, RM.per_image(p, labt, seen, b=b))
        del p, labt
        if (n + 1) % SAVE_EVERY == 0:
            st.save()
            print(f"{tag} {len(ids) - len(todo) + n + 1}/{len(ids)} immagini ({time.time() - t0:.0f}s)", flush=True)
    st.save()
    dt = time.time() - t0
    print(f"{tag} {len(ids)}/{len(ids)} immagini ({dt:.0f}s)", flush=True)
    return st, dt, len(todo)


def _complete(od: Path, cfg, m, name: str, prefix: str = "") -> bool:
    try:
        return RM.stored_n(od / f"{prefix}{name}") >= len(set_ids(cfg, m, name)) > 0
    except (OSError, ValueError, KeyError):
        return False


def _estimate(cfg, m, tot_t, tot_n, names, what):
    if cfg["_dry"] and tot_n:
        full = 0
        for k in names:
            try:
                full += len(m["splits"]["V"]) if RM.SETS[k]["split"] == "V" else \
                    len(m["splits"]["R"]) if RM.SETS[k]["split"] == "R" else \
                    len(json.loads(Path(cfg["paths"]["verification"]).read_text())["ids"])
            except (OSError, ValueError, KeyError):
                pass
        print(f"[resto] {tot_t / tot_n:.2f} s per immagine -> {what} su {full} immagini: circa "
              f"{tot_t / tot_n * full / 60:.0f} minuti", flush=True)


def cmd_sviluppo(cfg, a):
    from mmhg import s2corr_bridge as B
    od = out_dir(cfg)
    m = M.load_manifest(cfg["paths"]["manifest"])
    names19, seen = R._c19_names(cfg)
    C = len(names19)
    check_adverse_files(cfg, set_ids(cfg, m, "V"))
    rule_sha = _register(od, "rule", RM.rule_record(), "regola di lettura, scritta prima di leggere qualsiasi immagine")
    setup_sha = _register(od, "setup", _setup_record(cfg, m, names19, seen, rule_sha),
                          "pesi, vocabolario e liste di immagini, scritti prima di leggere qualsiasi immagine")
    meta = {"setup_sha": setup_sha, "arm": "base"}
    miss = val_files_missing(cfg)                    # said now, so that nothing is discovered after an hour of GPU
    if miss is None:
        print(f"[resto] ATTENZIONE: la lista di verifica {cfg['paths']['verification']} non si legge: la fase B "
              "(Cityscapes val) non potrà partire")
    elif miss:
        print(f"[resto] ATTENZIONE: mancano i file di {len(miss)} immagini di Cityscapes val (es. {miss[0]}): la fase B "
              "non potrà partire finché non ci sono")
    lut = B.trainid_lut(names19)
    tot_t, tot_n = 0.0, 0
    with guard_of(cfg):
        model = R.load_model(cfg)
        B.set_vocabulary(model, names19)
        try:
            ids = set_ids(cfg, m, "R")
            st, dt, n = measure_set(cfg, od, "R", ids, model, lut, C, seen, 0.0, meta)
            tot_t += dt; tot_n += n
            choices = RM.choices_on_R(st.arrays(ids), names19, seen)
            _register(od, "scelte_R", choices, "lette su R pulito e fissate prima di ogni altro insieme", skip=("R",))
            g = choices["gate"]
            print(f"[resto] R pulito: base {choices['miou_base_R']:.2f}, resto {choices['miou_rule_R']:.2f}, differenza "
                  f"{g['delta']:+.2f} (soglia per i dati freschi +{g['threshold']:.1f}: "
                  f"{'superata' if g['pass'] else 'non superata'})", flush=True)
            for name in RM.STAGE_A:
                if name == "R":
                    continue
                ids = set_ids(cfg, m, name)
                b = calibrate(cfg, od, name, ids, model, lut, seen, choices["conf_src"])
                _, dt, n = measure_set(cfg, od, name, ids, model, lut, C, seen, b, meta)
                tot_t += dt; tot_n += n
            _estimate(cfg, m, tot_t, tot_n, RM.STAGE_A, "fase A")
        finally:
            B.set_vocabulary(model, R.source_names(cfg))
    print(f"[resto] fase A completa: {od}")


def cmd_conferma(cfg, a):
    from mmhg import s2corr_bridge as B
    od = out_dir(cfg)
    m = M.load_manifest(cfg["paths"]["manifest"])
    names19, seen = R._c19_names(cfg)
    C = len(names19)
    setup_j = _load_registered(od, "setup")
    choices = _load_registered(od, "scelte_R")["scelte_R"]
    if _load_registered(od, "rule")["sha"] != _sha(RM.rule_record()):
        sys.exit("la regola nel codice non è quella registrata prima dei dati: decide l'utente.")
    missing = [k for k in RM.STAGE_A if not _complete(od, cfg, m, k)]
    if missing:
        sys.exit(f"la fase A non è completa (mancano {', '.join(missing)}): lancia prima ./resto.sh sviluppo")
    if not cfg["_dry"]:
        g = choices["gate"]
        if not g["pass"]:
            print(f"[resto] soglia su R non superata ({g['delta']:+.2f} contro +{g['threshold']:.1f}): Cityscapes val "
                  "resta chiusa, la fase B non parte.")
            return
        if not a.apri_verifica:
            sys.exit("la fase B apre Cityscapes val (la lista di verifica della preregistrazione): serve il consenso "
                     "dell'utente, cioè ./resto.sh conferma apri-verifica")
        if setup_j["setup"]["sets"].get("val") is None:
            sys.exit(f"la lista di verifica {cfg['paths']['verification']} non c'era alla registrazione: mi fermo")
        miss = val_files_missing(cfg)
        if miss is None or miss:
            sys.exit("Cityscapes val resta chiusa: " + ("la lista di verifica non si legge" if miss is None else
                     f"mancano i file di {len(miss)} immagini (es. {miss[0]})"))
        for name in RM.STAGE_B:                      # every check comes before the opening is recorded
            if _sha(set_ids(cfg, m, name)) != setup_j["setup"]["sets"][name]["ids_sha"]:
                sys.exit(f"Cityscapes val resta chiusa: la lista di {name} non è quella registrata prima dei dati")
        ap = od / "apertura.json"
        if not ap.exists():
            R._write_json(ap, {"opened_at": _now(), "what": "Cityscapes val (lista di verifica della preregistrazione "
                               "del 6 dicembre), aperta per la regola del resto: un uso diverso da quello preregistrato",
                               "consent": "flag --apri-verifica (scelta dell'utente)", "gate": g,
                               "code": R.git_rev(str(ROOT))})
            print(f"[resto] Cityscapes val aperta adesso: registrato in {ap}")
    else:
        print("DRY-RUN: la fase B usa 4 immagini di V al posto di Cityscapes val, che resta chiusa")
    meta = {"setup_sha": setup_j["sha"], "arm": "base"}
    lut = B.trainid_lut(names19)
    tot_t, tot_n = 0.0, 0
    with guard_of(cfg, open_val=not cfg["_dry"]):
        model = R.load_model(cfg)
        B.set_vocabulary(model, names19)
        try:
            for name in RM.STAGE_B:
                ids = set_ids(cfg, m, name)
                b = calibrate(cfg, od, name, ids, model, lut, seen, choices["conf_src"])
                _, dt, n = measure_set(cfg, od, name, ids, model, lut, C, seen, b, meta)
                tot_t += dt; tot_n += n
            _estimate(cfg, m, tot_t, tot_n, RM.STAGE_B, "fase B")
        finally:
            B.set_vocabulary(model, R.source_names(cfg))
    print(f"[resto] fase B completa: {od}")


def _text_note(od: Path, note):
    p = od / "testo_nota.json"
    if note is None:
        if p.exists():
            p.unlink()
    else:
        R._write_json(p, {"note": note, "written_at": _now()})
        print(f"[resto testo] ATTENZIONE: {note}")


def cmd_testo(cfg, a):
    """The per-class text mix frozen on R on 2026-12-09 (route RULE['text_route'] of explore_text19/assign_*.json),
    measured with the same columns. A missing or foreign frozen choice is a note in the report, never an error."""
    import torch
    from mmhg import s2corr_bridge as B, textside as T
    od = out_dir(cfg)
    m = M.load_manifest(cfg["paths"]["manifest"])
    names19, seen = R._c19_names(cfg)
    C = len(names19)
    setup_j = _load_registered(od, "setup")
    if _load_registered(od, "rule")["sha"] != _sha(RM.rule_record()):
        sys.exit("la regola nel codice non è quella registrata prima dei dati: decide l'utente.")
    sets = [k for k in RM.TEXT_SETS if _complete(od, cfg, m, k)]
    if not sets:
        sys.exit("nessun insieme della regola è completo: lancia prima ./resto.sh sviluppo")
    src = Path(cfg["paths"]["out"]) / "explore_text19"
    asg = {}
    for v in sorted({RM.TEXT_ASSIGN.get(k, "clean") for k in sets}):
        p = src / f"assign_{v.replace(':', '_')}.json"
        if not p.exists():
            return _text_note(od, f"manca {p} (la scelta per classe del testo fissata su R): conferma del testo saltata")
        asg[v] = json.loads(p.read_text())
        route = (asg[v].get("routes") or {}).get(RM.RULE["text_route"])
        if not route or len(route) != C or asg[v].get("classes") != names19:
            return _text_note(od, f"{p}: scelta per classe non leggibile per questo vocabolario: conferma del testo saltata")
    open_val = (not cfg["_dry"]) and (od / "apertura.json").exists()
    if not open_val:
        sets = [k for k in sets if RM.SETS[k]["stage"] == "A" or cfg["_dry"]]
    with guard_of(cfg, open_val=open_val):
        ref = R._text_reference_state(cfg)
        model = R.load_model(cfg)
        B.set_vocabulary(model, names19)
        ti = T.TextInterp(model, ref)
        try:
            if not ti.names:
                return _text_note(od, "il testo della base è uguale a quello pre-addestrato: niente da mescolare")
            fp = ti.fingerprint()
            bad = [v for v, j in asg.items() if (j.get("hashes") or {}).get("text") != fp]
            if bad:
                return _text_note(od, "la scelta per classe del testo era stata fissata con un altro codificatore di "
                                      "testo (impronta diversa): conferma del testo saltata")
            lams = sorted({T.lam_of(e) for j in asg.values() for e in j["routes"][RM.RULE["text_route"]]} | {1.0})
            E = {T.expert_id(l): ti.embeds(names19, l) for l in lams}
            ti.reset()
            pr = B.predictor_of(model)
            own = pr.get_text_embeds(names19, pr.prompt_templates, pr.clip_model, None, cache_key="__mmhg_check")
            pr.cache.pop("__mmhg_check", None)
            dmax = float((own.float() - E["0"].float()).abs().max())
            if dmax > 1e-5:
                sys.exit(f"gli embedding del testo a λ = 1 non sono quelli della base (max {dmax:.2e}): errore di codice")
            lut = B.trainid_lut(names19)
            tot_t, tot_n = 0.0, 0
            for name in sets:
                v = RM.TEXT_ASSIGN.get(name, "clean")
                route = [str(e) for e in asg[v]["routes"][RM.RULE["text_route"]]]
                Em = T.mix(E, route)
                cp = od / f"calib_{name}.json"
                b = float(json.loads(cp.read_text())["b"]) if cp.exists() else 0.0
                meta = {"setup_sha": setup_j["sha"], "arm": "testo", "route": route, "text": fp}
                ids = set_ids(cfg, m, name)
                changed = [f"{names19[c]} {T.lam_of(e):g}" for c, e in enumerate(route) if e != "0"]
                print(f"[resto testo {name}] classi con testo diverso dalla base: {', '.join(changed) or 'nessuna'}", flush=True)
                _, dt, n = measure_set(cfg, od, name, ids, model, lut, C, seen, b, meta, prefix=TEXT_PREFIX,
                                       setup=(lambda Em=Em: ti.inject(Em)))
                ti.reset()
                tot_t += dt; tot_n += n
            _estimate(cfg, m, tot_t, tot_n, sets, "conferma del testo")
            _text_note(od, None)
        finally:
            ti.reset()
            B.set_vocabulary(model, R.source_names(cfg))
            del ref
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    print(f"[resto] conferma del testo completa: {od}")


# --------------------------------------------------------------------------- report
def cross_check_classes19(cfg, name: str, arr: dict, C: int):
    """Read-only code check against the 19-class study of 2026-12-09: the base on the same images (R or V clean,
    same vocabulary) must give the confusion matrices that classi19 stored for its candidate "0"."""
    s = RM.SETS[name]
    if cfg["_dry"] or "adverse" in s or s["split"] not in ("R", "V") or s.get("variant") != "clean":
        return None
    base = Path(cfg["paths"]["out"]) / "explore_classes19" / f"{s['split']}_clean"
    jp, zp = Path(str(base) + ".json"), Path(str(base) + ".npz")
    if not (jp.exists() and zp.exists()):
        return None
    cols = json.loads(jp.read_text()).get("cols", [])
    if "0" not in cols:
        return None
    z = np.load(zp, allow_pickle=False)
    pos19 = {str(i): k for k, i in enumerate(z["ids"])}
    mine = {i: k for k, i in enumerate(arr["ids"])}
    common = [i for i in arr["ids"] if i in pos19]
    if not common or z["cms"].shape[-1] != C:
        return None
    x = z["cms"][[pos19[i] for i in common], cols.index("0")].sum(0)
    y = arr["cms"][[mine[i] for i in common], 0].sum(0)
    moved = int(np.abs(x - y).sum()) // 2
    return {"set": RM.SETS[name]["label"], "images": len(common), "pixels_moved": moved,
            "frac_moved": moved / max(int(x.sum()), 1), "miou_here": CV.miou(y, range(C)),
            "miou_classi19": CV.miou(x, range(C))}


def cmd_report(cfg, a):
    od = out_dir(cfg)
    rj = _load_registered(od, "rule")
    if rj["sha"] != _sha(RM.rule_record()):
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
        sys.exit(f"manca {cj}: R non è ancora stato misurato per intero (./resto.sh sviluppo)")
    choices = json.loads(cj.read_text())["scelte_R"]
    n_boot = 200 if cfg["_dry"] else RM.RULE["n_boot"]
    arrs, summ, warnings, checks = {}, {}, [], []
    for name in RM.SETS:
        if RM.stored_n(od / name) == 0:
            continue
        ids = set_ids(cfg, m, name)
        st = RM.Store(od / name, C, json.loads((od / f"{name}.json").read_text())["meta"])
        if st.meta.get("setup_sha") != sj["sha"]:
            sys.exit(f"{od / name}: misurato con un'altra registrazione ({st.meta.get('setup_sha')} invece di {sj['sha']})")
        have = [i for i in ids if st.has(i)]
        if len(have) < len(ids):
            warnings.append(f"{RM.SETS[name]['label']}: {len(have)} immagini su {len(ids)}, lasciato fuori dal report")
            continue
        arrs[name] = st.arrays(ids)
        summ[name] = RM.summarize(arrs[name], names19, seen, choices, n_boot=n_boot, seed=RM.RULE["seed"])
        cc = cross_check_classes19(cfg, name, arrs[name], C)
        if cc:
            checks.append(cc)
    if "R" not in summ:
        sys.exit("R non è completo: lancia ./resto.sh sviluppo")
    adverse = RM.adverse_mean(arrs, names19, seen, choices, n_boot=n_boot, seed=RM.RULE["seed"])
    stage_b = all(k in summ for k in RM.STAGE_B)
    ver = RM.verdict(summ, adverse, choices, stage_b)
    text = {}
    for name in RM.TEXT_SETS:
        if name not in arrs or RM.stored_n(od / f"{TEXT_PREFIX}{name}") == 0:
            continue
        st = RM.Store(od / f"{TEXT_PREFIX}{name}", C, json.loads((od / f"{TEXT_PREFIX}{name}.json").read_text())["meta"])
        ids = arrs[name]["ids"]
        if not all(st.has(i) for i in ids):
            warnings.append(f"testo, {RM.SETS[name]['label']}: incompleto, lasciato fuori dal report")
            continue
        text[name] = RM.summarize_text(st.arrays(ids), arrs[name], names19, seen, n_boot=n_boot, seed=RM.RULE["seed"])
    tr = RM.text_reading(text)
    opening = json.loads((od / "apertura.json").read_text()) if (od / "apertura.json").exists() else None
    fresh_note = None
    if not stage_b:
        fresh_note = ("Cityscapes val non aperta: la soglia su R non è superata" if not choices["gate"]["pass"] else
                      "Cityscapes val non ancora misurata: la soglia su R è superata, la fase B parte con "
                      "./resto.sh conferma apri-verifica (serve il consenso dell'utente)")
    tn = od / "testo_nota.json"
    meta = {"commit": R.git_rev(str(ROOT))[:10], "O_sha": sj["setup"]["O_sha"], "rule_sha": rj["sha"],
            "banner": R.banner(cfg), "warnings": warnings, "cross_check": checks, "opening": opening,
            "fresh_note": fresh_note, "text_note": json.loads(tn.read_text())["note"] if tn.exists() else None}
    R._write_json(od / "report.json", {"note": "esplorativo, fuori dalla preregistrazione", "verdict": ver,
                                       "text_reading": tr, "summaries": summ, "adverse_mean": adverse, "text": text,
                                       "choices": choices, "meta": meta, "rule": rj["rule"], "written_at": _now()})
    (od / "report.md").write_text(RM.report_md(summ, adverse, ver, text, tr, choices, names19, seen, meta))
    short = RM.short_md(summ, adverse, ver, text, tr, choices, names19, seen, meta)
    (od / "breve.md").write_text(short)
    print("\n===== REPORT (copia da qui)")
    print(short.rstrip())
    print("===== fine del report")
    print(f"questo blocco: {od / 'breve.md'} · report completo: {od / 'report.md'}"
          + (" (prova a secco, non è un risultato)" if cfg["_dry"] else ""))


# --------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["sviluppo", "conferma", "testo", "report"])
    ap.add_argument("--config", default=str(ROOT / "configs" / "prereg.yaml"))
    ap.add_argument("--dry-run", action="store_true", help="4 images per set, into the dryrun folder")
    ap.add_argument("--apri-verifica", action="store_true",
                    help="the user's consent to open Cityscapes val (stage B); without it `conferma` refuses")
    ap.add_argument("--weights", default=None, help=argparse.SUPPRESS)
    a = ap.parse_args()
    cfg = R.load_cfg(a.config, a)
    {"sviluppo": cmd_sviluppo, "conferma": cmd_conferma, "testo": cmd_testo, "report": cmd_report}[a.step](cfg, a)


if __name__ == "__main__":
    main()
