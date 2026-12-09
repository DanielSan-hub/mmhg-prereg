#!/usr/bin/env python
"""Convenzioni: first check of the reformulation of 2026-12-09 (convention completion). Exploratory, OUTSIDE the
preregistration of 2026-12-06: it writes nothing into runs/prereg_v1 and decides nothing there. The idea, the
columns and the reading rule are in mmhg/conventions.py; the user's steps in docs/CONVENZIONI.md.

Steps (./convenzioni.sh runs each in its own process; `prova` = the three of them with --dry-run):
  addestra  the concept base K: the official recipe of the base O (scripts/train_base_T.py: same YAML, split T,
            SEED 0, 20k iterations) with ONE change. The official loss is the binary cross-entropy of the sigmoid
            scores against one-hot targets over ALL pixels, the ignore pixels (12 unseen classes and void in CS-7)
            with all-zero targets; for K those pixels contribute nothing. The normaliser stays the number of
            elements, so a labelled pixel's gradient is exactly the one it has in O. The change is a stand-in for
            torch.nn.functional inside the module of the official loss (MaskedBCE below), installed in this
            process before training. Output $MMHG_HOME/base_T_concetto/model_final.pth, and concetto.json with
            the loss counters (calls, pixels, pixels kept), checked by `misura`.
  misura    1) rule.json (the reading rule of mmhg/conventions.py) and setup.json (hierarchies, sha256 of both
            bases) written before any image of V is read; 2) both bases on every image of V, clean and
            shift:mixed, with the 19-class vocabulary -> per image, confusion matrices of the six columns and
            histograms of the carved-out mass (resumable, per variant).
  report    report.md / report.json and the block to paste in the thread (CPU, seconds).
Cityscapes val and the target datasets are never opened (the guard of run.py).

  python scripts/convenzioni.py addestra --config configs/prereg.yaml [--dry-run]
  python scripts/convenzioni.py misura   --config configs/prereg.yaml [--dry-run]
  python scripts/convenzioni.py report   --config configs/prereg.yaml [--dry-run]
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import importlib
import inspect
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import run as R  # noqa: E402
from mmhg import conventions as CV  # noqa: E402
from mmhg import manifest as M  # noqa: E402

LOSS_MODULE = "s2_corr.s2_corr_model"      # official S2Corr.forward: F.binary_cross_entropy_with_logits(outputs, _targets)
DRY_ITERS = 30
SAVE_EVERY = 20


def _now():
    return time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime())


def _sha(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()[:16]


def _tag(v: str) -> str:
    return v.replace(":", "_")


# --------------------------------------------------------------------------- paths
def out_dir(cfg) -> Path:
    d = Path(cfg["paths"]["out"]).parent / "convenzioni_v1"
    d = d / "dryrun" if cfg["_dry"] else d
    d.mkdir(parents=True, exist_ok=True)
    return d


def concept_dirs(cfg):
    """(local, final) folders of the concept base K, next to those of the base O (never the same)."""
    b = cfg["base"]
    local = Path(b["train_local_out"]).parent / "base_T_concetto_local"
    final = Path(b["train_drive_out"]).parent / "base_T_concetto"
    same = {os.path.realpath(b["train_local_out"]), os.path.realpath(b["train_drive_out"]),
            os.path.realpath(os.path.dirname(b["weights"] or "/nonexistent/x"))}
    if os.path.realpath(local) in same or os.path.realpath(final) in same:
        sys.exit("le cartelle della base concetto coincidono con quelle della base ufficiale: mi fermo")
    return local, final


def concept_weights(cfg) -> Path:
    local, final = concept_dirs(cfg)
    return local / "dryrun" / "model_final.pth" if cfg["_dry"] else final / "model_final.pth"


def marker_path(cfg) -> Path:
    return concept_weights(cfg).parent / "concetto.json"


# --------------------------------------------------------------------------- the masked loss
class MaskedBCE:
    """Stands in for torch.nn.functional inside the module of the official loss. Every attribute is the real one
    except binary_cross_entropy_with_logits, where the pixels whose target row is all zeros (the ignore pixels)
    contribute nothing. Normaliser: the number of elements, as in the official mean, so with no ignore pixel the
    value is the official one and a labelled pixel's gradient never changes."""

    def __init__(self, real):
        self._real = real
        self.calls = 0
        self.pixels = 0
        self.kept = 0

    def __getattr__(self, name):
        return getattr(self._real, name)

    def binary_cross_entropy_with_logits(self, input, target, *args, **kwargs):
        if args or kwargs:
            raise RuntimeError("masked loss: the official loss passes (outputs, targets) only; got more arguments")
        if input.dim() != 4 or tuple(target.shape) != tuple(input.shape):
            raise RuntimeError(f"masked loss: expected [B, H, W, C] outputs and targets, got {tuple(input.shape)} "
                               f"and {tuple(target.shape)}")
        rows = target.detach().sum(-1)
        if bool(((rows != 0) & (rows != 1)).any()):
            raise RuntimeError("masked loss: every target row must be one-hot or all zeros")
        keep = rows > 0
        self.calls += 1
        self.pixels += int(keep.numel())
        self.kept += int(keep.sum())
        if not bool(keep.any()):
            return input.sum() * 0.0
        return self._real.binary_cross_entropy_with_logits(input[keep], target[keep], reduction="sum") / input.numel()


def install_masked_bce(module_name: str = LOSS_MODULE) -> MaskedBCE:
    """Put MaskedBCE in place of `F` in the module of the official loss (imported here if needed)."""
    import torch
    mod = importlib.import_module(module_name)
    cur = getattr(mod, "F", None)
    if isinstance(cur, MaskedBCE):
        return cur
    if cur is not torch.nn.functional:
        raise RuntimeError(f"{module_name}.F is not torch.nn.functional: the official code changed, the masked loss "
                           "cannot be installed")
    n = inspect.getsource(mod).count("binary_cross_entropy_with_logits(")
    if n != 1:
        raise RuntimeError(f"{module_name}: {n} calls of binary_cross_entropy_with_logits, expected exactly one (the loss)")
    proxy = MaskedBCE(cur)
    mod.F = proxy
    return proxy


def remove_masked_bce(module_name: str = LOSS_MODULE):
    """Put the real torch.nn.functional back (after training, in the same process)."""
    mod = sys.modules.get(module_name)
    if mod is not None and isinstance(getattr(mod, "F", None), MaskedBCE):
        mod.F = mod.F._real


def _train_main():
    """scripts/train_base_T.py's main, in THIS process: the masked loss must be installed where training runs."""
    import train_base_T
    train_base_T.main()


def concept_cfg_file(cfg) -> Path:
    """prereg.yaml with the concept base's folders (everything else identical), for train_base_T.py."""
    local, final = concept_dirs(cfg)
    d = {k: v for k, v in copy.deepcopy(cfg).items() if not str(k).startswith("_")}
    d["base"]["train_local_out"] = str(local)
    d["base"]["train_drive_out"] = str(final)
    p = out_dir(cfg) / "config_concetto.yaml"
    p.write_text("# scritto da scripts/convenzioni.py: prereg.yaml con le cartelle della base concetto\n"
                 + yaml.safe_dump(d, sort_keys=False, allow_unicode=True))
    return p


def _read_marker(mk: Path) -> dict:
    return json.loads(mk.read_text()) if mk.exists() else {"sessions": []}


def _write_marker(mk: Path, j: dict):
    mk.parent.mkdir(parents=True, exist_ok=True)
    R._write_json(mk, j)


def check_concept(cfg) -> dict:
    """The concept base exists, was trained by the masked loss (counters > 0, some pixels left out) and its weights
    are those written at the end of training."""
    kw, mk = concept_weights(cfg), marker_path(cfg)
    if not kw.exists():
        sys.exit(f"manca la base concetto {kw}: lancia prima ./convenzioni.sh addestra")
    if not mk.exists():
        sys.exit(f"manca {mk}: la base concetto non risulta addestrata da questo codice (perdita mascherata)")
    j = _read_marker(mk)
    calls = sum(int(s.get("loss_calls", 0)) for s in j["sessions"])
    pix = sum(int(s.get("pixels", 0)) for s in j["sessions"])
    kept = sum(int(s.get("kept", 0)) for s in j["sessions"])
    if calls == 0 or pix == 0:
        sys.exit(f"{mk}: la perdita mascherata non è mai stata chiamata durante l'addestramento: controllo del codice fallito")
    if kept >= pix:
        sys.exit(f"{mk}: la perdita mascherata non ha escluso nessun pixel: controllo del codice fallito")
    sha = R.file_sha256(str(kw))
    if j.get("weights_sha256") != sha:
        sys.exit(f"{mk}: i pesi {kw} non sono quelli scritti alla fine dell'addestramento ({j.get('weights_sha256')})")
    return {"loss_calls": calls, "pixels": pix, "kept": kept, "frac_ignored": 1.0 - kept / pix, "sha": sha,
            "sessions": len(j["sessions"])}


def cmd_addestra(cfg, a):
    kw, mk = concept_weights(cfg), marker_path(cfg)
    if not cfg["_dry"] and kw.exists():
        info = check_concept(cfg)
        print(f"[addestra] base concetto già addestrata: {kw} (pixel esclusi dalla perdita "
              f"{100 * info['frac_ignored']:.1f}%)")
        return
    if cfg["_dry"] and mk.exists():
        mk.unlink()                                     # a dry run always starts from scratch
    cpath = concept_cfg_file(cfg)
    from mmhg import s2corr_bridge as B
    B.add_repo_to_path(cfg["paths"]["s2corr_repo"])
    cwd = os.getcwd()
    os.chdir(cfg["paths"]["s2corr_repo"])               # as train_base_T.py: class json paths are relative to the repo
    try:
        proxy = install_masked_bce(LOSS_MODULE)
    finally:
        os.chdir(cwd)
    loss_module = LOSS_MODULE
    argv = sys.argv
    sys.argv = ["train_base_T.py", "--config", str(cpath)] + (
        ["--dry-run", "--dry-run-iters", str(DRY_ITERS)] if cfg["_dry"] else ["--resume"])
    session = {"start": _now(), "code": R.git_rev(str(ROOT)), "dry_run": cfg["_dry"], "argv": sys.argv[1:]}
    print(f"[addestra] base concetto: ricetta della base ufficiale, perdita senza i pixel ignorati -> {kw.parent}",
          flush=True)
    ok = False
    try:
        with R.guard(cfg):
            _train_main()
        ok = True
    finally:
        sys.argv = argv
        os.chdir(cwd)
        remove_masked_bce(loss_module)
        j = _read_marker(mk)
        session.update({"end": _now(), "completed": bool(ok and kw.exists()), "loss_calls": proxy.calls,
                        "pixels": proxy.pixels, "kept": proxy.kept})
        j["sessions"].append(session)
        j.update({"note": "base concetto K: ricetta di scripts/train_base_T.py, perdita senza i pixel ignorati "
                          "(esplorativo, fuori dalla preregistrazione)",
                  "loss_module": LOSS_MODULE, "official_base_sha256": R.file_sha256(cfg["base"]["weights"])
                  if cfg["base"]["weights"] and os.path.isfile(cfg["base"]["weights"]) else None})
        if ok and kw.exists():
            j["weights_sha256"] = R.file_sha256(str(kw))
        _write_marker(mk, j)
    if not kw.exists():
        sys.exit(f"l'addestramento è finito senza scrivere {kw}")
    info = check_concept(cfg)
    print(f"[addestra] fatto: {kw}; perdita chiamata {proxy.calls} volte in questa sessione, pixel esclusi "
          f"{100 * info['frac_ignored']:.1f}%", flush=True)


# --------------------------------------------------------------------------- registration before the data
def _stores_have_data(od: Path, variants) -> bool:
    for v in variants:
        jp = (od / f"V_{_tag(v)}").with_suffix(".json")
        if jp.exists() and json.loads(jp.read_text()).get("n", 0) > 0:
            return True
    return False


def rule_record() -> dict:
    return {"rule": CV.RULE, "text": CV.RULE_TEXT, "hierarchy": CV.HIERARCHY, "orphans": CV.ORPHANS,
            "rotation": CV.ROTATION, "columns": list(CV.COLUMNS), "nb": CV.NB, "zero": CV.ZERO}


LABEL = {"rule": "regola", "setup": "impostazione (gerarchie e pesi)"}


def _register(od: Path, name: str, payload: dict, variants, note: str) -> str:
    """<name>.json is written before any image of V is read. It may change while no image of V has been measured
    (the old one is kept aside); once a store holds a measurement, a different one is refused."""
    sha = _sha(payload)
    p = od / f"{name}.json"
    if p.exists():
        old = json.loads(p.read_text())
        if old.get("sha") == sha:
            return sha
        if _stores_have_data(od, variants):
            sys.exit(f"{p}: quanto registrato ({old.get('sha')}) è diverso da quello di adesso ({sha}) e ci sono già "
                     "immagini di V misurate. Non si cambia dopo i dati: decide l'utente.")
        arch = od / f"{name}_superseded_{time.strftime('%Y%m%d_%H%M%S')}.json"
        os.replace(p, arch)
        print(f"[misura] {LABEL[name]}: cambiata prima di misurare qualsiasi immagine di V; la precedente è in {arch.name}")
    R._write_json(p, {name: payload, "sha": sha, "written_at": _now(), "code": R.git_rev(str(ROOT)), "note": note})
    print(f"[misura] {LABEL[name]}: registrata prima dei dati in {p} ({sha})")
    return sha


def _names_of(h, names):
    return {names[int(p)]: [names[int(c)] for c in ch] for p, ch in sorted(h.items())}


def _variants(cfg):
    vs = list(cfg["utilities"]["variants"])
    for v in (CV.RULE["main_variant"], CV.RULE["transfer_variant"]):
        if v not in vs:
            sys.exit(f"la variante {v} della regola non è tra utilities.variants della config")
    return [CV.RULE["main_variant"], CV.RULE["transfer_variant"]]


# --------------------------------------------------------------------------- measurement
def _measure_variant(cfg, od, v, ids, O, K, lut, C, hiers, hist_parents, meta):
    import torch
    from mmhg import s2corr_bridge as B
    st = CV.Store(od / f"V_{_tag(v)}", C, len(hist_parents), meta)
    todo = [i for i in ids if not st.has(i)]
    tag = f"[misura V {v}]"
    if not todo:
        print(f"{tag} già completo ({len(ids)} immagini)")
        return 0.0, 0
    ds = R.EvalImages(todo, cfg["paths"]["cityscapes_root"], cfg["paths"]["cs7_labels"], v,
                      cfg["utilities"]["shift_seed"], lut=lut)
    nw = R.n_workers()
    dl = torch.utils.data.DataLoader(ds, batch_size=None, shuffle=False, num_workers=nw, collate_fn=R._keep,
                                     **({"prefetch_factor": 2} if nw > 0 else {}))
    dev = next(O.parameters()).device
    t0 = time.time()
    for n, (iid, grp, img, lab) in enumerate(dl):
        labt = torch.from_numpy(np.ascontiguousarray(lab)).to(dev)
        q = B.scores(O, img)
        k = B.scores(K, img)
        cms, hist = CV.per_image(q, k, labt, hiers, hist_parents, C)
        st.add(iid, grp, cms, hist)
        del q, k, labt
        if (n + 1) % SAVE_EVERY == 0:
            st.save()
            print(f"{tag} {len(ids) - len(todo) + n + 1}/{len(ids)} immagini ({time.time() - t0:.0f}s)", flush=True)
    st.save()
    dt = time.time() - t0
    print(f"{tag} {len(ids)}/{len(ids)} immagini ({dt:.0f}s)", flush=True)
    return dt, len(todo)


def cmd_misura(cfg, a):
    from mmhg import s2corr_bridge as B
    od = out_dir(cfg)
    variants = _variants(cfg)
    m = M.load_manifest(cfg["paths"]["manifest"])
    names19, seen = R._c19_names(cfg)
    C = len(names19)
    hier = CV.hierarchy_indices(names19)
    rot = CV.rotated(hier, names19)
    hist_parents = sorted(hier)
    concept = check_concept(cfg)
    o_sha = R.file_sha256(cfg["base"]["weights"])
    if o_sha == concept["sha"]:
        sys.exit("la base concetto ha gli stessi pesi della base ufficiale: controllo del codice fallito")
    rule_sha = _register(od, "rule", rule_record(), variants, "regola di lettura, scritta prima di leggere qualsiasi "
                                                              "immagine di V")
    ids = R.split_ids(cfg, m, "V")
    cfg_k = copy.deepcopy(cfg)
    cfg_k["base"]["weights"] = str(concept_weights(cfg))
    with R.guard(cfg):
        O = R.load_model(cfg)
        K = R.load_model(cfg_k)
        try:
            for mod in (O, K):
                B.set_vocabulary(mod, names19)
            emb = B.fixed_text_embeddings(O, names19).float().cpu().numpy()
            txt = CV.text_hierarchy(names19, seen, emb)
            hn = {"CC": _names_of(hier, names19), "CC_testo": _names_of(txt, names19),
                  "CC_scambiato": _names_of(rot, names19)}
            setup = {"O_sha": o_sha, "K_sha": concept["sha"], "rule_sha": rule_sha, "names": names19,
                     "seen": [names19[s] for s in seen], "hierarchies": hn,
                     "hist_parents": [names19[s] for s in hist_parents], "ids_sha": _sha(ids), "n_images": len(ids),
                     "variants": variants, "shift_seed": cfg["utilities"]["shift_seed"],
                     "concept": {k: concept[k] for k in ("loss_calls", "pixels", "kept", "frac_ignored")}}
            setup_sha = _register(od, "setup", setup, variants,
                                  "gerarchie (anche quella dal testo della base O) e pesi, scritti prima di leggere "
                                  "qualsiasi immagine di V")
            print("[misura] gerarchia dal testo (senza etichette): " +
                  "; ".join(f"{p} → {', '.join(ch)}" for p, ch in hn["CC_testo"].items()), flush=True)
            hiers = {"CC": hier, "CC_testo": txt, "CC_scambiato": rot}
            lut = B.trainid_lut(names19)
            tot_t, tot_n = 0.0, 0
            for v in variants:
                meta = {"variant": v, "setup_sha": setup_sha, "hist_parents": hist_parents, "names": names19}
                dt, n = _measure_variant(cfg, od, v, ids, O, K, lut, C, hiers, hist_parents, meta)
                tot_t += dt; tot_n += n
            if cfg["_dry"] and tot_n:
                full = len(m["splits"]["V"]) * len(variants)
                print(f"[misura] {tot_t / tot_n:.2f} s per immagine (due basi) -> misura completa su {full} immagini: "
                      f"circa {tot_t / tot_n * full / 60:.0f} minuti", flush=True)
        finally:
            for mod in (O, K):
                B.set_vocabulary(mod, R.source_names(cfg))
    print(f"[misura] completa: {od}")


# --------------------------------------------------------------------------- report
def _base_summary(folder: Path) -> dict:
    try:
        s = json.loads((folder / "base_T_summary.json").read_text())
    except (OSError, ValueError):
        return {}
    ev = s.get("final_eval_V") or {}
    miou = None
    if isinstance(ev, dict):
        miou = (ev.get("sem_seg") or {}).get("mIoU") if isinstance(ev.get("sem_seg"), dict) else ev.get("mIoU")
    return {"iterations": s.get("iterations"), "miou7_V": miou}


def cross_check_classes19(cfg, variant: str, arr: dict, C: int):
    """Read-only code check against the 19-class study of the same night: the base O on the same images of V, same
    vocabulary and shift seed, must give the confusion matrices that classi19 stored for its candidate "0"."""
    base = Path(cfg["paths"]["out"]) / "explore_classes19" / f"V_{_tag(variant)}"
    jp, zp = Path(str(base) + ".json"), Path(str(base) + ".npz")
    if cfg["_dry"] or not (jp.exists() and zp.exists()):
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
    a = z["cms"][[pos19[i] for i in common], cols.index("0")].sum(0)
    b = arr["cms"][[mine[i] for i in common], CV.COLUMNS.index("O")].sum(0)
    moved = int(np.abs(a - b).sum()) // 2
    return {"variant": variant, "images": len(common), "pixels_moved": moved, "frac_moved": moved / max(int(a.sum()), 1),
            "miou_O": CV.miou(b, range(C)), "miou_classi19": CV.miou(a, range(C))}


def cmd_report(cfg, a):
    od = out_dir(cfg)
    variants = _variants(cfg)
    for f in ("rule.json", "setup.json"):
        if not (od / f).exists():
            sys.exit(f"manca {od / f}: lancia prima ./convenzioni.sh misura")
    rj = json.loads((od / "rule.json").read_text())
    if rj["sha"] != _sha(rule_record()):
        sys.exit("la regola nel codice non è quella registrata prima dei dati: il report si legge solo con la regola "
                 f"registrata ({rj['sha']}). Decide l'utente.")
    sj = json.loads((od / "setup.json").read_text())
    setup = sj["setup"]
    names19, seen = R._c19_names(cfg)
    if setup["names"] != names19:
        sys.exit("il vocabolario della config non è quello della misura")
    m = M.load_manifest(cfg["paths"]["manifest"])
    ids = R.split_ids(cfg, m, "V")
    summ, incomplete, checks = {}, [], []
    for v in variants:
        p = od / f"V_{_tag(v)}"
        if not p.with_suffix(".json").exists():
            sys.exit(f"manca {p.with_suffix('.json')}: lancia prima ./convenzioni.sh misura")
        meta = json.loads(p.with_suffix(".json").read_text())["meta"]
        if meta.get("setup_sha") != sj["sha"]:
            sys.exit(f"{p}: misurato con un'altra registrazione ({meta.get('setup_sha')} invece di {sj['sha']})")
        st = CV.Store(p, len(names19), len(meta["hist_parents"]), meta)
        have = [i for i in ids if st.has(i)]
        if len(have) < len(ids):
            incomplete.append(f"{v}: {len(have)} immagini su {len(ids)}")
        if not have:
            sys.exit(f"{p}: nessuna immagine misurata")
        arr = st.arrays(have)
        summ[v] = CV.summarize(arr, names19, seen, meta["hist_parents"], n_boot=CV.RULE["n_boot"], seed=CV.RULE["seed"])
        cc = cross_check_classes19(cfg, v, arr, len(names19))
        if cc:
            checks.append(cc)
    ver = CV.verdict(summ[variants[0]], summ[variants[1]])
    bo = _base_summary(Path(cfg["base"]["weights"]).parent)
    bk = _base_summary(concept_weights(cfg).parent)
    meta = {"commit": R.git_rev(str(ROOT))[:10], "O_sha": setup["O_sha"], "K_sha": setup["K_sha"],
            "rule_sha": rj["sha"], "frac_ignored": setup["concept"]["frac_ignored"], "base_O": bo, "base_K": bk,
            "hierarchies": setup["hierarchies"], "incomplete": incomplete, "banner": R.banner(cfg),
            "cross_check": checks}
    if bo.get("iterations") and bk.get("iterations") and bo["iterations"] != bk["iterations"]:
        meta["warning"] = f"iterazioni diverse: O {bo['iterations']}, K {bk['iterations']}"
    R._write_json(od / "report.json", {"note": "esplorativo, fuori dalla preregistrazione", "verdict": ver,
                                       "summaries": summ, "meta": meta, "rule": rj["rule"], "written_at": _now()})
    md = CV.report_md(summ, ver, names19, seen, meta)
    (od / "report.md").write_text(md)
    print("\n===== REPORT (copia da qui)")
    print(CV.short_md(summ, ver, names19, seen, meta).rstrip())
    print("===== fine del report")
    print(f"report completo: {od / 'report.md'}" + (" (prova a secco, non è un risultato)" if cfg["_dry"] else ""))


# --------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["addestra", "misura", "report"])
    ap.add_argument("--config", default=str(ROOT / "configs" / "prereg.yaml"))
    ap.add_argument("--dry-run", action="store_true", help="30 iterations / 4 images of V, into dryrun folders")
    ap.add_argument("--weights", default=None, help=argparse.SUPPRESS)
    a = ap.parse_args()
    cfg = R.load_cfg(a.config, a)
    {"addestra": cmd_addestra, "misura": cmd_misura, "report": cmd_report}[a.step](cfg, a)


if __name__ == "__main__":
    main()
