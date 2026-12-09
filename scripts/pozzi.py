#!/usr/bin/env python
"""Sinks under shift ("pozzi"): first check of the bet of 2026-12-09. Exploratory, OUTSIDE the preregistration
of 2026-12-06: it decides nothing there, trains nothing, and writes nothing into runs/prereg_v1.

Steps (./pozzi.sh runs them in this order):
  scarica   download from Hugging Face (dataset naufalso/cityscape-adverse, pinned revision, train folder only) the
            images of V in five versions: original, night, foggy, snow, rainy (446 x 5 files, about 4.4 GB).
            CPU and network only: it can run while the GPU is busy.
  misura    1) rule.json: the reading rule, written before any image of V is read, refused if it changes later;
            2) calibration on the probes P (clean images of T): thresholds, measured block, register neurons
               and random control neurons -> calib.json;
            3) every image of V in every version with four arms (base, cls, zero, rand) -> rows.jsonl.
            GPU, about 40-50 minutes; resumes where it stopped.
  report    report.md and report.json from rows.jsonl (CPU, seconds).

Output: $MMHG_HOME/runs/pozzi_v1. Images: $MMHG_HOME/data/cityscape_adverse/train/<version>/<city>/... .
Cityscapes val is never opened (the guard of run.py blocks it); the val folder of Cityscape-Adverse, made from
Cityscapes val, is never downloaded and is blocked too. See mmhg/sinks.py for the hypothesis and the rule.

  python scripts/pozzi.py scarica|misura|report --config configs/prereg.yaml [--dry-run]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import run as R  # noqa: E402
from mmhg import manifest as M  # noqa: E402
from mmhg import sinks as S  # noqa: E402

REPO = "naufalso/cityscape-adverse"
REVISION = "6bcc583986285eee72ac4b6d48b14d69b9db4949"      # dataset commit of 2025-05-14, read on 2026-12-09
VERSIONS = [S.ORIGINAL] + list(S.CONDITIONS)
MB_PER_FILE = 2.2                                          # measured sizes 1.9-2.4 MB (Cityscapes PNG, 2048x1024)


# --------------------------------------------------------------------------- paths and ids
def out_dir(cfg) -> Path:
    d = Path(cfg["paths"]["out"]).parent / "pozzi_v1"
    d = d / "dryrun" if cfg["_dry"] else d
    d.mkdir(parents=True, exist_ok=True)
    return d


def adverse_root(cfg, a) -> Path:
    return Path(a.adverse_root) if a.adverse_root else Path(cfg["paths"]["cityscapes_root"]).parent / "cityscape_adverse"


def v_ids(cfg):
    from mmhg import s2corr_bridge as B
    m = M.load_manifest(cfg["paths"]["manifest"])
    ids = R.split_ids(cfg, m, "V")
    bad = [i for i in ids if B.cs_split_of(i) != "train"]
    if bad:
        sys.exit(f"V must come from Cityscapes train only; found {bad[:3]}")
    return m, ids


def rel_path(iid: str, version: str) -> str:
    city, stem = iid.split("/")
    return f"train/{version}/{city}/{stem}_leftImg8bit.png"


def items_of(ids):
    """(image, version) pairs, image by image, so that a partial run is still paired."""
    return [(i, v) for i in ids for v in VERSIONS]


def guard_of(cfg, adv: Path):
    """run.py's guard (targets and Cityscapes val) plus Cityscape-Adverse's val folder."""
    from mmhg import s2corr_bridge as B
    from mmhg.guard import SourceOnlyGuard
    return SourceOnlyGuard(list(cfg["paths"]["target_roots"]) + B.verification_roots(cfg["paths"]["cityscapes_root"])
                           + [str(adv / "val")])


def _sha(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()[:12]


def _now():
    return time.strftime("%Y-%m-%d %H:%M:%S")


# --------------------------------------------------------------------------- scarica
def _download_one(rel: str, adv: Path, tries: int = 6):
    """One file into adv/rel. Network errors and rate limits (429) wait and retry; a missing file (404) or an error
    of the local setup (wrong library version, bad argument) fails at once."""
    from huggingface_hub import hf_hub_download
    wait = 15
    for k in range(tries):
        try:
            p = hf_hub_download(repo_id=REPO, repo_type="dataset", filename=rel, revision=REVISION,
                                local_dir=str(adv))
            if os.path.realpath(p) != os.path.realpath(adv / rel) and not (adv / rel).exists():
                (adv / rel).parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(p, adv / rel)
            return None
        except (TypeError, ValueError, ImportError, AttributeError) as e:
            return f"{rel}: {type(e).__name__}: {str(e)[:200]}"
        except Exception as e:  # noqa: BLE001
            code = getattr(getattr(e, "response", None), "status_code", None)
            if code in (401, 403, 404) or k == tries - 1:
                return f"{rel}: {type(e).__name__} {code or ''}: {str(e)[:200]}"
            time.sleep(min(wait, 300))
            wait *= 2


def _png_ok(p: Path) -> bool:
    from PIL import Image
    try:
        with Image.open(p) as im:
            im.verify()
        return True
    except Exception:  # noqa: BLE001
        return False


def cmd_scarica(cfg, a):
    from concurrent.futures import ThreadPoolExecutor, as_completed
    adv = adverse_root(cfg, a)
    _, ids = v_ids(cfg)
    rels = [rel_path(i, v) for i, v in items_of(ids)]
    for r in rels:                                    # only the train folder, only the five versions
        assert r.startswith("train/") and r.split("/")[1] in VERSIONS, r
    missing = [r for r in rels if not ((adv / r).exists() and (adv / r).stat().st_size > 0)]
    print(f"[scarica] {len(rels)} file ({len(ids)} immagini di V x {len(VERSIONS)} versioni), "
          f"{len(rels) - len(missing)} già presenti in {adv}")
    if missing and a.no_download:
        sys.exit(f"mancano {len(missing)} file in {adv} e --no-download è attivo")
    if missing:
        adv.mkdir(parents=True, exist_ok=True)
        need = len(missing) * MB_PER_FILE * 1.2 * 2 ** 20
        free = shutil.disk_usage(adv).free
        if free < need:
            sys.exit(f"spazio libero {free / 2 ** 30:.1f} GB in {adv}, ne servono circa {need / 2 ** 30:.1f}: "
                     "libera spazio e rilancia (riprende da dove si era fermato)")
        print(f"[scarica] scarico {len(missing)} file (circa {len(missing) * MB_PER_FILE / 1024:.1f} GB) da "
              f"huggingface.co/datasets/{REPO} @ {REVISION[:7]}", flush=True)
        t0, done, errors = time.time(), 0, []
        with ThreadPoolExecutor(max_workers=a.workers) as ex:
            futs = [ex.submit(_download_one, r, adv) for r in missing]
            for f in as_completed(futs):
                err = f.result()
                done += 1
                if err:
                    errors.append(err)
                if done % 200 == 0 or done == len(missing):
                    el = time.time() - t0
                    print(f"[scarica] {done}/{len(missing)} ({el / 60:.1f} min, ancora circa "
                          f"{el / done * (len(missing) - done) / 60:.0f} min)", flush=True)
        if errors:
            print("\n".join(errors[:5]))
            sys.exit(f"{len(errors)} file non scaricati: rilancia lo stesso comando (riprende da dove si era fermato)")
    bad = [r for r in rels if not _png_ok(adv / r)]
    if bad:
        for r in bad:
            (adv / r).unlink(missing_ok=True)
        sys.exit(f"{len(bad)} file rovinati (es. {bad[0]}), cancellati: rilancia lo stesso comando")
    size = sum((adv / r).stat().st_size for r in rels)
    R._write_json(adv / "download_v.json", {"repo": REPO, "revision": REVISION, "n_files": len(rels),
                                             "bytes": size, "ids_hash": _sha(ids), "versions": VERSIONS,
                                             "checked_at": _now()})
    print(f"[scarica] completo: {len(rels)} file, {size / 2 ** 30:.2f} GB, tutti leggibili")


# --------------------------------------------------------------------------- misura
class _LazyImages:
    """The probe images, read one at a time (calibrate goes through them twice)."""

    def __init__(self, cs_root, ids):
        self.cs_root, self.ids = cs_root, list(ids)

    def __len__(self):
        return len(self.ids)

    def __iter__(self):
        from PIL import Image
        from mmhg import s2corr_bridge as B
        for iid in self.ids:
            yield np.array(Image.open(B.image_path(self.cs_root, iid)).convert("RGB"))


class AdverseItems:
    """Map-style dataset of (image id, version, image, 19-class label, original size of the image)."""

    def __init__(self, items, adv, cs_root, lut):
        self.items, self.adv, self.cs_root, self.lut = list(items), str(adv), cs_root, lut

    def __len__(self):
        return len(self.items)

    def __getitem__(self, k):
        from PIL import Image
        from mmhg import s2corr_bridge as B
        iid, ver = self.items[k]
        im = Image.open(os.path.join(self.adv, rel_path(iid, ver))).convert("RGB")
        lab = self.lut[np.array(Image.open(B._gt19_path(self.cs_root, iid)), dtype=np.uint8)]
        size = [im.height, im.width]
        if (im.height, im.width) != lab.shape:          # predictions must align with the labels
            im = im.resize((lab.shape[1], lab.shape[0]), Image.BILINEAR)
        return iid, ver, np.asarray(im), lab, size


def _register_rule(od: Path, rule: dict) -> str:
    """rule.json is written before any image of V is read. It may still change while no image of V has been measured
    (the old one is kept aside); once rows.jsonl holds a measurement, a different rule is refused."""
    sha = _sha(rule)
    rp = od / "rule.json"
    if rp.exists():
        old = json.loads(rp.read_text())
        if old["sha"] == sha:
            return sha
        rows = od / "rows.jsonl"
        if rows.exists() and any(x.strip() for x in rows.read_text().splitlines()):
            sys.exit(f"{rp}: la regola registrata ({old['sha']}) è diversa da quella del codice ({sha}) e ci sono già "
                     "immagini di V misurate. Una regola non si cambia dopo i dati: decide l'utente.")
        arch = od / f"rule_superseded_{time.strftime('%Y%m%d_%H%M%S')}.json"
        os.replace(rp, arch)
        print(f"[misura] regola cambiata prima di misurare qualsiasi immagine di V; la precedente è in {arch.name}")
    R._write_json(rp, {"rule": rule, "sha": sha, "written_at": _now(), "code": R.git_rev(str(ROOT)),
                       "note": "scritta prima di leggere qualsiasi immagine di V"})
    print(f"[misura] regola registrata prima dei dati: {rp} ({sha})")
    return sha


def _calib_to_json(c: dict) -> dict:
    return json.loads(json.dumps(c, default=lambda x: x.item() if hasattr(x, "item") else str(x)))


def _calib_from_json(c: dict) -> dict:
    c = dict(c)
    for k in ("median", "tau", "sink_fraction", "peak_over_median", "hookable", "neurons", "control"):
        c[k] = {int(i): v for i, v in (c.get(k) or {}).items()}
    c["lstar"] = int(c["lstar"])
    c["blocks"] = [int(b) for b in c["blocks"]]
    return c


def _read_rows(path: Path, calib_sha: str):
    rows = []
    if not path.exists():
        return rows
    with open(path) as f:
        for n, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError:              # a line cut by an interruption: dropped, recomputed
                print(f"[misura] riga {n + 1} di {path.name} incompleta: la rifaccio")
                continue
            if r.get("calib_sha") != calib_sha:
                sys.exit(f"{path}: righe calcolate con un'altra calibrazione; sposta la cartella {path.parent} "
                         "per ricominciare")
            rows.append(r)
    return rows


def _rewrite_rows(path: Path, rows):
    tmp = path.with_suffix(".tmp")
    with open(tmp, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    os.replace(tmp, path)


def cmd_misura(cfg, a):
    import torch
    from mmhg import s2corr_bridge as B
    od = out_dir(cfg)
    adv = adverse_root(cfg, a)
    rule = dict(S.RULE)
    if a.tau_factor is not None:
        if not cfg["_dry"]:
            sys.exit("--tau-factor vale solo con --dry-run (la soglia fa parte della regola)")
        rule["tau_factor"] = float(a.tau_factor)
    if cfg["_dry"]:
        rule["n_boot"] = 200
    m, ids = v_ids(cfg)
    items = items_of(ids)
    missing = [rel_path(i, v) for i, v in items if not (adv / rel_path(i, v)).exists()]
    if missing:
        sys.exit(f"mancano {len(missing)} immagini in {adv} (es. {missing[0]}): lancia prima ./pozzi.sh scarica")
    rule_sha = _register_rule(od, rule)
    names19, seen = R._c19_names(cfg)
    C = len(names19)
    lut = B.trainid_lut(names19)
    probes = R._probe_ids(cfg, m)
    key = {"base_sha256": R.file_sha256(cfg["base"]["weights"]), "rule_sha": rule_sha, "probes": _sha(probes),
           "vocabulary": _sha(names19)}
    with guard_of(cfg, adv):
        model = R.load_model(cfg)
        B.set_vocabulary(model, names19)
        try:
            cp = od / "calib.json"
            calib = None
            if cp.exists():
                saved = json.loads(cp.read_text())
                if saved.get("key") == key:
                    calib = _calib_from_json(saved["calib"])
                    print(f"[misura] calibrazione già fatta: {cp}")
            if calib is None:
                t0 = time.time()
                geom = S.window_geometry(model)
                calib = S.calibrate(B.predict, model, _LazyImages(cfg["paths"]["cityscapes_root"], probes),
                                    rule["tau_factor"], rule["k_neurons"], seed=0, emerge_share=rule["emerge_share"])
                calib["windows"] = len(geom["coords"]) if geom else None
                R._write_json(cp, {"key": key, "calib": _calib_to_json(calib), "written_at": _now(),
                                   "note": "sonde P (immagini pulite di T): nessuna immagine di V letta"})
                calib = _calib_from_json(json.loads(cp.read_text())["calib"])
                print(f"[misura] calibrazione su {len(probes)} sonde in {time.time() - t0:.0f}s: {cp}")
            calib_sha = _sha(calib)
            ls = calib["lstar"]
            sig = calib["calls_per_forward"]
            first = sig[0][0] if sig and sig[0] else None
            print(f"[misura] blocco l* = {ls} (comparsa al blocco {calib.get('emerge')}), pozzi sul pulito "
                  f"{100 * calib['sink_fraction'][ls]:.2f}% dei token, "
                  f"picco/mediana {calib['peak_over_median'][ls]:.1f}; encoder per immagine (blocco, [finestre, "
                  f"token]): {first}{' e altre forme' if len(sig) > 1 else ''}; finestre ufficiali "
                  f"{calib.get('windows')}")
            print("[misura] pozzi sul pulito per blocco (%): " +
                  " ".join(f"{b}:{100 * calib['sink_fraction'][b]:.2f}" for b in calib["blocks"]))
            has_fix = bool(calib["neurons"])
            print(f"[misura] neuroni registro: {calib['neurons'] or 'nessuno (correzione non applicabile)'}; "
                  f"controllo: {calib['control'] or '-'}")
            arms = ["base"] + (["cls", "zero", "rand"] if has_fix else [])
            rp = od / "rows.jsonl"
            rows = _read_rows(rp, calib_sha)
            done = {(r["id"], r["cond"]) for r in rows}
            _rewrite_rows(rp, rows)                     # drops a line cut by an interruption, if any
            todo = [it for it in items if it not in done]
            print(f"[misura] {len(items) - len(todo)}/{len(items)} già misurate; ne restano {len(todo)} "
                  f"({len(arms)} passate ciascuna)", flush=True)
            if not todo:
                return
            nw = R.n_workers()
            dl = torch.utils.data.DataLoader(AdverseItems(todo, adv, cfg["paths"]["cityscapes_root"], lut),
                                             batch_size=None, shuffle=False, num_workers=nw, collate_fn=R._keep,
                                             **({"prefetch_factor": 2} if nw > 0 else {}))
            t0 = time.time()
            with open(rp, "a") as f:
                for n, (iid, ver, img, lab, size) in enumerate(dl):
                    first = n == 0
                    res = S.measure(B.predict, model, img, lab, C, calib, arms, keep_pred=first)
                    if first:                           # the hooks leave no trace: the base comes back identical
                        again = S.measure(B.predict, model, img, lab, C, calib, ["base"], keep_pred=True)
                        diff = float((again["base"]["_pred"] != res["base"]["_pred"]).mean())
                        for r_ in res.values():
                            r_.pop("_pred", None)
                        print(f"[misura] controllo del codice: base rifatta dopo le correzioni, pixel diversi "
                              f"{100 * diff:.4f}%; correzione cls cambia {100 * res.get('cls', {}).get('changed', 0):.2f}% "
                              f"dei pixel", flush=True)
                        if diff > 1e-4:
                            sys.exit("ERRORE NEL CODICE: dopo le correzioni la base non torna uguale. Mandami le "
                                     "righe qui sopra.")
                    row = {"id": iid, "seq": M.sequence_of(iid), "cond": ver, "size": size, "calib_sha": calib_sha,
                           "arms": {k: {kk: (vv.tolist() if isinstance(vv, np.ndarray) else vv)
                                        for kk, vv in r_.items()} for k, r_ in res.items()}}
                    f.write(json.dumps(row) + "\n")
                    f.flush()
                    if (n + 1) % 50 == 0 or n + 1 == len(todo):
                        el = time.time() - t0
                        print(f"[misura] {len(items) - len(todo) + n + 1}/{len(items)} ({el / 60:.1f} min, "
                              f"ancora circa {el / (n + 1) * (len(todo) - n - 1) / 60:.0f} min)", flush=True)
        finally:
            B.set_vocabulary(model, R.source_names(cfg))
    print(f"[misura] completa: {rp}")


# --------------------------------------------------------------------------- report
def cmd_report(cfg, a):
    od = out_dir(cfg)
    for f in ("rule.json", "calib.json", "rows.jsonl"):
        if not (od / f).exists():
            sys.exit(f"manca {od / f}: lancia prima ./pozzi.sh misura")
    rule = json.loads((od / "rule.json").read_text())["rule"]
    calib = _calib_from_json(json.loads((od / "calib.json").read_text())["calib"])
    rows = _read_rows(od / "rows.jsonl", _sha(calib))
    if not rows:
        sys.exit("nessuna riga misurata")
    _, ids = v_ids(cfg)
    names19, seen = R._c19_names(cfg)
    got = {(r["id"], r["cond"]) for r in rows}
    want = set(items_of(ids))
    incomplete = None if want <= got else f"{len(got & want)} misure su {len(want)}"
    for r in rows:
        for arm in r["arms"].values():
            arm["cm"] = np.asarray(arm["cm"], np.int64)
    has_fix = bool(calib["neurons"])
    res = S.analyse(rows, seen, len(names19), rule, has_fix=has_fix, seed=0)
    sizes = {}
    for v in VERSIONS:
        c = Counter(tuple(r["size"]) for r in rows if r["cond"] == v)
        if c:
            (h, w), k = c.most_common(1)[0]
            sizes[v] = f"{w}x{h}" + ("" if k == sum(c.values()) else f" ({sum(c.values()) - k} diverse)")
    meta = {"base": "S²-Corr ViT-B/16 addestrata su T (CS-7), vocabolario a 19 classi", "tau_factor": rule["tau_factor"],
            "rule_text": rule["text"], "banner": R.banner(cfg), "sizes": sizes, "incomplete": incomplete}
    R._write_json(od / "report.json", {"note": "esplorativo, fuori dalla preregistrazione", "results": res,
                                       "calib": _calib_to_json(calib), "meta": meta, "written_at": _now()})
    md = S.to_markdown(res, calib, meta)
    (od / "report.md").write_text(md)
    short = [x for x in md.rstrip().splitlines() if not x.startswith("Regola fissata prima dei dati")]
    print("\n===== REPORT (copia da qui)")
    print("\n".join(short).rstrip())
    print("===== fine del report")
    print(f"report: {od / 'report.md'}" + (" (prova a secco, non è un risultato)" if cfg["_dry"] else ""))


# --------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["scarica", "misura", "report"])
    ap.add_argument("--config", default=str(ROOT / "configs" / "prereg.yaml"))
    ap.add_argument("--dry-run", action="store_true", help="few images into pozzi_v1/dryrun (not a result)")
    ap.add_argument("--weights", default=None, help=argparse.SUPPRESS)
    ap.add_argument("--adverse-root", default=None, help="folder of Cityscape-Adverse (default next to Cityscapes)")
    ap.add_argument("--no-download", action="store_true", help="the images must already be there")
    ap.add_argument("--workers", type=int, default=8, help="parallel downloads")
    ap.add_argument("--tau-factor", type=float, default=None, help="dry runs only (tests)")
    a = ap.parse_args()
    cfg = R.load_cfg(a.config, a)
    {"scarica": cmd_scarica, "misura": cmd_misura, "report": cmd_report}[a.step](cfg, a)


if __name__ == "__main__":
    main()
