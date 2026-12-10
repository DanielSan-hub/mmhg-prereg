#!/usr/bin/env python
"""Steps of the visibility check «sapere quando non si vede» (called by ./visibilita.sh). Exploratory, outside the
preregistration: writes only under runs/visibilita_v1, never runs/prereg_v1, never opens Cityscapes val.

  dati     CPU: finds ACDC (zips as downloaded, or extracted folders), fixes groups and halves of val, runs the two
           data checks of the rule (masks present, unreadable share), gets the ViT-L weights
  misura   GPU: registers the rule, builds the model, code check, reproduction on ACDC train (the paper's ACDC-19),
           calibration of the bins on ACDC train, measurement of ACDC val (resumable), then `analisi`
  analisi  CPU: selection on one half and judgement on the other, bootstrap, decision; prints the report block
  report   prints the last report again
  stato    what is done
Every threshold is in configs/visibilita.yaml (section `regola`), fixed before any data.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mmhg import visibility as V  # noqa: E402
from mmhg.config import load_yaml  # noqa: E402


def say(msg: str) -> None:
    print(msg, flush=True)


def git_commit() -> str:
    r = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"], capture_output=True, text=True)
    return r.stdout.strip() or "sconosciuto"


def out_dir(cfg) -> Path:
    out = Path(cfg["paths"]["out"])
    if "prereg_v1" in str(out):
        raise SystemExit("Il controllo visibilità non scrive mai in runs/prereg_v1.")
    return out


def rule_hash(cfg) -> str:
    keys = ("regola", "indizi", "analisi", "dati", "calibrazione", "riproduzione")
    core = {k: cfg[k] for k in keys}
    core["scelta"] = cfg["model"]["scelta"]
    core["frasi"] = V.PHRASES
    core["cues"] = V.CUES
    return V.sha12(core)


def cue_hash(cfg) -> str:
    return V.sha12({"indizi": cfg["indizi"], "frasi": V.PHRASES, "cues": V.CUES})


def workers_of(cfg) -> int:
    w = os.environ.get("VISIBILITA_WORKERS") or str(cfg.get("misura", {}).get("workers", "auto"))
    return max(0, min(6, (os.cpu_count() or 2) - 2)) if w == "auto" else int(w)


def bank_path(cfg) -> Path:
    p = Path(cfg["paths"]["banca"])
    return p if p.is_absolute() else ROOT / p


# ------------------------------------------------------------------ dati
def _import_gdown(tools: Path):
    """gdown from the environment if present, else installed into its own folder (MMHG_HOME/tools/gdown) and put
    at the END of sys.path: the packages of the run environment are never upgraded or shadowed."""
    try:
        import gdown
        return gdown
    except ImportError:
        pass
    if not (tools / "gdown").is_dir():
        say("  installo gdown in una cartella a parte (l'ambiente delle run non cambia)")
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--target", str(tools), "gdown"], check=False)
    if str(tools) not in sys.path:
        sys.path.append(str(tools))
    import gdown
    return gdown


def ensure_vitl_weights(cfg, zips: str) -> dict:
    """The two ViT-L files, at the same paths as the per-domain study (downloaded once for both)."""
    m = cfg["model"]["vitl"]
    out = {}
    eva = Path(m["eva_weights"])
    if not eva.is_file() or eva.stat().st_size < 100 << 20:
        say("Pesi EVA02-CLIP-L (Hugging Face, QuanSun/EVA-CLIP): scarico...")
        try:
            from huggingface_hub import hf_hub_download
            hf_hub_download("QuanSun/EVA-CLIP", eva.name, local_dir=str(eva.parent))
        except Exception as e:  # noqa: BLE001
            say(f"  non riuscito: {e}")
    out["eva"] = eva.is_file() and eva.stat().st_size >= 100 << 20
    ck = Path(m["checkpoint"])
    if not ck.is_file() or ck.stat().st_size < 100 << 20:
        local = [p for p in Path(zips).rglob("*.pth") if p.stat().st_size >= 100 << 20] if Path(zips).exists() else []
        if local:
            say(f"Checkpoint trovato nella cartella dei download: {local[0].name}")
            ck.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(local[0], ck)
        else:
            say("Checkpoint ufficiale S²-Corr ViT-L CS-7 (Google Drive): scarico...")
            try:
                gdown = _import_gdown(ck.parent.parent / "tools" / "gdown")
                ck.parent.mkdir(parents=True, exist_ok=True)
                gdown.download(id=m["checkpoint_drive_id"], output=str(ck), quiet=True)
            except Exception as e:  # noqa: BLE001
                say(f"  non riuscito: {e}")
    out["checkpoint"] = ck.is_file() and ck.stat().st_size >= 100 << 20
    return out


def write_json(p: Path, obj) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, ensure_ascii=False))
    tmp.replace(p)


def sospeso_report(cfg, data: dict, reg: dict) -> int:
    dec = V.decide(None, cfg["regola"], data)
    text = V.short_report(None, dec, data, {}, reg)
    out = out_dir(cfg)
    (out / "analisi").mkdir(parents=True, exist_ok=True)
    (out / "analisi" / "report.md").write_text(text + "\n")
    print_block(text)
    return 0


def print_block(text: str) -> None:
    say("=" * 30 + " REPORT (copia da qui) " + "=" * 30)
    say(text)
    say("=" * 31 + " fine del report " + "=" * 31)


def cmd_dati(cfg) -> int:
    zips = os.environ.get("VISIBILITA_ZIP") or cfg["paths"]["zips"]
    out = out_dir(cfg)
    say(f"Cerco ACDC in {zips}")
    found, notes = V.scan(zips)
    for n in notes:
        say(f"  {n}")
    fv, ft = found["val"], found["train"]
    say(f"  val: {len(fv['image'])} immagini, {len(fv['label'])} etichette, {len(fv['inv'])} maschere · "
        f"train: {len(ft['image'])} immagini, {len(ft['label'])} etichette")
    if not fv["image"] or not fv["label"] or not ft["image"] or not ft["label"]:
        say("Mancano file di ACDC. Servono rgb_anon_trainvaltest.zip (immagini) e gt_trainval.zip (etichette e maschere) "
            "da https://acdc.vision.ee.ethz.ch/download, nella cartella ~/dati_domini (o VISIBILITA_ZIP=/percorso). "
            "Poi rilancia ./visibilita.sh")
        return 1
    man = V.build_manifest(found, cfg["dati"])
    say("Verifiche sui dati (leggo etichette e maschere di val, circa un minuto)")
    r = cfg["regola"]
    data = V.check_data(man, cfg["dati"]["attese"], cfg["dati"]["attese_train"], r["inv_min"], r["inv_max"], log=say)
    mp = out / "manifest.json"
    old = json.loads(mp.read_text()) if mp.exists() else None
    if old is not None and old["hash"] != man["hash"] and (out / "registrazione.json").exists():
        raise SystemExit("Il manifest è cambiato dopo la registrazione della regola (file di ACDC diversi?). Mandami questa riga.")
    write_json(mp, man)
    write_json(out / "dati.json", data)
    hv = {h: {c: sum(1 for it in man["val"] if it["half"] == h and it["condition"] == c) for c in V.CONDITIONS} for h in "AB"}
    say(f"  manifest {man['hash']} · metà A " + "/".join(str(hv["A"][c]) for c in V.CONDITIONS) + " · metà B "
        + "/".join(str(hv["B"][c]) for c in V.CONDITIONS) + f" (nebbia/notte/pioggia/neve), {len({it['group'] for it in man['val']})} gruppi")
    if "invalid_fraction" in data:
        say(f"  zone illeggibili: {data['invalid_fraction']:.2%} dei pixel con etichetta · maschere {', '.join(data['inv_suffixes'])}")
    if not data["ok"]:
        if data.get("sospeso"):
            say(f"Verifica sui dati non passata: {data['reason']}. Per la regola l'esito è SOSPESO e nessun numero viene letto.")
            sospeso_report(cfg, data, {"git_commit": git_commit(), "rule_hash": rule_hash(cfg)})
            return 2
        say(f"Dati non completi: {data['reason']}")
        return 1
    if cfg["model"]["scelta"] == "vitb":
        say("PRONTO (modello: il nostro ViT-B): prossimo passo ./visibilita.sh misura")
        return 0
    w = ensure_vitl_weights(cfg, zips)
    say(f"Pesi EVA02-CLIP-L: {'OK' if w['eva'] else 'MANCANO'} · checkpoint ufficiale ViT-L: {'OK' if w['checkpoint'] else 'MANCA'}")
    if not (w["eva"] and w["checkpoint"]):
        say("  Se Google Drive rifiuta il download: aprilo dal README di S²-Corr (CS-7 trained checkpoint), scaricalo sul PC "
            "e copialo in ~/dati_domini; poi rilancia ./visibilita.sh")
        return 1
    say("PRONTO: prossimo passo ./visibilita.sh misura (sulla GPU, dentro tmux)")
    return 0


# ------------------------------------------------------------------ misura
def registration(cfg, man: dict) -> dict:
    """Rule, manifest and halves recorded BEFORE the first model output on ACDC val; later runs must match."""
    out = out_dir(cfg)
    p = out / "registrazione.json"
    core = {"rule_hash": rule_hash(cfg), "manifest_hash": man["hash"], "halves_hash": man["halves_hash"]}
    if p.exists():
        old = json.loads(p.read_text())
        diff = [k for k in core if old.get(k) != core[k]]
        if diff:
            raise SystemExit(f"La registrazione del {old.get('created')} non corrisponde più ({', '.join(diff)}): regola o "
                             "dati sono cambiati dopo l'inizio della misura. Mandami questa riga.")
        return old
    hv = {h: {c: sum(1 for it in man["val"] if it["half"] == h and it["condition"] == c) for c in V.CONDITIONS} for h in "AB"}
    reg = dict(core, created=time.strftime("%Y-%m-%d %H:%M"), git_commit=git_commit(), rule=cfg["regola"],
               rule_text=V.rule_text(cfg["regola"], int(cfg["analisi"]["bootstrap"])), halves_counts=hv)
    write_json(p, reg)
    return reg


def update_registration(cfg, **kw) -> dict:
    p = out_dir(cfg) / "registrazione.json"
    reg = json.loads(p.read_text())
    reg.update(kw)
    write_json(p, reg)
    return reg


def _check(runner, VM, cfg, man, workers: int) -> dict:
    """Code check on two calibration images of ACDC train (with their labels: train only)."""
    items = V.calibration_items(man["train"], 1)[:2]
    ds = VM.Images(items, runner.info["min_size_test"], runner.info["max_size_test"], True, True, False, cfg["indizi"])
    samples = [ds[i] for i in range(len(ds))]
    for s in samples:
        if "error" in s:
            raise SystemExit(f"Controllo del codice: {s['id']}: {s['error']}")
    chk = VM.code_check(runner, samples, cfg["indizi"], int(cfg["calibrazione"]["bin"]))
    write_json(out_dir(cfg) / f"controllo_codice_{runner.info['name']}.json", chk)
    w = chk["worst"]
    say(f"Controllo del codice ({runner.info['name']}): {'OK' if chk['ok'] else 'NON PASSATO'} · uscita ricostruita dalle "
        f"finestre {w['tail']:.1e}, ripetizione {w['repeat']:.1e}, "
        f"testo {'non confrontabile' if w['emb'] != w['emb'] else format(w['emb'], '.1e')}, griglia {chk['rows'][0]['grid']} "
        f"in {chk['rows'][0]['windows']} finestre, indizi finiti {'sì' if chk['cues_finite'] else 'NO'}, "
        f"istogrammi {'sì' if chk['hist_ok'] else 'NO'}")
    if not chk["ok"]:
        raise SystemExit(f"Mi fermo prima di misurare. Dettagli in {out_dir(cfg)}/controllo_codice_{runner.info['name']}.json: "
                         "mandami queste righe.")
    return chk


def _text(runner, cfg, bank: list) -> dict:
    t0 = time.time()
    tinfo = runner.prepare_text(V.PHRASES, bank, cache=out_dir(cfg) / "testo")
    runner.text_info = tinfo
    say(f"Testo pronto ({time.time() - t0:.0f} s): {tinfo['n_classi']} classi, {tinfo['n_frasi']} frasi, "
        f"banco di {tinfo['n_banca']} nomi")
    return tinfo


def choose_model(cfg, man: dict, workers: int, bank: list, max_train=None):
    """ViT-L if it reproduces the published ACDC mIoU (or if forced), else our ViT-B. Returns (runner, model line dict).
    The text side (classes, phrases, name bank) is prepared before the code check, which runs every cue."""
    import torch
    from mmhg import visibility_model as VM

    m = cfg["model"]
    scelta = m["scelta"]
    out = out_dir(cfg)
    notes = []
    have_l = all(os.path.isfile(m["vitl"][k]) for k in ("eva_weights", "checkpoint"))
    if scelta in ("auto", "vitl"):
        if not have_l:
            if scelta == "vitl":
                raise SystemExit("Mancano i pesi del ViT-L: lancia ./visibilita.sh dati")
            notes.append("ViT-L non disponibile (pesi mancanti)")
        else:
            t0 = time.time()
            model, info = VM.build_vitl(cfg)
            runner = VM.Runner(model, info)
            say(f"S²-Corr ViT-L ufficiale caricato ({time.time() - t0:.0f} s, {info['tag']})")
            _text(runner, cfg, bank)
            _check(runner, VM, cfg, man, workers)
            train = man["train"] if max_train is None else man["train"][:max_train]
            say(f"Riproduzione su ACDC train ({len(train)} immagini; pubblicato {cfg['riproduzione']['riferimento']})")
            rep = VM.reproduce(runner, train, out, workers, log=say)
            ok = abs(rep["miou"] - float(cfg["riproduzione"]["riferimento"])) <= float(cfg["riproduzione"]["tolleranza"])
            rep.update(ok=ok, tag=info["tag"])
            write_json(out / "riproduzione.json", rep)
            say(f"  mIoU-19 su ACDC train {rep['miou']:.1f} (pubblicato {cfg['riproduzione']['riferimento']}, tolleranza "
                f"{cfg['riproduzione']['tolleranza']}): {'riprodotto' if ok else 'NON riprodotto'}")
            line = (f"S²-Corr ViT-L ufficiale (CS-7) · mIoU ACDC train {rep['miou']:.1f}, pubblicato "
                    f"{cfg['riproduzione']['riferimento']}: {'riprodotto' if ok else 'non riprodotto'}")
            if ok or scelta == "vitl":
                return runner, {"name": "vitl", "tag": info["tag"], "line": line, "repro": rep["miou"]}
            notes.append(f"ViT-L: mIoU {rep['miou']:.1f} su ACDC train, fuori tolleranza")
            runner.clip.encode_dense = runner._orig_encode
            del runner, model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    model, info = VM.build_vitb(cfg, ROOT)
    runner = VM.Runner(model, info)
    say(f"Uso il nostro ViT-B ({info['tag']}): " + "; ".join(notes or ["scelto nel file di configurazione"]))
    _text(runner, cfg, bank)
    _check(runner, VM, cfg, man, workers)
    line = "il nostro ViT-B (base della preregistrazione) · " + "; ".join(notes or ["scelto nel file di configurazione"])
    return runner, {"name": "vitb", "tag": info["tag"], "line": line}


def load_manifest_and_data(cfg):
    out = out_dir(cfg)
    mp, dp = out / "manifest.json", out / "dati.json"
    if not mp.exists() or not dp.exists():
        raise SystemExit("Manca il manifest: lancia prima ./visibilita.sh dati")
    return json.loads(mp.read_text()), json.loads(dp.read_text())


def cmd_misura(cfg, max_train=None) -> int:
    import torch
    from mmhg import visibility_model as VM

    man, data = load_manifest_and_data(cfg)
    if not data["ok"]:
        if data.get("sospeso"):
            say(f"Verifica sui dati non passata ({data['reason']}): SOSPESO, nessuna misura.")
            return sospeso_report(cfg, data, {"git_commit": git_commit(), "rule_hash": rule_hash(cfg)})
        raise SystemExit(f"Dati non completi ({data['reason']}): rilancia ./visibilita.sh dati")
    if cfg["model"].get("device", "cuda") == "cuda" and not torch.cuda.is_available():
        raise SystemExit("Nessuna GPU visibile da torch.")
    out = out_dir(cfg)
    reg = registration(cfg, man)
    say(f"Registrazione: regola {reg['rule_hash']}, manifest {reg['manifest_hash']}, del {reg['created']}")
    workers = workers_of(cfg)
    t0 = time.time()
    bank, binfo = V.bank_names(str(bank_path(cfg)))
    say(f"Banco dei nomi (indizio 8): {binfo['n']} nomi ({', '.join(f'{k} {v}' for k, v in binfo['per_fonte'].items())}; "
        f"tolti {binfo['esclusi_vocabolario']} per il vocabolario e {binfo['doppioni']} doppioni)")
    runner, minfo = choose_model(cfg, man, workers, bank, max_train)
    tinfo = runner.text_info
    n_bins = int(cfg["calibrazione"]["bin"])
    cal_items = V.calibration_items(man["train"], int(cfg["calibrazione"]["immagini_per_condizione"]))
    cal_meta = {"model": minfo["tag"], "cues": cue_hash(cfg), "bins": n_bins, "bank": binfo["hash"],
                "items": [it["id"] for it in cal_items], "per_image": int(cfg["calibrazione"]["pixel_per_immagine"])}
    cp = out / "bordi.json"
    cal = json.loads(cp.read_text()) if cp.exists() else None
    if cal is None or cal.get("meta") != cal_meta:
        say(f"Calibrazione dei bin su {len(cal_items)} immagini di ACDC train (etichette non lette)")
        cal = VM.calibrate(runner, cal_items, cfg["indizi"], n_bins, int(cfg["calibrazione"]["pixel_per_immagine"]),
                           workers, log=say)
        cal["meta"] = cal_meta
        write_json(cp, cal)
    val_meta = {"model": minfo["tag"], "edges": cal["hash"], "cues": cue_hash(cfg), "bins": n_bins, "bank": binfo["hash"]}
    reg = update_registration(cfg, model=minfo, val_meta=val_meta, bank=binfo, text=tinfo)
    say(f"Misura di ACDC val ({len(man['val'])} immagini, 4 passaggi del modello ciascuna)")
    VM.measure_val(runner, man["val"], out, cal["edges"], cfg["indizi"], n_bins, val_meta, workers, log=say)
    say(f"Misura finita in {(time.time() - t0) / 60:.0f} min. Analisi:")
    del runner
    return cmd_analisi(cfg)


# ------------------------------------------------------------------ analisi
def cmd_analisi(cfg) -> int:
    from mmhg import visibility_model as VM

    out = out_dir(cfg)
    man, data = load_manifest_and_data(cfg)
    if not data["ok"]:
        return sospeso_report(cfg, data, {"git_commit": git_commit(), "rule_hash": rule_hash(cfg)})
    rp = out / "registrazione.json"
    if not rp.exists():
        raise SystemExit("Nessuna misura registrata: lancia ./visibilita.sh misura")
    reg = json.loads(rp.read_text())
    if reg["rule_hash"] != rule_hash(cfg):
        raise SystemExit("configs/visibilita.yaml è cambiato dopo la registrazione: la regola non si tocca dopo i dati.")
    if reg["manifest_hash"] != man["hash"]:
        raise SystemExit("Il manifest è cambiato dopo la registrazione. Mandami questa riga.")
    if "val_meta" not in reg:
        raise SystemExit("La misura di ACDC val non è ancora partita: lancia ./visibilita.sh misura")
    keys, H1g, H2g, half, cond = V.group_sums(VM.load_val(out, man["val"], reg["val_meta"]), man["val"])
    say(f"Analisi: {len(man['val'])} immagini in {len(keys)} gruppi, {cfg['analisi']['bootstrap']} ricampionamenti")
    R = V.analyse(H1g, H2g, half, cond, cfg["regola"], int(cfg["analisi"]["bootstrap"]), int(cfg["analisi"]["seme"]), log=say)
    dec = V.decide(R, cfg["regola"], data)
    text = V.short_report(R, dec, data, reg.get("model", {}), reg)
    R["decision"] = list(dec)
    R["registration"] = reg
    R["rule_text"] = V.rule_text(cfg["regola"], int(cfg["analisi"]["bootstrap"]))
    (out / "analisi").mkdir(parents=True, exist_ok=True)
    write_json(out / "analisi" / "risultati.json", R)
    (out / "analisi" / "report.md").write_text(text + "\n")
    print_block(text)
    say(f"Dettagli: {out / 'analisi' / 'risultati.json'}")
    return 0


def cmd_report(cfg) -> int:
    p = out_dir(cfg) / "analisi" / "report.md"
    if not p.exists():
        raise SystemExit("Nessun report ancora: lancia ./visibilita.sh")
    print_block(p.read_text().rstrip("\n"))
    return 0


def cmd_stato(cfg) -> int:
    out = out_dir(cfg)
    if (out / "dati.json").exists():
        d = json.loads((out / "dati.json").read_text())
        say(f"Dati: val {d.get('n_val')} immagini, train {d.get('n_train')}; verifiche "
            f"{'passate' if d.get('ok') else 'NON passate: ' + d.get('reason', '')}")
    else:
        say("Dati: non ancora (./visibilita.sh dati)")
    for k in ("eva_weights", "checkpoint"):
        say(f"ViT-L {k}: {'presente' if Path(cfg['model']['vitl'][k]).is_file() else 'assente'}")
    if (out / "registrazione.json").exists():
        r = json.loads((out / "registrazione.json").read_text())
        say(f"Regola registrata il {r.get('created')} ({r.get('rule_hash')}); modello: {r.get('model', {}).get('line', 'non ancora scelto')}")
    if (out / "riproduzione.json").exists():
        r = json.loads((out / "riproduzione.json").read_text())
        say(f"Riproduzione: mIoU {r['miou']:.1f} su {r['n']} immagini ({'riprodotto' if r['ok'] else 'non riprodotto'})")
    n = len(list((out / "misure").glob("*.npz"))) if (out / "misure").exists() else 0
    say(f"Misure di ACDC val: {n} immagini")
    say(f"Report: {'presente (./visibilita.sh report)' if (out / 'analisi' / 'report.md').exists() else 'assente'}")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["dati", "misura", "analisi", "report", "stato"])
    ap.add_argument("--config", default=str(ROOT / "configs" / "visibilita.yaml"))
    ap.add_argument("--max-train", type=int, default=None, help=argparse.SUPPRESS)
    a = ap.parse_args(argv)
    cfg = load_yaml(a.config)
    if a.step == "dati":
        return cmd_dati(cfg)
    if a.step == "misura":
        return cmd_misura(cfg, a.max_train)
    if a.step == "analisi":
        return cmd_analisi(cfg)
    if a.step == "report":
        return cmd_report(cfg)
    return cmd_stato(cfg)


if __name__ == "__main__":
    sys.exit(main())
