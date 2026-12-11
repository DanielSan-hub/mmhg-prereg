#!/usr/bin/env python
"""Steps of the per-domain correction study on S²-Corr ViT-L (called by ./domini.sh).

  dati     find the downloads, extract and convert, freeze the halves (manifest), get the two weight files
  misura   GPU: code check, measurement of every image and configuration (resumable), then `analisi`
  analisi  CPU: margins, controls, decision; prints the short report and writes runs/domini_v1/analisi/
  report   prints the last report again
  stato    what is done and what comes next
Every threshold is in configs/domini.yaml (section `regola`), fixed before any data.
"""
from __future__ import annotations

import argparse
import hashlib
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

from mmhg import domini_data as DD  # noqa: E402
from mmhg.config import load_yaml  # noqa: E402



def say(msg: str) -> None:
    print(msg, flush=True)


def sha256_file(path: str, cache: bool = True) -> str:
    side = Path(str(path) + ".sha256")
    if cache and side.exists() and side.stat().st_mtime >= Path(path).stat().st_mtime:
        return side.read_text().strip()
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    d = h.hexdigest()
    try:
        side.write_text(d)
    except OSError:
        pass
    return d


def rule_hash(cfg: dict) -> str:
    core = {k: cfg[k] for k in ("regola", "corrections", "halves", "domains", "analysis")}
    core["testo_per_classe"] = cfg.get("testo_per_classe")
    core["regola"] = {k: v for k, v in core["regola"].items() if k != "approvata"}
    return hashlib.sha256(json.dumps(core, sort_keys=True).encode()).hexdigest()[:12]


def git_commit() -> str:
    r = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"], capture_output=True, text=True)
    return r.stdout.strip() or "sconosciuto"


# ------------------------------------------------------------------ dati
def _what_is_missing(dom: str, n_img: int, n_lab: int) -> str:
    if dom == "acdc":
        need = "rgb_anon_trainvaltest.zip (immagini) e gt_trainval.zip (etichette) da https://acdc.vision.ee.ethz.ch/download"
    elif dom == "bdd":
        need = "«10K Images» e «Segmentation» da https://bdd-data.berkeley.edu/"
    else:
        need = "mapillary-vistas-dataset_public_v1.2.zip (o il pacchetto 2.0) da https://www.mapillary.com/dataset/vistas"
    return f"trovate {n_img} immagini e {n_lab} etichette; servono {need}"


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


def ensure_weights(cfg: dict, zips: str) -> dict:
    m = cfg["model"]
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
    if out["checkpoint"]:
        try:
            import torch
            sd = torch.load(str(ck), map_location="cpu")
            sd = sd.get("model", sd)
            n_clip = sum(1 for k in sd if ".clip_model." in k)
            out["checkpoint_keys"] = len(sd)
            out["checkpoint_clip_keys"] = n_clip
            if n_clip == 0:
                say("  ATTENZIONE: il checkpoint non contiene pesi CLIP: è il file giusto?")
                out["checkpoint"] = False
            del sd
        except Exception as e:  # noqa: BLE001
            say(f"  checkpoint illeggibile ({e}): cancellalo e rilancia")
            out["checkpoint"] = False
    if out["checkpoint"]:
        out["checkpoint_sha256"] = sha256_file(str(ck))[:12]
    if out["eva"]:
        out["eva_sha256"] = sha256_file(str(eva))[:12]
    return out


def cmd_dati(cfg: dict) -> int:
    zips = os.environ.get("DOMINI_ZIP") or cfg["paths"]["zips"]
    data = cfg["paths"]["data"]
    say(f"Cerco i dataset in {zips}")
    found, notes = DD.scan(zips)
    for n in notes:
        say(f"  {n}")
    complete = {}
    for dom in DD.DOMAINS:
        ni, nl = len(found[dom]["image"]), len(found[dom]["label"])
        n_pairs = len(set(found[dom]["image"]) & set(found[dom]["label"]))
        exp = int(cfg["domains"][dom]["expected"])
        if n_pairs == exp:
            complete[dom] = True
        else:
            say(f"  {dom}: {_what_is_missing(dom, ni, nl)} (coppie complete {n_pairs} su {exp})")
    if complete:
        say("Estraggo solo le parti che servono (si può rilanciare: salta ciò che c'è già)")
        sub = {d: found[d] if d in complete else {"image": {}, "label": {}} for d in DD.DOMAINS}
        items = DD.extract(sub, data, log=say)
        bad = False
        for dom in complete:
            chk = DD.check_items(items[dom], data)
            if chk["n_size_mismatch"] or chk["n_bad_label_values"]:
                say(f"  {dom}: {chk['n_size_mismatch']} coppie con dimensioni diverse, "
                    f"{chk['n_bad_label_values']} etichette con valori fuori da 0..18/255: {chk}")
                bad = True
            if dom == "acdc":
                per = {c: sum(1 for it in items[dom] if it["condition"] == c) for c in DD.CONDITIONS}
                each = int(cfg["domains"]["acdc"]["expected"]) // len(DD.CONDITIONS)
                if any(v != each for v in per.values()):
                    say(f"  acdc: immagini per condizione {per}, attese {each} ciascuna")
                    bad = True
        if bad:
            say("Dati non coerenti: nessun manifest scritto. Mandami queste righe.")
            return 2
        seeds = [int(cfg["halves"]["seed"])] + [int(s) for s in cfg["halves"].get("extra_seeds", [])]
        new = DD.build_manifest({d: items.get(d, []) for d in DD.DOMAINS}, seeds, int(cfg["halves"]["acdc_block"]))
        mp = Path(cfg["paths"]["manifest"])
        old = DD.load_manifest(str(mp)) if mp.exists() else None
        man = DD.merge_manifest(old, new)
        if old is None or man["hash"] != old["hash"]:
            mp.parent.mkdir(parents=True, exist_ok=True)
            mp.write_text(json.dumps(man, indent=1))
            say(f"Manifest scritto: {mp} (hash {man['hash']})")
        for dom in DD.DOMAINS:
            d = man["domains"][dom]
            if d.get("n"):
                hv = [it["halves"][str(seeds[0])] for it in d["items"]]
                say(f"  {dom}: {d['n']} immagini, {d['n_groups']} gruppi, metà A {hv.count('A')} / B {hv.count('B')}"
                    f" · hash {DD.domain_hash(man, dom)}")
    w = ensure_weights(cfg, zips)
    say(f"Pesi EVA02-CLIP-L: {'OK ' + w.get('eva_sha256', '') if w['eva'] else 'MANCANO'} · "
        f"checkpoint ufficiale: {'OK ' + w.get('checkpoint_sha256', '') if w['checkpoint'] else 'MANCA'}")
    if not w["checkpoint"]:
        say("  Se Google Drive rifiuta il download: aprilo dal README di S²-Corr (CS-7 trained checkpoint), "
            "scaricalo sul PC e copialo in ~/dati_domini; poi rilancia ./domini.sh dati")
    ready = len(complete) == len(DD.DOMAINS) and w["eva"] and w["checkpoint"]
    say("PRONTO: prossimo passo ./domini.sh misura (sulla GPU, dentro tmux)" if ready
        else "NON ANCORA PRONTO: quando hai il resto rilancia ./domini.sh dati")
    return 0 if ready else 1


# ------------------------------------------------------------------ misura
def _extra(cfg: dict) -> list:
    from mmhg import domini_measure as DM
    return DM.extra_list(cfg.get("testo_per_classe"))


def _metas(cfg: dict, man: dict, names) -> dict:
    extra = [c["name"] for c in _extra(cfg)]
    return {dom: {"configs": list(names), "domain_hash": DD.domain_hash(man, dom), "extra": extra,
                  "sample_per_class": int(cfg["corrections"]["sample_per_class"])} for dom in DD.DOMAINS}


def _mix_meta(cfg: dict, man: dict, dom: str, choices: dict) -> dict:
    from mmhg import domini_testo as DT
    return {"domain_hash": DD.domain_hash(man, dom), "extra": [c["name"] for c in _extra(cfg)],
            "assign_hash": DT.assign_hash(choices)}


def _registration(cfg: dict, man: dict, names) -> dict:
    """Rule, configurations and halves recorded BEFORE the first measured image; later runs must match it."""
    out = Path(cfg["paths"]["out"])
    p = out / "registrazione.json"
    reg = {"rule_hash": rule_hash(cfg), "manifest_hash": man["hash"], "configs": list(names),
           "extra": [c["name"] for c in _extra(cfg)], "domain_hashes": {d: DD.domain_hash(man, d) for d in DD.DOMAINS}}
    if p.exists():
        old = json.loads(p.read_text())
        diff = [k for k in reg if old.get(k) != reg[k]]
        if diff:
            raise SystemExit(f"La registrazione del {old.get('created')} non corrisponde più ({', '.join(diff)}): "
                             "regola, configurazioni o metà sono cambiate dopo l'inizio della misura. Mandami questa riga.")
        return old
    out.mkdir(parents=True, exist_ok=True)
    reg.update(created=time.strftime("%Y-%m-%d %H:%M"), git_commit=git_commit(), rule=cfg["regola"])
    p.write_text(json.dumps(reg, indent=1))
    return reg


def _check_ready(cfg: dict) -> dict:
    if not cfg["regola"].get("approvata"):
        raise SystemExit("La regola di decisione non è ancora approvata (configs/domini.yaml, regola.approvata): "
                         "rispondi alla scheda nel thread, poi git pull.")
    mp = Path(cfg["paths"]["manifest"])
    if not mp.exists():
        raise SystemExit("Manca il manifest: lancia prima ./domini.sh dati")
    man = DD.load_manifest(str(mp))
    for dom in DD.DOMAINS:
        if man["domains"][dom].get("n") != int(cfg["domains"][dom]["expected"]):
            raise SystemExit(f"{dom}: nel manifest {man['domains'][dom].get('n')} immagini su "
                             f"{cfg['domains'][dom]['expected']}: rilancia ./domini.sh dati quando hai tutti i dati")
    return man


def cmd_misura(cfg: dict, max_images=None) -> int:
    import torch
    from mmhg import domini_measure as DM

    man = _check_ready(cfg)
    if cfg["model"].get("device", "cuda") == "cuda" and not torch.cuda.is_available():
        raise SystemExit("Nessuna GPU visibile da torch.")
    configs = DM.config_list(cfg["corrections"])
    extra = DM.extra_list(cfg.get("testo_per_classe"))
    names = [c["name"] for c in configs]
    reg = _registration(cfg, man, names)
    say(f"Registrazione: regola {reg['rule_hash']}, manifest {reg['manifest_hash']}, del {reg['created']}")
    t0 = time.time()
    model, d2cfg, theta_pre, info = DM.build_official(cfg)
    tpl = DM.template_sets(model.sem_seg_head.predictor.prompt_templates)
    corr = DM.Corrector(model, theta_pre, configs + extra, tpl)
    del theta_pre
    dr = corr.delta_report()
    say(f"Modello ufficiale caricato ({time.time() - t0:.0f} s). Pesi CLIP cambiati dall'addestramento: "
        f"{dr['n_tensors']} tensori {dr['kinds']}, variazione relativa mediana {dr['rel_change_median']:.2e}, "
        f"massima {dr['rel_change_max']:.2e}")
    if dr["n_tensors"] == 0:
        raise SystemExit("Il checkpoint non cambia nessun peso CLIP rispetto a EVA02-CLIP-L: l'interpolazione non "
                         "avrebbe senso. Mandami questa riga.")
    if extra and not corr.text_names:
        raise SystemExit("Il checkpoint non cambia nessun peso del testo di CLIP: la prova per classe non avrebbe senso. "
                         "Mandami questa riga.")
    corr.prepare_text()
    dev = next(model.parameters()).device
    out = cfg["paths"]["out"]
    data = cfg["paths"]["data"]
    k = int(cfg["corrections"]["sample_per_class"])
    metas = _metas(cfg, man, names)
    # code check on two images of each domain, before any measurement is kept
    samples = []
    for dom in DD.DOMAINS:
        ds = DM.DomainImages(man["domains"][dom]["items"], data, info["min_size_test"], info["max_size_test"], k)
        samples += [ds[0], ds[1]]
    chk = DM.code_check(corr, samples, configs, dev, extra=extra)
    cpath = Path(out) / "controllo_codice.json"
    cpath.write_text(json.dumps(chk, indent=1))
    say(f"Controllo del codice: {'OK' if chk['ok'] else 'NON PASSATO'} · differenza massima base/ufficiale "
        f"{chk['worst']['base_vs_official']:.1e}, memo {chk['worst']['memo']:.1e}, ripristino {chk['worst']['restore']:.1e}, "
        f"effetto minimo di alpha {chk['alpha_effect_min']:.1e}")
    if extra:
        say(f"  testo: λ = 1 contro la base {chk['text_lambda1_embedding']:.1e}, pesi ripristinati "
            f"{'sì' if chk['text_restored'] else 'NO'}, miscela tutta base {chk['worst']['mix_identity']:.1e}, "
            f"effetto minimo del testo {chk['text_effect_min']:.1e}")
    if not chk["ok"]:
        say(f"Mi fermo prima di misurare. Dettagli in {cpath}: mandami queste righe.")
        return 3
    workers = max(0, min(6, (os.cpu_count() or 2) - 2))
    for dom in DD.DOMAINS:
        say(f"Misura {dom} ({len(configs) + len(extra)} configurazioni per immagine)")
        DM.measure_domain(corr, man["domains"][dom]["items"], dom, data, out, configs, info, metas[dom], k,
                          workers=workers, device=dev, log=say, max_images=max_images, extra=extra)
    if extra:
        _misura_testo(cfg, man, corr, extra, metas, info, dev, workers, max_images)
    say(f"Misura finita in {(time.time() - t0) / 60:.0f} min. Analisi:")
    del model, corr
    if max_images is not None:
        return 0
    return cmd_analisi(cfg)


def _misura_testo(cfg: dict, man: dict, corr, extra: list, metas: dict, info: dict, dev, workers: int, max_images) -> None:
    """Add-on, second pass: per-class choice without labels on each half (from the statistics just measured),
    written to disk, then applied to the other half in one forward pass per image."""
    from mmhg import domini_measure as DM
    from mmhg import domini_testo as DT

    tp = cfg["testo_per_classe"]
    out = Path(cfg["paths"]["out"])
    key = str(cfg["halves"]["seed"])
    experts = DM.expert_names(extra)
    sp = out / "testo" / "scelte.json"
    saved = json.loads(sp.read_text()) if sp.exists() else {}
    for dom in DD.DOMAINS:
        items = man["domains"][dom]["items"]
        if max_images is not None:
            items = items[:max_images]
        raw = DM.load_light(str(out), dom, metas[dom])
        st = DT._align(items, raw["ids"], {"stats": raw["stats"]}, dom)["stats"]
        choices = DT.choices_by_half(st, [it["halves"][key] for it in items], tp)
        if dom in saved and saved[dom]["choices"] != choices:
            raise SystemExit(f"{dom}: le scelte per classe non coincidono con quelle già salvate in {sp}. Mandami questa riga.")
        saved[dom] = {"choices": choices, "experts": experts, "created": saved.get(dom, {}).get("created")
                      or time.strftime("%Y-%m-%d %H:%M")}
        sp.parent.mkdir(parents=True, exist_ok=True)
        sp.write_text(json.dumps(saved, indent=1))
        changed = {h: [DT.CLASSES[c] + " " + experts[a] for c, a in enumerate(v) if a != 0] for h, v in choices.items()}
        say(f"  {dom}: scelte per classe senza etichette · metà A: {', '.join(changed['A']) or 'tutte base'} · "
            f"metà B: {', '.join(changed['B']) or 'tutte base'}")
        mix_by_half = {"A": corr.mix_embedding(choices["B"], experts), "B": corr.mix_embedding(choices["A"], experts)}
        DM.measure_mix(corr, man["domains"][dom]["items"], dom, cfg["paths"]["data"], str(out), mix_by_half, key, info,
                       _mix_meta(cfg, man, dom, choices), int(cfg["corrections"]["sample_per_class"]),
                       workers=workers, device=dev, log=say, max_images=max_images)


def analisi_testo(cfg: dict, man: dict, metas: dict, repro_ok: bool, log=print) -> dict:
    from mmhg import domini_measure as DM
    from mmhg import domini_testo as DT

    tp = cfg["testo_per_classe"]
    out = cfg["paths"]["out"]
    extra = _extra(cfg)
    names_x = [c["name"] for c in extra]
    experts = DM.expert_names(extra)
    priors = [c["name"] for c in extra if "prior" in c]
    key = str(cfg["halves"]["seed"])
    saved = json.loads((Path(out) / "testo" / "scelte.json").read_text())
    per_dom = {}
    for dom in DD.DOMAINS:
        items = man["domains"][dom]["items"]
        raw = DM.load_light(out, dom, metas[dom])
        a = DT._align(items, raw["ids"], {k: raw[k] for k in ("conf0", "conf_x", "stats")}, dom)
        choices = DT.choices_by_half(a["stats"], [it["halves"][key] for it in items], tp)
        if choices != saved[dom]["choices"]:
            raise SystemExit(f"{dom}: le scelte ricalcolate non coincidono con quelle salvate prima della miscela")
        mx = DM.load_mix(out, dom, _mix_meta(cfg, man, dom, choices))
        a.update(DT._align(items, mx["ids"], {"conf_mix": mx["conf_mix"]}, dom))
        per_dom[dom] = {"conf0": a["conf0"].astype(np.float64), "conf_x": a["conf_x"].astype(np.float64),
                        "conf_mix": a["conf_mix"].astype(np.float64), "choices": choices,
                        "halves": [it["halves"][key] for it in items], "groups": [it["group"] for it in items]}
    rng = np.random.default_rng(int(cfg["analysis"]["seed"]) + 1)
    R = DT.analyse_text(per_dom, names_x, experts, priors, [int(c) for c in tp["classi_viste"]],
                        int(cfg["analysis"]["bootstrap"]), rng)
    R["decision"] = DT.decide_text(R, cfg["regola"], repro_ok)
    R["choices_created"] = {d: saved[d]["created"] for d in saved}
    log("  testo per classe: fatto")
    return R


# ------------------------------------------------------------------ analisi
def cmd_analisi(cfg: dict) -> int:
    from mmhg import domini_analysis as DA
    from mmhg import domini_measure as DM

    mp = Path(cfg["paths"]["manifest"])
    man = DD.load_manifest(str(mp))
    names = [c["name"] for c in DM.config_list(cfg["corrections"])]
    reg_p = Path(cfg["paths"]["out"]) / "registrazione.json"
    if not reg_p.exists():
        raise SystemExit("Nessuna misura registrata: lancia ./domini.sh misura")
    reg = json.loads(reg_p.read_text())
    if reg["rule_hash"] != rule_hash(cfg):
        raise SystemExit("configs/domini.yaml è cambiato dopo la registrazione: la regola non si tocca dopo i dati.")
    R = DA.analyse(cfg, man, _metas(cfg, man, names), log=say)
    if _extra(cfg):
        R["testo"] = analisi_testo(cfg, man, _metas(cfg, man, names), R["repro_ok"], log=say)
    R["registration"] = reg
    pj, pm = DA.write_outputs(R, cfg["paths"]["out"])
    say("=" * 30 + " REPORT (copia da qui) " + "=" * 30)
    say(DA.short_report(R))
    say("=" * 83)
    say(f"Dettagli: {pj}")
    return 0


def cmd_report(cfg: dict) -> int:
    p = Path(cfg["paths"]["out"]) / "analisi" / "report.md"
    if not p.exists():
        raise SystemExit("Nessun report ancora: lancia ./domini.sh misura")
    print(p.read_text())
    return 0


def cmd_stato(cfg: dict) -> int:
    mp = Path(cfg["paths"]["manifest"])
    if mp.exists():
        man = DD.load_manifest(str(mp))
        say("Dati: " + " · ".join(f"{d} {man['domains'][d].get('n', 0)}/{cfg['domains'][d]['expected']}" for d in DD.DOMAINS))
    else:
        say("Dati: manifest assente (./domini.sh dati)")
    for key, what in (("eva_weights", "pesi EVA02-CLIP-L"), ("checkpoint", "checkpoint ufficiale")):
        say(f"{what}: {'presente' if Path(cfg['model'][key]).is_file() else 'assente'}")
    say(f"Regola approvata: {'sì' if cfg['regola'].get('approvata') else 'no (scheda nel thread)'}")
    out = Path(cfg["paths"]["out"])
    for dom in DD.DOMAINS:
        n = len(list((out / "misure" / dom).glob("blocco_*.npz"))) if (out / "misure" / dom).exists() else 0
        nm = len(list((out / "misure" / dom).glob("misto_*.npz"))) if (out / "misure" / dom).exists() else 0
        say(f"Misure {dom}: {n} blocchi da 50 immagini" + (f", miscela per classe {nm}" if _extra(cfg) else ""))
    say(f"Report: {'presente (./domini.sh report)' if (out / 'analisi' / 'report.md').exists() else 'assente'}")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["dati", "misura", "analisi", "report", "stato"])
    ap.add_argument("--config", default=str(ROOT / "configs" / "domini.yaml"))
    ap.add_argument("--max-images", type=int, default=None, help="solo per le prove: immagini per dominio")
    a = ap.parse_args(argv)
    cfg = load_yaml(a.config)
    if a.step == "dati":
        return cmd_dati(cfg)
    if a.step == "misura":
        return cmd_misura(cfg, a.max_images)
    if a.step == "analisi":
        return cmd_analisi(cfg)
    if a.step == "report":
        return cmd_report(cfg)
    return cmd_stato(cfg)


if __name__ == "__main__":
    sys.exit(main())
