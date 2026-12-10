"""Analysis and decision of the per-domain correction study (CPU, numpy).

Families of corrections, each chosen per domain WITH labels on one half of the images and measured on the other
half (both directions, then averaged: the "transferred margin"); the same choice measured on the half where it was
made is the "within margin" (an optimistic number, reported next to it):
  offset          per-class offsets on the logits of S²-Corr as released (sampled pixels)
  interpolazione  CLIP weights partly back toward the pre-trained ones (alpha), official templates
  modelli         another set of templates for the class texts (alpha 1)
  tutte           offsets fitted on top of S²-Corr as released and of the 3 best other configurations; the pair
                  (configuration, offsets) with the best mIoU on the choosing half wins
Margins are in mIoU points against S²-Corr as released on the same half (same pixels for the sampled families).
The decision follows `regola` in configs/domini.yaml, fixed before any data.
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from . import domini_fit as F
from .domini_measure import C19, load_domain

FAMILIES = ("offset", "interpolazione", "modelli", "tutte")
FAMILY_LABEL = {"offset": "offset per classe", "interpolazione": "interpolazione CLIP", "modelli": "modelli di frase",
                "tutte": "tutte insieme"}
DOMAIN_LABEL = {"acdc": "ACDC", "bdd": "BDD", "mapillary": "Mapillary"}
CLASSES = ["road", "sidewalk", "building", "wall", "fence", "pole", "traffic light", "traffic sign", "vegetation",
           "terrain", "sky", "person", "rider", "car", "truck", "bus", "train", "motorcycle", "bicycle"]
SEEN = (0, 1, 2, 8, 10, 11, 13)                         # the 7 CS-7 classes
CONDITION_LABEL = {"fog": "nebbia", "night": "notte", "rain": "pioggia", "snow": "neve"}


class DomainData:
    """Measured arrays of one domain, aligned with the manifest items."""

    def __init__(self, dom: str, items: List[Dict], raw: Dict, cfg_names: List[str]):
        ids = [str(x) for x in raw["ids"]]
        pos = {it["id"]: i for i, it in enumerate(items)}
        if any(i not in pos for i in ids) or len(set(ids)) != len(ids):
            raise RuntimeError(f"{dom}: le misure non corrispondono al manifest")
        order = np.argsort([pos[i] for i in ids])
        self.dom = dom
        self.items = [items[pos[ids[k]]] for k in order]
        self.cfg = list(cfg_names)
        self.CM = raw["conf"][order].astype(np.float64)
        self.CML = raw["conf_left"][order].astype(np.float64)
        remap = np.empty(len(items), np.int64)
        remap[[pos[ids[k]] for k in order]] = np.arange(len(order))
        self.s_img = remap[raw["s_img"].astype(np.int64)]
        self.s_y = raw["s_y"].astype(np.int64)
        self.s_w = raw["s_w"].astype(np.float64)
        self.s_scores = raw["s_scores"]
        self.groups = np.array([it["group"] for it in self.items])
        self.conditions = np.array([it.get("condition", "") for it in self.items])

    def subset(self, mask: np.ndarray) -> "DomainData":
        out = object.__new__(DomainData)
        out.dom, out.cfg = self.dom, self.cfg
        keep = np.flatnonzero(mask)
        new = -np.ones(len(self.items), np.int64)
        new[keep] = np.arange(len(keep))
        out.items = [self.items[i] for i in keep]
        out.CM, out.CML = self.CM[keep], self.CML[keep]
        sm = mask[self.s_img]
        out.s_img = new[self.s_img[sm]]
        out.s_y, out.s_w, out.s_scores = self.s_y[sm], self.s_w[sm], self.s_scores[sm]
        out.groups, out.conditions = self.groups[keep], self.conditions[keep]
        return out

    def halves(self, seed: int) -> np.ndarray:
        return np.array([it["halves"][str(seed)] for it in self.items])

    def samples(self, img_mask: np.ndarray, j: int):
        """(S64, y, w, image index) of the sampled pixels of the images in img_mask, configuration j."""
        sm = img_mask[self.s_img]
        S = F.prepare_scores(self.s_scores[sm, j, :])
        return S, self.s_y[sm], self.s_w[sm], self.s_img[sm]


# ------------------------------------------------------------------ one family, one domain, one direction
def _cands(fam: str, cfg: List[str]) -> List[int]:
    if fam == "interpolazione":
        return [0] + [j for j, n in enumerate(cfg) if n.startswith("a")]
    if fam == "modelli":
        return [0] + [j for j, n in enumerate(cfg) if n.startswith("t_")]
    return list(range(len(cfg)))          # tutte: every configuration (base first)


def _choose_cfg(CM_sets: Sequence[np.ndarray], cands: List[int]) -> int:
    """Configuration with the best mean (over the given sets) mIoU; base (first) wins ties."""
    best, best_v = cands[0], -np.inf
    for j in cands:
        v = float(np.mean([F.miou(cm[:, j].sum(0)) for cm in CM_sets]))
        if v > best_v + 1e-9:
            best, best_v = j, v
    return best


class Choice:
    def __init__(self, j: int, b: Optional[np.ndarray]):
        self.j, self.b = j, b


def choose(fam: str, parts: Sequence[Tuple[DomainData, np.ndarray]], grid: np.ndarray, sweeps: int) -> Choice:
    """The family's choice made with labels on the images `mask` of each domain in `parts` (one domain for the
    per-domain choice, all domains for the single choice)."""
    if fam in ("interpolazione", "modelli"):
        return Choice(_choose_cfg([d.CM[m] for d, m in parts], _cands(fam, parts[0][0].cfg)), None)
    if fam == "offset":
        shortlist = [0]
    else:   # tutte: S²-Corr as released and the 3 best other configurations, each with its own fitted offsets
        cfg = parts[0][0].cfg
        score = {j: float(np.mean([F.miou(d.CM[m][:, j].sum(0)) for d, m in parts])) for j in range(1, len(cfg))}
        shortlist = [0] + sorted(score, key=lambda j: -score[j])[:3]
    best = None
    for j in shortlist:
        data = []
        for d, m in parts:
            S, y, w, _ = d.samples(m, j)
            data.append((S, y, w))
        b, trace = F.fit_offsets(data, grid, sweeps=sweeps)
        if best is None or trace[-1] > best[0] + 1e-9:
            best = (trace[-1], j, b)
    return Choice(best[1], best[2])


def per_image_confs(d: DomainData, mask: np.ndarray, ch: Choice) -> Tuple[np.ndarray, np.ndarray]:
    """Per-image confusion matrices of the images in mask: (with the choice, S²-Corr as released)."""
    if ch.b is None:
        return d.CM[mask, ch.j], d.CM[mask, 0]
    idx = np.flatnonzero(mask)
    local = -np.ones(len(d.items), np.int64)
    local[idx] = np.arange(len(idx))
    S, y, w, im = d.samples(mask, ch.j)
    S0, y0, w0, im0 = d.samples(mask, 0)
    conf = F.per_image_conf(local[im], y, F.predict(S, ch.b), w, len(idx), C19)
    conf0 = F.per_image_conf(local[im0], y0, F.predict(S0, np.zeros(C19)), w0, len(idx), C19)
    return conf, conf0


def evaluate(d: DomainData, mask: np.ndarray, ch: Choice) -> Tuple[float, np.ndarray, np.ndarray]:
    a, b = per_image_confs(d, mask, ch)
    return float(F.miou(a.sum(0)) - F.miou(b.sum(0))), a, b


# ------------------------------------------------------------------ the analysis of one split
def analyse_split(doms: Dict[str, DomainData], seed: int, grid: np.ndarray, sweeps: int, n_boot: int,
                  rng: np.random.Generator, families=FAMILIES, with_global: bool = True, keep_confs: bool = False) -> Dict:
    res = {"per_domain": {}, "global": {}}
    masks = {k: (d.halves(seed) == "A", d.halves(seed) == "B") for k, d in doms.items()}
    for fam in families:
        res["per_domain"][fam] = {}
        draws_all = []
        for k, d in doms.items():
            A, B = masks[k]
            chA = choose(fam, [(d, A)], grid, sweeps)
            chB = choose(fam, [(d, B)], grid, sweeps)
            dB, cB, c0B = evaluate(d, B, chA)
            dA, cA, c0A = evaluate(d, A, chB)
            wA, _, _ = evaluate(d, A, chA)
            wB, _, _ = evaluate(d, B, chB)
            draws = 0.5 * (F.boot_delta(cB, c0B, d.groups[B], n_boot, rng) + F.boot_delta(cA, c0A, d.groups[A], n_boot, rng))
            draws_all.append(draws)
            lo, hi = F.ci95(draws)
            entry = {"transfer": 0.5 * (dA + dB), "within": 0.5 * (wA + wB), "ci": [lo, hi],
                     "choice_A": _describe(d, chA), "choice_B": _describe(d, chB)}
            if keep_confs:
                entry["_conf"] = (cA.sum(0) + cB.sum(0), c0A.sum(0) + c0B.sum(0))
            res["per_domain"][fam][k] = entry
        mean_draws = np.mean(draws_all, axis=0)
        lo, hi = F.ci95(mean_draws)
        res["per_domain"][fam]["_mean"] = {"transfer": float(np.mean([res["per_domain"][fam][k]["transfer"] for k in doms])),
                                           "within": float(np.mean([res["per_domain"][fam][k]["within"] for k in doms])),
                                           "ci": [lo, hi]}
        if with_global and len(doms) > 1:
            chA = choose(fam, [(d, masks[k][0]) for k, d in doms.items()], grid, sweeps)
            chB = choose(fam, [(d, masks[k][1]) for k, d in doms.items()], grid, sweeps)
            g = {}
            for k, d in doms.items():
                A, B = masks[k]
                g[k] = 0.5 * (evaluate(d, B, chA)[0] + evaluate(d, A, chB)[0])
            g["_mean"] = float(np.mean([g[k] for k in doms]))
            g["choice_A"] = _describe(next(iter(doms.values())), chA)
            res["global"][fam] = g
    return res


def _describe(d: DomainData, ch: Choice) -> Dict:
    out = {"config": d.cfg[ch.j]}
    if ch.b is not None:
        order = np.argsort(-np.abs(ch.b))[:4]
        out["offsets_top"] = {CLASSES[i]: round(float(ch.b[i]), 2) for i in order if ch.b[i] != 0}
        out["offsets"] = [round(float(x), 3) for x in ch.b]
    return out


# ------------------------------------------------------------------ everything
def analyse(cfg: Dict, manifest: Dict, metas: Dict[str, Dict], log=print) -> Dict:
    t0 = time.time()
    out = cfg["paths"]["out"]
    corr, an, rule = cfg["corrections"], cfg["analysis"], cfg["regola"]
    grid = F.offset_grid(corr["offset_grid"])
    sweeps = int(corr["offset_sweeps"])
    n_boot = int(an["bootstrap"])
    rng = np.random.default_rng(int(an["seed"]))
    names = list(metas["acdc"]["configs"])
    doms = {}
    for k in ("acdc", "bdd", "mapillary"):
        raw = load_domain(out, k, metas[k])
        doms[k] = DomainData(k, manifest["domains"][k]["items"], raw, names)
        if len(doms[k].items) != len(manifest["domains"][k]["items"]):
            raise RuntimeError(f"{k}: misurate {len(doms[k].items)} immagini su {len(manifest['domains'][k]['items'])}")
    R: Dict = {"configs": names, "manifest_hash": manifest["hash"], "rule": rule}
    # S²-Corr as released: full resolution (the paper's number) and on the sampled pixels
    R["base"] = {}
    for k, d in doms.items():
        full = float(F.miou(d.CM[:, 0].sum(0)))
        S, y, w, _ = d.samples(np.ones(len(d.items), bool), 0)
        samp = float(F.miou(F.weighted_conf(y, F.predict(S, np.zeros(C19)), w, C19)))
        R["base"][k] = {"full": full, "sampled": samp, "paper": float(cfg["domains"][k]["paper_miou"]),
                        "per_config_full": {n: float(F.miou(d.CM[:, j].sum(0))) for j, n in enumerate(names)}}
    R["repro_ok"] = all(abs(v["full"] - v["paper"]) <= float(rule["riproduzione_tolleranza"]) for v in R["base"].values())
    log(f"  base riprodotta: {'sì' if R['repro_ok'] else 'NO'} ({time.time() - t0:.0f} s)")
    seed0 = int(cfg["halves"]["seed"])
    R["split0"] = analyse_split(doms, seed0, grid, sweeps, n_boot, rng, keep_confs=True)
    log(f"  famiglie, divisione principale: fatto ({time.time() - t0:.0f} s)")
    # per-class changes of "tutte" (evaluation halves of both directions)
    R["per_class"] = {}
    for k in doms:
        cc, c0 = R["split0"]["per_domain"]["tutte"][k].pop("_conf")
        R["per_class"][k] = (np.nan_to_num(F.iou_vec(cc)) - np.nan_to_num(F.iou_vec(c0))).tolist()
        for fam in FAMILIES:
            R["split0"]["per_domain"][fam][k].pop("_conf", None)
    # other splits (only to show how much the numbers depend on the split)
    R["extra_splits"] = {}
    for s in cfg["halves"].get("extra_seeds", []):
        r = analyse_split(doms, int(s), grid, sweeps, max(200, n_boot // 10), rng, with_global=False)
        R["extra_splits"][str(s)] = {fam: r["per_domain"][fam]["_mean"]["transfer"] for fam in FAMILIES}
    log(f"  altre divisioni: fatto ({time.time() - t0:.0f} s)")
    # per-image choice beyond the per-domain one, with the split-half control
    R["per_image"] = {k: F.per_image_choice(d.CM, d.CML, d.groups, n_boot, rng) for k, d in doms.items()}
    # ACDC condition by condition
    R["acdc_conditions"] = {}
    a = doms["acdc"]
    for cond in ("fog", "night", "rain", "snow"):
        m = a.conditions == cond
        if m.sum() < 20:
            continue
        sub = a.subset(m)
        r = analyse_split({"acdc": sub}, seed0, grid, sweeps, max(200, n_boot // 10), rng, with_global=False)
        R["acdc_conditions"][cond] = {"base": float(F.miou(sub.CM[:, 0].sum(0))),
                                      **{fam: r["per_domain"][fam]["acdc"]["transfer"] for fam in FAMILIES}}
    log(f"  per immagine e condizioni ACDC: fatto ({time.time() - t0:.0f} s)")
    R["decision"] = decide(R, rule)
    R["seconds"] = time.time() - t0
    return R


def decide(R: Dict, rule: Dict) -> Dict:
    if not R["repro_ok"]:
        return {"label": "RIPRODUZIONE NON RIUSCITA",
                "why": "la base misurata si discosta dall'articolo più della tolleranza: i margini non si leggono"}
    pd, gl = R["split0"]["per_domain"], R["split0"]["global"]
    means = {f: pd[f]["_mean"]["transfer"] for f in FAMILIES}
    doms = [k for k in pd[FAMILIES[0]] if not k.startswith("_")]
    for f in sorted(FAMILIES, key=lambda f: -means[f]):
        n_pos = sum(pd[f][k]["ci"][0] > 0 for k in doms)
        if means[f] >= float(rule["avanti"]) and n_pos >= int(rule["ic_domini_minimi"]):
            spec = means[f] - gl.get(f, {}).get("_mean", float("nan"))
            kind = "per dominio" if spec >= float(rule["parte_specifica"]) else "globale"
            return {"label": f"AVANTI ({kind})", "family": f, "mean": means[f], "specific": spec,
                    "why": f"{FAMILY_LABEL[f]}: {means[f]:+.1f} di media, IC sopra 0 in {n_pos} domini su {len(doms)}"}
    best = max(means, key=means.get)
    if means[best] < float(rule["stop"]):
        return {"label": "STOP", "family": best, "mean": means[best],
                "why": f"nessuna famiglia arriva a {rule['stop']} punti di media (la migliore: {FAMILY_LABEL[best]} {means[best]:+.1f})"}
    return {"label": "DEBOLE", "family": best, "mean": means[best],
            "why": f"la migliore ({FAMILY_LABEL[best]}, {means[best]:+.1f}) non arriva a {rule['avanti']} con l'IC richiesto: "
                   "la strada non regge da sola"}


# ------------------------------------------------------------------ report
def _fmt(x: float) -> str:
    return "  n/d" if x is None or not np.isfinite(x) else f"{x:+.1f}"


def short_report(R: Dict) -> str:
    L = []
    rb = R["base"]
    rep = " · ".join(f"{DOMAIN_LABEL[k]} {v['paper']:.1f} → {v['full']:.1f}" for k, v in rb.items())
    L.append(f"Base S²-Corr ViT-L (mIoU, articolo → misurato): {rep} · {'OK' if R['repro_ok'] else 'NON RIPRODOTTA'}")
    if not R["repro_ok"]:
        L.append("DECISIONE: RIPRODUZIONE NON RIUSCITA. I margini sono salvati ma non vanno letti: mandami queste righe.")
        return "\n".join(L)
    pd, gl = R["split0"]["per_domain"], R["split0"]["global"]
    L.append("Margine trasferito in punti mIoU sopra S²-Corr (scelto su una metà, misurato sull'altra) [IC 95%]; "
             "(stessa) = misurato sulla metà dove si è scelto; una scelta = la stessa correzione per tutti i domini")
    L.append(f"{'':20s}{'ACDC':>21s}{'BDD':>21s}{'Mapillary':>21s}{'media':>8s}{' (stessa)':>10s}{'una scelta':>12s}")
    for f in FAMILIES:
        cells = []
        for k in ("acdc", "bdd", "mapillary"):
            e = pd[f][k]
            cells.append(f"{_fmt(e['transfer'])} [{e['ci'][0]:+.1f},{e['ci'][1]:+.1f}]".rjust(21))
        m = pd[f]["_mean"]
        L.append(f"{FAMILY_LABEL[f]:20s}{''.join(cells)}{_fmt(m['transfer']):>8s}{'(' + _fmt(m['within']).strip() + ')':>10s}"
                 f"{_fmt(gl.get(f, {}).get('_mean')):>12s}")
    ex = R.get("extra_splits", {})
    if ex:
        L.append("Altre divisioni (media, tutte insieme): " + " · ".join(f"seme {s}: {_fmt(v['tutte'])}" for s, v in ex.items()))
    pi = R["per_image"]
    L.append("Scelta per immagine oltre la migliore del dominio, controllo del rumore (stessa parte → altra parte): " +
             " · ".join(f"{DOMAIN_LABEL[k]} {_fmt(v.get('within'))} → {_fmt(v.get('transfer'))}" for k, v in pi.items() if v.get("available")))
    ac = R.get("acdc_conditions", {})
    if ac:
        L.append("ACDC per condizione (base → tutte insieme, trasferito): " +
                 " · ".join(f"{CONDITION_LABEL[c]} {v['base']:.1f} {_fmt(v['tutte'])}" for c, v in ac.items()))
    pc = np.mean([R["per_class"][k] for k in R["per_class"]], axis=0) * 100
    top = np.argsort(-pc)[:3]
    seen = np.mean(pc[list(SEEN)]); unseen = np.mean(np.delete(pc, list(SEEN)))
    L.append("Classi (tutte insieme, media dei domini): " + ", ".join(f"{CLASSES[i]} {pc[i]:+.1f}" for i in top) +
             f" · viste {seen:+.1f}, mai viste {unseen:+.1f}")
    ch = pd["tutte"]
    L.append("Scelte (metà A): " + " · ".join(f"{DOMAIN_LABEL[k]} {ch[k]['choice_A']['config']}" for k in ("acdc", "bdd", "mapillary")))
    d = R["decision"]
    L.append(f"DECISIONE: {d['label']} · {d['why']}")
    if R.get("testo"):
        from .domini_testo import report_lines
        L.append("")
        L.extend(report_lines(R["testo"]))
    return "\n".join(L)


def write_outputs(R: Dict, out: str) -> Tuple[Path, Path]:
    od = Path(out) / "analisi"
    od.mkdir(parents=True, exist_ok=True)
    pj = od / "risultati.json"
    pj.write_text(json.dumps(R, indent=1, default=float))
    pm = od / "report.md"
    pm.write_text("# Correzioni per dominio su S²-Corr ViT-L: report\n\n```\n" + short_report(R) + "\n```\n")
    return pj, pm
