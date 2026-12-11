"""Add-on of the per-domain study (10 December 2026): per-class choice of the text encoder's fine-tuning, without labels.

Proposed by the per-class thread after its exploratory result on our ViT-B (entropy choice on R, applied on V in one
pass: +0.95 mIoU-19 clean, +0.87 shift, below its threshold of 1). Here it is tested on fresh, real data with the
official ViT-L checkpoint, inside the same run as the corrections.

Candidates (`extra_list` in domini_measure): the base and the text experts, i.e. only the text tensors that training
changed at theta_pre + lambda (theta_ft - theta_pre), the image side as released. For every class the candidate with
the lowest mean normalized entropy over the pixels it predicts as that class is chosen, among the candidates that
predict the class on at least `min_pixel` pixels and on at least `min_quota` of the base's pixels; without labels.
The definitions are those of the per-class thread (mmhg/classes19.py, choose_assignments, entropy_R).

The choice is made on the images of half A (seed 0 of the study) and applied to the images of half B in one forward
pass (the per-class mix of embeddings), and vice versa. The result is compared with the base on the same images, and
with the two fixed priors (seen classes from the base, never-annotated classes from one expert), which need no
choice. The rule (`regola.testo_soglia`, `regola.testo_nuovo`) is fixed before any data.
"""
from __future__ import annotations

import hashlib
import json
from typing import Dict, List, Sequence

import numpy as np

from . import domini_fit as F

CLASSES = ["road", "sidewalk", "building", "wall", "fence", "pole", "traffic light", "traffic sign", "vegetation",
           "terrain", "sky", "person", "rider", "car", "truck", "bus", "train", "motorcycle", "bicycle"]
DOMAIN_LABEL = {"acdc": "ACDC", "bdd": "BDD", "mapillary": "Mapillary"}


# ------------------------------------------------------------------ choice (no labels)
def choose_entropy(stats: np.ndarray, min_pixels: float, min_keep: float) -> List[int]:
    """stats [n, J, 2, C] (pixels predicted per class, sum of their normalized entropy) of the images of one half;
    candidate 0 is the base. Returns the chosen candidate per class (ties: the lower index, i.e. closer to the base)."""
    st = np.asarray(stats, np.float64).sum(0)                       # [J, 2, C]
    n_pred, ent = st[:, 0], st[:, 1]
    J, C = n_pred.shape
    with np.errstate(invalid="ignore", divide="ignore"):
        mean_ent = np.where(n_pred > 0, ent / np.maximum(n_pred, 1), np.nan)
    out = []
    for c in range(C):
        ok = [j for j in range(J) if n_pred[j, c] >= min_pixels and n_pred[j, c] >= min_keep * n_pred[0, c]]
        if 0 not in ok:
            out.append(0)
            continue
        out.append(int(min(ok, key=lambda j: (mean_ent[j, c], j))))
    return out


def assign_hash(assign: Dict) -> str:
    return hashlib.sha256(json.dumps(assign, sort_keys=True).encode()).hexdigest()[:12]


def choices_by_half(stats: np.ndarray, halves: Sequence[str], tp: Dict) -> Dict[str, List[int]]:
    """{"A": choice made on half A, "B": choice made on half B}."""
    h = np.asarray(halves)
    mp, mk = float(tp["min_pixel"]), float(tp["min_quota"])
    return {k: choose_entropy(stats[h == k], mp, mk) for k in ("A", "B")}


# ------------------------------------------------------------------ analysis (labels used only to measure)
def _align(items: List[Dict], ids: Sequence[str], arrays: Dict[str, np.ndarray], dom: str) -> Dict[str, np.ndarray]:
    pos = {it["id"]: i for i, it in enumerate(items)}
    ids = [str(x) for x in ids]
    if len(ids) != len(items) or set(ids) != set(pos):
        raise RuntimeError(f"{dom}: misurate {len(ids)} immagini su {len(items)}, o diverse dal manifest")
    order = np.argsort([pos[i] for i in ids])
    return {k: v[order] for k, v in arrays.items()}


def _transfer(conf_a: Dict[str, np.ndarray], conf_b: Dict[str, np.ndarray], groups: Dict[str, np.ndarray],
              n_boot: int, rng: np.random.Generator):
    """Mean over the two halves of miou(sum a) - miou(sum b), and its group-bootstrap draws."""
    d = [float(F.miou(conf_a[h].sum(0)) - F.miou(conf_b[h].sum(0))) for h in ("A", "B")]
    draws = 0.5 * sum(F.boot_delta(conf_a[h], conf_b[h], groups[h], n_boot, rng) for h in ("A", "B"))
    return float(np.mean(d)), draws


def analyse_text(per_dom: Dict[str, Dict], names_x: List[str], experts: List[str], priors: List[str],
                 seen: Sequence[int], n_boot: int, rng: np.random.Generator) -> Dict:
    """per_dom[k] = {"conf0" [n,C,C], "conf_x" [n,Jx,C,C], "conf_mix" [n,C,C], "halves" [n], "groups" [n],
    "choices": {"A": [...], "B": [...]}} aligned with the manifest. Gains in mIoU points over the base."""
    R: Dict = {"per_domain": {}, "experts": experts, "priors": priors}
    draws = {"mix": [], **{p: [] for p in priors}, **{f"mix-{p}": [] for p in priors}}
    for k, d in per_dom.items():
        h = np.asarray(d["halves"])
        m = {x: h == x for x in ("A", "B")}
        g = {x: np.asarray(d["groups"])[m[x]] for x in ("A", "B")}
        base = {x: d["conf0"][m[x]] for x in ("A", "B")}
        mix = {x: d["conf_mix"][m[x]] for x in ("A", "B")}
        e: Dict = {}
        e["mix"], dr = _transfer(mix, base, g, n_boot, rng)
        draws["mix"].append(dr)
        e["mix_ci"] = list(F.ci95(dr))
        for p in priors:
            jp = names_x.index(p)
            pc = {x: d["conf_x"][m[x], jp] for x in ("A", "B")}
            e[p], dr = _transfer(pc, base, g, n_boot, rng)
            draws[p].append(dr)
            e[p + "_ci"] = list(F.ci95(dr))
            e["mix-" + p], dr = _transfer(mix, pc, g, n_boot, rng)
            draws["mix-" + p].append(dr)
            e["mix-" + p + "_ci"] = list(F.ci95(dr))
        # uniform experts on the whole domain (no choice), for context
        b_all = float(F.miou(d["conf0"].sum(0)))
        e["base_miou"] = b_all
        e["uniform"] = {x: float(F.miou(d["conf_x"][:, names_x.index(x)].sum(0))) - b_all for x in experts[1:]}
        # per-class IoU change of the mix (evaluation halves together) and the choices
        e["per_class"] = (np.nan_to_num(F.iou_vec(d["conf_mix"].sum(0))) - np.nan_to_num(F.iou_vec(d["conf0"].sum(0)))).tolist()
        e["choices"] = {x: {CLASSES[c]: experts[a] for c, a in enumerate(d["choices"][x]) if a != 0} for x in ("A", "B")}
        R["per_domain"][k] = e
    mean = {}
    for key, dl in draws.items():
        vals = [R["per_domain"][k][key] for k in per_dom]
        lo, hi = F.ci95(np.mean(dl, axis=0))
        mean[key] = {"mean": float(np.mean(vals)), "ci": [lo, hi]}
    R["mean"] = mean
    pc = np.mean([R["per_domain"][k]["per_class"] for k in per_dom], axis=0) * 100
    R["per_class_mean"] = {"seen": float(np.mean(pc[list(seen)])),
                           "unseen": float(np.mean(np.delete(pc, list(seen)))),
                           "top": {CLASSES[i]: float(pc[i]) for i in np.argsort(-np.abs(pc))[:4]}}
    return R


def decide_text(R: Dict, rule: Dict, repro_ok: bool) -> Dict:
    if not repro_ok:
        return {"label": "NON SI LEGGE", "why": "la base non riproduce l'articolo"}
    m = R["mean"]["mix"]
    holds = m["mean"] >= float(rule["testo_soglia"]) and m["ci"][0] > 0
    beats = {p: (R["mean"]["mix-" + p]["mean"] >= float(rule["testo_nuovo"]) and R["mean"]["mix-" + p]["ci"][0] > 0)
             for p in R["priors"]}
    if holds and all(beats.values()):
        return {"label": "TIENE ED È NUOVA", "why": f"{m['mean']:+.1f} di media sulla base, IC sopra 0, e batte entrambe "
                                                    f"le regole fisse di almeno {rule['testo_nuovo']}"}
    if holds:
        return {"label": "TIENE, MA NON BATTE LE REGOLE FISSE",
                "why": f"{m['mean']:+.1f} di media sulla base, IC sopra 0; contro le regole fisse non basta: è il "
                       "confronto che un revisore chiederebbe"}
    return {"label": "NON TIENE", "why": f"{m['mean']:+.1f} di media sulla base [IC {m['ci'][0]:+.1f}, {m['ci'][1]:+.1f}]: "
                                         f"serve almeno {rule['testo_soglia']} con IC sopra 0"}


def _f(x) -> str:
    return "n/d" if x is None or not np.isfinite(x) else f"{x:+.1f}"


def _lam(name: str) -> str:
    return "λ " + name[1:] if name.startswith("l") else name


def report_lines(R: Dict) -> List[str]:
    L = ["Testo per classe senza etichette (scelta con l'entropia su una metà, applicata all'altra), punti mIoU sopra "
         "S²-Corr [IC 95%]:"]
    pd, mean = R["per_domain"], R["mean"]
    cells = " · ".join(f"{DOMAIN_LABEL[k]} {_f(v['mix'])} [{v['mix_ci'][0]:+.1f},{v['mix_ci'][1]:+.1f}]" for k, v in pd.items())
    L.append(f"  scelta per classe: {cells} · media {_f(mean['mix']['mean'])} [{mean['mix']['ci'][0]:+.1f},{mean['mix']['ci'][1]:+.1f}]")
    for p in R["priors"]:
        L.append(f"  regola fissa {p} (viste dalla base): media {_f(mean[p]['mean'])} [{mean[p]['ci'][0]:+.1f},{mean[p]['ci'][1]:+.1f}]"
                 f" · scelta per classe meno questa: {_f(mean['mix-' + p]['mean'])} "
                 f"[{mean['mix-' + p]['ci'][0]:+.1f},{mean['mix-' + p]['ci'][1]:+.1f}]")
    uni = {x: np.mean([pd[k]["uniform"][x] for k in pd]) for x in R["experts"][1:]}
    L.append("  tutto il testo allo stesso λ (nessuna scelta, media domini): " + " · ".join(f"{_lam(x)} {_f(v)}" for x, v in uni.items()))
    ch = " · ".join(f"{DOMAIN_LABEL[k]} " + (", ".join(f"{c} {_lam(e)}" for c, e in v["choices"]["A"].items()) or "tutte base")
                    for k, v in pd.items())
    L.append(f"  classi cambiate (scelte sulla metà A): {ch}")
    pc = R["per_class_mean"]
    L.append(f"  per classe (media domini): viste {_f(pc['seen'])}, mai viste {_f(pc['unseen'])} · "
             + ", ".join(f"{c} {_f(v)}" for c, v in pc["top"].items()))
    d = R.get("decision")
    if d:
        L.append(f"DECISIONE TESTO: {d['label']} · {d['why']}")
    return L
