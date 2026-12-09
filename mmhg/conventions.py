"""Convention completion ("convenzioni"): first check of the reformulation of 2026-12-09. Exploratory, OUTSIDE the
preregistration of 2026-12-06: it decides nothing there and writes nothing into runs/prereg_v1.

Reformulation. On the OVDG-SS benchmark the large loss is the vocabulary, not the domain. S2-Corr ViT-L, as
re-measured by R3-Seg (arXiv 2612.05079, Table 1), keeps the 7 seen classes at 89 IoU on Cityscapes and 83-85 on
ACDC, BDD and Mapillary, while the 12 unseen classes are at 42 already on Cityscapes (36-46 outside). The worst
unseen classes (rider, terrain, train; police vehicle on RW-10) are carved out of a seen class by the dataset's
convention: in English a cyclist is a person, in Cityscapes a rider. The official loss (binary cross-entropy over
ALL pixels, ignore pixels with all-zero targets) teaches each seen class its convention (a rider is NOT "person"),
but nothing gives the excluded pixels to the unseen name next to it.

Hypothesis. A second base trained with the same recipe but with the ignore pixels left out of the loss (the
"concept" base K) still calls those pixels by the seen class's concept, while the official base O applies the
convention. Their gap marks the pixels that the convention of a seen class excludes from its concept ("carved-out
mass"); handing it to the unseen names that the vocabulary places under that class ("completion") should recover
the carved-out classes without any of their labels.

Per pixel, at full resolution (the official sliding-window scores, sigmoid):
  q_n   score of name n from O (official loss)          k_n   score of name n from K (ignore pixels left out)
  c_s   = max(0, k_s - q_s) for each seen class s with children in a hierarchy
  CC    z_n = q_n for seen names and orphans; for an unseen child u of s
        z_u = q_u + c_s * q_u / sum_{u' child of s} q_u'      (one child: z_u = q_u + c_s);   prediction argmax z
Columns stored per image as 19x19 confusion matrices:
  O             the official base alone
  K             the concept base alone
  MEDIA         argmax (q + k) / 2: a plain ensemble of the two bases (control: is the gain just ensembling?)
  CC            completion with the dataset hierarchy below (PRIMARY)
  CC_testo      completion with a label-free hierarchy: each unseen name under its nearest seen name in O's text
                space (what a method without the dataset's documentation would use)
  CC_scambiato  completion with the dataset hierarchy whose parents are rotated (control: is the gain specific to
                the right parent, or does any extra mass for unseen names help?)
and, per parent of the dataset hierarchy, histograms of c_s over the pixels of each ground-truth class: the AUROC
of c_s between a child's pixels and its parent's pixels is the mechanism readout.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

from .evaluation import conf_group_bootstrap, iou_from_conf

PTS = 100.0

# Cityscapes label categories (cityscapesscripts labels.py: human, vehicle, nature, construction, object), written
# on 2026-12-09 before any 19-class number of this study was seen. Each seen class is the only seen member of its
# category; the unseen members of the category are its children.
HIERARCHY = {
    "person": ["rider"],
    "car": ["truck", "bus", "train", "motorcycle", "bicycle"],
    "vegetation": ["terrain"],
    "building": ["wall", "fence"],
}
ORPHANS = ["pole", "traffic light", "traffic sign"]       # category "object": no seen member, left unchanged
# Control: each group of children moves to the next parent (person -> vegetation -> building -> car -> person).
ROTATION = {"person": "vegetation", "vegetation": "building", "building": "car", "car": "person"}

COLUMNS = ("O", "K", "MEDIA", "CC", "CC_testo", "CC_scambiato")
NB = 101                    # histogram bins of c: bin 0 is c <= ZERO, bins 1..100 split (ZERO, 1] evenly
ZERO = 1e-4

RULE = {
    "main_variant": "clean",            # V clean: the vocabulary question without any shift
    "transfer_variant": "shift:mixed",  # the same images with the repository's synthetic shifts
    "auroc_dead": 0.65,                 # median AUROC below this: the carved-out mass does not mark the children
    "auroc_alive": 0.75,                # median AUROC at least this: the mechanism is there
    "gain_clean_pts": 1.0,              # CC - O on mIoU-19, clean V, with the 95% lower bound above 0
    "gain_shift_pts": 0.5,              # CC - O on mIoU-19, shift:mixed V, with the 95% lower bound above 0
    "seen_drop_max_pts": 0.5,           # CC may lower the 7 seen classes' mean IoU by at most this (clean V)
    "min_child_px": 20000,              # a (parent, child) pair enters the AUROC median only with this many child pixels
    "n_boot": 2000,
    "seed": 0,
}

RULE_TEXT = (
    "Regola fissata il 9 dicembre 2026, prima di addestrare la base «concetto» e prima di vedere "
    "qualsiasi numero a 19 classi di questo studio. Esplorativa, fuori dalla preregistrazione del 6 dicembre. "
    "Immagini: V (446, città di Cityscapes train tenute fuori), vocabolario delle 19 classi; variante principale "
    "pulita, variante di trasferimento shift:mixed. Gerarchia (categorie ufficiali di Cityscapes): person → rider; "
    "car → truck, bus, train, motorcycle, bicycle; vegetation → terrain; building → wall, fence; pole, traffic light, "
    "traffic sign restano come sono. Meccanismo: per ogni coppia (genitore, figlio) con almeno 20.000 pixel del "
    "figlio in V pulito, AUROC della massa ritagliata del genitore tra i pixel del figlio e quelli del genitore; "
    "conta la mediana sulle coppie. MORTA se la mediana è sotto 0,65 oppure se il completamento (CC) non migliora "
    "la mIoU a 19 classi su V pulito (differenza ≤ 0). VIVA se, tutto insieme: CC − O ≥ +1,0 punti su V pulito e "
    "≥ +0,5 su shift:mixed, entrambi con limite basso al 95% sopra zero; CC batte il controllo con i genitori "
    "scambiati e la media dei due modelli, su V pulito, con limite basso sopra zero; la media IoU delle 7 classi "
    "viste non scende più di 0,5 punti; la mediana AUROC è almeno 0,75. MECCANISMO SÌ, REGOLA NO se la mediana è "
    "almeno 0,75 ma manca una condizione di VIVA: una sola revisione della regola di completamento, scelta su R e "
    "mai su V, poi stop. GRIGIA altrimenti: si ripete su ACDC val prima di decidere. Intervalli: bootstrap per "
    "sequenza di Cityscapes, 2000 ricampionamenti, seme 0. Le etichette delle 12 classi nuove servono solo a misurare."
)


# --------------------------------------------------------------------------- hierarchies
def hierarchy_indices(names: Sequence[str], hier: Optional[Dict[str, List[str]]] = None) -> Dict[int, List[int]]:
    """{parent index: [child indices]} of `hier` (default: HIERARCHY) in the vocabulary `names`."""
    hier = HIERARCHY if hier is None else hier
    idx = {n: i for i, n in enumerate(names)}
    missing = [n for p, ch in hier.items() for n in [p, *ch] if n not in idx]
    if missing:
        raise ValueError(f"hierarchy names not in the vocabulary: {missing}")
    out = {idx[p]: [idx[c] for c in ch] for p, ch in hier.items()}
    _check_disjoint(out)
    return out


def rotated(hier_idx: Dict[int, List[int]], names: Sequence[str], rotation: Optional[Dict[str, str]] = None
            ) -> Dict[int, List[int]]:
    """The control hierarchy: the children of p go to rotation[p]."""
    rotation = ROTATION if rotation is None else rotation
    idx = {n: i for i, n in enumerate(names)}
    out: Dict[int, List[int]] = {}
    for p, ch in hier_idx.items():
        q = idx[rotation[names[p]]]
        out.setdefault(q, []).extend(ch)
    _check_disjoint(out)
    if any(sorted(out.get(p, [])) == sorted(ch) for p, ch in hier_idx.items()):
        raise ValueError("the rotation leaves a group of children under its own parent")
    return out


def text_hierarchy(names: Sequence[str], seen_idx: Sequence[int], emb: np.ndarray) -> Dict[int, List[int]]:
    """Label-free hierarchy: every unseen name under the seen name with the highest cosine of the text embeddings
    (rows of emb are normalised embeddings of `names`)."""
    E = np.asarray(emb, float)
    E = E / np.linalg.norm(E, axis=1, keepdims=True)
    seen = list(seen_idx)
    out: Dict[int, List[int]] = {s: [] for s in seen}
    for u in range(len(names)):
        if u in seen:
            continue
        s = seen[int(np.argmax(E[seen] @ E[u]))]
        out[s].append(u)
    return {s: ch for s, ch in out.items() if ch}


def _check_disjoint(h: Dict[int, List[int]]):
    allc = [c for ch in h.values() for c in ch]
    if len(allc) != len(set(allc)) or any(p in allc for p in h):
        raise ValueError(f"children must be disjoint and never parents: {h}")


# --------------------------------------------------------------------------- per image (GPU or CPU, torch)
def carved_mass(q, k, parents: Sequence[int]):
    """{s: max(0, k_s - q_s)} for each parent s; q, k: [C, H, W] scores in [0, 1]."""
    return {int(s): (k[s].float() - q[s].float()).clamp_min(0.0) for s in parents}


def complete(q, c: Dict[int, "object"], hier_idx: Dict[int, List[int]]):
    """z = q, plus for each child u of s: c_s * q_u / sum of q over the children of s (all of c_s with one child)."""
    import torch
    z = q.float().clone()
    for s, ch in hier_idx.items():
        if not ch:
            continue
        idx = torch.as_tensor(ch, device=q.device, dtype=torch.long)
        qc = q[idx].float()
        share = qc / qc.sum(0, keepdim=True).clamp_min(1e-12) if len(ch) > 1 else torch.ones_like(qc)
        z[idx] = qc + c[int(s)][None] * share
    return z


def bin_of(x):
    """Histogram bin of c in [0, 1]: 0 for c <= ZERO, else ceil(c * (NB - 1)) clipped to 1..NB-1."""
    import torch
    b = torch.ceil(x.float().clamp(0, 1) * (NB - 1)).long().clamp(1, NB - 1)
    return torch.where(x <= ZERO, torch.zeros_like(b), b)


def confusion(pred, lab, C: int) -> np.ndarray:
    import torch
    v = lab != 255
    if v.any() and (int(lab[v].max()) >= C or int(pred.max()) >= C):
        raise ValueError("label or prediction outside [0, C)")
    i = lab[v].long() * C + pred[v].long()
    return torch.bincount(i, minlength=C * C).reshape(C, C).cpu().numpy().astype(np.int64)


def per_image(q, k, lab, hiers: Dict[str, Dict[int, List[int]]], hist_parents: Sequence[int], C: int):
    """Confusion matrices of COLUMNS [len(COLUMNS), C, C] and histograms of c_s [len(hist_parents), C, NB] for one
    image. q, k: [C, H, W] scores of O and K; lab: [H, W] (255 = ignore); hiers: {"CC": .., "CC_testo": ..,
    "CC_scambiato": ..}."""
    import torch
    if q.shape != k.shape or q.shape[0] != C or tuple(q.shape[1:]) != tuple(lab.shape):
        raise ValueError(f"shapes: q {tuple(q.shape)}, k {tuple(k.shape)}, lab {tuple(lab.shape)}, C {C}")
    parents = sorted({int(s) for h in hiers.values() for s in h} | {int(s) for s in hist_parents})
    c = carved_mass(q, k, parents)
    preds = {"O": q.argmax(0), "K": k.argmax(0), "MEDIA": (q.float() + k.float()).argmax(0)}
    for name in ("CC", "CC_testo", "CC_scambiato"):
        preds[name] = complete(q, c, hiers[name]).argmax(0)
    cms = np.stack([confusion(preds[n], lab, C) for n in COLUMNS])
    v = lab != 255
    labv = lab[v].long()
    hist = np.zeros((len(hist_parents), C, NB), np.int64)
    for j, s in enumerate(hist_parents):
        b = bin_of(c[int(s)][v])
        hist[j] = torch.bincount(labv * NB + b, minlength=C * NB).reshape(C, NB).cpu().numpy()
    return cms, hist


# --------------------------------------------------------------------------- store (resumable, per variant)
class Store:
    """Per image: confusion matrices [n, len(COLUMNS), C, C], histograms [n, P, C, NB], ids, groups.
    Files <path>.npz and <path>.json; a store written with another setup (meta) is refused."""

    def __init__(self, path, C: int, P: int, meta: Dict):
        self.path, self.C, self.P = Path(path), int(C), int(P)
        self.meta = json.loads(json.dumps({**meta, "columns": list(COLUMNS), "nb": NB, "zero": ZERO}))
        self.ids: List[str] = []
        self.groups: List[str] = []
        self.cms: List[np.ndarray] = []
        self.hist: List[np.ndarray] = []
        jp, zp = self._files()
        if jp.exists() and zp.exists():
            old = json.loads(jp.read_text())
            if old.get("meta") != self.meta:
                raise SystemExit(f"{jp}: written with another setup; delete it to start over")
            z = np.load(zp, allow_pickle=False)
            self.ids, self.groups = [str(x) for x in z["ids"]], [str(x) for x in z["groups"]]
            self.cms, self.hist = list(z["cms"]), list(z["hist"])

    def _files(self):
        return self.path.with_suffix(".json"), self.path.with_suffix(".npz")

    def has(self, iid: str) -> bool:
        return iid in set(self.ids)

    def add(self, iid: str, group: str, cms: np.ndarray, hist: np.ndarray):
        if cms.shape != (len(COLUMNS), self.C, self.C) or hist.shape != (self.P, self.C, NB):
            raise ValueError(f"shapes {cms.shape} {hist.shape}")
        self.ids.append(str(iid)); self.groups.append(str(group))
        self.cms.append(cms.astype(np.int64)); self.hist.append(hist.astype(np.int64))

    def save(self):
        jp, zp = self._files()
        zp.parent.mkdir(parents=True, exist_ok=True)
        tmp = zp.with_name(zp.stem + ".tmp.npz")
        np.savez_compressed(tmp, ids=np.array(self.ids), groups=np.array(self.groups),
                            cms=np.array(self.cms, np.int64).reshape(-1, len(COLUMNS), self.C, self.C),
                            hist=np.array(self.hist, np.int64).reshape(-1, self.P, self.C, NB))
        tmp.replace(zp)
        tj = jp.with_name(jp.name + ".tmp")
        tj.write_text(json.dumps({"meta": self.meta, "n": len(self.ids)}, indent=1))
        tj.replace(jp)

    def arrays(self, ids: Optional[Sequence[str]] = None) -> Dict:
        order = list(range(len(self.ids))) if ids is None else [self.ids.index(i) for i in ids]
        return {"ids": [self.ids[i] for i in order], "groups": [self.groups[i] for i in order],
                "cms": np.array([self.cms[i] for i in order], np.int64).reshape(-1, len(COLUMNS), self.C, self.C),
                "hist": np.array([self.hist[i] for i in order], np.int64).reshape(-1, self.P, self.C, NB)}


# --------------------------------------------------------------------------- readouts (CPU)
def miou(cm: np.ndarray, classes: Sequence[int]) -> float:
    """Mean IoU (points) over the classes of `classes` that have ground-truth pixels; nan if none."""
    iou = iou_from_conf(cm)
    idx = [c for c in classes if cm[c].sum() > 0]
    return float(np.mean(iou[idx])) * PTS if idx else float("nan")


def auroc_hist(pos: np.ndarray, neg: np.ndarray) -> float:
    """P(c_pos > c_neg) + P(same bin) / 2 from two histograms over the same ordered bins."""
    pos = np.asarray(pos, float); neg = np.asarray(neg, float)
    npos, nneg = pos.sum(), neg.sum()
    if npos <= 0 or nneg <= 0:
        return float("nan")
    below = np.concatenate([[0.0], np.cumsum(neg)[:-1]])
    return float((pos * (below + 0.5 * neg)).sum() / (npos * nneg))


def groups_of(names: Sequence[str], seen_idx: Sequence[int]) -> Dict[str, List[int]]:
    idx = {n: i for i, n in enumerate(names)}
    carved = [idx[c] for ch in HIERARCHY.values() for c in ch]
    return {"tutte (19)": list(range(len(names))), "viste (7)": sorted(seen_idx),
            "nuove (12)": [i for i in range(len(names)) if i not in seen_idx],
            "ritagliate (9)": sorted(carved), "orfane (3)": sorted(idx[n] for n in ORPHANS)}


def summarize(arr: Dict, names: Sequence[str], seen_idx: Sequence[int], hist_parents: Sequence[int],
              n_boot: int = RULE["n_boot"], seed: int = RULE["seed"]) -> Dict:
    """All readouts of one variant from the stored arrays."""
    C = len(names)
    cms = arr["cms"]
    tot = cms.sum(0)                                      # [len(COLUMNS), C, C]
    col = {n: j for j, n in enumerate(COLUMNS)}
    grp = groups_of(names, seen_idx)
    f19 = lambda m: miou(m, range(C))                    # noqa: E731
    fseen = lambda m: miou(m, seen_idx)                  # noqa: E731
    out: Dict = {"n_images": int(cms.shape[0]), "groups": {}, "per_class": {}, "deltas": {}, "where": {},
                 "auroc": {}, "pixels": {names[c]: int(tot[col["O"], c].sum()) for c in range(C)}}
    for n in COLUMNS:
        out["groups"][n] = {g: miou(tot[col[n]], ids) for g, ids in grp.items()}
        iou = iou_from_conf(tot[col[n]])
        out["per_class"][n] = {names[c]: (float(iou[c]) * PTS if tot[col[n], c].sum() > 0 else float("nan"))
                               for c in range(C)}
    pairs = [("CC", "O"), ("CC_testo", "O"), ("CC_scambiato", "O"), ("MEDIA", "O"), ("K", "O"),
             ("CC", "CC_scambiato"), ("CC", "MEDIA")]
    for a, b in pairs:
        out["deltas"][f"{a}-{b}"] = conf_group_bootstrap(cms[:, col[a]], cms[:, col[b]], arr["groups"], f19,
                                                         n_boot=n_boot, seed=seed)
    out["deltas"]["viste: CC-O"] = conf_group_bootstrap(cms[:, col["CC"]], cms[:, col["O"]], arr["groups"], fseen,
                                                        n_boot=n_boot, seed=seed)
    parent_of = {c: p for p, ch in hierarchy_indices(names).items() for c in ch}
    for n in ("O", "K"):
        w = {}
        for u in range(C):
            if u in seen_idx:
                continue
            row = tot[col[n], u].astype(float)
            s = row.sum()
            if s <= 0:
                continue
            p = parent_of.get(u)
            other_seen = sum(row[j] for j in seen_idx if j != p)
            other_new = sum(row[j] for j in range(C) if j not in seen_idx and j != u)
            w[names[u]] = {"giusta": 100 * row[u] / s, "genitore": (100 * row[p] / s) if p is not None else None,
                           "altre viste": 100 * other_seen / s, "altre nuove": 100 * other_new / s,
                           "genitore_nome": names[p] if p is not None else None, "pixel": int(s)}
        out["where"][n] = w
    H = arr["hist"].sum(0)                                # [P, C, NB]
    hp = {int(s): j for j, s in enumerate(hist_parents)}
    for p, ch in hierarchy_indices(names).items():
        for u in ch:
            pos, neg = H[hp[p], u], H[hp[p], p]
            rest = H[hp[p]].sum(0) - pos
            out["auroc"][f"{names[p]} → {names[u]}"] = {
                "auroc_vs_genitore": auroc_hist(pos, neg), "auroc_vs_resto": auroc_hist(pos, rest),
                "pixel_figlio": int(pos.sum()), "quota_figlio_con_massa": float(pos[1:].sum() / max(pos.sum(), 1)),
                "quota_genitore_con_massa": float(neg[1:].sum() / max(neg.sum(), 1))}
    return out


def median_auroc(summary: Dict, min_px: int = RULE["min_child_px"]) -> Dict:
    vals = {k: v["auroc_vs_genitore"] for k, v in summary["auroc"].items()
            if v["pixel_figlio"] >= min_px and np.isfinite(v["auroc_vs_genitore"])}
    return {"median": float(np.median(list(vals.values()))) if vals else float("nan"), "pairs": vals}


def verdict(main: Dict, transfer: Dict, rule: Optional[Dict] = None) -> Dict:
    """Reading of RULE_TEXT on the summaries of the main (clean) and transfer (shift:mixed) variants."""
    r = RULE if rule is None else rule
    med = median_auroc(main, r["min_child_px"])["median"]
    d = main["deltas"]["CC-O"]; ds = transfer["deltas"]["CC-O"]
    drot = main["deltas"]["CC-CC_scambiato"]; dmed = main["deltas"]["CC-MEDIA"]
    seen_drop = -main["deltas"]["viste: CC-O"]["delta"]
    checks = {
        "mediana AUROC ≥ %.2f" % r["auroc_alive"]: bool(np.isfinite(med) and med >= r["auroc_alive"]),
        "CC − O pulito ≥ +%.1f, limite basso > 0" % r["gain_clean_pts"]: bool(d["delta"] >= r["gain_clean_pts"] and d["lo"] > 0),
        "CC − O shift:mixed ≥ +%.1f, limite basso > 0" % r["gain_shift_pts"]: bool(ds["delta"] >= r["gain_shift_pts"] and ds["lo"] > 0),
        "CC batte i genitori scambiati (limite basso > 0)": bool(drot["lo"] > 0),
        "CC batte la media dei due modelli (limite basso > 0)": bool(dmed["lo"] > 0),
        "viste: calo ≤ %.1f" % r["seen_drop_max_pts"]: bool(seen_drop <= r["seen_drop_max_pts"]),
    }
    if (np.isfinite(med) and med < r["auroc_dead"]) or not d["delta"] > 0:
        v = "MORTA"
    elif all(checks.values()):
        v = "VIVA"
    elif np.isfinite(med) and med >= r["auroc_alive"]:
        v = "MECCANISMO SÌ, REGOLA NO"
    else:
        v = "GRIGIA"
    return {"verdict": v, "median_auroc": med, "checks": checks, "seen_drop": seen_drop}


# --------------------------------------------------------------------------- report (Italian, for the user)
def _f(x, nd=1, sign=False):
    if x is None or (isinstance(x, float) and not math.isfinite(x)):
        return "n.d."
    return f"{x:+.{nd}f}" if sign else f"{x:.{nd}f}"


GROUP_KEYS = ("tutte (19)", "viste (7)", "nuove (12)", "ritagliate (9)", "orfane (3)")


def _meta_lines(meta: Dict) -> List[str]:
    fi = meta.get("frac_ignored")
    bo, bk = meta.get("base_O") or {}, meta.get("base_K") or {}
    L = [f"Codice {meta.get('commit', '?')} · base ufficiale O {str(meta.get('O_sha', '?'))[:12]} · base concetto K "
         f"{str(meta.get('K_sha', '?'))[:12]} · regola {meta.get('rule_sha', '?')}",
         f"Pixel esclusi dalla perdita di K: {_f(100 * fi) if fi is not None else 'n.d.'}% · mIoU-7 su V a fine "
         f"addestramento: O {_f(bo.get('miou7_V'))}, K {_f(bk.get('miou7_V'))}"]
    if meta.get("banner"):
        L.insert(0, meta["banner"])
    for w in [meta.get("warning")] + list(meta.get("incomplete") or []):
        if w:
            L.append(f"ATTENZIONE: {w}")
    for c in meta.get("cross_check") or []:
        L.append(f"Controllo con classi19 ({c['variant']}, stessa base O, {c['images']} immagini): pixel diversi "
                 f"{100 * c['frac_moved']:.3f}%, mIoU-19 {_f(c['miou_O'], 2)} qui contro {_f(c['miou_classi19'], 2)}")
    return L


def _hier_line(meta: Dict, key: str = "CC_testo") -> Optional[str]:
    h = (meta.get("hierarchies") or {}).get(key)
    return ("Gerarchia dal testo (senza etichette): " + "; ".join(f"{p} → {', '.join(ch)}" for p, ch in h.items())
            if h else None)


def short_md(summ: Dict[str, Dict], ver: Dict, names: Sequence[str], seen_idx: Sequence[int], meta: Dict) -> str:
    """The block printed for the thread (about 40 lines): verdict, checks, group means, the differences of the rule,
    the mechanism readout and the carved-out classes."""
    main, transfer = RULE["main_variant"], RULE["transfer_variant"]
    L = [f"Convenzioni · verdetto: {ver['verdict']} · mediana AUROC {_f(ver['median_auroc'], 3)}"] + _meta_lines(meta)
    for k, ok in ver["checks"].items():
        L.append(f"- {'sì' if ok else 'no'} · {k}")
    for var in (main, transfer):
        s = summ[var]
        L.append(f"[{var}, {s['n_images']} immagini] mIoU: tutte / viste / nuove / ritagliate / orfane")
        for n in COLUMNS:
            g = s["groups"][n]
            L.append(f"  {n:<13} " + " / ".join(_f(g[k]) for k in GROUP_KEYS))
        for k in ("CC-O", "CC_testo-O", "CC-CC_scambiato", "CC-MEDIA", "K-O", "viste: CC-O"):
            d = s["deltas"][k]
            L.append(f"  {k:<16} {_f(d['delta'], 2, True)} ({_f(d['lo'], 2, True)} … {_f(d['hi'], 2, True)})")
    s = summ[main]
    L.append(f"AUROC della massa ritagliata, figlio contro genitore ({main}): " + "; ".join(
        f"{k} {_f(a['auroc_vs_genitore'], 2)}" for k, a in s["auroc"].items()))
    carved = [names[c] for c in groups_of(names, seen_idx)["ritagliate (9)"]]
    L.append(f"IoU delle ritagliate, O → CC ({main}): " + ", ".join(
        f"{u} {_f(s['per_class']['O'][u])}→{_f(s['per_class']['CC'][u])}" for u in carved))
    h = _hier_line(meta)
    if h:
        L.append(h)
    return "\n".join(L) + "\n"


def report_md(summ: Dict[str, Dict], ver: Dict, names: Sequence[str], seen_idx: Sequence[int], meta: Dict) -> str:
    L = ["# Convenzioni: primo controllo del completamento", ""] + _meta_lines(meta) + [
         "", f"**Verdetto: {ver['verdict']}** (mediana AUROC {_f(ver['median_auroc'], 3)})", ""]
    for k, ok in ver["checks"].items():
        L.append(f"- {'sì' if ok else 'no'} · {k}")
    h = _hier_line(meta)
    if h:
        L += ["", h]
    for var, s in summ.items():
        L += ["", f"## {var} ({s['n_images']} immagini)", "",
              "| colonna | tutte (19) | viste (7) | nuove (12) | ritagliate (9) | orfane (3) |", "|---|---|---|---|---|---|"]
        for n in COLUMNS:
            g = s["groups"][n]
            L.append(f"| {n} | " + " | ".join(_f(g[k]) for k in GROUP_KEYS) + " |")
        L += ["", "| differenza (mIoU 19) | stima | 95% |", "|---|---|---|"]
        for k, d in s["deltas"].items():
            L.append(f"| {k} | {_f(d['delta'], 2, True)} | {_f(d['lo'], 2, True)} … {_f(d['hi'], 2, True)} |")
        L += ["", "| coppia | AUROC figlio vs genitore | figlio vs resto | pixel figlio | figlio con massa | genitore con massa |",
              "|---|---|---|---|---|---|"]
        for k, a in s["auroc"].items():
            L.append(f"| {k} | {_f(a['auroc_vs_genitore'], 3)} | {_f(a['auroc_vs_resto'], 3)} | {a['pixel_figlio']} | "
                     f"{_f(100 * a['quota_figlio_con_massa'])}% | {_f(100 * a['quota_genitore_con_massa'])}% |")
        L += ["", "Dove vanno i pixel delle classi nuove (percentuali della riga; O base ufficiale, K base concetto):", "",
              "| classe | giusta O | genitore O | genitore K | altre viste O | altre nuove O |", "|---|---|---|---|---|---|"]
        for u, w in s["where"]["O"].items():
            wk = s["where"]["K"].get(u, {})
            par = f"{_f(w['genitore'])} ({w['genitore_nome']})" if w["genitore"] is not None else "-"
            park = _f(wk.get("genitore")) if wk.get("genitore") is not None else "-"
            L.append(f"| {u} | {_f(w['giusta'])} | {par} | {park} | {_f(w['altre viste'])} | {_f(w['altre nuove'])} |")
        L += ["", "IoU per classe, O → CC:", ""]
        L.append(", ".join(f"{names[c]} {_f(s['per_class']['O'][names[c]])}→{_f(s['per_class']['CC'][names[c]])}"
                           for c in range(len(names))))
    return "\n".join(L) + "\n"
