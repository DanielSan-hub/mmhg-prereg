"""Per-class choice among adapters on 19 classes. Exploratory, added on 2026-12-09 after the margin check's
STOP; outside the preregistration and deciding nothing in it.

Question: does choosing a candidate per CLASS pay where choosing one per image did not?

Candidates: the base ("0"), the four adapters of the margin check, and the same four at strength 2
(W + 2·D, mixtures "<id>@2"). Each runs on R and V, clean and shift:mixed, with the 19-class Cityscapes
vocabulary: the 7 seen classes of CS-7 and 12 classes that no model here was trained on. Stored per image:
the 19x19 confusion matrix of each candidate and label-free statistics of its scores per predicted class.

Assignments class -> candidate are chosen on R and written to a file before any image of V is read.
On V each assignment is applied by routing the scores: the score of class c is taken from the candidate
assigned to c, then argmax. That is one segmentation, produced by one forward pass of each candidate used,
unlike the mean of per-class best IoUs of different candidates (an optimistic ceiling, reported apart).
  oracle_R     per class, the candidate with the best IoU on R, all 19 classes. It reads the labels of the
               unseen classes on R: an ORACLE, never a method.
  seen_R       per seen class, the best IoU on R (labels of the seen classes only); unseen classes: the base.
  seen_R_text  as seen_R; each unseen class takes the choice of its nearest seen class in text space.
  entropy_R    no labels: per class, the lowest mean normalized entropy over the pixels where the candidate
               predicts that class, among candidates that keep at least half of the base's pixels of it.
The labels of the 12 unseen classes are read only to measure and for oracle_R.
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

from .evaluation import conf_group_bootstrap, iou_from_conf, spearman

PTS = 100.0
ROUTES = ("oracle_R", "seen_R", "seen_R_text", "entropy_R")
LEGIT = ("seen_R", "seen_R_text", "entropy_R")      # routes that a method could use (no unseen labels)
MIN_PIXELS = 1000          # entropy_R: a candidate must predict the class on at least this many pixels of R
MIN_KEEP = 0.5             # ... and on at least half as many pixels as the base
STATS = ("n_pred", "entropy_sum", "conf_sum", "mass")


# --------------------------------------------------------------------------- per image (GPU)
def class_stats(p, pred=None) -> np.ndarray:
    """Label-free statistics of the scores p [C, H, W] (any float dtype) per predicted class, [4, C] float64:
    pixels predicted as c; sum over them of the normalized entropy of p / sum(p) (0..1); sum over them of
    p_c; sum of p_c over all pixels."""
    import torch
    p = p.float()
    C = p.shape[0]
    if pred is None:
        pred = p.argmax(0)
    flat = pred.flatten()
    q = p / p.sum(0, keepdim=True).clamp_min(1e-12)
    ent = (-(q * q.clamp_min(1e-12).log()).sum(0) / math.log(C)).flatten().double()
    conf = p.gather(0, pred[None])[0].flatten().double()
    z = lambda: torch.zeros(C, dtype=torch.float64, device=p.device)       # noqa: E731
    n = torch.bincount(flat, minlength=C).double()
    return torch.stack([n, z().index_add_(0, flat, ent), z().index_add_(0, flat, conf),
                        p.flatten(1).double().sum(1)]).cpu().numpy()


def confusion_t(pred, lab, C: int) -> np.ndarray:
    """Confusion matrix [gt, pred] on the device of `pred` (lab: tensor, 255 = ignore)."""
    import torch
    v = lab != 255
    if v.any() and (int(lab[v].max()) >= C or int(pred.max()) >= C):
        raise ValueError("label or prediction outside [0, C)")
    idx = lab[v].long() * C + pred[v].long()
    return torch.bincount(idx, minlength=C * C).reshape(C, C).cpu().numpy().astype(np.int64)


class Router:
    """Two ways to apply an assignment class -> candidate (assign[c]) on one image:
      <name>        score routing: class c takes its score map from candidate assign[c], then argmax over classes;
      <name>+claim  as FLOSS (ICCV 2025, Eq. 7) with one expert per class: candidate assign[c] claims the pixels
                    where its own argmax is c; among claims the highest score wins; unclaimed pixels keep the
                    base's prediction. Secondary: the reading rule uses score routing only."""

    def __init__(self, assign: Dict[str, Sequence[str]]):
        self.assign = {k: [str(x) for x in v] for k, v in assign.items()}
        self.start()

    @property
    def columns(self) -> List[str]:
        return [n for k in self.assign for n in (k, k + "+claim")]

    def start(self):
        self.buf, self.filled, self.claim, self.base_pred = {}, {}, {}, None

    def feed(self, cid: str, p, pred=None):
        import torch
        if pred is None:
            pred = p.argmax(0)
        if str(cid) == "0":
            self.base_pred = pred
        for name, a in self.assign.items():
            cls = [c for c, x in enumerate(a) if x == str(cid)]
            if not cls:
                continue
            if name not in self.buf:
                self.buf[name] = torch.zeros_like(p)
                self.filled[name] = np.zeros(len(a), bool)
                self.claim[name] = (torch.full(pred.shape, -1, dtype=torch.long, device=p.device),
                                    torch.full(pred.shape, -1.0, dtype=torch.float32, device=p.device))
            idx = torch.tensor(cls, device=p.device)
            self.buf[name][idx] = p[idx]
            self.filled[name][cls] = True
            best_cls, best_conf = self.claim[name]
            mine = torch.isin(pred, idx)
            conf = p.gather(0, pred[None])[0].float()
            upd = mine & (conf > best_conf)
            best_cls[upd] = pred[upd]
            best_conf[upd] = conf[upd]

    def preds(self):
        if self.base_pred is None:
            raise RuntimeError("the base was not fed: the claim fusion has no fallback")
        out = {}
        for name in self.assign:
            if name not in self.buf or not self.filled[name].all():
                raise RuntimeError(f"route {name}: classes without a score from their candidate")
            out[name] = self.buf[name].argmax(0)
            best_cls = self.claim[name][0]
            out[name + "+claim"] = best_cls.where(best_cls >= 0, self.base_pred)
        return out


class Block:
    """Resumable per-image store of one (split, variant): confusion matrices [n, K, C, C] (the candidates, then
    the routes), label-free statistics [n, J, 4, C] of the candidates, image ids and groups.
    Files: <path>.npz and <path>.json. A store written with other columns or adapters is refused."""

    def __init__(self, path, cols: Sequence[str], n_cands: int, C: int, meta: Dict):
        self.path, self.cols, self.J, self.C = Path(path), [str(c) for c in cols], int(n_cands), int(C)
        self.meta = json.loads(json.dumps(meta))
        self.ids, self.groups, self.cms, self.stats = [], [], [], []
        jp, zp = self._files()
        if jp.exists() and zp.exists():
            old = json.loads(jp.read_text())
            if old["cols"] != self.cols or old["meta"] != self.meta:
                raise SystemExit(f"{self.path}: saved with other candidates, routes or adapters; "
                                 "delete its .npz and .json to recompute")
            z = np.load(zp, allow_pickle=False)
            self.ids = [str(x) for x in z["ids"]]
            self.groups = [str(x) for x in z["groups"]]
            self.cms, self.stats = list(z["cms"]), list(z["stats"])
        self._have = set(self.ids)

    def _files(self):
        return Path(str(self.path) + ".json"), Path(str(self.path) + ".npz")

    def has(self, iid: str) -> bool:
        return iid in self._have

    def add(self, iid: str, group: str, cms: np.ndarray, stats: np.ndarray):
        if iid in self._have:
            raise ValueError(f"{iid} already stored")
        assert cms.shape == (len(self.cols), self.C, self.C) and stats.shape == (self.J, len(STATS), self.C)
        self.ids.append(iid); self.groups.append(group)
        self.cms.append(cms.astype(np.int64)); self.stats.append(stats.astype(np.float64))
        self._have.add(iid)

    def save(self):
        jp, zp = self._files()
        zp.parent.mkdir(parents=True, exist_ok=True)
        tmp = zp.with_name(zp.name + ".tmp.npz")
        C, K, J = self.C, len(self.cols), self.J
        np.savez_compressed(tmp, ids=np.array(self.ids, dtype=str), groups=np.array(self.groups, dtype=str),
                            cms=np.stack(self.cms) if self.cms else np.zeros((0, K, C, C), np.int64),
                            stats=np.stack(self.stats) if self.stats else np.zeros((0, J, len(STATS), C)))
        os.replace(tmp, zp)
        tj = jp.with_name(jp.name + ".tmp")
        tj.write_text(json.dumps({"cols": self.cols, "meta": self.meta, "n_images": len(self.ids)}, indent=1))
        os.replace(tj, jp)

    def arrays(self, ids: Optional[Sequence[str]] = None) -> Dict:
        """Arrays in the order of `ids` (all of them must be stored), or in storage order."""
        order = list(range(len(self.ids))) if ids is None else [self.ids.index(i) for i in ids]
        if ids is not None and len(set(ids)) != len(ids):
            raise ValueError("duplicate image ids")
        return {"ids": [self.ids[k] for k in order], "groups": [self.groups[k] for k in order], "cols": self.cols,
                "cands": self.cols[:self.J], "cms": np.stack([self.cms[k] for k in order]),
                "stats": np.stack([self.stats[k] for k in order])}


# --------------------------------------------------------------------------- assignments (CPU, from R)
def _iou_pts(cm_sum: np.ndarray) -> np.ndarray:
    """[J, C] IoU in points from summed confusion matrices [J, C, C]."""
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.stack([iou_from_conf(cm_sum[j]) for j in range(cm_sum.shape[0])]) * PTS


def choose_assignments(cms: np.ndarray, stats: np.ndarray, cands: Sequence[str], seen: Sequence[int],
                       text_emb: Optional[np.ndarray]) -> Dict:
    """cms [n, J, C, C] and stats [n, J, 4, C] of the candidates on R (cands[0] == '0').
    Returns {route: [candidate id per class]} plus the evidence behind each choice."""
    cands = [str(c) for c in cands]
    assert cands[0] == "0", "the base must be the first candidate"
    tot = cms.sum(0)                                                     # [J, C, C]
    J, C = tot.shape[0], tot.shape[-1]
    gt = tot[0].sum(1)
    iou = _iou_pts(tot)
    seen = [int(s) for s in seen]
    unseen = [c for c in range(C) if c not in set(seen)]

    def best_iou(c):
        if gt[c] == 0 or not np.isfinite(iou[:, c]).all():
            return 0
        return int(np.argmax(iou[:, c]))                                 # ties: the first, i.e. the base

    oracle = [best_iou(c) for c in range(C)]
    seen_r = [oracle[c] if c in seen else 0 for c in range(C)]
    seen_text, nearest = list(seen_r), {}
    if text_emb is not None:
        E = np.asarray(text_emb, float)
        E = E / np.linalg.norm(E, axis=1, keepdims=True)
        for u in unseen:
            s = seen[int(np.argmax(E[u] @ E[seen].T))]
            nearest[u] = s
            seen_text[u] = seen_r[s]
    st = stats.sum(0)                                                    # [J, 4, C]
    n_pred, ent = st[:, 0], st[:, 1]
    with np.errstate(invalid="ignore", divide="ignore"):
        mean_ent = np.where(n_pred > 0, ent / np.maximum(n_pred, 1), np.nan)
    entropy_r = []
    for c in range(C):
        ok = [j for j in range(J) if n_pred[j, c] >= MIN_PIXELS and n_pred[j, c] >= MIN_KEEP * n_pred[0, c]]
        if 0 not in ok:
            entropy_r.append(0)
            continue
        entropy_r.append(int(min(ok, key=lambda j: (mean_ent[j, c], j))))
    out = {"oracle_R": oracle, "seen_R": seen_r, "seen_R_text": seen_text if text_emb is not None else None,
           "entropy_R": entropy_r}
    routes = {k: [cands[j] for j in v] for k, v in out.items() if v is not None}
    return {"routes": routes, "candidates": cands, "iou_R": iou.tolist(), "gt_pixels_R": gt.tolist(),
            "mean_entropy_R": mean_ent.tolist(), "n_pred_R": n_pred.tolist(),
            "nearest_seen": {int(k): int(v) for k, v in nearest.items()},
            "rules": {"min_pixels": MIN_PIXELS, "min_keep": MIN_KEEP}}


# --------------------------------------------------------------------------- analysis (CPU)
def _miou(cm: np.ndarray, classes: Sequence[int]) -> float:
    iou = iou_from_conf(cm)
    idx = [c for c in classes if cm[c].sum() > 0]
    return float(np.mean(iou[idx])) * PTS if idx else float("nan")


def _corr(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 3 or x[ok].std() == 0 or y[ok].std() == 0:
        return {"pearson": float("nan"), "spearman": float("nan"), "n": int(ok.sum())}
    return {"pearson": float(np.corrcoef(x[ok], y[ok])[0, 1]), "spearman": float(spearman(x[ok], y[ok])),
            "n": int(ok.sum())}


def analyse(R: Dict, V: Dict, assign: Dict, names: Sequence[str], seen: Sequence[int],
            probe_stats: Optional[Dict] = None, n_boot: int = 2000, seed: int = 0) -> Dict:
    """R, V: {"ids", "groups", "cols", "cms" [n, K, C, C], "stats" [n, J, 4, C], "cands"} of one variant;
    V's cols are the candidates followed by the routes."""
    cands = list(R["cands"])
    J, C = len(cands), len(names)
    seen = [int(s) for s in seen]
    unseen = [c for c in range(C) if c not in set(seen)]
    allc = list(range(C))
    totR = R["cms"][:, :J].sum(0)
    totV = V["cms"].sum(0)
    colV = list(V["cols"])
    jV = [colV.index(c) for c in cands]
    iouR, iouV = _iou_pts(totR), _iou_pts(totV[jV])
    gtV = totV[jV[0]].sum(1)
    gR, gV = iouR[1:] - iouR[0], iouV[1:] - iouV[0]                     # [J-1, C] gains over the base

    def scores(cm):
        return {"miou19": _miou(cm, allc), "miou_seen": _miou(cm, seen), "miou_unseen": _miou(cm, unseen)}

    res = {"candidates": cands, "classes": list(names), "seen": [names[s] for s in seen],
           "unseen_with_gt_V": [names[u] for u in unseen if gtV[u] > 0],
           "n_images": {"R": len(R["ids"]), "V": len(V["ids"])}, "n_groups_V": len(set(V["groups"])),
           "iou_R": iouR.tolist(), "iou_V": iouV.tolist(), "gt_pixels_V": gtV.tolist()}
    res["per_candidate_V"] = {c: scores(totV[jV[j]]) for j, c in enumerate(cands)}
    res["per_candidate_R"] = {c: scores(totR[j]) for j, c in enumerate(cands)}
    # reliability: per-class gains on R and on V (different cities)
    pairs = lambda cls: (gR[:, cls].ravel(), gV[:, cls].ravel())          # noqa: E731
    res["gain_R_vs_V"] = {"all": _corr(*pairs(allc)), "seen": _corr(*pairs(seen)), "unseen": _corr(*pairs(unseen))}
    res["max_abs_gain_V"] = {"seen": float(np.nanmax(np.abs(gV[:, seen]))),
                             "unseen": float(np.nanmax(np.abs(gV[:, unseen])))}
    # best fixed candidate, chosen on R by the 19-class mIoU
    fixed = max(range(J), key=lambda j: (res["per_candidate_R"][cands[j]]["miou19"], -j))
    res["fixed_R"] = cands[fixed]
    f19 = lambda cm: _miou(cm, allc)                                     # noqa: E731
    CMV = V["cms"]
    jf = colV.index(cands[fixed])
    res["routes"] = {}
    for r in [n for k in assign["routes"] for n in (k, k + "+claim", k + "+mix")]:
        if r not in colV:
            continue
        jr = colV.index(r)
        d = conf_group_bootstrap(CMV[:, jr], CMV[:, jf], V["groups"], f19, n_boot=n_boot, seed=seed)
        b = conf_group_bootstrap(CMV[:, jr], CMV[:, jV[0]], V["groups"], f19, n_boot=n_boot, seed=seed)
        res["routes"][r] = {**scores(totV[jr]), "vs_fixed_R": d, "vs_base": b,
                            "n_classes_off_base": int(sum(x != "0" for x in assign["routes"][r.split("+")[0]]))}
    # optimistic, non-realizable ceiling on V: per-class best IoU of different candidates
    present = [c for c in allc if gtV[c] > 0]
    best_fixed_V = max(res["per_candidate_V"][c]["miou19"] for c in cands)
    res["ceiling_V"] = {"per_class_best_mean": float(np.mean(np.nanmax(iouV[:, present], 0))),
                        "best_fixed_V": float(best_fixed_V)}
    # label-free predictors of the per-class gains on V: (candidate, class) pairs, base excluded
    lf = {}
    stR = R["stats"].sum(0)                                              # [J, 4, C]
    with np.errstate(invalid="ignore", divide="ignore"):
        nR = stR[:, 0]
        share = nR / np.maximum(nR.sum(1, keepdims=True), 1)
        ment = np.where(nR > 0, stR[:, 1] / np.maximum(nR, 1), np.nan)
        mconf = np.where(nR > 0, stR[:, 2] / np.maximum(nR, 1), np.nan)
        mass = stR[:, 3] / np.maximum(stR[:, 3].sum(1, keepdims=True), 1e-12)
        feats = {"R: d log share": np.log((share[1:] + 1e-6) / (share[0] + 1e-6)),
                 "R: d mean entropy": ment[1:] - ment[0],
                 "R: d mean conf": mconf[1:] - mconf[0],
                 "R: d log mass": np.log((mass[1:] + 1e-9) / (mass[0] + 1e-9))}
        if probe_stats is not None:
            sp = np.asarray(probe_stats["stats"]).sum(0)                  # [J, 4, C]
            pc = [str(c) for c in probe_stats["cands"]]
            if pc == cands:
                nP = sp[:, 0]
                shP = nP / np.maximum(nP.sum(1, keepdims=True), 1)
                feats["P: d log share"] = np.log((shP[1:] + 1e-6) / (shP[0] + 1e-6))
                mP = sp[:, 3] / np.maximum(sp[:, 3].sum(1, keepdims=True), 1e-12)
                feats["P: d log mass"] = np.log((mP[1:] + 1e-9) / (mP[0] + 1e-9))
    for k, x in feats.items():
        lf[k] = {"all": _corr(x[:, present].ravel(), gV[:, present].ravel()),
                 "unseen": _corr(x[:, [u for u in unseen if gtV[u] > 0]].ravel(),
                                 gV[:, [u for u in unseen if gtV[u] > 0]].ravel())}
    res["label_free_vs_gain_V"] = lf
    res["gain_V"] = gV.tolist()
    res["gain_R"] = gR.tolist()
    return res


# --------------------------------------------------------------------------- reading and report
def reading(res_by_variant: Dict[str, Dict], main: str = "shift:mixed") -> Dict:
    """Reading rule fixed on 2026-12-09 before any 19-class number was seen (see the report header)."""
    out = {}
    for v, res in res_by_variant.items():
        rt = res["routes"]
        o = rt.get("oracle_R", {}).get("vs_fixed_R", {})
        legit = {k: rt[k]["vs_fixed_R"] for k in LEGIT if k in rt}
        best_legit = max(legit, key=lambda k: legit[k]["delta"]) if legit else None
        out[v] = {
            "headroom": bool(o and o["delta"] >= 1.0 and o["lo"] > 0),
            "method_signal": bool(best_legit and legit[best_legit]["delta"] >= 1.0 and legit[best_legit]["lo"] > 0),
            "best_legit_route": best_legit,
            "oracle_below_half_point": bool(o and o["delta"] < 0.5),
            "all_below_half_point": bool(o and o["delta"] < 0.5) and all(d["delta"] < 0.5 for d in legit.values()),
            "gains_replicate": bool(np.isfinite(res["gain_R_vs_V"]["all"]["spearman"])
                                    and res["gain_R_vs_V"]["all"]["spearman"] >= 0.5)}
    stop = all(x["all_below_half_point"] for x in out.values())
    m = out.get(main) or next(iter(out.values()))
    if m["method_signal"]:
        verdict = "SEGNALE DI METODO"
    elif m["headroom"]:
        verdict = "MARGINE C'È, SCELTA SENZA ETICHETTE DA TROVARE"
    elif stop:
        verdict = "STOP PER QUESTI ADATTATORI"
    else:
        verdict = "NON DECISIVO"
    return {"per_variant": out, "verdict": verdict, "main_variant": main}


NOVELTY_TEXT = ("Lettura aggiuntiva fissata il 9 dicembre 2026 verso le 22:50 UTC, prima di vedere i numeri, dopo un primo "
                "controllo della letteratura. Scegliere per classe con le etichette delle classi viste esiste già negli insiemi "
                "di modelli a classi chiuse (ClassWise-CRF, 2504.21491), e dividere viste e nuove a gruppi è il confronto che un "
                "revisore chiede (FC-CLIP, ViLD). La parte nuova conta solo se una scelta senza etichette delle classi nuove "
                "(seen_R_text o entropy_R) passa la regola principale e batte anche seen_R (adattatori) oppure entrambe le "
                "scelte a gruppi prior_u0 e prior_u0.5 (testo), di almeno 0,5 punti con limite basso al 95% sopra zero. "
                "Variante principale shift:mixed.")
NOVEL = ("seen_R_text", "entropy_R")


def novelty(V: Dict, baselines: Sequence[str], suffix: str, n_boot: int = 2000, seed: int = 0) -> Dict:
    """Route-against-route comparisons on V (pooled 19-class mIoU, sequence bootstrap) for the novelty reading.
    V: arrays of one variant with its columns; suffix "" (score routing) or "+mix" (text, one pass)."""
    cols = list(V["cols"])
    cands = list(V["cands"])
    C = V["cms"].shape[-1]
    f19 = lambda cm: _miou(cm, range(C))                                 # noqa: E731
    tot = {c: V["cms"][:, cols.index(c)].sum(0) for c in cands}
    fixed = max(cands, key=lambda c: (np.nan_to_num(f19(tot[c]), nan=-1.0), -cands.index(c))) if V.get("fixed") is None \
        else V["fixed"]
    out = {"fixed": fixed, "routes": {}}
    for r in NOVEL:
        rc = r + suffix
        if rc not in cols:
            continue
        jr = cols.index(rc)
        d = {"vs_fixed": conf_group_bootstrap(V["cms"][:, jr], V["cms"][:, cols.index(fixed)], V["groups"], f19,
                                              n_boot=n_boot, seed=seed)}
        for b in baselines:
            if b in cols:
                d[f"vs_{b}"] = conf_group_bootstrap(V["cms"][:, jr], V["cms"][:, cols.index(b)], V["groups"], f19,
                                                    n_boot=n_boot, seed=seed)
        ok = lambda x, t: x["delta"] >= t and x["lo"] > 0                 # noqa: E731
        d["new_part_holds"] = bool(ok(d["vs_fixed"], 1.0) and all(ok(d[f"vs_{b}"], 0.5) for b in baselines if b in cols)
                                   and all(b in cols for b in baselines))
        out["routes"][rc] = d
    out["new_part_holds"] = any(x["new_part_holds"] for x in out["routes"].values())
    return out


def _pm(x, nd=2):
    return "n.d." if x is None or not np.isfinite(x) else f"{x:+.{nd}f}"


def _f(x, nd=2):
    return "n.d." if x is None or not np.isfinite(x) else f"{x:.{nd}f}"


RULE_TEXT = ("Regola fissata il 9 dicembre 2026 prima di vedere i numeri sulle 19 classi. Variante principale shift:mixed. "
             "SEGNALE DI METODO se una scelta per classe che non usa etichette delle classi nuove (seen_R, seen_R_text, "
             "entropy_R), scelta su R, batte su V il miglior candidato fisso scelto su R di almeno 1 punto di mIoU a 19 classi, "
             "con limite basso al 95% sopra zero. MARGINE C'È se lo fa solo oracle_R. STOP PER QUESTI ADATTATORI se oracle_R "
             "e le tre scelte legittime restano sotto 0,5 punti in entrambe le varianti. I guadagni per classe si ripetono se la correlazione di Spearman "
             "fra R e V è almeno 0,5.")


def summary_lines(res_by_variant: Dict[str, Dict], rd: Dict) -> List[str]:
    L = ["Scelta per classe sulle 19 classi (esplorativo, fuori dalla preregistrazione)"]
    for v, res in res_by_variant.items():
        b = res["per_candidate_V"]["0"]
        fx = res["fixed_R"]
        f = res["per_candidate_V"][fx]
        L.append(f"variante {v}, V: {res['n_images']['V']} immagini, {res['n_groups_V']} sequenze")
        L.append(f"  base: mIoU19 {_f(b['miou19'])} (viste {_f(b['miou_seen'])}, nuove {_f(b['miou_unseen'])})")
        L.append(f"  miglior fisso scelto su R: {fx}, mIoU19 {_f(f['miou19'])} (viste {_f(f['miou_seen'])}, "
                 f"nuove {_f(f['miou_unseen'])})")
        for r, x in res["routes"].items():
            if r.endswith("+claim"):
                continue
            d = x["vs_fixed_R"]
            L.append(f"  {r:<12} mIoU19 {_f(x['miou19'])} (viste {_f(x['miou_seen'])}, nuove {_f(x['miou_unseen'])}); "
                     f"sul fisso {_pm(d['delta'])} (95%: {_pm(d['lo'])} … {_pm(d['hi'])}); classi cambiate "
                     f"{x['n_classes_off_base']}")
        cl = [(r[:-6], x["vs_fixed_R"]["delta"]) for r, x in res["routes"].items() if r.endswith("+claim")]
        if cl:
            L.append("  fusione alla FLOSS, secondaria (sul fisso): " + ", ".join(f"{r} {_pm(d)}" for r, d in cl))
        g = res["gain_R_vs_V"]
        L.append(f"  guadagni per classe, R contro V (Spearman): tutte {_f(g['all']['spearman'])}, "
                 f"viste {_f(g['seen']['spearman'])}, nuove {_f(g['unseen']['spearman'])}; "
                 f"guadagno massimo in valore assoluto su V: viste {_f(res['max_abs_gain_V']['seen'])}, "
                 f"nuove {_f(res['max_abs_gain_V']['unseen'])}")
        c = res["ceiling_V"]
        L.append(f"  tetto ottimistico su V (migliore per classe, non realizzabile): {_f(c['per_class_best_mean'])} "
                 f"contro miglior fisso su V {_f(c['best_fixed_V'])}")
        lf = res["label_free_vs_gain_V"]
        best = sorted(lf.items(), key=lambda kv: -abs(np.nan_to_num(kv[1]["all"]["spearman"])))[:3]
        L.append("  segnali senza etichette contro guadagni su V (Spearman, tutte/nuove): "
                 + "; ".join(f"{k} {_f(x['all']['spearman'])}/{_f(x['unseen']['spearman'])}" for k, x in best))
    L.append(f"Lettura (regola fissata prima dei dati): {rd['verdict']}")
    return L


def to_markdown(res_by_variant: Dict[str, Dict], rd: Dict, assign_by_variant: Dict[str, Dict],
                banner: Optional[str] = None) -> str:
    L = []
    if banner:
        L.append(f"> **{banner}**\n")
    L.append("# Scelta per classe sulle 19 classi\n")
    L.append("> Esplorativo, aggiunto il 9 dicembre 2026 dopo lo STOP del controllo del margine; fuori dalla "
             "preregistrazione, non decide niente in essa. Le etichette delle 12 classi nuove sono lette solo per misurare "
             "e per oracle_R, che è un oracolo e non un metodo.\n")
    L.append(f"{RULE_TEXT}\n")
    L.append("## Sintesi\n")
    L += ["    " + s for s in summary_lines(res_by_variant, rd)]
    L.append("")
    for v, res in res_by_variant.items():
        names, cands = res["classes"], res["candidates"]
        L.append(f"## Guadagni per classe su V, variante {v} (punti di IoU sulla base)\n")
        L.append("| classe | base | " + " | ".join(cands[1:]) + " |")
        L.append("|---|---:|" + "---:|" * (len(cands) - 1))
        iouV, gV = np.asarray(res["iou_V"]), np.asarray(res["gain_V"])
        for c, n in enumerate(names):
            tag = " (vista)" if n in res["seen"] else ""
            L.append(f"| {n}{tag} | {_f(iouV[0, c])} | " + " | ".join(_pm(gV[j, c]) for j in range(len(cands) - 1)) + " |")
        L.append("")
        a = assign_by_variant[v]
        L.append(f"Scelte fissate su R per {v}:\n")
        L.append("| classe | " + " | ".join(a["routes"]) + " |")
        L.append("|---|" + "---|" * len(a["routes"]))
        for c, n in enumerate(names):
            L.append(f"| {n} | " + " | ".join(a["routes"][r][c] for r in a["routes"]) + " |")
        L.append("")
    return "\n".join(L) + "\n"
