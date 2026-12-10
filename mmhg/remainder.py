"""The remainder rule ("regola del resto"): first check of the direction chosen on 2026-12-10. Exploratory, OUTSIDE the
preregistration of 2026-12-06: it trains nothing and decides nothing there.

Where it comes from. The official loss of S2-Corr is a binary cross-entropy of the sigmoid scores over ALL pixels,
the unlabelled ones (the 12 classes outside CS-7 and void) with all-zero targets. So each of the 7 seen scores is
trained as a detector, "this pixel is class s", with everything else as negatives. The convention check of
2026-12-10 measured what those negatives are worth: without them the 12 new classes lose 13 points of mean IoU
(34.7 -> 21.7 on V) while the 7 seen classes stay where they are. At test time, however, the official decision is
the argmax over the 19 scores: a seen class at 0.3 still beats a new class at 0.2, although the model itself says
that the pixel is more likely none of the seen classes. The new classes' scores were never trained, so their level
means little; their order is what CLIP knows.

The rule, per pixel, on the official sliding-window scores p (sigmoid, full resolution):
  S     = sum of the 7 seen scores                      (the model's "this is a seen class")
  rest  = max(0, 1 - S)                                 (what it denies to the seen classes: the remainder)
  U     = sum of the 12 new scores
  q_s   = p_s for a seen class;   q_u = max(p_u, rest * p_u / U) for a new class;   prediction = argmax q
No parameter, no label, no training, one forward pass: the same scores, another decision. A pixel moves only from a
seen class to the best new class, and only where rest * (share of the best new class) beats the best seen score.

Columns stored per image as 19x19 confusion matrices (all are "does the best new class win over the best seen
class", so each is one boolean map):
  base            the official argmax
  resto@d         the rule with the remainder scaled by d (d = 1 is THE RULE; the others draw the dose curve)
  scost@g         one offset g added to the logits of all new classes ("calibrated stacking", Chao et al. 2016):
                  the classic competitor; its best value is only known with the new classes' labels
  rifiuto@t       hard rejection: where S < t the pixel goes to the best new class
  puro            the rule without the maximum, q_u = rest * p_u / U: a new class holds only the remainder, so a
                  pixel can also go back from a new class to a seen one (ablation of the maximum)
  base_al         the official argmax after the seen logits are shifted by b (label-free alignment, below)
  resto_al        the rule after the same shift
Alignment (for shifted domains only). The model's confidence where it gives a pixel to a seen class is the mean,
over the pixels whose best seen score is at least 0.5, of the logit of that score (capped at 8). b is that
confidence on R clean minus the same number on a few unlabelled images of the test set: what the seen classes
lost on the way to the new domain is given back to their logits before the rule. No label is used. (A first
design matched the SHARE of confident pixels instead; it was dropped before any data because a difference of
one or two points in how much of the scene the seen classes cover, normal between two sets of cities, would
have moved b by more than a logit.)

Label-free statistics kept per image: the histogram of logit(best seen score) over all pixels (alignment), the
histogram of S per group of pixels (mechanism readout), and how many pixels each column moves, by group.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from . import conventions as CV
from .evaluation import iou_from_conf

PTS = 100.0
PI_GRID = (0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0)                         # dose of the remainder (0 = base)
GAMMA_GRID = (-2.0, -1.0, -0.5, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0)  # offset on the new logits (0 = base)
TAU_GRID = (0.3, 0.5)                                                   # hard rejection thresholds on S
EPS = 1e-6                                                              # scores are clamped to [EPS, 1 - EPS] for logits
NBM, M_LO, M_W = 160, -8.0, 0.1         # histogram of logit(best seen score): 160 bins of 0.1; bin 80 starts at 0
NBS = 50                                # histogram of S clipped to [0, 1]
HS_ROWS = ("viste", "nuove", "fuori", "nuove date a una vista")        # pixel groups of the S histogram
FLIP_DIRS = ("verso le nuove", "verso le viste")
FLIP_GROUPS = ("viste", "nuove", "fuori")
RULE_COL, ALIGNED_COL = "resto@1", "resto_al"

ADVERSE = ("night", "foggy", "snow", "rainy")                           # folders of Cityscape-Adverse (train split)
ADVERSE_IT = {"night": "notte", "foggy": "nebbia", "snow": "neve", "rainy": "pioggia"}
# name -> where the images come from. stage A = development (already read by other checks), B = fresh data.
SETS = {
    "R": {"stage": "A", "split": "R", "variant": "clean", "label": "R pulito (sviluppo)"},
    "V": {"stage": "A", "split": "V", "variant": "clean", "label": "V pulito"},
    **{f"V_{a}": {"stage": "A", "split": "V", "adverse": a, "label": f"V {ADVERSE_IT[a]}"} for a in ADVERSE},
    "val": {"stage": "B", "split": "verification", "variant": "clean", "label": "val pulito (dati freschi)"},
    "val_shift": {"stage": "B", "split": "verification", "variant": "shift:mixed",
                  "label": "val alterato (dati freschi)"},
}
STAGE_A = [k for k, v in SETS.items() if v["stage"] == "A"]
STAGE_B = [k for k, v in SETS.items() if v["stage"] == "B"]
ADVERSE_SETS = [f"V_{a}" for a in ADVERSE]
TEXT_SETS = STAGE_B + ADVERSE_SETS                                      # where the per-class text mix is measured
TEXT_ASSIGN = {"val_shift": "shift:mixed"}                              # variant of the frozen assignment (default clean)

RULE = {
    "rule_column": RULE_COL,
    "aligned_column": ALIGNED_COL,
    "gate_set": "R",
    "gate_pts": 0.5,                 # stage A: rule - base on R clean (point estimate) needed to open the fresh data
    "gain_clean_pts": 1.0,           # fresh clean: rule - base on mIoU-19, with the 95% lower bound above 0
    "seen_drop_max_pts": 0.5,        # fresh clean: 95% lower bound of (seen rule - seen base) at least minus this
    "budget_seen_pts": 0.5,          # reference "offset on a seen budget": largest offset costing at most this on R
    "calib_images": 64,              # unlabelled images of a test set used to estimate the alignment shift b
    "align_clip": 4.0,
    "pi_grid": list(PI_GRID),
    "gamma_grid": list(GAMMA_GRID),
    "tau_grid": list(TAU_GRID),
    "adverse": list(ADVERSE),
    "fresh_clean": "val",
    "fresh_shift": "val_shift",
    "text_route": "entropy_R",       # the label-free per-class text choice frozen on R on 2026-12-09
    "n_boot": 2000,
    "seed": 0,
}

RULE_TEXT = (
    "Regola fissata il 10 dicembre 2026, prima di qualsiasi numero della regola del resto. Esplorativa, fuori dalla "
    "preregistrazione del 6 dicembre. Base: la base ufficiale O (ViT-B addestrata sulle 7 classi viste), vocabolario "
    "delle 19 classi, nessun addestramento. Regola del resto, per pixel: S è la somma dei punteggi delle 7 classi "
    "viste e il resto è max(0, 1 − S); ogni classe nuova riceve il più grande tra il suo punteggio e il resto "
    "moltiplicato per la sua quota (il suo punteggio diviso la somma dei punteggi delle 12 nuove); le viste restano "
    "come sono; vince il valore più alto. Nessun parametro e nessuna etichetta. Versione allineata, pensata per i "
    "domini alterati: prima della regola i logit delle classi viste sono spostati tutti dello stesso numero b, "
    "calcolato senza etichette. La confidenza di un insieme è la media, sui pixel in cui la classe vista migliore ha "
    "punteggio almeno 0,5, del logit di quel punteggio (limitato a 8); b è la confidenza su R pulito meno quella su "
    "64 immagini dell'insieme di prova, limitato tra −4 e +4. Fase A (sviluppo, dati già letti da altre prove): R "
    "pulito, V pulito, V nelle versioni notte, nebbia, neve e pioggia di Cityscape-Adverse. Soglia per aprire i dati "
    "freschi: su R pulito la regola guadagna almeno 0,5 punti di mIoU a 19 classi sulla base (stima puntuale); sotto "
    "la soglia Cityscapes val resta chiusa e il verdetto è FERMA SU R. Fase B (dati freschi, solo con il consenso "
    "dell'utente): Cityscapes val, 500 immagini mai lette finora, pulita e con le alterazioni shift:mixed. Lettura "
    "sui dati freschi. In pulito la regola passa se guadagna almeno 1,0 punti di mIoU-19 con limite basso al 95% "
    "sopra zero e se la media IoU delle 7 classi viste non scende più di 0,5 punti (limite basso della differenza "
    "almeno −0,5). Sotto disturbo una versione passa se ha limite basso sopra zero sia su val alterata sia sulla "
    "media delle quattro condizioni di Cityscape-Adverse su V. TIENE: passa in pulito e la regola senza allineamento "
    "passa sotto disturbo. TIENE CON ALLINEAMENTO: passa in pulito e sotto disturbo passa solo la versione allineata. "
    "TIENE SOLO IN PULITO: passa in pulito e nessuna versione passa sotto disturbo. PICCOLA: in pulito il guadagno ha "
    "limite basso sopra zero ma non passa (meno di 1,0 punti, oppure le viste scendono troppo). NON TIENE: "
    "altrimenti. Senza il consenso ad aprire Cityscapes val la stessa lettura si fa su R pulito e sulle quattro "
    "condizioni di V e si chiama SOLO SVILUPPO: non è una conferma. Riferimenti, mai parte del verdetto: la dose del "
    "resto e lo scostamento unico delle classi nuove scelti su R con le etichette delle classi nuove (non sono metodi "
    "a vocabolario aperto); lo scostamento a budget sulle viste (il più grande che su R costa al più 0,5 punti alle 7 "
    "classi viste, senza etichette delle nuove); il rifiuto netto a soglia 0,5; la regola senza il massimo (ogni "
    "classe nuova riceve solo il resto per la sua quota, quindi un pixel può anche tornare a una classe vista); i "
    "tetti scelti sull'insieme di prova stesso. Conferma separata, con la sua lettura: la scelta per classe del testo "
    "guidata dall'entropia, fissata su R il 9 dicembre e misurata allora su V (+0,7 in pulito, +0,9 alterato), è "
    "CONFERMATA se su val pulita e su val alterata la differenza dalla base ha limite basso sopra zero; si somma alla "
    "regola se testo più resto batte il resto da solo su val pulita con limite basso sopra zero. Intervalli: "
    "bootstrap per sequenza di Cityscapes, 2000 ricampionamenti, seme 0. Le etichette delle 12 classi nuove servono "
    "solo a misurare."
)


def columns() -> List[str]:
    return (["base"] + [f"resto@{g:g}" for g in PI_GRID] + [f"scost@{g:g}" for g in GAMMA_GRID]
            + [f"rifiuto@{t:g}" for t in TAU_GRID] + ["puro", "base_al", "resto_al"])


def rule_record() -> Dict:
    return {"rule": RULE, "text": RULE_TEXT, "columns": columns(), "sets": SETS, "eps": EPS,
            "hist": {"nbm": NBM, "m_lo": M_LO, "m_w": M_W, "nbs": NBS}}


# --------------------------------------------------------------------------- per image (GPU or CPU, torch)
def logit_t(p):
    """log(p / (1 - p)) with p clamped to [EPS, 1 - EPS]."""
    import torch
    p = p.clamp(EPS, 1.0 - EPS)
    return torch.log(p) - torch.log1p(-p)


def _hist_m(ls):
    """Counts [NBM] of logit(best seen score) in bins of M_W from M_LO; bin NBM // 2 starts exactly at 0."""
    import torch
    idx = torch.floor((ls - M_LO) * (1.0 / M_W)).long().clamp(0, NBM - 1).flatten()
    return torch.bincount(idx, minlength=NBM)


def hist_m(p, seen: Sequence[int]) -> np.ndarray:
    """Histogram [NBM] of logit(best seen score) over ALL pixels of the image (no label needed)."""
    import torch
    seen_t = torch.as_tensor(sorted(int(s) for s in seen), device=p.device, dtype=torch.long)
    ls = logit_t(p.float()[seen_t].max(0).values)
    return _hist_m(ls).cpu().numpy().astype(np.int64)


def rule_scores(p, seen: Sequence[int], dose: float = 1.0, keep_max: bool = True):
    """The rule's values q [C, H, W] (for reading and tests; `per_image` uses the equivalent boolean maps).
    keep_max=False is the ablation "puro": a new class holds only its part of the remainder."""
    import torch
    p = p.float()
    C = p.shape[0]
    seen_t = torch.as_tensor(sorted(int(s) for s in seen), device=p.device, dtype=torch.long)
    is_new = torch.ones(C, dtype=torch.bool, device=p.device)
    is_new[seen_t] = False
    rest = (1.0 - p[seen_t].sum(0)).clamp_min(0.0)
    U = p[is_new].sum(0)
    q = p.clone()
    part = float(dose) * rest[None] * p[is_new] / U.clamp_min(1e-30)[None]
    q[is_new] = torch.maximum(p[is_new], part) if keep_max else part
    return q


def per_image(p, lab, seen: Sequence[int], b: float = 0.0) -> Dict[str, np.ndarray]:
    """Everything stored for one image. p: [C, H, W] official scores in [0, 1]; lab: [H, W] (255 = not evaluated);
    b: alignment shift of the seen logits (0 = none). Returns cms [K, C, C] (gt, pred) in the order of columns(),
    flips [K, 2, 3] (pixels moved with respect to the base: to the new / to the seen classes, by group of pixels:
    seen-labelled, new-labelled, not evaluated), hm [NBM], hs [4, NBS]."""
    import torch
    p = p.float()
    C = p.shape[0]
    if tuple(p.shape[1:]) != tuple(lab.shape):
        raise ValueError(f"shapes: scores {tuple(p.shape)}, labels {tuple(lab.shape)}")
    dev = p.device
    seen_t = torch.as_tensor(sorted(int(s) for s in seen), device=dev, dtype=torch.long)
    is_new = torch.ones(C, dtype=torch.bool, device=dev)
    is_new[seen_t] = False
    new_t = torch.nonzero(is_new).flatten()
    if len(seen_t) == 0 or len(new_t) == 0:
        raise ValueError("the vocabulary needs seen and new classes")
    ps, pu = p[seen_t], p[new_t]
    top_s, a_s = ps.max(0)
    top_u, a_u = pu.max(0)
    base = p.argmax(0)                                                  # the official decision
    base_new = is_new[base]
    # the candidate of each side; on the side of the official argmax it is that very class, so that the base column
    # is the official argmax by construction, whatever the order in which equal (saturated) scores are returned
    cls_s = torch.where(base_new, seen_t[a_s], base)
    cls_u = torch.where(base_new, base, new_t[a_u])
    S = ps.sum(0)
    rest = (1.0 - S).clamp_min(0.0)
    share = top_u / pu.sum(0).clamp_min(1e-30)
    ls, lu = logit_t(top_s), logit_t(top_u)

    masks = {"base": base_new}
    for g in PI_GRID:
        masks[f"resto@{g:g}"] = base_new | (float(g) * rest * share > top_s)
    for g in GAMMA_GRID:
        win = lu + float(g) > ls
        masks[f"scost@{g:g}"] = (base_new | win) if g > 0 else (base_new & win)
    for t in TAU_GRID:
        masks[f"rifiuto@{t:g}"] = base_new | (S < float(t))
    masks["puro"] = rest * share > top_s
    if float(b) == 0.0:
        masks["base_al"], masks["resto_al"] = base_new, masks[RULE_COL]
    else:
        base_al = lu > ls + float(b)
        S_b = torch.sigmoid(logit_t(ps) + float(b)).sum(0)
        masks["base_al"] = base_al
        masks["resto_al"] = base_al | ((1.0 - S_b).clamp_min(0.0) * share > torch.sigmoid(ls + float(b)))
    cols = columns()
    assert list(masks) == cols

    lab = lab.to(dev)
    valid = lab != 255
    labv = lab[valid].long()
    if labv.numel() and int(labv.max()) >= C:
        raise ValueError("label outside [0, C)")
    idx_s, idx_u = labv * C + cls_s[valid], labv * C + cls_u[valid]
    grp = torch.full(lab.shape, 2, dtype=torch.long, device=dev)        # 0 seen-labelled, 1 new-labelled, 2 not evaluated
    grp[valid] = is_new[labv].long()
    cms = np.zeros((len(cols), C, C), np.int64)
    flips = np.zeros((len(cols), 2, 3), np.int64)
    for k, name in enumerate(cols):
        m = masks[name]
        cms[k] = torch.bincount(torch.where(m[valid], idx_u, idx_s), minlength=C * C).reshape(C, C).cpu().numpy()
        if name != "base":
            flips[k, 0] = torch.bincount(grp[m & ~base_new], minlength=3).cpu().numpy()
            flips[k, 1] = torch.bincount(grp[~m & base_new], minlength=3).cpu().numpy()
    hm = _hist_m(ls)
    sb = torch.floor(S.clamp(0.0, 1.0 - 1e-6) * NBS).long()
    hs = torch.zeros(4, NBS, dtype=torch.long, device=dev)
    hs[:3] = torch.bincount((grp * NBS + sb).flatten(), minlength=3 * NBS).reshape(3, NBS)
    lost = (grp == 1) & ~base_new                                       # new-labelled pixels the base gives to a seen class
    hs[3] = torch.bincount(sb[lost], minlength=NBS)
    return {"cms": cms, "flips": flips, "hm": hm.cpu().numpy().astype(np.int64), "hs": hs.cpu().numpy().astype(np.int64)}


# --------------------------------------------------------------------------- alignment (CPU, from histograms)
def frac_confident(hm: np.ndarray) -> float:
    """Share of pixels whose best seen score is at least 0.5 (logit >= 0)."""
    h = np.asarray(hm, float)
    return float(h[NBM // 2:].sum() / h.sum()) if h.sum() > 0 else float("nan")


def mean_confidence(hm: np.ndarray) -> float:
    """How sure the model is where it gives a pixel to a seen class: the mean of logit(best seen score), capped at
    M_LO + NBM * M_W (= 8), over the pixels whose best seen score is at least 0.5. From the histogram (bin centres)."""
    h = np.asarray(hm, float)[NBM // 2:]
    if h.sum() <= 0:
        return float("nan")
    centres = M_LO + (np.arange(NBM // 2, NBM) + 0.5) * M_W
    return float((h * centres).sum() / h.sum())


def align_shift(hm: np.ndarray, conf_src: float, clip: float = RULE["align_clip"]) -> float:
    """b = the source's confidence minus the test set's (mean_confidence of its histogram), clipped to +-clip:
    positive when the seen classes are less sure on the test set than on R clean. 0 if either is undefined."""
    m = mean_confidence(hm)
    if not (np.isfinite(m) and np.isfinite(conf_src)):
        return 0.0
    return float(np.clip(conf_src - m, -clip, clip))


def calib_ids(ids: Sequence[str], n: int = RULE["calib_images"]) -> List[str]:
    """The unlabelled images used to estimate b: n of the set at a constant step over the sorted list."""
    ids = sorted(ids)
    if len(ids) <= n:
        return list(ids)
    pos = sorted({int(round(k * (len(ids) - 1) / (n - 1))) for k in range(n)})
    return [ids[i] for i in pos]


# --------------------------------------------------------------------------- store (resumable, one per set)
class Store:
    """Per image: cms [n, K, C, C], flips [n, K, 2, 3], hm [n, NBM], hs [n, 4, NBS], ids, groups.
    Files <path>.npz and <path>.json; a store written with another setup (meta) is refused."""

    def __init__(self, path, C: int, meta: Dict):
        self.path, self.C = Path(path), int(C)
        self.cols = columns()
        self.meta = json.loads(json.dumps({**meta, "columns": self.cols}))
        self.ids: List[str] = []
        self.groups: List[str] = []
        self.data: Dict[str, List[np.ndarray]] = {"cms": [], "flips": [], "hm": [], "hs": []}
        jp, zp = self._files()
        if jp.exists() and zp.exists():
            old = json.loads(jp.read_text())
            if old.get("meta") != self.meta:
                raise SystemExit(f"{jp}: scritto con un'altra impostazione; sposta la cartella {jp.parent} per ricominciare")
            z = np.load(zp, allow_pickle=False)
            self.ids, self.groups = [str(x) for x in z["ids"]], [str(x) for x in z["groups"]]
            for k in self.data:
                self.data[k] = list(z[k])
        self._have = set(self.ids)

    def _files(self) -> Tuple[Path, Path]:
        return Path(str(self.path) + ".json"), Path(str(self.path) + ".npz")

    def _shapes(self) -> Dict[str, tuple]:
        K = len(self.cols)
        return {"cms": (K, self.C, self.C), "flips": (K, 2, 3), "hm": (NBM,), "hs": (4, NBS)}

    def has(self, iid: str) -> bool:
        return iid in self._have

    def __len__(self):
        return len(self.ids)

    def add(self, iid: str, group: str, rec: Dict[str, np.ndarray]):
        if iid in self._have:
            raise ValueError(f"{iid} already stored")
        for k, shp in self._shapes().items():
            if tuple(rec[k].shape) != shp:
                raise ValueError(f"{k}: shape {rec[k].shape}, expected {shp}")
        self.ids.append(str(iid)); self.groups.append(str(group)); self._have.add(str(iid))
        for k in self.data:
            self.data[k].append(np.asarray(rec[k], np.int64))

    def save(self):
        jp, zp = self._files()
        zp.parent.mkdir(parents=True, exist_ok=True)
        tmp = zp.with_name(zp.name + ".tmp.npz")
        arrs = {k: np.array(v, np.int64).reshape((-1,) + self._shapes()[k]) for k, v in self.data.items()}
        np.savez_compressed(tmp, ids=np.array(self.ids, dtype=str), groups=np.array(self.groups, dtype=str), **arrs)
        tmp.replace(zp)
        tj = jp.with_name(jp.name + ".tmp")
        tj.write_text(json.dumps({"meta": self.meta, "n": len(self.ids)}, indent=1))
        tj.replace(jp)

    def arrays(self, ids: Optional[Sequence[str]] = None) -> Dict:
        pos = {i: k for k, i in enumerate(self.ids)}
        order = list(range(len(self.ids))) if ids is None else [pos[i] for i in ids]
        out = {"ids": [self.ids[i] for i in order], "groups": [self.groups[i] for i in order], "cols": list(self.cols),
               "meta": self.meta}
        for k, v in self.data.items():
            out[k] = np.array([v[i] for i in order], np.int64).reshape((-1,) + self._shapes()[k])
        return out


def stored_n(path) -> int:
    """Images already measured in a store (0 if it does not exist)."""
    jp = Path(str(path) + ".json")
    try:
        return int(json.loads(jp.read_text()).get("n", 0))
    except (OSError, ValueError):
        return 0


# --------------------------------------------------------------------------- readouts (CPU)
def miou_many(cms: np.ndarray, classes: Sequence[int]) -> np.ndarray:
    """Mean IoU (points) over the classes of `classes` that have ground-truth pixels, for a stack [B, C, C]
    (CV.miou for every matrix of the stack)."""
    cms = np.asarray(cms, float)
    cl = [int(c) for c in classes]
    tp = np.diagonal(cms, axis1=-2, axis2=-1)[:, cl]
    rows = cms.sum(-1)[:, cl]
    union = rows + cms.sum(-2)[:, cl] - tp
    ok = rows > 0
    iou = np.where(ok, tp / np.where(union > 0, union, 1.0), 0.0)
    n = ok.sum(1)
    return np.where(n > 0, iou.sum(1) / np.maximum(n, 1), np.nan) * PTS


def miou7(cm: np.ndarray, seen: Sequence[int]) -> float:
    """Mean IoU of the seen classes as the 7-class labels see it: the pixels of the new classes are not evaluated
    (a seen pixel predicted as a new class is a miss; no label of a new class is used)."""
    s = [int(c) for c in seen]
    sub = np.asarray(cm, float)[np.ix_(s, s)]
    tp = np.diag(sub)
    fn = np.asarray(cm, float)[s].sum(1) - tp
    fp = sub.sum(0) - tp
    den = tp + fn + fp
    ok = np.asarray(cm)[s].sum(1) > 0
    return float(np.mean(tp[ok] / den[ok])) * PTS if ok.any() else float("nan")


def group_sums(cms: np.ndarray, groups: Sequence[str]) -> np.ndarray:
    """[G, C, C]: confusion matrices summed per group (sequence), groups in sorted order."""
    ug, inv = np.unique(np.asarray(groups), return_inverse=True)
    out = np.zeros((len(ug),) + cms.shape[1:])
    np.add.at(out, inv, cms)
    return out


def boot_weights(G: int, n_boot: int, seed: int) -> np.ndarray:
    """[n_boot, G] counts of each group in each resample (the draws of evaluation.conf_group_bootstrap)."""
    rng = np.random.default_rng(seed)
    W = np.empty((n_boot, G))
    for k in range(n_boot):
        W[k] = np.bincount(rng.integers(0, G, size=G), minlength=G)
    return W


def boot_delta(pairs: Sequence[Tuple[np.ndarray, np.ndarray]], classes: Sequence[int], n_boot: int = RULE["n_boot"],
               seed: int = RULE["seed"]) -> Dict[str, float]:
    """Mean over `pairs` of mIoU(a) - mIoU(b) with its 95% interval, resampling whole groups. Each pair holds the
    group sums [G, C, C] of two columns on the same images; all pairs must share the groups (one pair: the same
    numbers as evaluation.conf_group_bootstrap)."""
    G, C = pairs[0][0].shape[0], pairs[0][0].shape[-1]
    if any(a.shape != (G, C, C) or b.shape != (G, C, C) for a, b in pairs):
        raise ValueError("pairs with different groups")
    W = boot_weights(G, n_boot, seed)
    d = np.zeros(n_boot)
    point = 0.0
    for ga, gb in pairs:
        A = (W @ ga.reshape(G, -1)).reshape(n_boot, C, C)
        Bm = (W @ gb.reshape(G, -1)).reshape(n_boot, C, C)
        d += miou_many(A, classes) - miou_many(Bm, classes)
        point += float(miou_many(ga.sum(0)[None], classes)[0] - miou_many(gb.sum(0)[None], classes)[0])
    d = d[np.isfinite(d)] / len(pairs)
    lo, hi = (float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))) if len(d) else (float("nan"),) * 2
    return {"delta": point / len(pairs), "lo": lo, "hi": hi, "n_groups": int(G), "n_boot": int(n_boot)}


def _col(arr: Dict, name: str) -> int:
    return arr["cols"].index(name)


def choices_on_R(arr: Dict, names: Sequence[str], seen: Sequence[int]) -> Dict:
    """What is read on R clean and frozen before any other set: the gate, the confidence of the seen classes (for
    the alignment) and the three references (two chosen WITH the new classes' labels, one on a seen budget)."""
    C = len(names)
    tot = arr["cms"].sum(0)
    f19 = lambda name: CV.miou(tot[_col(arr, name)], range(C))          # noqa: E731
    base = f19("base")
    dose = [("base", 0.0, base)] + [(f"resto@{g:g}", float(g), f19(f"resto@{g:g}")) for g in PI_GRID]
    scost = [("base", 0.0, base)] + [(f"scost@{g:g}", float(g), f19(f"scost@{g:g}")) for g in GAMMA_GRID]
    pick = lambda xs: max(xs, key=lambda t: (t[2], -abs(t[1])))         # noqa: E731  ties: the closest to the base
    b7 = miou7(tot[_col(arr, "base")], seen)
    budget = ("base", 0.0, base)
    for g in sorted(x for x in GAMMA_GRID if x > 0):
        name = f"scost@{g:g}"
        if miou7(tot[_col(arr, name)], seen) >= b7 - RULE["budget_seen_pts"]:
            budget = (name, float(g), f19(name))
        else:
            break
    rule = f19(RULE_COL)
    rec = lambda t: {"col": t[0], "value": t[1], "miou_R": t[2]}        # noqa: E731
    return {"n_images_R": int(arr["cms"].shape[0]), "miou_base_R": base, "miou_rule_R": rule,
            "gate": {"delta": rule - base, "threshold": RULE["gate_pts"], "pass": bool(rule - base >= RULE["gate_pts"])},
            "conf_src": mean_confidence(arr["hm"].sum(0)), "f_src": frac_confident(arr["hm"].sum(0)),
            "dose_R": rec(pick(dose)), "scost_R": rec(pick(scost)), "scost_budget": rec(budget),
            "miou7_base_R": b7}


def display_columns(choices: Dict) -> Dict[str, str]:
    """Report name -> stored column."""
    return {"base": "base", "resto": RULE_COL, "resto_al": ALIGNED_COL, "base_al": "base_al",
            "rifiuto": "rifiuto@0.5", "puro": "puro", "dose_R": choices["dose_R"]["col"],
            "scost_R": choices["scost_R"]["col"], "scost_budget": choices["scost_budget"]["col"]}


def _groups(names, seen):
    return CV.groups_of(names, seen)


def summarize(arr: Dict, names: Sequence[str], seen: Sequence[int], choices: Dict,
              n_boot: int = RULE["n_boot"], seed: int = RULE["seed"]) -> Dict:
    """All readouts of one set from its stored arrays."""
    C = len(names)
    seen = sorted(int(s) for s in seen)
    new = [c for c in range(C) if c not in seen]
    cms = arr["cms"]
    tot = cms.sum(0)
    grp = _groups(names, seen)
    disp = display_columns(choices)
    gs = {name: group_sums(cms[:, _col(arr, col)], arr["groups"]) for name, col in disp.items()}
    out: Dict = {"n_images": int(cms.shape[0]), "b": float(arr["meta"].get("b", 0.0)), "groups": {}, "deltas": {},
                 "deltas_seen": {}, "deltas_new": {}, "per_class": {}, "columns": disp}
    for name, col in disp.items():
        out["groups"][name] = {g: CV.miou(tot[_col(arr, col)], ids) for g, ids in grp.items()}
        if name == "base":
            continue
        out["deltas"][name] = boot_delta([(gs[name], gs["base"])], range(C), n_boot, seed)
        if name in ("resto", "resto_al"):
            out["deltas_seen"][name] = boot_delta([(gs[name], gs["base"])], seen, n_boot, seed)
            out["deltas_new"][name] = boot_delta([(gs[name], gs["base"])], new, n_boot, seed)
    for name in ("base", "resto"):
        iou = iou_from_conf(tot[_col(arr, disp[name])])
        out["per_class"][name] = {names[c]: (float(iou[c]) * PTS if tot[0, c].sum() > 0 else float("nan"))
                                  for c in range(C)}
    # the two curves (point estimates) and their best points on this very set (ceilings: they use its labels)
    def point(col):
        m = tot[_col(arr, col)]
        return {"tutte": CV.miou(m, range(C)), "viste": CV.miou(m, seen), "nuove": CV.miou(m, new)}
    out["curves"] = {"dose": {"0": point("base"), **{f"{g:g}": point(f"resto@{g:g}") for g in PI_GRID}},
                     "scost": {"0": point("base"), **{f"{g:g}": point(f"scost@{g:g}") for g in GAMMA_GRID}}}
    base19 = out["curves"]["dose"]["0"]["tutte"]
    out["ceilings"] = {}
    for kind in ("dose", "scost"):
        k = max(out["curves"][kind], key=lambda v: (out["curves"][kind][v]["tutte"], -abs(float(v))))
        out["ceilings"][kind] = {"value": float(k), "miou": out["curves"][kind][k]["tutte"],
                                 "delta": out["curves"][kind][k]["tutte"] - base19}
    # what the rule moves
    k = _col(arr, RULE_COL)
    fl = arr["flips"][:, k].sum(0)                                      # [2, 3]
    n_pix = float(arr["hm"].sum())
    moved = float(fl[0].sum())
    right = float(sum(tot[k, u, u] - tot[0, u, u] for u in new))        # the rule never moves a pixel to a seen class
    out["moved"] = {"share_of_pixels": 100 * moved / n_pix if n_pix else float("nan"),
                    "to_seen": int(fl[1].sum()),
                    **{g: (100 * float(fl[0, j]) / moved if moved else float("nan")) for j, g in enumerate(FLIP_GROUPS)},
                    "new_right": 100 * right / float(fl[0, 1]) if fl[0, 1] else float("nan")}
    # mechanism: does the remainder tell the new classes' pixels from the seen ones?
    hs = arr["hs"].sum(0).astype(float)                                 # [4, NBS]
    half = NBS // 2
    frac = lambda row: float(hs[row, :half].sum() / hs[row].sum()) * 100 if hs[row].sum() else float("nan")  # noqa: E731
    new_px = float(tot[0][new].sum())
    out["mechanism"] = {"auroc": CV.auroc_hist(hs[1][::-1], hs[0][::-1]),
                        "new_below_half": frac(1), "seen_below_half": frac(0),
                        "new_given_to_seen": 100 * float(tot[0][np.ix_(new, seen)].sum()) / new_px if new_px else float("nan"),
                        "of_which_below_half": frac(3)}
    out["pixels"] = {names[c]: int(tot[0, c].sum()) for c in range(C)}
    return out


def adverse_mean(arrs: Dict[str, Dict], names: Sequence[str], seen: Sequence[int], choices: Dict,
                 n_boot: int = RULE["n_boot"], seed: int = RULE["seed"]) -> Dict:
    """Mean over the adverse conditions of (column - base) on mIoU-19, resampling the sequences of V jointly."""
    C = len(names)
    keys = [k for k in ADVERSE_SETS if k in arrs]
    if len(keys) != len(ADVERSE_SETS):
        return {}
    ids0, g0 = arrs[keys[0]]["ids"], arrs[keys[0]]["groups"]
    if any(arrs[k]["ids"] != ids0 for k in keys):
        raise ValueError("the adverse sets do not hold the same images in the same order")
    disp = display_columns(choices)
    out = {}
    for name in ("resto", "resto_al", "base_al", "scost_R", "dose_R", "scost_budget", "rifiuto", "puro"):
        pairs = [(group_sums(arrs[k]["cms"][:, _col(arrs[k], disp[name])], g0),
                  group_sums(arrs[k]["cms"][:, _col(arrs[k], "base")], g0)) for k in keys]
        out[name] = boot_delta(pairs, range(C), n_boot, seed)
    return out


def summarize_text(arr_t: Dict, arr_b: Dict, names: Sequence[str], seen: Sequence[int],
                   n_boot: int = RULE["n_boot"], seed: int = RULE["seed"]) -> Dict:
    """The per-class text mix on one set: arr_t holds its scores' columns, arr_b the base's, same images."""
    if arr_t["ids"] != arr_b["ids"]:
        raise ValueError("text and base stores hold different images")
    C = len(names)
    seen = sorted(int(s) for s in seen)
    new = [c for c in range(C) if c not in seen]
    g = arr_b["groups"]
    G = lambda arr, col: group_sums(arr["cms"][:, _col(arr, col)], g)   # noqa: E731
    base, rule = G(arr_b, "base"), G(arr_b, RULE_COL)
    T, Tr, Tra = G(arr_t, "base"), G(arr_t, RULE_COL), G(arr_t, ALIGNED_COL)
    mi = lambda gsum, cl: float(miou_many(gsum.sum(0)[None], cl)[0])    # noqa: E731
    cols = {"base": base, "resto": rule, "testo": T, "testo+resto": Tr, "testo+resto_al": Tra}
    return {"n_images": int(arr_t["cms"].shape[0]),
            "groups": {n: {"tutte (19)": mi(m, range(C)), "viste (7)": mi(m, seen), "nuove (12)": mi(m, new)}
                       for n, m in cols.items()},
            "deltas": {"testo-base": boot_delta([(T, base)], range(C), n_boot, seed),
                       "testo+resto-base": boot_delta([(Tr, base)], range(C), n_boot, seed),
                       "testo+resto-resto": boot_delta([(Tr, rule)], range(C), n_boot, seed),
                       "testo+resto_al-base": boot_delta([(Tra, base)], range(C), n_boot, seed)}}


# --------------------------------------------------------------------------- verdict
def _passes_clean(s: Dict, col: str = "resto") -> Dict[str, bool]:
    d, ds = s["deltas"][col], s["deltas_seen"][col]
    return {"gain": bool(d["delta"] >= RULE["gain_clean_pts"] and d["lo"] > 0),
            "positive": bool(d["delta"] > 0 and d["lo"] > 0),
            "seen": bool(ds["lo"] >= -RULE["seen_drop_max_pts"])}


def verdict(summ: Dict[str, Dict], adverse: Dict, choices: Dict, stage_b: bool) -> Dict:
    """Reading of RULE_TEXT. summ: {set: summary}; adverse: adverse_mean(); stage_b: the fresh data were measured."""
    gate = choices["gate"]
    fresh = bool(stage_b and RULE["fresh_clean"] in summ and RULE["fresh_shift"] in summ)
    clean_set = RULE["fresh_clean"] if fresh else "R"
    out: Dict = {"gate": gate, "fresh": fresh, "clean_set": clean_set, "checks": {}}
    if clean_set not in summ:
        out["verdict"] = "INCOMPLETA"
        return out
    pc = _passes_clean(summ[clean_set])
    d, ds = summ[clean_set]["deltas"]["resto"], summ[clean_set]["deltas_seen"]["resto"]
    where = "val pulita" if fresh else "R pulito"
    ck = out["checks"]
    ck[f"soglia su R: resto − base ≥ +{RULE['gate_pts']:.1f} ({gate['delta']:+.2f})"] = bool(gate["pass"])
    ck[f"{where}: resto − base ≥ +{RULE['gain_clean_pts']:.1f} con limite basso > 0 ({d['delta']:+.2f}, {d['lo']:+.2f} … {d['hi']:+.2f})"] = pc["gain"]
    ck[f"{where}: viste, limite basso ≥ −{RULE['seen_drop_max_pts']:.1f} ({ds['delta']:+.2f}, {ds['lo']:+.2f} … {ds['hi']:+.2f})"] = pc["seen"]
    shift_ok = {}
    for col, label in (("resto", "senza allineamento"), ("resto_al", "allineata")):
        parts = []
        if fresh:
            x = summ[RULE["fresh_shift"]]["deltas"][col]
            parts.append(("val alterata", x))
        if adverse:
            parts.append(("media delle 4 condizioni su V", adverse[col]))
        ok = bool(parts) and all(x["lo"] > 0 for _, x in parts)
        shift_ok[col] = ok
        ck[f"sotto disturbo, {label}: limite basso > 0 (" + "; ".join(
            f"{n} {x['delta']:+.2f}, {x['lo']:+.2f} … {x['hi']:+.2f}" for n, x in parts) + ")"] = ok
    passes = pc["gain"] and pc["seen"]
    if fresh and not gate["pass"]:
        v = "INCOERENTE: dati freschi aperti con la soglia su R non superata"
    elif not fresh and not gate["pass"]:
        v = "FERMA SU R"
    elif passes and shift_ok["resto"]:
        v = "TIENE"
    elif passes and shift_ok["resto_al"]:
        v = "TIENE CON ALLINEAMENTO"
    elif passes:
        v = "TIENE SOLO IN PULITO"
    elif pc["positive"]:
        v = "PICCOLA"
    else:
        v = "NON TIENE"
    if not fresh and gate["pass"]:
        v = f"SOLO SVILUPPO: {v} (senza conferma su dati freschi)"
    out["verdict"] = v
    return out


def text_reading(text: Dict[str, Dict]) -> Dict:
    """The separate reading of the per-class text mix (RULE_TEXT): confirmed on the fresh data or not."""
    c, s = text.get(RULE["fresh_clean"]), text.get(RULE["fresh_shift"])
    if not c or not s:
        return {"verdict": "NON MISURATA SUI DATI FRESCHI", "adds": None}
    ok_c, ok_s = c["deltas"]["testo-base"]["lo"] > 0, s["deltas"]["testo-base"]["lo"] > 0
    v = "CONFERMATA" if ok_c and ok_s else "CONFERMATA SOLO IN PULITO" if ok_c else \
        "CONFERMATA SOLO SOTTO DISTURBO" if ok_s else "NON CONFERMATA"
    return {"verdict": v, "adds": bool(c["deltas"]["testo+resto-resto"]["lo"] > 0)}


# --------------------------------------------------------------------------- report (Italian, for the user)
def _f(x, nd=1, sign=False):
    if x is None or (isinstance(x, float) and not math.isfinite(x)):
        return "n.d."
    return f"{x:+.{nd}f}" if sign else f"{x:.{nd}f}"


def _ci(d: Optional[Dict], nd=2) -> str:
    if not d:
        return "n.d."
    return f"{_f(d['delta'], nd, True)} ({_f(d['lo'], nd, True)} … {_f(d['hi'], nd, True)})"


def _g3(g: Dict) -> str:
    return f"{_f(g['tutte (19)'])} ({_f(g['viste (7)'])}/{_f(g['nuove (12)'])})"


def _meta_lines(meta: Dict) -> List[str]:
    L = [f"Codice {meta.get('commit', '?')} · base O {str(meta.get('O_sha', '?'))[:12]} · regola {meta.get('rule_sha', '?')}"]
    if meta.get("banner"):
        L.insert(0, meta["banner"])
    for w in meta.get("warnings") or []:
        L.append(f"ATTENZIONE: {w}")
    for c in meta.get("cross_check") or []:
        L.append(f"Controllo con classi19 ({c['set']}, stessa base, {c['images']} immagini): pixel diversi "
                 f"{100 * c['frac_moved']:.3f}%, mIoU-19 {_f(c['miou_here'], 2)} qui contro {_f(c['miou_classi19'], 2)}")
    if meta.get("opening"):
        L.append(f"Cityscapes val aperta il {meta['opening'].get('opened_at', '?')} per questa prova")
    elif meta.get("fresh_note"):
        L.append(meta["fresh_note"])
    return L


def _set_rows(summ: Dict[str, Dict], adverse: Dict) -> List[str]:
    L = ["mIoU-19 (viste/nuove) · differenze dalla base con intervallo al 95% · b = spostamento dell'allineamento"]
    for k in SETS:
        if k not in summ:
            continue
        s = summ[k]
        L.append(f"  {SETS[k]['label']:<28} base {_g3(s['groups']['base'])} · resto {_g3(s['groups']['resto'])} · "
                 f"Δ {_ci(s['deltas']['resto'])} · allineata Δ {_ci(s['deltas']['resto_al'])} · b {_f(s['b'], 2, True)}")
        if k == ADVERSE_SETS[-1] and adverse:
            L.append(f"  {'media delle 4 condizioni':<28} resto Δ {_ci(adverse['resto'])} · allineata Δ "
                     f"{_ci(adverse['resto_al'])} · solo allineamento Δ {_ci(adverse['base_al'])}")
    return L


def _detail_lines(s: Dict, label: str, names: Sequence[str], seen: Sequence[int], choices: Dict) -> List[str]:
    ch = choices
    L = [f"Viste e nuove su {label}: viste Δ {_ci(s['deltas_seen']['resto'])} · nuove Δ {_ci(s['deltas_new']['resto'])}",
         f"Riferimenti su {label}, Δ dalla base: dose scelta su R con etichette ({_f(ch['dose_R']['value'], 2)}) "
         f"{_ci(s['deltas']['dose_R'])}; scostamento scelto su R con etichette ({_f(ch['scost_R']['value'], 2)}) "
         f"{_ci(s['deltas']['scost_R'])}; scostamento a budget sulle viste ({_f(ch['scost_budget']['value'], 2)}) "
         f"{_ci(s['deltas']['scost_budget'])}; rifiuto netto {_ci(s['deltas']['rifiuto'])}; regola senza il massimo "
         f"{_ci(s['deltas']['puro'])}; tetto dose "
         f"({_f(s['ceilings']['dose']['value'], 2)}) {_f(s['ceilings']['dose']['delta'], 2, True)}; tetto scostamento "
         f"({_f(s['ceilings']['scost']['value'], 2)}) {_f(s['ceilings']['scost']['delta'], 2, True)}",
         f"Curva della dose su {label} (mIoU-19): " + "; ".join(
             f"{k} → {_f(v['tutte'])}" for k, v in s["curves"]["dose"].items()),
         f"Curva dello scostamento su {label}: " + "; ".join(
             f"{k} → {_f(v['tutte'])}" for k, v in sorted(s["curves"]["scost"].items(), key=lambda kv: float(kv[0])))]
    m, me = s["moved"], s["mechanism"]
    L.append(f"Pixel spostati dalla regola su {label}: {_f(m['share_of_pixels'], 2)}% dei pixel; erano classi nuove "
             f"{_f(m['nuove'])}%, classi viste {_f(m['viste'])}%, fuori valutazione {_f(m['fuori'])}%; delle nuove "
             f"spostate, {_f(m['new_right'])}% alla classe giusta")
    L.append(f"Meccanismo su {label}: il resto separa i pixel delle nuove da quelli delle viste con AUROC "
             f"{_f(me['auroc'], 3)}; S sotto 0,5 nel {_f(me['new_below_half'])}% dei pixel delle nuove e nel "
             f"{_f(me['seen_below_half'], 2)}% di quelli delle viste; la base dà a una classe vista il "
             f"{_f(me['new_given_to_seen'])}% dei pixel delle nuove, di cui con S sotto 0,5 il "
             f"{_f(me['of_which_below_half'])}%")
    new = [c for c in range(len(names)) if c not in set(seen)]
    L.append(f"IoU per classe su {label}, base → resto. Nuove: " + ", ".join(
        f"{names[c]} {_f(s['per_class']['base'][names[c]])}→{_f(s['per_class']['resto'][names[c]])}" for c in new)
        + ". Viste: " + ", ".join(
        f"{names[c]} {_f(s['per_class']['base'][names[c]])}→{_f(s['per_class']['resto'][names[c]])}" for c in sorted(seen)))
    return L


def _text_lines(text: Dict[str, Dict], tr: Dict, note: Optional[str]) -> List[str]:
    if not text:
        return [f"Testo per classe: {note}"] if note else []
    L = [f"Testo per classe (scelta fissata su R il 9 dicembre): {tr['verdict']}"
         + ("" if tr["adds"] is None else (" · si somma alla regola" if tr["adds"] else " · non si somma alla regola"))]
    for k in SETS:
        if k in text:
            t = text[k]
            L.append(f"  {SETS[k]['label']:<28} testo Δ {_ci(t['deltas']['testo-base'])} · testo+resto Δ "
                     f"{_ci(t['deltas']['testo+resto-base'])} · testo+resto − resto {_ci(t['deltas']['testo+resto-resto'])}")
    if note:
        L.append(f"  {note}")
    return L


def short_md(summ: Dict[str, Dict], adverse: Dict, ver: Dict, text: Dict[str, Dict], tr: Dict, choices: Dict,
             names: Sequence[str], seen: Sequence[int], meta: Dict) -> str:
    """The block printed for the thread."""
    L = [f"Regola del resto · verdetto: {ver['verdict']}"] + _meta_lines(meta)
    for k, ok in ver["checks"].items():
        L.append(f"- {'sì' if ok else 'no'} · {k}")
    L += _set_rows(summ, adverse)
    L += _text_lines(text, tr, meta.get("text_note"))          # the verdict's numbers first, the details after
    cs = ver.get("clean_set")
    if cs in summ:
        L += _detail_lines(summ[cs], "val pulita" if ver["fresh"] else "R pulito", names, seen, choices)
    return "\n".join(L) + "\n"


def report_md(summ: Dict[str, Dict], adverse: Dict, ver: Dict, text: Dict[str, Dict], tr: Dict, choices: Dict,
              names: Sequence[str], seen: Sequence[int], meta: Dict) -> str:
    L = ["# Regola del resto: primo controllo", ""] + _meta_lines(meta) + ["", f"**Verdetto: {ver['verdict']}**", ""]
    for k, ok in ver["checks"].items():
        L.append(f"- {'sì' if ok else 'no'} · {k}")
    L += ["", f"Scelte fissate su R pulito prima di ogni altro insieme: confidenza delle classi viste "
              f"{_f(choices['conf_src'], 2)} (logit medio, limitato a 8, sui pixel con una classe vista ad almeno 0,5, "
              f"che sono il {_f(100 * choices['f_src'], 2)}%); dose scelta con le etichette {_f(choices['dose_R']['value'], 2)}; "
              f"scostamento scelto con le etichette {_f(choices['scost_R']['value'], 2)}; scostamento a budget sulle "
              f"viste {_f(choices['scost_budget']['value'], 2)}.", "",
          "| insieme | immagini | base | resto | Δ resto (95%) | Δ viste | Δ nuove | Δ allineata | b | Δ solo allineamento |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for k in SETS:
        if k in summ:
            s = summ[k]
            L.append(f"| {SETS[k]['label']} | {s['n_images']} | {_g3(s['groups']['base'])} | {_g3(s['groups']['resto'])} | "
                     f"{_ci(s['deltas']['resto'])} | {_ci(s['deltas_seen']['resto'])} | {_ci(s['deltas_new']['resto'])} | "
                     f"{_ci(s['deltas']['resto_al'])} | {_f(s['b'], 2, True)} | {_ci(s['deltas']['base_al'])} |")
    if adverse:
        L += ["", "Media delle quattro condizioni di Cityscape-Adverse su V, Δ dalla base: " + "; ".join(
            f"{n} {_ci(adverse[n])}" for n in ("resto", "resto_al", "base_al", "scost_R", "dose_R", "scost_budget",
                                               "rifiuto", "puro"))]
    L += ["", "Colonne tra parentesi: viste/nuove. Riferimenti con etichette delle classi nuove: dose_R, scost_R e i "
              "tetti; senza: scost_budget, rifiuto, puro (la regola senza il massimo)."]
    for k in SETS:
        if k not in summ:
            continue
        s = summ[k]
        L += ["", f"## {SETS[k]['label']} ({s['n_images']} immagini)", "",
              "| colonna | tutte (19) | viste (7) | nuove (12) | ritagliate (9) | orfane (3) | Δ dalla base (95%) |",
              "|---|---|---|---|---|---|---|"]
        for n in ("base", "resto", "resto_al", "base_al", "dose_R", "scost_R", "scost_budget", "rifiuto", "puro"):
            g = s["groups"][n]
            L.append(f"| {n} ({s['columns'][n]}) | " + " | ".join(_f(g[x]) for x in CV.GROUP_KEYS)
                     + f" | {_ci(s['deltas'].get(n)) if n != 'base' else '-'} |")
        L += [""] + _detail_lines(s, SETS[k]["label"], names, seen, choices)
        L += ["", "| dose | tutte | viste | nuove |   | scostamento | tutte | viste | nuove |", "|---|---|---|---|---|---|---|---|---|"]
        dk = list(s["curves"]["dose"].items())
        sk = sorted(s["curves"]["scost"].items(), key=lambda kv: float(kv[0]))
        for i in range(max(len(dk), len(sk))):
            a = f"| {dk[i][0]} | {_f(dk[i][1]['tutte'])} | {_f(dk[i][1]['viste'])} | {_f(dk[i][1]['nuove'])} |" if i < len(dk) else "| | | | |"
            b = f" | {sk[i][0]} | {_f(sk[i][1]['tutte'])} | {_f(sk[i][1]['viste'])} | {_f(sk[i][1]['nuove'])} |" if i < len(sk) else " | | | | |"
            L.append(a + "  " + b)
    tl = _text_lines(text, tr, meta.get("text_note"))
    if tl:
        L += ["", "## Scelta per classe del testo (conferma separata)", ""] + tl
        for k in SETS:
            if k in text:
                t = text[k]
                L += ["", f"{SETS[k]['label']}: " + "; ".join(f"{n} {_g3(g)}" for n, g in t["groups"].items())]
    L += ["", "## Regola di lettura (registrata prima dei dati)", "", RULE_TEXT]
    return "\n".join(L) + "\n"
