"""Filtro per gradi ("staged filter"): one check of the idea the user proposed on 2026-12-11, built on the remainder
rule of 2026-12-10 (mmhg/remainder.py). Exploratory, OUTSIDE the preregistration of 2026-12-06: it trains nothing
and decides nothing there.

The idea, in the user's words: start from the objects the model is most sure of, describe the scene with what it
holds to be correct, give that description back as text, and go on until the whole scene is sure. How it is rendered
here (the rendering is this code's choice, not the user's):
  degree 1   one forward pass with the 19 names and the remainder rule. A pixel is FIXED when the value its class
             wins with is at least TAU (0.5: the class holds more than half).
  description  there is no captioning model on the server, so the description of the scene is the list of the
             classes that have fixed pixels on at least A_MIN (0.02%) of the image.
  degree 2   a second forward pass of the same model with ONLY the names of the description. In CAT-Seg / S2-Corr
             the scores of a class depend on which other names are asked (class aggregation), so this is a new
             answer, not a filter of the old one. The described classes take the scores of this pass, the others
             keep those of degree 1, and the remainder rule runs on the 19 scores as always (so the remainder is
             neither inflated nor shrunk by the classes left out). If the class that wins is in the description,
             it stays. If it is not, the pixel goes to the best described class of the same side (seen or new);
             if the description has no class of that side, the pixel stays as it is. Fixed pixels keep the class
             of degree 1.
With fixed pixels that stay fixed, a third pass could not change the description (no class can enter a restricted
vocabulary, none can leave): the degrees are two. If the description has fewer than two names, or all of them,
degree 1 stands. No parameter is tuned, no label is used, nothing is trained.

Columns stored per image as 19x19 confusion matrices:
  base              the official argmax
  resto             the remainder rule (the registered rule of 2026-12-10): the term of comparison
  gradi             THE METHOD: degree 1 + description + degree 2
  gradi_punteggi    the same description without the second pass: the same decision on the scores of degree 1
                    (what the list of names does by itself)
  ridiviso          another way to use the description, with the second pass: only the described names can win
                    and the remainder (1 minus ALL the seen scores; a seen class left out counts with its score of
                    degree 1) is shared among the described NEW names only. What the new classes left out held is
                    handed to those that stay: more pixels leave the seen classes
  ridiviso_punteggi the same without the second pass
  quota             a third way, with the second pass: only the described names can win and nothing is shared
                    again (the new classes left out keep their part of the remainder): fewer pixels leave the seen
                    classes
  filtro            the same without the second pass: the values of the rule of degree 1, choosing among the
                    described names only
  tetto             the ceiling: the description is the list of the classes truly present according to the labels,
                    with the second pass. Not a method (it reads the labels). Only on the clean sets.
  tetto_punteggi    the same without the second pass
  punteggi@...      gradi_punteggi with another threshold (0.3, 0.7) or another minimum area (0.005%, 0.1%)
Per image it also keeps the description (which names) and a few counts (STAT) for the mechanism readouts.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from . import conventions as CV
from . import remainder as RM
from .evaluation import iou_from_conf

PTS = 100.0
TAU = 0.5                               # a pixel is fixed when its class wins with at least this value
A_MIN = 0.0002                          # a class enters the description with fixed pixels on at least this share
TAU_GRID = (0.3, 0.7)                   # references without the second pass
AREA_GRID = (0.00005, 0.001)
MAIN_COL, RULE_COL = "gradi", "resto"
ORACLE_COLS = ("tetto", "tetto_punteggi")
STAT = ("pixel", "fermi", "nomi", "passaggio2", "fermi_valutati", "fermi_giusti", "altri_valutati", "altri_giusti",
        "cambiati", "cambiati_giusti_prima", "cambiati_giusti_dopo", "dp_micro")
SETS, STAGE_A, STAGE_B, ADVERSE_SETS = RM.SETS, RM.STAGE_A, RM.STAGE_B, RM.ADVERSE_SETS
ORACLE_SETS = [k for k, v in SETS.items() if v.get("variant") == "clean"]      # R, V, val

RULE = {
    "main_column": MAIN_COL,
    "compared_with": RULE_COL,
    "tau": TAU,
    "area_min": A_MIN,
    "tau_grid": list(TAU_GRID),
    "area_grid": list(AREA_GRID),
    "gate_set": "R",
    "gate_pts": 0.25,                # stage A: gradi - resto on R clean (point estimate) needed to reopen val
    "gain_clean_pts": 0.5,           # clean: gradi - resto on mIoU-19, with the 95% lower bound above 0
    "seen_drop_max_pts": 0.5,        # clean: 95% lower bound of (seen gradi - seen resto) at least minus this
    "dev_clean": "V",                # the clean set of the development reading (R has two sequences: no interval)
    "fresh_clean": "val",
    "fresh_shift": "val_shift",
    "adverse": list(RM.ADVERSE),
    "oracle_sets": list(ORACLE_SETS),
    "n_boot": 2000,
    "seed": 0,
}

RULE_TEXT = (
    "Regola fissata l'11 dicembre 2026, prima di qualsiasi numero del filtro per gradi. Esplorativa, fuori dalla "
    "preregistrazione del 6 dicembre. L'idea è dell'utente; il modo di renderla è una scelta di chi ha scritto il "
    "codice. Base: la base ufficiale O (ViT-B addestrata sulle 7 classi viste), vocabolario delle 19 classi, nessun "
    "addestramento, nessuna etichetta. Grado 1: un passaggio del modello con i 19 nomi e la regola del resto del 10 "
    "dicembre; un pixel è fermo se il valore con cui la sua classe vince è almeno 0,5. Descrizione della scena: "
    "l'elenco delle classi che hanno pixel fermi su almeno lo 0,02% dell'immagine (sul server non c'è un modello che "
    "scriva frasi). Grado 2: un secondo passaggio del modello con i soli nomi della descrizione. Le classi descritte "
    "prendono i punteggi del secondo passaggio, le altre tengono quelli del grado 1, e su questi 19 punteggi si "
    "applica la regola del resto come sempre. Se la classe che vince è nella descrizione, resta. Se non lo è, il "
    "pixel va alla migliore classe descritta dello stesso lato (vista o nuova); se la descrizione non ha classi di "
    "quel lato, il pixel resta com'è. I pixel fermi tengono la classe del grado 1. Se la descrizione ha meno di due "
    "nomi, o li ha tutti e 19, vale il grado 1. Con i pixel fermi che restano fermi un terzo passaggio non potrebbe "
    "cambiare la descrizione: i gradi sono due. "
    "Confronto: filtro per gradi meno regola del resto, mIoU a 19 classi, sulle stesse immagini. Fase A (sviluppo, "
    "dati già letti molte volte): R pulito, V pulito, V nelle versioni notte, nebbia, neve e pioggia di "
    "Cityscape-Adverse. Soglia: su R pulito il filtro guadagna almeno 0,25 punti sulla regola del resto (stima "
    "puntuale); sotto la soglia Cityscapes val non si riapre e il verdetto è FERMA SU R, con la lettura di sviluppo "
    "tra parentesi. Fase B (solo con il consenso dell'utente): Cityscapes val, pulita e con le alterazioni "
    "shift:mixed. Val è già stata aperta una volta, l'11 dicembre, per la regola del resto, e i suoi numeri per "
    "classe hanno contribuito a questa idea: è una seconda apertura, vale come indicazione e non come conferma "
    "pulita. Lettura. In pulito il filtro passa se guadagna almeno 0,5 punti con limite basso al 95% sopra zero e se "
    "la media IoU delle 7 classi viste non scende più di 0,5 punti (limite basso della differenza almeno −0,5). "
    "Sotto disturbo passa se il limite basso è sopra zero sia su val alterata sia sulla media delle quattro "
    "condizioni di Cityscape-Adverse su V. AGGIUNGE: passa in pulito e sotto disturbo. AGGIUNGE SOLO IN PULITO: "
    "passa in pulito, non sotto disturbo. PICCOLA: in pulito la differenza ha limite basso sopra zero ma non passa "
    "(meno di 0,5 punti, oppure le viste scendono troppo). PEGGIORA: in pulito la differenza ha limite alto sotto "
    "zero. NON AGGIUNGE: altrimenti. Senza Cityscapes val la stessa lettura si fa su V pulito e sulle quattro "
    "condizioni di V e si chiama SOLO SVILUPPO: non è una conferma. Riferimenti, mai parte del verdetto: lo stesso "
    "filtro senza il secondo passaggio (la stessa decisione sui punteggi del grado 1); altri due modi di usare la "
    "descrizione, ciascuno con e senza il secondo passaggio: possono vincere solo i nomi della descrizione e il "
    "resto si divide tra le sole classi nuove descritte (il resto è sempre 1 meno la somma di tutte e 7 le viste), "
    "oppure possono vincere solo i nomi della descrizione e i valori della regola restano com'erano (solo filtro); "
    "il tetto con la descrizione vera, cioè le classi davvero presenti secondo le etichette, con e senza il secondo "
    "passaggio (solo sugli insiemi puliti: non è un metodo, legge le etichette); altre soglie per i pixel fermi (0,3 "
    "e 0,7) e altre "
    "aree minime (0,005% e 0,1%), senza il secondo passaggio. Intervalli: bootstrap per sequenza di Cityscapes, 2000 "
    "ricampionamenti, seme 0. Le etichette servono solo a misurare e ai tetti."
)


def columns() -> List[str]:
    return (["base", RULE_COL, MAIN_COL, "gradi_punteggi", "ridiviso", "ridiviso_punteggi", "quota", "filtro",
             "tetto", "tetto_punteggi"]
            + [f"punteggi@fermo{t:g}" for t in TAU_GRID] + [f"punteggi@area{100 * a:g}" for a in AREA_GRID])


def rule_record() -> Dict:
    return {"rule": RULE, "text": RULE_TEXT, "columns": columns(), "sets": SETS, "stat": list(STAT)}


def usable(n: int, C: int) -> bool:
    """A description can be asked to the model if it has at least two names and not all of them."""
    return 2 <= int(n) < int(C)


# --------------------------------------------------------------------------- per image (GPU or CPU, torch)
def decide(p, is_new, extra_seen=None, extra_new=None):
    """The remainder rule on the scores p [K, H, W] of any K classes; is_new: bool tensor [K].
    Returns (pred, val, base): the rule's class per pixel (index in 0..K-1), the value it wins with, the plain
    argmax. Same construction as remainder.per_image's column resto@1, so that on the full vocabulary the two give
    the same map. With classes of one side only the rule is the argmax. extra_seen / extra_new [H, W]: scores of
    classes that are not candidates but still count in the sum of the seen scores / of the new scores."""
    import torch
    p = p.float()
    base = p.argmax(0)
    seen_t = torch.nonzero(~is_new).flatten()
    new_t = torch.nonzero(is_new).flatten()
    if len(seen_t) == 0 or len(new_t) == 0:
        return base, p.max(0).values, base
    ps, pu = p[seen_t], p[new_t]
    top_s, a_s = ps.max(0)
    top_u, a_u = pu.max(0)
    base_new = is_new[base]
    cls_s = torch.where(base_new, seen_t[a_s], base)
    cls_u = torch.where(base_new, base, new_t[a_u])
    S, U = ps.sum(0), pu.sum(0)
    if extra_seen is not None:
        S = S + extra_seen
    if extra_new is not None:
        U = U + extra_new
    rest = (1.0 - S).clamp_min(0.0)
    part = rest * (top_u / U.clamp_min(1e-30))
    mask = base_new | (part > top_s)
    return torch.where(mask, cls_u, cls_s), torch.where(mask, torch.maximum(top_u, part), top_s), base


def per_image(p1, lab, seen: Sequence[int], second_pass: Callable, oracle: bool = False) -> Dict[str, np.ndarray]:
    """Everything stored for one image. p1: [C, H, W] scores of the first pass (full vocabulary); lab: [H, W]
    (255 = not evaluated); second_pass(idx) -> scores [len(idx), H, W] of the same model asked with the classes idx
    only (a sorted list of class indices); oracle: also the columns whose description comes from the labels.
    Returns cms [K, C, C] (gt, pred) in the order of columns() (zeros for the oracle columns when oracle is False),
    desc [C] (1 = the class is in the description), stat [len(STAT)]."""
    import torch
    p1 = p1.float()
    C = p1.shape[0]
    if tuple(p1.shape[1:]) != tuple(lab.shape):
        raise ValueError(f"shapes: scores {tuple(p1.shape)}, labels {tuple(lab.shape)}")
    dev = p1.device
    seen_t = torch.as_tensor(sorted(int(s) for s in seen), device=dev, dtype=torch.long)
    is_new = torch.ones(C, dtype=torch.bool, device=dev)
    is_new[seen_t] = False
    if len(seen_t) == 0 or not bool(is_new.any()):
        raise ValueError("the vocabulary needs seen and new classes")
    c1, v1, base = decide(p1, is_new)                                   # degree 1: the remainder rule
    n_pix = int(c1.numel())
    lab = lab.to(dev)
    valid = lab != 255
    labv = lab[valid].long()
    if labv.numel() and int(labv.max()) >= C:
        raise ValueError("label outside [0, C)")

    def describe(tau, a_min):
        """Fixed pixels and the description they give: (bool [H, W], bool [C])."""
        anchor = v1 >= float(tau)
        need = max(1, math.ceil(float(a_min) * n_pix - 1e-9))
        return anchor, torch.bincount(c1[anchor], minlength=C) >= need

    def by_side(scores, idx_t, anchor):
        """THE decision of degree 2. The classes idx_t take `scores`, the others keep degree 1; the rule runs on
        the 19 scores as always; a winner that is not among idx_t gives way to the best class of idx_t on its side
        (seen or new), if there is one. Fixed pixels keep degree 1."""
        m = p1.clone()
        m[idx_t] = scores
        cm = decide(m, is_new)[0]
        inside = torch.zeros(C, dtype=torch.bool, device=dev)
        inside[idx_t] = True
        d_new, d_seen = idx_t[is_new[idx_t]], idx_t[~is_new[idx_t]]
        new_side, alt = is_new[cm], cm
        if len(d_new):
            alt = torch.where(new_side, d_new[m[d_new].argmax(0)], alt)
        if len(d_seen):
            alt = torch.where(~new_side, d_seen[m[d_seen].argmax(0)], alt)
        return torch.where(anchor, c1, torch.where(inside[cm], cm, alt))

    def limited(scores, idx_t, anchor, keep_new_share=False):
        """The two reference decisions: only the classes idx_t can win, on `scores`. The seen classes left out stay
        in the sum of the seen scores with their scores of degree 1. The new classes left out stay in the sum of the
        new scores only if keep_new_share (nothing of the remainder is shared again); otherwise the remainder is
        shared among the new classes of idx_t only. Fixed pixels keep degree 1."""
        out = torch.ones(C, dtype=torch.bool, device=dev)
        out[idx_t] = False
        extra_new = p1[out & is_new].sum(0) if keep_new_share else None
        pred = decide(scores, is_new[idx_t], extra_seen=p1[out & ~is_new].sum(0), extra_new=extra_new)[0]
        return torch.where(anchor, c1, idx_t[pred])

    def ask(idx_t):
        s = second_pass([int(i) for i in idx_t.tolist()])
        if s.shape[0] != len(idx_t) or tuple(s.shape[1:]) != tuple(p1.shape[1:]):
            raise ValueError(f"second pass: scores {tuple(s.shape)} for {len(idx_t)} names on {tuple(p1.shape[1:])}")
        return s.float()

    def score_only(tau, a_min):
        a, d = describe(tau, a_min)
        i = torch.nonzero(d).flatten()
        return by_side(p1[i], i, a) if usable(len(i), C) else c1

    preds = {"base": base, RULE_COL: c1}
    anchor, in_d = describe(TAU, A_MIN)
    idx = torch.nonzero(in_d).flatten()
    use2 = usable(len(idx), C)
    dp, p2 = 0.0, None
    if use2:
        sub1 = p1[idx]
        preds["gradi_punteggi"] = by_side(sub1, idx, anchor)
        preds["ridiviso_punteggi"] = limited(sub1, idx, anchor)
        preds["filtro"] = limited(sub1, idx, anchor, keep_new_share=True)
        p2 = ask(idx)                                                   # degree 2: the model asked with those names
        preds[MAIN_COL] = by_side(p2, idx, anchor)
        preds["ridiviso"] = limited(p2, idx, anchor)
        preds["quota"] = limited(p2, idx, anchor, keep_new_share=True)
        dp = float((p2 - sub1).abs().mean())
        del sub1
    else:
        for name in (MAIN_COL, "gradi_punteggi", "ridiviso", "ridiviso_punteggi", "quota", "filtro"):
            preds[name] = c1
    if oracle:
        idx_o = torch.nonzero(torch.bincount(labv, minlength=C) > 0).flatten()     # the classes truly present
        if usable(len(idx_o), C):
            preds["tetto_punteggi"] = by_side(p1[idx_o], idx_o, anchor)
            p3 = p2 if (p2 is not None and torch.equal(idx_o, idx)) else ask(idx_o)
            preds["tetto"] = by_side(p3, idx_o, anchor)
            del p3
        else:
            preds["tetto_punteggi"] = preds["tetto"] = c1
    for t in TAU_GRID:
        preds[f"punteggi@fermo{t:g}"] = score_only(t, A_MIN)
    for a in AREA_GRID:
        preds[f"punteggi@area{100 * a:g}"] = score_only(TAU, a)

    cols = columns()
    cms = np.zeros((len(cols), C, C), np.int64)
    for k, name in enumerate(cols):
        if name in preds:
            cms[k] = torch.bincount(labv * C + preds[name][valid], minlength=C * C).reshape(C, C).cpu().numpy()
    c1v, gv, av = c1[valid], preds[MAIN_COL][valid], anchor[valid]
    r1, r2, ch = c1v == labv, gv == labv, c1v != gv
    stat = [n_pix, int(anchor.sum()), int(len(idx)), int(use2), int(av.sum()), int((av & r1).sum()),
            int((~av).sum()), int((~av & r1).sum()), int(ch.sum()), int((ch & r1).sum()), int((ch & r2).sum()),
            int(round(1e6 * dp))]
    return {"cms": cms, "desc": in_d.long().cpu().numpy().astype(np.int64), "stat": np.asarray(stat, np.int64)}


# --------------------------------------------------------------------------- store (resumable, one per set)
class Store:
    """Per image: cms [n, K, C, C], desc [n, C], stat [n, len(STAT)], ids, groups. Files <path>.npz and
    <path>.json; a store written with another setup (meta) is refused."""

    def __init__(self, path, C: int, meta: Dict):
        self.path, self.C = Path(path), int(C)
        self.cols = columns()
        self.meta = json.loads(json.dumps({**meta, "columns": self.cols}))
        self.ids: List[str] = []
        self.groups: List[str] = []
        self.data: Dict[str, List[np.ndarray]] = {"cms": [], "desc": [], "stat": []}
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
        return {"cms": (len(self.cols), self.C, self.C), "desc": (self.C,), "stat": (len(STAT),)}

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


# --------------------------------------------------------------------------- readouts (CPU)
def _col(arr: Dict, name: str) -> int:
    return arr["cols"].index(name)


def _pct(a, b) -> float:
    return 100.0 * float(a) / float(b) if float(b) > 0 else float("nan")


def choices_on_R(arr: Dict, names: Sequence[str]) -> Dict:
    """What is read on R clean and frozen before any other set: the gate (the filter against the remainder rule)."""
    C = len(names)
    tot = arr["cms"].sum(0)
    f19 = lambda name: CV.miou(tot[_col(arr, name)], range(C))          # noqa: E731
    base, rule, main = f19("base"), f19(RULE_COL), f19(MAIN_COL)
    d = main - rule
    return {"n_images_R": int(arr["cms"].shape[0]), "miou_base_R": base, "miou_rule_R": rule, "miou_main_R": main,
            "gate": {"delta": d, "threshold": RULE["gate_pts"], "pass": bool(d >= RULE["gate_pts"])}}


def shown_columns(oracle: bool) -> List[str]:
    return [c for c in columns() if oracle or c not in ORACLE_COLS]


def summarize(arr: Dict, names: Sequence[str], seen: Sequence[int], n_boot: int = RULE["n_boot"],
              seed: int = RULE["seed"]) -> Dict:
    """All readouts of one set from its stored arrays."""
    C = len(names)
    seen = sorted(int(s) for s in seen)
    new = [c for c in range(C) if c not in seen]
    cms = arr["cms"]
    tot = cms.sum(0)
    oracle = bool(arr["meta"].get("oracle"))
    show = shown_columns(oracle)
    grp = CV.groups_of(names, seen)
    gs = {c: RM.group_sums(cms[:, _col(arr, c)], arr["groups"]) for c in show}
    out: Dict = {"n_images": int(cms.shape[0]), "oracle": oracle, "columns": show, "groups": {}, "vs_rule": {},
                 "vs_base": {}, "per_class": {}}
    for c in show:
        out["groups"][c] = {g: CV.miou(tot[_col(arr, c)], ids) for g, ids in grp.items()}
        if c not in ("base", RULE_COL):
            out["vs_rule"][c] = RM.boot_delta([(gs[c], gs[RULE_COL])], range(C), n_boot, seed)
    for c in (RULE_COL, MAIN_COL):
        out["vs_base"][c] = RM.boot_delta([(gs[c], gs["base"])], range(C), n_boot, seed)
    out["vs_rule_seen"] = RM.boot_delta([(gs[MAIN_COL], gs[RULE_COL])], seen, n_boot, seed)
    out["vs_rule_new"] = RM.boot_delta([(gs[MAIN_COL], gs[RULE_COL])], new, n_boot, seed)
    for c in [RULE_COL, MAIN_COL] + (["tetto"] if oracle else []):
        iou = iou_from_conf(tot[_col(arr, c)])
        out["per_class"][c] = {names[k]: (float(iou[k]) * PTS if tot[0, k].sum() > 0 else float("nan"))
                               for k in range(C)}
    # the description against the classes truly present (labelled pixels), and the fixed pixels
    desc = arr["desc"].astype(bool)
    pres = cms[:, 0].sum(-1) > 0
    hit = desc & pres
    S = dict(zip(STAT, arr["stat"].sum(0).astype(float)))
    n2 = S["passaggio2"]
    out["description"] = {
        "names_mean": float(desc.sum(1).mean()) if len(desc) else float("nan"),
        "true_mean": float(pres.sum(1).mean()) if len(pres) else float("nan"),
        "precision": _pct(hit.sum(), desc.sum()), "recall": _pct(hit.sum(), pres.sum()),
        "recall_seen": _pct(hit[:, seen].sum(), pres[:, seen].sum()),
        "recall_new": _pct(hit[:, new].sum(), pres[:, new].sum()),
        "precision_new": _pct(hit[:, new].sum(), desc[:, new].sum()),
        "exact": _pct((desc == pres).all(1).sum(), len(desc)),
        "second_pass": _pct(n2, len(desc)),
        "score_change": S["dp_micro"] / 1e6 / n2 if n2 else float("nan"),
        "per_class": {names[k]: {"present": int(pres[:, k].sum()), "described": int(desc[:, k].sum()),
                                 "both": int(hit[:, k].sum())} for k in range(C)},
    }
    ev = S["fermi_valutati"] + S["altri_valutati"]
    out["anchors"] = {
        "share_of_pixels": _pct(S["fermi"], S["pixel"]), "share_of_evaluated": _pct(S["fermi_valutati"], ev),
        "right": _pct(S["fermi_giusti"], S["fermi_valutati"]),
        "others_right_rule": _pct(S["altri_giusti"], S["altri_valutati"]),
        "others_right_main": _pct(S["altri_giusti"] + S["cambiati_giusti_dopo"] - S["cambiati_giusti_prima"],
                                  S["altri_valutati"]),
        "changed": _pct(S["cambiati"], ev),
        "changed_right_before": _pct(S["cambiati_giusti_prima"], S["cambiati"]),
        "changed_right_after": _pct(S["cambiati_giusti_dopo"], S["cambiati"]),
    }
    return out


def adverse_mean(arrs: Dict[str, Dict], names: Sequence[str], n_boot: int = RULE["n_boot"],
                 seed: int = RULE["seed"]) -> Dict:
    """Mean over the four adverse conditions of a difference of mIoU-19, resampling the sequences of V jointly.
    Keys: every non-oracle column (minus the remainder rule), plus 'resto-base' and 'gradi-base'."""
    C = len(names)
    keys = [k for k in ADVERSE_SETS if k in arrs]
    if len(keys) != len(ADVERSE_SETS):
        return {}
    ids0, g0 = arrs[keys[0]]["ids"], arrs[keys[0]]["groups"]
    if any(arrs[k]["ids"] != ids0 for k in keys):
        raise ValueError("the adverse sets do not hold the same images in the same order")
    G = lambda k, c: RM.group_sums(arrs[k]["cms"][:, _col(arrs[k], c)], g0)      # noqa: E731
    out = {}
    for c in shown_columns(False):
        if c not in ("base", RULE_COL):
            out[c] = RM.boot_delta([(G(k, c), G(k, RULE_COL)) for k in keys], range(C), n_boot, seed)
    out["resto-base"] = RM.boot_delta([(G(k, RULE_COL), G(k, "base")) for k in keys], range(C), n_boot, seed)
    out["gradi-base"] = RM.boot_delta([(G(k, MAIN_COL), G(k, "base")) for k in keys], range(C), n_boot, seed)
    return out


# --------------------------------------------------------------------------- verdict
def verdict(summ: Dict[str, Dict], adverse: Dict, choices: Dict, stage_b: bool) -> Dict:
    """Reading of RULE_TEXT. summ: {set: summary}; adverse: adverse_mean(); stage_b: Cityscapes val was measured."""
    gate = choices["gate"]
    fresh = bool(stage_b and RULE["fresh_clean"] in summ and RULE["fresh_shift"] in summ)
    clean_set = RULE["fresh_clean"] if fresh else RULE["dev_clean"]
    out: Dict = {"gate": gate, "fresh": fresh, "clean_set": clean_set, "checks": {}}
    ck = out["checks"]
    ck[f"soglia su R: gradi − resto ≥ +{RULE['gate_pts']:.2f} ({gate['delta']:+.2f})"] = bool(gate["pass"])
    if clean_set not in summ:
        out["verdict"] = "FERMA SU R (il resto della fase A non è ancora misurato)" if not gate["pass"] else "INCOMPLETA"
        return out
    d, ds = summ[clean_set]["vs_rule"][MAIN_COL], summ[clean_set]["vs_rule_seen"]
    gain = bool(d["delta"] >= RULE["gain_clean_pts"] and d["lo"] > 0)
    seen_ok = bool(ds["lo"] >= -RULE["seen_drop_max_pts"])
    positive, worse = bool(d["delta"] > 0 and d["lo"] > 0), bool(d["hi"] < 0)
    where = "val pulita" if fresh else "V pulito"
    ck[f"{where}: gradi − resto ≥ +{RULE['gain_clean_pts']:.1f} con limite basso > 0 "
       f"({d['delta']:+.2f}, {d['lo']:+.2f} … {d['hi']:+.2f})"] = gain
    ck[f"{where}: viste, limite basso ≥ −{RULE['seen_drop_max_pts']:.1f} "
       f"({ds['delta']:+.2f}, {ds['lo']:+.2f} … {ds['hi']:+.2f})"] = seen_ok
    parts = []
    if fresh:
        parts.append(("val alterata", summ[RULE["fresh_shift"]]["vs_rule"][MAIN_COL]))
    if adverse:
        parts.append(("media delle 4 condizioni su V", adverse[MAIN_COL]))
    shift_ok = bool(parts) and all(x["lo"] > 0 for _, x in parts)
    ck["sotto disturbo: limite basso > 0 (" + ("; ".join(
        f"{n} {x['delta']:+.2f}, {x['lo']:+.2f} … {x['hi']:+.2f}" for n, x in parts) or "non misurato") + ")"] = shift_ok
    if gain and seen_ok and shift_ok:
        v = "AGGIUNGE"
    elif gain and seen_ok:
        v = "AGGIUNGE SOLO IN PULITO"
    elif positive:
        v = "PICCOLA"
    elif worse:
        v = "PEGGIORA"
    else:
        v = "NON AGGIUNGE"
    out["reading"] = v
    if fresh and not gate["pass"]:
        v = "INCOERENTE: Cityscapes val riaperta con la soglia su R non superata"
    elif not fresh and not gate["pass"]:
        v = f"FERMA SU R (sviluppo: {v})"
    elif not fresh:
        v = f"SOLO SVILUPPO: {v} (senza Cityscapes val)"
    out["verdict"] = v
    return out


# --------------------------------------------------------------------------- report (Italian, for the user)
_f, _ci, _g3 = RM._f, RM._ci, RM._g3
REF_COLS = (("gradi_punteggi", "senza 2° passaggio"), ("tetto", "tetto con la descrizione vera"),
            ("tetto_punteggi", "tetto senza 2° passaggio"))
ALT_COLS = (("ridiviso", "resto ridiviso tra le nuove descritte"), ("ridiviso_punteggi", "lo stesso senza 2° passaggio"),
            ("quota", "valori della regola tenuti, 2° passaggio"), ("filtro", "solo filtro"))


def _meta_lines(meta: Dict) -> List[str]:
    L = [f"Codice {meta.get('commit', '?')} · base O {str(meta.get('O_sha', '?'))[:12]} · regola {meta.get('rule_sha', '?')}"
         f" · fermo da {TAU:g} · area minima {100 * A_MIN:g}%"]
    if meta.get("banner"):
        L.insert(0, meta["banner"])
    for w in meta.get("warnings") or []:
        L.append(f"ATTENZIONE: {w}")
    cc = meta.get("cross_check") or []
    if cc:
        worst = max(max(c["frac_base"], c["frac_rule"]) for c in cc)
        L.append(f"Controllo con la run della regola del resto ({', '.join(c['set'] for c in cc)}): base e resto, "
                 f"pixel diversi al massimo {100 * worst:.4f}%")
    sc = meta.get("self_check")
    if sc:
        L.append(f"Secondo passaggio: testo {'già calcolato' if sc.get('inject') else 'ricalcolato a ogni immagine'} "
                 f"(differenza massima {sc.get('d_full', float('nan')):.1e} sui 19 nomi, {sc.get('d_sub', float('nan')):.1e} su 10)")
    if meta.get("opening"):
        L.append(f"Cityscapes val riaperta il {meta['opening'].get('opened_at', '?')} (seconda apertura: indicazione, "
                 "non conferma pulita)")
    elif meta.get("fresh_note"):
        L.append(meta["fresh_note"])
    return L


def _set_rows(summ: Dict[str, Dict], adverse: Dict) -> List[str]:
    L = ["mIoU-19 (viste/nuove) · Δ = gradi − resto, con intervallo al 95%"]
    for k in SETS:
        if k not in summ:
            continue
        s = summ[k]
        L.append(f"  {SETS[k]['label']:<28} resto {_g3(s['groups'][RULE_COL])} · gradi {_g3(s['groups'][MAIN_COL])} · "
                 f"Δ {_ci(s['vs_rule'][MAIN_COL])}")
        if k == ADVERSE_SETS[-1] and adverse:
            L.append(f"  {'media delle 4 condizioni':<28} Δ {_ci(adverse[MAIN_COL])} · resto − base "
                     f"{_ci(adverse['resto-base'])}")
    return L


def _ref_rows(summ: Dict[str, Dict], adverse: Dict) -> List[str]:
    L = ["Riferimenti, Δ da resto: " + " · ".join(n for _, n in REF_COLS)]
    for k in SETS:
        if k in summ and summ[k]["oracle"]:
            L.append(f"  {SETS[k]['label']:<28} " + " · ".join(_ci(summ[k]["vs_rule"].get(c)) for c, _ in REF_COLS))
    if adverse:
        L.append(f"  {'media delle 4 condizioni':<28} " + _ci(adverse.get(REF_COLS[0][0])))
    return L


def _alt_line(vs: Dict, label: str) -> str:
    return (f"Altri modi di usare la descrizione, Δ da resto su {label}: "
            + " · ".join(f"{n} {_ci(vs.get(c))}" for c, n in ALT_COLS))


def _detail_lines(s: Dict, label: str, names: Sequence[str], seen: Sequence[int]) -> List[str]:
    d, a = s["description"], s["anchors"]
    L = [f"Viste e nuove su {label}: viste Δ {_ci(s['vs_rule_seen'])} · nuove Δ {_ci(s['vs_rule_new'])} · "
         f"gradi − base {_ci(s['vs_base'][MAIN_COL])}",
         f"Descrizione su {label}: {_f(d['names_mean'])} nomi in media (veri {_f(d['true_mean'])}) · precisione "
         f"{_f(d['precision'])}% · richiamo {_f(d['recall'])}% (viste {_f(d['recall_seen'])}%, nuove "
         f"{_f(d['recall_new'])}%) · esatta nel {_f(d['exact'])}% delle immagini",
         f"Pixel fermi su {label}: {_f(a['share_of_pixels'])}% dell'immagine · giusti {_f(a['right'])}% · tra gli "
         f"altri giusti {_f(a['others_right_rule'])}% con la regola e {_f(a['others_right_main'])}% con il filtro · "
         f"pixel cambiati {_f(a['changed'], 2)}% (giusti prima {_f(a['changed_right_before'])}%, dopo "
         f"{_f(a['changed_right_after'])}%)",
         f"Secondo passaggio su {label}: nel {_f(d['second_pass'])}% delle immagini · sposta i punteggi delle classi "
         f"rimaste di {_f(d['score_change'], 4)} in media",
         f"Altre soglie su {label}, senza secondo passaggio, Δ da resto: " + " · ".join(
             [f"fermo da {t:g} {_ci(s['vs_rule'][f'punteggi@fermo{t:g}'])}" for t in TAU_GRID]
             + [f"area {100 * x:g}% {_ci(s['vs_rule'][f'punteggi@area{100 * x:g}'])}" for x in AREA_GRID])]
    new = [c for c in range(len(names)) if c not in set(seen)]
    pc = s["per_class"]
    L.append(f"IoU per classe su {label}, resto → gradi. Nuove: " + ", ".join(
        f"{names[c]} {_f(pc[RULE_COL][names[c]])}→{_f(pc[MAIN_COL][names[c]])}" for c in new) + ". Viste: " + ", ".join(
        f"{names[c]} {_f(pc[RULE_COL][names[c]])}→{_f(pc[MAIN_COL][names[c]])}" for c in sorted(seen)))
    return L


def short_md(summ: Dict[str, Dict], adverse: Dict, ver: Dict, names: Sequence[str], seen: Sequence[int],
             meta: Dict) -> str:
    """The block printed for the thread."""
    L = [f"Filtro per gradi · verdetto: {ver['verdict']}"] + _meta_lines(meta)
    for k, ok in ver["checks"].items():
        L.append(f"- {'sì' if ok else 'no'} · {k}")
    L += _set_rows(summ, adverse) + _ref_rows(summ, adverse)
    cs = ver.get("clean_set")
    if cs in summ:
        label = "val pulita" if ver["fresh"] else "V pulito"
        L.append(_alt_line(summ[cs]["vs_rule"], label))
        if adverse:
            L.append(_alt_line(adverse, "la media delle 4 condizioni"))
        L += _detail_lines(summ[cs], label, names, seen)
    return "\n".join(L) + "\n"


def report_md(summ: Dict[str, Dict], adverse: Dict, ver: Dict, choices: Dict, names: Sequence[str],
              seen: Sequence[int], meta: Dict) -> str:
    L = ["# Filtro per gradi: un controllo", ""] + _meta_lines(meta) + ["", f"**Verdetto: {ver['verdict']}**", ""]
    for k, ok in ver["checks"].items():
        L.append(f"- {'sì' if ok else 'no'} · {k}")
    g = choices["gate"]
    L += ["", f"Su R pulito, prima di ogni altro insieme: base {_f(choices['miou_base_R'], 2)}, resto "
              f"{_f(choices['miou_rule_R'], 2)}, gradi {_f(choices['miou_main_R'], 2)}; differenza "
              f"{_f(g['delta'], 2, True)} (soglia +{g['threshold']:.2f}).", "",
          "| insieme | immagini | base | resto | gradi | Δ gradi − resto (95%) | Δ viste | Δ nuove | gradi − base |",
          "|---|---|---|---|---|---|---|---|---|"]
    for k in SETS:
        if k in summ:
            s = summ[k]
            L.append(f"| {SETS[k]['label']} | {s['n_images']} | {_g3(s['groups']['base'])} | "
                     f"{_g3(s['groups'][RULE_COL])} | {_g3(s['groups'][MAIN_COL])} | {_ci(s['vs_rule'][MAIN_COL])} | "
                     f"{_ci(s['vs_rule_seen'])} | {_ci(s['vs_rule_new'])} | {_ci(s['vs_base'][MAIN_COL])} |")
    if adverse:
        L += ["", "Media delle quattro condizioni di Cityscape-Adverse su V: " + "; ".join(
            f"{n} {_ci(x)}" for n, x in adverse.items())]
    L += ["", "Colonne tra parentesi: viste/nuove. I tetti leggono le etichette (non sono metodi) e ci sono solo "
              "sugli insiemi puliti."]
    for k in SETS:
        if k not in summ:
            continue
        s = summ[k]
        L += ["", f"## {SETS[k]['label']} ({s['n_images']} immagini)", "",
              "| colonna | tutte (19) | viste (7) | nuove (12) | ritagliate (9) | orfane (3) | Δ da resto (95%) |",
              "|---|---|---|---|---|---|---|"]
        for c in s["columns"]:
            gq = s["groups"][c]
            L.append(f"| {c} | " + " | ".join(_f(gq[x]) for x in CV.GROUP_KEYS)
                     + f" | {_ci(s['vs_rule'][c]) if c in s['vs_rule'] else '-'} |")
        L += ["", _alt_line(s["vs_rule"], SETS[k]["label"]), ""] + _detail_lines(s, SETS[k]["label"], names, seen)
        pcd = s["description"]["per_class"]
        L += ["", "Descrizione per classe (immagini in cui è presente / in cui è nella descrizione / entrambe): "
              + "; ".join(f"{n} {v['present']}/{v['described']}/{v['both']}" for n, v in pcd.items())]
        if s["oracle"]:
            pc = s["per_class"]
            L += ["", "IoU per classe con la descrizione vera (tetto): " + ", ".join(
                f"{n} {_f(pc['tetto'][n])}" for n in names)]
    L += ["", "## Regola di lettura (registrata prima dei dati)", "", RULE_TEXT]
    return "\n".join(L) + "\n"
