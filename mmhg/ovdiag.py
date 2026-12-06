"""Open-vocabulary diagnostic on SOURCE images (optional, not part of the plan's E1).

Question: does adapting the encoder on the seen classes damage classes that were
never supervised, and by how much as the adaptation gets stronger?

The base and every candidate are run on source images of V with a larger test
vocabulary (Cityscapes-19 by default), on the original images (`clean`: the cost
of adapting when there is no shift) and on synthetically shifted ones
(`shift:mixed`: cost and benefit together). Seven classes were supervised (CS-7);
the other names were never supervised by the base nor by any LoRA: their
Cityscapes annotations are used here ONLY to measure, never to train, select a
candidate, tune a strength or a threshold. They are "development-novel"
classes: once looked at they can no longer count as an untouched test, which
stays the job of the target benchmarks.

Besides the measured IoU the report checks two label-free predictors of the
damage, both available before any label is read:
  * text: similarity of a novel class name to the supervised vocabulary;
  * probes: how the share of pixels assigned to each class changes on the fixed
    probe images P when a candidate is active (predictions only, no labels).
"""
from __future__ import annotations

import json
from typing import Dict, List, Optional, Sequence

import numpy as np

from .evaluation import conf_group_bootstrap, iou_from_conf, spearman
from .utility import UtilityTable

PTS = 100.0
ROLES = ("library", "baseline", "mixture")


def _miou_gt(cm: np.ndarray, classes: Sequence[int]) -> float:
    """Mean IoU over the classes of `classes` that have ground-truth pixels (standard dataset mIoU)."""
    iou = iou_from_conf(cm)
    idx = [c for c in classes if cm[c].sum() > 0]
    return float(np.mean(iou[idx])) if idx else float("nan")


def _hmean(s: float, u: float) -> float:
    return 2 * s * u / (s + u) if np.isfinite(s) and np.isfinite(u) and (s + u) > 0 else float("nan")


def _multi_group_bootstrap(CMs: Sequence[np.ndarray], groups: Sequence[str], fn, n_boot: int = 2000,
                           seed: int = 0) -> Dict[str, float]:
    """CI of fn([pooled confusion matrix of each candidate]), resampling whole groups with the SAME
    resample for every candidate, so that the statistic may compare more than two candidates."""
    ug, inv = np.unique(np.asarray(groups), return_inverse=True)
    C = CMs[0].shape[-1]
    G = np.zeros((len(CMs), len(ug), C, C))
    for k, cm in enumerate(CMs):
        np.add.at(G[k], inv, cm)
    rng = np.random.default_rng(seed)
    vals = np.empty(n_boot)
    for b in range(n_boot):
        w = np.bincount(rng.integers(0, len(ug), size=len(ug)), minlength=len(ug)).astype(float)
        vals[b] = fn([np.tensordot(w, G[k], 1) for k in range(len(CMs))])
    vals = vals[np.isfinite(vals)]
    lo, hi = (float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))) if len(vals) else (float("nan"),) * 2
    return {"value": float(fn([cm.sum(0) for cm in CMs])), "lo": lo, "hi": hi}


def analyse(table: UtilityTable, split: str, variant: str, class_names: Sequence[str], seen_names: Sequence[str],
            text_emb: Optional[np.ndarray] = None, probe_hist: Optional[Dict] = None,
            mixtures: Optional[Dict[str, Dict[str, float]]] = None, n_boot: int = 2000, seed: int = 0) -> Dict:
    names = list(class_names)
    seen = [names.index(n) for n in seen_names]
    novel = [i for i in range(len(names)) if i not in set(seen)]
    imgs, groups, cands, _, CM = table.matrix(split, variant, roles=ROLES)
    assert cands and cands[0] == "0", "candidate '0' (no-op) must be present"
    pooled = {c: CM[:, j].sum(0) for j, c in enumerate(cands)}
    gt = pooled["0"].sum(1)
    out: Dict = {"split": split, "variant": variant, "n_images": len(imgs), "n_groups": len(set(groups)),
                 "classes": names, "seen": [names[i] for i in seen], "novel": [names[i] for i in novel],
                 "novel_with_gt": [names[i] for i in novel if gt[i] > 0],
                 "gt_pixel_share": (gt / max(1, gt.sum())).tolist(), "candidates": cands,
                 "run_ids": sorted({r["run_id"] for r in table.rows})}

    f_seen = lambda cm: _miou_gt(cm, seen)        # noqa: E731
    f_novel = lambda cm: _miou_gt(cm, novel)      # noqa: E731
    per = {}
    for j, c in enumerate(cands):
        cm = pooled[c]
        s, u = f_seen(cm), f_novel(cm)
        pred = cm.sum(0)
        d = {"miou_all": _miou_gt(cm, range(len(names))) * PTS, "miou_seen": s * PTS, "miou_novel": u * PTS,
             "hmean": _hmean(s, u) * PTS,
             "novel_collapsed": [names[i] for i in novel if gt[i] > 0 and pred[i] == 0],
             "pred_share_novel": float(pred[novel].sum() / max(1, pred.sum())),
             "iou": (iou_from_conf(cm) * PTS).tolist()}
        if c != "0":
            ds = conf_group_bootstrap(CM[:, j], CM[:, 0], groups, f_seen, n_boot=n_boot, seed=seed)
            du = conf_group_bootstrap(CM[:, j], CM[:, 0], groups, f_novel, n_boot=n_boot, seed=seed)
            d.update({"delta_seen": ds["delta"] * PTS, "delta_seen_ci95": {"lo": ds["lo"] * PTS, "hi": ds["hi"] * PTS},
                      "delta_novel": du["delta"] * PTS, "delta_novel_ci95": {"lo": du["lo"] * PTS, "hi": du["hi"] * PTS},
                      "delta_iou": ((iou_from_conf(cm) - iou_from_conf(pooled["0"])) * PTS).tolist()})
        per[c] = d
    out["per_candidate"] = per

    # ---- strength series: single-component mixtures of the same adapter, plus 0 and the adapter itself
    series: Dict[str, List] = {}
    for m, w in (mixtures or {}).items():
        if m in per and len(w) == 1:
            (comp, weight), = w.items()
            if comp in per:
                series.setdefault(comp, []).append((float(weight), m))
    f_h = lambda cm: _hmean(f_seen(cm), f_novel(cm))      # noqa: E731
    out["strength_series"] = {}
    for comp, pts in series.items():
        pts = sorted([(0.0, "0")] + pts + [(1.0, comp)])
        j0, j1 = cands.index("0"), cands.index(comp)
        rows = []
        for w, c in pts:
            row = {"strength": w, "candidate": c, "miou_all": per[c]["miou_all"], "miou_seen": per[c]["miou_seen"],
                   "miou_novel": per[c]["miou_novel"], "hmean": per[c]["hmean"]}
            if 0.0 < w < 1.0:
                # is this intermediate strength better than BOTH ends? One group resample for the three candidates;
                # np.maximum keeps a NaN (a resample without novel pixels), which is then dropped from the interval
                r = _multi_group_bootstrap([CM[:, cands.index(c)], CM[:, j0], CM[:, j1]], groups,
                                           lambda P: f_h(P[0]) - float(np.maximum(f_h(P[1]), f_h(P[2]))),
                                           n_boot=n_boot, seed=seed)
                row["hmean_vs_best_end"] = r["value"] * PTS
                row["hmean_vs_best_end_ci95"] = {"lo": r["lo"] * PTS, "hi": r["hi"] * PTS}
            rows.append(row)
        out["strength_series"][comp] = rows

    nov_gt = [i for i in novel if gt[i] > 0]
    # ---- label-free predictor 1: text similarity of the class name to the supervised vocabulary
    if text_emb is not None and len(nov_gt) >= 3:
        E = np.asarray(text_emb, float)
        E = E / np.linalg.norm(E, axis=1, keepdims=True)
        sim = E[novel] @ E[seen].T
        near = {names[u]: {"nearest_seen": names[seen[int(sim[k].argmax())]], "similarity": float(sim[k].max())}
                for k, u in enumerate(novel)}
        s_gt = np.array([near[names[u]]["similarity"] for u in nov_gt])
        base_iou = np.array([per["0"]["iou"][u] for u in nov_gt])
        out["text_similarity"] = {
            "per_class": near, "n_classes": len(nov_gt),
            "spearman_similarity_vs_base_iou": spearman(s_gt, base_iou),
            "spearman_similarity_vs_delta_iou": {c: spearman(s_gt, np.array([per[c]["delta_iou"][u] for u in nov_gt]))
                                                 for c in cands if c != "0"}}

    # ---- label-free predictor 2: change of the prediction share of each class on the probe images
    if probe_hist is not None and len(nov_gt) >= 3:
        H = np.asarray(probe_hist["hist"], float)                       # [n_probe, n_cand, T]
        pc = list(probe_hist["candidates"])
        share = H.sum(0) / np.maximum(1.0, H.sum((0, 2)))[:, None]       # [n_cand, T]
        eps = 1e-6
        j0 = pc.index("0")
        res = {"n_probes": int(H.shape[0]), "per_candidate": {}}
        xs, ys = [], []
        for c in cands:
            if c == "0" or c not in pc:
                continue
            j = pc.index(c)
            log_ratio = np.log((share[j] + eps) / (share[j0] + eps))
            dn = float(share[j, novel].sum() - share[j0, novel].sum())
            x = log_ratio[nov_gt]; y = np.array([per[c]["delta_iou"][u] for u in nov_gt])
            res["per_candidate"][c] = {"novel_share_on_probes": float(share[j, novel].sum()),
                                       "delta_novel_share_on_probes": dn,
                                       "delta_miou_novel_measured": per[c]["delta_novel"],
                                       "spearman_class_level": spearman(x, y),
                                       "log_share_ratio": {names[u]: float(log_ratio[u]) for u in novel}}
            xs += x.tolist(); ys += y.tolist()
        res["novel_share_on_probes_noop"] = float(share[j0, novel].sum())
        res["spearman_all_pairs"] = spearman(np.array(xs), np.array(ys)) if len(xs) >= 3 else float("nan")
        res["n_pairs"] = len(xs)
        cs = list(res["per_candidate"])
        res["spearman_candidate_level"] = (spearman(np.array([res["per_candidate"][c]["delta_novel_share_on_probes"] for c in cs]),
                                                    np.array([res["per_candidate"][c]["delta_miou_novel_measured"] for c in cs]))
                                           if len(cs) >= 3 else float("nan"))
        res["n_candidates"] = len(cs)
        out["probe_prediction_share"] = res
    return out


# --------------------------------------------------------------------------- report
def _f(x, nd=2):
    return "n.d." if x is None or not np.isfinite(x) else f"{x:.{nd}f}"


def _pm(x, nd=2):
    return "n.d." if x is None or not np.isfinite(x) else f"{x:+.{nd}f}"


def to_markdown(res: Dict, synthetic: bool = False, banner: Optional[str] = None) -> str:
    L = []
    if banner:
        L.append(f"> **{banner}**\n")
    if synthetic:
        L.append("> **DATI SINTETICI — smoke test del codice. Nessun valore qui è un risultato scientifico.**\n")
    L.append(f"# Diagnostica a vocabolario aperto su immagini sorgente — split {res['split']}, variante `{res['variant']}`\n")
    L.append("> Passo facoltativo, fuori dal piano E0/E1. Le etichette Cityscapes delle classi mai supervisionate sono usate "
             "**solo per misurare**: nessun candidato, intensità o soglia va scelto su questi valori. Sono classi nuove "
             "*di sviluppo*: dopo averle guardate non valgono più come test intatto, che resta quello sui target.\n")
    L.append(f"Vocabolario di {len(res['classes'])} classi su {res['n_images']} immagini sorgente ({res['n_groups']} sequenze). "
             f"Viste (supervisionate in CS-7): {', '.join(res['seen'])}. Nuove con pixel annotati in questo split: "
             f"{', '.join(res['novel_with_gt']) or 'nessuna'}. La mIoU è calcolata sulle classi che hanno pixel annotati; "
             "quella delle classi viste qui è misurata dentro il vocabolario grande, quindi non è confrontabile con la tabella E1.\n")
    if str(res["variant"]).startswith("shift"):
        L.append("In questa variante ogni immagine è trasformata con una delle famiglie usate per addestrare gli adattatori. "
                 "Il vantaggio sulle classi viste è quindi ottimistico rispetto a un dominio reale. Il confronto con la variante "
                 "`clean`, sulle stesse immagini, dice quanto costa l'adattamento quando lo spostamento non c'è.\n")
    L.append("| Candidato | mIoU tutte | mIoU viste | mIoU nuove | Media armonica | Δ viste vs 0 (IC95) | Δ nuove vs 0 (IC95) | Classi nuove mai predette |")
    L.append("|---|---|---|---|---|---|---|---|")
    for c, d in res["per_candidate"].items():
        if "delta_seen" in d:
            ds = f"{_pm(d['delta_seen'])} ({_f(d['delta_seen_ci95']['lo'])} … {_f(d['delta_seen_ci95']['hi'])})"
            du = f"{_pm(d['delta_novel'])} ({_f(d['delta_novel_ci95']['lo'])} … {_f(d['delta_novel_ci95']['hi'])})"
        else:
            ds = du = "riferimento"
        L.append(f"| {c} | {_f(d['miou_all'])} | {_f(d['miou_seen'])} | {_f(d['miou_novel'])} | {_f(d['hmean'])} | {ds} | {du} | "
                 f"{', '.join(d['novel_collapsed']) or 'nessuna'} |")
    L.append("")
    for comp, pts in (res.get("strength_series") or {}).items():
        L.append(f"## Intensità dell'adattamento: `{comp}` da 0 (base) a 1 (adattatore intero)\n")
        L.append("| Intensità | Candidato | mIoU tutte | mIoU viste | mIoU nuove | Media armonica | "
                 "Media armonica rispetto al migliore dei due estremi (IC95) |\n|---|---|---|---|---|---|---|")
        for p in pts:
            if "hmean_vs_best_end" in p:
                e = (f"{_pm(p['hmean_vs_best_end'])} ({_f(p['hmean_vs_best_end_ci95']['lo'])} … "
                     f"{_f(p['hmean_vs_best_end_ci95']['hi'])})")
            else:
                e = "estremo"
            L.append(f"| {p['strength']:.2f} | {p['candidate']} | {_f(p.get('miou_all'))} | {_f(p['miou_seen'])} | "
                     f"{_f(p['miou_novel'])} | {_f(p['hmean'])} | {e} |")
        L.append("")
        L.append("Un'intensità intermedia serve solo se supera entrambi gli estremi: l'ultima colonna deve essere positiva "
                 "con l'intervallo sopra zero. Se il massimo sta a 0 o a 1 non c'è un compromesso da scegliere. "
                 "Per non scegliere l'intensità sugli stessi dati che la giudicano, il valore da leggere è quello a 0,50.\n")
    names = res["classes"]
    nov = [names.index(n) for n in res["novel_with_gt"]]
    if nov:
        L.append("## IoU per classe nuova (fra parentesi la differenza dal candidato 0)\n")
        L.append("| Candidato | " + " | ".join(names[u] for u in nov) + " |")
        L.append("|---|" + "---|" * len(nov))
        L.append("| quota dei pixel annotati | " + " | ".join(f"{100 * res['gt_pixel_share'][u]:.2f}%" for u in nov) + " |")
        for c, d in res["per_candidate"].items():
            if "delta_iou" in d:
                L.append(f"| {c} | " + " | ".join(f"{_f(d['iou'][u], 1)} ({_pm(d['delta_iou'][u], 1)})" for u in nov) + " |")
            else:
                L.append(f"| {c} | " + " | ".join(_f(d['iou'][u], 1) for u in nov) + " |")
        L.append("")
    ts = res.get("text_similarity")
    if ts:
        L.append("## Il nome della classe prevede il danno? (similarità testuale col vocabolario visto)\n")
        L.append("| Classe nuova | Classe vista più vicina | Similarità coseno |\n|---|---|---|")
        for n, d in ts["per_class"].items():
            L.append(f"| {n} | {d['nearest_seen']} | {d['similarity']:.3f} |")
        L.append("")
        L.append(f"Correlazione di Spearman, su {ts['n_classes']} classi nuove con pixel annotati, fra la similarità e la IoU "
                 f"della base: {_f(ts['spearman_similarity_vs_base_iou'])}. Fra la similarità e la variazione di IoU portata da ciascun candidato: "
                 + "; ".join(f"`{c}` {_f(v)}" for c, v in ts["spearman_similarity_vs_delta_iou"].items())
                 + ". Con così poche classi sono valori indicativi, non un test.\n")
    pp = res.get("probe_prediction_share")
    if pp:
        L.append("## Un segnale senza etichette prevede il danno? (quota di predizione sulle immagini sonda P)\n")
        L.append(f"Per ogni candidato si misura, sulle {pp['n_probes']} immagini sonda e senza usare etichette, quanta parte dei pixel "
                 f"viene assegnata alle classi nuove (base: {100 * pp['novel_share_on_probes_noop']:.2f}%). Se l'adattamento "
                 "sposta pixel dalle classi nuove a quelle viste, questa quota scende prima ancora di guardare le etichette.\n")
        L.append("| Candidato | Quota di pixel sulle classi nuove (sonde) | Variazione dalla base | Δ mIoU nuove misurata su V | Spearman per classe |\n|---|---|---|---|---|")
        for c, d in pp["per_candidate"].items():
            L.append(f"| {c} | {100 * d['novel_share_on_probes']:.2f}% | {_pm(100 * d['delta_novel_share_on_probes'])} pt | "
                     f"{_pm(d['delta_miou_novel_measured'])} | {_f(d['spearman_class_level'])} |")
        L.append("")
        L.append(f"Correlazione di Spearman fra la variazione della quota (per classe, in logaritmo) e la variazione di IoU misurata, "
                 f"su {pp['n_pairs']} coppie candidato-classe: **{_f(pp['spearman_all_pairs'])}**. Fra la variazione della quota "
                 f"totale e la Δ mIoU nuove, su {pp['n_candidates']} candidati: **{_f(pp['spearman_candidate_level'])}**. "
                 "Le coppie non sono indipendenti (stesse classi, stesse immagini): è una prima lettura, non una stima di significatività.\n")
    L.append("| Voce | Stato |\n|---|---|")
    status = "sintetico (smoke test)" if synthetic else ("prova a secco, non un risultato" if banner else "misurato")
    L.append(f"| Valori in tabella | {status} — run: {', '.join(res['run_ids'])} |")
    L.append("| Uso delle etichette delle classi nuove | solo misura su immagini sorgente; nessuna scelta dipende da questi valori |")
    L.append("| Validità come test a vocabolario aperto | no: classi di sviluppo, immagini della sorgente |")
    return "\n".join(L) + "\n"


def write(res: Dict, prefix: str, synthetic: bool = False, banner: Optional[str] = None):
    with open(prefix + ".json", "w") as f:
        json.dump({"synthetic": synthetic, "banner": banner, **res}, f, indent=1)
    with open(prefix + ".md", "w") as f:
        f.write(to_markdown(res, synthetic, banner))
