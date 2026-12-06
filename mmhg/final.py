"""Full experiment on the verification set (preregistration, sections 4.2, 4.3, 5.3, 5.4).

Settings (each one = a set of candidate adapters + the selector allowed to choose among them):
  * fold_<family> for the four development families: the selector trained WITHOUT that family
    (neither its adapters, both seeds, nor images altered with it) chooses between that family's
    adapters and the base;
  * jpeg, haze: the selector trained on all four development families chooses between the two
    adapters of the reserve family and the base (JPEG enters the sign rule, haze is reported);
  * full: the same selector chooses among the whole library (report only).
Verification images: Cityscapes val, each altered once with the family given by a hash of its id
(`transforms.verification_family`: four development families + haze + jpeg).

Reg = mean over images of q(oracle) - q(choice), the oracle being the best candidate of the setting.
A contrast "A vs B" is Reg(A) - Reg(B) (positive = B better). Delta_1 = Reg(E_reg) - Reg(EJ_reg),
Delta_2 = Reg(E_glob) - Reg(E_reg). Pooled estimate = mean over images of the per-image difference
averaged over the four folds; 95% CI = bootstrap over whole driving sequences.

Outcome of a contrast (thresholds preregistered, delta = 0.5 points of q):
  positive      CI entirely above 0, estimate >= delta, same sign (> 0) in 3 of the 4 folds and on jpeg;
  negative      upper CI bound < delta and room to improve: restricted margin (oracle minus best fixed
                candidate, among the setting's adapters and the base) >= 2 delta;
  inconclusive  any other case.
Derivative hypothesis: Delta_1 positive AND EJ_reg beats both swapped J and E at two intensities
(same rule; a tie fails J). Space hypothesis: Delta_2 positive AND E_reg beats the random partition.
"""
from __future__ import annotations

import json
from typing import Dict, List, Optional, Sequence

import numpy as np

from .evaluation import conf_group_bootstrap, group_bootstrap_mean, iou_from_conf
from .selector import QueryView, oracle_q, q_of_choice

PTS = 100.0


def outcome(est: float, lo: float, hi: float, fold_ests: Sequence[float], jpeg_est: Optional[float],
            restricted_margin: float, delta: float) -> Dict:
    n_pos = int(sum(1 for x in fold_ests if np.isfinite(x) and x > 0))
    jpeg_ok = jpeg_est is not None and np.isfinite(jpeg_est) and jpeg_est > 0
    signs = n_pos >= 3 and jpeg_ok
    if lo > 0 and est >= delta and signs:
        o = "positivo"
    elif hi < delta and restricted_margin >= 2 * delta:
        o = "negativo"
    else:
        o = "inconcludente"
    return {"outcome": o, "folds_positive": n_pos, "jpeg_positive": bool(jpeg_ok), "sign_rule_met": bool(signs),
            "room_to_improve": bool(restricted_margin >= 2 * delta)}


def miou_parts(cm: np.ndarray, seen_idx: Sequence[int], unseen_idx: Sequence[int]) -> Dict[str, float]:
    iou = iou_from_conf(cm) * PTS
    with np.errstate(invalid="ignore"):
        s = float(np.nanmean(iou[list(seen_idx)])) if len(seen_idx) else float("nan")
        u = float(np.nanmean(iou[list(unseen_idx)])) if len(unseen_idx) else float("nan")
    hm = 2 * s * u / (s + u) if np.isfinite(s) and np.isfinite(u) and (s + u) > 0 else float("nan")
    return {"seen": s, "unseen": u, "hmean": hm}


class Analysis:
    def __init__(self, view: QueryView, cm19: Optional[np.ndarray], seen_idx, unseen_idx, cfg_final: Dict,
                 help_eps: float, n_boot: int, seed: int = 0):
        self.v, self.cm19 = view, cm19
        self.seen_idx, self.unseen_idx = list(seen_idx), list(unseen_idx)
        self.delta = float(cfg_final["delta_pts"])
        self.tol = float(cfg_final["unseen_tolerance_pts"])
        self.coverage = [float(c) for c in cfg_final.get("coverage", [0.1, 0.25])]
        self.help_eps, self.n_boot, self.seed = float(help_eps), int(n_boot), seed
        self.settings: Dict[str, Dict] = {}

    # ------------------------------------------------------------------ per setting
    def add_setting(self, name: str, adapters: List[str], choices: Dict[str, np.ndarray], gains: Dict[str, np.ndarray],
                    taus: Dict[str, float], references: Dict[str, np.ndarray], kind: str):
        """choices: {policy name: chosen column in [base] + adapters}, for signature variants and references."""
        v = self.v
        orc = oracle_q(v, adapters)
        cols = [0] + [v.col[a] for a in adapters]
        mean_q = v.Q[:, cols].mean(0)
        best_fixed = int(mean_q.argmax())
        restricted_margin = float((orc.mean() - mean_q.max()) * PTS)
        pol = {}
        qs = {}
        for name_, ch in list(choices.items()) + list(references.items()):
            q = q_of_choice(v, adapters, ch)
            gain = (q - v.Q[:, 0]) * PTS
            inter = ch > 0
            d = {"reg": float(((orc - q) * PTS).mean()), "mean_q": float(q.mean() * PTS),
                 "n_interventions": int(inter.sum()), "n_harmful": int((inter & (gain < -self.help_eps)).sum()),
                 "n_no_gain": int((inter & (gain <= 0)).sum()), "n_images": int(len(q)),
                 "chosen": {(["0"] + adapters)[j]: int((ch == j).sum()) for j in range(len(adapters) + 1)}}
            if name_ in taus:
                d["tau"] = float(taus[name_])
            if name_ in gains:
                d["harm_at_coverage"] = self._harm_at_coverage(gains[name_], adapters)
            pol[name_] = d
            qs[name_] = q
        self.settings[name] = {"kind": kind, "adapters": list(adapters), "oracle_mean_q": float(orc.mean() * PTS),
                               "best_fixed_hindsight": (["0"] + adapters)[best_fixed],
                               "restricted_margin_pts": restricted_margin, "policies": pol,
                               "_q": qs, "_orc": orc, "_choices": {**choices, **references}}

    def _harm_at_coverage(self, G: np.ndarray, adapters: List[str]) -> Dict[str, float]:
        v = self.v
        best = G.argmax(1)
        g = G[np.arange(len(G)), best]
        actual = (v.Q[np.arange(len(G)), [v.col[adapters[j]] for j in best]] - v.Q[:, 0]) * PTS
        order = np.argsort(-g, kind="mergesort")
        out = {}
        for c in self.coverage:
            k = max(1, int(round(c * len(G))))
            sel = order[:k]
            out[f"{c:g}"] = float((actual[sel] < -self.help_eps).mean())
        return out

    # ------------------------------------------------------------------ contrasts
    def contrast(self, A: str, B: str, folds: Sequence[str], jpeg: Optional[str] = "jpeg") -> Optional[Dict]:
        """Reg(A) - Reg(B) pooled over `folds`, with the per-fold and jpeg estimates and the outcome."""
        if not all(A in self.settings[f]["_q"] and B in self.settings[f]["_q"] for f in folds):
            return None
        per = np.stack([(self.settings[f]["_q"][B] - self.settings[f]["_q"][A]) * PTS for f in folds])   # [F, n]
        d = per.mean(0)
        ci = group_bootstrap_mean(d, self.v.groups, n_boot=self.n_boot, seed=self.seed)
        fold_ests = {f: float(per[i].mean()) for i, f in enumerate(folds)}
        jp = None
        if jpeg and jpeg in self.settings and A in self.settings[jpeg]["_q"] and B in self.settings[jpeg]["_q"]:
            jp = float(((self.settings[jpeg]["_q"][B] - self.settings[jpeg]["_q"][A]) * PTS).mean())
        rm = float(np.mean([self.settings[f]["restricted_margin_pts"] for f in folds]))
        res = {"A": A, "B": B, "estimate": float(d.mean()), "ci95": [ci["lo"], ci["hi"]], "n_groups": ci["n_groups"],
               "per_fold": fold_ests, "jpeg": jp, "restricted_margin_pts": rm}
        res.update(outcome(res["estimate"], ci["lo"], ci["hi"], list(fold_ests.values()), jp, rm, self.delta))
        return res

    def contrast_setting(self, A: str, B: str, setting: str) -> Optional[Dict]:
        s = self.settings.get(setting)
        if s is None or A not in s["_q"] or B not in s["_q"]:
            return None
        d = (s["_q"][B] - s["_q"][A]) * PTS
        ci = group_bootstrap_mean(d, self.v.groups, n_boot=self.n_boot, seed=self.seed)
        return {"A": A, "B": B, "estimate": float(d.mean()), "ci95": [ci["lo"], ci["hi"]]}

    # ------------------------------------------------------------------ open vocabulary
    def unseen(self, policy: str, folds: Sequence[str]) -> Optional[Dict]:
        if self.cm19 is None or not all(policy in self.settings[f]["_choices"] for f in folds):
            return None
        n = len(self.v.ids)
        CMa = np.zeros((n,) + self.cm19.shape[2:], np.float64)
        for f in folds:
            s = self.settings[f]
            ch = s["_choices"][policy]
            cols = np.array([0] + [self.v.col[a] for a in s["adapters"]])
            CMa += self.cm19[np.arange(n), cols[ch]]
        CMb = self.cm19[:, 0].astype(np.float64) * len(folds)

        def fn_u(cm):
            return miou_parts(cm, self.seen_idx, self.unseen_idx)["unseen"]

        def fn_s(cm):
            return miou_parts(cm, self.seen_idx, self.unseen_idx)["seen"]

        du = conf_group_bootstrap(CMa, CMb, self.v.groups, fn_u, n_boot=self.n_boot, seed=self.seed)
        ds = conf_group_bootstrap(CMa, CMb, self.v.groups, fn_s, n_boot=self.n_boot, seed=self.seed)
        return {"policy": policy, "folds": list(folds), "policy_miou": miou_parts(CMa.sum(0), self.seen_idx, self.unseen_idx),
                "base_miou": miou_parts(CMb.sum(0), self.seen_idx, self.unseen_idx),
                "delta_unseen": {"estimate": du["delta"], "ci95": [du["lo"], du["hi"]]},
                "delta_seen": {"estimate": ds["delta"], "ci95": [ds["lo"], ds["hi"]]},
                "tolerance_pts": self.tol, "within_tolerance": bool(np.isfinite(du["lo"]) and du["lo"] >= -self.tol)}

    def pixel_fp(self, policy: str, folds: Sequence[str], class_names: Sequence[str]) -> Optional[Dict]:
        """Change of false-positive pixels per class (share of valid pixels, per mille) of a policy against the base."""
        if self.v.CM is None or not all(policy in self.settings[f]["_choices"] for f in folds):
            return None
        n = len(self.v.ids)
        cma = np.zeros(self.v.CM.shape[2:], np.float64)
        for f in folds:
            s = self.settings[f]
            cols = np.array([0] + [self.v.col[a] for a in s["adapters"]])
            cma += self.v.CM[np.arange(n), cols[s["_choices"][policy]]].sum(0)
        cmb = self.v.CM[:, 0].sum(0).astype(np.float64) * len(folds)
        fp = lambda cm: cm.sum(0) - np.diag(cm)  # noqa: E731
        tot = max(1.0, cmb.sum())
        return {c: float((fp(cma)[i] - fp(cmb)[i]) / tot * 1000) for i, c in enumerate(class_names)}

    # ------------------------------------------------------------------ export
    def public(self) -> Dict:
        out = {}
        for k, s in self.settings.items():
            out[k] = {kk: vv for kk, vv in s.items() if not kk.startswith("_")}
        return out


def per_seed(view: QueryView, adapters: List[str], G: np.ndarray, tau: float, seed_of: Dict[str, int]) -> Dict[str, float]:
    """Reg when the setting holds a single seed: choice between that adapter and the base."""
    out = {}
    for j, a in enumerate(adapters):
        g = G[:, j]
        ch = np.where(g > tau, 1, 0)
        q = q_of_choice(view, [a], ch)
        out[f"seed {seed_of[a]} ({a})"] = float(((oracle_q(view, [a]) - q) * PTS).mean())
    return out


# ---------------------------------------------------------------------------------------- report
VAR_LABEL = {"E_glob": "E globale", "EJ_glob": "E+J globale", "E_reg": "E regionale", "EJ_reg": "E+J regionale",
             "E2a_reg": "E a due intensità (0,5 e 1)", "EJ_swapJ_reg": "E+J con J scambiato",
             "EJ_swapSig_reg": "firma E+J scambiata", "E_rand": "E su partizione casuale", "Dnorm": "solo norma e spettro di D",
             "base": "base da sola", "best_fixed_V": "miglior fisso scelto su V", "clip_centroid": "centroide CLIP (SemLA) con soglia"}


def _f(x, nd=2):
    return "n.d." if x is None or not np.isfinite(x) else f"{x:.{nd}f}"


def _ci(c):
    return f"{_f(c[0])} … {_f(c[1])}"


def to_markdown(rep: Dict, banner: Optional[str] = None) -> str:
    L = []
    if banner:
        L.append(f"> **{banner}**\n")
    L.append("# Esperimento completo sulla verifica\n")
    L.append(f"Verifica: {rep['n_images']} immagini di Cityscapes val ({rep['n_groups']} sequenze), alterate una volta "
             f"per tutte con una famiglia ciascuna. Lucchetto della verifica: aperta il {rep['verification_opened_at']}. "
             f"Soglia di utilità δ = {rep['delta_pts']} punti di q.\n")
    if rep.get("j_note"):
        L.append(f"> {rep['j_note']}\n")
    L.append("## Le due ipotesi\n")
    for h in ("derivata", "spazio"):
        d = rep["hypotheses"].get(h)
        if d:
            L.append(f"- **Ipotesi «{h}»: {d['verdict']}.** {d['why']}")
    L.append("")
    L.append("## Confronti (Reg(A) − Reg(B); positivo = B sceglie meglio)\n")
    L.append("| Confronto | A | B | Stima (pt) | IC95 | Fold con segno + | JPEG | Margine ristretto | Esito |")
    L.append("|---|---|---|---|---|---|---|---|---|")
    for name, c in rep["contrasts"].items():
        if c is None:
            L.append(f"| {name} | | | non calcolato | | | | | |")
            continue
        L.append(f"| {name} | {VAR_LABEL.get(c['A'], c['A'])} | {VAR_LABEL.get(c['B'], c['B'])} | {_f(c['estimate'])} | "
                 f"{_ci(c['ci95'])} | {c['folds_positive']}/4 | {_f(c['jpeg'])} | {_f(c['restricted_margin_pts'])} | **{c['outcome']}** |")
    L.append("")
    L.append("Regola: positivo se l'IC95 è tutto sopra zero, la stima è almeno δ e il segno è positivo in tre fold su quattro "
             "e sulla famiglia JPEG; negativo se l'estremo superiore è sotto δ e il margine ristretto (oracolo meno miglior "
             "candidato fisso, fra gli esclusi e la base) è almeno 2δ; altrimenti inconcludente.\n")
    if any(c is not None and c.get("jpeg") is None for c in rep["contrasts"].values()):
        L.append("JPEG «n.d.»: quel confronto non ha un valore sulla famiglia JPEG (per esempio il miglior fisso, che si "
                 "sceglie su V, dove JPEG non compare mai). Con la regola qui sopra il suo esito non può essere positivo: "
                 "si legge la stima con il suo IC95.\n")
    L.append("## Regret per esclusione di famiglia\n")
    names = rep["policy_order"]
    L.append("| Esclusione | Oracolo q | Margine ristretto | " + " | ".join(VAR_LABEL.get(n, n) for n in names) + " |")
    L.append("|---|---|---|" + "---|" * len(names))
    for s, d in rep["settings"].items():
        row = [f"{_f(d['policies'][n]['reg'])}" if n in d["policies"] else "—" for n in names]
        L.append(f"| {s} | {_f(d['oracle_mean_q'])} | {_f(d['restricted_margin_pts'])} | " + " | ".join(row) + " |")
    L.append("")
    L.append("Valori: Reg in punti di q (più basso = meglio). Le righe jpeg e haze usano il selettore addestrato sulle quattro "
             "famiglie di sviluppo; full sceglie sull'intera libreria (solo riportato).\n")
    L.append("## Interventi\n")
    main = rep["main_variant"]
    L.append(f"Per la firma principale ({VAR_LABEL.get(main, main)}) e per E regionale: interventi, interventi che "
             f"peggiorano l'immagine di oltre {rep['help_eps_pts']} punti, interventi senza guadagno.\n")
    L.append("| Esclusione | Firma | Interventi | Peggiorano | Senza guadagno | τ | Peggiorano al 10% / 25% di copertura |")
    L.append("|---|---|---|---|---|---|---|")
    for s, d in rep["settings"].items():
        for n in dict.fromkeys([main, "E_reg"]):
            p = d["policies"].get(n)
            if not p:
                continue
            hc = p.get("harm_at_coverage", {})
            L.append(f"| {s} | {VAR_LABEL.get(n, n)} | {p['n_interventions']}/{p['n_images']} | {p['n_harmful']} | {p['n_no_gain']} | "
                     f"{_f(p.get('tau'))} | {' / '.join(_f(v) for v in hc.values())} |")
    L.append("")
    if rep.get("per_seed"):
        L.append("## Per famiglia e per seme\n")
        L.append("| Esclusione | Firma | Reg per seme |")
        L.append("|---|---|---|")
        for s, dd in rep["per_seed"].items():
            for n, vals in dd.items():
                L.append(f"| {s} | {VAR_LABEL.get(n, n)} | " + "; ".join(f"{k}: {_f(v)}" for k, v in vals.items()) + " |")
        L.append("")
    if rep.get("unseen"):
        L.append("## Classi mai annotate (le altre 12 classi di Cityscapes, solo per misurare)\n")
        L.append("| Politica | Esclusioni | mIoU viste | mIoU mai annotate | Media armonica | Δ mai annotate vs base (IC95) | Entro la tolleranza di 0,5 |")
        L.append("|---|---|---|---|---|---|---|")
        for key, u in rep["unseen"].items():
            if u is None:
                continue
            pm = u["policy_miou"]
            L.append(f"| {VAR_LABEL.get(u['policy'], u['policy'])} | {key} | {_f(pm['seen'])} | {_f(pm['unseen'])} | {_f(pm['hmean'])} | "
                     f"{_f(u['delta_unseen']['estimate'])} ({_ci(u['delta_unseen']['ci95'])}) | {'sì' if u['within_tolerance'] else 'no'} |")
        b = next((u for u in rep["unseen"].values() if u), None)
        if b:
            bm = b["base_miou"]
            L.append(f"\nBase: viste {_f(bm['seen'])}, mai annotate {_f(bm['unseen'])}, media armonica {_f(bm['hmean'])}.\n")
    if rep.get("pixel_fp"):
        L.append("## Pixel falsi positivi per classe (variazione rispetto alla base, per mille dei pixel validi)\n")
        cls = list(next(iter(rep["pixel_fp"].values())).keys())
        L.append("| Politica | " + " | ".join(cls) + " |")
        L.append("|---|" + "---|" * len(cls))
        for n, d in rep["pixel_fp"].items():
            if d:
                L.append(f"| {VAR_LABEL.get(n, n)} | " + " | ".join(f"{v:+.2f}" for v in d.values()) + " |")
        L.append("")
    if rep.get("costs"):
        c = rep["costs"]
        L.append("## Costo di calcolo\n")
        L.append(f"Prima dell'uso (firme su {c.get('n_probes', 'n.d.')} sonde): {_f(c.get('signatures_hours'))} ore GPU "
                 f"({c.get('n_forward', 'n.d.')} esecuzioni in avanti, {c.get('n_backward', 'n.d.')} calcoli di derivata). "
                 f"Durante l'uso: contesto della base {_f(c.get('context_sec_per_image'), 3)} s per immagine, selettore "
                 f"{_f(c.get('selector_ms_per_image'), 3)} ms per immagine, più una passata con l'adattatore quando interviene.\n")
    L.append("| Voce | Stato |\n|---|---|")
    L.append(f"| Valori | {'prova a secco, non un risultato' if banner else 'misurati sulla verifica'} |")
    L.append("| Soglie e regole | preregistrate il 6 dicembre 2026, non modificate |")
    return "\n".join(L) + "\n"


def write(rep: Dict, prefix: str, banner: Optional[str] = None):
    with open(prefix + ".json", "w") as f:
        json.dump({"banner": banner, **rep}, f, indent=1, default=float)
    with open(prefix + ".md", "w") as f:
        f.write(to_markdown(rep, banner))
