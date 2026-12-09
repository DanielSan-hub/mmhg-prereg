"""Pilot analysis: does alpha J predict E(alpha)? (preregistration, sections 4.5 and 5.1)

Inputs (from `run.py pilot_measure`): for 32 probes x 7 pairs x 3 regions,
  E_block[alpha] for alpha in (0.25, 0.5, 1): the adapter restricted to block b (largest ||D_b||);
  E_full: the whole adapter at alpha = 1;
  J_block = <grad m, D_b>, J_full = <grad m, D> = sum over blocks;
  central differences (m(theta + eps D_b) - m(theta - eps D_b)) / (2 eps) on 4 images, eps = 1e-2.

Preregistered rules (thresholds fixed before data, never changed here):
  1. code check: |FD - J_b| / |J_b| <= 1% wherever |J_b| >= 0.05; otherwise the code is wrong and
     nothing is concluded;
  2. at alpha = 0.25, in EVERY region: Spearman rho >= 0.9 and median relative error <= 0.25,
     otherwise J does not describe even a small correction -> J is dropped and the full
     experiment tests only the "space" hypothesis;
  3. whole adapter: if in EVERY region rho >= 0.98 and median error <= 0.05 -> J ~ E, J cannot add
     information -> the "derivative" hypothesis closes and J is dropped;
  4. otherwise (J follows the diagonal at small alpha and departs as alpha grows) -> the full
     experiment runs with J.
Relative error = |E - alpha J| / |alpha J| on the points with |alpha J| >= 0.05.

Cases the preregistration does not cover, reported and never decided here: no point with |J| >= 0.05 on the
central-difference images (the code check cannot be run), or a region where rule 2 cannot be computed
(fewer than 3 points for rho, or no point with |alpha J| >= 0.05) and no other region fails it. The decision is
then "REGOLE NON APPLICABILI" (j_status "not_evaluable"): a person sets signatures.compute_j (true or false)
before the signatures, and that choice is hashed into the verification lock with the config.
Rule 3 needs every region to pass: a region where it cannot be computed does not show J ~ E, so rule 4 applies
(the full experiment runs with J, where Delta_1 tests it directly); the report lists such regions.
"""
from __future__ import annotations

import json
from typing import Dict, List, Optional

import numpy as np

from .evaluation import spearman

REGION_LABELS = {"interior": "interno", "boundary": "bordo", "background": "sfondo verificato"}


def _panel_stats(E: np.ndarray, aJ: np.ndarray, regions: List[str], min_abs: float) -> Dict:
    """E, aJ: [P, pairs, regions] (NaN where the region is empty)."""
    out = {}
    for ri, r in enumerate(regions):
        e, j = E[:, :, ri].ravel(), aJ[:, :, ri].ravel()
        ok = np.isfinite(e) & np.isfinite(j)
        e, j = e[ok], j[ok]
        big = np.abs(j) >= min_abs
        rel = np.abs(e[big] - j[big]) / np.abs(j[big])
        out[r] = {"n_points": int(ok.sum()), "n_points_rel_err": int(big.sum()),
                  "spearman_rho": spearman(j, e) if len(e) >= 3 else float("nan"),
                  "median_rel_err": float(np.median(rel)) if len(rel) else float("nan")}
    return out


def analyse(z: Dict[str, np.ndarray], meta: Dict, rules: Dict) -> Dict:
    regions = list(meta["regions"])
    alphas = [float(a) for a in meta["alphas"]]
    min_abs = float(rules["min_abs_j"])
    Jb, Jf = z["J_block"], z["J_full"]
    panels = {}
    for ai, a in enumerate(alphas):
        panels[f"block_alpha_{a:g}"] = {"alpha": a, "scope": "block",
                                        "per_region": _panel_stats(z["E_block"][ai], a * Jb, regions, min_abs)}
    panels["full_alpha_1"] = {"alpha": 1.0, "scope": "full", "per_region": _panel_stats(z["E_full"], Jf, regions, min_abs)}

    # 1. code check on the central differences
    fd, jfd = z["fd"].ravel(), z["J_fd"].ravel()
    ok = np.isfinite(fd) & np.isfinite(jfd) & (np.abs(jfd) >= min_abs)
    rel = np.abs(fd[ok] - jfd[ok]) / np.abs(jfd[ok])
    code = {"n_points": int(ok.sum()), "max_rel_err": float(rel.max()) if len(rel) else float("nan"),
            "median_rel_err": float(np.median(rel)) if len(rel) else float("nan"),
            "tolerance": float(rules["code_check_rel_tol"]),
            "max_abs_j": float(np.nanmax(np.abs(jfd))) if np.isfinite(jfd).any() else float("nan")}
    # True = passed, False = failed, None = cannot be run (no point with |J| >= min_abs)
    code["passed"] = (bool(code["max_rel_err"] <= code["tolerance"]) if len(rel) else None)

    def rule_state(st, rule):
        """'ok', 'fail' or 'n/a' for one region and one rule."""
        rho, err = st["spearman_rho"], st["median_rel_err"]
        if (np.isfinite(rho) and rho < rule["rho_min"]) or (np.isfinite(err) and err > rule["rel_err_max"]):
            return "fail"
        if not (np.isfinite(rho) and np.isfinite(err)):
            return "n/a"
        return "ok"

    loc = panels[f"block_alpha_{float(rules['local']['alpha']):g}"]["per_region"]
    local_state = {r: rule_state(loc[r], rules["local"]) for r in regions}
    full = panels["full_alpha_1"]["per_region"]
    same_state = {r: rule_state(full[r], rules["same"]) for r in regions}
    local_ok = all(v == "ok" for v in local_state.values())
    local_fail = any(v == "fail" for v in local_state.values())
    same = all(v == "ok" for v in same_state.values())
    if code["passed"] is False:
        decision, j_status = "ERRORE NEL CODICE", "code_error"
        reading = ("La derivata e la differenza finita non coincidono entro l'1%: c'è un errore nel codice. "
                   "Si corregge e non si trae alcuna conclusione.")
    elif code["passed"] is None:
        decision, j_status = "REGOLE NON APPLICABILI", "not_evaluable"
        reading = ("Il controllo del codice non si può fare: sulle immagini delle differenze centrali nessun punto ha "
                   f"|J| ≥ {min_abs:g} (il più grande è {code['max_abs_j']:.2g}). "
                   "La preregistrazione non prevede questo caso, quindi non si decide in automatico: "
                   "va scelto se calcolare J (signatures.compute_j: true o false nel config) prima delle firme.")
    elif local_fail:
        decision, j_status = "SI TOGLIE J", "drop_local"
        reading = ("Già ad α = 0,25 i punti si allontanano dalla diagonale in almeno una regione: J non descrive "
                   "nemmeno una correzione piccola. L'esperimento completo mette alla prova solo l'ipotesi «spazio».")
    elif not local_ok:
        na = [REGION_LABELS.get(r, r) for r, v in local_state.items() if v == "n/a"]
        decision, j_status = "REGOLE NON APPLICABILI", "not_evaluable"
        reading = (f"Ad α = {float(rules['local']['alpha']):g} la regola 2 non si può calcolare in: {', '.join(na)} "
                   f"(meno di 3 punti, oppure nessun punto con |αJ| ≥ {min_abs:g}); nelle altre regioni è rispettata. "
                   "La preregistrazione non prevede questo caso, quindi non si decide in automatico: va scelto se calcolare "
                   "J (signatures.compute_j: true o false nel config) prima delle firme.")
    elif same:
        decision, j_status = "SI TOGLIE J", "drop_same"
        reading = ("Con l'adattatore completo i punti restano sulla diagonale in ogni regione: J ed E dicono la "
                   "stessa cosa e J non può aggiungere informazione. L'ipotesi «derivata» si chiude.")
    else:
        decision, j_status = "SI ESEGUE L'ESPERIMENTO COMPLETO CON J", "keep"
        reading = ("J segue la diagonale ad α piccolo e se ne stacca con l'adattatore completo: J ed E portano "
                   "informazioni diverse.")
    return {"panels": panels, "code_check": code, "local_ok": bool(local_ok), "same_ok": bool(same),
            "local_state": local_state, "same_state": same_state,
            "decision": decision, "j_status": j_status, "reading": reading, "rules": rules,
            "regions": regions, "alphas": alphas, "meta": meta}


def figure(z: Dict[str, np.ndarray], res: Dict, path: str, banner: Optional[str] = None):
    """Four panels (block at each alpha, whole adapter): x = alpha J, y = E(alpha), colour = region."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    regions = res["regions"]
    colours = {"interior": "#2a9d4b", "boundary": "#d4a017", "background": "#c0392b"}
    panels = [(f"Blocco, α = {a:g}", z["E_block"][i], a * z["J_block"], f"block_alpha_{a:g}") for i, a in enumerate(res["alphas"])]
    panels.append(("Adattatore completo, α = 1", z["E_full"], z["J_full"], "full_alpha_1"))
    fig, axes = plt.subplots(1, len(panels), figsize=(4.2 * len(panels), 4.4))
    for ax, (title, E, aJ, key) in zip(np.atleast_1d(axes), panels):
        allv = []
        for ri, r in enumerate(regions):
            x, y = aJ[:, :, ri].ravel(), E[:, :, ri].ravel()
            ok = np.isfinite(x) & np.isfinite(y)
            st = res["panels"][key]["per_region"][r]
            ax.scatter(x[ok], y[ok], s=10, alpha=0.6, color=colours.get(r, None),
                       label=f"{REGION_LABELS.get(r, r)}: ρ {st['spearman_rho']:.2f}, err {st['median_rel_err']:.2f}")
            allv += [x[ok], y[ok]]
        v = np.concatenate(allv) if allv else np.array([0.0, 1.0])
        lo, hi = (float(np.nanmin(v)), float(np.nanmax(v))) if v.size else (0.0, 1.0)
        pad = 0.05 * (hi - lo + 1e-9)
        ax.plot([lo - pad, hi + pad], [lo - pad, hi + pad], color="#555555", lw=1, ls="--")
        ax.set_title(title, fontsize=11)
        ax.set_xlabel("previsione αJ (logit)")
        ax.set_ylabel("effetto misurato E(α) (logit)")
        ax.legend(fontsize=7, loc="upper left")
    sup = "Pilot: J prevede E?"
    if banner:
        sup = f"{banner}\n{sup}"
    fig.suptitle(sup, fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def to_markdown(res: Dict, banner: Optional[str] = None, figure_name: str = "figure_scatter.png") -> str:
    L = []
    if banner:
        L.append(f"> **{banner}**\n")
    m = res["meta"]
    L.append("# Pilot: J prevede E?\n")
    L.append(f"**Esito (regole preregistrate): {res['decision']}**\n")
    L.append(res["reading"] + "\n")
    L.append(f"Adattatore `{m['adapter']}`, blocco {m['block']} (quello con ‖D_b‖ massimo, scelto prima di guardare le "
             f"risposte il {m['block_chosen_at']}). Sonde: {m['n_probes']}; coppie (c, k): {len(m['pairs'])}; "
             f"esecuzioni in avanti: {m['n_forward']}; calcoli di derivata: {m['n_backward']}. "
             f"Aritmetica: {m['arithmetic']}. Lettura: "
             f"{'1 − p calcolato dalle finestre (dal 9 dicembre 2026)' if m.get('readout') else '1 − p per sottrazione'}.\n")
    L.append(f"![dispersione]({figure_name})\n")
    L.append("## Correlazione ed errore per regione\n")
    L.append("| Pannello | Regione | Punti | ρ di Spearman | Errore relativo mediano (punti con \\|αJ\\| ≥ 0,05) |")
    L.append("|---|---|---|---|---|")
    for key, p in res["panels"].items():
        name = f"blocco, α = {p['alpha']:g}" if p["scope"] == "block" else "adattatore completo, α = 1"
        for r in res["regions"]:
            s = p["per_region"][r]
            L.append(f"| {name} | {REGION_LABELS.get(r, r)} | {s['n_points']} | {s['spearman_rho']:.3f} | "
                     f"{s['median_rel_err']:.3f} ({s['n_points_rel_err']}) |")
    L.append("")
    c = res["code_check"]
    L.append("## Controllo del codice (differenze centrali, ε = 1e-2)\n")
    verdict = {True: "SUPERATO", False: "NON SUPERATO", None: "NON ESEGUIBILE (nessun punto sopra la soglia)"}[c["passed"]]
    L.append(f"Punti con |J| ≥ 0,05: {c['n_points']}. Errore relativo massimo {c['max_rel_err']:.4f}, mediano "
             f"{c['median_rel_err']:.4f}; tolleranza {c['tolerance']:.2f}. **{verdict}**.\n")
    r = res["rules"]
    L.append("## Regole applicate (fissate prima dei dati)\n")
    L.append(f"1. Codice: differenze centrali e J concordano entro {r['code_check_rel_tol']:.0%} dove |J| ≥ {r['min_abs_j']}.")
    st_it = {"ok": "rispettata", "fail": "non rispettata", "n/a": "non calcolabile"}
    loc_s = "; ".join(f"{REGION_LABELS.get(k, k)} {st_it[v]}" for k, v in res["local_state"].items())
    same_s = "; ".join(f"{REGION_LABELS.get(k, k)} {st_it[v]}" for k, v in res["same_state"].items())
    L.append(f"2. Ad α = {r['local']['alpha']}, in ogni regione: ρ ≥ {r['local']['rho_min']} ed errore mediano ≤ "
             f"{r['local']['rel_err_max']}; altrimenti si toglie J. Per regione: {loc_s}.")
    L.append(f"3. Adattatore completo, in ogni regione: ρ ≥ {r['same']['rho_min']} ed errore ≤ {r['same']['rel_err_max']} "
             f"significa J ≈ E e si toglie J. Per regione: {same_s}. Esito: {'sì, J ≈ E' if res['same_ok'] else 'no'}.")
    L.append("4. Altrimenti si esegue l'esperimento completo con J.\n")
    L.append("| Voce | Stato |\n|---|---|")
    L.append(f"| Valori in questa pagina | {'prova a secco, non un risultato' if banner else 'misurati'} |")
    L.append("| Soglie | preregistrate il 6 dicembre 2026, non modificate |")
    return "\n".join(L) + "\n"


def write(res: Dict, prefix: str, banner: Optional[str] = None):
    with open(prefix + ".json", "w") as f:
        json.dump({"banner": banner, **res}, f, indent=1, default=float)
    with open(prefix + ".md", "w") as f:
        f.write(to_markdown(res, banner))
