"""E1 — is there room to choose? (plan §7)

Inputs: a utility table with every library candidate (incl. '0' = no-op) on R and V.
  * the decision uses the STRONGEST fixed candidate in hindsight on V (incl. '0'),
    as baseline B1 in the plan (§6): the margin cannot be inflated by a poor
    selection on R. The candidate selected on R is reported as well;
  * the label-informed selector argmax_j q_j is the exact ceiling *for mean q*
    within the library. Global mIoU of that policy is reported too, but it is
    NOT an upper bound of global mIoU (different aggregation);
  * margin = mean_V q(oracle) - mean_V q(best fixed), in points (x100);
  * concentration: share of the total margin coming from the top 10% images;
  * decision rule (preregistered in the plan): margin >= 2 and not concentrated
    -> CONTINUE; margin < 1 -> STOP; otherwise -> REVISE (one motivated library
    revision, then new source validation).
Optional 'baseline' rows (e.g. the joint LoRA trained on all transformations)
are reported next to the best fixed candidate but never enter the oracle.

Controls added on top of the plan (they never change the numbers above):
  * split-half noise control. The oracle takes the maximum of k per-image
    values, so any per-image variation that is not a stable preference of the
    image inflates the margin (with k = 5 independent values of standard
    deviation s the expected maximum alone is 1.16 s). Each image is split in
    two parts with the same number of valid pixels; the candidate is chosen on
    one part and scored on the other. With noise independent between the parts
    the transferred margin has expectation <= 0; the margin due to stable
    image-level preferences lies between the transferred and the in-part one.
    With `noise_gate=True` CONTINUE also requires the transferred margin to be
    above zero (CI95); the plan's rule is always reported next to it;
  * condition-level selector (variants with a known per-image condition, i.e.
    `shift:mixed`): how much of the margin is explained by knowing which
    transformation family was applied, the trivial domain-level routing;
  * per-class IoU of every candidate on V;
  * extras (`analyse_extras`): a seed replica of one library member as the
    reference for seed noise, and the fusion / interpolation baselines (B2).
"""
from __future__ import annotations

import json
from itertools import combinations
from typing import Dict, List, Optional, Sequence

import numpy as np

from .evaluation import (group_bootstrap_mean, iou_from_conf, paired_group_bootstrap, pearson, q_matrix,
                         spearman)
from .utility import UtilityTable

PTS = 100.0


def _policy_miou(CM: np.ndarray, choice: np.ndarray) -> float:
    cm = CM[np.arange(len(choice)), choice].sum(0)
    return float(np.nanmean(iou_from_conf(cm)))


def _lib_margin(Q: np.ndarray) -> float:
    """Oracle minus best fixed candidate in hindsight, in points."""
    return float((Q.max(1).mean() - Q.mean(0).max()) * PTS)


def _summary(xs: Sequence[float]) -> Dict[str, float]:
    xs = np.asarray([x for x in xs if np.isfinite(x)], float)
    if len(xs) == 0:
        return {"n": 0, "min": float("nan"), "median": float("nan"), "max": float("nan")}
    return {"n": int(len(xs)), "min": float(xs.min()), "median": float(np.median(xs)), "max": float(xs.max())}


# --------------------------------------------------------------------------- controls
def split_half(table: UtilityTable, variant: str, n_boot: int = 2000, seed: int = 0) -> Dict:
    """Choose the candidate on one part of each V image, score it on the other part."""
    CML = table.matrix_left("V", variant)
    if CML is None:
        return {"available": False, "reason": "utility table collected without the per-part confusion matrices"}
    imgs, groups, cands, _, CM = table.matrix("V", variant)
    QL, QR = q_matrix(CML), q_matrix(CM - CML)
    ok = np.isfinite(QL).all(1) & np.isfinite(QR).all(1)
    n = int(ok.sum())
    if n < 2:
        return {"available": False, "reason": "fewer than two images with valid pixels in both parts"}
    QL, QR, g = QL[ok], QR[ok], np.asarray(groups)[ok]
    r = np.arange(n)
    jL, jR = QL.argmax(1), QR.argmax(1)
    bL, bR = int(QL.mean(0).argmax()), int(QR.mean(0).argmax())       # best fixed in hindsight on each part
    within = 0.5 * ((QL[r, jL] - QL[:, bL]) + (QR[r, jR] - QR[:, bR])) * PTS
    transfer = 0.5 * ((QR[r, jL] - QR[:, bR]) + (QL[r, jR] - QL[:, bL])) * PTS
    ci = group_bootstrap_mean(transfer, g, n_boot=n_boot, seed=seed)
    pL = np.bincount(jL, minlength=len(cands)) / n
    pR = np.bincount(jR, minlength=len(cands)) / n
    agree, chance = float((jL == jR).mean()), float((pL * pR).sum())
    w, t = float(within.mean()), float(transfer.mean())
    return {"available": True, "n_images": n, "n_skipped": int(len(ok) - n),
            "best_fixed_left": cands[bL], "best_fixed_right": cands[bR],
            "within_part_margin_pts": w, "transfer_margin_pts": t,
            "transfer_ci95": {"lo": ci["lo"], "hi": ci["hi"], "n_groups": ci["n_groups"]},
            "choice_agreement": agree, "choice_agreement_by_chance": chance,
            "choice_kappa": (agree - chance) / (1 - chance) if chance < 1 else float("nan")}


def condition_level(Q_r: np.ndarray, cond_r: Sequence[str], Q: np.ndarray, cond_v: Sequence[str],
                    groups: Sequence[str], cands: Sequence[str], fallback_idx: int, best_fixed_idx: int,
                    margin: float, n_boot: int = 2000, seed: int = 0) -> Dict:
    """Selector that knows the condition of each image (e.g. the applied transformation family)
    and uses, for each condition, the candidate that was best on R."""
    cond_r, cond_v = np.asarray(cond_r), np.asarray(cond_v)
    names = sorted(set(cond_v.tolist()))
    choice_r = np.empty(len(cond_v), int); choice_v = np.empty(len(cond_v), int)
    per = {}
    for f in names:
        mr, mv = cond_r == f, cond_v == f
        jr = int(Q_r[mr].mean(0).argmax()) if mr.any() else fallback_idx
        jv = int(Q[mv].mean(0).argmax())
        choice_r[mv], choice_v[mv] = jr, jv
        per[f] = {"n_R": int(mr.sum()), "n_V": int(mv.sum()), "chosen_on_R": cands[jr], "best_on_V": cands[jv],
                  "mean_q_V_chosen_on_R": float(Q[mv, jr].mean() * PTS),
                  "mean_q_V_best_fixed": float(Q[mv, best_fixed_idx].mean() * PTS),
                  "oracle_margin_within_condition_pts": float((Q[mv].max(1).mean() - Q[mv].mean(0).max()) * PTS)}
    r = np.arange(len(cond_v))
    q_fixed, q_cr, q_cv = Q[:, best_fixed_idx], Q[r, choice_r], Q[r, choice_v]
    ci = paired_group_bootstrap(q_cr * PTS, q_fixed * PTS, groups, n_boot=n_boot, seed=seed)
    m_r, m_v = float((q_cr - q_fixed).mean() * PTS), float((q_cv - q_fixed).mean() * PTS)
    return {"conditions": per, "margin_pts": m_r, "margin_ci95": {"lo": ci["lo"], "hi": ci["hi"]},
            "margin_hindsight_pts": m_v,
            "share_of_oracle_margin": m_r / margin if margin > 0 else float("nan"),
            "share_of_oracle_margin_hindsight": m_v / margin if margin > 0 else float("nan"),
            "oracle_margin_beyond_condition_pts": float(margin - m_v)}


def per_class(pooled: Dict[str, np.ndarray], class_names: Optional[Sequence[str]]) -> Dict:
    """IoU per class from pooled confusion matrices {candidate: [C, C]}, and difference from '0'."""
    C = next(iter(pooled.values())).shape[0]
    names = list(class_names) if class_names is not None and len(class_names) == C else [f"classe {i}" for i in range(C)]
    iou = {c: (iou_from_conf(cm) * PTS).tolist() for c, cm in pooled.items()}
    base = np.array(iou["0"]) if "0" in iou else None
    delta = {c: (np.array(v) - base).tolist() for c, v in iou.items()} if base is not None else {}
    cm0 = pooled.get("0", next(iter(pooled.values())))
    share = (cm0.sum(1) / max(1, cm0.sum())).tolist()
    return {"classes": names, "gt_pixel_share": share, "iou": iou, "delta_vs_noop": delta}


# --------------------------------------------------------------------------- main analysis
def analyse(table: UtilityTable, variant: str = "clean", help_eps: float = 0.5,
            concentration_top: float = 0.10, concentration_max_share: float = 0.5,
            go: float = 2.0, stop: float = 1.0, n_boot: int = 2000, seed: int = 0,
            class_names: Optional[Sequence[str]] = None, conditions: Optional[Dict[str, str]] = None,
            noise_gate: bool = False) -> Dict:
    out: Dict = {"variant": variant, "thresholds": {"go_pts": go, "stop_pts": stop, "help_eps_pts": help_eps,
                 "concentration_top": concentration_top, "concentration_max_share": concentration_max_share}}
    imgs_r, _, cands_r, Q_r, _ = table.matrix("R", variant)
    imgs, groups, cands, Q, CM = table.matrix("V", variant)
    assert cands == cands_r, "R and V must contain the same candidates"
    assert cands[0] == "0", "candidate '0' (no-op) must be present"

    mean_r = Q_r.mean(0)
    r_sel_idx = int(np.argmax(mean_r))
    best_fixed_idx = int(np.argmax(Q.mean(0)))           # hindsight on V (conservative)
    oracle_choice = np.argmax(Q, axis=1)
    q_oracle = Q[np.arange(len(imgs)), oracle_choice]
    q_fixed = Q[:, best_fixed_idx]
    gain = (q_oracle - q_fixed) * PTS
    margin = float(gain.mean())

    k = max(1, int(round(concentration_top * len(imgs))))
    top_share = float(np.sort(gain)[::-1][:k].sum() / gain.sum()) if gain.sum() > 0 else float("nan")
    concentrated = bool(np.isfinite(top_share) and top_share > concentration_max_share)

    per_cand = {}
    for j, c in enumerate(cands):
        d = (Q[:, j] - Q[:, 0]) * PTS
        per_cand[c] = {"mean_q_R": float(mean_r[j] * PTS), "mean_q_V": float(Q[:, j].mean() * PTS),
                       "miou_V": _policy_miou(CM, np.full(len(imgs), j)) * PTS,
                       "helps_vs_noop": int((d > help_eps).sum()), "hurts_vs_noop": int((d < -help_eps).sum()),
                       "oracle_picks": int((oracle_choice == j).sum())}

    ci = paired_group_bootstrap(q_oracle * PTS, q_fixed * PTS, groups, n_boot=n_boot, seed=seed)

    if margin >= go and not concentrated:
        decision = "CONTINUE"
    elif margin < stop:
        decision = "STOP"
    else:
        decision = "REVISE"

    sh = split_half(table, variant, n_boot=n_boot, seed=seed)
    passed = bool(sh["available"] and sh["transfer_ci95"]["lo"] > 0)
    gated = decision if (decision != "CONTINUE" or passed) else "REVISE"

    out.update({
        "n_images_V": len(imgs), "groups_V": sorted(set(groups)), "candidates": cands,
        "best_fixed_on_V": cands[best_fixed_idx], "selected_on_R": cands[r_sel_idx],
        "mean_q_V": {"best_fixed": float(q_fixed.mean() * PTS), "selected_on_R": float(Q[:, r_sel_idx].mean() * PTS),
                     "oracle": float(q_oracle.mean() * PTS)},
        "margin_vs_selected_on_R_pts": float((q_oracle - Q[:, r_sel_idx]).mean() * PTS),
        "miou_V": {"best_fixed": _policy_miou(CM, np.full(len(imgs), best_fixed_idx)) * PTS,
                   "oracle_policy_not_an_upper_bound": _policy_miou(CM, oracle_choice) * PTS},
        "margin_pts": margin, "margin_ci95_group_bootstrap": ci,
        "top_share": top_share, "concentrated": concentrated,
        "per_candidate": per_cand,
        "decision": gated if noise_gate else decision,
        "decision_rule": "plan + noise control" if noise_gate else "plan",
        "decision_plan_rule": decision, "decision_with_noise_control": gated,
        "split_half": sh, "noise_control_passed": passed if sh["available"] else None,
        "run_ids": sorted({r["run_id"] for r in table.rows}),
    })

    pooled = {c: CM[:, j].sum(0) for j, c in enumerate(cands)}

    # baselines (not part of the oracle library)
    out["baselines_V"] = {}
    try:
        imgs_b, _, bnames, Qb, CMb = table.matrix("V", variant, roles=("baseline",))
        if bnames:
            assert imgs_b == imgs, "baseline rows must cover the same V images as the library"
            for j, b in enumerate(bnames):
                d = paired_group_bootstrap(Qb[:, j] * PTS, q_fixed * PTS, groups, n_boot=n_boot, seed=seed)
                out["baselines_V"][b] = {"mean_q": float(Qb[:, j].mean() * PTS),
                                         "miou": _policy_miou(CMb, np.full(len(Qb), j)) * PTS,
                                         "delta_vs_best_fixed_pts": d["delta"],
                                         "delta_ci95": {"lo": d["lo"], "hi": d["hi"]}}
                pooled[b] = CMb[:, j].sum(0)
    except ValueError:
        pass

    out["per_class"] = per_class(pooled, class_names)

    if conditions is not None:
        cv = [conditions.get(i) for i in imgs]
        cr = [conditions.get(i) for i in imgs_r]
        if all(c is not None for c in cv + cr) and len(set(cv)) > 1:
            out["condition_level"] = condition_level(Q_r, cr, Q, cv, groups, cands, r_sel_idx, best_fixed_idx,
                                                     margin, n_boot=n_boot, seed=seed)
    return out


# --------------------------------------------------------------------------- extras (seed replica, mixtures)
def analyse_extras(table: UtilityTable, extra: UtilityTable, variant: str, families: Dict[str, str],
                   n_boot: int = 2000, seed: int = 0, class_names: Optional[Sequence[str]] = None) -> Dict:
    """Seed replicas and mixtures collected after E1 (never part of the oracle library).

    families: {candidate id: transformation family} for library members and replicas.
    """
    imgs, groups, cands, Q, CM = table.matrix("V", variant)
    out: Dict = {"variant": variant, "run_ids": sorted({r["run_id"] for r in extra.rows})}
    lib = [j for j, c in enumerate(cands) if c != "0"]
    base_margin = _lib_margin(Q)
    best_fixed_idx = int(np.argmax(Q.mean(0)))
    q_fixed = Q[:, best_fixed_idx]
    g0 = {c: Q[:, j] - Q[:, 0] for j, c in enumerate(cands)}
    pooled = {"0": CM[:, 0].sum(0)}

    # ---- replicas: same family as a library member, different seed
    imgs_x, _, reps, Qx, CMx = extra.matrix("V", variant, roles=("replica",))
    if reps:
        assert imgs_x == imgs, "replica rows must cover the same V images as the library"
        cross = [(a, b) for a, b in combinations(lib, 2) if families.get(cands[a]) != families.get(cands[b])]
        cross_margin = {f"{cands[a]}|{cands[b]}": _lib_margin(Q[:, [a, b]]) for a, b in cross}
        cross_pear = {f"{cands[a]}|{cands[b]}": pearson(g0[cands[a]], g0[cands[b]]) for a, b in cross}
        cross_spear = {f"{cands[a]}|{cands[b]}": spearman(g0[cands[a]], g0[cands[b]]) for a, b in cross}
        out["replicas"] = {}
        for jx, rname in enumerate(reps):
            twins = [j for j in lib if families.get(cands[j]) == families.get(rname)]
            if not twins:
                out["replicas"][rname] = {"error": f"no library member of family {families.get(rname)!r}"}
                continue
            t = twins[0]
            qx = Qx[:, jx]
            gx = qx - Q[:, 0]
            Q_plus = np.concatenate([Q, qx[:, None]], 1)
            Q_swap = Q.copy(); Q_swap[:, t] = qx
            pick, pick_swap = Q.argmax(1), Q_swap.argmax(1)
            on_twin = pick == t
            out["replicas"][rname] = {
                "family": families.get(rname), "twin": cands[t],
                "mean_q_V": float(qx.mean() * PTS), "twin_mean_q_V": float(Q[:, t].mean() * PTS),
                "pair_margin_same_family_pts": _lib_margin(np.stack([Q[:, t], qx], 1)),
                "pair_margin_cross_family_pts": _summary(list(cross_margin.values())),
                "gain_pearson_same_family": pearson(g0[cands[t]], gx),
                "gain_pearson_cross_family": _summary(list(cross_pear.values())),
                "gain_spearman_same_family": spearman(g0[cands[t]], gx),
                "gain_spearman_cross_family": _summary(list(cross_spear.values())),
                "library_margin_pts": base_margin,
                "library_margin_with_replica_added_pts": _lib_margin(Q_plus),
                "margin_inflation_by_redundant_candidate_pts": _lib_margin(Q_plus) - base_margin,
                "library_margin_with_twin_swapped_pts": _lib_margin(Q_swap),
                "oracle_picks_twin": int(on_twin.sum()),
                "replica_picked_where_twin_was": float((pick_swap[on_twin] == t).mean()) if on_twin.any() else float("nan"),
                "replica_pick_rate_overall": float((pick_swap == t).mean()),
            }
            pooled[rname] = CMx[:, jx].sum(0)
        out["cross_family_pairs"] = {"pair_margin_pts": cross_margin, "gain_pearson": cross_pear,
                                     "gain_spearman": cross_spear}

    # ---- mixtures: uniform fusion / interpolation (B2 of the plan)
    imgs_m, _, mixes, Qm, CMm = extra.matrix("V", variant, roles=("mixture",))
    if mixes:
        assert imgs_m == imgs, "mixture rows must cover the same V images as the library"
        out["mixtures"] = {}
        for jm, mname in enumerate(mixes):
            d = paired_group_bootstrap(Qm[:, jm] * PTS, q_fixed * PTS, groups, n_boot=n_boot, seed=seed)
            d0 = paired_group_bootstrap(Qm[:, jm] * PTS, Q[:, 0] * PTS, groups, n_boot=n_boot, seed=seed)
            out["mixtures"][mname] = {"mean_q_V": float(Qm[:, jm].mean() * PTS),
                                      "miou_V": _policy_miou(CMm, np.full(len(Qm), jm)) * PTS,
                                      "delta_vs_best_fixed_pts": d["delta"], "delta_vs_best_fixed_ci95": {"lo": d["lo"], "hi": d["hi"]},
                                      "delta_vs_noop_pts": d0["delta"], "delta_vs_noop_ci95": {"lo": d0["lo"], "hi": d0["hi"]}}
            pooled[mname] = CMm[:, jm].sum(0)
        out["best_fixed_on_V"] = cands[best_fixed_idx]
        out["best_fixed_mean_q_V"] = float(q_fixed.mean() * PTS)
        out["noop_mean_q_V"] = float(Q[:, 0].mean() * PTS)
    if len(pooled) > 1:
        out["per_class"] = per_class(pooled, class_names)
    return out


# --------------------------------------------------------------------------- report
def _f(x, nd=2):
    return "n.d." if x is None or not np.isfinite(x) else f"{x:.{nd}f}"


def _class_table(pc: Dict, L: List[str], title: str):
    names = pc["classes"]
    L.append(title + "\n")
    L.append("| Candidato | " + " | ".join(names) + " |")
    L.append("|---|" + "---|" * len(names))
    for c, v in pc["iou"].items():
        if c == "0" or not pc["delta_vs_noop"]:
            L.append(f"| {c} | " + " | ".join(_f(x, 1) for x in v) + " |")
        else:
            d = pc["delta_vs_noop"][c]
            L.append(f"| {c} | " + " | ".join(f"{_f(x, 1)} ({'+' if np.isfinite(y) and y >= 0 else ''}{_f(y, 1)})"
                                                for x, y in zip(v, d)) + " |")
    L.append("")


def to_markdown(res: Dict, synthetic: bool, banner: Optional[str] = None) -> str:
    L = []
    if banner:
        L.append(f"> **{banner}**\n")
    if synthetic:
        L.append("> **DATI SINTETICI — smoke test del codice. Nessun valore qui è un risultato scientifico.**\n")
    L.append(f"# Report E1 — variante `{res['variant']}`\n")
    sh = res.get("split_half") or {"available": False}
    if res.get("decision_rule", "plan") == "plan":
        L.append(f"**Decisione (regola preregistrata): {res['decision']}**  ")
        if sh.get("available") and res.get("decision_with_noise_control") != res["decision"]:
            L.append(f"Con il controllo del rumore come condizione aggiuntiva (proposta, non nel piano): "
                     f"**{res['decision_with_noise_control']}**  ")
    else:
        L.append(f"**Decisione (regola del piano + controllo del rumore, `e1.noise_gate: true`): {res['decision']}**  ")
        L.append(f"Con la sola regola del piano: {res['decision_plan_rule']}  ")
    L.append(f"Margine oracolo − migliore fisso su V: **{res['margin_pts']:.2f} pt** "
             f"(IC95 bootstrap per gruppo {res['margin_ci95_group_bootstrap']['lo']:.2f} … {res['margin_ci95_group_bootstrap']['hi']:.2f}, "
             f"{res['margin_ci95_group_bootstrap']['n_groups']} gruppi). "
             f"Quota del margine nel top 10% delle immagini: {res['top_share']:.2f} → concentrato: {res['concentrated']}.\n")
    L.append(f"Migliore candidato fisso su V (B1, usato per la decisione): `{res['best_fixed_on_V']}`. "
             f"Candidato scelto su R: `{res['selected_on_R']}` (margine rispetto a questo: {res['margin_vs_selected_on_R_pts']:.2f} pt). "
             f"Immagini V: {res['n_images_V']}.\n")
    if res['margin_ci95_group_bootstrap']['n_groups'] < 10:
        L.append(f"> Attenzione: solo {res['margin_ci95_group_bootstrap']['n_groups']} gruppi nel bootstrap, intervallo poco informativo.\n")
    L.append("| Candidato | q medio R | q medio V | mIoU V | aiuta vs 0 | danneggia vs 0 | scelto dall'oracolo |")
    L.append("|---|---|---|---|---|---|---|")
    for c, d in res["per_candidate"].items():
        L.append(f"| {c} | {d['mean_q_R']:.2f} | {d['mean_q_V']:.2f} | {d['miou_V']:.2f} | {d['helps_vs_noop']} | {d['hurts_vs_noop']} | {d['oracle_picks']} |")
    L.append("")
    L.append(f"mIoU V: migliore fisso {res['miou_V']['best_fixed']:.2f}; policy oracolo {res['miou_V']['oracle_policy_not_an_upper_bound']:.2f} "
             "(l'oracolo è un tetto esatto solo per q medio, non per la mIoU globale).\n")
    if res.get("baselines_V"):
        L.append("Baseline fuori libreria (non entrano nell'oracolo):\n")
        for b, d in res["baselines_V"].items():
            extra = ""
            if "delta_vs_best_fixed_pts" in d:
                extra = (f"; differenza di q dal migliore fisso {d['delta_vs_best_fixed_pts']:+.2f} pt "
                         f"(IC95 {d['delta_ci95']['lo']:.2f} … {d['delta_ci95']['hi']:.2f})")
            L.append(f"- `{b}`: q medio V {d['mean_q']:.2f}, mIoU V {d['miou']:.2f}{extra}")
        L.append("")

    # ---- noise control
    L.append("## Controllo del rumore (scelta su una metà dell'immagine, valutazione sull'altra)\n")
    if not sh.get("available"):
        L.append("Non disponibile: le utility sono state raccolte senza le matrici di confusione per metà immagine "
                 "(serve rieseguire `collect_utilities --force` con questa versione del codice).\n")
    else:
        L.append("L'oracolo prende il massimo fra i candidati su ogni immagine: se le differenze fra candidati sulla singola "
                 "immagine sono in parte casuali, il margine cresce anche senza una preferenza reale. Qui ogni immagine è "
                 "divisa in due parti con lo stesso numero di pixel validi; il candidato si sceglie su una parte e si valuta "
                 "sull'altra, contro il migliore fisso col senno di poi sulla parte valutata.\n")
        L.append("| Grandezza | Valore |\n|---|---|")
        L.append(f"| Margine dentro la stessa parte (scelta e valutazione coincidono) | {sh['within_part_margin_pts']:.2f} pt |")
        L.append(f"| Margine trasferito all'altra parte | **{sh['transfer_margin_pts']:.2f} pt** "
                 f"(IC95 {sh['transfer_ci95']['lo']:.2f} … {sh['transfer_ci95']['hi']:.2f}) |")
        L.append(f"| Le due parti scelgono lo stesso candidato | {sh['choice_agreement']:.2f} "
                 f"(atteso per caso {sh['choice_agreement_by_chance']:.2f}, kappa {_f(sh['choice_kappa'])}) |")
        L.append(f"| Immagini usate | {sh['n_images']} (escluse {sh['n_skipped']}) |")
        L.append("")
        verdict = "SUPERATO" if res.get("noise_control_passed") else "NON SUPERATO"
        L.append(f"**Controllo del rumore: {verdict}** (criterio: IC95 del margine trasferito tutto sopra zero). "
                 "Con rumore indipendente fra le due parti il margine trasferito vale in media zero o meno. Il valore "
                 "trasferito è un limite inferiore prudente: scegliere guardando solo mezza immagine è una scelta rumorosa, "
                 "quindi la parte di margine dovuta a preferenze stabili dell'immagine sta fra il valore trasferito e quello "
                 "dentro la stessa parte, e il rapporto fra i due non è la quota di margine reale. Un segnale reale ma debole "
                 "può non superare il controllo. I valori sono su mezza immagine, quindi non sulla stessa scala del margine "
                 "sull'immagine intera. Il controllo non vede il rumore comune alle due parti (per esempio quello legato al "
                 "seme di addestramento): per quello serve la replica con seme diverso.\n")

    # ---- condition-level selector
    cl = res.get("condition_level")
    if cl:
        L.append("## Quanto del margine si ottiene conoscendo solo la trasformazione applicata\n")
        L.append("In questa variante ogni immagine ha ricevuto una famiglia di trasformazioni nota. Un selettore banale che "
                 "conosce la famiglia e usa, per ciascuna, il candidato migliore su R misura la parte di margine che non "
                 "richiede alcuna scelta per immagine (routing per dominio, come in SemLA).\n")
        L.append("| Famiglia applicata | Immagini R | Immagini V | Scelto su R | Migliore su V | q medio V del candidato scelto su R | q medio V del migliore fisso | Margine oracolo dentro la famiglia |")
        L.append("|---|---|---|---|---|---|---|---|")
        for f, d in cl["conditions"].items():
            L.append(f"| {f} | {d['n_R']} | {d['n_V']} | {d['chosen_on_R']} | {d['best_on_V']} | {d['mean_q_V_chosen_on_R']:.2f} | "
                     f"{d['mean_q_V_best_fixed']:.2f} | {d['oracle_margin_within_condition_pts']:.2f} pt |")
        L.append("")
        L.append(f"Margine del selettore per famiglia: **{cl['margin_pts']:.2f} pt** (IC95 {cl['margin_ci95']['lo']:.2f} … "
                 f"{cl['margin_ci95']['hi']:.2f}), pari a {_f(cl['share_of_oracle_margin'])} del margine oracolo; con la scelta "
                 f"per famiglia fatta col senno di poi su V: {cl['margin_hindsight_pts']:.2f} pt. Margine oracolo che resta "
                 f"oltre la famiglia: {cl['oracle_margin_beyond_condition_pts']:.2f} pt (è la sola parte che richiede una "
                 "scelta per immagine, e include il rumore).\n")

    # ---- per class
    if res.get("per_class"):
        _class_table(res["per_class"], L, "## IoU per classe su V (fra parentesi la differenza dal candidato 0)")

    # ---- extras
    ex = res.get("extras")
    if ex and ex.get("replicas"):
        L.append("## Replica con seme diverso (riferimento per il rumore fra semi)\n")
        L.append("Una replica è un LoRA della stessa famiglia di un membro della libreria, addestrato con un altro seme. "
                 "Qualunque margine ottenuto scegliendo fra due repliche della stessa famiglia non è complementarità fra famiglie.\n")
        for rname, d in ex["replicas"].items():
            if "error" in d:
                L.append(f"- `{rname}`: {d['error']}")
                continue
            cm_, cp, cs = d["pair_margin_cross_family_pts"], d["gain_pearson_cross_family"], d["gain_spearman_cross_family"]
            L.append(f"**`{rname}`** (famiglia {d['family']}, gemello `{d['twin']}`): q medio V {d['mean_q_V']:.2f} "
                     f"(gemello {d['twin_mean_q_V']:.2f}).\n")
            L.append("| Grandezza | Stessa famiglia, semi diversi | Famiglie diverse (min / mediana / max) |\n|---|---|---|")
            L.append(f"| Margine oracolo di una libreria di due soli candidati | {d['pair_margin_same_family_pts']:.2f} pt | "
                     f"{_f(cm_['min'])} / {_f(cm_['median'])} / {_f(cm_['max'])} pt |")
            L.append(f"| Correlazione di Pearson fra i guadagni per immagine | {_f(d['gain_pearson_same_family'])} | "
                     f"{_f(cp['min'])} / {_f(cp['median'])} / {_f(cp['max'])} |")
            L.append(f"| Correlazione di Spearman fra i guadagni per immagine | {_f(d['gain_spearman_same_family'])} | "
                     f"{_f(cs['min'])} / {_f(cs['median'])} / {_f(cs['max'])} |")
            L.append("")
            L.append(f"Margine della libreria: {d['library_margin_pts']:.2f} pt; aggiungendo la replica come candidato in più: "
                     f"{d['library_margin_with_replica_added_pts']:.2f} pt (**{d['margin_inflation_by_redundant_candidate_pts']:+.2f} pt "
                     f"da un candidato ridondante per costruzione**); sostituendo il gemello con la replica: "
                     f"{d['library_margin_with_twin_swapped_pts']:.2f} pt. Fra le {d['oracle_picks_twin']} immagini in cui l'oracolo "
                     f"sceglie `{d['twin']}`, sceglierebbe la replica al suo posto nel {_f(100 * d['replica_picked_where_twin_was'], 0)}% dei casi "
                     f"(frequenza della replica su tutte le immagini: {_f(100 * d['replica_pick_rate_overall'], 0)}%).\n")
        L.append("Lettura: se due semi della stessa famiglia danno un margine a coppia simile a quello fra famiglie diverse, "
                 "e guadagni correlati quanto quelli fra famiglie diverse, le famiglie non aggiungono complementarità oltre il "
                 "rumore fra semi. Le correlazioni sono calcolate sui guadagni rispetto al candidato 0, che è comune a tutti: "
                 "anche con solo rumore valgono circa 0,5, quindi conta il confronto fra le due colonne.\n")
    if ex and ex.get("mixtures"):
        L.append("## Fusione uniforme e interpolazione (baseline B2 del piano)\n")
        L.append(f"Riferimenti: candidato 0 {ex['noop_mean_q_V']:.2f}, migliore fisso `{ex['best_fixed_on_V']}` {ex['best_fixed_mean_q_V']:.2f} (q medio V).\n")
        L.append("| Miscela | q medio V | mIoU V | Differenza dal migliore fisso (IC95) | Differenza dal candidato 0 (IC95) |\n|---|---|---|---|---|")
        for mname, d in ex["mixtures"].items():
            L.append(f"| {mname} | {d['mean_q_V']:.2f} | {d['miou_V']:.2f} | {d['delta_vs_best_fixed_pts']:+.2f} "
                     f"({d['delta_vs_best_fixed_ci95']['lo']:.2f} … {d['delta_vs_best_fixed_ci95']['hi']:.2f}) | "
                     f"{d['delta_vs_noop_pts']:+.2f} ({d['delta_vs_noop_ci95']['lo']:.2f} … {d['delta_vs_noop_ci95']['hi']:.2f}) |")
        L.append("")
    if ex and ex.get("per_class"):
        _class_table(ex["per_class"], L, "IoU per classe su V di repliche e miscele (fra parentesi la differenza dal candidato 0):")

    L.append("| Voce | Stato |\n|---|---|")
    status = "sintetico (smoke test)" if synthetic else ("prova a secco, non un risultato" if banner else "misurato")
    L.append(f"| Valori in tabella | {status} — run: {', '.join(res['run_ids'])} |")
    L.append("| Soglie 2 / 1 pt | ipotesi di progetto preregistrata, non soglia di significatività |")
    L.append("| Controllo del rumore, selettore per famiglia, IoU per classe, repliche e miscele | diagnostiche aggiunte al piano: "
             "non cambiano margine né regola, salvo `e1.noise_gate: true` fissato prima dei dati |")
    return "\n".join(L) + "\n"


def write(res: Dict, prefix: str, synthetic: bool, banner: Optional[str] = None):
    with open(prefix + ".json", "w") as f:
        json.dump({"synthetic": synthetic, "banner": banner, **res}, f, indent=1)
    with open(prefix + ".md", "w") as f:
        f.write(to_markdown(res, synthetic, banner))
