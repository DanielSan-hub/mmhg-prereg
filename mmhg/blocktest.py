"""Block test (preregistration, section 4.4): can the derivative tell which block of an adapter causes
a false positive?

Cases: false positives produced by an adapter on development images (V, shift:mixed): pixels annotated
as k that the adapter predicts as c more often than the base, for a frozen pair (c, k). For each
development adapter the `cases_per_adapter` images with the largest increase are taken (found from the
stored confusion matrices, no new inference). On each case:
  * the readout m on the verified background of the pair (pixels of k beyond the band around c);
  * the gradient at theta + D (adapter ON), and C_b = <grad m(theta + D), D_b> for every block b: to first
    order, switching block b off lowers m by C_b. Predicted block b* = argmax_b C_b;
  * control block b': the other block whose ||D_b|| is closest to ||D_b*||;
  * measured: m and the false-positive pixels (predicted c) in the region with the whole adapter, without
    b*, without b'.
The attribution is better than chance only if switching off b* lowers the false positive more than
switching off b' (paired difference, 95% CI over cases grouped by driving sequence, above zero).
"""
from __future__ import annotations

import json
from typing import Dict, List, Optional

import numpy as np

from .evaluation import group_bootstrap_mean


def find_cases(CM: np.ndarray, cands: List[str], adapters: List[str], ids: List[str], pairs, per_adapter: int,
               min_px: int) -> List[Dict]:
    """CM: [n_img, n_cand, C, C] (truth, prediction). Increase of pixels of k predicted as c, adapter vs base."""
    col = {c: j for j, c in enumerate(cands)}
    out = []
    for a in adapters:
        found = []
        for (c, k) in pairs:
            inc = CM[:, col[a], k, c].astype(np.int64) - CM[:, 0, k, c].astype(np.int64)
            for i in np.flatnonzero(inc >= min_px):
                found.append((int(inc[i]), ids[i], int(c), int(k)))
        found.sort(key=lambda t: (-t[0], t[1], t[2]))
        seen = set()
        for inc, iid, c, k in found:
            if iid in seen:
                continue
            seen.add(iid)
            out.append({"adapter": a, "image_id": iid, "c": c, "k": k, "fp_increase_px": inc})
            if sum(1 for x in out if x["adapter"] == a) >= per_adapter:
                break
    return out


def control_block(norms: Dict[int, float], b_star: int) -> int:
    others = [b for b in norms if b != b_star]
    return min(others, key=lambda b: (abs(norms[b] - norms[b_star]), b))


def summarise(cases: List[Dict], groups: List[str], n_boot: int = 2000, seed: int = 0) -> Dict:
    done = [c for c in cases if "m_full" in c]
    if len(done) < 2:
        return {"n_cases": len(done), "verdict": "non valutabile (meno di due casi)"}
    drop_p = np.array([c["m_full"] - c["m_without_pred"] for c in done])
    drop_c = np.array([c["m_full"] - c["m_without_ctrl"] for c in done])
    fp_p = np.array([c["fp_full"] - c["fp_without_pred"] for c in done], float)
    fp_c = np.array([c["fp_full"] - c["fp_without_ctrl"] for c in done], float)
    g = [groups[i] for i, c in enumerate(cases) if "m_full" in c]
    ci_m = group_bootstrap_mean(drop_p - drop_c, g, n_boot=n_boot, seed=seed)
    ci_fp = group_bootstrap_mean(fp_p - fp_c, g, n_boot=n_boot, seed=seed)
    lin = np.array([c["C_pred"] for c in done])
    better = ci_m["lo"] > 0
    return {"n_cases": len(done),
            "readout_drop_predicted_block": float(drop_p.mean()), "readout_drop_control_block": float(drop_c.mean()),
            "readout_drop_difference": {"estimate": ci_m["mean"], "ci95": [ci_m["lo"], ci_m["hi"]]},
            "fp_pixels_removed_predicted_block": float(fp_p.mean()), "fp_pixels_removed_control_block": float(fp_c.mean()),
            "fp_pixels_difference": {"estimate": ci_fp["mean"], "ci95": [ci_fp["lo"], ci_fp["hi"]]},
            "linear_prediction_vs_measured_drop_corr": float(np.corrcoef(lin, drop_p)[0, 1]) if len(done) > 2 and lin.std() > 0 and drop_p.std() > 0 else float("nan"),
            "verdict": ("l'attribuzione è migliore del caso: spegnere il blocco indicato riduce il falso positivo più del controllo"
                        if better else "l'attribuzione non vale più del caso: il blocco di controllo riduce il falso positivo altrettanto")}


def to_markdown(res: Dict, banner: Optional[str] = None) -> str:
    L = []
    if banner:
        L.append(f"> **{banner}**\n")
    s = res["summary"]
    L.append("# Test per blocco\n")
    L.append(f"**Esito: {s['verdict']}.**\n")
    if s.get("n_cases", 0) >= 2:
        L.append("| Grandezza | Blocco indicato dalla derivata | Blocco di controllo (norma simile) | Differenza (IC95) |")
        L.append("|---|---|---|---|")
        d = s["readout_drop_difference"]
        L.append(f"| Calo del readout sullo sfondo verificato (logit) | {s['readout_drop_predicted_block']:.3f} | "
                 f"{s['readout_drop_control_block']:.3f} | {d['estimate']:.3f} ({d['ci95'][0]:.3f} … {d['ci95'][1]:.3f}) |")
        d = s["fp_pixels_difference"]
        L.append(f"| Pixel falsi positivi tolti nella regione | {s['fp_pixels_removed_predicted_block']:.1f} | "
                 f"{s['fp_pixels_removed_control_block']:.1f} | {d['estimate']:.1f} ({d['ci95'][0]:.1f} … {d['ci95'][1]:.1f}) |")
        L.append("")
        L.append(f"Casi: {s['n_cases']}. Correlazione fra il calo previsto al primo ordine (C_b) e quello misurato: "
                 f"{s['linear_prediction_vs_measured_drop_corr']:.2f}.\n")
    L.append("| Adattatore | Immagine | c → k | Blocco indicato / controllo | C_b indicato | Calo readout indicato / controllo | Pixel FP tolti indicato / controllo |")
    L.append("|---|---|---|---|---|---|---|")
    for c in res["cases"]:
        if "m_full" not in c:
            L.append(f"| {c['adapter']} | {c['image_id']} | {c['c']} → {c['k']} | saltato: {c.get('skipped', '')} | | | |")
            continue
        L.append(f"| {c['adapter']} | {c['image_id']} | {c['c']} → {c['k']} | {c['block_pred']} / {c['block_ctrl']} | {c['C_pred']:.3f} | "
                 f"{c['m_full'] - c['m_without_pred']:.3f} / {c['m_full'] - c['m_without_ctrl']:.3f} | "
                 f"{c['fp_full'] - c['fp_without_pred']} / {c['fp_full'] - c['fp_without_ctrl']} |")
    L.append("")
    L.append("| Voce | Stato |\n|---|---|")
    L.append(f"| Valori | {'prova a secco, non un risultato' if banner else 'misurati su immagini di sviluppo (V)'} |")
    return "\n".join(L) + "\n"


def write(res: Dict, prefix: str, banner: Optional[str] = None):
    with open(prefix + ".json", "w") as f:
        json.dump({"banner": banner, **res}, f, indent=1, default=float)
    with open(prefix + ".md", "w") as f:
        f.write(to_markdown(res, banner))
