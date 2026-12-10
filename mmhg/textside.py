"""Per-class choice of how much the text encoder is fine-tuned. Exploratory, added on 2026-12-09 after the margin
check's STOP; outside the preregistration and deciding nothing in it.

S²-Corr fine-tunes part of CLIP's text encoder on the 7 seen classes (with EVA02-CLIP: the in_proj weights of the
text resblocks). The 12 classes never annotated may be better served by a text encoder closer to the pre-trained
one. An expert is the text encoder at W_pre + λ (W_ft − W_pre), λ in LAMBDAS, applied to the whole vocabulary;
the image side is always the base. Expert "0" is λ = 1, the base itself. Each expert is just a set of class
embeddings, so a per-class mix of experts is one more set of embeddings, injected in the predictor's cache:
one forward pass, no extra cost at test time ("+mix" columns). The same assignments are also applied by score
routing and by the FLOSS claim fusion (mmhg/classes19.py), which need one pass per expert.

Assignments, chosen on R and written to a file before V is read: those of mmhg/classes19.py (oracle_R reads the
labels of the unseen classes: an ORACLE) and two priors fixed before any data: seen classes at λ = 1, unseen
classes at λ = 0 (prior_u0) or 0.5 (prior_u0.5).
"""
from __future__ import annotations

import hashlib
from typing import Dict, List, Optional, Sequence

import numpy as np

LAMBDAS = (1.0, 0.75, 0.5, 0.25, 0.0)
PRIORS = {"prior_u0": 0.0, "prior_u0.5": 0.5}
LEGIT = ("prior_u0", "prior_u0.5", "seen_R_text", "entropy_R")


def expert_id(lam: float) -> str:
    return "0" if float(lam) == 1.0 else f"t{float(lam):g}"


def experts() -> List[str]:
    return [expert_id(l) for l in LAMBDAS]


def lam_of(eid: str) -> float:
    return 1.0 if eid == "0" else float(eid[1:])


class TextInterp:
    """Text-encoder interpolation between the base (fine-tuned) and a pre-trained reference state.
    Only the text-tower parameters ("text." in the CLIP model) that differ between the two are interpolated."""

    def __init__(self, model, ref_state: Dict[str, "torch.Tensor"]):
        import torch
        from .s2corr_bridge import predictor_of
        self.pr = predictor_of(model)
        self.params = {n: p for n, p in self.pr.clip_model.named_parameters() if n.startswith("text.")}
        missing = [n for n in self.params if n not in ref_state]
        if missing:
            raise KeyError(f"reference state lacks text parameters: {missing[:3]}")
        self.ft = {n: p.detach().clone() for n, p in self.params.items()}
        self.names = [n for n in self.params if not torch.equal(self.ft[n], ref_state[n].to(self.ft[n].device, self.ft[n].dtype))]
        self.pre = {n: ref_state[n].to(self.ft[n].device, self.ft[n].dtype).clone() for n in self.names}

    def diagnostics(self) -> Dict:
        rel = {n: float((self.ft[n] - self.pre[n]).norm() / self.pre[n].norm().clamp_min(1e-12)) for n in self.names}
        return {"n_text_params": len(self.params), "n_interpolated": len(self.names), "relative_change": rel,
                "median_relative_change": float(np.median(list(rel.values()))) if rel else 0.0}

    def fingerprint(self) -> str:
        h = hashlib.sha256()
        for n in self.names:
            h.update(n.encode())
            h.update(self.ft[n].detach().float().cpu().numpy().tobytes())
            h.update(self.pre[n].detach().float().cpu().numpy().tobytes())
        return h.hexdigest()

    def embeds(self, class_names: Sequence[str], lam: float):
        """[N, P, D] class embeddings of the predictor (one per template) with the text encoder at λ."""
        import torch
        key = f"__mmhg_text_{float(lam):g}"
        was = self.pr.training
        try:
            with torch.no_grad():
                for n in self.names:             # the two ends exactly: a + (b - a) is not always b in float32
                    w = (self.ft[n] if float(lam) == 1.0 else self.pre[n] if float(lam) == 0.0
                         else self.pre[n] + float(lam) * (self.ft[n] - self.pre[n]))
                    self.params[n].copy_(w)
                self.pr.eval()
                e = self.pr.get_text_embeds(list(class_names), self.pr.prompt_templates, self.pr.clip_model, None,
                                            cache_key=key)
                return e.detach().clone()
        finally:
            self.pr.cache.pop(key, None)
            self.pr.train(was)
            with torch.no_grad():
                for n in self.names:
                    self.params[n].copy_(self.ft[n])

    def inject(self, E):
        """Make the predictor use E as the embeddings of the current vocabulary (its default cache entry)."""
        self.pr.cache["default"] = E

    def reset(self):
        self.pr.cache.clear()


def mix(E: Dict[str, "torch.Tensor"], assign: Sequence[str]):
    """Per-class mix of expert embeddings: class c from expert assign[c]."""
    import torch
    return torch.stack([E[str(a)][c] for c, a in enumerate(assign)])


def with_priors(routes: Dict[str, List[str]], C: int, seen: Sequence[int]) -> Dict[str, List[str]]:
    out = dict(routes)
    for name, lam in PRIORS.items():
        out[name] = ["0" if c in set(seen) else expert_id(lam) for c in range(C)]
    return out


RULE_TEXT = ("Regola fissata il 9 dicembre 2026 prima di vedere i numeri del testo. Variante principale shift:mixed. "
             "SEGNALE DI METODO se una scelta per classe che non usa etichette delle classi nuove (prior_u0, prior_u0.5, "
             "seen_R_text, entropy_R), applicata in un solo passaggio (+mix), batte su V il miglior λ unico scelto su R di "
             "almeno 1 punto di mIoU a 19 classi, con limite basso al 95% sopra zero. MARGINE C'È se lo fa solo oracle_R "
             "(+mix o instradamento). STOP PER IL TESTO se oracle_R, nei due modi, e le quattro scelte legittime restano sotto 0,5 punti in entrambe "
             "le varianti.")


def reading_text(res_by_variant: Dict[str, Dict], main: str = "shift:mixed") -> Dict:
    out = {}
    for v, res in res_by_variant.items():
        rt = res["routes"]
        legit = {k + "+mix": rt[k + "+mix"]["vs_fixed_R"] for k in LEGIT if k + "+mix" in rt}
        orc = [rt[k]["vs_fixed_R"] for k in ("oracle_R", "oracle_R+mix") if k in rt]
        best_legit = max(legit, key=lambda k: legit[k]["delta"]) if legit else None
        out[v] = {"method_signal": bool(best_legit and legit[best_legit]["delta"] >= 1.0 and legit[best_legit]["lo"] > 0),
                  "best_legit": best_legit,
                  "headroom": any(o["delta"] >= 1.0 and o["lo"] > 0 for o in orc),
                  "all_below_half_point": bool(orc) and all(o["delta"] < 0.5 for o in orc)
                  and all(d["delta"] < 0.5 for d in legit.values())}
    m = out.get(main) or next(iter(out.values()))
    if m["method_signal"]:
        verdict = "SEGNALE DI METODO"
    elif m["headroom"]:
        verdict = "MARGINE C'È, SCELTA SENZA ETICHETTE DA TROVARE"
    elif all(x["all_below_half_point"] for x in out.values()):
        verdict = "STOP PER IL TESTO"
    else:
        verdict = "NON DECISIVO"
    return {"per_variant": out, "verdict": verdict, "main_variant": main}


def _f(x, nd=2):
    return "n.d." if x is None or not np.isfinite(x) else f"{x:.{nd}f}"


def _pm(x, nd=2):
    return "n.d." if x is None or not np.isfinite(x) else f"{x:+.{nd}f}"


def summary_lines(res_by_variant: Dict[str, Dict], rd: Dict, diag: Optional[Dict] = None) -> List[str]:
    L = ["Scelta per classe del testo (esplorativo, fuori dalla preregistrazione)"]
    if diag:
        L.append(f"  parametri del testo interpolati: {diag['n_interpolated']} su {diag['n_text_params']}; "
                 f"cambiamento relativo mediano dall'addestramento: {_f(diag['median_relative_change'], 4)}")
    for v, res in res_by_variant.items():
        pc = res["per_candidate_V"]
        L.append(f"variante {v}, V: {res['n_images']['V']} immagini")
        L.append("  λ unico: " + "; ".join(f"{lam_of(c):g} → {_f(pc[c]['miou19'])} (nuove {_f(pc[c]['miou_unseen'])})"
                                          for c in res["candidates"]))
        fx = res["fixed_R"]
        L.append(f"  miglior λ unico scelto su R: {lam_of(fx):g}, mIoU19 {_f(pc[fx]['miou19'])}")
        for r, x in res["routes"].items():
            if not r.endswith("+mix"):
                continue
            d = x["vs_fixed_R"]
            L.append(f"  {r:<16} mIoU19 {_f(x['miou19'])} (viste {_f(x['miou_seen'])}, nuove {_f(x['miou_unseen'])}); "
                     f"sul λ unico {_pm(d['delta'])} (95%: {_pm(d['lo'])} … {_pm(d['hi'])})")
        sec = [(r, x["vs_fixed_R"]["delta"]) for r, x in res["routes"].items() if "+" not in r]
        if sec:
            L.append("  instradamento, secondario (sul λ unico): " + ", ".join(f"{r} {_pm(d)}" for r, d in sec))
    L.append(f"Lettura (regola fissata prima dei dati): {rd['verdict']}")
    return L
