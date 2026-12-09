"""Sink tokens of the visual encoder under adverse conditions: first check of the bet of 2026-12-09.

Exploratory, OUTSIDE the preregistration of 2026-12-06: it decides nothing there. Nothing is trained here.

Hypothesis. Vision transformers park global information in a few "empty" patch tokens whose norm becomes very
large (high-norm tokens, attention sinks; Darcet et al. 2024, Jiang et al. arXiv 2506.08010). At night, in fog,
snow or rain the image has more empty patches, so sinks may become more frequent or land on objects, and corrupt
the text-image correlations that S²-Corr aggregates. The neurons that create them sit in the MLPs, which neither
S²-Corr nor our LoRA adapters train (both touch only attn.q_proj / attn.v_proj).

Three questions, on the held-out V images shown as the same scene in five versions (Cityscape-Adverse:
original, night, fog, snow, rain; same pixels, same labels):
  Q1  are sink tokens more frequent under the adverse versions than on the original?
  Q2  are the base's errors more frequent on the pixels covered by sink tokens than elsewhere?
  Q3  does a training-free correction raise mIoU-19 under the adverse versions without hurting the original?
      Correction (test-time-register style): on K "register neurons" found on clean source images, the
      activations on patch tokens are set to 0 and the per-window peak is moved to the class token ("cls");
      variant "zero" only sets them to 0; control "rand" does "cls" on K random neurons of the same blocks.

Definitions fixed before any V image is read (RULE, written to rule.json by scripts/pozzi.py):
  * sink token at block l: patch-token output norm > TAU_FACTOR x the median patch norm of block l on the clean
    calibration images (the probes P, from T);
  * measured block l*: the block with the largest sink fraction on the calibration images;
  * emergence block e: the first block whose sink fraction reaches EMERGE_SHARE of the largest one (sinks are
    born there); as in Jiang et al. (NeurIPS 2025), register neurons are searched only up to that block;
  * register neurons: inputs of the last Linear of the MLP of blocks <= e, ranked by how much higher their
    activation is on calibration sink tokens of block e than on the other patches (z-score), top K.
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch import nn

CONDITIONS = ["night", "foggy", "snow", "rainy"]          # folder names in Cityscape-Adverse (train split)
ORIGINAL = "original"
ARMS = ["base", "cls", "zero", "rand"]
PTS = 100.0

RULE = {
    "version": "pozzi_v1",
    "tau_factor": 3.0,
    "k_neurons": 10,
    "emerge_share": 0.5,         # neurons searched in blocks <= the first block with >= 50% of the max sink fraction
    "conditions": CONDITIONS,
    "primary_fix": "cls",
    "control": "rand",
    "min_gain": 0.5,             # mIoU-19 points, mean over the four adverse versions
    "max_clean_cost": 0.3,       # mIoU-19 points lost on the original at most
    "sink_ratio_min": 1.15,      # Q1: sink fraction at least 15% higher than on the original
    "n_boot": 2000,
    "text": (
        "Esito (fissato prima di leggere V). G = guadagno medio di mIoU-19 della correzione «cls» sulle quattro "
        "versioni avverse, G0 = il suo effetto sull'originale, D = G meno il guadagno del controllo casuale; "
        "intervalli al 95% con bootstrap per sequenza. VIVA se G >= 0,5 con intervallo sopra 0, G0 >= -0,3 e D con "
        "intervallo sopra 0. GRIGIA (ripetere su ACDC val) se G >= 0,5 e G0 >= -0,3 ma un intervallo tocca 0. "
        "Altrimenti MECCANISMO SÌ, CORREZIONE NO se in almeno 2 versioni su 4 i pozzi crescono (rapporto >= 1,15 "
        "con intervallo della differenza sopra 0) e gli errori sono più frequenti sui pozzi (intervallo del "
        "rapporto sopra 1): un solo tentativo con la testa riaddestrata, poi stop. Altrimenti MORTA. "
        "Il meccanismo (Q1, Q2) è riportato anche quando la correzione funziona."),
}


# ------------------------------------------------------------------ model plumbing
def visual_blocks(model) -> List[nn.Module]:
    return list(model.sem_seg_head.predictor.clip_model.visual.blocks)


def mlp_out_linear(block: nn.Module) -> Optional[nn.Linear]:
    """The last nn.Linear of the block's MLP (EVA SwiGLU: w3; timm Mlp: fc2). None if not found."""
    mlp = getattr(block, "mlp", None)
    if mlp is None:
        for name, m in block.named_children():
            if "mlp" in name.lower() or "ffn" in name.lower():
                mlp = m
                break
    if mlp is None:
        return None
    lin = None
    for m in mlp.modules():
        if isinstance(m, nn.Linear):
            lin = m
    return lin


def _tokens(out):
    x = out[0] if isinstance(out, (tuple, list)) else out
    return x if torch.is_tensor(x) and x.dim() == 3 else None


def _main_calls(calls: List[torch.Tensor]) -> List[torch.Tensor]:
    """The calls of one block in one forward that hold the dense windows: if the encoder also ran on inputs of
    another size (another token count), keep the token count with the most rows (ties: the larger count)."""
    rows: Dict[int, int] = {}
    for t in calls:
        rows[t.shape[1]] = rows.get(t.shape[1], 0) + t.shape[0]
    n = max(rows, key=lambda k: (rows[k], k))
    return [t for t in calls if t.shape[1] == n]


class NormRecorder:
    """Forward hooks on every visual block: patch-token norms [L, N] (class token excluded) of each call."""

    def __init__(self, blocks: Sequence[nn.Module]):
        self.active = False
        self.calls: Dict[int, List[torch.Tensor]] = {}
        self.handles = [b.register_forward_hook(self._hook(i)) for i, b in enumerate(blocks)]

    def _hook(self, i):
        def f(m, inp, out):
            if not self.active:
                return
            x = _tokens(out)
            if x is not None:
                self.calls.setdefault(i, []).append(x.detach().float().norm(dim=-1)[:, 1:].cpu())
        return f

    def take(self) -> Tuple[Dict[int, torch.Tensor], Dict[int, list]]:
        """({block: [L, N]} of the dense-window calls of the forward just run, {block: [[L, N] of every call]})."""
        out = {i: torch.cat(_main_calls(v), 0) for i, v in self.calls.items()}
        shapes = {i: [list(t.shape) for t in v] for i, v in self.calls.items()}
        self.calls = {}
        return out, shapes

    def remove(self):
        for h in self.handles:
            h.remove()
        self.handles = []


class ActRecorder:
    """Forward pre-hooks on the MLP output Linear of the given blocks: hidden activations [L, 1+N, H] (on device)."""

    def __init__(self, blocks: Sequence[nn.Module], which: Sequence[int]):
        self.active = False
        self.acts: Dict[int, List[torch.Tensor]] = {}
        self.handles = []
        for i in which:
            lin = mlp_out_linear(blocks[i])
            if lin is not None:
                self.handles.append(lin.register_forward_pre_hook(self._hook(i)))

    def _hook(self, i):
        def f(m, args):
            if self.active and torch.is_tensor(args[0]) and args[0].dim() == 3:
                self.acts.setdefault(i, []).append(args[0].detach().float())
        return f

    def take(self) -> Dict[int, torch.Tensor]:
        """{block: [L, 1+N, H]}, same selection of calls as NormRecorder.take (N here counts the class token)."""
        out = {i: torch.cat(_main_calls(v), 0) for i, v in self.acts.items()}
        self.acts = {}
        return out

    def remove(self):
        for h in self.handles:
            h.remove()
        self.handles = []


class RegisterFix:
    """Test-time-register correction on selected MLP neurons {block: [neuron indices]}.
    mode "cls": activations on patch tokens set to 0, the class token gets max(its own, per-window patch peak);
    mode "zero": activations on patch tokens set to 0 only. `fired` counts the calls per block (sanity check)."""

    def __init__(self, blocks: Sequence[nn.Module], neurons: Dict[int, List[int]], mode: str):
        if mode not in ("cls", "zero"):
            raise ValueError(mode)
        self.mode = mode
        self.fired = {int(i): 0 for i in neurons}
        self.handles = []
        for i, idx in neurons.items():
            lin = mlp_out_linear(blocks[int(i)])
            if lin is None:
                raise RuntimeError(f"block {i}: no MLP output Linear to hook")
            self.handles.append(lin.register_forward_pre_hook(self._hook(int(i), torch.tensor(sorted(idx)))))

    def _hook(self, i, idx):
        mode = self.mode

        def f(m, args):
            x = args[0]
            if not torch.is_tensor(x) or x.dim() != 3:
                return None
            j = idx.to(x.device)
            x = x.clone()
            peak = x[:, 1:, :].index_select(-1, j).max(dim=1).values          # [L, k]
            x[:, 1:, j] = 0
            if mode == "cls":
                x[:, 0, j] = torch.maximum(x[:, 0, j], peak.to(x.dtype))
            self.fired[i] += 1
            return (x,) + tuple(args[1:])
        return f

    def remove(self):
        for h in self.handles:
            h.remove()
        self.handles = []


# ------------------------------------------------------------------ geometry of the official sliding windows
def window_starts(L: int, K: int, S: int) -> List[int]:
    """The official `_make_starts` of S2Corr.inference_sliding_window (same as s2corr_bridge._window_starts)."""
    if L <= K:
        return [0]
    starts = list(range(0, L - K + 1, S))
    if starts[-1] != L - K:
        starts.append(L - K)
    return sorted(set(starts))


def window_geometry(model) -> Optional[Dict]:
    """Frame (H, W), window size K and window origins of the official sliding-window inference; None without it."""
    if not getattr(model, "sliding_window", False) or not hasattr(model, "sw_kernel"):
        return None
    K = int(model.sw_kernel)
    S = int(K * (1.0 - float(model.sw_overlap)))
    H, W = (int(v) for v in model.sw_out_res)
    coords = [(y, x) for y in window_starts(H, K, S) for x in window_starts(W, K, S)]
    return {"H": H, "W": W, "K": K, "coords": coords}


def sink_pixel_mask(sink: torch.Tensor, geom: Dict) -> Optional[np.ndarray]:
    """[H, W] bool in the sliding-window frame: pixels covered by a sink token of any window. sink: [L, N] bool."""
    L, N = sink.shape
    g = int(round(math.sqrt(N)))
    if g * g != N or L != len(geom["coords"]):
        return None
    K = geom["K"]
    edges = [int(round(r * K / g)) for r in range(g + 1)]
    mask = np.zeros((geom["H"], geom["W"]), bool)
    s = sink.view(L, g, g).numpy()
    for w, (y, x) in enumerate(geom["coords"]):
        rr, cc = np.nonzero(s[w])
        for r, c in zip(rr, cc):
            mask[y + edges[r]: y + edges[r + 1], x + edges[c]: x + edges[c + 1]] = True
    return mask


def resize_nearest(a: np.ndarray, H: int, W: int) -> np.ndarray:
    from PIL import Image
    if a.shape == (H, W):
        return a
    return np.asarray(Image.fromarray(a.astype(np.uint8)).resize((W, H), Image.NEAREST))


# ------------------------------------------------------------------ calibration (clean source images only)
@torch.no_grad()
def calibrate(predict_fn, model, images: Sequence[np.ndarray], tau_factor: float, k: int, seed: int = 0,
              log=print, emerge_share: float = 0.5) -> Dict:
    """Thresholds per block, measured block l*, register neurons and random control neurons, from clean images.
    predict_fn(model, img) runs the official inference (s2corr_bridge.predict)."""
    blocks = visual_blocks(model)
    rec = NormRecorder(blocks)
    norms: Dict[int, List[torch.Tensor]] = {}
    calls_seen = []
    try:
        for img in images:
            rec.active = True
            predict_fn(model, img)
            rec.active = False
            v, shapes = rec.take()
            sig = [[i, shapes[i]] for i in sorted(shapes)]
            if sig not in calls_seen:
                calls_seen.append(sig)
            for i, t in v.items():
                norms.setdefault(i, []).append(t)
    finally:
        rec.remove()
    if not norms:
        raise RuntimeError("no visual block produced tokens: the forward hooks did not fire")
    med = {i: float(torch.cat([t.flatten() for t in v]).median()) for i, v in norms.items()}
    tau = {i: tau_factor * med[i] for i in med}
    frac = {i: float(torch.cat([(t > tau[i]).float().flatten() for t in v]).mean()) for i, v in norms.items()}
    peak = {i: float(np.mean([float(t.max()) for t in v]) / max(med[i], 1e-12)) for i, v in norms.items()}
    order = sorted(norms)
    lstar = max(order, key=lambda i: (frac[i], peak[i]))
    res = {"blocks": order, "median": med, "tau": tau, "sink_fraction": frac, "peak_over_median": peak,
           "lstar": int(lstar), "calls_per_forward": calls_seen, "n_images": len(images),
           "neurons": {}, "control": {}, "hookable": {}}
    hookable = {i: mlp_out_linear(blocks[i]) is not None for i in order}
    res["hookable"] = hookable
    emerge = min(i for i in order if frac[i] >= emerge_share * frac[lstar]) if frac[lstar] > 0 else lstar
    res["emerge"] = int(emerge)
    cand = [i for i in order if i <= emerge and hookable[i]]
    if frac[lstar] <= 0 or not cand:
        log(f"[calibra] nessun pozzo sul pulito (frazione massima {frac[lstar]:.4f}) o nessun MLP agganciabile: "
            "correzione non applicabile")
        return res
    # second pass: activations of the candidate blocks, sink positions from the emergence block of the same forward
    rec = NormRecorder(blocks)
    act = ActRecorder(blocks, cand)
    acc = {i: None for i in cand}
    try:
        for img in images:
            rec.active = act.active = True
            predict_fn(model, img)
            rec.active = act.active = False
            v, _ = rec.take()
            a = act.take()
            if emerge not in v:
                continue
            sink = (v[emerge] > tau[emerge])                               # [L, N] cpu
            for i in cand:
                if i not in a or a[i].shape[0] != sink.shape[0] or a[i].shape[1] != sink.shape[1] + 1:
                    continue
                h = a[i][:, 1:, :].double()                                # [L, N, H]
                m = sink.to(h.device)
                ins, outs = h[m], h[~m]                                    # [n_in, H], [n_out, H]
                s = acc[i] or {"sum_in": 0, "n_in": 0, "sum_out": 0, "sq_out": 0, "n_out": 0}
                s["sum_in"] = s["sum_in"] + ins.sum(0)
                s["n_in"] += ins.shape[0]
                s["sum_out"] = s["sum_out"] + outs.sum(0)
                s["sq_out"] = s["sq_out"] + (outs ** 2).sum(0)
                s["n_out"] += outs.shape[0]
                acc[i] = s
    finally:
        rec.remove()
        act.remove()
    scored = []
    for i, s in acc.items():
        if not s or s["n_in"] == 0 or s["n_out"] < 2:
            continue
        mi = s["sum_in"] / s["n_in"]
        mo = s["sum_out"] / s["n_out"]
        sd = torch.sqrt(torch.clamp(s["sq_out"] / s["n_out"] - mo ** 2, min=0)) + 1e-6
        z = ((mi - mo) / sd).cpu().numpy()
        for j in range(len(z)):
            scored.append((float(z[j]), int(i), int(j)))
    if not scored:
        log("[calibra] nessuna attivazione raccolta sui pozzi: correzione non applicabile")
        return res
    scored.sort(reverse=True)
    top = scored[:k]
    neurons: Dict[int, List[int]] = {}
    for _, i, j in top:
        neurons.setdefault(i, []).append(j)
    # control: as many random neurons as chosen ones IN THE SAME BLOCKS, none of them chosen
    rng = np.random.default_rng(seed)
    control: Dict[int, List[int]] = {}
    for i in sorted(neurons):
        pool = sorted(j for _, b, j in scored if b == i and j not in set(neurons[i]))
        pick = rng.choice(len(pool), size=min(len(neurons[i]), len(pool)), replace=False)
        control[i] = sorted(int(pool[int(x)]) for x in pick)
    res["neurons"] = {int(i): sorted(v) for i, v in neurons.items()}
    res["control"] = {int(i): sorted(v) for i, v in control.items()}
    res["neuron_scores"] = [{"z": z, "block": i, "neuron": j} for z, i, j in top]
    return res


# ------------------------------------------------------------------ one image, one version, every arm
@torch.no_grad()
def measure(predict_fn, model, img: np.ndarray, lab: np.ndarray, n_classes: int, calib: Dict,
            arms: Sequence[str], colocate: bool = True, keep_pred: bool = False) -> Dict:
    """For each arm: confusion matrix [C, C] (19 classes), sink fraction at l* (and per block for the base),
    and, for the base, errors inside / outside the pixels covered by sink tokens of block l*. A correction arm also
    gets `changed`, the fraction of pixels whose class differs from the base (the base must come first)."""
    from mmhg.evaluation import confusion
    blocks = visual_blocks(model)
    lstar = int(calib["lstar"])
    tau = {int(i): float(t) for i, t in calib["tau"].items()}
    geom = window_geometry(model) if colocate else None
    out = {}
    for arm in arms:
        fix = None
        if arm in ("cls", "zero"):
            fix = RegisterFix(blocks, calib["neurons"], arm)
        elif arm == "rand":
            fix = RegisterFix(blocks, calib["control"], "cls")
        rec = NormRecorder(blocks)
        try:
            rec.active = True
            pred = predict_fn(model, img)
            rec.active = False
            norms, _ = rec.take()
        finally:
            rec.remove()
            if fix is not None:
                fix.remove()
        if fix is not None and not all(v > 0 for v in fix.fired.values()):
            raise RuntimeError(f"arm {arm}: the correction hooks did not fire {fix.fired} (fused MLP?)")
        row = {"cm": confusion(pred, lab, n_classes).astype(np.int64)}
        if arm != "base" and "base" in out:
            row["changed"] = float((pred != out["base"]["_pred"]).mean())
        row["_pred"] = pred
        if lstar in norms:
            row["sink_frac"] = float((norms[lstar] > tau[lstar]).float().mean())
            row["peak_over_tau"] = float(norms[lstar].max() / max(tau[lstar], 1e-12))
        if arm == "base":
            row["sink_frac_blocks"] = {int(i): float((v > tau[int(i)]).float().mean())
                                       for i, v in norms.items() if int(i) in tau}
            if geom is not None and lstar in norms:
                mask = sink_pixel_mask(norms[lstar] > tau[lstar], geom)
                if mask is not None:
                    p = resize_nearest(pred, geom["H"], geom["W"])
                    g = resize_nearest(lab, geom["H"], geom["W"])
                    valid = g != 255
                    err = (p != g) & valid
                    row["err_in"] = int((err & mask).sum())
                    row["n_in"] = int((valid & mask).sum())
                    row["err_out"] = int((err & ~mask).sum())
                    row["n_out"] = int((valid & ~mask).sum())
        out[arm] = row
    if not keep_pred:
        for row in out.values():
            row.pop("_pred", None)
    return out


# ------------------------------------------------------------------ statistics
def miou_gt(cm: np.ndarray, classes: Optional[Sequence[int]] = None) -> float:
    """Dataset mIoU over the classes (of `classes`) that have ground-truth pixels, in points."""
    tp = np.diag(cm).astype(float)
    union = cm.sum(0) + cm.sum(1) - np.diag(cm)
    idx = [c for c in (classes if classes is not None else range(cm.shape[0])) if cm[c].sum() > 0]
    if not idx:
        return float("nan")
    with np.errstate(invalid="ignore", divide="ignore"):
        iou = np.where(union > 0, tp / np.maximum(union, 1), np.nan)
    return float(np.nanmean(iou[idx]) * PTS)


def _ci(vals: np.ndarray) -> Tuple[float, float]:
    v = vals[np.isfinite(vals)]
    if not len(v):
        return float("nan"), float("nan")
    return float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))


def analyse(rows: List[Dict], seen: Sequence[int], n_classes: int, rule: Dict, has_fix: bool,
            seed: int = 0) -> Dict:
    """rows: one per (image, version) with key 'arms' {arm: row}. Bootstrap over sequences, same resample for all."""
    conds = [ORIGINAL] + list(rule["conditions"])
    arms = ["base"] + (["cls", "zero", "rand"] if has_fix else [])
    imgs = sorted({r["id"] for r in rows})
    seqs = sorted({r["seq"] for r in rows})
    si = {s: k for k, s in enumerate(seqs)}
    ii = {i: k for k, i in enumerate(imgs)}
    C = n_classes
    G = len(seqs)
    # per sequence sums
    CM = {(c, a): np.zeros((G, C, C)) for c in conds for a in arms}
    SF = {c: np.zeros(G) for c in conds}            # sum of base sink fractions of images having the original too
    SF0 = {c: np.zeros(G) for c in conds}           # same images, original
    NP = {c: np.zeros(G) for c in conds}            # number of such pairs
    CO = {c: np.zeros((G, 4)) for c in conds}       # err_in, n_in, err_out, n_out
    FX = {c: np.zeros((G, 2)) for c in conds}       # sink fraction with cls fix, base (same images)
    have = {(r["id"], r["cond"]): r for r in rows}
    n_img = {c: 0 for c in conds}
    for r in rows:
        c, g = r["cond"], si[r["seq"]]
        if c not in conds:
            continue
        n_img[c] += 1
        for a in arms:
            if a in r["arms"]:
                CM[(c, a)][g] += np.asarray(r["arms"][a]["cm"])
        b = r["arms"]["base"]
        if "err_in" in b:
            CO[c][g] += [b["err_in"], b["n_in"], b["err_out"], b["n_out"]]
        o = have.get((r["id"], ORIGINAL))
        if o is not None and "sink_frac" in b and "sink_frac" in o["arms"]["base"]:
            SF[c][g] += b["sink_frac"]
            SF0[c][g] += o["arms"]["base"]["sink_frac"]
            NP[c][g] += 1
        if has_fix and "sink_frac" in r["arms"].get("cls", {}) and "sink_frac" in b:
            FX[c][g] += [r["arms"]["cls"]["sink_frac"], b["sink_frac"]]
    unseen = [k for k in range(C) if k not in set(seen)]

    def stats(w):
        """All statistics for group weights w [G] (w = 1: point estimate)."""
        out = {}
        for c in conds:
            for a in arms:
                cm = np.tensordot(w, CM[(c, a)], 1)
                out[("miou", c, a)] = miou_gt(cm)
                out[("seen", c, a)] = miou_gt(cm, seen)
                out[("unseen", c, a)] = miou_gt(cm, unseen)
            n = float(w @ NP[c])
            out[("sf", c)] = float(w @ SF[c]) / n if n else float("nan")
            out[("sf0", c)] = float(w @ SF0[c]) / n if n else float("nan")
            e = w @ CO[c]
            out[("coloc", c)] = ((e[0] / e[1]) / (e[2] / e[3])) if e[1] > 0 and e[3] > 0 and e[2] > 0 else float("nan")
            if has_fix:
                f = w @ FX[c]
                out[("sf_fixed", c)] = f[0] / f[1] if f[1] > 0 else float("nan")
        if has_fix:
            for a in ("cls", "zero", "rand"):
                g = [out[("miou", c, a)] - out[("miou", c, "base")] for c in rule["conditions"]]
                out[("G", a)] = float(np.mean(g))
            out[("G0", "cls")] = out[("miou", ORIGINAL, "cls")] - out[("miou", ORIGINAL, "base")]
            out[("D",)] = out[("G", "cls")] - out[("G", "rand")]
        return out

    point = stats(np.ones(G))
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(int(rule["n_boot"])):
        w = np.bincount(rng.integers(0, G, size=G), minlength=G).astype(float)
        boots.append(stats(w))

    def ci_of(fn):
        return _ci(np.array([fn(b) for b in boots], float))

    res = {"n_images": n_img, "n_sequences": G, "has_fix": has_fix, "conditions": {}, "rule": rule["version"]}
    for c in conds:
        d = {"n": n_img[c]}
        for a in arms:
            d[f"miou_{a}"] = point[("miou", c, a)]
            d[f"seen_{a}"] = point[("seen", c, a)]
            d[f"unseen_{a}"] = point[("unseen", c, a)]
        d["delta_vs_original"] = point[("miou", c, "base")] - point[("miou", ORIGINAL, "base")]
        sf, sf0 = point[("sf", c)], point[("sf0", c)]
        d["sink_frac"], d["sink_frac_original"] = sf, sf0
        d["sink_ratio"] = sf / sf0 if sf0 and np.isfinite(sf0) and sf0 > 0 else (float("inf") if sf and sf > 0 else float("nan"))
        d["sink_diff_ci"] = ci_of(lambda b, c=c: b[("sf", c)] - b[("sf0", c)])
        d["coloc"] = point[("coloc", c)]
        d["coloc_ci"] = ci_of(lambda b, c=c: b[("coloc", c)])
        if has_fix:
            for a in ("cls", "zero", "rand"):
                d[f"gain_{a}"] = point[("miou", c, a)] - point[("miou", c, "base")]
                d[f"gain_{a}_ci"] = ci_of(lambda b, c=c, a=a: b[("miou", c, a)] - b[("miou", c, "base")])
            d["sink_removed"] = 1.0 - point[("sf_fixed", c)] if np.isfinite(point[("sf_fixed", c)]) else float("nan")
        q1 = (c != ORIGINAL and np.isfinite(d["sink_diff_ci"][0]) and d["sink_diff_ci"][0] > 0
              and (d["sink_ratio"] >= rule["sink_ratio_min"]))
        q2 = np.isfinite(d["coloc_ci"][0]) and d["coloc_ci"][0] > 1
        d["q1"], d["q2"] = bool(q1), bool(q2)
        res["conditions"][c] = d
    mech = sum(1 for c in rule["conditions"] if res["conditions"][c]["q1"] and res["conditions"][c]["q2"]) >= 2
    res["mechanism"] = bool(mech)
    if has_fix:
        res["G"] = {"value": point[("G", "cls")], "ci": ci_of(lambda b: b[("G", "cls")])}
        res["G_zero"] = {"value": point[("G", "zero")], "ci": ci_of(lambda b: b[("G", "zero")])}
        res["G_rand"] = {"value": point[("G", "rand")], "ci": ci_of(lambda b: b[("G", "rand")])}
        res["G0"] = {"value": point[("G0", "cls")], "ci": ci_of(lambda b: b[("G0", "cls")])}
        res["D"] = {"value": point[("D",)], "ci": ci_of(lambda b: b[("D",)])}
    if has_fix:
        res["changed"] = {a: float(np.mean([r["arms"][a]["changed"] for r in rows
                                             if a in r["arms"] and "changed" in r["arms"][a]] or [np.nan]))
                          for a in ("cls", "zero", "rand")}
    res["decision"] = decide(res, rule)
    return res


def decide(res: Dict, rule: Dict) -> str:
    if res.get("has_fix"):
        G, G0, D = res["G"], res["G0"], res["D"]
        ok_g = np.isfinite(G["value"]) and G["value"] >= rule["min_gain"]
        ok_0 = np.isfinite(G0["value"]) and G0["value"] >= -rule["max_clean_cost"]
        if ok_g and ok_0:
            if G["ci"][0] > 0 and D["ci"][0] > 0:
                return "VIVA"
            return "GRIGIA"
    if res.get("mechanism"):
        return "MECCANISMO SÌ, CORREZIONE NO"
    return "MORTA"


# ------------------------------------------------------------------ report (short: it is pasted back by hand)
def _f(x, nd=1):
    """Signed number, or n.d."""
    return "n.d." if x is None or not np.isfinite(x) else f"{x:+.{nd}f}"


def _v(x, nd=1):
    return "n.d." if x is None or not np.isfinite(x) else f"{x:.{nd}f}"


def _ci_txt(ci, nd=1, signed=True):
    if not all(np.isfinite(ci)):
        return "n.d."
    return f"[{ci[0]:+.{nd}f}, {ci[1]:+.{nd}f}]" if signed else f"[{ci[0]:.{nd}f}, {ci[1]:.{nd}f}]"


def _times(x, ci=None):
    if x is None or not np.isfinite(x):
        return "n.d."
    return f"×{x:.2f}" + (f" {_ci_txt(ci, 2, signed=False)}" if ci is not None else "")


def to_markdown(res: Dict, calib: Dict, meta: Dict) -> str:
    L = ["# Pozzi sotto shift · primo controllo (esplorativo, fuori dalla preregistrazione)", ""]
    if meta.get("banner"):
        L += [f"**{meta['banner']}**", ""]
    n0 = res["n_images"].get(ORIGINAL, 0)
    L.append(f"Base: {meta.get('base', 'ViT-B su T')} · {n0} immagini di V × {len(res['conditions'])} versioni, "
             f"{res['n_sequences']} sequenze · Cityscape-Adverse: stessa scena, stesse etichette")
    if meta.get("incomplete"):
        L.append(f"DATI INCOMPLETI: {meta['incomplete']}. L'esito vale solo a dati completi.")
    nz = sum(len(v) for v in calib.get("neurons", {}).values())
    sf = calib["sink_fraction"].get(calib["lstar"], calib["sink_fraction"].get(str(calib["lstar"]), float("nan")))
    L.append(f"Blocco misurato l* = {calib['lstar']} (pozzi compaiono al blocco {calib.get('emerge', 'n.d.')}) · "
             f"soglia {meta.get('tau_factor')} × mediana sul pulito (sonde P) · pozzi sul pulito: {100 * float(sf):.2f}% "
             f"dei token · neuroni corretti: {nz} nei blocchi {sorted(int(b) for b in calib.get('neurons', {}))}")
    if meta.get("sizes"):
        L.append("Dimensioni delle immagini: " + ", ".join(f"{c} {v}" for c, v in meta["sizes"].items()))
    L.append("")
    fix = res["has_fix"]
    head = "| versione | mIoU-19 base | viste / non viste | Δ vs originale | pozzi % (×orig.) | errori sui pozzi (×altrove) |"
    sep = "|---|---|---|---|---|---|"
    if fix:
        head += " correzione cls [IC 95%] | controllo casuale |"
        sep += "---|---|"
    L += [head, sep]
    for c, d in res["conditions"].items():
        ratio = "" if c == ORIGINAL else f" ({_times(d['sink_ratio'])})"
        line = (f"| {c} | {_v(d['miou_base'])} | {_v(d['seen_base'])} / {_v(d['unseen_base'])} | "
                f"{'—' if c == ORIGINAL else _f(d['delta_vs_original'])} | {_v(100 * d['sink_frac'], 2)}{ratio} | "
                f"{_times(d['coloc'], d['coloc_ci'])} |")
        if fix:
            line += f" {_f(d['gain_cls'], 2)} {_ci_txt(d['gain_cls_ci'], 2)} | {_f(d['gain_rand'], 2)} |"
        L.append(line)
    L.append("")
    if fix:
        L.append(f"Correzione cls, media delle {len(res['conditions']) - 1} versioni avverse: "
                 f"G = {_f(res['G']['value'], 2)} {_ci_txt(res['G']['ci'], 2)}; sull'originale "
                 f"G0 = {_f(res['G0']['value'], 2)} {_ci_txt(res['G0']['ci'], 2)}; meno il controllo casuale "
                 f"D = {_f(res['D']['value'], 2)} {_ci_txt(res['D']['ci'], 2)}; variante zero "
                 f"{_f(res['G_zero']['value'], 2)} {_ci_txt(res['G_zero']['ci'], 2)}.")
        rem = [res["conditions"][c].get("sink_removed") for c in res["conditions"]]
        rem = [x for x in rem if x is not None and np.isfinite(x)]
        ch = res.get("changed", {})
        extra = (f"; pixel cambiati rispetto alla base: cls {100 * ch['cls']:.2f}%, zero {100 * ch['zero']:.2f}%, "
                 f"casuale {100 * ch['rand']:.2f}%") if all(k in ch for k in ("cls", "zero", "rand")) else ""
        if rem:
            L.append(f"Pozzi tolti dalla correzione cls al blocco l*: {100 * float(np.mean(rem)):.0f}% in media{extra}.")
    else:
        L.append("Correzione non applicata: sul pulito non c'erano pozzi da cui scegliere i neuroni.")
    mech = "confermato" if res["mechanism"] else "non confermato"
    L.append(f"Meccanismo (pozzi che crescono e stanno sugli errori in almeno 2 versioni avverse su 4): {mech}.")
    L.append("")
    L.append(f"ESITO: {res['decision'] if not meta.get('incomplete') else 'nessuno (dati incompleti)'}")
    L.append("")
    L.append("Regola fissata prima dei dati: " + meta.get("rule_text", ""))
    return "\n".join(L) + "\n"
