"""Functional signatures d_j (plan §4, "Firma funzionale").

  d_j = Aggregate({ h_j(p) - h_0(p), c_j(p) - c_0(p) : p in P })

h: internal dense features (same coordinate system for every candidate, since
   all share the base), one tensor [B, N, C] per tapped layer;
c: correlations with the FIXED text embeddings of the source vocabulary,
   [B, T, N].
Per probe we keep a response vector r_j(p); d_j concatenates mean and std of
r_j over P. Projections are fixed Gaussian matrices from a documented seed, so
the descriptor never sees target data, labels or query accuracies.
Signatures are computed offline once per candidate and saved with the probe
manifest hash and vocabulary hash.
"""
from __future__ import annotations

import hashlib
import json
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

PROJ_SEED = 20261105
PROJ_DIM = 16


def vocab_hash(class_names: Sequence[str], templates: Sequence[str] = ()) -> str:
    return hashlib.sha256(json.dumps([list(class_names), list(templates)]).encode()).hexdigest()


def _proj(c: int, k: int, layer: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(PROJ_SEED + 97 * layer + c)
    return torch.randn(c, k, generator=g) / k ** 0.5


@torch.no_grad()
def probe_responses(base: Dict[str, object], cand: Dict[str, object], k: int = PROJ_DIM) -> torch.Tensor:
    """Response vectors [B, D] for one batch, from base and candidate outputs."""
    feats = []
    for li, (h0, hj) in enumerate(zip(base["h"], cand["h"])):
        d = (hj - h0).float()                                 # [B, N, C]
        P = _proj(d.shape[-1], k, li).to(d.device)
        feats.append(d.mean(1) @ P)                            # mean shift, projected  [B, k]
        rel = d.norm(dim=-1) / h0.float().norm(dim=-1).clamp_min(1e-6)
        feats.append(torch.stack([rel.mean(1), rel.std(1)], -1))  # relative magnitude   [B, 2]
        cos = torch.nn.functional.cosine_similarity(hj.float(), h0.float(), dim=-1)
        feats.append(cos.mean(1, keepdim=True))                # [B, 1]
    c0, cj = base["c"].float(), cand["c"].float()             # [B, T, N]
    dc = cj - c0
    feats.append(dc.mean(-1))                                  # per-class mean shift   [B, T]
    feats.append(cj.std(-1) - c0.std(-1))                      # per-class spread shift [B, T]
    agree = (cj.argmax(1) == c0.argmax(1)).float().mean(-1, keepdim=True)
    feats.append(agree)                                        # argmax agreement       [B, 1]
    return torch.cat(feats, -1).cpu()


@torch.no_grad()
def build_signature(extract: Callable[[torch.Tensor], Dict], activate: Callable[[str], None],
                    candidate: str, probe_batches: List[torch.Tensor]) -> Dict[str, np.ndarray]:
    """Run base ('0') and `candidate` on identical probe batches, in fixed order."""
    rs = []
    for x in probe_batches:
        activate("0"); b = extract(x)
        activate(candidate); c = extract(x)
        rs.append(probe_responses(b, c))
    activate("0")
    R = torch.cat(rs, 0).numpy()                               # [|P|, D]
    return {"per_probe": R, "signature": np.concatenate([R.mean(0), R.std(0)])}


def save_signatures(path: str, sigs: Dict[str, Dict[str, np.ndarray]], meta: Dict):
    arrays = {}
    for c, s in sigs.items():
        arrays[f"{c}__signature"] = s["signature"]
        arrays[f"{c}__per_probe"] = s["per_probe"]
    np.savez_compressed(path, **arrays)
    with open(path.replace(".npz", "") + "_meta.json", "w") as f:
        json.dump({"proj_seed": PROJ_SEED, "proj_dim": PROJ_DIM, "candidates": sorted(sigs), **meta}, f, indent=1)


# =====================================================================================================
# Readout signatures (preregistration of 2026-12-06, sections 3.2-3.4)
#
#   m_Omega(theta) = mean_{u in Omega} [ z_c(u; theta) - z_k(u; theta) ]
#   E(alpha)       = m_Omega(theta + alpha D) - m_Omega(theta)             (measured: forward passes)
#   J              = < grad_theta m_Omega(theta), D >                      (derivative: one backward per readout)
#
# z = logit of S²-Corr's final per-pixel score (s2corr_bridge.readout_logits: 1 - p from the window logits,
# not by subtraction, so z keeps float32 precision where p is close to 1). theta = base weights of the LoRA
# layers (visual q/v projections). D = B A * scale. J is computed per transformer block (J_b) and the
# total is their sum (additivity). Every quantity here is computed in eval mode, fp32 without TF32
# (s2corr_bridge.exact_fp32, enforced before each readout), on the full-resolution output.
# =====================================================================================================
from dataclasses import dataclass  # noqa: E402

from .adapters import block_of  # noqa: E402


@dataclass
class Slot:
    """One readout: class c against competitor k on a set of pixels (flat indices of the HxW map)."""
    pair: int          # index of the pair in the frozen pair list
    region: int        # 0 interior, 1 boundary, 2 background (or the random group of the same size)
    c: int
    k: int
    idx: torch.Tensor  # long, on the model device


def make_slots(regions: Dict[int, Dict[str, np.ndarray]], pairs, region_names, device) -> List[Slot]:
    """Slots of the non-empty regions, in (pair, region) order. regions: {c: {name: HxW bool}}."""
    out = []
    for pi, (c, k) in enumerate(pairs):
        regs = regions.get(c)
        if regs is None:
            continue
        for ri, r in enumerate(region_names):
            m = regs[r]
            if m.any():
                out.append(Slot(pi, ri, int(c), int(k),
                                torch.from_numpy(np.flatnonzero(m.ravel())).long().to(device)))
    return out


def readout_vector(z: torch.Tensor, slots: List[Slot]) -> torch.Tensor:
    """[len(slots)] readouts from logits z [C, H, W] (differentiable)."""
    flat = z.reshape(z.shape[0], -1)
    if not slots:
        return z.new_zeros(0)
    return torch.stack([(flat[s.c, s.idx] - flat[s.k, s.idx]).mean() for s in slots])


def _readouts_now(model, img, slot_groups, grad: bool = False, old_readout: bool = False):
    """Readouts of the current weights. old_readout=True computes z = logit(p) with 1 - p by subtraction,
    as before 2026-12-09 (only for the diagnosis of the pilot's code check)."""
    from . import s2corr_bridge as B
    B.require_exact_fp32()          # every E, J and central difference passes here
    z = B.readout_logits(model, img, grad=grad, with_old=old_readout)
    if old_readout:
        z = z[1]
    return [readout_vector(z, sl) for sl in slot_groups]


def measure_E(model, bank, img, slot_groups, configs) -> Tuple[List[np.ndarray], Dict[str, List[np.ndarray]]]:
    """Base readouts and E for each configuration.

    configs: {name: (candidate, alpha, blocks)} with blocks None = whole adapter.
    Returns (m0 per slot group, {name: E per slot group}); one forward pass per configuration + one for the base."""
    with torch.no_grad():
        bank.activate(None)
        m0 = [v.double().cpu().numpy() for v in _readouts_now(model, img, slot_groups)]
        E = {}
        for name, (cand, alpha, blocks) in configs.items():
            bank.activate_scaled(cand, alpha, blocks)
            m = [v.double().cpu().numpy() for v in _readouts_now(model, img, slot_groups)]
            E[name] = [mm - b for mm, b in zip(m, m0)]
        bank.activate(None)
    return m0, E


def correction_stacks(bank, candidates: Sequence[str]) -> Dict[str, torch.Tensor]:
    """{layer: [n_candidates, out, in]} effective corrections D, computed once per run."""
    with torch.no_grad():
        return {n: torch.stack([bank.correction(c, n) for c in candidates]) for n in sorted(bank.layers)}


def sensitivity_J(model, bank, img, slots: List[Slot], dstacks: Dict[str, torch.Tensor],
                  at: Optional[Tuple[str, float]] = None, old_readout: bool = False) -> Tuple[np.ndarray, np.ndarray]:
    """J per slot, candidate and block: [n_slots, n_candidates, n_blocks] (float64), and the readouts.

    The gradient of each readout with respect to the base weights of the LoRA layers is taken with
    one backward pass (graph retained between readouts); J_b = <grad_b, D_b> for every candidate in
    `dstacks` at once. `at` = (candidate, alpha) takes the gradient at theta + alpha D instead of theta
    (block test); by default at the base."""
    blocks = bank.blocks()
    bidx = {b: i for i, b in enumerate(blocks)}
    origs = bank.originals()
    names = sorted(origs)
    n_c = next(iter(dstacks.values())).shape[0] if dstacks else 0
    out = np.zeros((len(slots), n_c, len(blocks)), np.float64)
    saved = {n: p.requires_grad for n, p in origs.items()}
    try:
        for p in origs.values():
            p.requires_grad_(True)
        if at is None:
            bank.activate(None)
        else:
            bank.activate_scaled(at[0], at[1], None)
        with torch.enable_grad():
            m = _readouts_now(model, img, [slots], grad=True, old_readout=old_readout)[0]
            for s in range(len(slots)):
                gs = torch.autograd.grad(m[s], [origs[n] for n in names], retain_graph=s < len(slots) - 1,
                                         allow_unused=True)
                for n, g in zip(names, gs):
                    if g is None:
                        continue
                    v = torch.einsum("coi,oi->c", dstacks[n].to(g.dtype), g)
                    out[s, :, bidx[block_of(n)]] += v.double().cpu().numpy()
        mv = m.detach().double().cpu().numpy()
    finally:
        for n, p in origs.items():
            p.requires_grad_(saved[n])
            p.grad = None
        bank.activate(None)
    return out, mv


def central_difference(model, bank, img, slots: List[Slot], candidate: str, block: int, eps: float) -> np.ndarray:
    """(m(theta + eps D_b) - m(theta - eps D_b)) / (2 eps) per slot: the code check of J_b."""
    with torch.no_grad():
        bank.activate_scaled(candidate, eps, [block])
        plus = _readouts_now(model, img, [slots])[0].double().cpu().numpy()
        bank.activate_scaled(candidate, -eps, [block])
        minus = _readouts_now(model, img, [slots])[0].double().cpu().numpy()
        bank.activate(None)
    return (plus - minus) / (2 * eps)


def scatter_slots(values: np.ndarray, slots: List[Slot], n_pairs: int, n_regions: int, fill=np.nan) -> np.ndarray:
    """Place per-slot values (first axis) into an array [n_pairs, n_regions, ...] (NaN where no slot)."""
    values = np.asarray(values)
    out = np.full((n_pairs, n_regions) + values.shape[1:], fill, dtype=np.float64)
    for i, s in enumerate(slots):
        out[s.pair, s.region] = values[i]
    return out
