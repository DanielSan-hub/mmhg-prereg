"""LoRA library installed as weight parametrizations (phase d).

Why parametrizations and not module wrappers: the EVA-CLIP attention used by
S²-Corr calls `F.linear(input=x, weight=self.q_proj.weight, bias=self.q_bias)`
(eva_vit_model.py, Attention.forward and ss_attn). It never calls
`self.q_proj(x)`, so a wrapper module around q_proj would be silently skipped.
A parametrization on `.weight` is honoured by every access path.

Several candidates share the same parametrization; exactly one (or none) is
active. With no active candidate the parametrization returns the original
tensor object, so candidate '0' is bit-identical to the base.

A *mixture* is a named weighted sum of trained candidates, W + sum_k w_k B_k A_k
(`define_mixture`): {c: 0.5} is the interpolation half-way between the base and
candidate c, equal weights 1/K give the uniform fusion of K updates (baseline
B2 of the plan). Mixtures are evaluation-only and never trained. The path of a
single active candidate is unchanged by this feature.

Per-block activation with a strength (preregistration of 2026-12-06): `activate_scaled(c, alpha, blocks)`
sets W + alpha * D_c only on the layers of the chosen transformer blocks (None = all blocks), the
others stay at W. D_c = B A * (alpha_lora / rank) is the effective correction of candidate c, the
same tensor the single-candidate path adds. alpha = 1 on all blocks gives exactly the
single-candidate output (same operations). `originals()` exposes the base weights so that the
gradient of a readout with respect to them can be taken (sensitivity J = <grad m, D>).

Load the base checkpoint BEFORE `install`: parametrize renames the weight to
`parametrizations.weight.original` in the model state_dict. Candidate weights
are saved/loaded separately with `save_candidate` / `load_candidate`.
"""
from __future__ import annotations

import hashlib
import math
import re
from typing import Dict, Iterable, List, Optional, Tuple, Union

import torch
from torch import nn
from torch.nn.utils import parametrize

S2CORR_EVA_TARGETS = r"(^|\.)visual\.blocks\.\d+\.attn\.(q_proj|v_proj)$"
_BLOCK_RE = re.compile(r"(?:^|\.)blocks\.(\d+)\.")


def block_of(layer_name: str) -> int:
    """Index of the transformer block that holds a LoRA layer (e.g. ...visual.blocks.7.attn.q_proj -> 7)."""
    m = _BLOCK_RE.search(layer_name)
    if m is None:
        raise ValueError(f"no block index in layer name {layer_name!r}")
    return int(m.group(1))


class MultiLoRA(nn.Module):
    def __init__(self, out_f: int, in_f: int, rank: int, alpha: float, candidates: Iterable[str]):
        super().__init__()
        self.rank, self.scale = rank, alpha / rank
        self.A = nn.ParameterDict()
        self.B = nn.ParameterDict()
        for c in candidates:
            self.add(c, out_f, in_f)
        # None (no-op), a candidate id, or a mixture ((candidate, weight), ...)
        self.active: Union[None, str, Tuple[Tuple[str, float], ...]] = None

    def add(self, c: str, out_f: int, in_f: int):
        a = torch.empty(self.rank, in_f)
        nn.init.kaiming_uniform_(a, a=math.sqrt(5))
        self.A[c] = nn.Parameter(a)
        self.B[c] = nn.Parameter(torch.zeros(out_f, self.rank))

    def forward(self, W: torch.Tensor) -> torch.Tensor:
        if self.active is None:
            return W  # exact no-op: same tensor
        c = self.active
        if isinstance(c, str):
            return W + (self.B[c] @ self.A[c]).to(W.dtype) * self.scale
        delta = None                                   # mixture: weighted sum of low-rank updates
        for name, w in c:
            d = (self.B[name] @ self.A[name]) * w
            delta = d if delta is None else delta + d
        return W + delta.to(W.dtype) * self.scale


class AdapterBank:
    """Install / activate / remove a library of LoRA candidates on a model."""

    def __init__(self, model: nn.Module, candidates: List[str], rank: int = 4, alpha: float = 4.0,
                 target_regex: str = S2CORR_EVA_TARGETS):
        if "0" in candidates:
            raise ValueError("'0' is reserved for the no-op candidate")
        self.model, self.candidates, self.rank, self.alpha = model, list(candidates), rank, alpha
        self.target_regex = target_regex
        self.layers: Dict[str, MultiLoRA] = {}
        self.modules: Dict[str, nn.Module] = {}
        self.mixtures: Dict[str, Tuple[Tuple[str, float], ...]] = {}
        self._installed = False

    def install(self, freeze_all: bool = True) -> List[str]:
        pat = re.compile(self.target_regex)
        targets = [(n, m) for n, m in self.model.named_modules()
                   if pat.search(n) and isinstance(getattr(m, "weight", None), torch.Tensor) and m.weight.dim() == 2]
        if not targets:
            raise RuntimeError(f"no module matches {self.target_regex!r}: check names against the real model")
        if freeze_all:
            for p in self.model.parameters():
                p.requires_grad_(False)
        for name, mod in targets:
            out_f, in_f = mod.weight.shape
            lora = MultiLoRA(out_f, in_f, self.rank, self.alpha, self.candidates).to(mod.weight.device)
            parametrize.register_parametrization(mod, "weight", lora, unsafe=True)
            self.layers[name] = lora
            self.modules[name] = mod
        self._installed = True
        self.activate(None)
        return [n for n, _ in targets]

    def define_mixture(self, name: str, weights: Dict[str, float]):
        """Register `name` as the weighted sum of trained candidates (evaluation only)."""
        if name == "0" or name in self.candidates or name in self.mixtures:
            raise ValueError(f"mixture name {name!r} is already in use")
        if not weights:
            raise ValueError("a mixture needs at least one component")
        for c in weights:
            if c not in self.candidates:
                raise KeyError(c)
        self.mixtures[name] = tuple(sorted((str(c), float(w)) for c, w in weights.items()))

    def activate(self, candidate: Optional[str]):
        if candidate in ("0", None):
            candidate = None
        elif candidate in self.mixtures:
            candidate = self.mixtures[candidate]
        elif candidate not in self.candidates:
            raise KeyError(candidate)
        for l in self.layers.values():
            l.active = candidate

    def reinit(self, candidate: str, seed: int):
        """Deterministic init of one candidate, independent of the global RNG and of how many
        candidates the bank holds: A ~ U(-1/sqrt(in), 1/sqrt(in)) (what kaiming_uniform_(a=sqrt(5))
        draws), B = 0. Used for seed replicas, whose init must not coincide with another candidate's."""
        for n in sorted(self.layers):
            l = self.layers[n]
            g = torch.Generator().manual_seed(int(hashlib.sha256(f"{candidate}|{seed}|{n}".encode()).hexdigest()[:15], 16))
            a = l.A[candidate]
            bound = 1.0 / math.sqrt(a.shape[1])
            a.data.copy_(((torch.rand(a.shape, generator=g) * 2 - 1) * bound).to(a.device, a.dtype))
            l.B[candidate].data.zero_()

    # ------------------------------------------------------------------ per-block activation (prereg)
    def blocks(self) -> List[int]:
        return sorted({block_of(n) for n in self.layers})

    def layers_of_block(self, b: int) -> List[str]:
        return sorted(n for n in self.layers if block_of(n) == b)

    def activate_scaled(self, candidate: Optional[str], alpha: float = 1.0, blocks: Optional[Iterable[int]] = None,
                        skip_blocks: Iterable[int] = ()):
        """W + alpha * D_candidate on the layers of `blocks` (None = every block) minus `skip_blocks`;
        W elsewhere. alpha may be negative (central differences). candidate None/'0' = base everywhere."""
        if candidate in ("0", None):
            self.activate(None)
            return
        if candidate not in self.candidates:
            raise KeyError(candidate)
        keep = None if blocks is None else {int(b) for b in blocks}
        skip = {int(b) for b in skip_blocks}
        spec = ((candidate, float(alpha)),)
        for n, l in self.layers.items():
            b = block_of(n)
            on = (keep is None or b in keep) and b not in skip and float(alpha) != 0.0
            l.active = spec if on else None

    @torch.no_grad()
    def correction(self, candidate: str, layer: str) -> torch.Tensor:
        """Effective correction D of `candidate` on one layer: B A * scale (what activate adds at alpha = 1)."""
        l = self.layers[layer]
        return (l.B[candidate] @ l.A[candidate]) * l.scale

    @torch.no_grad()
    def block_norms(self, candidate: str) -> Dict[int, float]:
        """Frobenius norm of D restricted to each block (q and v projections together)."""
        out: Dict[int, float] = {}
        for n in self.layers:
            b = block_of(n)
            out[b] = out.get(b, 0.0) + float(self.correction(candidate, n).double().pow(2).sum())
        return {b: v ** 0.5 for b, v in sorted(out.items())}

    def originals(self) -> Dict[str, torch.Tensor]:
        """Base weights W of every LoRA layer (the tensors the parametrization starts from)."""
        return {n: self.modules[n].parametrizations.weight.original for n in sorted(self.layers)}

    @property
    def active(self) -> Optional[str]:
        vals = {l.active for l in self.layers.values()}
        assert len(vals) == 1, "inconsistent active candidate across layers (per-block activation in use?)"
        return vals.pop()

    def trainable(self, candidate: str) -> List[nn.Parameter]:
        ps = []
        for l in self.layers.values():
            for c in self.candidates:
                req = c == candidate
                l.A[c].requires_grad_(req); l.B[c].requires_grad_(req)
            ps += [l.A[candidate], l.B[candidate]]
        return ps

    def candidate_state(self, candidate: str) -> Dict[str, torch.Tensor]:
        sd = {}
        for n, l in self.layers.items():
            sd[f"{n}.A"] = l.A[candidate].detach().cpu().clone()
            sd[f"{n}.B"] = l.B[candidate].detach().cpu().clone()
        return sd

    def save_candidate(self, candidate: str, path: str, meta: Optional[Dict] = None) -> str:
        sd = self.candidate_state(candidate)
        torch.save({"state": sd, "meta": {"rank": self.rank, "alpha": self.alpha, **(meta or {})}}, path)
        return state_hash(sd)

    def load_candidate(self, candidate: str, path: str) -> str:
        blob = torch.load(path, map_location="cpu")
        sd = blob["state"]
        for n, l in self.layers.items():
            l.A[candidate].data.copy_(sd[f"{n}.A"]); l.B[candidate].data.copy_(sd[f"{n}.B"])
        return state_hash(sd)

    def weight_stats(self, candidate: str) -> torch.Tensor:
        """Per-layer statistics of ΔW = B A · scale (descriptor for baseline B6)."""
        feats = []
        for l in self.layers.values():
            dw = (l.B[candidate] @ l.A[candidate]).detach() * l.scale
            s = torch.linalg.svdvals(dw.float())[: self.rank]
            feats += [dw.norm(), dw.abs().mean(), dw.std(), *s]
        return torch.stack([f.float() for f in feats]).cpu()

    def remove(self):
        for n, mod in self.model.named_modules():
            if n in self.layers:
                parametrize.remove_parametrizations(mod, "weight", leave_parametrized=False)
        self.layers.clear()
        self.modules.clear()
        self._installed = False

    def n_params(self, candidate: str) -> int:
        return sum(l.A[candidate].numel() + l.B[candidate].numel() for l in self.layers.values())


def state_hash(sd: Dict[str, torch.Tensor]) -> str:
    h = hashlib.sha256()
    for k in sorted(sd):
        h.update(k.encode()); h.update(sd[k].float().numpy().tobytes())
    return h.hexdigest()


def mixture_hash(weights: Dict[str, float], component_hashes: Dict[str, str]) -> str:
    """Identity of a mixture: its weights and the hashes of the candidates it combines."""
    spec = sorted((str(c), float(w), component_hashes[c]) for c, w in weights.items())
    return hashlib.sha256(repr(spec).encode()).hexdigest()
