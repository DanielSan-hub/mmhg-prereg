#!/usr/bin/env python
"""xformers for EVA02-CLIP-B-16, checked on the GPU (setup.sh runs this).

S²-Corr's model config (model_configs/EVA02-CLIP-B-16.json) sets "xattn": true in both CLIP towers, so the official
code computes attention with xformers.ops.memory_efficient_attention; without xformers it stops with
'NoneType' object has no attribute 'memory_efficient_attention'. S²-Corr's requirements.txt does not list it.

Checks:
  1. xformers imports and was built for the installed torch (xformers/cpp_lib.json);
  2. its attention gives the numbers of the plain formula softmax(q k^T * scale) v (computed in float64), with the
     shapes and options of the two towers: vision, 1025 tokens (512 x 512 input, 16 px patches, plus the class token),
     12 heads, no mask; text, 77 tokens, 8 heads, causal mask, 19 prompts. In float32, forward and gradients (the J
     readouts differentiate through it), and in float16 (inference runs under autocast).
Exit code 1 if anything fails.
"""
import json
import sys
from pathlib import Path

import torch

# largest |difference| / largest |reference value| allowed
TOL = {"float32": 1e-4, "float32 gradients": 1e-3, "float16": 1e-2}
CASES = {"vision": dict(b=1, n=1025, h=12, d=64, causal=False), "text": dict(b=19, n=77, h=8, d=64, causal=True)}


def reference(q, k, v, scale, causal):
    """q, k, v: (batch, tokens, heads, dim), as xformers takes them. Computed in float64."""
    q, k, v = (t.double().transpose(1, 2) for t in (q, k, v))
    a = (q @ k.transpose(-1, -2)) * scale
    if causal:
        n = a.shape[-1]
        a = a.masked_fill(torch.ones(n, n, dtype=torch.bool, device=a.device).triu(1), float("-inf"))
    return (a.softmax(-1) @ v).transpose(1, 2)


def xformers_attention(q, k, v, scale, causal):
    """As EVA-CLIP calls it (transformer.py / eva_vit_model.py, xattn branch)."""
    import xformers.ops as xops
    return xops.memory_efficient_attention(q, k, v, scale=scale,
                                           attn_bias=xops.LowerTriangularMask() if causal else None)


def rel(x, ref):
    return float((x.double() - ref).abs().max() / ref.abs().max().clamp_min(1e-12))


def compare(attn, device="cuda", seed=0):
    """Relative errors of attn() against the float64 formula, for every case and precision."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    errs = {}
    for name, c in CASES.items():
        shape = (c["b"], c["n"], c["h"], c["d"])
        scale = c["d"] ** -0.5
        q, k, v = (torch.randn(shape, generator=g).to(device) for _ in range(3))
        w = torch.randn(shape, generator=g).to(device)
        ref = reference(q, k, v, scale, c["causal"])
        # float32 forward and gradients
        qs, ks, vs = (t.clone().requires_grad_(True) for t in (q, k, v))
        out = attn(qs, ks, vs, scale, c["causal"])
        errs[f"{name}, float32"] = rel(out, ref)
        (out * w).sum().backward()
        q64, k64, v64 = (t.double().clone().requires_grad_(True) for t in (q, k, v))
        (reference(q64, k64, v64, scale, c["causal"]) * w.double()).sum().backward()
        errs[f"{name}, float32 gradients"] = max(rel(a.grad, b.grad) for a, b in ((qs, q64), (ks, k64), (vs, v64)))
        # float16 forward
        with torch.no_grad():
            out16 = attn(q.half(), k.half(), v.half(), scale, c["causal"])
        errs[f"{name}, float16"] = rel(out16, ref)
    return errs


def failures(errs):
    return [f"{k}: {e:.2e} > {TOL[k.split(', ', 1)[1]]:.0e}" for k, e in errs.items() if not e <= TOL[k.split(', ', 1)[1]]]


def main():
    try:
        import xformers
        import xformers.ops  # noqa: F401
    except Exception as e:  # noqa: BLE001
        sys.exit(f"xformers does not import: {e!r}")
    info = Path(xformers.__file__).parent / "cpp_lib.json"
    built = json.loads(info.read_text())["version"]["torch"] if info.exists() else "unknown"
    print(f"xformers {xformers.__version__}, built for torch {built}; installed torch {torch.__version__}")
    if built not in (torch.__version__, "unknown"):
        sys.exit("xformers was built for another torch: its CUDA kernels will not load")
    if not torch.cuda.is_available():
        sys.exit("no GPU visible to torch")
    try:
        errs = compare(xformers_attention)
    except Exception as e:  # noqa: BLE001
        sys.exit(f"xformers attention fails on {torch.cuda.get_device_name(0)}: {e!r}")
    for k, e in errs.items():
        print(f"  {k:28s} difference from the plain formula: {e:.1e} of the largest value")
    bad = failures(errs)
    if bad:
        sys.exit("xformers attention differs from the plain formula: " + "; ".join(bad))
    print("xformers attention matches the plain formula (float32 forward and gradients, float16)")


if __name__ == "__main__":
    main()
