"""scripts/check_xformers.py on CPU, with stand-ins for xformers' attention: a correct one must pass, wrong ones
(no causal mask, wrong scale, float16 rounding gone wrong) must fail. The real kernels are checked on the GPU by
setup.sh.  python tests/test_check_xformers.py"""
import importlib.util
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("chk", ROOT / "scripts" / "check_xformers.py")
chk = importlib.util.module_from_spec(spec)
spec.loader.exec_module(chk)


def plain(q, k, v, scale, causal, mask=True, s=1.0):
    dt = q.dtype
    q, k, v = (t.float().transpose(1, 2) for t in (q, k, v))
    a = (q @ k.transpose(-1, -2)) * scale * s
    if causal and mask:
        n = a.shape[-1]
        a = a.masked_fill(torch.ones(n, n, dtype=torch.bool).triu(1), float("-inf"))
    return (a.softmax(-1) @ v).transpose(1, 2).to(dt)


def coarse(q, k, v, scale, causal):  # float16 path with a large error
    out = plain(q, k, v, scale, causal)
    return out + 0.05 * out.abs().max() if out.dtype == torch.float16 else out


ok = chk.compare(plain, device="cpu")
assert not chk.failures(ok), chk.failures(ok)
print("correct stand-in passes:", {k: f"{e:.1e}" for k, e in ok.items()})
for name, f in {"no causal mask": lambda *a: plain(*a, mask=False), "wrong scale": lambda *a: plain(*a, s=1.1),
                "float16 off": coarse}.items():
    bad = chk.failures(chk.compare(f, device="cpu"))
    assert bad, f"{name}: not caught"
    print(f"{name}: caught ({bad[0]})")
print("CHECK_XFORMERS TEST OK (stand-ins on CPU, not the real kernels)")
