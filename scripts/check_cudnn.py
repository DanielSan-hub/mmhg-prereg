#!/usr/bin/env python
"""cuDNN on the GPU: setup.sh runs this right after installing torch.

The torch 2.0.0 wheels ship cuDNN 8 and NVRTC, but NVRTC only under a versioned name: libnvrtc-<hash>.so.11.2 in
torch/lib (cu118 wheel) or libnvrtc.so.11.2 in nvidia/cuda_nvrtc/lib (PyPI wheel). When cuDNN tries its
runtime-compiled kernels, as in benchmark mode (S²-Corr's config sets CUDNN_BENCHMARK: true), it opens "libnvrtc.so"
by that exact name, does not find it, and torch 2.0.0 aborts at the first convolution:
  Could not load library libcudnn_cnn_infer.so.8. Error: libnvrtc.so: cannot open shared object file
(pytorch/pytorch#97041, worked around in torch 2.0.1 by #98644; seen on the RTX 3090 on 2026-12-08).
The fix needs no sudo: a libnvrtc.so link, next to the cuDNN libraries, to the NVRTC that torch ships.

  python scripts/check_cudnn.py --link   create the link if it is missing; print the cuDNN folder on stdout
  python scripts/check_cudnn.py          convolutions of the shapes S²-Corr uses, forward and backward, with
                                         cudnn.benchmark on, in float32 and float16, against the same convolutions
                                         computed without cuDNN
"""
import argparse
import glob
import os
import sys

TOL = {"float32": 1e-2, "float16": 2e-2}  # largest |difference| / largest |value|; cuDNN uses TF32 on Ampere


def say(*a):
    print(*a, file=sys.stderr)


def find_libs(torch_dir: str):
    """(folder of libcudnn_cnn_infer.so.8, NVRTC file torch ships) for a big (cu118) or PyPI (nvidia-*) wheel."""
    site = os.path.dirname(torch_dir)
    cudnn = sorted(glob.glob(os.path.join(torch_dir, "lib", "libcudnn_cnn_infer.so*")) +
                   glob.glob(os.path.join(site, "nvidia", "cudnn", "lib", "libcudnn_cnn_infer.so*")))
    nvrtc = [p for p in sorted(glob.glob(os.path.join(torch_dir, "lib", "libnvrtc-*.so*")) +
                               glob.glob(os.path.join(site, "nvidia", "cuda_nvrtc", "lib", "libnvrtc.so.*")))
             if "builtins" not in os.path.basename(p)]
    return (os.path.dirname(cudnn[0]) if cudnn else None), (nvrtc[0] if nvrtc else None)


def link(torch_dir: str) -> str:
    cdir, nvrtc = find_libs(torch_dir)
    if cdir is None:
        say("cuDNN is not inside the venv (system cuDNN?): no link needed")
        return ""
    dst = os.path.join(cdir, "libnvrtc.so")
    if os.path.islink(dst) and not os.path.exists(dst):
        say(f"{dst} was a broken link: replaced")
        os.remove(dst)
    if os.path.lexists(dst):
        say(f"libnvrtc.so already present: {dst} -> {os.path.realpath(dst)}")
    elif nvrtc is None:
        sys.exit(f"cuDNN in {cdir} but no NVRTC shipped with torch: cannot create libnvrtc.so")
    else:
        os.symlink(os.path.relpath(nvrtc, cdir), dst)
        say(f"created {dst} -> {os.path.relpath(nvrtc, cdir)}")
    return cdir


def rel(a, b):
    return float((a.float() - b.float()).abs().max() / b.float().abs().max().clamp_min(1e-12))


def compare(device="cuda", seed=0, dtypes=("float32", "float16")):
    """Relative differences between cuDNN and the plain CUDA kernels, forward and input gradient."""
    import torch
    import torch.nn.functional as F
    g = torch.Generator(device="cpu").manual_seed(seed)
    r = lambda *s: torch.randn(*s, generator=g)  # noqa: E731
    cases = {  # (function, input, weight, kwargs): S²-Corr's patch embedding, a 3x3 head conv, a decoder upsampling
        "patch 16x16/16": (F.conv2d, r(1, 3, 512, 512), r(768, 3, 16, 16) * 0.02, dict(stride=16)),
        "conv 3x3": (F.conv2d, r(2, 128, 64, 64), r(128, 128, 3, 3) * 0.03, dict(padding=1)),
        "transposed 2x2/2": (F.conv_transpose2d, r(2, 128, 32, 32), r(128, 64, 2, 2) * 0.05, dict(stride=2)),
    }
    out = {}
    for dtype in dtypes:
        dt = getattr(torch, dtype)
        for name, (fn, x, w, kw) in cases.items():
            res = {}
            for use_cudnn in (True, False):
                torch.backends.cudnn.enabled = use_cudnn
                torch.backends.cudnn.benchmark = use_cudnn
                xi = x.to(device, dt).requires_grad_(True)
                y = fn(xi, w.to(device, dt), **kw)
                y.backward(torch.ones_like(y))
                if device == "cuda":
                    torch.cuda.synchronize()
                res[use_cudnn] = (y.detach(), xi.grad.detach())
            torch.backends.cudnn.enabled = True
            out[f"{name}, {dtype}"] = max(rel(res[True][0], res[False][0]), rel(res[True][1], res[False][1]))
    return out


def failures(errs):
    return [f"{k}: {e:.1e} > {TOL[k.rsplit(', ', 1)[1]]:.0e}" for k, e in errs.items()
            if not e <= TOL[k.rsplit(', ', 1)[1]]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--link", action="store_true")
    a = ap.parse_args()
    import torch
    torch_dir = os.path.dirname(torch.__file__)
    if a.link:
        print(link(torch_dir))
        return
    if not torch.cuda.is_available():
        sys.exit("no GPU visible to torch")
    print(f"cuDNN {torch.backends.cudnn.version()} on {torch.cuda.get_device_name(0)}")
    errs = compare()  # a missing libnvrtc.so aborts the process here (exit code 134)
    for k, e in errs.items():
        print(f"  {k:28s} cuDNN vs plain CUDA kernels: {e:.1e} of the largest value")
    bad = failures(errs)
    if bad:
        sys.exit("cuDNN convolutions differ from the plain kernels: " + "; ".join(bad))
    print("cuDNN convolutions run (benchmark mode, forward and backward) and match the plain kernels")


if __name__ == "__main__":
    main()
