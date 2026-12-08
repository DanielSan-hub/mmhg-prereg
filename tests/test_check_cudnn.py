"""scripts/check_cudnn.py without a GPU: the libnvrtc.so link on fake layouts of the two kinds of torch 2.0.0 wheel,
and the convolution comparison on CPU in float32 (on the GPU setup.sh runs it with cuDNN, float32 and float16).
    python tests/test_check_cudnn.py [/tmp/check_cudnn_test]"""
import importlib.util
import os
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("chk", ROOT / "scripts" / "check_cudnn.py")
chk = importlib.util.module_from_spec(spec)
spec.loader.exec_module(chk)


def touch(*paths):
    for p in paths:
        Path(p).parent.mkdir(parents=True, exist_ok=True)
        Path(p).write_bytes(b"\x7fELF fake")


base = Path(sys.argv[1] if len(sys.argv) > 1 else "/tmp/check_cudnn_test")
shutil.rmtree(base, ignore_errors=True)

# 1. cu118 wheel from download.pytorch.org: everything in torch/lib, NVRTC renamed with a hash
t = base / "big" / "site-packages" / "torch"
touch(t / "lib/libcudnn_cnn_infer.so.8", t / "lib/libnvrtc-672ee683.so.11.2", t / "lib/libnvrtc-builtins.so.11.8")
d = chk.link(str(t))
assert d == str(t / "lib") and os.readlink(t / "lib/libnvrtc.so") == "libnvrtc-672ee683.so.11.2", (d, os.readlink(t / "lib/libnvrtc.so"))
assert chk.link(str(t)) == d  # second run: nothing to do
print("cu118 wheel: torch/lib/libnvrtc.so ->", os.readlink(t / "lib/libnvrtc.so"))

# 2. PyPI wheel: cuDNN and NVRTC in nvidia/* packages
s = base / "pypi" / "site-packages"
touch(s / "torch/lib/libtorch_cuda.so", s / "nvidia/cudnn/lib/libcudnn_cnn_infer.so.8",
      s / "nvidia/cuda_nvrtc/lib/libnvrtc.so.11.2", s / "nvidia/cuda_nvrtc/lib/libnvrtc-builtins.so.11.7")
d = chk.link(str(s / "torch"))
lk = s / "nvidia/cudnn/lib/libnvrtc.so"
assert d == str(s / "nvidia/cudnn/lib") and lk.resolve() == (s / "nvidia/cuda_nvrtc/lib/libnvrtc.so.11.2").resolve()
print("PyPI wheel: nvidia/cudnn/lib/libnvrtc.so ->", os.readlink(lk))

# 3. no cuDNN in the venv
touch(base / "sys/site-packages/torch/lib/libtorch_cuda.so")
assert chk.link(str(base / "sys/site-packages/torch")) == ""
# 4. NVRTC missing from the wheel: a broken link is removed, then it stops (setup.sh installs NVRTC from PyPI and reruns)
os.remove(t / "lib/libnvrtc-672ee683.so.11.2")
try:
    chk.link(str(t)); raise AssertionError("missing NVRTC not caught")
except SystemExit as e:
    print("missing NVRTC stops:", e)
assert not os.path.lexists(t / "lib/libnvrtc.so")
# 5. ... and after `uv pip install nvidia-cuda-nvrtc-cu11` the link goes to that package
touch(t.parent / "nvidia/cuda_nvrtc/lib/libnvrtc.so.11.2")
chk.link(str(t))
assert (t / "lib/libnvrtc.so").resolve() == (t.parent / "nvidia/cuda_nvrtc/lib/libnvrtc.so.11.2").resolve()
print("cu118 wheel + PyPI NVRTC: torch/lib/libnvrtc.so ->", os.readlink(t / "lib/libnvrtc.so"))

errs = chk.compare(device="cpu", dtypes=("float32",))
assert not chk.failures(errs), errs
print("comparison code runs on CPU:", {k: f"{v:.0e}" for k, v in errs.items()})
print("CHECK_CUDNN TEST OK (fake layouts and CPU; the GPU part runs in setup.sh)")
