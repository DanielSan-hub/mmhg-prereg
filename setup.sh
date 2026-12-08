#!/usr/bin/env bash
# MMHG: preparazione una tantum su Linux con GPU NVIDIA. Si può rilanciare: rifà solo ciò che manca.
#
#   ./setup.sh                          dati, pesi e run in ./work (dentro questa cartella)
#   MMHG_HOME=/disco/grande ./setup.sh  altrove (servono circa 60 GB liberi)
#
# Installa: Python 3.10 (con uv, in un ambiente separato), torch 2.0.0+cu118, S²-Corr al commit del piano,
# Detectron2 (solo operatori CPU: S²-Corr non usa i suoi kernel CUDA), i pesi EVA02-CLIP-B-16.
# Scrive mmhg.env, che ./mmhg.sh legge. Non scarica Cityscapes: lo fa ./mmhg.sh dati.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MMHG_HOME="${MMHG_HOME:-$HERE/work}"
S2CORR_COMMIT=eb5802df237b8d677405df4586145f8215f33c54
D2_COMMIT=247691a1c292654867deb35cabb27f18d75a1363
VENV="$MMHG_HOME/venv"
PY="$VENV/bin/python"
S2CORR="$MMHG_HOME/s2_corr"
D2SRC="$MMHG_HOME/src/detectron2"

say() { printf '\n== %s\n' "$*"; }
die() { printf '\nERRORE: %s\n' "$*" >&2; exit 1; }

mkdir -p "$MMHG_HOME"/{data,weights,wheels,manifests,runs,logs,src}
exec > >(tee -a "$MMHG_HOME/logs/setup_$(date +%Y%m%d_%H%M%S).log") 2>&1

# ------------------------------------------------------------------ 1. macchina
say "1/8 Controllo GPU, driver, disco e compilatore"
command -v nvidia-smi >/dev/null || die "nvidia-smi non trovato: serve una GPU NVIDIA con il driver installato."
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader || die "nvidia-smi non risponde."
mem=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1 | tr -d ' ')
drv=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1 | cut -d. -f1)
cc=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -1 | tr -d ' ' || true)
[ "${mem:-0}" -ge 20000 ] || echo "ATTENZIONE: la GPU ha ${mem} MiB; il piano assume circa 24 GB. Le run potrebbero non entrare in memoria."
[ "${drv:-0}" -ge 450 ] || die "driver NVIDIA ${drv}: troppo vecchio per CUDA 11.8 (serve almeno la serie 450, meglio 520 o più)."
if [ -n "$cc" ] && [ "${cc%%.*}" -ge 10 ] && [ "${MMHG_ALLOW_NEW_GPU:-0}" != 1 ]; then
  die "GPU con compute capability $cc: torch 2.0.0 (quello di S²-Corr) non la supporta. Scrivimi prima di andare avanti."
fi
free_gb=$(df -Pk "$MMHG_HOME" | awk 'NR==2 {print int($4/1048576)}')
[ "$free_gb" -ge 40 ] || echo "ATTENZIONE: $free_gb GB liberi in $MMHG_HOME; ne servono circa 60 (Cityscapes, pesi, run)."
command -v git >/dev/null || die "manca git (sudo apt install git)."
command -v g++ >/dev/null || die "manca il compilatore C++ per Detectron2 (sudo apt install build-essential)."
command -v curl >/dev/null || die "manca curl (sudo apt install curl)."

# ------------------------------------------------------------------ 2. Python 3.10 e torch
say "2/8 Python 3.10 e torch 2.0.0+cu118 in $VENV"
if ! command -v uv >/dev/null; then
  if [ -x "$HOME/.local/bin/uv" ]; then export PATH="$HOME/.local/bin:$PATH"
  else curl -LsSf https://astral.sh/uv/install.sh | sh; export PATH="$HOME/.local/bin:$PATH"; fi
fi
[ -x "$PY" ] || uv venv --python 3.10 "$VENV"
if ! "$PY" -c "import torch, sys; sys.exit(torch.__version__ != '2.0.0+cu118')" 2>/dev/null; then
  # the +cu118 builds exist only on the PyTorch index; their dependencies may come from either index
  uv pip install --python "$PY" "torch==2.0.0+cu118" "torchvision==0.15.1+cu118" \
    --index-url https://download.pytorch.org/whl/cu118 --extra-index-url https://pypi.org/simple \
    --index-strategy unsafe-best-match
fi
"$PY" -c "import torch; assert torch.cuda.is_available(), 'torch non vede la GPU'; print('torch', torch.__version__, '| GPU', torch.cuda.get_device_name(0))" \
  || die "torch non vede la GPU: controlla il driver (nvidia-smi) e riprova."
# cuDNN opens NVRTC as "libnvrtc.so", a name the torch 2.0.0 wheels do not ship: without it torch aborts at the first
# convolution in benchmark mode (details in scripts/check_cudnn.py). A link next to the cuDNN libraries fixes it.
if ! CUDNN_DIR=$("$PY" "$HERE/scripts/check_cudnn.py" --link); then
  echo "La build di torch non contiene NVRTC: lo installo da PyPI (nvidia-cuda-nvrtc-cu11 11.8.89)"
  uv pip install --python "$PY" --no-deps "nvidia-cuda-nvrtc-cu11==11.8.89"
  CUDNN_DIR=$("$PY" "$HERE/scripts/check_cudnn.py" --link) || die "NVRTC resta invisibile a cuDNN: mandami l'output qui sopra."
fi
# the same search path for every later step (mmhg.env exports it too)
[ -z "$CUDNN_DIR" ] || export LD_LIBRARY_PATH="$CUDNN_DIR${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
"$PY" "$HERE/scripts/check_cudnn.py" || die "le convoluzioni di cuDNN non funzionano su questa GPU: mandami l'output qui sopra."

# ------------------------------------------------------------------ 3. S²-Corr
say "3/8 S²-Corr al commit $S2CORR_COMMIT"
[ -d "$S2CORR/.git" ] || git clone -q https://github.com/DZhaoXd/s2_corr "$S2CORR"
git -C "$S2CORR" fetch -q origin || true
git -C "$S2CORR" checkout -q "$S2CORR_COMMIT"
# OpenCV: S²-Corr lists opencv-python, which needs libGL (missing on many servers). We always install
# opencv-python-headless of the same version instead: same library without the GUI part (S²-Corr never opens a window).
# The two packages write the same cv2 folder, so they must never be installed together: removing one deletes the
# other's files while the package manager still lists it as installed (this broke a rerun on 2026-12-08).
CVV=$(grep -E '^opencv-python==' "$S2CORR/requirements.txt" | cut -d= -f3)
grep -v -E '^(torch|torchvision|torchaudio|opencv-python)==' "$S2CORR/requirements.txt" > "$MMHG_HOME/src/req_notorch.txt"
# setuptools < 70: cpp_extension di torch 2.0 importa pkg_resources.packaging (serve per compilare Detectron2)
uv pip install --python "$PY" -r "$MMHG_HOME/src/req_notorch.txt" "opencv-python-headless==${CVV:-4.10.0.84}" \
  "setuptools==69.5.1" wheel ninja pip
if "$PY" -c "import importlib.metadata as m; m.version('opencv-python')" 2>/dev/null; then
  uv pip uninstall --python "$PY" opencv-python   # deletes the shared cv2 folder too: restored just below
fi
if ! "$PY" -c "import cv2" 2>/dev/null; then
  # only this package, without touching its dependencies (a plain --reinstall would also move numpy to 2.x)
  uv pip install --python "$PY" --no-deps --reinstall-package opencv-python-headless "opencv-python-headless==${CVV:-4.10.0.84}"
fi
"$PY" -c "import cv2; print('OpenCV', cv2.__version__, '(opencv-python-headless)')" \
  || die "OpenCV non si importa: mandami l'output qui sopra."

# ------------------------------------------------------------------ 4. xformers
say "4/8 xformers 0.0.19 (l'attenzione di EVA-CLIP)"
# The EVA02-CLIP-B-16 config of S²-Corr sets "xattn": true in both CLIP towers, so the official code computes
# attention with xformers.ops.memory_efficient_attention; its requirements.txt does not list xformers. The PyPI wheel
# of 0.0.19 is the build for torch 2.0.0+cu118 (its xformers/cpp_lib.json says so). --no-deps leaves torch alone.
if ! "$PY" -c "import sys, xformers, xformers.ops; sys.exit(xformers.__version__ != '0.0.19')" 2>/dev/null; then
  uv pip install --python "$PY" "pyre-extensions==0.0.29"
  uv pip install --python "$PY" --no-deps "xformers==0.0.19"
fi
"$PY" "$HERE/scripts/check_xformers.py" || die "xformers non funziona su questa GPU: mandami l'output qui sopra."

# ------------------------------------------------------------------ 5. Detectron2
say "5/8 Detectron2 al commit $D2_COMMIT (solo operatori CPU)"
if ! "$PY" -c "import detectron2; from detectron2 import _C" 2>/dev/null; then
  [ -d "$D2SRC/.git" ] || git clone -q https://github.com/facebookresearch/detectron2 "$D2SRC"
  git -C "$D2SRC" fetch -q origin || true
  git -C "$D2SRC" checkout -q "$D2_COMMIT"
  echo "Compilo Detectron2 (5-15 minuti)..."
  rm -f "$MMHG_HOME"/wheels/detectron2-*.whl
  CUDA_VISIBLE_DEVICES="" FORCE_CUDA=0 MAX_JOBS="$(nproc)" \
    "$PY" -m pip wheel --no-build-isolation --no-deps -q -w "$MMHG_HOME/wheels" "$D2SRC"
  uv pip install --python "$PY" "$(ls "$MMHG_HOME"/wheels/detectron2-*.whl | tail -1)"
fi
uv pip install --python "$PY" --no-deps --no-build-isolation -e "$S2CORR"
(cd "$S2CORR" && "$PY" -c "import torch, detectron2, open_clip, train_net; from detectron2 import _C; print('import del codice ufficiale: ok')") \
  || die "S²-Corr non si importa: mandami le ultime righe qui sopra."

# ------------------------------------------------------------------ 6. pesi EVA
say "6/8 Pesi EVA02-CLIP-B-16 (Hugging Face, QuanSun/EVA-CLIP)"
EVA="$MMHG_HOME/weights/EVA02_CLIP_B_psz16_s8B.pt"
if [ ! -s "$EVA" ]; then
  "$PY" -c "from huggingface_hub import hf_hub_download; hf_hub_download('QuanSun/EVA-CLIP', 'EVA02_CLIP_B_psz16_s8B.pt', local_dir='$MMHG_HOME/weights')"
fi
[ -s "$EVA" ] || die "pesi EVA non scaricati."
[ -f "$EVA.sha256" ] || sha256sum "$EVA" | cut -d' ' -f1 > "$EVA.sha256"
echo "EVA: $(du -h "$EVA" | cut -f1), sha256 $(cut -c1-12 "$EVA.sha256")..."

# ------------------------------------------------------------------ 7. mmhg.env
say "7/8 mmhg.env"
cat > "$HERE/mmhg.env" <<EOF
# scritto da setup.sh il $(date '+%Y-%m-%d %H:%M'): lo legge ./mmhg.sh
export MMHG_HOME="$MMHG_HOME"
export MMHG_PY="$PY"
EOF
if [ -n "$CUDNN_DIR" ]; then  # where cuDNN finds libnvrtc.so (see step 2)
  echo "export LD_LIBRARY_PATH=\"$CUDNN_DIR\${LD_LIBRARY_PATH:+:\$LD_LIBRARY_PATH}\"" >> "$HERE/mmhg.env"
fi
echo "scritto $HERE/mmhg.env (MMHG_HOME=$MMHG_HOME)"

# ------------------------------------------------------------------ 8. prova del codice MMHG
say "8/8 Prova del codice MMHG su un modello giocattolo (CPU, pochi secondi)"
(cd "$HERE" && "$PY" tests/test_readouts.py) || die "la prova del codice non è passata: mandami l'output qui sopra."
"$PY" - <<EOF
import json, platform, subprocess, torch, detectron2, xformers
info = {"python": platform.python_version(), "torch": torch.__version__, "cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
        "gpu": torch.cuda.get_device_name(0), "detectron2": detectron2.__version__, "xformers": xformers.__version__,
        "s2corr_commit": subprocess.check_output(["git", "-C", "$S2CORR", "rev-parse", "HEAD"], text=True).strip(),
        "mmhg_commit": subprocess.run(["git", "-C", "$HERE", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()}
open("$MMHG_HOME/environment.json", "w").write(json.dumps(info, indent=1))
print(json.dumps(info, indent=1))
EOF
say "Fatto. Prossimo passo: ./mmhg.sh dati"
