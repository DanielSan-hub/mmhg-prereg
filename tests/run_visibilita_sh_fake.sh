#!/usr/bin/env bash
# CPU: ./visibilita.sh end to end (tutto) on synthetic ACDC zips with the fake S²-Corr (tests/fake_visibilita_entry.py).
# The model choice is set to our ViT-B, so the shell flow runs without the ViT-L weights. Numbers mean nothing.
#   PYBIN=/path/to/python tests/run_visibilita_sh_fake.sh
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PYBIN="${PYBIN:-python}"
T="$(mktemp -d)"
trap 'rm -rf "$T"' EXIT
cd "$ROOT"
"$PYBIN" -W ignore - "$T" <<'PYEOF'
import sys
from pathlib import Path
sys.path.insert(0, "tests"); sys.path.insert(0, ".")
from test_visibility import make_acdc, write_cfg
T = Path(sys.argv[1])
make_acdc(T / "zips")
write_cfg(T, {"fog": 6, "night": 8, "rain": 6, "snow": 6}, scelta="vitb")
PYEOF
cat > "$T/mmhg.env" <<ENVEOF
export MMHG_HOME="$T/home"
export MMHG_PY="$T/py.sh"
ENVEOF
cat > "$T/py.sh" <<PYSH
#!/usr/bin/env bash
exec "$PYBIN" -W ignore "$ROOT/tests/fake_visibilita_entry.py" "\$@"
PYSH
chmod +x "$T/py.sh"
MMHG_ENV_FILE="$T/mmhg.env" VISIBILITA_CONFIG="$T/vis_100_vitb.yaml" VISIBILITA_NON_ASPETTARE=1 TMUX=x \
  "$ROOT/visibilita.sh" > "$T/out.txt" 2>&1 || { cat "$T/out.txt"; echo "visibilita.sh: errore"; exit 1; }
grep -q "REPORT (copia da qui)" "$T/out.txt"
grep -q "fine del report" "$T/out.txt"
grep -q "DECISIONE:" "$T/out.txt"
grep -q "Incolla nel thread" "$T/out.txt"
ls "$T/home/logs" | grep -q "visibilita_tutto_"
MMHG_ENV_FILE="$T/mmhg.env" VISIBILITA_CONFIG="$T/vis_100_vitb.yaml" "$ROOT/visibilita.sh" report > "$T/rep.txt" 2>&1
grep -q "DECISIONE:" "$T/rep.txt"
MMHG_ENV_FILE="$T/mmhg.env" VISIBILITA_CONFIG="$T/vis_100_vitb.yaml" "$ROOT/visibilita.sh" stato > "$T/stato.txt" 2>&1
grep -q "Misure di ACDC val: 26 immagini" "$T/stato.txt"
sed -n '/REPORT (copia da qui)/,/fine del report/p' "$T/out.txt" | head -8
echo "visibilita.sh (tutto, report, stato) sul modello finto: ok"
