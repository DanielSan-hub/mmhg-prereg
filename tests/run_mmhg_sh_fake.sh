#!/usr/bin/env bash
# ./mmhg.sh end to end with the fake S²-Corr (CPU): tests the stages, their order, gates and messages.
#   bash tests/run_mmhg_sh_fake.sh /tmp/mmhg_sh_fake [python]
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
W="${1:-/tmp/mmhg_sh_fake}"
REALPY="${2:-python}"
rm -rf "$W"; mkdir -p "$W"
WORK="$W/repo"; cp -r "$HERE" "$WORK"; rm -f "$WORK/mmhg.env"; rm -rf "$WORK/.git"
H="$W/home"; mkdir -p "$H"/{weights,s2_corr/datasets,data}
"$REALPY" - "$H" "$WORK" <<'PY'
import json, sys
from pathlib import Path
import yaml
H, WORK = Path(sys.argv[1]), Path(sys.argv[2])
sys.path.insert(0, str(WORK)); sys.path.insert(0, str(WORK / "tests"))
from smoke_synthetic import make_dataset
from run_prereg_fake import make_val
from mmhg.manifest import CS7_NAMES, CS19_NAMES
cs = H / "data" / "cityscapes"
make_dataset(cs, n_cities=8, per_city=12, H=128, W=256)
make_val(cs)
(cs / "prepare_report.json").write_text(json.dumps({"layout": "SYNTHETIC"}))
(H / "s2_corr" / "datasets" / "cityscapes_seen_7.json").write_text(json.dumps(CS7_NAMES))
(H / "s2_corr" / "datasets" / "cityscapes_19.json").write_text(json.dumps(CS19_NAMES))
(H / "weights" / "EVA02_CLIP_B_psz16_s8B.pt").write_bytes(b"fake")
cfg = yaml.safe_load(open(WORK / "configs" / "prereg.yaml"))
cfg["base"]["device"] = "cpu"
cfg["manifest"]["n_probes"] = 16
cfg["adapters"].update({"steps": 12, "lr": 1.0e-2})
cfg["pilot"].update({"n_probes": 6, "fd_images": 2})
cfg["e1"]["bootstrap"] = 200; cfg["final"]["bootstrap"] = 200
cfg["selector"]["centroid_images"] = 8
cfg["verification"]["expected_images"] = 12
(H / "fake.yaml").write_text(yaml.safe_dump(cfg))
PY
cat > "$WORK/fakepy" <<EOF2
#!/usr/bin/env bash
exec "$REALPY" "$WORK/tests/fake_entry.py" "\$@"
EOF2
chmod +x "$WORK/fakepy"
printf 'export MMHG_HOME="%s"\nexport MMHG_PY="%s"\n' "$H" "$WORK/fakepy" > "$WORK/mmhg.env"
export MMHG_CONFIG="$H/fake.yaml"
cd "$WORK"
st() { echo; echo "######## ./mmhg.sh $*"; }
st "prova (before dati: must refuse, no manifest yet)"
if ./mmhg.sh prova; then echo "FAIL: prova started without the manifest"; exit 1; fi
st dati;     ./mmhg.sh dati
st prova;    ./mmhg.sh prova
st "prova (again: must start from scratch, the dry freeze must not refuse)"; ./mmhg.sh prova
st base;     ./mmhg.sh base
st regioni;  ./mmhg.sh regioni
st "classi (before margine: must refuse, no utilities yet)"
if ./mmhg.sh classi; then echo "FAIL: classi ran without the margin utilities"; exit 1; fi
st "classi19 (before margine: must refuse)"
if TMUX=x ./mmhg.sh classi19; then echo "FAIL: classi19 ran without the margin utilities"; exit 1; fi
if TMUX=x ./mmhg.sh classi_testo; then echo "FAIL: classi_testo ran without the margin utilities"; exit 1; fi
st "margine (before pilota: must refuse, the pilot has no outcome yet)"
if ./mmhg.sh margine; then echo "FAIL: margine started before the pilot"; exit 1; fi
st pilota;   ./mmhg.sh pilota
st diagnosi; ./mmhg.sh diagnosi
OUT="$H/runs/prereg_v1"
[ -f "$OUT/pilot/diagnosis.md" ] || { echo "FAIL: no diagnosis.md"; exit 1; }
cp "$OUT/pilot/decision.json" "$W/pilot_decision.bak"   # simulate a code error (fake test only)
"$REALPY" -c "import json; p='$OUT/pilot/decision.json'; d=json.load(open(p)); d['decision']='ERRORE NEL CODICE'; json.dump(d, open(p,'w'))"
st "margine (must refuse: the pilot reports a code error)"
if ./mmhg.sh margine; then echo "FAIL: margine started after a pilot code error"; exit 1; fi
cp "$W/pilot_decision.bak" "$OUT/pilot/decision.json"
st margine;  ./mmhg.sh margine
st classi;   ./mmhg.sh classi
[ -f "$OUT/class_gate.md" ] || { echo "FAIL: no class_gate.md"; exit 1; }
st classi19; TMUX=x ./mmhg.sh classi19
[ -f "$OUT/explore_classes19/report19.md" ] || { echo "FAIL: no report19.md"; exit 1; }
st "classi19 (again: resumes, nothing recomputed)"; TMUX=x ./mmhg.sh classi19 > "$W/classi19_again.txt"
grep -q "V shift:mixed\] già completo" "$W/classi19_again.txt" || { echo "FAIL: classi19 did not resume"; exit 1; }
st classi_testo; TMUX=x ./mmhg.sh classi_testo
[ -f "$OUT/explore_text19/report_text19.md" ] || { echo "FAIL: no report_text19.md"; exit 1; }
st confronti; ./mmhg.sh confronti
[ -f "$OUT/explore_novelty.json" ] || { echo "FAIL: no explore_novelty.json"; exit 1; }
d=$("$REALPY" -c "import json; print(json.load(open('$OUT/e1_clean.json'))['decision'])")
if [ "$d" != CONTINUE ]; then
  st "completo (must refuse: margin check says $d)"
  if ./mmhg.sh completo; then echo "FAIL: completo started without CONTINUE"; exit 1; fi
  # simulate CONTINUE to test the remaining stages' shell flow (fake test only)
  "$REALPY" -c "import json; p='$OUT/e1_clean.json'; d=json.load(open(p)); d['decision']='CONTINUE'; json.dump(d, open(p,'w'))"
fi
st completo; ./mmhg.sh completo
st "verifica (answer no: must not open)"
if echo no | ./mmhg.sh verifica; then echo "FAIL: verification opened without APRI"; exit 1; fi
st "verifica (APRI)"; echo APRI | ./mmhg.sh verifica
st "verifica (again: already open, completes and rewrites)"; ./mmhg.sh verifica
st stato; ./mmhg.sh stato
st pacchetto; ./mmhg.sh pacchetto
ls "$H"/mmhg_report_*.zip >/dev/null || { echo "FAIL: no report zip"; exit 1; }
ls "$H/logs" | head -20
echo "MMHG.SH FAKE FLOW OK (synthetic data, fake model — not a scientific result)"
