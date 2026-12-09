#!/usr/bin/env bash
# ./pozzi.sh as the user runs it: from a separate git worktree (mmhg.env only in the main checkout), with the fake
# S²-Corr on CPU and the images already on disk. Tests the shell flow only: numbers mean nothing.
#   bash tests/run_pozzi_sh_fake.sh /tmp/pozzi_sh_fake [python]
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
W="${1:-/tmp/pozzi_sh_fake}"
REALPY="${2:-python}"
rm -rf "$W"; mkdir -p "$W"
MAIN="$W/mmhg-prereg"; cp -r "$HERE" "$MAIN"; rm -rf "$MAIN/.git" "$MAIN/mmhg.env"
git -C "$MAIN" init -q
git -C "$MAIN" -c user.email=t@t -c user.name=t add -A
git -C "$MAIN" -c user.email=t@t -c user.name=t commit -q -m fake
git -C "$MAIN" worktree add -q --detach "$W/mmhg-pozzi" HEAD
H="$W/home"; mkdir -p "$H"/{weights,s2_corr/datasets,data,base_T}
cat > "$MAIN/fakepy" <<EOF2
#!/usr/bin/env bash
exec "$REALPY" "$MAIN/tests/fake_entry.py" "\$@"
EOF2
chmod +x "$MAIN/fakepy"
printf 'export MMHG_HOME="%s"\nexport MMHG_PY="%s"\n' "$H" "$MAIN/fakepy" > "$MAIN/mmhg.env"
"$REALPY" - "$H" "$MAIN" <<'PY'
import json, sys
from pathlib import Path
import torch, yaml
H, MAIN = Path(sys.argv[1]), Path(sys.argv[2])
sys.path.insert(0, str(MAIN)); sys.path.insert(0, str(MAIN / "tests")); sys.path.insert(0, str(MAIN / "scripts"))
from smoke_synthetic import make_dataset
from run_prereg_fake import make_val
from run_pozzi_fake import plant_sink
from fake_s2corr import FakeSW
from mmhg.manifest import CS7_NAMES, CS19_NAMES
cs = H / "data" / "cityscapes"
make_dataset(cs, n_cities=8, per_city=12, H=128, W=256)
make_val(cs)
(H / "s2_corr" / "datasets" / "cityscapes_seen_7.json").write_text(json.dumps(CS7_NAMES))
(H / "s2_corr" / "datasets" / "cityscapes_19.json").write_text(json.dumps(CS19_NAMES))
(H / "weights" / "EVA02_CLIP_B_psz16_s8B.pt").write_bytes(b"fake")
torch.manual_seed(0)
torch.save(plant_sink(FakeSW(CS7_NAMES, CS7_NAMES)).state_dict(), H / "base_T" / "model_final.pth")
cfg = yaml.safe_load(open(MAIN / "configs" / "prereg.yaml"))
cfg["base"]["device"] = "cpu"
cfg["manifest"]["n_probes"] = 16
cfg["verification"]["expected_images"] = 12
(H / "fake.yaml").write_text(yaml.safe_dump(cfg))
PY
export MMHG_CONFIG="$H/fake.yaml"
(cd "$MAIN" && MMHG_HOME="$H" ./fakepy scripts/run.py manifest --config "$MMHG_CONFIG" > /dev/null)
"$REALPY" - "$H" "$MAIN" <<'PY'
import json, sys
from pathlib import Path
H, MAIN = Path(sys.argv[1]), Path(sys.argv[2])
sys.path.insert(0, str(MAIN)); sys.path.insert(0, str(MAIN / "tests")); sys.path.insert(0, str(MAIN / "scripts"))
from run_pozzi_fake import make_adverse
m = json.loads((H / "manifests" / "cs7_v1.json").read_text())
make_adverse(H / "data" / "cityscape_adverse", H / "data" / "cityscapes", m["splits"]["V"])
PY
echo; echo "######## ../mmhg-pozzi/pozzi.sh (from the main checkout, as the user)"
cd "$MAIN"
TMUX=x POZZI_NON_ASPETTARE=1 ../mmhg-pozzi/pozzi.sh tutto --no-download
grep -q "ESITO:" "$H/runs/pozzi_v1/report.md" || { echo "FAIL: no report"; exit 1; }
[ ! -e "$MAIN/runs" ] && [ ! -e "$W/mmhg-pozzi/runs" ] || { echo "FAIL: wrote inside a checkout"; exit 1; }
ls "$H"/logs/pozzi_tutto_*.log > /dev/null || { echo "FAIL: no log"; exit 1; }
echo; echo "######## ./pozzi.sh report (again, inside the worktree)"
(cd "$W/mmhg-pozzi" && ./pozzi.sh report | tail -3)
echo "POZZI SH FAKE OK (fake model: numbers mean nothing)"
