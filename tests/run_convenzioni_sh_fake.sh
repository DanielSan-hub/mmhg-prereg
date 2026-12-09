#!/usr/bin/env bash
# Checks ./convenzioni.sh's flow with a stand-in python that only records its arguments (no GPU, seconds):
# the order of the steps in `tutto`, the fresh start of `prova`, the log, an unknown step, and that busy() sees
# another MMHG job (a process named pozzi.sh) so that wait_gpu would wait for it.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
T="$(mktemp -d)"
cleanup() { [ -n "${SPID:-}" ] && kill "$SPID" 2>/dev/null; rm -rf "$T"; }
trap cleanup EXIT

cat > "$T/py" <<'EOF'
#!/usr/bin/env bash
echo "$*" >> "$CALLS"
EOF
chmod +x "$T/py"
cat > "$T/mmhg.env" <<EOF
export MMHG_HOME="$T/home"
export MMHG_PY="$T/py"
EOF
mkdir -p "$T/home/runs/convenzioni_v1/dryrun" "$T/home/base_T_concetto_local/dryrun" "$T/home/base_T_concetto_local/keep"
touch "$T/home/runs/convenzioni_v1/dryrun/old" "$T/home/base_T_concetto_local/dryrun/old" "$T/home/base_T_concetto_local/keep/x"
export CALLS="$T/calls"

MMHG_ENV_FILE="$T/mmhg.env" CONVENZIONI_NON_ASPETTARE=1 TMUX=x "$HERE/convenzioni.sh" > "$T/out" 2>&1
got="$(sed -e "s#$HERE/scripts/##" -e "s#--config .*##" -e 's/ *$//' "$CALLS")"
want="convenzioni.py addestra --dry-run
convenzioni.py misura --dry-run
convenzioni.py report --dry-run
convenzioni.py addestra
convenzioni.py misura
convenzioni.py report"
[ "$got" = "$want" ] || { echo "FAIL: steps"; echo "$got"; exit 1; }
[ ! -e "$T/home/runs/convenzioni_v1/dryrun/old" ] && [ ! -e "$T/home/base_T_concetto_local/dryrun/old" ] \
  || { echo "FAIL: prova must start from scratch"; exit 1; }
[ -e "$T/home/base_T_concetto_local/keep/x" ] || { echo "FAIL: prova removed more than its dryrun folders"; exit 1; }
ls "$T/home/logs"/convenzioni_tutto_*.log > /dev/null || { echo "FAIL: no log"; exit 1; }
grep -q "fine del report" "$T/out" || { echo "FAIL: final hint"; exit 1; }

: > "$CALLS"
MMHG_ENV_FILE="$T/mmhg.env" "$HERE/convenzioni.sh" report > "$T/out2" 2>&1
[ "$(sed -e "s#$HERE/scripts/##" -e "s#--config .*##" -e 's/ *$//' "$CALLS")" = "convenzioni.py report" ] \
  || { echo "FAIL: report alone"; exit 1; }
if MMHG_ENV_FILE="$T/mmhg.env" "$HERE/convenzioni.sh" boh > "$T/out3" 2>&1; then echo "FAIL: unknown step accepted"; exit 1; fi

# busy(): taken from the script itself; a process named pozzi.sh must be reported
eval "$(sed -n '/^busy() {/,/^}/p' "$HERE/convenzioni.sh")"
(exec -a pozzi.sh sleep 60) &
SPID=$!
sleep 0.5
b="$(busy)"
echo "$b" | grep -q "pozzi.sh" || { echo "FAIL: busy() does not see pozzi.sh: '$b'"; exit 1; }
kill "$SPID"; wait "$SPID" 2>/dev/null || true; SPID=""
echo "convenzioni.sh flow: ok"
