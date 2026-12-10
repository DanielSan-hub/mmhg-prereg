#!/usr/bin/env bash
# Checks ./resto.sh's flow with a stand-in python that only records its arguments (no GPU, seconds): the order of
# the steps in `tutto` with and without apri-verifica (without it `conferma` is never called), the fresh start of
# `prova`, the log, a failing text step that does not stop the rest, unknown words, and that busy() sees another
# MMHG job (a process named convenzioni.sh) so that wait_gpu would wait for it.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
T="$(mktemp -d)"
cleanup() { [ -n "${SPID:-}" ] && kill "$SPID" 2>/dev/null; rm -rf "$T"; }
trap cleanup EXIT

cat > "$T/py" <<'EOS'
#!/usr/bin/env bash
echo "$*" >> "$CALLS"
if [ -n "${FAIL_TESTO:-}" ] && [ "$2" = "testo" ]; then echo "testo: simulated failure"; exit 1; fi
EOS
chmod +x "$T/py"
cat > "$T/mmhg.env" <<EOS
export MMHG_HOME="$T/home"
export MMHG_PY="$T/py"
EOS
mkdir -p "$T/home/runs/resto_v1/dryrun" "$T/home/runs/prereg_v1"
touch "$T/home/runs/resto_v1/dryrun/old" "$T/home/runs/resto_v1/keep" "$T/home/runs/prereg_v1/keep"
export CALLS="$T/calls"
calls() { sed -e "s#$HERE/scripts/##" -e "s# *--config .*##" -e 's/ *$//' "$CALLS"; }

# ---- tutto apri-verifica: the whole sequence, stage B included
MMHG_ENV_FILE="$T/mmhg.env" RESTO_NON_ASPETTARE=1 TMUX=x "$HERE/resto.sh" tutto apri-verifica > "$T/out" 2>&1
want="resto.py sviluppo --dry-run
resto.py conferma --dry-run
resto.py testo --dry-run
resto.py report --dry-run
resto.py sviluppo
resto.py report
resto.py conferma --apri-verifica
resto.py testo
resto.py report"
[ "$(calls)" = "$want" ] || { echo "FAIL: steps of tutto apri-verifica"; calls; exit 1; }
[ ! -e "$T/home/runs/resto_v1/dryrun/old" ] || { echo "FAIL: prova must start from scratch"; exit 1; }
[ -e "$T/home/runs/resto_v1/keep" ] && [ -e "$T/home/runs/prereg_v1/keep" ] \
  || { echo "FAIL: prova removed more than its dryrun folder"; exit 1; }
ls "$T/home/logs"/resto_tutto_*.log > /dev/null || { echo "FAIL: no log"; exit 1; }
grep -q "fine del report" "$T/out" && grep -q "breve.md" "$T/out" || { echo "FAIL: final hint"; exit 1; }
grep -q "con apri-verifica" "$T/out" || { echo "FAIL: the header does not say that val may be opened"; exit 1; }

# ---- tutto alone: Cityscapes val is never asked for
: > "$CALLS"
MMHG_ENV_FILE="$T/mmhg.env" RESTO_NON_ASPETTARE=1 TMUX=x "$HERE/resto.sh" > "$T/out1" 2>&1
want="resto.py sviluppo --dry-run
resto.py conferma --dry-run
resto.py testo --dry-run
resto.py report --dry-run
resto.py sviluppo
resto.py report
resto.py testo
resto.py report"
[ "$(calls)" = "$want" ] || { echo "FAIL: steps of tutto"; calls; exit 1; }
grep -q "Cityscapes val resta chiusa" "$T/out1" || { echo "FAIL: no word on val staying closed"; exit 1; }
if grep -q "apri-verifica)" "$T/out1"; then echo "FAIL: header claims apri-verifica"; exit 1; fi

# ---- a failing text step does not stop the rule's report (and is not retried on the full data)
: > "$CALLS"
FAIL_TESTO=1 MMHG_ENV_FILE="$T/mmhg.env" RESTO_NON_ASPETTARE=1 TMUX=x "$HERE/resto.sh" tutto apri-verifica > "$T/out2" 2>&1
want="resto.py sviluppo --dry-run
resto.py conferma --dry-run
resto.py testo --dry-run
resto.py report --dry-run
resto.py sviluppo
resto.py report
resto.py conferma --apri-verifica
resto.py report"
[ "$(calls)" = "$want" ] || { echo "FAIL: steps with a failing text step"; calls; exit 1; }
grep -q "la conferma del testo non è riuscita" "$T/out2" || { echo "FAIL: no warning for the text step"; exit 1; }

# ---- single steps and wrong words
: > "$CALLS"
MMHG_ENV_FILE="$T/mmhg.env" "$HERE/resto.sh" report > "$T/out3" 2>&1
MMHG_ENV_FILE="$T/mmhg.env" RESTO_NON_ASPETTARE=1 "$HERE/resto.sh" conferma apri-verifica >> "$T/out3" 2>&1
MMHG_ENV_FILE="$T/mmhg.env" RESTO_NON_ASPETTARE=1 "$HERE/resto.sh" conferma >> "$T/out3" 2>&1
want="resto.py report
resto.py conferma --apri-verifica
resto.py conferma"
[ "$(calls)" = "$want" ] || { echo "FAIL: single steps"; calls; exit 1; }
if MMHG_ENV_FILE="$T/mmhg.env" "$HERE/resto.sh" boh > "$T/out4" 2>&1; then echo "FAIL: unknown step accepted"; exit 1; fi
if MMHG_ENV_FILE="$T/mmhg.env" "$HERE/resto.sh" tutto apri > "$T/out4" 2>&1; then echo "FAIL: unknown word accepted"; exit 1; fi
if MMHG_ENV_FILE="$T/mmhg.env" "$HERE/resto.sh" apri-verifica > "$T/out4" 2>&1; then echo "FAIL: apri-verifica taken as a step"; exit 1; fi

# ---- busy(): taken from the script itself; a process named convenzioni.sh must be reported
eval "$(sed -n '/^busy() {/,/^}/p' "$HERE/resto.sh")"
(exec -a convenzioni.sh sleep 60) &
SPID=$!
sleep 0.5
b="$(busy)"
echo "$b" | grep -q "convenzioni.sh" || { echo "FAIL: busy() does not see convenzioni.sh: '$b'"; exit 1; }
kill "$SPID"; wait "$SPID" 2>/dev/null || true; SPID=""
echo "resto.sh flow: ok"
