#!/usr/bin/env bash
# Checks ./gradi.sh's flow with a stand-in python that only records its arguments (no GPU, seconds): the order of
# the steps in `tutto` with and without apri-verifica (without it `conferma` is never called), the fresh start of
# `prova` (only its own dryrun folder is removed), the log, a failing stage B that does not stop the report,
# unknown words, and that busy() sees another MMHG job (a process named resto.sh) but not gradi.sh itself.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
T="$(mktemp -d)"
cleanup() { [ -n "${SPID:-}" ] && kill "$SPID" 2>/dev/null; rm -rf "$T"; }
trap cleanup EXIT

cat > "$T/py" <<'EOS'
#!/usr/bin/env bash
echo "$*" >> "$CALLS"
if [ -n "${FAIL_CONFERMA:-}" ] && [ "$2" = "conferma" ] && [ "$3" != "--dry-run" ]; then echo "conferma: simulated failure"; exit 1; fi
EOS
chmod +x "$T/py"
cat > "$T/mmhg.env" <<EOS
export MMHG_HOME="$T/home"
export MMHG_PY="$T/py"
EOS
mkdir -p "$T/home/runs/gradi_v1/dryrun" "$T/home/runs/prereg_v1" "$T/home/runs/resto_v1/dryrun"
touch "$T/home/runs/gradi_v1/dryrun/old" "$T/home/runs/gradi_v1/keep" "$T/home/runs/prereg_v1/keep" \
      "$T/home/runs/resto_v1/keep" "$T/home/runs/resto_v1/dryrun/keep"
export CALLS="$T/calls"
calls() { sed -e "s#$HERE/scripts/##" -e "s# *--config .*##" -e 's/ *$//' "$CALLS"; }

# ---- tutto apri-verifica: the whole sequence, stage B included
MMHG_ENV_FILE="$T/mmhg.env" GRADI_NON_ASPETTARE=1 TMUX=x "$HERE/gradi.sh" tutto apri-verifica > "$T/out" 2>&1
want="gradi.py sviluppo --dry-run
gradi.py conferma --dry-run
gradi.py report --dry-run
gradi.py sviluppo
gradi.py report
gradi.py conferma --apri-verifica
gradi.py report"
[ "$(calls)" = "$want" ] || { echo "FAIL: steps of tutto apri-verifica"; calls; exit 1; }
[ ! -e "$T/home/runs/gradi_v1/dryrun/old" ] || { echo "FAIL: prova must start from scratch"; exit 1; }
[ -e "$T/home/runs/gradi_v1/keep" ] && [ -e "$T/home/runs/prereg_v1/keep" ] && [ -e "$T/home/runs/resto_v1/keep" ] \
  && [ -e "$T/home/runs/resto_v1/dryrun/keep" ] || { echo "FAIL: prova removed more than its dryrun folder"; exit 1; }
ls "$T/home/logs"/gradi_tutto_*.log > /dev/null || { echo "FAIL: no log"; exit 1; }
grep -q "fine del report" "$T/out" && grep -q "gradi_v1/breve.md" "$T/out" || { echo "FAIL: final hint"; exit 1; }
grep -q "con apri-verifica" "$T/out" || { echo "FAIL: the header does not say that val may be opened"; exit 1; }

# ---- tutto alone: Cityscapes val is never asked for
: > "$CALLS"
MMHG_ENV_FILE="$T/mmhg.env" GRADI_NON_ASPETTARE=1 TMUX=x "$HERE/gradi.sh" > "$T/out1" 2>&1
want="gradi.py sviluppo --dry-run
gradi.py conferma --dry-run
gradi.py report --dry-run
gradi.py sviluppo
gradi.py report
gradi.py report"
[ "$(calls)" = "$want" ] || { echo "FAIL: steps of tutto"; calls; exit 1; }
grep -q "Cityscapes val resta chiusa" "$T/out1" || { echo "FAIL: no word on val staying closed"; exit 1; }
if grep -q "apri-verifica)" "$T/out1"; then echo "FAIL: header claims apri-verifica"; exit 1; fi

# ---- a failing stage B does not stop the final report
: > "$CALLS"
FAIL_CONFERMA=1 MMHG_ENV_FILE="$T/mmhg.env" GRADI_NON_ASPETTARE=1 TMUX=x "$HERE/gradi.sh" tutto apri-verifica > "$T/out2" 2>&1
want="gradi.py sviluppo --dry-run
gradi.py conferma --dry-run
gradi.py report --dry-run
gradi.py sviluppo
gradi.py report
gradi.py conferma --apri-verifica
gradi.py report"
[ "$(calls)" = "$want" ] || { echo "FAIL: steps with a failing stage B"; calls; exit 1; }
grep -q "la fase B (Cityscapes val) non è riuscita" "$T/out2" || { echo "FAIL: no warning for stage B"; exit 1; }

# ---- single steps and wrong words
: > "$CALLS"
MMHG_ENV_FILE="$T/mmhg.env" "$HERE/gradi.sh" report > "$T/out3" 2>&1
MMHG_ENV_FILE="$T/mmhg.env" GRADI_NON_ASPETTARE=1 "$HERE/gradi.sh" conferma apri-verifica >> "$T/out3" 2>&1
MMHG_ENV_FILE="$T/mmhg.env" GRADI_NON_ASPETTARE=1 "$HERE/gradi.sh" conferma >> "$T/out3" 2>&1
want="gradi.py report
gradi.py conferma --apri-verifica
gradi.py conferma"
[ "$(calls)" = "$want" ] || { echo "FAIL: single steps"; calls; exit 1; }
if MMHG_ENV_FILE="$T/mmhg.env" "$HERE/gradi.sh" boh > "$T/out4" 2>&1; then echo "FAIL: unknown step accepted"; exit 1; fi
if MMHG_ENV_FILE="$T/mmhg.env" "$HERE/gradi.sh" testo > "$T/out4" 2>&1; then echo "FAIL: the text step does not exist here"; exit 1; fi
if MMHG_ENV_FILE="$T/mmhg.env" "$HERE/gradi.sh" tutto apri > "$T/out4" 2>&1; then echo "FAIL: unknown word accepted"; exit 1; fi
if MMHG_ENV_FILE="$T/mmhg.env" "$HERE/gradi.sh" apri-verifica > "$T/out4" 2>&1; then echo "FAIL: apri-verifica taken as a step"; exit 1; fi

# ---- busy(): taken from the script itself; resto.sh must be reported, gradi.sh itself must not
eval "$(sed -n '/^busy() {/,/^}/p' "$HERE/gradi.sh")"
(exec -a gradi.sh sleep 60) &
GPID=$!
sleep 0.5
b="$(busy)"
if echo "$b" | grep -q "gradi.sh"; then echo "FAIL: busy() sees gradi.sh itself (it would wait for ever): '$b'"; kill "$GPID"; exit 1; fi
kill "$GPID"; wait "$GPID" 2>/dev/null || true
(exec -a resto.sh sleep 60) &
SPID=$!
sleep 0.5
b="$(busy)"
echo "$b" | grep -q "resto.sh" || { echo "FAIL: busy() does not see resto.sh: '$b'"; exit 1; }
kill "$SPID"; wait "$SPID" 2>/dev/null || true; SPID=""
echo "gradi.sh flow: ok"
