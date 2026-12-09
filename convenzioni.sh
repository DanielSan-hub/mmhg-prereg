#!/usr/bin/env bash
# Convenzioni: primo controllo della riformulazione del 2026-12-09 (completamento delle convenzioni). Esplorativo,
# fuori dalla preregistrazione: non scrive in runs/prereg_v1 e non tocca la base ufficiale. Dettagli in docs/CONVENZIONI.md.
#   ./convenzioni.sh          tutto: aspetta che la GPU sia libera, prova a secco (pochi minuti), addestra la base
#                             concetto (circa 2,2 ore), misura su V (circa 20 minuti) e stampa il report da incollare
#   ./convenzioni.sh prova | addestra | misura | report     una fase sola
# Ogni fase si può rilanciare: riprende da dove si era fermata. Il log va in $MMHG_HOME/logs.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENVF="${MMHG_ENV_FILE:-$HERE/mmhg.env}"
if [ ! -f "$ENVF" ]; then   # cartella separata (git worktree): mmhg.env sta nella cartella principale
  MAIN="$(cd "$HERE" && cd "$(git rev-parse --git-common-dir)/.." && pwd)"
  ENVF="$MAIN/mmhg.env"
fi
[ -f "$ENVF" ] || { echo "Manca mmhg.env: lancia prima ./setup.sh nella cartella principale (~/mmhg-prereg)"; exit 1; }
# shellcheck disable=SC1090
source "$ENVF"
PY="$MMHG_PY"
CFG="${MMHG_CONFIG:-$HERE/configs/prereg.yaml}"
STEP="${1:-tutto}"
shift || true
OUT="$MMHG_HOME/runs/convenzioni_v1"

case "$STEP" in
  tutto|prova|addestra|misura|report) ;;
  aiuto|help|-h|--help) sed -n '2,8p' "$0"; exit 0 ;;
  *) echo "Fase sconosciuta: $STEP (tutto, prova, addestra, misura, report)"; exit 1 ;;
esac

mkdir -p "$MMHG_HOME/logs"
LOG="$MMHG_HOME/logs/convenzioni_${STEP}_$(date +%Y%m%d_%H%M%S).log"
exec > >(tee -a "$LOG") 2>&1
echo "== convenzioni $STEP · $(date '+%Y-%m-%d %H:%M') · codice $(git -C "$HERE" rev-parse --short HEAD 2>/dev/null || echo '?') · log: $LOG"
cd "$HERE"

run() { "$PY" "$HERE/scripts/convenzioni.py" "$@" --config "$CFG"; }

busy() {  # stampa cosa occupa la GPU: processi sulla GPU o un'altra fase MMHG in corso
  local apps others
  apps="$(nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader 2>/dev/null \
          | grep -v -e '^\s*$' -e 'No running' || true)"
  others="$(pgrep -af 'mmhg\.sh|domini\.sh|pozzi\.sh|scripts/run\.py|scripts/domini\.py|scripts/pozzi\.py|train_base_T\.py' \
            2>/dev/null | grep -v "^$$ " | cut -c1-100 || true)"
  printf '%s' "$apps${apps:+${others:+; }}$others"
}

wait_gpu() {  # libera per due controlli di fila a un minuto di distanza (copre il passaggio tra due fasi altrui)
  local n=0 ok=0 b
  if [ -n "${CONVENZIONI_NON_ASPETTARE:-}" ]; then echo "CONVENZIONI_NON_ASPETTARE: parto senza controllare la GPU"; return 0; fi
  while [ "$ok" -lt 2 ]; do
    b="$(busy)"
    if [ -z "$b" ]; then
      ok=$((ok + 1))
    else
      ok=0
      if [ $((n % 15)) -eq 0 ]; then
        echo "$(date '+%H:%M') GPU occupata ($(echo "$b" | tr '\n' ' ' | cut -c1-160)): aspetto, controllo ogni minuto"
      fi
      n=$((n + 1))
    fi
    if [ "$ok" -lt 2 ]; then sleep 60; fi
  done
  echo "$(date '+%H:%M') GPU libera: parto"
}

prova() {  # tutto a secco: 30 iterazioni della base concetto e 4 immagini di V; riparte sempre da zero
  rm -rf "$OUT/dryrun" "$MMHG_HOME/base_T_concetto_local/dryrun"
  run addestra --dry-run "$@"
  run misura --dry-run "$@"
  run report --dry-run "$@"
  echo "Prova superata: il codice gira sulla GPU (i numeri della prova non sono risultati)."
}

case "$STEP" in
  prova)    wait_gpu; prova "$@" ;;
  addestra) wait_gpu; run addestra "$@" ;;
  misura)   wait_gpu; run misura "$@" ;;
  report)   run report "$@" ;;
  tutto)
    if [ -z "${TMUX:-}${STY:-}" ]; then
      echo "Consiglio: dura circa due ore e mezza. Lancialo dentro tmux (tmux new -s convenzioni), così continua anche se cade SSH."
      sleep 3
    fi
    wait_gpu
    prova "$@"
    run addestra "$@"
    run misura "$@"
    run report "$@"
    echo "Fatto. Incolla nel thread il blocco tra «REPORT (copia da qui)» e «fine del report»."
    echo "Per rivederlo: cat $OUT/report.md" ;;
esac
