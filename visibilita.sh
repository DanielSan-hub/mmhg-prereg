#!/usr/bin/env bash
# Visibilità: primo controllo della linea «sapere quando non si vede». Esplorativo, fuori dalla preregistrazione:
# non scrive in runs/prereg_v1 e non apre Cityscapes val. Dettagli in docs/VISIBILITA.md.
#   ./visibilita.sh          tutto: dati (CPU, pochi minuti), poi aspetta che la GPU sia libera, misura (circa un'ora)
#                            e stampa il report da incollare
#   ./visibilita.sh dati | misura | analisi | report | stato     una fase sola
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
CFG="${VISIBILITA_CONFIG:-$HERE/configs/visibilita.yaml}"
STEP="${1:-tutto}"
shift || true
OUT="$MMHG_HOME/runs/visibilita_v1"

case "$STEP" in
  tutto|dati|misura|analisi|report|stato) ;;
  aiuto|help|-h|--help) sed -n '2,7p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
  *) echo "Fase sconosciuta: $STEP (tutto, dati, misura, analisi, report, stato)"; exit 1 ;;
esac

mkdir -p "$MMHG_HOME/logs"
LOG="$MMHG_HOME/logs/visibilita_${STEP}_$(date +%Y%m%d_%H%M%S).log"
exec > >(tee -a "$LOG") 2>&1
echo "== visibilita $STEP · $(date '+%Y-%m-%d %H:%M') · codice $(git -C "$HERE" rev-parse --short HEAD 2>/dev/null || echo '?') · log: $LOG"
cd "$HERE"

run() { "$PY" "$HERE/scripts/visibilita.py" "$@" --config "$CFG"; }

busy() {  # stampa cosa occupa la GPU: processi sulla GPU o un'altra fase MMHG in corso
  local apps others
  apps="$(nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader 2>/dev/null \
          | grep -v -e '^\s*$' -e 'No running' || true)"
  others="$(pgrep -af 'mmhg\.sh|domini\.sh|pozzi\.sh|convenzioni\.sh|scripts/run\.py|scripts/domini\.py|scripts/pozzi\.py|scripts/convenzioni\.py|train_base_T\.py' \
            2>/dev/null | grep -v "^$$ " | cut -c1-100 || true)"
  printf '%s' "$apps${apps:+${others:+; }}$others"
}

wait_gpu() {  # libera per due controlli di fila a un minuto di distanza (copre il passaggio tra due fasi altrui)
  local n=0 ok=0 b
  if [ -n "${VISIBILITA_NON_ASPETTARE:-}" ]; then echo "VISIBILITA_NON_ASPETTARE: parto senza controllare la GPU"; return 0; fi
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
    if [ "$ok" -lt 2 ]; then sleep "${VISIBILITA_ATTESA:-60}"; fi
  done
  echo "$(date '+%H:%M') GPU libera: parto"
}

case "$STEP" in
  dati)    run dati ;;
  misura)  wait_gpu; run misura ;;
  analisi|report|stato) run "$STEP" ;;
  tutto)
    if [ -z "${TMUX:-}${STY:-}" ]; then
      echo "Consiglio: dura circa un'ora (più l'attesa della GPU). Lancialo dentro tmux (tmux new -s visibilita), così continua anche se cade SSH."
      sleep 3
    fi
    set +e
    run dati
    rc=$?
    set -e
    if [ "$rc" -eq 2 ]; then
      echo "Verifica sui dati non passata: l'esito è SOSPESO (report qui sopra). Mi fermo qui."
      exit 0
    fi
    if [ "$rc" -ne 0 ]; then
      echo "Dati o pesi non ancora pronti: segui le righe qui sopra, poi rilancia lo stesso comando."
      exit 1
    fi
    wait_gpu
    run misura
    echo "Fatto. Incolla nel thread il blocco tra «REPORT (copia da qui)» e «fine del report»."
    echo "Per rivederlo: cat $OUT/analisi/report.md" ;;
esac
