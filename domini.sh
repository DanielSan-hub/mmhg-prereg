#!/usr/bin/env bash
# MMHG · test delle correzioni per dominio su S²-Corr ViT-L (studio separato: non tocca mmhg.sh né runs/prereg_v1).
#   ./domini.sh dati      trova gli zip in ~/dati_domini (oppure DOMINI_ZIP=/percorso), estrae solo ciò che serve,
#                         fissa le due metà di ogni dominio e scarica i pesi (CPU: si può lanciare mentre la GPU lavora)
#   ./domini.sh misura    sulla GPU, dentro tmux: controllo del codice, misura (riprende se interrotta), analisi e report
#   ./domini.sh analisi   rifà solo l'analisi (CPU) e stampa il report
#   ./domini.sh report    ristampa l'ultimo report
#   ./domini.sh stato     cosa è fatto
# La regola di decisione è in configs/domini.yaml (sezione regola): fissata prima dei dati, non va cambiata.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
[ -f "$HERE/mmhg.env" ] || { echo "Manca mmhg.env: lancia prima ./setup.sh"; exit 1; }
# shellcheck disable=SC1091
source "$HERE/mmhg.env"
CFG="${DOMINI_CONFIG:-$HERE/configs/domini.yaml}"
PY="$MMHG_PY"
STAGE="${1:-aiuto}"

aiuto() { sed -n '2,10p' "$HERE/domini.sh" | sed 's/^# \{0,1\}//'; }

case "$STAGE" in
  aiuto|help|-h|--help) aiuto; exit 0 ;;
  dati|misura|analisi|report|stato) ;;
  *) echo "Fase sconosciuta: $STAGE"; aiuto; exit 1 ;;
esac

if [ "$STAGE" = "report" ] || [ "$STAGE" = "stato" ]; then
  exec "$PY" "$HERE/scripts/domini.py" "$STAGE" --config "$CFG"
fi

if [ "$STAGE" = "misura" ]; then
  if command -v nvidia-smi >/dev/null 2>&1; then
    BUSY="$(nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader 2>/dev/null || true)"
    if [ -n "$BUSY" ] && [ -z "${DOMINI_FORZA:-}" ]; then
      echo "La GPU è occupata da un altro processo (forse un'altra fase di mmhg.sh):"
      echo "$BUSY"
      echo "Aspetta che finisca e rilancia. (Se sei sicuro che sia un errore: DOMINI_FORZA=1 ./domini.sh misura)"
      exit 1
    fi
  fi
  if [ -z "${TMUX:-}${STY:-}" ]; then
    echo "Consiglio: questa fase dura a lungo (ore). Lanciala dentro tmux (tmux new -s domini), così continua anche se cade SSH."
    sleep 3
  fi
fi

mkdir -p "$MMHG_HOME/logs"
LOG="$MMHG_HOME/logs/domini_${STAGE}_$(date +%Y%m%d_%H%M%S).log"
exec > >(tee -a "$LOG") 2>&1
echo "== domini $STAGE · $(date '+%Y-%m-%d %H:%M') · log: $LOG"
cd "$HERE"
"$PY" "$HERE/scripts/domini.py" "$STAGE" --config "$CFG"
