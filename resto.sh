#!/usr/bin/env bash
# Regola del resto: primo controllo della direzione scelta il 2026-12-10. Esplorativo, fuori dalla preregistrazione:
# non addestra niente, non scrive in runs/prereg_v1 e non tocca la base. Dettagli in docs/RESTO.md.
#   ./resto.sh                       tutto sui dati di sviluppo: aspetta la GPU, prova a secco (pochi minuti), fase A
#                                    (R, V, V notte/nebbia/neve/pioggia), conferma del testo, report da incollare.
#                                    Cityscapes val resta chiusa.
#   ./resto.sh tutto apri-verifica   come sopra e in più, solo se su R la regola supera la soglia, la fase B:
#                                    apre Cityscapes val (la lista di verifica). È il consenso dell'utente.
#   ./resto.sh prova | sviluppo | conferma apri-verifica | testo | report      una fase sola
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
OUT="$MMHG_HOME/runs/resto_v1"

APRI=""
for x in "$@"; do
  case "$x" in
    apri-verifica) APRI="--apri-verifica" ;;
    *) echo "Parola sconosciuta: $x (l'unica ammessa dopo la fase è apri-verifica)"; exit 1 ;;
  esac
done

case "$STEP" in
  tutto|prova|sviluppo|conferma|testo|report) ;;
  aiuto|help|-h|--help) sed -n '2,10p' "$0"; exit 0 ;;
  *) echo "Fase sconosciuta: $STEP (tutto, prova, sviluppo, conferma, testo, report)"; exit 1 ;;
esac

mkdir -p "$MMHG_HOME/logs"
LOG="$MMHG_HOME/logs/resto_${STEP}_$(date +%Y%m%d_%H%M%S).log"
exec > >(tee -a "$LOG") 2>&1
echo "== resto $STEP ${APRI:+(con apri-verifica) }· $(date '+%Y-%m-%d %H:%M') · codice $(git -C "$HERE" rev-parse --short HEAD 2>/dev/null || echo '?') · log: $LOG"
cd "$HERE"

run() { "$PY" "$HERE/scripts/resto.py" "$@" --config "$CFG"; }

busy() {  # stampa cosa occupa la GPU: processi sulla GPU o un'altra fase MMHG in corso
  local apps others
  apps="$(nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader 2>/dev/null \
          | grep -v -e '^\s*$' -e 'No running' || true)"
  others="$(pgrep -af 'mmhg\.sh|domini\.sh|pozzi\.sh|convenzioni\.sh|visibilita\.sh|scripts/run\.py|scripts/domini\.py|scripts/pozzi\.py|scripts/convenzioni\.py|scripts/visibilita\.py|train_base_T\.py' \
            2>/dev/null | grep -v "^$$ " | cut -c1-100 || true)"
  printf '%s' "$apps${apps:+${others:+; }}$others"
}

wait_gpu() {  # libera per due controlli di fila a un minuto di distanza (copre il passaggio tra due fasi altrui)
  local n=0 ok=0 b
  if [ -n "${RESTO_NON_ASPETTARE:-}" ]; then echo "RESTO_NON_ASPETTARE: parto senza controllare la GPU"; return 0; fi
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

TESTO_OK=1
testo() {  # la conferma del testo è a parte: se non riesce, il resto del report vale lo stesso
  if run testo "$@"; then return 0; fi
  TESTO_OK=0
  echo "ATTENZIONE: la conferma del testo non è riuscita (vedi sopra). La regola del resto non ne dipende: continuo."
}

prova() {  # tutto a secco su 4 immagini per insieme (4 immagini di V al posto di Cityscapes val); riparte da zero
  rm -rf "$OUT/dryrun"
  run sviluppo --dry-run
  run conferma --dry-run
  testo --dry-run
  run report --dry-run
  echo "Prova superata: il codice gira sulla GPU (i numeri della prova non sono risultati)."
}

case "$STEP" in
  prova)    wait_gpu; prova ;;
  sviluppo) wait_gpu; run sviluppo ;;
  conferma) wait_gpu; run conferma $APRI ;;
  testo)    wait_gpu; run testo ;;
  report)   run report ;;
  tutto)
    if [ -z "${TMUX:-}${STY:-}" ]; then
      echo "Consiglio: dura circa un'ora e mezza. Lancialo dentro tmux (tmux new -s resto), così continua anche se cade SSH."
      sleep 3
    fi
    wait_gpu
    prova
    run sviluppo
    run report
    if [ -n "$APRI" ]; then
      if ! run conferma $APRI; then   # quello che c'è si legge lo stesso: il report finale dice che manca la fase B
        echo "ATTENZIONE: la fase B (Cityscapes val) non è riuscita (vedi sopra). Per riprenderla: ./resto.sh conferma apri-verifica e poi ./resto.sh report"
      fi
    else
      echo "Cityscapes val resta chiusa: per la fase B serve ./resto.sh conferma apri-verifica (consenso dell'utente)."
    fi
    if [ "$TESTO_OK" = 1 ]; then testo; fi
    run report
    echo "Fatto. Incolla nel thread l'ULTIMO blocco tra «REPORT (copia da qui)» e «fine del report»."
    echo "Per rivederlo: cat $OUT/breve.md   (report completo: $OUT/report.md)" ;;
esac
