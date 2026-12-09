#!/usr/bin/env bash
# MMHG: le run della preregistrazione «prevedere gli effetti degli adattatori», una fase per volta.
#   ./mmhg.sh aiuto      elenco delle fasi, in ordine
# Ogni fase si può rilanciare: riprende da dove si era fermata. Il log va in $MMHG_HOME/logs.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
[ -f "$HERE/mmhg.env" ] || { echo "Manca mmhg.env: lancia prima ./setup.sh"; exit 1; }
# shellcheck disable=SC1091
source "$HERE/mmhg.env"
CFG="${MMHG_CONFIG:-$HERE/configs/prereg.yaml}"
PY="$MMHG_PY"
OUT="$MMHG_HOME/runs/prereg_v1"
STAGE="${1:-aiuto}"

aiuto() {
  cat <<'EOF'
Fasi, in quest'ordine (dettagli nel README):
  dati       Cityscapes train e val, manifest T/R/V/P congelato, etichette a 7 classi
  prova      prova a secco di tutta la catena sulla GPU (pochi minuti), stima delle ore GPU
  base       addestra la base S²-Corr solo su T (ore; riprende se si interrompe)
  regioni    controllo E0, coppie (c, k) e regioni sulle sonde, anteprime da guardare
  pilota     pilot di 48 ore: J prevede E? (adattatore combo_s0, un blocco)
  diagnosi   solo se il pilot dice ERRORE NEL CODICE: differenze centrali e J rifatte in due modi (qualche minuto)
  margine    controllo del margine (E1) con il controllo del rumore obbligatorio
  classi     dopo il margine, esplorativo e fuori dalla preregistrazione: i guadagni per classe si ripetono? (secondi)
  classi19   dopo il margine, esplorativo e fuori dalla preregistrazione: 19 classi e scelta per classe (GPU, circa un'ora)
  classi_testo dopo il margine, esplorativo e fuori dalla preregistrazione: quanto addestrare il testo, classe per classe (GPU, meno di un'ora)
  confronti  dopo classi19 e classi_testo: la scelta senza etichette batte le scelte già note? (secondi)
  completo   esperimento completo: adattatori, firme, selettori, test per blocco, sviluppo congelato
  verifica   apre Cityscapes val UNA volta e scrive il report finale
  stato      cosa è fatto e cosa viene dopo
  pacchetto  zip con report, figure, tabelle e log da mandare (niente immagini di Cityscapes, niente pesi)
EOF
}

run() { "$PY" "$HERE/scripts/run.py" "$@" --config "$CFG"; }

decision_of() {  # decisione registrata in un file json (o "nessuna")
  "$PY" -c "import json,sys; print(json.load(open(sys.argv[1])).get('decision','nessuna'))" "$1" 2>/dev/null || echo nessuna
}

long_stage_hint() {
  if [ -z "${TMUX:-}${STY:-}" ]; then
    echo "Consiglio: questa fase dura a lungo. Lanciala dentro tmux (tmux new -s mmhg), così continua anche se cade SSH."
    sleep 3
  fi
}

case "$STAGE" in
  aiuto|help|-h|--help) aiuto; exit 0 ;;
  dati|prova|base|regioni|pilota|diagnosi|margine|classi|classi19|classi_testo|confronti|completo|verifica|stato|pacchetto) ;;
  *) echo "Fase sconosciuta: $STAGE"; aiuto; exit 1 ;;
esac

mkdir -p "$MMHG_HOME/logs"
LOG="$MMHG_HOME/logs/${STAGE}_$(date +%Y%m%d_%H%M%S).log"
exec > >(tee -a "$LOG") 2>&1
echo "== fase $STAGE · $(date '+%Y-%m-%d %H:%M') · log: $LOG"
cd "$HERE"

case "$STAGE" in  # ogni fase dopo «dati» ha bisogno del manifest che «dati» scrive alla fine
  prova|base|regioni|pilota|diagnosi|margine|classi|classi19|classi_testo|confronti|completo|verifica)
    MAN="$("$PY" -c "import sys; sys.path.insert(0, sys.argv[1]); from mmhg.config import load_yaml; print(load_yaml(sys.argv[2])['paths']['manifest'])" "$HERE" "$CFG")"
    if [ ! -f "$MAN" ]; then
      echo "La fase dati non è finita (manca $MAN). Lancia prima ./mmhg.sh dati e guarda il suo messaggio finale."
      exit 1
    fi ;;
esac

case "$STAGE" in
dati)
  CS="$MMHG_HOME/data/cityscapes"
  if [ ! -f "$CS/prepare_report.json" ]; then
    if [ -n "${CITYSCAPES_DIR:-}" ]; then
      "$PY" scripts/prepare_cityscapes.py --source "$CITYSCAPES_DIR" --out "$CS"
    else
      ZIPS="${CITYSCAPES_ZIPS:-$MMHG_HOME/data/zips}"
      mkdir -p "$ZIPS"
      if [ ! -f "$ZIPS/gtFine_trainvaltest.zip" ] || [ ! -f "$ZIPS/leftImg8bit_trainvaltest.zip" ]; then
        echo "Scarico Cityscapes (circa 11 GB) dal sito ufficiale: servono utente e password del sito."
        "$(dirname "$PY")/csDownload" -d "$ZIPS" -r gtFine_trainvaltest.zip leftImg8bit_trainvaltest.zip
      fi
      "$PY" scripts/prepare_cityscapes.py --zips "$ZIPS" --out "$CS"
    fi
  fi
  run manifest          # T/R/V/P congelati una volta sola, e la lista di Cityscapes val (solo i nomi dei file)
  run labels
  echo "Prossimo passo: ./mmhg.sh prova"
  ;;

prova)
  # Tutto a secco, con la testa non addestrata (--weights ""): verifica il codice sulla GPU, non produce risultati.
  # Riparte sempre da zero: le cartelle della prova non servono ad altro, e riusarle fa rifiutare il congelamento.
  rm -rf "$OUT/dryrun" "$MMHG_HOME/base_T_local/dryrun"
  "$PY" scripts/train_base_T.py --config "$CFG" --dry-run          # 30 iterazioni: tempo e memoria della base
  run e0 --weights ""
  run profile --weights ""
  for s in train_adapters pairs regions pilot_block pilot_measure pilot_report collect_utilities e1_report \
           train_full signatures collect_full centroids selector_dev block_test freeze collect_verification final_report; do
    run "$s" --dry-run --weights ""
  done
  echo "Prova superata: ogni passo gira sulla GPU (i numeri della prova non sono risultati)."
  "$PY" -c "
import json, sys
est = json.load(open(sys.argv[1]))
h = est['prereg']['hours']
try:
    b = json.load(open(sys.argv[2])).get('est_hours_full_training')
except OSError:
    b = None
print('Ore GPU stimate su questa macchina (costi unitari misurati ora):')
if b:
    print(f'  {\"base su T (20.000 iterazioni)\":<34} {b:6.2f} h')
for k, v in h.items():
    print(f'  {k:<34} {v:6.2f} h')
pm = sum(v for k, v in h.items() if k.startswith(('pilota', 'margine')))
cap = est.get('cap_gpu_hours')
if cap and pm > cap:
    print(f'ATTENZIONE: pilot e controllo del margine superano il tetto del piano ({pm:.1f} h contro {cap} h). Scrivimi prima di andare avanti.')
" "$OUT/profile_estimate.json" "$MMHG_HOME/base_T_local/dryrun/base_T_summary.json"
  echo "Dettagli: $OUT/profile_estimate.json. Prossimo passo: ./mmhg.sh base"
  ;;

base)
  long_stage_hint
  if [ -f "$MMHG_HOME/base_T/model_final.pth" ]; then
    echo "Base già addestrata: $MMHG_HOME/base_T/model_final.pth"
  else
    "$PY" scripts/train_base_T.py --config "$CFG" --resume
  fi
  echo "Prossimo passo: ./mmhg.sh regioni"
  ;;

regioni)
  run e0                # con la base vera: deve passare
  run pairs
  run regions
  echo "Guarda le anteprime prima del pilot: $OUT/regions/preview"
  echo "(verde = interno, giallo = bordo, rosso = sfondo verificato). Se qualcosa non torna, fermati e scrivimi."
  echo "Prossimo passo: ./mmhg.sh pilota"
  ;;

pilota)
  long_stage_hint
  run train_adapters --only combo_s0
  run pilot_block       # blocco fissato prima di qualunque misura
  run pilot_measure
  run pilot_report
  d=$(decision_of "$OUT/pilot/decision.json")
  echo "Esito del pilot: $d"
  echo "Report: $OUT/pilot/report.md (figura: $OUT/pilot/figure_scatter.png)"
  case "$d" in
    "ERRORE NEL CODICE")
      echo "Il controllo del codice non è passato: non andare avanti. Mandami queste righe e la tabella di ./mmhg.sh diagnosi (lanciala se non l'hai già fatto)."
      exit 1 ;;
    "REGOLE NON APPLICABILI")
      echo "La preregistrazione non decide questo caso: scrivimi con il report prima di andare avanti." ;;
    *) echo "Prossimo passo: ./mmhg.sh margine" ;;
  esac
  ;;

diagnosi)
  [ -f "$OUT/pilot/block_choice.json" ] || { echo "Il pilot non è ancora partito: lancia prima ./mmhg.sh pilota."; exit 1; }
  run pilot_diag
  echo "Diagnosi: $OUT/pilot/diagnosis.md (entra anche nello zip di ./mmhg.sh pacchetto)"
  ;;

classi)
  [ -f "$OUT/utilities.csv" ] || { echo "Mancano le misure del margine: lancia prima ./mmhg.sh margine."; exit 1; }
  run class_gate
  ;;

classi19)
  [ -f "$OUT/utilities.csv" ] || { echo "Mancano le misure del margine: lancia prima ./mmhg.sh margine."; exit 1; }
  long_stage_hint
  run classes19
  run classes19_report
  echo "Report: $OUT/explore_classes19/report19.md"
  ;;

classi_testo)
  [ -f "$OUT/utilities.csv" ] || { echo "Mancano le misure del margine: lancia prima ./mmhg.sh margine."; exit 1; }
  long_stage_hint
  run classes19_text
  run classes19_text_report
  echo "Report: $OUT/explore_text19/report_text19.md"
  ;;

confronti)
  run classes19_compare
  ;;

margine)
  d=$(decision_of "$OUT/pilot/decision.json")
  case "$d" in
    nessuna) echo "Il pilot non ha ancora un esito: lancia prima ./mmhg.sh pilota."; exit 1 ;;
    "ERRORE NEL CODICE")
      echo "Il pilot ha trovato un errore nel codice: va corretto e il pilot rilanciato (./mmhg.sh pilota) prima del margine."
      exit 1 ;;
  esac
  long_stage_hint
  run train_adapters    # gli altri tre adattatori del seme 0 (combo_s0 viene riusato)
  run collect_utilities # registra prima dei dati che il controllo del rumore è obbligatorio
  run e1_report
  d=$(decision_of "$OUT/e1_clean.json")
  echo "Controllo del margine: $d (report: $OUT/e1_clean.md)"
  if [ "$d" = CONTINUE ]; then echo "Prossimo passo: ./mmhg.sh completo"
  else echo "L'esperimento completo non parte (preregistrazione, sezione 5.2). Scrivimi con il report."; fi
  ;;

completo)
  long_stage_hint
  d=$(decision_of "$OUT/e1_clean.json")
  [ "$d" = CONTINUE ] || { echo "Il controllo del margine dice «$d», non CONTINUE: l'esperimento completo non parte."; exit 1; }
  run train_full        # secondo seme + haze e JPEG (solo per la verifica)
  run signatures        # E a due intensità, partizione casuale, J per blocco se il pilot l'ha tenuta
  run collect_full
  run centroids
  run selector_dev
  run block_test
  run freeze            # da qui in poi nessuna scelta di sviluppo può cambiare
  echo "Sviluppo congelato. Test per blocco: $OUT/blocktest/report.md"
  echo "Prossimo passo: ./mmhg.sh verifica (apre Cityscapes val una volta sola)"
  ;;

verifica)
  opened=$("$PY" -c "import json,sys; print(json.load(open(sys.argv[1])).get('opened_at') or '')" "$OUT/verification_lock.json" 2>/dev/null || true)
  if [ -z "$opened" ]; then
    echo "Stai per aprire la verifica (Cityscapes val). Si apre una volta sola: dopo, nessuna scelta di sviluppo"
    echo "può più cambiare. Lo sviluppo è congelato in $OUT/verification_lock.json."
    if [ "${MMHG_CONFERMA:-}" != APRI ]; then
      read -r -p "Scrivi APRI per continuare: " ans
      [ "$ans" = APRI ] || { echo "Non aperta."; exit 1; }
    fi
  else
    echo "Verifica già aperta il $opened: completo solo ciò che manca e riscrivo il report."
  fi
  run collect_verification
  run final_report
  echo "Report finale: $OUT/final/report.md"
  ;;

stato)
  run status
  ;;

pacchetto)
  "$PY" scripts/pack_report.py "$MMHG_HOME"
  ;;
esac
