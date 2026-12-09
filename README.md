# MMHG · run della preregistrazione

Questo repository lancia le run descritte nel documento «MMHG · Preregistrazione: prevedere gli effetti degli adattatori» (6 dicembre 2026): il pilot di 48 ore, il controllo del margine e l'esperimento completo, fino al report finale sulla verifica. Gira su una macchina Linux con una GPU NVIDIA, a cui ti colleghi via SSH.

Ogni soglia e ogni regola di decisione sta in `configs/prereg.yaml` ed è quella del documento. Non vanno cambiate dopo aver visto i dati.

## Cosa serve

- Linux con una GPU NVIDIA da circa 24 GB (per esempio RTX 3090 o 4090, A5000, A10, L4) e il driver installato: `nvidia-smi` deve rispondere.
- Circa 60 GB liberi su disco, `git` 2.29 o più recente (questo repository usa il formato SHA-256 di GitHub; Ubuntu 22.04 e successive vanno bene), `curl` e un compilatore C++ (`sudo apt install git curl build-essential`).
- Accesso a internet verso GitHub, PyPI, download.pytorch.org, huggingface.co e cityscapes-dataset.com.
- Un account Cityscapes, oppure una copia di Cityscapes già scaricata (con `leftImg8bit` e `gtFine`, train e val).
- `tmux`, per le fasi lunghe: se la connessione SSH cade, la run continua.

GPU della serie RTX 50 o B200 non vanno bene: S²-Corr fissa torch 2.0.0, che non le supporta. In quel caso `setup.sh` si ferma e lo dice.

## 1. Clonare e preparare (una volta)

Il repository è privato, quindi la macchina deve avere una chiave SSH registrata sul tuo account GitHub. Lo verifichi prima di clonare con `ssh -T git@github.com`: deve rispondere con il tuo nome utente.

```bash
git clone git@github.com:DanielSan-hub/mmhg-prereg.git
cd mmhg-prereg
./setup.sh
```

`setup.sh` crea un ambiente Python 3.10 separato, installa torch 2.0.0, xformers 0.0.19 (serve all'attenzione di EVA-CLIP; `setup.sh` controlla sulla GPU che dia gli stessi numeri della formula esplicita), S²-Corr al commit del piano, Detectron2 e scarica i pesi EVA02-CLIP-B-16. Mette tutto in `./work`. Se quel disco è piccolo, scegli un'altra cartella: `MMHG_HOME=/disco/grande ./setup.sh`. Alla fine prova il codice MMHG su un modello giocattolo e scrive `mmhg.env`, che i comandi successivi leggono. Si può rilanciare: rifà solo ciò che manca.

## 2. Le run, in ordine

Ogni fase è un comando. Ogni comando si può rilanciare e riprende da dove si era fermato. Il log di ogni lancio va in `work/logs`. Per le fasi lunghe apri prima una sessione tmux: `tmux new -s mmhg`; ti stacchi con `Ctrl-b d` e rientri con `tmux attach -t mmhg`.

```bash
./mmhg.sh dati       # Cityscapes, divisione T/R/V/P congelata, etichette a 7 classi
./mmhg.sh prova      # prova a secco di tutta la catena sulla GPU, stima delle ore
./mmhg.sh base       # la base S²-Corr addestrata solo su T
./mmhg.sh regioni    # controlli E0, coppie di classi, regioni sulle sonde
./mmhg.sh pilota     # il pilot di 48 ore: J prevede E?
./mmhg.sh margine    # il controllo del margine, con il controllo del rumore
./mmhg.sh completo   # l'esperimento completo, fino allo sviluppo congelato
./mmhg.sh verifica   # apre Cityscapes val una volta sola e scrive il report finale
./mmhg.sh stato      # cosa è fatto e qual è il prossimo comando
./mmhg.sh pacchetto  # raccoglie i report in uno zip da mandarmi
```

Se la macchina ha più GPU, scegli quale usare così: `CUDA_VISIBLE_DEVICES=1 ./mmhg.sh pilota`.

Qui sotto, che cosa fa ogni fase e che cosa guardare alla fine.

**dati.** Se non trova Cityscapes, lo scarica dal sito ufficiale (circa 11 GB) e ti chiede utente e password del sito. Se lo hai già, indica la cartella: `CITYSCAPES_DIR=/percorso/cityscapes ./mmhg.sh dati`; lì non viene scritto nulla. Poi congela una volta per tutte la divisione per città di Cityscapes train in T (base e adattatori), R (addestramento del selettore), V (soglie) e le 64 sonde P, prese da T. Di Cityscapes val, la verifica, legge solo i nomi dei file.

**prova.** Esegue ogni passo su pochissime immagini con la testa non addestrata. Serve a scoprire un problema sulla tua GPU prima di spendere ore. I numeri della prova non sono risultati e restano in `runs/prereg_v1/dryrun`. Anche la prova non apre Cityscapes val: al suo posto usa quattro immagini di V. Alla fine stampa le ore GPU stimate per ogni fase, misurate sulla tua macchina.

**base.** Addestra la base S²-Corr con la ricetta ufficiale, ma solo sulle immagini di T (dettagli in `docs/BASELINE.md`). Gli autori riportano circa 2 ore su una RTX 3090; sulla tua macchina non è ancora misurato. Se si interrompe, rilancia lo stesso comando: riparte dall'ultimo salvataggio.

**regioni.** Ripete i controlli E0 con la base vera (devono passare tutti), poi fissa per ogni classe c la concorrente k, cioè la classe con cui la base la confonde più spesso su T. Sulle sonde disegna le tre regioni: interno, bordo e sfondo verificato. **Prima del pilot guarda le anteprime** in `work/runs/prereg_v1/regions/preview`: verde è l'interno, giallo il bordo, rosso lo sfondo verificato. Se qualcosa non torna, fermati e scrivimi.

**pilota.** Addestra l'adattatore `combo_s0`, sceglie il suo blocco con la correzione più grande prima di misurare qualunque cosa, poi su 32 sonde confronta l'effetto misurato E con la previsione αJ. Su quattro immagini controlla il codice con le differenze centrali. Il report è `work/runs/prereg_v1/pilot/report.md`, con la figura a dispersione. Le decisioni possibili sono quelle della sezione 5.1 del documento: si esegue l'esperimento completo con J, si toglie J, oppure c'è un errore nel codice. In un caso il documento non dice cosa fare: se le regole non si possono calcolare (nessun punto abbastanza grande), il report scrive «REGOLE NON APPLICABILI» e la scelta passa a te. Se il report dice «ERRORE NEL CODICE», la fase si ferma e `margine` non parte: `./mmhg.sh diagnosi` (qualche minuto) rifà il controllo con le due letture di z, vecchia e nuova, e scrive `work/runs/prereg_v1/pilot/diagnosis.md`.

**margine.** Addestra gli altri tre adattatori del seme 0 e misura, sulla parte V, quanto l'oracolo per immagine supera il miglior candidato fisso. Il controllo del rumore è obbligatorio (approvato il 6 dicembre) e il comando lo registra prima di raccogliere i dati. Se la decisione non è CONTINUE, l'esperimento completo non parte.

**classi** (esplorativo, aggiunto il 9 dicembre dopo lo STOP del margine, fuori dalla preregistrazione: non decide niente in essa). Rilegge le matrici di confusione già salvate dal margine, senza GPU, e chiede se i guadagni per classe degli adattatori si ripetono fra due metà di V scelte a caso, mille volte. Scrive `work/runs/prereg_v1/class_gate.md`. Il valore medio dei migliori per classe viene da candidati diversi, quindi è un tetto ottimistico, non una segmentazione che un solo modello produce.

**classi19** (esplorativo, aggiunto il 9 dicembre, fuori dalla preregistrazione: non decide niente in essa). Usa la GPU per circa un'ora. Fa girare la base, i quattro adattatori del margine e gli stessi a intensità doppia sulle 19 classi di Cityscapes, su R e su V, pulite e con i disturbi. Sceglie su R un candidato per ogni classe, in quattro modi: con le etichette di tutte le classi (un oracolo), con le sole etichette delle 7 classi viste, con le 7 viste più il testo per le classi nuove, e senza etichette con l'entropia. Scrive le scelte in un file prima di leggere V. Su V applica ogni scelta prendendo il punteggio di ogni classe dal suo candidato, e confronta il risultato con il miglior candidato fisso scelto su R. Le etichette delle 12 classi nuove servono solo a misurare e all'oracolo. Scrive `work/runs/prereg_v1/explore_classes19/report19.md`. La regola di lettura è fissata nel codice (`mmhg/classes19.py`) prima dei dati.

**classi_testo** (esplorativo, aggiunto il 9 dicembre, fuori dalla preregistrazione). Usa la GPU per meno di un'ora. S²-Corr addestra anche una parte del codificatore del testo sulle 7 classi viste; le classi nuove potrebbero stare meglio con un testo più vicino a quello pre-addestrato. Questa fase prova cinque gradi di addestramento del testo (da quello della base a quello pre-addestrato), sceglie su R un grado per ogni classe, scrive le scelte prima di leggere V e su V applica la scelta in un solo passaggio, mescolando gli embedding delle classi: in uso non costa niente in più. Scrive `work/runs/prereg_v1/explore_text19/report_text19.md`; la regola di lettura è in `mmhg/textside.py`.

**pozzi** (esplorativo, aggiunto il 9 dicembre, fuori dalla preregistrazione, con il suo script `./pozzi.sh` e non dentro `mmhg.sh`). Scarica da Cityscape-Adverse le immagini di V in cinque versioni della stessa scena (originale, notte, nebbia, neve, pioggia), misura sulla base i token di norma molto alta dell'encoder visivo (i pozzi) e prova una correzione senza addestramento con un controllo casuale. Circa un'ora di GPU, uscita in `$MMHG_HOME/runs/pozzi_v1`. Ipotesi, regola e comando in `docs/POZZI.md`.

**completo.** Addestra il secondo seme di ogni famiglia e gli adattatori haze e JPEG, che entrano solo nella verifica. Calcola le firme (E a due intensità, E su una partizione casuale, J per blocco se il pilot l'ha tenuta), raccoglie i dati di sviluppo, addestra i selettori con l'esclusione di una famiglia alla volta, esegue il test per blocco e congela lo sviluppo: da lì in poi nessun file che fissa una scelta può cambiare.

**verifica.** Ti chiede di scrivere APRI, perché Cityscapes val si apre una volta sola. Se un file dello sviluppo è cambiato dopo il congelamento, si rifiuta. Il report finale è `work/runs/prereg_v1/final/report.md`: le due ipotesi, ogni confronto con il suo intervallo di confidenza ed esito (positivo, negativo o inconcludente), il danno sulle 12 classi mai annotate, i falsi positivi e i costi.

## 3. Cosa è provato e cosa no

- Il codice MMHG è provato solo su CPU, con dati sintetici e uno S²-Corr finto (`tests/`). Il codice ufficiale di S²-Corr non è mai stato eseguito: il mio ambiente non ha GPU e non raggiunge i siti dei pesi. I primi controlli veri sono `./mmhg.sh prova` e E0 sulla tua macchina.
- Nessun numero di questo repository è un risultato. Le ore della fase prova sono misurate sulla tua GPU; i tempi degli autori sono riferiti, non misurati da noi.
- J non è più economica di E per una libreria piccola. E costa un passaggio in avanti per sonda e per adattatore; J costa un calcolo della derivata per sonda, coppia di classi e regione, fino a 21 per sonda. I vantaggi di J sono altri: una sola derivata serve tutti gli adattatori e si somma sui blocchi, ed è questo che rende economico il test per blocco.

## 4. Se qualcosa va storto

Rilancia lo stesso comando: riprende. Se si ferma di nuovo, mandami le ultime 30 righe del log (in `work/logs`) e l'uscita di `./mmhg.sh stato`. Il messaggio «Please 'pip install apex'» si può ignorare: senza apex EVA-CLIP usa la LayerNorm di torch al posto di quella fusa, che calcola la stessa cosa. Per mandarmi i risultati di una fase usa `./mmhg.sh pacchetto`: crea uno zip con report, figure e tabelle, senza immagini di Cityscapes né pesi.

Due cose non vanno fatte a mano: cambiare una soglia in `configs/prereg.yaml` dopo aver visto dei dati, e cancellare file in `work/runs/prereg_v1` per rifare una scelta già fissata (blocco del pilot, coppie di classi, sviluppo congelato).

## 5. Scelte approvate e cosa resta fuori

Approvate il 6 dicembre 2026 (sezione 10 del documento): il controllo del rumore come condizione del controllo del margine; Cityscapes val come verifica, aperta una volta; haze e JPEG solo nella verifica; le altre 12 classi di Cityscapes solo per misurare il danno. Non approvati, e quindi non lanciati da `mmhg.sh`: le aggiunte della versione 2 (repliche di seme, fusioni) e la diagnostica a vocabolario aperto. Il loro codice resta nel repository, spento.

## Contenuto

| Percorso | Cosa contiene |
|---|---|
| `setup.sh`, `mmhg.sh` | preparazione e fasi |
| `configs/prereg.yaml` | tutte le impostazioni e le soglie preregistrate |
| `scripts/run.py` | i passi richiamati da `mmhg.sh` (`python scripts/run.py --help`) |
| `scripts/train_base_T.py`, `scripts/prepare_cityscapes.py` | base su T, preparazione di Cityscapes |
| `mmhg/` | adattatori, regioni, E e J, pilot, selettore, analisi finale |
| `tests/` | prove con dati sintetici e modello finto (CPU) |
| `docs/` | corrispondenza fra documento e codice, ricetta della base, inventario |
