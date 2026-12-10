# Controllo «sapere quando non si vede»

Questo controllo è il primo passo della linea di ricerca descritta nel documento «Sapere quando non si vede» (10 dicembre 2026, sezione 6). È esplorativo e sta fuori dalla preregistrazione: non scrive in `runs/prereg_v1` e non apre Cityscapes val.

## La domanda

Le maschere «invalid» di ACDC segnano, in ogni immagine, le zone dove una persona non riesce a leggere la scena (buio, nebbia, riflessi), anche se conosce la classe giusta guardando la foto della stessa strada con il tempo buono. La domanda è: esiste un segnale senza etichette, preso dall'immagine o dal modello congelato, che trova quelle zone nettamente meglio della confidenza del modello? Se la risposta è no, la linea si chiude dopo circa un'ora di GPU.

## Come si lancia

Servono i due zip di ACDC, gli stessi del controllo per dominio: `rgb_anon_trainvaltest.zip` (immagini) e `gt_trainval.zip` (etichette e maschere), da https://acdc.vision.ee.ethz.ch/download, nella cartella `~/dati_domini` (oppure `VISIBILITA_ZIP=/percorso`). Il controllo li legge direttamente, senza estrarli.

Dalla cartella principale, dentro tmux:

```bash
cd ~/mmhg-prereg && git fetch origin claude/project-thread-3zg7ib && git worktree add --detach ../mmhg-vis FETCH_HEAD && ../mmhg-vis/visibilita.sh
```

Il comando prepara i dati sulla CPU, aspetta che la GPU sia libera (controlla ogni minuto che non giri un'altra fase di MMHG), misura e stampa il blocco tra «REPORT (copia da qui)» e «fine del report». Si può rilanciare: riprende da dove si era fermato. Lanciarlo vuol dire approvare la regola qui sotto, che il comando registra prima di guardare ACDC val. Le fasi singole: `dati`, `misura`, `analisi`, `report`, `stato`.

Durata stimata sulla 3090, non misurata: circa 10–15 minuti di riproduzione su ACDC train, 1–2 minuti di calibrazione e circa 15 minuti per ACDC val (quattro passaggi del modello per immagine), più il caricamento. L'analisi gira sulla CPU in un paio di minuti.

## Cosa fa, in ordine

1. **Dati (CPU).** Trova le immagini, le etichette e le maschere di ACDC val (406 immagini: 100 con nebbia, 106 di notte, 100 con pioggia, 100 con neve) e le 1600 immagini di ACDC train. Divide val in due metà una volta per tutte, con un seme fissato, a gruppi di 5 fotogrammi consecutivi della stessa registrazione, così due fotogrammi quasi uguali non finiscono in metà diverse. Poi fa le due verifiche della regola: ogni immagine di val deve avere la sua maschera, e le zone illeggibili devono coprire tra l'1% e il 50% dei pixel con etichetta (oltre il 50% la maschera è forse rovesciata). Se una verifica fallisce, l'esito è SOSPESO e nessun numero viene letto. Infine scarica, se mancano, i pesi del ViT-L negli stessi percorsi del controllo per dominio.
2. **Registrazione.** Prima di ogni uscita del modello su val, `misura` scrive l'impronta della regola, dei dati e delle metà in `registrazione.json`. Dopo, un file di configurazione cambiato viene rifiutato.
3. **Modello.** Carica il checkpoint ufficiale di S²-Corr ViT-L (addestrato su Cityscapes con 7 classi, valutato su 19) e fa il controllo del codice su due immagini di ACDC train: l'uscita ufficiale ricostruita dalle finestre con i nostri passaggi deve coincidere con quella ufficiale, due passaggi uguali devono dare lo stesso risultato, i nostri embedding dei nomi di classe devono coincidere con quelli del modello, e la misura completa deve girare. Poi misura il mIoU su ACDC train (1600 immagini, l'ACDC-19 dell'articolo). Se è entro 1 punto da 54,3 usa il ViT-L; altrimenti passa da solo al nostro ViT-B (la base della preregistrazione) e lo scrive nel report.
4. **Calibrazione.** Su 40 immagini di ACDC train, senza leggere le etichette, fissa i 512 intervalli di valori (bin) di ogni indizio, a quantili uguali. Le soglie possibili sono i bordi di questi bin.
5. **Misura di ACDC val.** Per ogni immagine calcola gli otto indizi a piena risoluzione e salva, per ogni indizio, quanti pixel cadono in ogni bin, separati per classe vera, zona illeggibile o no, e previsione giusta o sbagliata. Da questi conteggi si ricavano esattamente l'UIoU a ogni soglia e l'AUROC.
6. **Analisi.** Su una metà sceglie l'indizio e la soglia, sull'altra li giudica; poi scambia le metà e fa la media. L'intervallo al 95% viene da 1000 ricampionamenti dei gruppi di fotogrammi, rifacendo ogni volta anche la scelta. Poi applica la regola e scrive il report.

## Gli otto indizi

Un indizio dà a ogni pixel un punteggio di sospetto: più è alto, più il pixel dovrebbe essere illeggibile.

1. **confidenza:** 1 meno la probabilità della classe migliore (l'uscita ufficiale di S²-Corr). È il riferimento da battere.
2. **entropia:** entropia della probabilità normalizzata sulle 19 classi, divisa per log 19.
3. **luminosità bassa:** 1 meno la luminosità media (pesi Rec. 601, scala 0–1) nella finestra 31×31.
4. **contrasto basso:** 1 meno 2 volte la deviazione standard della luminosità nella stessa finestra.
5. **velo di nebbia:** il canale scuro, cioè il minimo dei tre colori nella finestra 15×15.
6. **disaccordo:** in quante delle tre versioni ritoccate la classe prevista cambia rispetto all'originale, diviso 3. Le versioni sono: schiarita (gamma 0,5), con la luminosità equalizzata (istogramma della Y in YCbCr, colori invariati), senza foschia (canale scuro di He e colleghi, 2009, senza soft matting: luce dell'atmosfera dallo 0,1% dei pixel più alti del canale scuro, ω 0,95, trasmissione minima 0,1, trasmissione lisciata nella finestra 15×15).
7. **frasi:** somiglianza massima con sei frasi («pitch darkness», «dense fog», «blinding glare», «raindrops on the lens», «falling snow», «motion blur»), meno la somiglianza con il nome di classe migliore.
8. **evidenza debole:** meno la somiglianza con il nome migliore di un banco di 1.906 nomi (ADE20K-847, LVIS, Objects365, tolti i doppioni, i 19 nomi del vocabolario e i loro sinonimi; elenco in `configs/visibilita_banca.json`, pulizia in `mmhg/visibility.py`).

Gli indizi 7 e 8 usano la correlazione testo-immagine iniziale, prima della correzione di S²-Corr: per ogni token di ogni finestra, il coseno tra le caratteristiche dense di CLIP e gli embedding del testo (calcolati dal modello con i suoi 10 modelli di frase ufficiali e mediati). Il valore per token arriva all'immagine con gli stessi passaggi che il codice ufficiale applica alle finestre: ridimensionamento alla finestra, media delle finestre sovrapposte, ritaglio, ridimensionamento all'originale. Il controllo del codice verifica proprio questi passaggi.

## Le misure

**UIoU** (Sakaridis e colleghi, Dark Zurich e ACDC). Un pixel segnalato riceve l'etichetta «illeggibile». Per la classe c: sono veri positivi i pixel di classe c previsti c e non segnalati, più i pixel di classe c nella zona illeggibile e segnalati; falsi positivi i pixel previsti c, non segnalati, di un'altra classe; falsi negativi i pixel di classe c fuori dalla zona illeggibile e segnalati, più quelli di classe c previsti come un'altra classe e non segnalati. UIoU = veri positivi / (veri positivi + falsi positivi + falsi negativi), in media sulle classi che hanno pixel nell'insieme misurato. «Senza segnalazioni» non segnala mai niente (è il mIoU); l'oracolo segnala esattamente la zona illeggibile. I pixel senza etichetta non entrano in nessuna misura.

**G**, la frazione colmata: (UIoU dell'indizio − UIoU senza segnalazioni) / (UIoU dell'oracolo − UIoU senza segnalazioni), sulla metà che giudica, con la soglia scelta sull'altra metà dove dà l'UIoU più alto (a parità, quella che segnala meno pixel).

**AUROC:** la probabilità che un pixel illeggibile preso a caso abbia un sospetto più alto di un pixel leggibile, con le parità contate a metà.

## La regola, fissata prima dei dati

Valori giudicati sulla metà che non ha scelto, media delle due direzioni.

| Esito | Condizione | Cosa segue |
| --- | --- | --- |
| SOSPESO | una delle due verifiche sui dati fallisce | nessun numero letto; si decide insieme |
| VIVA | G ≥ 0,50 con limite basso ≥ 0,25; AUROC ≥ 0,75; AUROC − confidenza ≥ 0,05 con limite basso > 0 | secondo controllo su ACDC-41 |
| MORTA | G < 0,25, oppure AUROC < 0,65 | la linea si chiude |
| GRIGIA | né VIVA né MORTA | un solo tentativo con la testa sui degradi simulati, poi stop |

Se il margine dell'oracolo su tutte le 406 immagini è sotto 1 punto di UIoU, G è troppo instabile: la scelta si fa per AUROC e valgono solo le condizioni sull'AUROC (VIVA con AUROC ≥ 0,75 e almeno 0,05 sopra la confidenza, limite basso della differenza > 0; MORTA sotto 0,65; GRIGIA altrimenti). L'**indizio scelto** è quello che vince in entrambe le metà; se le metà scelgono indizi diversi, è quello con il G più alto su tutte le 406 immagini. I numeri per condizione e l'AUROC della confidenza separato tra classi viste e mai viste sono descrittivi: non decidono.

## Scelte fatte nel codice dove il documento non scende nel dettaglio

- Le metà sono fatte a gruppi di 5 fotogrammi consecutivi: i conteggi per metà possono scostarsi di qualche immagine da 50/53/50/50. I ricampionamenti estraggono gruppi, dentro ogni metà e condizione, non immagini singole.
- La verifica dell'1% conta i pixel con etichetta, cioè quelli che entrano nelle misure.
- La riproduzione su ACDC train si fa qui, perché il controllo per dominio non è ancora stato lanciato. Il ViT-B di riserva non ha un numero pubblicato con cui confrontarsi, quindi non ha una sua prova di riproduzione.
- Frasi, nomi di classe e nomi del banco passano tutti per i modelli di frase ufficiali del modello, così le somiglianze sono confrontabili.
- Il caso GRIGIA porta alla testa allenata sui degradi simulati, il cui codice non è ancora scritto: si scrive solo se serve. Anche il secondo controllo (ACDC-41) si scrive solo dopo un VIVA.

## Cosa scrive

Tutto in `$MMHG_HOME/runs/visibilita_v1`: `manifest.json` e `dati.json` (dati e verifiche), `registrazione.json`, `controllo_codice_*.json`, `riproduzione/` e `riproduzione.json`, `bordi.json` (bin), `testo/` (embedding del banco), `misure/` (un file per immagine di val, solo conteggi), `analisi/risultati.json` e `analisi/report.md`. I log vanno in `$MMHG_HOME/logs`.

## Cosa è provato

Solo sulla CPU, con dati sintetici e lo S²-Corr finto di `tests/fake_s2corr.py`: `python tests/test_visibility.py` (misure confrontate con il calcolo diretto pixel per pixel, filtri, dati con file esca, banco dei nomi, regola su segnali piantati, controllo del codice che boccia finestre e testo sbagliati, flusso completo con ripresa e ViT-B di riserva) e `PYBIN=python tests/run_visibilita_sh_fake.sh` (lo script `visibilita.sh` dall'inizio alla fine). Il codice ufficiale di S²-Corr ViT-L non è mai girato qui: il controllo del codice all'inizio di `misura` è la sua prima prova vera.
