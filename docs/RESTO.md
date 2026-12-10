# Regola del resto: primo controllo

Esplorativo, fuori dalla preregistrazione del 6 dicembre: non addestra niente, non scrive in `runs/prereg_v1` e non
tocca la base. Direzione e regola di lettura sono state scritte il 10 dicembre 2026, prima di qualsiasi numero di
questo controllo.

## L'idea in breve

La perdita ufficiale di S²-Corr è un'entropia binaria sui punteggi sigmoide di tutti i pixel: quelli senza
etichetta (le 12 classi fuori da CS-7 e il vuoto) hanno bersaglio tutto a zero. Ognuno dei 7 punteggi delle classi
viste è quindi addestrato come un rilevatore, «questo pixel è la classe s», con tutto il resto come negativo. Il
controllo delle convenzioni del 10 dicembre ha misurato quanto valgono quei negativi: senza di loro le 12 classi
nuove perdono 13 punti di IoU media (da 34,7 a 21,7 su V) e le 7 viste restano dove sono.

Al momento della prova, però, la decisione ufficiale è il massimo sui 19 punteggi: una classe vista a 0,3 batte
ancora una classe nuova a 0,2, anche se il modello stesso dice che quel pixel più probabilmente non è nessuna
classe vista. I punteggi delle classi nuove non sono mai stati addestrati: il loro livello dice poco, il loro
ordine è quello che sa CLIP.

La regola, per pixel, sui punteggi ufficiali p:

- S è la somma dei 7 punteggi delle classi viste; il resto è max(0, 1 − S), cioè quello che il modello nega alle
  classi viste;
- U è la somma dei 12 punteggi delle classi nuove;
- una classe vista tiene il suo punteggio; una classe nuova u riceve il più grande tra p_u e resto · p_u / U;
- vince il valore più alto.

Nessun parametro, nessuna etichetta, nessun addestramento, un solo passaggio in avanti: gli stessi punteggi,
un'altra decisione. Un pixel si sposta solo da una classe vista alla classe nuova migliore. Parenti da citare:
il «gating» della classificazione zero-shot generalizzata (Socher et al. 2013; Atzmon e Chechik 2019) e lo
scostamento unico delle classi nuove («calibrated stacking», Chao et al. 2016), che qui è un riferimento misurato.

Codice e colonne in `mmhg/remainder.py`, fasi in `scripts/resto.py`.

## Come si lancia

In una cartella separata (git worktree), dentro tmux. Aspetta da solo che la GPU sia libera.

    cd ~/mmhg-prereg && git fetch origin claude/project-thread-tq37h8 && \
      { [ -d ../mmhg-resto ] || git worktree add --detach ../mmhg-resto FETCH_HEAD; } && \
      git -C ../mmhg-resto checkout -q --detach "$(git rev-parse FETCH_HEAD)" && \
      ../mmhg-resto/resto.sh tutto apri-verifica

`apri-verifica` è il consenso ad aprire Cityscapes val (la lista di verifica della preregistrazione, 500 immagini
mai lette): si apre solo se su R la regola supera la soglia. Senza quella parola (`./resto.sh`) Cityscapes val resta
chiusa e la lettura è solo di sviluppo.

Fasi di `./resto.sh` (ognuna riprende da dove si era fermata):

- `prova`: tutte le fasi a secco su 4 immagini per insieme, in `dryrun`; pochi minuti. Al posto di Cityscapes val
  usa 4 immagini di V. Se fallisce, ci si ferma qui.
- `sviluppo` (fase A): scrive `rule.json` e `setup.json` prima di leggere qualsiasi immagine; misura la base con
  il vocabolario a 19 classi su R pulito e fissa in `scelte_R.json` quello che si legge lì (la soglia, la
  confidenza per l'allineamento, i riferimenti); poi V pulito e V nelle versioni notte, nebbia, neve e pioggia di
  Cityscape-Adverse (le immagini scaricate dal controllo dei pozzi). Circa 35 minuti.
- `conferma apri-verifica` (fase B): Cityscapes val pulita e con le alterazioni shift:mixed. Parte solo con la
  soglia superata e con il consenso; scrive `apertura.json`. Circa 15 minuti.
- `testo`: conferma separata della scelta per classe del testo fissata su R il 9 dicembre
  (`explore_text19/assign_*.json`, sola lettura): un passaggio in più per immagine sulle quattro versioni di V e, se
  la fase B è stata fatta, su Cityscapes val. Circa 30 minuti. Se la scelta fissata non c'è, lo dice e basta.
- `report`: `report.md`, `report.json`, `breve.md` e il blocco da incollare (tra «REPORT (copia da qui)» e «fine
  del report»). Per rivederlo: `cat ~/mmhg-prereg/work/runs/resto_v1/breve.md`.

Output in `$MMHG_HOME/runs/resto_v1`.

## Che cosa si misura

Per ogni immagine si salvano le matrici di confusione a 19 classi di 24 decisioni prese sugli stessi punteggi:

- `base`: il massimo ufficiale; `resto@1`: la regola;
- `resto@d`: la regola con il resto moltiplicato per d (curva della dose, da 0,25 a 3);
- `scost@g`: uno scostamento g sui logit di tutte le classi nuove (il concorrente classico; il suo valore migliore
  si conosce solo con le etichette delle classi nuove);
- `rifiuto@t`: dove S è sotto t il pixel va alla classe nuova migliore;
- `puro`: la regola senza il massimo (una classe nuova riceve solo il resto per la sua quota);
- `base_al`, `resto_al`: la base e la regola dopo l'allineamento.

L'allineamento, pensato per i domini alterati, sposta i logit delle classi viste di un numero b calcolato senza
etichette su 64 immagini dell'insieme di prova: la confidenza del modello dove dà un pixel a una classe vista
(logit medio del punteggio migliore, limitato a 8, sui pixel con punteggio almeno 0,5) su R pulito, meno la stessa
confidenza sull'insieme di prova.

In più, senza etichette: l'istogramma della confidenza (per l'allineamento); con le etichette, solo per leggere:
quanti pixel sposta la regola e di che gruppo erano, e quanto il resto separa i pixel delle classi nuove da quelli
delle viste (AUROC).

## Controlli del codice

- Regola, impostazione e scelte su R si scrivono prima dei dati che governano; dopo la prima immagine misurata una
  regola diversa viene rifiutata da ogni fase.
- Nella fase A Cityscapes val, i dataset di destinazione e la cartella val di Cityscape-Adverse non si aprono
  (guardia). La fase B apre solo Cityscapes val, e ogni controllo viene prima della registrazione dell'apertura.
- Il report confronta la colonna `base` su R e V puliti con la base dello studio a 19 classi del 9 dicembre
  (`explore_classes19`, sola lettura): stesse immagini, stesso modello, stesse matrici di confusione.
- La colonna `base` è il massimo ufficiale per costruzione, anche con punteggi saturi uguali.

## La regola di lettura (testo nel codice: `RULE_TEXT` in `mmhg/remainder.py`)

Soglia per aprire i dati freschi: su R pulito la regola guadagna almeno 0,5 punti di mIoU a 19 classi. Sui dati
freschi, in pulito la regola passa se guadagna almeno 1,0 punti con limite basso al 95% sopra zero e le 7 viste non
scendono più di 0,5; sotto disturbo una versione passa se ha limite basso sopra zero sia su val alterata sia sulla
media delle quattro condizioni di Cityscape-Adverse su V. TIENE (passa in pulito e sotto disturbo senza
allineamento), TIENE CON ALLINEAMENTO, TIENE SOLO IN PULITO, PICCOLA (guadagno sopra zero ma sotto 1,0, oppure le
viste scendono troppo), NON TIENE. Con la soglia non superata: FERMA SU R. Senza i dati freschi la stessa lettura
si chiama SOLO SVILUPPO e non è una conferma. I riferimenti (dose e scostamento scelti con le etichette,
scostamento a budget, rifiuto, regola senza il massimo, tetti) non entrano mai nel verdetto. La conferma del testo
ha la sua lettura. Intervalli: bootstrap per sequenza, 2000 ricampionamenti, seme 0.

## Prove su CPU (dati sintetici, modello finto: i numeri non significano niente)

    python tests/test_remainder.py
    python tests/run_resto_fake.py --out /tmp/mmhg_resto_fake
    bash tests/run_resto_sh_fake.sh
