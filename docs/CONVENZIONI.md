# Convenzioni: primo controllo del completamento

Esplorativo, fuori dalla preregistrazione del 6 dicembre: non scrive in `runs/prereg_v1`, non tocca la base
ufficiale e non decide niente là dentro. Riformulazione e regola sono state scritte il 9 dicembre 2026, prima di
addestrare qualsiasi modello e prima di vedere qualsiasi numero di questo studio.

## L'idea in breve

Nel benchmark OVDG-SS la perdita grande non viene dal dominio ma dal vocabolario: S²-Corr tiene le 7 classi viste
intorno a 83-89 di IoU anche fuori dominio, mentre le 12 classi nuove sono a 42 già su Cityscapes. Le classi nuove
peggiori (rider, terrain, train) sono «ritagliate» da una classe vista per convenzione del dataset: in inglese un
ciclista è una persona, in Cityscapes è un rider. La perdita ufficiale (entropia binaria su tutti i pixel, quelli
ignorati con bersaglio tutto a zero) insegna a ogni classe vista la sua convenzione, ma niente consegna i pixel
esclusi al nome nuovo accanto.

Il controllo addestra una seconda base con la stessa ricetta ma senza i pixel ignorati nella perdita (base
«concetto» K): K dovrebbe chiamare «person» anche il ciclista, mentre la base ufficiale O applica la convenzione.
La differenza k − q sulla classe vista (la «massa ritagliata») segna i pixel che la convenzione esclude dal concetto;
il completamento la consegna ai nomi nuovi che la gerarchia mette sotto quella classe (categorie ufficiali di
Cityscapes: person → rider; car → truck, bus, train, motorcycle, bicycle; vegetation → terrain; building → wall,
fence). Codice e colonne in `mmhg/conventions.py`, fasi in `scripts/convenzioni.py`.

## Come si lancia

In una cartella separata (git worktree), dentro tmux. Si può lanciare subito: aspetta da solo che la GPU sia libera
e che finiscano `mmhg.sh`, `pozzi.sh` e `domini.sh`.

    cd ~/mmhg-prereg && git fetch origin claude/project-thread-ro8kua && \
      git worktree add --detach ../mmhg-conv FETCH_HEAD && ../mmhg-conv/convenzioni.sh

Fasi di `./convenzioni.sh` (senza argomenti le fa tutte, ognuna riprende da dove si era fermata):

- `prova`: 30 iterazioni della base concetto e 4 immagini di V, in cartelle `dryrun`; pochi minuti. Stampa la stima
  dei tempi. Se fallisce, ci si ferma qui.
- `addestra`: la base concetto K, circa 2,2 ore. Stessa ricetta della base ufficiale (`scripts/train_base_T.py`,
  stessa config, split T, seme 0); l'unica differenza è la perdita: i pixel ignorati non contano, con lo stesso
  divisore della media ufficiale, così il gradiente di un pixel etichettato è identico a quello di O. Scrive in
  `$MMHG_HOME/base_T_concetto` (e `base_T_concetto_local` per i checkpoint), con `concetto.json`: quante volte è
  stata chiamata la perdita e quanti pixel ha escluso.
- `misura`: prima di leggere qualsiasi immagine di V scrive `rule.json` (la regola) e `setup.json` (gerarchie,
  compresa quella dal testo di O, e sha256 dei pesi); poi O e K su ogni immagine di V, pulita e shift:mixed, con il
  vocabolario a 19 classi. Circa 20 minuti.
- `report`: `report.md`, `report.json` e il blocco da incollare (tra «REPORT (copia da qui)» e «fine del report»).

Output in `$MMHG_HOME/runs/convenzioni_v1`.

## Controlli del codice

- La base concetto deve risultare addestrata dalla perdita mascherata: chiamate > 0, qualche pixel escluso, pesi
  uguali a quelli scritti alla fine dell'addestramento, diversi da quelli di O.
- Regola e impostazione si scrivono prima dei dati; dopo la prima immagine misurata una regola diversa viene
  rifiutata, sia da `misura` sia da `report`.
- Il report confronta la colonna O con la base dello studio a 19 classi della stessa notte (`explore_classes19`,
  sola lettura): stesse immagini, stesso modello, devono dare le stesse matrici di confusione.
- Cityscapes val e i dataset di destinazione non si aprono (la guardia di `run.py`, anche durante l'addestramento).

## La regola (testo nel codice: `RULE_TEXT` in `mmhg/conventions.py`)

MORTA se la mediana dell'AUROC (massa ritagliata del genitore, pixel del figlio contro pixel del genitore) è sotto
0,65 oppure se il completamento non migliora la mIoU a 19 classi su V pulito. VIVA se CC − O ≥ +1,0 punti su V
pulito e ≥ +0,5 su shift:mixed (limite basso al 95% sopra zero), CC batte il controllo con i genitori scambiati e la
media dei due modelli, le 7 viste non scendono più di 0,5 e la mediana AUROC è almeno 0,75. MECCANISMO SÌ, REGOLA NO
se la mediana è almeno 0,75 ma manca altro (una sola revisione del completamento, scelta su R, poi stop). GRIGIA
altrimenti (si ripete su ACDC val).

## Prove su CPU (dati sintetici, modello finto: i numeri non significano niente)

    python tests/test_conventions.py
    python tests/run_convenzioni_fake.py --out /tmp/mmhg_conv_fake
    bash tests/run_convenzioni_sh_fake.sh
