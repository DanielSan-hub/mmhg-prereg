# MMHG · studio esplorativo su S²-Corr

Codice, regole di lettura e risultati di uno studio sulla segmentazione semantica a vocabolario aperto con cambio di dominio, costruito sopra S²-Corr (Zhao et al., CVPR 2026). Le misure sono state fatte su una RTX 3090 fra l'8 e l'11 dicembre 2026. Ogni regola di lettura è stata scritta nel codice prima dei dati che giudica.

## In breve

Nel benchmark di S²-Corr un modello impara da Cityscapes con le etichette di sole 7 classi, poi deve segmentare anche classi mai annotate, conoscendone solo il nome, e su immagini di altri domini (notte, nebbia, neve, altre città). In questo studio le classi nuove sono le altre 12 di Cityscapes. Sulla nostra versione del modello le 7 classi viste stanno intorno a 88 di IoU, le 12 nuove intorno a 35: il vocabolario pesa più del dominio.

La domanda di partenza, preregistrata il 6 dicembre 2026, era se si può scegliere immagine per immagine il migliore fra alcuni adattatori LoRA prevedendone l'effetto. Il controllo del margine ha risposto di no (STOP) e l'esperimento completo non è stato eseguito. Dopo lo STOP abbiamo misurato quattro strade esplorative: tre si sono chiuse senza risultato.

La quarta, la **regola del resto**, cambia solo la decisione finale del modello. Senza addestramento, senza parametri e senza etichette porta la mIoU a 19 classi su Cityscapes val pulita, mai usata prima, da 54,2 a 56,0: +1,83 punti, con intervallo al 95% da +1,41 a +2,58. Sotto disturbo non regge: con la neve perde 2,50 punti. Il verdetto registrato è TIENE SOLO IN PULITO.

## Il problema

La segmentazione semantica dà una classe a ogni pixel. Nel benchmark di S²-Corr (OVDG-SS, generalizzazione di dominio a vocabolario aperto) il modello si addestra su Cityscapes, foto di strade di città tedesche, con le etichette di 7 classi soltanto: road, sidewalk, building, vegetation, sky, person, car. Sono le **classi viste**. Alla prova deve riconoscere anche classi mai annotate, che conosce solo per nome attraverso il codificatore del testo di CLIP, e deve farlo anche su domini diversi da quello di addestramento. In questo studio le **classi nuove** sono le altre 12 classi di Cityscapes: wall, fence, pole, traffic light, traffic sign, terrain, rider, truck, bus, train, motorcycle, bicycle.

Per ogni pixel S²-Corr dà a ogni classe un punteggio fra 0 e 1 e sceglie la classe con il punteggio più alto. La misura è la **mIoU-19**: per ogni classe, i pixel predetti e veri divisi per i pixel predetti o veri (IoU), poi la media sulle 19 classi, in punti.

Tutte le misure partono dalla stessa **base**: S²-Corr ViT-B/16 (EVA02-CLIP-B-16) addestrato con la ricetta ufficiale ([`docs/BASELINE.md`](docs/BASELINE.md)), ma solo su una parte di Cityscapes train. Cityscapes train è diviso per città, una volta per tutte, in T (2.085 immagini: base e adattatori), R (444: scelte), V (446: soglie e sviluppo) e P (64 immagini sonda prese da T). **Cityscapes val** (500 immagini di altre 3 città) è il dato fresco: si apre una volta sola, alla fine.

I disturbi sono di due tipi. Il primo sono le alterazioni sintetiche del progetto, **shift:mixed**: ogni immagine riceve un'alterazione fra fotometrica, sfocatura e rumore, scala e combinata, fissata da un hash del suo nome. Il secondo è **Cityscape-Adverse**: le stesse scene di V in versione notte, nebbia, neve e pioggia.

Sulla base, in V pulito, la mIoU-19 è 54,3: 87,9 sulle classi viste e 34,7 sulle nuove. Nelle quattro versioni di Cityscape-Adverse scende a 50,9 (notte), 50,9 (nebbia), 48,5 (neve) e 50,5 (pioggia). Il dominio costa quindi da 3,4 a 5,8 punti, mentre fra classi viste e nuove ce ne sono 53.

## Il percorso

| Quando | Domanda | Esito misurato |
|---|---|---|
| 6–9 dicembre | Scegliere per ogni immagine un adattatore, prevedendone l'effetto (preregistrata) | STOP al controllo del margine |
| 9–10 dicembre | Scegliere per ogni classe un adattatore, o quanto addestrare il testo | adattatori: STOP; testo: NON DECISIVO |
| 9–10 dicembre | Token pozzo sotto cambio di dominio | MORTA: nessun token pozzo |
| 9–10 dicembre | Completamento delle convenzioni | MORTA: −5,00 mIoU-19 |
| 10–11 dicembre | Regola del resto | TIENE SOLO IN PULITO: +1,83 mIoU-19 su Cityscapes val |

Ogni verdetto ha un nome fissato prima dei dati. Codice e comandi di ogni studio sono in [Come riprodurre](#come-riprodurre).

### 1. La domanda preregistrata: un adattatore per immagine

L'idea di partenza era tenere ferma la base e affiancarle una piccola libreria di adattatori LoRA, cioè correzioni a basso rango dei pesi dell'encoder visivo, ognuno addestrato su una famiglia di alterazioni (fotometrica, sfocatura e rumore, scala, combinata). Per ogni immagine si sceglie quale adattatore usare, o nessuno, prevedendone l'effetto con delle **firme** misurate su poche immagini sonda. Le firme sono due: **E**, l'effetto misurato applicando l'adattatore (su quanto la base distingue ogni classe da quella con cui la confonde, in regioni fissate delle sonde), e **J**, la sua previsione al primo ordine (il prodotto fra il gradiente di quella misura rispetto ai pesi e la correzione dell'adattatore). Il documento «MMHG · Preregistrazione: prevedere gli effetti degli adattatori» (6 dicembre 2026) ha fissato prima dei dati ogni soglia e ogni regola, che stanno in [`configs/prereg.yaml`](configs/prereg.yaml).

- **Pilot** (adattatore combinato, 32 sonde). J prevede bene E per correzioni piccole (a un quarto dell'intensità, ρ di Spearman 0,996–0,997) e meno per l'adattatore intero (0,916–0,973). Decisione registrata: «SI ESEGUE L'ESPERIMENTO COMPLETO CON J». Il primo pilot aveva fallito il controllo del codice per un problema di precisione in float32: la correzione è dichiarata in [`docs/PREREG_MAP.md`](docs/PREREG_MAP.md) e le soglie non sono cambiate.
- **Controllo del margine** (V, la base e 4 adattatori). Un oracolo che per ogni immagine sceglie il candidato migliore supera il miglior candidato fisso di soli 0,50 punti di IoU media per immagine sulle 7 classi viste (intervallo al 95% da 0,36 a 0,65). E quel poco non si ripete: scegliendo il candidato su una metà di ogni immagine e misurandolo sull'altra, il margine scende a −0,13 (controllo del rumore). Sotto 1 punto la regola dice STOP: anche una scelta perfetta guadagnerebbe troppo poco. Con shift:mixed, riportato accanto ma non decisivo (la decisione era fissata sulla variante pulita), il margine sale a 1,02, e fra le due metà delle immagini vale 0,03. L'esperimento completo e la verifica preregistrata non sono stati eseguiti.

### 2. Tre strade esplorative chiuse

Dopo lo STOP, fuori dalla preregistrazione, ognuna con la sua regola di lettura scritta prima dei dati:

- **Scelta per classe** (fasi `classi`, `classi19`, `classi_testo`). Invece di un candidato per immagine, un candidato per classe, scelto su R e misurato su V a 19 classi. Con gli adattatori il margine non c'è: anche scegliendo con le etichette di V stesso si guadagna meno di un punto (+0,88 in pulito), verdetto STOP PER QUESTI ADATTATORI. Con il testo si sceglie, per ogni classe, quanto tenere dell'addestramento che S²-Corr fa sul codificatore del testo, senza etichette (con l'entropia). Il guadagno sulla base è +0,73 in pulito e +0,87 con shift:mixed, senza intervallo: verdetto NON DECISIVO. Rimisurato poi su Cityscapes val insieme alla regola del resto, il guadagno c'è ma è piccolo (+0,47 in pulito, da +0,05 a +1,22; +0,51 con shift:mixed, da +0,24 a +0,78) e non si somma a quello della regola. Riportare invece al CLIP pre-addestrato i pesi del testo che S²-Corr addestra toglie 10 punti alle classi nuove (da 34,7 a 24,8 su V): l'addestramento del testo sulle 7 classi viste aiuta anche le nuove.
- **Token pozzo** (`pozzi.sh`). Nei transformer visivi alcuni token possono avere una norma molto più alta degli altri (token pozzo). L'ipotesi era che, sotto cambio di dominio, spiegassero perché gli adattatori non aiutano. Nella nostra base non ce ne sono, in nessun blocco e nemmeno sulle immagini pulite: la norma più alta non arriva a 2 volte la mediana del blocco, e la soglia era 3. Premessa assente, verdetto MORTA.
- **Completamento delle convenzioni** (`convenzioni.sh`). Le classi nuove peggiori (rider, terrain, train) sono «ritagliate» da una classe vista per convenzione di Cityscapes: in inglese un ciclista è una persona, in Cityscapes è un rider. L'idea era addestrare una seconda base che esclude dalla perdita i pixel senza etichetta, e passare alle classi nuove ciò che la convenzione toglie a quelle viste. Il segnale c'è (AUROC mediana 0,788), ma la segmentazione peggiora: −5,00 mIoU-19 su V pulito (da −5,93 a −4,05), verdetto MORTA. Il dato utile è un altro. La perdita ufficiale tratta i pixel senza etichetta come negativi di tutte le classi viste, e senza di loro le classi nuove perdono 13 punti (da 34,7 a 21,7 su V). Quei negativi insegnano alle classi viste a dire «non sono io», ed è da qui che nasce la regola del resto.

### 3. La regola del resto

**L'idea.** La perdita ufficiale di S²-Corr addestra ciascuno dei 7 punteggi delle classi viste come un rilevatore («questo pixel è la classe s?»), con tutto il resto come negativo. I punteggi delle 12 classi nuove invece non sono mai stati addestrati: conta il loro ordine, non il loro livello. La decisione ufficiale, il punteggio più alto fra i 19, ignora questa differenza. Così una classe vista a 0,3 batte una classe nuova a 0,2 anche quando il modello stesso dice che quel pixel quasi certamente non è nessuna classe vista.

**La regola**, per ogni pixel, sugli stessi punteggi `p` del modello:

- `S` è la somma dei punteggi delle 7 classi viste, e il **resto** è `max(0, 1 − S)`: quello che il modello nega alle classi viste;
- `U` è la somma dei punteggi delle 12 classi nuove;
- ogni classe vista tiene il suo punteggio; ogni classe nuova `u` riceve il più grande fra `p_u` e `resto · p_u / U`;
- vince il valore più alto.

Nessun parametro, nessuna etichetta, nessun addestramento, un solo passaggio in avanti. Un pixel può solo passare da una classe vista alla classe nuova migliore, e solo dove tutte le classi viste sono sotto 0,5.

**Come è stata misurata.** La regola di lettura è stata scritta il 10 dicembre, prima di qualsiasi numero, ed è nel codice (`RULE_TEXT` in `mmhg/remainder.py`, sul ramo della regola). Prima i dati di sviluppo: su R pulito la regola doveva guadagnare almeno 0,5 punti, altrimenti Cityscapes val restava chiusa. Poi i dati freschi. In pulito la regola passa con almeno +1,0 punti, il limite basso dell'intervallo sopra zero e, per le classi viste, un limite basso non sotto −0,5. Sotto disturbo passa se il limite basso è sopra zero sia su Cityscapes val con shift:mixed sia sulla media delle quattro condizioni di Cityscape-Adverse. Gli intervalli sono al 95%, con bootstrap per sequenza (2000 ricampionamenti).

**Risultati** (mIoU-19; differenza fra regola e base, con intervallo al 95%):

| Insieme | Base | Regola | Differenza |
|---|---|---|---|
| R pulito (sviluppo, soglia +0,5) | 55,4 | 56,5 | +1,16 |
| V pulito (sviluppo) | 54,3 | 56,0 | +1,68 (da +1,21 a +2,13) |
| **Cityscapes val pulita (fresca)** | **54,2** | **56,0** | **+1,83 (da +1,41 a +2,58)** |
| Cityscapes val con shift:mixed (fresca) | 49,5 | 49,9 | +0,47 (da −0,03 a +0,96) |
| V notte | 50,9 | 51,4 | +0,53 (da +0,08 a +1,00) |
| V nebbia | 50,9 | 51,3 | +0,41 (da +0,03 a +0,80) |
| V neve | 48,5 | 46,0 | −2,50 (da −2,91 a −2,05) |
| V pioggia | 50,5 | 50,4 | −0,14 (da −0,59 a +0,31) |

Su Cityscapes val pulita le classi nuove salgono di 2,35 punti (da 35,1 a 37,5; intervallo da +1,57 a +3,26) e anche le viste salgono di 0,93 (da 86,8 a 87,7). Il guadagno viene soprattutto da terrain (da 24,4 a 40,6), pole (da 23,3 a 33,8) e rider (da 5,7 a 12,3). Perdono truck (da 63,1 a 57,2), fence (da 43,1 a 39,6), bus (da 65,7 a 63,6) e di poco bicycle, perché a volte il pixel spostato finisce sulla classe nuova sbagliata. Il resto separa bene i pixel delle classi nuove da quelli delle viste (AUROC 0,975): `S` è sotto 0,5 sull'80,9% dei pixel delle classi nuove e solo sul 2,17% di quelli delle viste.

Sotto disturbo la regola non passa. Su Cityscapes val con shift:mixed il limite basso è −0,03, e la media delle quattro condizioni di Cityscape-Adverse è −0,43 (da −0,76 a −0,11), trascinata dalla neve. Con la neve perdono sia le classi viste (da 80,0 a 77,9) sia le nuove (da 30,1 a 27,4): una parte dei pixel delle viste ha tutti i punteggi sotto 0,5, e la regola li sposta. Abbiamo provato anche una versione con allineamento, che sposta i logit delle classi viste di una quantità stimata senza etichette su 64 immagini del dominio di prova. Passa su Cityscapes val con shift:mixed (+0,63, da +0,16 a +1,12) ma perde 0,86 punti sulla media delle quattro condizioni: tentativo fallito.

**Verdetto registrato: TIENE SOLO IN PULITO.**

**Perché conta.** È un cambio della sola decisione: stesso modello, stessi punteggi, nessun costo in uso. Mostra che i punteggi delle classi viste, addestrati come rilevatori, contengono un'informazione sulle classi nuove che la decisione ufficiale butta via.

**Limiti.** Un solo modello (la nostra base ViT-B/16, un seme) e una sola conferma fresca, Cityscapes val, che sta nello stesso dominio dell'addestramento. Il rimedio classico, uno scostamento unico a favore delle classi nuove («calibrated stacking», Chao et al. 2016), è stato misurato come riferimento: applicato ai punteggi finali non guadagna niente: il valore migliore, scelto con le etichette, è zero sia su R sia su Cityscapes val. Sui punteggi finali però i valori vicinissimi a 1 vengono tagliati e risultano pari, e sui logit interni del modello lo scostamento non è stato provato. La ricerca dei lavori vicini è stata breve. RbA (Nayal et al., ICCV 2023) usa la stessa quantità, 1 meno la somma delle probabilità delle classi note, per trovare regioni sconosciute, non per dar loro un nome; il parente più antico è il gating della classificazione zero-shot generalizzata (Socher et al. 2013; Atzmon e Chechik 2019).

**Lavori futuri** (non fatti). Ripetere la regola sul ViT-L ufficiale di S²-Corr e sui domini del paper (ACDC, BDD100K, Mapillary); capire e correggere il caso della neve; provare lo scostamento sui logit interni.

## Come riprodurre

### Cosa serve

- Linux con una GPU NVIDIA da circa 24 GB (il progetto ha usato una RTX 3090) e il driver installato: `nvidia-smi` deve rispondere. Le GPU della serie RTX 50 e le B200 non vanno bene: S²-Corr fissa torch 2.0.0, che non le supporta, e `setup.sh` si ferma.
- Circa 60 GB liberi su disco, `git` 2.29 o più recente (questo repository usa il formato SHA-256; Ubuntu 22.04 e successive vanno bene), `curl`, un compilatore C++ (`sudo apt install git curl build-essential`) e `tmux` per le fasi lunghe.
- Accesso a internet verso GitHub, PyPI, download.pytorch.org, huggingface.co e cityscapes-dataset.com, e un account Cityscapes, oppure una copia già scaricata (con `leftImg8bit` e `gtFine`, train e val).

### Preparare la macchina (una volta)

```bash
git clone https://github.com/DanielSan-hub/mmhg-prereg.git
cd mmhg-prereg
./setup.sh
```

Con una chiave SSH registrata su GitHub va bene anche `git clone git@github.com:DanielSan-hub/mmhg-prereg.git`. `setup.sh` crea un ambiente Python 3.10 separato e installa torch 2.0.0, xformers 0.0.19 (serve all'attenzione di EVA-CLIP e viene controllato sulla GPU), S²-Corr al commit `eb5802df`, Detectron2 e i pesi EVA02-CLIP-B-16. Mette tutto in `./work`; per usare un altro disco: `MMHG_HOME=/disco/grande ./setup.sh`. Alla fine prova il codice su un modello giocattolo e scrive `mmhg.env`, che leggono tutti gli script. Si può rilanciare: rifà solo ciò che manca.

### Le fasi di `mmhg.sh`

Ogni fase è un comando, si può rilanciare e riprende da dove si era fermata; il log va in `work/logs`. Le fasi lunghe vanno lanciate dentro tmux (`tmux new -s mmhg`; ci si stacca con `Ctrl-b d` e si rientra con `tmux attach -t mmhg`). Con più GPU si sceglie quale usare così: `CUDA_VISIBLE_DEVICES=1 ./mmhg.sh pilota`. `./mmhg.sh aiuto` stampa l'elenco.

| Fase | Che cosa fa | Nel progetto |
|---|---|---|
| `dati` | Cityscapes (lo scarica, oppure usa una copia: `CITYSCAPES_DIR=/percorso ./mmhg.sh dati`), divisione T/R/V/P congelata, etichette a 7 classi. Di Cityscapes val legge solo i nomi dei file | fatta |
| `prova` | prova a secco di tutta la catena sulla GPU e stima delle ore; i suoi numeri non sono risultati | fatta |
| `base` | addestra la base solo su T (stimate 2,2 ore sulla 3090); se si interrompe, riprende | fatta |
| `regioni` | controlli di partenza (E0), coppie di classi, regioni sulle sonde, anteprime da guardare prima del pilot | fatta |
| `pilota` | il pilot: J prevede E? | fatta: J tenuta |
| `diagnosi` | solo se il pilot dice ERRORE NEL CODICE: rifà il controllo con la lettura vecchia e quella nuova | fatta una volta, il 9 dicembre |
| `margine` | controllo del margine, con il controllo del rumore obbligatorio | fatta: STOP |
| `classi`, `classi19`, `classi_testo` | scelta per classe, esplorativa e fuori dalla preregistrazione | fatte |
| `confronti` | lettura di novità degli studi per classe | non serve: ha senso solo se uno studio per classe passa |
| `completo` | esperimento completo: altri adattatori, firme, selettori, test per blocco | non eseguita: parte solo se il margine dice CONTINUE |
| `verifica` | apre Cityscapes val una volta e scrive il report finale della preregistrazione | non eseguita |
| `stato` | cosa è fatto e qual è il prossimo comando | |
| `pacchetto` | zip con report, figure e tabelle, senza immagini di Cityscapes né pesi | |

### Gli studi sui rami

Gli studi venuti dopo lo STOP stanno ognuno sul suo ramo, con il suo script e la sua documentazione. Nessuno scrive in `work/runs/prereg_v1` o tocca la base. Quelli misurati si lanciano da una cartella separata (git worktree), così la cartella principale non cambia: leggono `mmhg.env` della cartella principale e aspettano da soli che la GPU sia libera. I comandi qui sotto assumono il repository clonato in `~/mmhg-prereg`.

| Studio | Ramo | Script e documentazione | Nel progetto |
|---|---|---|---|
| Regola del resto | [`claude/project-thread-tq37h8`](https://github.com/DanielSan-hub/mmhg-prereg/tree/claude/project-thread-tq37h8) | `resto.sh`, [`docs/RESTO.md`](https://github.com/DanielSan-hub/mmhg-prereg/blob/claude/project-thread-tq37h8/docs/RESTO.md) | misurata: TIENE SOLO IN PULITO |
| Completamento delle convenzioni | [`claude/project-thread-ro8kua`](https://github.com/DanielSan-hub/mmhg-prereg/tree/claude/project-thread-ro8kua) | `convenzioni.sh`, [`docs/CONVENZIONI.md`](https://github.com/DanielSan-hub/mmhg-prereg/blob/claude/project-thread-ro8kua/docs/CONVENZIONI.md) | misurato: MORTA |
| Token pozzo | [`claude/project-thread-lpqftj`](https://github.com/DanielSan-hub/mmhg-prereg/tree/claude/project-thread-lpqftj) | `pozzi.sh`, [`docs/POZZI.md`](https://github.com/DanielSan-hub/mmhg-prereg/blob/claude/project-thread-lpqftj/docs/POZZI.md) | misurato: MORTA |
| Correzioni per dominio sul ViT-L ufficiale (ACDC, BDD100K, Mapillary) | [`claude/project-thread-okrpxc`](https://github.com/DanielSan-hub/mmhg-prereg/tree/claude/project-thread-okrpxc), [PR #1](https://github.com/DanielSan-hub/mmhg-prereg/pull/1) | `domini.sh`, `configs/domini.yaml` | codice pronto, mai eseguito |
| «Sapere quando non si vede» su ACDC | [`claude/project-thread-3zg7ib`](https://github.com/DanielSan-hub/mmhg-prereg/tree/claude/project-thread-3zg7ib) | `visibilita.sh`, [`docs/VISIBILITA.md`](https://github.com/DanielSan-hub/mmhg-prereg/blob/claude/project-thread-3zg7ib/docs/VISIBILITA.md) | codice pronto, mai eseguito |

Le ultime due strade non sono state lanciate: servono altri dataset, e il progetto si è fermato sui dati di Cityscapes. Il ramo della regola del resto contiene anche il codice delle convenzioni, su cui è costruito.

Per rifare la regola del resto servono prima `./mmhg.sh dati` e `./mmhg.sh base`, e le immagini di Cityscape-Adverse (circa 4,4 GB) che scarica lo script dei token pozzo:

```bash
cd ~/mmhg-prereg && git fetch origin claude/project-thread-lpqftj && \
  { [ -d ../mmhg-pozzi ] || git worktree add --detach ../mmhg-pozzi FETCH_HEAD; } && \
  ../mmhg-pozzi/pozzi.sh scarica
```

Poi, dentro tmux (circa un'ora e mezza):

```bash
cd ~/mmhg-prereg && git fetch origin claude/project-thread-tq37h8 && \
  { [ -d ../mmhg-resto ] || git worktree add --detach ../mmhg-resto FETCH_HEAD; } && \
  git -C ../mmhg-resto checkout -q --detach "$(git rev-parse FETCH_HEAD)" && \
  ../mmhg-resto/resto.sh tutto apri-verifica
```

La parola `apri-verifica` è il consenso ad aprire Cityscapes val, che si apre solo se su R la regola supera la soglia; senza, la lettura resta di solo sviluppo. La conferma del testo usa le scelte di `./mmhg.sh classi_testo` e, se mancano, viene saltata. Il riassunto finisce in `work/runs/resto_v1/breve.md`.

I report delle run del progetto stanno sulla macchina che le ha fatte, in `work/runs/` (`prereg_v1`, `pozzi_v1`, `convenzioni_v1`, `resto_v1`): la cartella `work/` non è nel repository.

### Regole che valgono per tutto il codice

- Le soglie preregistrate stanno in `configs/prereg.yaml` e non si cambiano dopo aver visto dei dati. Le correzioni del codice fatte dopo una misura, e le scelte prese dove il documento di preregistrazione tace, sono dichiarate in [`docs/PREREG_MAP.md`](docs/PREREG_MAP.md).
- Ogni studio esplorativo ha la sua regola di lettura scritta nel codice prima dei suoi dati, e non decide niente nella preregistrazione.
- Cityscapes val si apre una volta sola. Sulla macchina del progetto l'ha aperta la regola del resto, l'11 dicembre 2026: lì non è più un dato fresco, nemmeno per la verifica preregistrata.
- Non si cancellano file in `work/runs/prereg_v1` per rifare una scelta già fissata (blocco del pilot, coppie di classi, sviluppo congelato).

### Se qualcosa va storto

Rilancia lo stesso comando: riprende da dove si era fermato. I log sono in `work/logs` e `./mmhg.sh stato` dice a che punto sei. Il messaggio «Please 'pip install apex'» si può ignorare: senza apex EVA-CLIP usa la LayerNorm di torch al posto di quella fusa, che calcola la stessa cosa.

### Prove su CPU

Il codice si prova anche senza GPU, con dati sintetici e uno S²-Corr finto che segue i passi del codice ufficiale. Queste prove controllano il codice, non i numeri. Le due catene vanno lanciate una dopo l'altra:

```bash
python tests/run_prereg_fake.py --out /tmp/mmhg_prereg_fake
bash tests/run_mmhg_sh_fake.sh /tmp/mmhg_sh_fake
```

Ogni ramo ha le sue prove (per esempio `python tests/test_remainder.py` sul ramo della regola del resto).

## Contenuto

| Percorso | Cosa contiene |
|---|---|
| `setup.sh`, `mmhg.sh` | preparazione della macchina e fasi |
| `configs/prereg.yaml` | impostazioni e soglie preregistrate |
| `scripts/run.py` | i passi richiamati da `mmhg.sh` (`python scripts/run.py --help`) |
| `scripts/train_base_T.py`, `scripts/prepare_cityscapes.py` | base su T, preparazione di Cityscapes |
| `scripts/check_xformers.py`, `scripts/check_cudnn.py`, `scripts/pack_report.py` | controlli sulla GPU, zip dei report |
| `mmhg/` | adattatori, regioni, E e J, pilot, controllo del margine, selettore, analisi finale; scelta per classe (`classes19.py`, `textside.py`) |
| `tests/` | prove con dati sintetici e modello finto (CPU) |
| `docs/PREREG_MAP.md` | dal documento di preregistrazione al codice, correzioni dopo una misura |
| `docs/BASELINE.md`, `docs/INVENTORY.md` | ricetta della base; inventario di S²-Corr del 6 novembre 2026 con i punti critici del codice ufficiale |

Le aggiunte della versione 2 che non sono state approvate (repliche di seme, fusioni) e la diagnostica a vocabolario aperto (`mmhg/ovdiag.py`) restano nel repository, spente.

## Riferimenti

- S²-Corr: D. Zhao, Q. Zang, N. Pu, W. Li, N. Sebe, Z. Zhong, «Open-Vocabulary Domain Generalization in Urban-Scene Segmentation», CVPR 2026, [arXiv 2602.18853](https://arxiv.org/abs/2602.18853). Codice: [DZhaoXd/s2_corr](https://github.com/DZhaoXd/s2_corr), commit `eb5802df`.
- Cityscapes: M. Cordts et al., CVPR 2016.
- Cityscape-Adverse: [`naufalso/cityscape-adverse`](https://huggingface.co/datasets/naufalso/cityscape-adverse) su Hugging Face, revisione `6bcc583`.
- RbA: N. Nayal et al., «RbA: Segmenting Unknown Regions Rejected by All», ICCV 2023, [arXiv 2211.14293](https://arxiv.org/abs/2211.14293).
- Calibrated stacking: W.-L. Chao et al., ECCV 2016. Gating nella classificazione zero-shot generalizzata: R. Socher et al., NeurIPS 2013; Y. Atzmon e G. Chechik, CVPR 2019.
