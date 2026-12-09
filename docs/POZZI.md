# Pozzi sotto shift: primo controllo

Esplorativo, fuori dalla preregistrazione del 2026-12-06: non decide niente lì, non addestra niente e non scrive in
`runs/prereg_v1`. Codice: `pozzi.sh`, `scripts/pozzi.py`, `mmhg/sinks.py`. Prove su CPU: `tests/test_sinks.py`,
`tests/run_pozzi_fake.py`, `tests/run_pozzi_sh_fake.sh`.

## Il problema in una riga

Di notte, nella nebbia o sotto la neve S²-Corr perde molti punti di mIoU. Una causa possibile, che per quanto ho trovato nessuno
ha misurato in un modello di segmentazione a vocabolario aperto, sta nell'encoder visivo e non nelle parti che S²-Corr e i nostri
adattatori allenano.

## L'ipotesi

I vision transformer parcheggiano informazione globale in pochi token "vuoti", la cui norma diventa molto più grande
delle altre: si chiamano *high-norm token* o *pozzi* (attention sink). Darcet et al. (2024) li hanno trovati in
DINOv2, OpenCLIP e DeiT-III; Jiang et al. (arXiv 2506.08010) hanno mostrato che nascono da pochi neuroni delle MLP, i
*neuroni registro*, e che si possono spostare su un token apposito senza riaddestrare niente. Le immagini avverse
hanno più zone vuote (cielo buio, nebbia uniforme), quindi i pozzi potrebbero crescere o finire sugli oggetti e
sporcare le correlazioni testo-immagine su cui lavora S²-Corr. Quei neuroni stanno nelle MLP, che né S²-Corr né le
nostre LoRA toccano (allenano solo `q_proj` e `v_proj` dell'attenzione): questo spiegherebbe perché gli adattatori
non sono serviti.

## Cosa misura

Le 446 immagini di V (Cityscapes train, mai viste dalla base) in cinque versioni della stessa scena con le stesse
etichette, prese da Cityscape-Adverse (arXiv 2411.00425; dataset `naufalso/cityscape-adverse`, revisione
`6bcc583`, solo la cartella `train`): originale, notte, nebbia, neve, pioggia. Modello: la nostra base S²-Corr
ViT-B/16 addestrata su T, valutata su 19 classi (7 viste, 12 non viste).

1. **Calibrazione** sulle 64 sonde P (immagini pulite di T): per ogni blocco dell'encoder la norma mediana dei
   token; un token è un pozzo se la sua norma supera 3 volte quella mediana. Il blocco misurato `l*` è quello con
   più pozzi; il blocco di comparsa `e` è il primo con almeno metà dei pozzi di `l*`, cioè dove i pozzi nascono.
   I neuroni registro sono i 10 neuroni delle MLP dei blocchi fino a `e` che si accendono di più sui pozzi del
   blocco `e` rispetto agli altri token: come nel metodo pubblicato, si cercano solo dove i pozzi nascono, non
   nei blocchi dopo, che li trasportano soltanto.
2. **Misura**, per ogni immagine e versione, con quattro bracci:
   - `base`: il modello com'è;
   - `cls`: sui neuroni registro l'attivazione dei token di immagine va a 0 e il picco passa al token di classe
     (la correzione dei registri al momento del test, con il token di classe al posto di un token nuovo);
   - `zero`: solo l'azzeramento;
   - `rand`: come `cls` ma su 10 neuroni scelti a caso negli stessi blocchi (controllo).
3. **Tre domande.** Q1: i pozzi crescono nelle versioni avverse? Q2: gli errori della base cadono più spesso sui
   pixel coperti dai pozzi? Q3: la correzione alza il mIoU-19 nelle versioni avverse senza danneggiare
   l'originale, e più del controllo casuale?

## Regola di lettura (registrata in `rule.json` prima di leggere V)

La regola si può ancora cambiare finché nessuna immagine di V è stata misurata (la vecchia resta da parte); dopo, il
codice la rifiuta.

G è il guadagno medio di mIoU-19 di `cls` sulle quattro versioni avverse, G0 il suo effetto sull'originale, D è G
meno il guadagno di `rand`; intervalli al 95% con bootstrap per sequenza.

- **VIVA** se G ≥ 0,5 con intervallo sopra 0, G0 ≥ −0,3 e D con intervallo sopra 0.
- **GRIGIA** se G ≥ 0,5 e G0 ≥ −0,3 ma un intervallo tocca 0: si ripete su ACDC val.
- Altrimenti **MECCANISMO SÌ, CORREZIONE NO** se in almeno 2 versioni su 4 i pozzi crescono (almeno +15%, con
  intervallo della differenza sopra 0) e gli errori sono più frequenti sui pozzi (intervallo del rapporto sopra 1):
  un solo tentativo con la testa riaddestrata, poi stop.
- Altrimenti **MORTA**.

## Come si lancia

Da `~/mmhg-prereg`, dentro tmux, in una cartella separata (la cartella principale non cambia):

    git fetch origin claude/project-thread-lpqftj && git worktree add --detach ../mmhg-pozzi FETCH_HEAD && ../mmhg-pozzi/pozzi.sh

Scarica circa 4,4 GB (si può fare con la GPU occupata), poi aspetta che la GPU sia libera (nessun processo sulla GPU
e nessun `mmhg.sh` o `domini.sh` in corso, per due controlli di fila), misura in circa 40-50 minuti e stampa il
report. Si può rilanciare: riprende da dove si era fermato. Uscita in `$MMHG_HOME/runs/pozzi_v1`, immagini in
`$MMHG_HOME/data/cityscape_adverse`.

## Limiti noti

- Base ViT-B addestrata da noi su T, non il checkpoint ufficiale ViT-L: se la regola dice VIVA o GRIGIA, il passo
  dopo è lo stesso controllo sul checkpoint ufficiale e su ACDC val.
- Le versioni avverse sono modifiche generate da un modello di diffusione, non foto vere: utili perché la scena e le
  etichette restano identiche, ma non sostituiscono ACDC.
- Una sola soglia (3 volte la mediana) e un solo numero di neuroni (10), fissati prima dei dati.
