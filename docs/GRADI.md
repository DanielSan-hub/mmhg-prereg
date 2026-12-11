# Filtro per gradi: un controllo

Esplorativo, fuori dalla preregistrazione del 6 dicembre: non addestra niente, non scrive in `runs/prereg_v1` né in
`runs/resto_v1` e non tocca la base. L'idea è dell'utente (11 dicembre 2026); il modo di renderla e la regola di
lettura sono stati scritti lo stesso giorno, prima di qualsiasi numero di questo controllo.

## L'idea in breve

Partire dalle aree in cui il modello è più sicuro, descrivere la scena con quello che lì ritiene giusto, ridare al
modello quella descrizione e decidere così il resto. Sul server non c'è un modello che scriva frasi: la
descrizione è l'elenco dei nomi delle classi viste con sicurezza nell'immagine. È una scelta di questo codice.

- **Grado 1.** Un passaggio del modello con i 19 nomi e la regola del resto del 10 dicembre (`docs/RESTO.md`). Un
  pixel è *fermo* se il valore con cui la sua classe vince è almeno 0,5.
- **Descrizione.** I nomi delle classi che hanno pixel fermi su almeno lo 0,02% dell'immagine.
- **Grado 2.** Un secondo passaggio dello stesso modello con i soli nomi della descrizione. In S²-Corr i punteggi
  di una classe dipendono dagli altri nomi richiesti, quindi è una risposta nuova e non un filtro della prima. Ai
  suoi punteggi si applica la regola del resto: possono vincere solo i nomi della descrizione; il resto è ancora
  1 meno la somma dei punteggi di tutte e 7 le classi viste (una classe vista fuori dalla descrizione conta con il
  punteggio del grado 1) e si divide tra le sole classi nuove della descrizione. I pixel fermi tengono la classe
  del grado 1, gli altri prendono quella del grado 2.

Con i pixel fermi che restano fermi un terzo passaggio non potrebbe cambiare la descrizione: i gradi sono due. Se
la descrizione ha meno di due nomi, o li ha tutti, vale il grado 1.

Il confronto è con la regola del resto, sulle stesse immagini. Accanto al metodo il report misura, come
riferimenti: lo stesso filtro senza il secondo passaggio; il secondo passaggio senza ridistribuire il resto; il
solo filtro; il *tetto* con la descrizione vera (le classi presenti secondo le etichette: non è un metodo); altre
soglie e altre aree minime. Lavori vicini, da leggere prima di scriverne: CaR, «CLIP as RNN» (CVPR 2024), che
filtra a più riprese i nomi richiesti a CLIP senza addestramento; i lavori sull'auto-addestramento con
pseudo-etichette.

Codice e colonne in `mmhg/degrees.py`, fasi in `scripts/gradi.py`.

## Come si lancia

Nella cartella separata della regola del resto (git worktree), dentro tmux. Aspetta da solo che la GPU sia libera.

    cd ~/mmhg-prereg && git fetch origin claude/project-thread-tq37h8 && \
      { [ -d ../mmhg-resto ] || git worktree add --detach ../mmhg-resto FETCH_HEAD; } && \
      git -C ../mmhg-resto checkout -q --detach "$(git rev-parse FETCH_HEAD)" && ../mmhg-resto/gradi.sh tutto

`tutto` fa la prova a secco (pochi minuti, 4 immagini per insieme), la fase A sui dati di sviluppo (R, V, V in
notte, nebbia, neve e pioggia) e il report. Cityscapes val resta chiusa. Con `gradi.sh tutto apri-verifica`, e
solo se su R il filtro supera la soglia, misura anche Cityscapes val pulita e alterata: è una seconda apertura (la
prima fu per la regola del resto) e vale come indicazione, non come conferma pulita. Quella parola è il consenso
dell'utente.

Ogni fase si può rilanciare e riprende da dove si era fermata: `gradi.sh prova | sviluppo | conferma apri-verifica
| report`. I risultati sono in `$MMHG_HOME/runs/gradi_v1`: `breve.md` è il blocco da incollare, `report.md` il
report completo, `autocontrollo.json` il controllo del secondo passaggio fatto sulla prima immagine.

## Come si legge

La regola di lettura è registrata in `rule.json` prima della prima immagine (testo in `mmhg/degrees.py`,
`RULE_TEXT`) e non si cambia dopo i dati. In breve: soglia su R di +0,25 punti sulla regola del resto per
riaprire val; in pulito il filtro passa con almeno +0,5 punti e limite basso al 95% sopra zero, se le classi
viste non scendono più di 0,5; sotto disturbo passa con limite basso sopra zero su val alterata e sulla media
delle quattro condizioni. Verdetti: AGGIUNGE, AGGIUNGE SOLO IN PULITO, PICCOLA, PEGGIORA, NON AGGIUNGE; FERMA SU R
sotto la soglia; SOLO SVILUPPO senza Cityscapes val (lettura su V pulito e sulle quattro condizioni).

## Prove senza GPU

    python tests/test_degrees.py
    python tests/run_gradi_fake.py --out /tmp/mmhg_gradi_fake
    bash tests/run_gradi_sh_fake.sh
