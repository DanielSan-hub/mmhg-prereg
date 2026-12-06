# (c) Baseline: due varianti da tenere separate

## 1. Riproduzione ufficiale (confronto competitivo)

Config `configs/cs7_catseg.yaml` (B/16) o `cs7_catseg_vitl.yaml` (L/14), 20k iterazioni, batch 4, come da README:

```bash
cd s2_corr
# correggere prima i percorsi /data/zd/... nei register_*.py e CACHE_DIR nel config
sh run.sh configs/cs7_catseg.yaml 1 outputs/official_b16
```

Valori del paper da confrontare (Tabella 2, B/16, CS-7, **riferiti dagli autori**): S²-Corr 47.9 sulla media riportata nell'ultima colonna. Prima di confrontare, chiarire quale colonna corrisponde a Dv-19 e quale a Dv-58: la tabella estratta dal PDF non riporta le intestazioni.

## 2. Base controllata su T (analisi MMHG)

```bash
./mmhg.sh prova   # contiene: python scripts/train_base_T.py --config configs/prereg.yaml --dry-run (30 iterazioni + 8 immagini di V)
./mmhg.sh base    # python scripts/train_base_T.py --config configs/prereg.yaml --resume (20.000 iterazioni)
```

Stessa ricetta ufficiale, ma il dataset è `mmhg_cs7_T` (solo split T del manifest congelato, circa 70% di CS-7, raggruppato per città) con etichette rimappate a 0..6. Il checkpoint ufficiale su tutta CS-7 **non** può sostituirla, perché ha visto R e V.

### Ricetta ufficiale letta nel codice (`cs7_catseg.yaml` + `config.yaml`, commit `eb5802d`)

| Voce | Valore |
|---|---|
| Iterazioni, batch | 20.000, 4 immagini |
| Ottimizzatore | AdamW, lr 2e-4, weight decay 1e-4, WarmupCosineLR senza warmup |
| Moltiplicatori | `CLIP_MULTIPLIER` 0.01 (q/v visuali e `in_proj_weight` testuale), `BACKBONE_MULTIPLIER` 0 (non c'è un backbone separato) |
| Clipping del gradiente | `full_model`, norma 2, valore 0.01 |
| Aumentazioni | `ResizeShortestEdge((512, 768), max 1024, choice)`, crop 512, flip, `ColorAugSSD` |
| Test | lato corto 512 (max 1024), finestra scorrevole 512 con sovrapposizione 0.333, uscita 512×1024 |
| Pesi CLIP | EVA02-CLIP-B-16 da `CACHE_DIR`; `MODEL.WEIGHTS` vuoto |

Nota: con i fotogrammi Cityscapes 2048×1024 il tetto di 1024 riduce entrambe le scelte (512 e 768) a 1024×512, quindi la scelta 768 non ha effetto. Il notebook e i LoRA replicano questo comportamento.

### Cosa cambia `train_base_T.py` rispetto alla ricetta

| Voce | Ufficiale | MMHG | Motivo |
|---|---|---|---|
| Dati | `cityscapes7_train` | `mmhg_cs7_T` (manifest), etichette 0..6 | analisi controllata |
| Valutazione | `cityscapes19_val`, periodo 40.000 | solo finale, su `mmhg_cs7_V` (7 classi) | riportata, mai usata per scegliere |
| Seme | casuale (`SEED` −1) | `SEED` 0 | tracciabilità |
| Checkpoint | ogni 5.000 | ogni 5.000 in `base_T_local` + copia ridotta riprendibile in `base_T` | interruzioni |
| Worker del dataloader | 8 | min(8, CPU − 1) | macchine con meno CPU |

La copia ridotta (in `base_T`, il nome `train_drive_out` viene da Colab) contiene i tensori non congelati, lo stato completo del trainer di Detectron2 (iterazione, ottimizzatore, scheduler) e lo sha256 dei parametri congelati. Alla ripresa i parametri congelati vengono ricostruiti dai pesi EVA e lo sha256 deve coincidere, altrimenti lo script si ferma. Alla fine in `base_T` va un `model_final.pth` con il solo modello.

### LoRA (`train_candidate`) rispetto alla ricetta della base

Stessa pipeline di resize, crop e flip, ma senza `ColorAugSSD` (si sovrapporrebbe alla famiglia fotometrica). AdamW con weight decay 0, coseno senza warmup, lr 2e-4, nessun clipping, 2.000 step × 4 immagini, stessa sequenza di immagini e di crop per ogni candidato.

## Scheda delle differenze rispetto al paper (da compilare dopo i run)

| Voce | Paper | MMHG | Stato |
|---|---|---|---|
| Dati di training della base | CS-7 completo (2.975) | Solo T (circa 2.080) | ipotesi, da misurare |
| Etichette CS-7 | trainId 0..13 (codice) | rimappate 0..6 | vedi INVENTORY punto 3 |
| Encoder visuale | q/v proj addestrati | base congelata + LoRA r=4 su q/v | dichiarato |
| Decoder / aggregatori | addestrati | congelati dopo la base | dichiarato |
| Target ACDC | split train (1.600) | idem | misurato nel codice |
| GPU | RTX 3090 | GPU Linux da circa 24 GB via SSH | non eseguito |
| mIoU della base su Dv-19 / Dv-58 | Tab. 2 | — | non eseguito |
