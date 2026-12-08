# (a) Inventario verificato — 6 novembre 2026

| Voce | Stato | Dettaglio |
|---|---|---|
| Repository S²-Corr | **misurato** | `github.com/DZhaoXd/s2_corr`, HEAD = `eb5802df237b8d677405df4586145f8215f33c54` (commit del 24/06/2026), coincide con il riferimento del piano. Nessun diff. |
| Licenza | **misurato** | Il README dichiara Apache-2.0 (badge), ma nel repository **non c'è un file LICENSE**. Da chiarire prima di redistribuire codice derivato. |
| Dipendenze ufficiali | **misurato** | `requirements.txt`: torch 2.0.0 / torchvision 0.15.1, numpy 1.26.4, transformers 4.38.0, timm 0.4.12, cityscapesscripts 2.2.4, einops 0.8.1; Detectron2 non è fissato (installazione separata). Python 3.10 (README). |
| GPU nel container di sviluppo | **misurato** | Nessuna GPU (4 CPU, 15 GB RAM). Qui girano solo smoke test sintetici. |
| GPU per gli esperimenti | **non eseguito** | Serve una GPU da circa 24 GB. Il paper riporta circa 2 h (B/16) e 4 h (L/14) su RTX 3090: **riferito dagli autori**, non misurato. |
| Dataset sorgente | **non eseguito** | Cityscapes (registrazione richiesta): `leftImg8bit_trainvaltest.zip`, `gt_trainvaltest.zip`. |
| Dataset target | **non eseguito** | ACDC, BDD100K, Mapillary, ROADWork, inpaint41 (Google Drive degli autori). Servono solo in E3. |
| Checkpoint | **non eseguito** | Pesi EVA02-CLIP-B-16 (`CACHE_DIR` nel config punta a `/data/zd/...`); checkpoint S²-Corr ufficiale da cercare nel README. |

## Punti critici trovati leggendo il codice (da verificare in E0)

1. **LoRA non intercettabile con un wrapper.** L'attenzione EVA calcola `F.linear(input=x, weight=self.q_proj.weight, bias=self.q_bias)` (`eva_vit_model.py`, `Attention.forward` e `ss_attn`) e non chiama mai `self.q_proj(x)`. Un LoRA che avvolge il modulo verrebbe ignorato senza errori. Soluzione adottata: parametrizzazione del peso (`mmhg/adapters.py`), che vale per ogni accesso a `.weight`.
2. **Cache degli embedding testuali indipendente dal vocabolario.** `get_text_embeds` usa le chiavi `"default"` / `"alias_i"`: se in uno stesso processo cambia il vocabolario, vengono riusati embedding vecchi. È esattamente il rischio citato nel piano per il test d'ordine. `set_vocabulary` svuota sempre la cache, ed E0 verifica sia il comportamento corretto sia quello difettoso.
3. **Etichette CS-7 non rimappate.** `_ensure_gt7_from_gt19` conserva i trainId di Cityscapes (0,1,2,8,10,11,13), mentre il vocabolario di training ha 7 voci e la loss usa `one_hot(num_classes=7)`. Con questo codice il primo step con un pixel di classe 8, 10, 11 o 13 dovrebbe fallire, a meno che la `gtFine_7` degli autori non fosse già rimappata. Noi rimappiamo esplicitamente a 0..6. **Ipotesi da verificare al primo step della riproduzione ufficiale.**
4. **Percorsi fissi.** 19 riferimenti a `/data/zd/...` registrano i dataset all'import (in modo lazy). Noi registriamo nomi nostri dal manifest; per la riproduzione ufficiale bisogna modificare i percorsi.
5. **Target ACDC = split train.** `eval_7to19.sh` valuta ACDC su `rgb_anon/train` (1.600 immagini, coerente con il paper). Va scritto nella scheda delle differenze.
6. **Parametri addestrabili ufficiali (EVA):** `visual.blocks.*.attn.q_proj/v_proj` e `in_proj_weight` del text encoder. Il nostro LoRA usa le stesse proiezioni visuali (24 per B/16).
7. **Ordine di scansione dell'SSM:** l'indice di scansione è fisso (row-major a chunk). L'invarianza all'ordine del vocabolario resta una verifica da fare con la cache invalidata, non un difetto misurato.
8. **Un solo kernel compilato obbligatorio: xformers.** Il blocco Mamba usa per default il backend `pseudo` in PyTorch puro (`_Mamba1DAdapterLite`, con ripiego automatico se `mamba_ssm` manca); `apex` e `deepspeed` sono importati in `try` e hanno un ripiego (LayerNorm di torch al posto di quella fusa, checkpoint di torch). `xformers` invece è importato in `try` ma **non ha ripiego**: la configurazione `EVA02-CLIP-B-16.json` mette `"xattn": true` in entrambe le torri di CLIP, e senza xformers il primo passaggio in avanti si ferma (`'NoneType' object has no attribute 'memory_efficient_attention'`, misurato sulla 3090 l'8 dicembre 2026). `requirements.txt` non lo elenca. `setup.sh` installa `xformers==0.0.19`, la build di PyPI per torch 2.0.0+cu118, e `scripts/check_xformers.py` confronta sulla GPU la sua attenzione con la formula esplicita. S²-Corr non usa gli operatori CUDA di Detectron2, quindi una build di Detectron2 con i soli operatori CPU basta.
9. **Detectron2 non è citato nel README.** Lo fissiamo al commit `247691a1` (controlli di versione per torch ≥ 2.1 / 2.6 già protetti) e lo compiliamo con setuptools 69.5.1, perché `torch.utils.cpp_extension` di torch 2.0 importa `pkg_resources.packaging`. Il README installa torch 2.0.0 da PyPI (CUDA 11.7); su Colab usiamo la build cu118 (supporto ufficiale per le GPU Ada come la L4).
10. **Formato dei checkpoint di Detectron2.** Ottimizzatore e scheduler stanno in `checkpoint["trainer"]` (`_trainer.optimizer`, `hooks.LRScheduler`), non al primo livello. Una copia che salva solo `optimizer`/`scheduler` al primo livello ripartirebbe dall'iterazione 1 con un ottimizzatore nuovo: `train_base_T.py` salva l'intero `trainer`.

