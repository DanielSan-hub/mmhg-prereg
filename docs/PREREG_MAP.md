# Dal documento al codice

Dove si trova, nel codice, ogni elemento della preregistrazione «MMHG · Preregistrazione: prevedere gli effetti degli adattatori» (6 dicembre 2026). Nomi come nel documento.

| Documento | Impostazione (`configs/prereg.yaml`) | Codice | Fase |
|---|---|---|---|
| Divisione per città T/R/V, 64 sonde P in T | `manifest` | `mmhg/manifest.py`, passo `manifest` | dati |
| Verifica: Cityscapes val, 3 città nuove, aperta una volta | `paths.verification`, `verification` | `manifest.verification_record`; guardia in `run.py guard()`; `freeze`, `collect_verification` | dati, verifica |
| Base S²-Corr ViT-B/16 solo su T | `base` | `scripts/train_base_T.py` | base |
| Adattatore LoRA di rango 4 su q/v, si usa D = BA | `adapters.rank`, `adapters.alpha` | `mmhg/adapters.py` (`correction`, `activate_scaled`) | pilota, margine, completo |
| Concorrente k di c: la classe più confusa dalla base su T | — | passo `pairs` (`regions.competitor_pairs`) | regioni |
| Regioni interno / bordo / sfondo verificato, 8 px, almeno 256 px | `regions` | `mmhg/regions.py` (`pair_regions`), passo `regions` | regioni |
| Readout m = media di z_c − z_k, z = logit del punteggio finale | — | `probes.readout_vector`, `s2corr_bridge.readout_logits` (1 − p dai logit delle finestre, vedi sotto) | pilota, completo |
| E(α) = m(θ + αD) − m(θ) | `signatures.alphas`, `pilot.alphas` | `probes.measure_E` | pilota, completo |
| J = ⟨∇m(θ), D⟩, per blocco | `signatures.compute_j` | `probes.sensitivity_J` (un backward per readout, gradiente rispetto ai pesi di base) | pilota, completo |
| Eval, fp32 senza TF32 | — | `s2corr_bridge.exact_fp32` (toglie anche l'autocast del codice ufficiale) | pilota, completo |
| Pilot: combo_s0, blocco con ‖D_b‖ massimo scelto prima, 32 sonde, α = 0,25 / 0,5 / 1 | `pilot` | passi `pilot_block`, `pilot_measure`, `pilot_report`; regole in `mmhg/pilot.py` | pilota |
| Controllo del codice: differenze centrali, ε = 1e-2, 4 immagini, 1% dove \|J\| ≥ 0,05 | `pilot.fd_eps`, `fd_images`, `code_check_rel_tol`, `min_abs_j` | `probes.central_difference`, `pilot.analyse` | pilota |
| Controllo del margine (E1) su V clean, 4 adattatori del seme 0 e la base | `e1`, `utilities` | passi `collect_utilities`, `e1_report` (`mmhg/e1.py`) | margine |
| Controllo del rumore obbligatorio | `e1.noise_gate: true` | registrato in `e1_rule.json` prima dei dati | margine |
| Libreria: 4 famiglie × 2 semi; haze e JPEG solo in verifica | `adapters.library`, `second_seed`, `reserve` | `transforms.py` (`jpeg`, `verification_family`), passo `train_full` | completo |
| Firme: E regionale / globale, E+J, E a due intensità, J scambiato, firma scambiata, partizione casuale, norma e spettro di D | `selector.swap` | `mmhg/selector.py` (`Signatures`), passo `signatures` | completo |
| Selettore F(contesto, firma), τ fissata su V, una famiglia esclusa alla volta | `selector` | `selector.py`, passo `selector_dev` | completo |
| Centroide CLIP con soglia (SemLA) | `selector.centroid_images` | passo `centroids`, `selector.centroid_policy` | completo |
| Test per blocco: ⟨∇m(θ+D), D_b⟩, blocco di controllo di norma simile | `block_test` | passo `block_test` (`mmhg/blocktest.py`) | completo |
| Δ₁, Δ₂, esito positivo / negativo / inconcludente, δ = 0,5 | `final` | passo `final_report` (`mmhg/final.py`) | verifica |
| 12 classi mai annotate: perdita massima 0,5 punti sull'estremo inferiore dell'IC95 | `final.unseen_tolerance_pts` | `final.Analysis.unseen` | verifica |

## Casi che il documento non copre

- Pilot senza punti abbastanza grandi per applicare le regole (nessun \|J\| ≥ 0,05 nelle immagini delle differenze centrali, o una regione senza punti con \|αJ\| ≥ 0,05 ad α = 0,25 quando nessun'altra regione fallisce): il report dice «REGOLE NON APPLICABILI» e la scelta se calcolare J (`signatures.compute_j: true` o `false`) passa a una persona. La scelta entra nel blocco della verifica con il resto del config.
- Riferimenti senza valore sulla famiglia JPEG (il miglior fisso si sceglie su V, dove JPEG non compare): con la regola del documento il loro esito non può essere positivo; il report lo segnala.

## Correzioni del codice dopo una misura

- 9 dicembre 2026, dopo il primo pilot sulla base vera, il cui controllo del codice non è passato. Prima z si calcolava come logit(p) con 1 − p ottenuto per sottrazione: in float32 vicino a 1 i numeri distano 6e-8, quindi di un pixel con p = 1 − 1e-5 si conosce 1 − p solo a meno dello 0,3–1% (z a meno di qualche millesimo), e la differenza centrale con ε = 1e-2 divide quell'errore per 2ε = 0,02. Ora `readout_logits` calcola 1 − p con gli stessi passi ufficiali applicati a σ(−s) (s = logit di ogni finestra): in aritmetica esatta z non cambia (stesso taglio a 1e-6), cambia solo la precisione. Il codice ufficiale gira invariato e p + (1 − p) = 1 si controlla su ogni pixel. Soglie e regole del pilot non cambiano; le sue misure si rifanno tutte (i file parziali calcolati alla vecchia maniera non si riusano). La fase `diagnosi` (passo `pilot_diag`) confronta le due letture sulle stesse immagini del controllo, con ε = 1e-2, 3e-2 e 1e-1.
