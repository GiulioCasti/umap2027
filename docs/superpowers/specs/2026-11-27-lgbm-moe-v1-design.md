# LightGBM LambdaRank e MoE v1 — disegno

27 novembre 2026

## Perché
P1 si legge dai pesi del gate del miglior modello con gate. Il **MoE v1** è il primo modello con un gate: esperti NB fissi, si apprende solo il gate. **LightGBM LambdaRank** è il tetto tabellare: se il MoE v1 gli arriva vicino, i suoi pesi descrivono un modello che non lascia molto indietro. Tutti e due girano su questo PC (CPU, 10 GB). Giulio li lancia dal notebook; i test girano su dati sintetici.

## Fuori da questo lavoro
MoE v2 (esperti appresi), GNN, segnali strutturali a un passo come feature, il controllo con storie lunghe, l'esecuzione sui dati veri.

## Campionatore comune: 1 scelto + 499 negativi uniformi (deciso con Giulio, 27/11)
- **Valutazione**: ogni modello vede, per ogni evento, il round scelto e 499 candidati non scelti estratti in modo uniforme tra quelli del trimestre (`candidates.eval_sampler: {n_negatives: 499, seed: 0}`). Così le metriche si confrontano tra finestre (oggi circa 3.000 candidati in W1, 2.100 in W2, minimo 591) e tra configurazioni. Un evento con meno di 500 candidati li tiene tutti. `n_negatives: null` = tutti i candidati: la valutazione completa resta come controllo, da fare una volta sul test finale (le metriche campionate possono cambiare l'ordine dei modelli: Krichene e Rendle, KDD 2020).
- **Stesso campione per lo stesso evento, sempre**: l'estrazione dipende solo da `event_id` e dal seme (un generatore per evento), non da quali altri eventi stanno nel gruppo. Il campionatore di oggi (`sample_train`) estrae per gruppo: va cambiato.
- **Addestramento**: `candidates.train_sampler: {n_negatives: 499, hard_share: null, seed: 0}`, la stessa estrazione per evento. Con gli stessi valori, i candidati di addestramento sono esattamente quelli della valutazione. LightGBM e il MoE v1 (temperature e gate) si addestrano su questi.
- Il campione si applica in `ChoiceData.batches`; `build_candidates` e le statistiche di `01_dati` (sezione 3) restano sui candidati completi. Le metriche di `02_esperimenti` cambiano: le letture vanno rifatte.

## Interfaccia
Entrambi sono un file in `src/p1pipe/models/` con `name`, `fit(train, val, active_sources)`, `score(data)`, come chiede `base.Ranker`; `score` riceve `for_scoring()` (niente risposta) e lavora un trimestre alla volta (`evaluate` gli passa un trimestre). `run` chiama `fit` due volte, la seconda con `val=None` su training + validazione: i due modelli funzionano anche senza `val`.

## LightGBM LambdaRank (`models/lgbm.py`, classe `LambdaRank`)
- **Feature per candidato**: le colonne di `match_features` delle fonti attive (persona, fondo, rete con i decay di `features.match`; il mercato con le sue 5 colonne), le dimensioni delle storie dell'evento (`n_person`, `n_org`, `n_network`), le caratteristiche della persona (`n_past_rounds`, `years_since_last`, `org_size`, `org_median_round_amount` numeriche; `investor_type`, `role_group` categoriche). Le caratteristiche dell'evento sono uguali per tutti i suoi candidati: contano solo nelle interazioni con le colonne di corrispondenza, ed è quello che serve.
- **Ablazioni**: le colonne e le dimensioni delle fonti non attive non entrano.
- **Addestramento**: `lambdarank`, un gruppo per evento, etichetta = `is_chosen`. Si addestra sui candidati del campionatore comune (`train_sampler`, 499 negativi uniformi): circa 7 milioni di righe.
- **Iterazioni**: niente early stopping. `n_estimators` (default 500), `learning_rate`, `num_leaves`, `min_data_in_leaf` sono argomenti del costruttore, scelti come ogni altra impostazione con `V.validate` (MRR sugli stessi eventi e sugli stessi candidati); `V.run` riaddestra su training + validazione con gli stessi valori. Così il modello valutato in validazione e quello del test sono costruiti allo stesso modo, come per gli altri modelli. `val` non viene usato.
- **Punteggio**: le stesse feature sui candidati del trimestre, `predict`.

## MoE v1 (`models/moe.py`, classe `MixtureV1`, anche `SourceWeighted`)
- **Esperti**: per ogni fonte attiva (persona, fondo, rete, mercato), il punteggio NB `score_s(c)` = somma dei 5 log-profili (senza decay), lo stesso di `NaiveBayes`. Probabilità sui candidati dell'evento: `P_s(c) = softmax_c(beta_s * score_s(c))`, sui candidati del campionatore comune: tutti gli esperti si normalizzano sullo **stesso** insieme, quindi la mistura è un modello di scelta ben definito su quell'insieme, lo stesso su cui si valuta.
- **Passo 1, temperature**: per ogni fonte, `beta_s` = il valore di una griglia (31 valori tra 0,01 e 10, scala logaritmica; prima 0,1–10, allargata perché sui dati veri il mercato toccava 0,1) che massimizza la log-verosimiglianza della scelta sul training, con l'esperto da solo. Un passaggio sul training un trimestre alla volta: per evento, fonte e beta si tengono solo il punteggio del round scelto e il log-normalizzatore.
- **Passo 2, gate**: `w(x) = softmax(W x + b)` sulle fonti attive. Una fonte è **mascherata** (peso 0) quando la sua storia è vuota: fondo per gli angel e per i fondi senza round, rete vuota. Il NB di una storia vuota è il mercato: tenerla renderebbe due esperti identici e i loro pesi non identificati. La persona ha sempre almeno un round (`min_history: 1`), il mercato c'è sempre. `x` = log(1 + `n_person`), log(1 + `n_org`), log(1 + `n_network`), `years_since_last`, log(1 + `org_size`) con un indicatore di mancante, `investor_type` e `role_group` in one-hot (categorie viste nel training, le altre a zero). Le numeriche standardizzate sul training.
- **Stima del gate**: si massimizza la verosimiglianza della mistura, `sum_e log sum_s w_s(x_e) P_s(scelto_e)`, meno una penalità L2 `l2` (default 1,0) su `W`, con L-BFGS (`scipy.optimize`); il gradiente rispetto ai logit è `r_es − w_es`, con `r` le responsabilità. Stesso ottimo dell'EM, senza iterazioni da controllare.
- **Punteggio**: `log sum_s w_s(x) P_s(c)` sui candidati del trimestre.
- **`source_weights(data)`**: `event_id`, `person_id`, `w_person`, `w_org`, `w_network`, `w_market` (pesi a priori, 0 per le fonti mascherate o non attive).
- **`responsibilities(data)`**: le stesse colonne con le responsabilità a posteriori `r_es`. Usa il round scelto, quindi solo per l'analisi, mai in `score`.

## Notebook
Un notebook nuovo, `notebooks/03_modelli.ipynb`. `02_esperimenti` arriva già a circa 7 GB: i modelli ripartono da un kernel pulito, ricostruendo le tabelle comuni come fa 02 (`load_tables`, `build_events`, `build_choice_data`).
1. Le tabelle comuni.
2. LightGBM: `V.validate` su W1 e W2 per una piccola griglia (`n_estimators` 200/500/1000, `num_leaves` 15/31/63), confronto appaiato con NB persona e NB tutte, importanza delle feature sommata per fonte.
3. MoE v1: `V.validate`, temperature stimate, confronto appaiato con NB persona e LightGBM; pesi medi del gate per tipo di investitore e per fascia di storia, con errore dal bootstrap per persona; pesi e responsabilità su mover e stayer (`E.movers`).
4. Test (`ESEGUI_TEST = False`): `V.run` e `save_run` per i due modelli.

Ogni sezione con markdown in italiano (regola e perché), una chiamata per cella, un controllo, una "Lettura" da scrivere dopo l'esecuzione.

## Dipendenze
`lightgbm` e `scipy` in `pyproject.toml` (`uv add`).

## Test
Un generatore di dati sintetici più grande (`synthetic.make_random_tables`: decine di persone, centinaia di round, persone con un settore preferito, fondi a caso), perché quello di oggi ha un solo evento di training. `tests/test_lgbm.py` e `tests/test_moe.py` sui dati sintetici di `test_models.py`: i modelli passano per `V.run` e danno una riga per candidato; le ablazioni tolgono le colonne delle fonti spente; nel MoE i pesi sommano a 1, sono 0 per una fonte mascherata (un angel non ha il fondo), `score` non usa la risposta (stesso risultato con e senza `is_chosen`), e su un caso costruito il gate dà più peso all'esperto che mette in alto il round scelto.

## Scelte mie, da controllare
- Niente early stopping: il numero di alberi si sceglie sulla validazione come gli altri iperparametri (corretto dopo la domanda di Giulio, 27/11).
- Maschera sulle storie vuote invece di lasciare che il gate impari da solo.
- Il gate vede le dimensioni delle storie: è un'informazione legittima (data < `cut`), ma i pesi vanno letti anche "a parità di dimensioni".
- Niente segnali strutturali a un passo in LightGBM per ora: arrivano con un modulo di feature a parte.
- Notebook nuovo `03_modelli` invece di nuove sezioni in 02, per la memoria.
- `scipy` come dipendenza per L-BFGS invece di un ottimizzatore scritto a mano.
