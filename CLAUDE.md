# progetto/ — pipeline e esperimenti (UMAP 2027)

La specifica è `docs/design.md` (passaggi, regole e motivi, regole temporali, scelte aperte): leggerla prima di lavorare qui, e aggiornarla quando cambia una regola. Uso e struttura per chi arriva da fuori: `README.md`.

## Struttura
- `config/pipeline.yaml` — tutta la configurazione, una sezione per passaggio: `pitchbook`, `dates`, `windows`, `events`, `candidates`, `histories`, `person_features`, `features`, `sources`, `models` (per modello `params`, le impostazioni scelte, e `grid`, i valori della ricerca), `sweeps` (finestra e metodo della ricerca, finestre e ablazioni degli esperimenti), `evaluation`, `tracking` (progetto ed entità W&B), `seeds` (`candidates`; `models`, la lista dei semi: ogni modello una volta per seme; `bootstrap`). Varianti con `config.apply_override(pipeline, {...})` o `--override key.sub=value` (`config.parse_override`). `config/rules.yaml` — regole di dominio copiate.
- `data/pitchbook/` — CSV grezzi (gitignored, mai versionati né ridistribuiti), letti solo dall'adattatore. `data/processed/<key>/` — le tabelle comuni di `store.load_common` (parquet, gitignored).
- `docs/` — `design.md` (la specifica), `features.md` (feature: calcolo, distribuzioni, uso nei modelli), `moe.md`, `attention_moe.md`, `test_mover.md` (mover e analisi congelata), `dati.md` (le tabelle PitchBook).
- `scripts/run.py` — la riga di comando: `tables`, `search --model LightGBM|MoE|AttentionMoE|Attention` (ricerca degli iperparametri, sweep W&B, solo sulla validazione di `sweeps.search.window`), `experiments [--stage test]` (sweep W&B: i modelli di `sweeps.experiments.models`, oggi casuale, LightGBM, AttentionMoE, Attention, con `models.<famiglia>.params` su `sweeps.experiments.windows`; il MoE lineare resta nel codice ma non negli esperimenti, con le ablazioni se `sweeps.experiments.ablations`); `--sweep-id` (un'altra macchina sullo stesso sweep), `--count`, `--no-wandb` (la stessa lista in locale), `--override`, `--override-file`, `--out`, `--variant`; log in `log/` (gitignored). Non chiamarlo `pipeline.py`: ombreggerebbe il pacchetto.
- `src/pipeline/`, un modulo per passaggio:

  | Passaggio | Modulo | Funzioni principali |
  |---|---|---|
  | contratto | `schema.py` | `SCHEMA` (9 tabelle), `validate` |
  | 1 adattatore | `adapters/<dataset>/` | `load(pipeline)`; `adapters.load_tables` sceglie il dataset da `pipeline["dataset"]`. Passaggi PitchBook: `repair_dates`, `build_rounds`, `build_companies`, `person_deal_rows` → `investor_rows` → `one_entity_per_round` → `to_person_rounds`, `build_people`, `build_org_rounds`, `build_orgs`, `build_affiliations`, `build_org_years`, `startups.build_startups` (= `funding_path`, `read_board` → `team_spells` → `present` → `experience_index`, `read_gender`, `combine`: la startup di ogni round all'anno prima del round) |
  | 2 eventi | `events.py` | `build_events` = `new_investments` → `assign_windows` (colonna `cut`) → `count_history` → `drop_org_portfolio` → `select_events`; `movers` (chi investe per un fondo nuovo: solo analisi, mai vista dai modelli) |
  | 3 candidati | `candidates.py` | `iter_candidates`, `build_candidates`, `sample_negatives` → `sample_eval`, `sample_train` (seme `seeds.candidates`) |
  | 4 storie | `histories.py` | `Histories.get/frame/batches/sizes/coinvestors`, `represented_org` |
  | 5 persona | `person_features.py` | `build_person_features` = `person_at_cut` → `past_rounds`, `roles`, `org_size` → `combine` |
  | 6 feature opzionali | `features/match.py`, `features/event.py`, `features/candidate.py` | `attributes` (da `features.match.attributes`), `reference_cuts`, `check_reference`, `round_attributes`, `market_prior`, `profile` (smussamento verso l'uniforme o il mercato, `features.match.prior`; kernel sugli attributi numerici), `match_features`; `event_features`, `category_frequencies`; `round_cells`, `prior_network` (il candidato da solo, gli stessi valori per LightGBM e per i transformer) |
  | 7 modelli, valutazione | `models/{base,baselines,lgbm,moe,split,tokens,attention_moe,attention}.py`, `evaluation.py` | `ChoiceData`, `Ranker`; `RandomRanker` (il riferimento); `LambdaRank` (il tetto tabellare); `MoE` (`source_weights`, `responsibilities`, `attribute_weights`; `GateInputs`, gli ingressi del gate); `AttentionMoE` (esperti transformer sulla storia di ogni fonte, mercato lineare, gate del MoE; `expert_scores`, `placebo`; [docs/attention_moe.md](docs/attention_moe.md)); `SplitByAngel` (controllo di robustezza); `AttentionRanker` (B: stessi ingressi dell'AttentionMoE, un contesto unico per tutte le fonti e punteggio libero; PyTorch, GPU se c'è); `tokens`: `RoundTokenizer`, `Cells`, `History`, `RowColumnBlock`, `column_readout` (ingressi e pezzi comuni ai due transformer); `validate` (sviluppo), `run` (test finale), `evaluate`, `METRICS` (HR@1/5/10/20/50/100, NDCG@10, MRR, AUC), `metrics`, `compare`, `groups` → `metrics_by_group`, `compare_by_group` (le stesse posizioni divise per tipo d'investitore, fascia di storia, angel; con una colonna `seed`, ogni metrica per seme ed evento, mediata sui semi per evento, poi bootstrap), `bootstrap_mean`, `save_run` |
  | esperimenti | `experiments.py` | una run = (stage, window, model, settings, without, seed), una per seme di `seeds.models`: `search_runs`, `experiment_runs`, `execute` (fit, posizioni con la colonna `seed`, `save_run`, riga di `summary.csv`), `best` (l'MRR medio sui semi), `load_positions` (le posizioni di tutti i semi di una run, da `results/`), `folder`; `make_model(famiglia, impostazioni, pipeline, seed=None)` (= `params` + impostazioni + il seme, per default il primo di `seeds.models`; anche `random`), `references`, `grid`, `run_name`; sweep W&B: `search_sweep` (griglia × semi), `experiment_sweep`, `run_from_sweep` (controlla `config_hash`) |
  | tracciamento | `tracking.py` | `WandbTracker.log_run`, `metrics`, `moe_tables`: una run W&B per run di modello e seme (`seed` nella configurazione; gruppo = variante, origine `cli` o `notebook`), con configurazione, macchina, commit, metriche, θ del mercato e gate dell'AttentionMoE; acceso per default (`--no-wandb`, `USE_WANDB = False` in `02_modelli`); entità e progetto da `.env`; le posizioni restano solo in `results/` |
  | 8 leakage | `checks.py` | `run_checks` = `history_checks`, `cut_checks`, `visibility_checks`, `portfolio_checks` |
  | salvataggio | `store.py` | `load_common`, `key` |

  `common/` e `adapters/pitchbook/{deals,people,team}.py` sono copiati da `the-future-is-not-a-feature` (solo le funzioni usate); `adapters/pitchbook/columns.py` dice quali colonne grezze si usano e perché le altre no.
- Due notebook, per **capire** e verificare la pipeline e per i modelli:
  - `notebooks/01_dati.ipynb` — passaggi 1–5 dai CSV alle tabelle comuni (1.10 la startup di ogni round), 6 feature di corrispondenza, 7 cosa vede un modello e controlli di leakage; alla fine salva le tabelle comuni.
  - `notebooks/02_modelli.ipynb` — dalle tabelle salvate: 1 riferimento casuale, 2 LightGBM e 3 AttentionMoE con `models.<famiglia>.params` su W1 e W2, niente ricerca degli iperparametri (in 3 anche θ del mercato, pesi del gate per tipo d'investitore e fascia, mover e stayer, placebo, ablazione contro gate; l'AttentionMoE richiede la GPU, `ESEGUI_ATTENTION_MOE`), 4 test sotto `ESEGUI_TEST`. Il MoE lineare non c'è più. I modelli si costruiscono solo con `X.make_model` / `X.references`, con un seme solo (il primo di `seeds.models`): tutti i semi girano con `scripts/run.py`.

  Ogni passaggio è **una chiamata a una funzione del pacchetto che fa un solo passaggio**, preceduta dalla spiegazione della regola e della scelta (markdown in italiano) e seguita dal risultato e da un controllo. Le funzioni composte (`load`, `build_person_rounds`, `build_events`, `build_person_features`) sono solo la catena di queste, e una cella **Verifica** controlla che diano lo stesso risultato. Chi aggiunge un passaggio lo espone come funzione e lo aggiunge al notebook. Dopo una modifica importante i notebook vanno rieseguiti per intero (`uv run jupyter nbconvert --to notebook --execute --inplace notebooks/01_dati.ipynb`, poi `02_modelli.ipynb`, in kernel puliti) e le letture riallineate ai numeri.
- `tests/` — test su dati sintetici (`synthetic.make_tables`, `make_random_tables`, `RANDOM_PIPELINE`); nessuno legge PitchBook.
- `results/` — `<stage>/summary.csv` (una riga per run e seme) e `<stage>/<finestra>/<run>_seed=<seme>/{positions.parquet,config.yaml}` per `val`, `search`, `test` (`experiments.load_positions` raccoglie tutti i semi di una run); le varianti in `results/variants/<nome>/` con la stessa forma.
- `.github/workflows/tests.yml` — CI: `ruff check`, `ruff format --check`, `pytest`.

## Concetti da sapere prima di toccare il codice
- **Evento = una persona in un trimestre**, con tutte le sue scelte (nuovi investimenti) del trimestre come positivi della stessa lista; le scelte stanno solo nella colonna `choices` (la risposta, che `for_scoring` toglie; `events.chosen` = una riga per scelta). Il fondo della persona e il tipo d'investitore si leggono al taglio (`histories.org_at_t: last_round`), mai dalle scelte.
- **`cut`** (in `events`): tutto ciò che un modello vede ha data < `cut` = 1° giorno del trimestre, in ogni split. `score` non riceve le scelte né le loro date. Le misure annuali si leggono all'anno `cut.year − 1`; paesi e quintili usano i round prima del 1° gennaio dell'anno del taglio; la startup è quella dell'anno prima del round.
- **Candidati**: ogni valutazione, ricerca degli iperparametri compresa, usa tutti i candidati del trimestre (`eval_sampler.n_negatives: null`), gli stessi per ogni modello; l'addestramento 499 negativi (`train_sampler`), estratti per evento con `seeds.candidates`. Con più scelte, l'addestramento usa un esempio per scelta (le altre scelte dell'evento tolte) e le metriche si calcolano per evento (`evaluation.per_event`).
- **Semi**: ogni modello, il casuale compreso, si addestra e si valuta una volta per seme di `seeds.models` (5), gli stessi per tutti, anche nella ricerca; le metriche si calcolano per evento e seme, si mediano sui semi per evento, poi il bootstrap per persona. Prova veloce: `--override "seeds.models=[0]"`.
- **Dopo l'adattatore niente legge tabelle grezze.**
- **I modelli** ricevono `ChoiceData`; `score` riceve solo `for_scoring()`. Ablazioni = `active_sources`. Un modello nuovo = un file con `name`, `fit`, `score`, più la sua voce in `models` se ha impostazioni.
- **Memoria (macchina da 10 GB).** Candidati e feature di corrispondenza un trimestre alla volta; storie a blocchi (`Histories.batches`). I notebook arrivano a qualche GB ciascuno: kernel separati. Le tabelle comuni si costruiscono dai CSV in ~10 s e 2 GB.

## Varianti provate e scartate (non riproporle senza un motivo nuovo)
- Rete di persone invece che di investitori; taglio a inizio T (`history_cut: T`); follow-on del fondo da `person_rounds`; `angel_org: entity`; riproduzione di `ruolo_governa_strategia`.
- Rete pesata per co-investitore nei profili (circa −15% di MRR della rete); mercato a 6 mesi (nessuna differenza).
- Smussamento verso il mercato: l'uniforme dà più MRR a LightGBM e MoE su W1.
- `team_experience` e `team_women` come attributi: θ ≈ 0 nel MoE, nessun guadagno; restano nella tabella `startups`.
- Frequency encoding delle categoriche: stesso MRR, pesi del gate meno leggibili; resta l'opzione `encoding=`.
- Testo delle aziende (`Description`, `Keywords`): fotografia del 2024–25, tolto.

## Analisi congelate
- **Naive Bayes, ogni fonte da sola e test sui mover esterno al gate**: tolto il naive Bayes dal codice; come si faceva, i risultati e come riprenderla (MoE a una sola fonte; esperti addestrati su W1 2016–18 e valutati sul 2019–21) in `docs/test_mover.md`. Codice com'era nel commit `f6ef9ea`. Non riprenderla senza che lo chieda Giulio.

## Regole
- Nel codice, negli script e nei notebook niente riferimenti alle conversazioni o alla storia dello sviluppo (date delle decisioni, "deciso con", versioni precedenti, P1, handoff): solo la regola e il suo motivo. Il pacchetto si chiama `pipeline`.
- Codice, nomi, docstring del pacchetto in inglese; nel notebook markdown, commenti e nomi delle variabili in italiano; documentazione in italiano.
- Le scelte (impostazioni, varianti, iperparametri) si fanno sulla **validazione**: gli iperparametri con `scripts/run.py search` solo su W1, il punto migliore copiato in `models.<famiglia>.params`; esperimenti e notebook usano `params` e non cercano iperparametri. Il test (`evaluation.run`, `scripts/run.py experiments --stage test`, sezione 4 di `02_modelli`) solo a configurazione chiusa.
- Impostazioni, griglie e seed solo in `config/pipeline.yaml`, mai scritti nel codice o nei notebook.
- Polars come base; pandas solo dove un modello lo richiede.
- Su disco solo le tabelle comuni (`data/processed/`) e i risultati (`results/`). Chi aggiunge codice che cambia le tabelle comuni lo aggiunge a `store.KEY_CODE` (o la sua sezione di configurazione a `KEY_SECTIONS`).
- File copiati da `the-future-is-not-a-feature`: commento in testa con percorso d'origine e adattamenti fatti.
- Ogni informazione visibile ai modelli deve avere data < `cut`; un controllo nuovo va in `checks.py` con il suo test.
- Le scelte di dominio aperte stanno in configurazione e hanno un REMINDER nel notebook (angel, co-investitore abituale, fasce di ruolo).
- Prima di consegnare: `uv run ruff check .`, `uv run ruff format .`, `uv run pytest -q` (la CI li ripete).
- `../OLD/` non si tocca e nessun notebook la legge.

## Comandi
- `uv sync --group dev` — ambiente; per W&B `cp .env.example .env` e `uv run wandb login` una volta per macchina. `uv run pytest -q` — test. `uv run ruff check .` / `uv run ruff format .` — lint e formattazione. `uv run jupyter lab` — notebook.
- `uv run python scripts/run.py {tables,search,experiments} [--model ...] [--stage val|test] [--sweep-id ID] [--count N] [--no-wandb] [--override k=v ...] [--out results]` — tutto senza notebook. Per il server basta copiare `data/processed/<key>/` (~13 MB) con lo stesso codice e la stessa configurazione; senza, serve `data/pitchbook/`.
