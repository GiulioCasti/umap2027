# progetto/ — pipeline P1 (UMAP 2027)

La specifica è in `HANDOFF.md`: leggerla prima di lavorare qui. Se contraddice altri CLAUDE.md, per questa cartella vale HANDOFF.md, salvo le deviazioni decise con Giulio elencate sotto.

## Struttura
- `DATA_OVERVIEW.md` — descrizione delle tabelle PitchBook (chiavi, righe, contenuto).
- `data/pitchbook/` — CSV grezzi PitchBook (gitignored, mai versionati né ridistribuiti). Letti solo dall'adattatore.
- `data/processed/<key>/` — le tabelle comuni salvate da `store.load_common` (parquet, gitignored come i CSV).
- `config/pipeline.yaml` — tutta la configurazione (taglio, finestre, filtri, campionatore, storie, feature, valutazione, fonti attive). Varianti con `config.apply_override(pipeline, {...})`. `config/rules.yaml` — regole di dominio copiate.
- `src/pipeline/`, un modulo per passaggio:

  | Passaggio | Modulo | Funzioni principali |
  |---|---|---|
  | contratto | `schema.py` | `SCHEMA` (9 tabelle), `validate` |
  | 1 adattatore | `adapters/<dataset>/` | `load(pipeline)`; `adapters.load_tables` sceglie il dataset da `pipeline["dataset"]`. Passaggi PitchBook: `repair_dates`, `build_rounds`, `build_companies`, `person_deal_rows` → `investor_rows` → `one_entity_per_round` → `to_person_rounds`, `build_people`, `build_org_rounds`, `build_orgs`, `build_affiliations`, `build_org_years`, `startups.build_startups` (= `funding_path`, `read_board` → `team_spells` → `present` → `experience_index`, `read_gender`, `combine`: la startup di ogni round all'anno prima del round) |
  | 2 eventi | `events.py` | `build_events` = `new_investments` → `assign_windows` (colonna `cut`) → `count_history` → `select_events`; `movers` (chi investe per un fondo nuovo: solo analisi, mai vista dai modelli) |
  | 3 candidati | `candidates.py` | `iter_candidates`, `build_candidates`, `sample_negatives` → `sample_eval`, `sample_train` |
  | 4 storie | `histories.py` | `Histories.get/frame/batches/sizes`, `represented_org` |
  | 5 persona | `person_features.py` | `build_person_features` = `person_at_cut` → `past_rounds`, `roles`, `org_size` → `combine` |
  | 6 feature opzionali | `features/match.py`, `features/event.py` | `attributes` (da `features.match.attributes`: i cinque del round, più i quattro della startup), `reference_cuts`, `check_reference`, `round_attributes`, `market_prior`, `profile` (smussamento verso il mercato o l'uniforme, `features.match.prior`; kernel sugli attributi numerici), `match_features`; `event_features` (dimensioni delle storie e caratteristiche della persona, per evento) |
  | 7 modelli, valutazione | `models/base.py`, `models/baselines.py`, `models/lgbm.py`, `models/moe.py`, `models/split.py`, `evaluation.py` | `ChoiceData`, `Ranker`; `NaiveBayes`, `source_scores`; `LambdaRank` (LightGBM, il tetto tabellare); `MoE` (esperti con un peso ≥ 0 per colonna di corrispondenza, partenza dagli esperti NB con le temperature di `fit_betas`, gate; `source_weights`, `responsibilities`, `attribute_weights`); `SplitByAngel` (una copia del modello per gli angel, senza `org`, e una per gli altri: controllo di robustezza dei pesi); `validate` (sviluppo), `run` (test finale), `evaluate`, `metrics`, `compare`, `bootstrap_mean`, `save_run` |
  | esperimenti | `experiments.py`, `scripts/run_experiments.py` | `run_validation` (griglie, `best.yaml`), `run_ablations` (senza una fonte alla volta), `run_test` (solo con `--test`, anche su tutti i candidati); uscite in `results/` |
  | 8 leakage | `checks.py` | `run_checks` = `history_checks`, `cut_checks`, `visibility_checks`, `portfolio_report` |
  | salvataggio | `store.py` | `load_common` (schema comune, eventi, caratteristiche della persona in parquet in `data/processed/<key>/`, costruiti la prima volta e poi riletti), `key` |

  `common/` e `adapters/pitchbook/{deals,people,team}.py` sono copiati da `the-future-is-not-a-feature`; `adapters/pitchbook/columns.py` dice quali colonne grezze si usano e perché le altre no.
- Tre notebook, per **capire** e verificare la pipeline e per i modelli:
  - `notebooks/01_dati.ipynb` — i dati: passaggi 1–5 dai CSV alle tabelle comuni (schema comune, eventi, candidati, storie, caratteristiche della persona), 6 feature di corrispondenza, 7 cosa vede un modello e controlli di leakage; alla fine salva le tabelle comuni (`store.load_common`).
  - `notebooks/02_modelli.ipynb` — i risultati, dalle tabelle salvate: 1 riferimenti (casuale, NB per fonte, NB tutte) e confronti tra fonti, 2 test sui mover con i NB, 3 LightGBM LambdaRank (griglia, tetto), 4 MoE (griglia, θ, pesi del gate per tipo d'investitore e fascia, mover e stayer), 5 test sotto `ESEGUI_TEST` con la valutazione completa.

  Ogni passaggio è **una chiamata a una funzione del pacchetto che fa un solo passaggio**, preceduta dalla spiegazione della regola e della scelta (markdown in italiano) e seguita dal risultato e da un controllo. Le funzioni composte (`load`, `build_person_rounds`, `build_events`, `build_person_features`) sono solo la catena di queste, e una cella **Verifica** controlla che diano lo stesso risultato. Chi aggiunge un passaggio al pacchetto lo espone come funzione e lo aggiunge al notebook. Vanno rieseguiti per intero dopo una modifica importante (`uv run jupyter nbconvert --to notebook --execute --inplace notebooks/01_dati.ipynb`, poi `02_modelli.ipynb`, in un kernel pulito) e le letture vanno riallineate ai numeri.
- `docs/` — i disegni ancora validi: `moe.md` (il MoE e gli esperimenti per il server), `test_mover.md` (il test sui mover), `features.md` (tutte le feature: calcolo, distribuzioni, uso nei modelli).
- `tests/` — test su dati sintetici piccoli (`synthetic.make_tables` è già nello schema comune). `results/<run>/` — solo `positions.parquet` + `config.yaml` di `save_run`.

## Concetti da sapere prima di toccare il codice
- **`cut`** (in `events`): tutto ciò che un modello vede ha data < `cut` = 1° giorno del trimestre della scelta, in ogni split. `score` non riceve `t` (la data della scelta darebbe via il round scelto). Le misure annuali si leggono all'anno `cut.year − 1`; paesi e quintili delle feature usano i round prima del 1° gennaio dell'anno del taglio.
- **500 candidati per evento per tutti i modelli**: il round scelto + 499 negativi uniformi, estratti per evento (stesso campione in ogni gruppo e per ogni modello) da `candidates.eval_sampler` in `ChoiceData.batches`; l'addestramento usa `train_sampler` (stessi valori = stessi candidati). `eval_sampler.n_negatives: null` = tutti i candidati, solo come controllo finale sul test. `build_candidates` resta completo.
- **Dopo l'adattatore niente legge tabelle grezze.** Un nuovo dataset = un nuovo `adapters/<nome>/` con `load(pipeline)` che restituisce lo schema comune.
- **I modelli** ricevono `ChoiceData`; `score` riceve solo `for_scoring()` (senza `round_id`/`company_id` scelti, `is_chosen`, `is_hard`). Le tabelle restano intere per i modelli a grafo, che devono rispettare `date < cut` da sé. Ablazioni = `active_sources` (da `sources:` in config). Un modello nuovo = un file con `name`, `fit`, `score`.
- **Memoria (macchina da 10 GB).** Candidati e feature di corrispondenza un trimestre alla volta (`ChoiceData.batches`); storie di tutti gli eventi a blocchi (`Histories.batches`, la rete intera non sta in RAM). `01_dati.ipynb` e `02_modelli.ipynb` arrivano a qualche GB ciascuno: eseguirli in kernel separati.

## Deviazioni da HANDOFF decise con Giulio
- Training = 5 anni prima di T−1, validazione = tutto l'anno T−1 (`events.past_years: 6`); dopo la scelta delle impostazioni `run` riaddestra su training + validazione. HANDOFF: solo T−1.
- `min_history: 1`: il primo investimento di una persona nei dati non è un evento.
- Rete di co-investitori a livello di **investitori** mai l'investitore per cui la persona agisce; non di persone (PitchBook conosce il referente solo per ~38% delle partecipazioni; la variante è stata tolta il 2026-11-30).
- Angel = `PrimaryInvestorType` in `pitchbook.angel_types` (default `["Angel (individual)"]`), oppure `Angel Group` con `pitchbook.angel_group: network` (default): il membro è angel, `entity_id` vuoto, il gruppo è un co-investitore nella rete; `org` = il gruppo è la sua organizzazione (come il vecchio esperimento). `people` conta i round da angel e no (`n_angel_rounds`, `n_other_rounds`).
- `events.exclude_jan1_rounds: true`: i round con data riparata o al 1° gennaio non sono né eventi né candidati, restano nelle storie.
- Niente taglio alla data della scelta: `cut = t` rivelerebbe il giorno del round scelto e metterebbe nelle storie i candidati del trimestre già avvenuti. Il taglio è sempre al trimestre (la variante a inizio T, `history_cut: T`, è stata tolta il 2026-11-30).
- `companies` senza `region` (HANDOFF la prevedeva): `HQGlobalRegion` è "Europe" per tutte le aziende; basta `country`.
- Storie di persona, fondo e rete limitate ai `histories.history_years: 3` anni prima del taglio (2026-11-27): senza limite il fondo arrivava a 7,5 anni in mediana e la rete a 16,5. Il mercato resta `market_months: 12`. Provati sulla validazione (2026-11-27) e scartati: rete pesata per co-investitore nei profili del naive Bayes (circa −15% di MRR della rete) e mercato a 6 mesi (nessuna differenza).
- Niente riproduzione di `ruolo_governa_strategia` (criteri di accettazione di HANDOFF): tolti dai notebook i confronti, tolto `config/reproduce_ruolo.yaml` (2026-11-27). Delle opzioni che servivano a riprodurlo restano `pitchbook.angel_group: org` (scelta di dominio aperta, REMINDER in 1.5) e `histories.org_includes_person: true` (punto aperto); tolte il 2026-11-30 `history_cut: T`, `events.org_follow_on: person_rounds` (il follow-on del fondo si legge sempre da `org_rounds`) e `histories.angel_org: entity`. `person_features` non ha più `role` (solo `role_group`; il livello grezzo resta in `affiliations.role`).

## Regole
- Nel codice, negli script e nei notebook niente riferimenti alle conversazioni o alla storia dello sviluppo (date delle decisioni, "deciso con", versioni precedenti, P1, handoff): solo la regola e il suo motivo. Il pacchetto si chiama `pipeline`.
- Codice, nomi, docstring del pacchetto in inglese; nel notebook markdown, commenti e nomi delle variabili in italiano; documentazione in italiano.
- Le scelte (impostazioni, varianti, iperparametri) si fanno sulla **validazione** (`evaluation.validate`, sezioni 1–4 di `02_modelli`); il test (`evaluation.run`, sezione 5, `ESEGUI_TEST`) solo a configurazione chiusa.
- Polars come base; pandas solo dove un modello lo richiede.
- Su disco solo le tabelle comuni di `store.load_common` (`data/processed/`, mai in git, chiave = configurazione + regole + codice che le costruisce) e i risultati in `results/`. Candidati, storie e feature di corrispondenza si ricostruiscono. Chi aggiunge codice che cambia quelle tabelle lo aggiunge a `store.KEY_CODE` (o la sua sezione di configurazione a `KEY_SECTIONS`).
- File copiati da `the-future-is-not-a-feature`: commento in testa con percorso d'origine (senza hash del commit) e adattamenti fatti.
- Ogni informazione visibile ai modelli deve avere data < `cut`; i controlli di `checks.py` girano a ogni run (`evaluation.run`). Un controllo nuovo va in `checks.py` con il suo test.
- Le scelte di dominio aperte stanno in configurazione e hanno un REMINDER nel notebook (angel, co-investitore abituale, fasce di ruolo).
- `../OLD/` non si tocca e nessun notebook la legge.

## Comandi
- `uv sync` — ambiente. `uv run pytest` — test. `uv run jupyter lab` — notebook.
- `uv run python scripts/run_experiments.py --stage all [--test] [--windows W1 W2] [--out results] [--quick]` — tutti gli esperimenti senza notebook (per il server: basta `data/processed/<key>/` copiata a mano, ~10 MB, con lo stesso codice e la stessa configurazione; senza, serve `data/pitchbook/`; mai in git). `--stage val` scrive `best.yaml`, `ablations` lo rilegge; `--test` solo a configurazione chiusa; `--quick` = griglie di un valore, per provare che tutto giri.
