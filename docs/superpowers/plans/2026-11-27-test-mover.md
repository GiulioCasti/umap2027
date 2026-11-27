# Test sui mover — piano di implementazione

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** marcare gli eventi in cui la persona investe per un fondo nuovo (mover) e confrontare NB persona e NB fondo su mover e stayer.

**Architecture:** una funzione `events.movers` (fuori da `events`, che arriva ai modelli) dà `is_mover`, il fondo di provenienza e un indice di "fondo gemello". `01_dati` la mostra nella sezione 2.6, `02_esperimenti` la usa nella 7.5 (W1 train + val) e nella 9 (test, con `ESEGUI_TEST`).

**Tech Stack:** Python 3.12, Polars, pytest, Jupyter (uv).

**Spec:** `docs/superpowers/specs/2026-11-27-test-mover-design.md`

## Global Constraints
- Codice, nomi e docstring del pacchetto in inglese; markdown, commenti e variabili del notebook in italiano.
- `movers` legge solo righe con data < `cut`; non diventa una colonna di `events` né di `person_features`.
- Niente tabelle intermedie su disco. Polars, niente pandas.
- Notebook: una chiamata = un passaggio, markdown con regola e perché prima, controllo dopo. **Non rieseguire i notebook interi**: Giulio li gira cella per cella; le "Lettura" restano da scrivere sui suoi numeri.
- Niente commit se Giulio non lo chiede; nei commit niente riga Co-Authored-By.

## Review Focus
- `org_at_t: affiliation` (fondo da `affiliations`, può essere null anche per un non angel): `is_mover` False, non errore. Test in Task 1 (`test_movers_null_org`).
- `history_years: null` (storia senza limite): il round altrove conta a qualunque data < `cut`. Test in Task 1 (`test_movers_history_years`).
- Una persona con round altrove e anche col fondo nuovo prima del `cut` non è mover. Test in Task 1 (caso E2).
- Più round altrove con fondi diversi: `prev_org_id` = il fondo del round più recente, a pari data il più piccolo per id. Test in Task 1 (`test_movers_prev_org_latest`).
- Fondo di provenienza senza round in `org_rounds` nella storia: `prev_shared` null, non divisione per zero. Test in Task 1 (`test_movers_prev_shared`).

---

### Task 1: `events.movers`

**Files:**
- Modify: `src/p1pipe/events.py` (nuova funzione dopo `with_investor_type`; una riga nella docstring del modulo)
- Test: `tests/test_movers.py` (nuovo)
- Modify: `CLAUDE.md` (riga del passaggio 2 nella tabella: aggiungere `movers` tra le funzioni, "analisi, non visto dai modelli")

**Interfaces:**
- Consumes: `p1pipe.histories.represented_org(events, tables, pipeline) -> pl.Series`
- Produces: `movers(events: pl.DataFrame, tables: dict[str, pl.DataFrame], pipeline: dict[str, Any]) -> pl.DataFrame` con colonne `event_id: String`, `is_mover: Boolean` (mai null), `prev_org_id: String` (null se non mover), `prev_shared: Float64` (null se non mover o senza round del fondo di provenienza); una riga per evento, nell'ordine di `events`.

Regole (dalla spec):
- fondo dell'evento = `represented_org`; null → non mover;
- non mover se la persona ha una riga di `person_rounds` con `org_id` = quel fondo e data < `cut` (a qualunque data);
- mover se ha una riga con `org_id` non null e diverso, con data in [`cut` − `history_years` anni, `cut`) (`history_years: null` → qualunque data < `cut`);
- `prev_org_id` = `org_id` della più recente di quelle righe, a pari data il più piccolo;
- `prev_shared` = tra i round di `prev_org_id` in `org_rounds` nella stessa finestra di date, la quota a cui partecipa anche il fondo nuovo (stesso `round_id` in `org_rounds`).

- [ ] **Step 1: Scrivere i test**

Tabelle costruite nel test con `schema.SCHEMA` (`person_rounds`, `org_rounds`, `affiliations` vuota); pipeline `{"histories": {"org_at_t": "event", "angel_org": "none", "history_years": 3}}`; eventi con solo `event_id`, `person_id`, `cut`, `org_id`, `entity_id`, `is_angel`. Dati:
- P1: R1 2020-03-01 O1; R2 2021-05-01 O1; R3 2021-06-01 angel (org null); R6 2022-02-01 O2 (dopo il cut);
- P3: R5 2016-04-01 O2 (fuori dai 3 anni);
- `org_rounds`: O1 in R1, R2; O2 in R1; R7 2022-03-01 con O1 e O2 (dopo il cut).

Eventi, tutti con `cut` 2022-01-01: E1 (P1, O2), E2 (P1, O1), E3 (P3, O1), E4 (P1, angel, org null).

```python
def test_movers():
    m = rows(E.movers(EVENTS, TABLES, PIPELINE))   # {event_id: (is_mover, prev_org_id, prev_shared)}
    assert m == {
        "E1": (True, "O1", 0.5),    # O1 in R1 e R2, O2 anche in R1; R6 e R7 dopo il cut non contano
        "E2": (False, None, None),  # ha già investito con O1
        "E3": (False, None, None),  # il round con O2 è del 2016, fuori dai 3 anni
        "E4": (False, None, None),  # angel: nessun fondo
    }

def test_movers_history_years():   # history_years None: E3 -> (True, "O2", 1.0)
def test_movers_null_org():        # org_at_t "affiliation" con affiliations vuota: tutti (False, None, None)
def test_movers_prev_org_latest(): # in più P1 con O3 il 2021-05-01 (stessa data di R2); evento P1 con fondo O9 -> prev_org_id "O1"
def test_movers_prev_shared():     # P4 con un round O5 nel 2021, O5 senza righe in org_rounds; evento P4 con O1 -> (True, "O5", None)
def test_movers_ignores_future():  # in più una riga P3 2022-06-01 con O9 in person_rounds: E3 invariato
```

Il valore atteso di `test_movers_history_years` si calcola sui dati: con `history_years: None`, per E3 (P3, fondo O1) il round altrove è R5 (O2); i round di O2 prima del cut sono R1, a cui partecipa O1 → `(True, "O2", 1.0)`.

- [ ] **Step 2: Verificare che falliscano**

Run: `uv run pytest tests/test_movers.py -v`
Expected: FAIL, `AttributeError: module 'p1pipe.events' has no attribute 'movers'`.

- [ ] **Step 3: Implementare `movers` in `src/p1pipe/events.py`**

Import di `represented_org` dentro la funzione (come `_checked` in `evaluation.py`), per non creare un import circolare. Join per `_row` come `count_history`.

- [ ] **Step 4: Verificare che passino, con tutta la suite**

Run: `uv run pytest -q`
Expected: tutti i test passano.

---

### Task 2: `01_dati.ipynb`, sezione 2.6 "Chi cambia fondo (mover)"

**Files:**
- Modify: `notebooks/01_dati.ipynb`: dividere la cella markdown che oggi contiene la lettura di 2.5 e il titolo "## 3. Candidati" (indice 62): la lettura resta, "## 3. Candidati" con il suo testo diventa una cella a parte, e tra le due vanno le celle nuove.

**Interfaces:**
- Consumes: `E.movers(events, tables, pipeline)` (Task 1); `E.with_investor_type`, `E.history_band`.

- [ ] **Step 1: Cella markdown "### 2.6 Chi cambia fondo (mover)"**

Cosa fa e perché: definizione della spec (tre punti), perché è una funzione a parte (il gate non deve vederla), cosa serve (sezione 7.5 di `02_esperimenti`), cosa sono `prev_org_id` e `prev_shared`, e il rischio "stesso gestore con due `InvestorID`". REMINDER: soglia di `prev_shared` per i fondi gemelli da decidere guardando la distribuzione.

- [ ] **Step 2: Cella di codice**

`mover = E.movers(events, tables, pipeline)`; tabella per finestra e split: eventi con un fondo, mover, quota, persone; mover per tipo di investitore (`with_investor_type`) e per fascia di storia (`history_band`).

- [ ] **Step 3: Cella di controllo**

Cinque esempi di mover (persona, fondo nuovo, `prev_org_id`, categoria dei due da `orgs`, `prev_shared`); distribuzione di `prev_shared` (quantili e quota ≥ 0,5); `assert` che nessun mover sia angel e che `is_mover` non abbia null; `print("ok: ...")`.

- [ ] **Step 4: Cella "**Lettura.**" vuota da completare**

Testo: "**Lettura.** (da scrivere dopo l'esecuzione)".

- [ ] **Step 5: Controllare che il notebook sia JSON valido e che le celle nuove girino**

Run: `uv run python -c "import nbformat; nbformat.validate(nbformat.read('notebooks/01_dati.ipynb', 4))"` → nessun errore. Poi uno script in scratchpad che esegue le stesse righe delle celle nuove dopo `load_tables` e `build_events`: i conteggi W1 sono quelli della spec (307 train, 113 val, 195 test).

---

### Task 3: `02_esperimenti.ipynb`, sezione 7.5 e sezione 9

**Files:**
- Modify: `notebooks/02_esperimenti.ipynb`: celle nuove dopo la lettura di 7.4 (indice 30) e prima di "## 8."; una cella in più nella sezione 9, dopo quella di `ESEGUI_TEST` (indice 37).

**Interfaces:**
- Consumes: `E.movers` (Task 1); `V.evaluate`, `V.compare`, `V.metrics`; `val_pos`, `data`, `events`, `tables`, `NaiveBayes` già definiti nel notebook; `test_pos` nella sezione 9.

- [ ] **Step 1: Cella markdown "### 7.5 Test sui mover"**

Perché (i pesi di un gate vanno validati; nei mover persona e fondo sono separati di netto), la domanda (sui mover la persona batte ancora il fondo?), su quali eventi (W1 train + val non angel con un fondo: NB non si addestra, quindi il train si può usare; W2 train e val no, contengono il periodo di W1 test), cosa si confronta (`V.compare` NB persona − NB fondo su mover e su stayer, in totale e per fascia di storia). Nota sui costi: NB sul train W1 richiede circa 2,5 volte il tempo della validazione.

- [ ] **Step 2: Cella di codice: posizioni**

`mover = E.movers(events, tables, pipeline)`; eventi W1 train con un fondo → `data[("W1", "train")].subset(...)`; `V.evaluate(NaiveBayes(("person",)), ...)` e `V.evaluate(NaiveBayes(("org",)), ...)` sul train, concatenate con `val_pos[("W1", "NB person")]` e `val_pos[("W1", "NB org")]` filtrate agli stessi eventi con un fondo.

- [ ] **Step 3: Cella di codice: confronti**

Una funzione del notebook `confronto_mover(pos_persona, pos_fondo, mover, eventi)` → per gruppo (mover, stayer) e per fascia (totale e `history_band`): eventi, MRR e HR@10 delle due fonti (`V.metrics`), differenza con IC 95% (`V.compare` sulle posizioni filtrate). Gruppi con meno di 30 eventi: righe mostrate ma marcate (colonna `pochi`).

- [ ] **Step 4: Cella "**Lettura.**" vuota da completare**

- [ ] **Step 5: Sezione 9**

Una cella di codice dopo quella di `ESEGUI_TEST`: `if ESEGUI_TEST:` `confronto_mover` sulle posizioni di test di W1 e W2 (`test_pos[(f, "NB person")]`, `test_pos[(f, "NB org")]`), unite; altrimenti `print("test non eseguito (ESEGUI_TEST = False)")`. Aggiornare il markdown della sezione 9 con una riga sul test dei mover.

- [ ] **Step 6: Controllare il notebook e la funzione su un trimestre**

Run: `nbformat.validate` come in Task 2. Poi uno script in scratchpad: `confronto_mover` sulle posizioni di NB persona e fondo del solo primo trimestre di W1 val (`next(data[("W1","val")].batches())`) dà una tabella con le colonne attese e nessun errore.

---

### Task 4: chiusura

- [ ] **Step 1:** `uv run pytest -q` → tutto verde.
- [ ] **Step 2:** aggiornare la memoria `open-point-weights-by-experience` con il rimando al test sui mover (parte sui pesi del gate rimandata al MoE).
- [ ] **Step 3:** riepilogo a Giulio: celle nuove da eseguire (01 sezione 2.6; 02 sezioni 7.5 e 9) e letture da scrivere; proporre il commit.
