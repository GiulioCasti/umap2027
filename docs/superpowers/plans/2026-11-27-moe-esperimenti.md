# MoE (ex v2) ed esperimenti per il server — piano

> **For agentic workers:** REQUIRED SUB-SKILL: superpowers:executing-plans. Steps use checkbox (`- [ ]`) syntax.

**Goal:** sostituire `MixtureV1` con `MoE` (esperti con un peso ≥ 0 per colonna di corrispondenza, partenza dal v1, stima congiunta) e preparare uno script che lancia sul server validazione, ablazioni e test di tutti i modelli.

**Spec:** `docs/superpowers/specs/2026-11-27-moe-v2-design.md`

## Global Constraints
- θ ≥ 0; partenza: θ = β_s sulle colonne senza decay, 0 sulle altre; penalità `l2_theta`·‖θ − θ0‖²; gate e maschere come nel v1.
- Tutti i modelli: 500 candidati per evento (campionatore comune), impostazioni scelte sull'MRR di validazione di W1.
- Niente tabelle intermedie su disco; in `results/` solo `save_run` e i `summary_<fase>.csv`.
- Codice in inglese, notebook in italiano. Niente commit senza richiesta.

## Review Focus
- Una fonte senza colonne con decay (mercato): θ di 5 elementi, nessun errore. Test in Task 1 (`test_moe_attribute_weights`).
- Ablazioni senza la persona o senza il mercato: nessun NaN. Test in Task 1 (`test_moe_event_without_available_source`, esistente).
- `l2_theta` molto grande: il MoE resta il v1. Test in Task 1 (`test_moe_large_penalty_stays_at_start`).
- Lo script su dati sintetici con griglie di un valore: tutte le fasi girano e scrivono i file attesi. Test in Task 2 (`test_experiments_smoke`).
- Fase `test` mai eseguita senza `--test`. Test in Task 2.

### Task 1: `MoE` al posto di `MixtureV1`
**Files:** `src/p1pipe/models/moe.py`, `tests/test_moe.py`.
**Interfaces:** `class MoE(l2=1.0, l2_theta=1.0, betas=np.geomspace(0.01, 10, 31), name="MoE")`: `fit`, `score`, `source_weights`, `responsibilities` (come prima), `attribute_weights() -> pl.DataFrame` (`source`, `column`, `theta`); dopo `fit`: `loglik_start`, `loglik` (log-verosimiglianza di training al punto di partenza e alla fine), `columns: dict[str, list[str]]`. `fit_betas` resta.
- [ ] Test (RED): quelli di oggi con `MoE` al posto di `MixtureV1`, più `test_moe_theta_nonnegative`, `test_moe_large_penalty_stays_at_start`, `test_moe_improves_on_start` (`loglik >= loglik_start`), `test_moe_gradient` (`scipy.optimize.check_grad` sull'obiettivo, errore relativo < 1e-4), `test_moe_attribute_weights`.
- [ ] Implementare; `uv run pytest -q` verde.

### Task 2: esperimenti per il server
**Files:** `src/p1pipe/experiments.py`, `scripts/run_experiments.py`, `tests/test_experiments.py`.
**Interfaces:** `run_validation(data, pipeline, grids) -> (summary: pl.DataFrame, best: dict)`, `run_ablations(data, pipeline, best) -> pl.DataFrame`, `run_test(data, tables, pipeline, best) -> pl.DataFrame`; ogni run salvato con `V.save_run` (nomi `val_<finestra>_<modello>`, `abl_…`, `test_…`); `DEFAULT_GRIDS`. Script: `uv run python scripts/run_experiments.py --stage val|ablations|all [--test] [--windows W1 W2] [--out results]`; `best` scritto e riletto da `results/best.yaml` tra una fase e l'altra.
- [ ] Test (RED): `test_experiments_smoke` (dati sintetici, griglie di un valore, `out` in una cartella temporanea: `summary_val.csv`, `best.yaml`, `summary_ablations.csv`; nessun `summary_test.csv` senza test), `test_experiments_test_stage` (con il test: `summary_test.csv` con le righe "500 candidati" e "tutti i candidati").
- [ ] Implementare; verde.

### Task 3: notebook, documentazione
- [ ] `03_modelli`: sezione 3 da MoE v1 a MoE (`l2_theta` invece di `l2`, tabella `attribute_weights`, uscite della sezione cancellate); riepilogo e §4 con "MoE". Verifica con lo script ridotto di prima (un trimestre per split).
- [ ] `CLAUDE.md` (modelli, script, come lanciare sul server), memoria `model-direction`.
- [ ] Revisione finale.
