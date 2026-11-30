# MoE (ex v2) — disegno

27 novembre 2026

> **Deciso con Giulio (27/11):** il v2 sostituisce il v1 e si chiama semplicemente **MoE** (classe `MoE`, `name="MoE"`); il v1 esce dal codice e dal notebook (resta nella storia di git e come punto di partenza interno della stima). Gli esperimenti di tutti i modelli si lanciano da uno script per il server (sezione "Esperimenti per il server").

## Perché
Sulla validazione il MoE v1 batte NB persona (MRR +0,015 in W1) ma resta lontano da LightGBM (0,112 contro 0,169 in W1, 0,112 contro 0,192 in W2). LightGBM pesa i singoli attributi e usa molto le colonne del mercato (20% del guadagno), mentre gli esperti del v1 sommano i 5 log-profili con lo stesso peso. Il v2 lascia a ogni esperto **un peso per attributo** (e per decay), dentro la stessa mistura: i pesi del gate restano la lettura di P1, e se il distacco da LightGBM si riduce diventano più credibili.

## Il modello
Per un evento con caratteristiche x e un candidato c:

P(c) = Σ_s w_s(x) · P_s(c),  P_s(c) = softmax sui candidati dell'evento di Σ_j θ_{s,j} · f_{s,j}(c)

- f_{s,j}: le colonne di corrispondenza della fonte s (passo 6): per persona, fondo e rete i 5 attributi × i decay di `features.match` (0 e 0,5: 10 colonne); per il mercato le sue 5 colonne.
- θ_{s,j} ≥ 0: il peso dell'attributo j nell'esperto s. Sostituisce la temperatura del v1 (con tutti i θ della fonte uguali a β_s e decay 0 si torna al v1).
- **θ non negativi** (vincolo): un esperto resta "scegli ciò che somiglia alla storia di questa fonte". Con θ negativi un esperto potrebbe preferire ciò che *non* somiglia alla sua fonte e assorbire segnale d'altro tipo, e il suo peso nel gate non si leggerebbe più come "quanto conta questa fonte".
- Gate, maschera delle fonti a storia vuota, input del gate: come nel v1.

## Stima
- **Inizio dal v1**: si stima prima il v1 (temperature e gate); θ parte da β_s sulle colonne senza decay e da 0 su quelle con decay. Il v2 parte quindi dalla soluzione del v1, e la verosimiglianza di training non può essere più bassa.
- **Poi tutto insieme**: si massimizza la verosimiglianza della mistura rispetto a θ e al gate, meno `l2` · ‖W‖² (gate, come v1) e `l2_theta` · ‖θ − θ_0‖² (verso la soluzione del v1), con L-BFGS-B (vincolo θ ≥ 0). Gradienti analitici: per il gate `w − r` come nel v1; per θ_s, Σ_e r_es · (f_s(scelto) − E_{P_s}[f_s]).
- **Dati in memoria**: le colonne di corrispondenza dei 500 candidati di ogni evento del training (`train_sampler`), calcolate una volta, in float32: circa 7 milioni di righe × 35 colonne ≈ 1 GB, come LightGBM. Ogni passo di L-BFGS è un prodotto matrice-vettore e qualche somma per evento (nessun ricalcolo delle feature).
- Iperparametri sulla validazione: `l2_theta` (0,1 / 1 / 10), `l2` del gate fisso a quello del v1.

## Interfaccia e uscite
`models/moe.py`, classe `MoE` (al posto di `MixtureV1`) con `fit`, `score`, `source_weights`, `responsibilities` (stesse colonne del v1), più `attribute_weights() -> pl.DataFrame` (fonte, attributo, decay, θ). Il gate, la maschera e la stima delle temperature iniziali (`fit_betas`) restano funzioni del modulo.

## Notebook
In `03_modelli` la sezione 3 diventa "MoE": griglia di `l2_theta` su W1, W2 con il migliore, confronti appaiati con casuale, NB persona, NB tutte e LightGBM; la tabella dei θ; pesi del gate per tipo di investitore e fascia; mover e stayer. Riepilogo e test (§4) con il MoE. Le uscite della sezione 3 si cancellano (erano del v1); le altre restano.

## Esperimenti per il server
`src/p1pipe/experiments.py` (le funzioni) e `scripts/run_experiments.py` (la riga di comando), senza notebook:
- `val`: su W1 e W2, validazione di casuale, NB per fonte e NB tutte, griglia di LightGBM (alberi 50/100/200/500/1000 × foglie 15/31/63), griglia del MoE (`l2_theta` 0,1/1/10). Le impostazioni migliori si scelgono sull'MRR di validazione di W1 (come nel notebook).
- `ablations`: LightGBM e MoE migliori senza una fonte alla volta (`active_sources`), sulla validazione.
- `test`: solo con `--test`, a configurazione chiusa: `V.run` dei modelli scelti su W1 e W2, più il controllo con tutti i candidati.
- Uscite in `results/`: per ogni run `positions.parquet` + `config.yaml` (`save_run`, con il nome del modello e le impostazioni), e una tabella `results/summary_<fase>.csv` con le metriche. Niente tabelle intermedie: i dati si ricostruiscono dai CSV a ogni lancio.

## Test
Su `make_random_tables`: `V.validate` dà una posizione per evento; i θ sono ≥ 0; con `l2_theta` molto grande θ resta al punto di partenza (il v1) e il punteggio coincide con quello del v1; il v2 ha verosimiglianza di training ≥ v1; il gradiente di θ coincide con le differenze finite; maschere e somme dei pesi come nel v1; `score` non usa la risposta.

## Scelte mie, da controllare
- θ ≥ 0 (lettura degli esperti) invece di θ liberi.
- Inizio dal v1 e penalità verso il v1, invece di partire da zero.
- Colonne con decay 0 e 0,5 per persona, fondo e rete (10 θ), 5 per il mercato: gli esperti hanno quasi la stessa capacità; il mercato non ha storia, quindi niente decay.
- Stima congiunta con L-BFGS invece di un EM a passi alterni.
