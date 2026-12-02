# MoE

Il modello da cui si legge la risposta: un esperto per fonte e un gate che dà a ogni evento il
peso di ciascuna fonte. Codice: `src/pipeline/models/moe.py`, classe `MoE`.

## Perché un peso per attributo

Sommare i log-profili di tutti gli attributi di una fonte con lo stesso peso tratta gli
attributi come ugualmente informativi. LightGBM, che pesa i singoli attributi, va molto più in
alto. Il MoE lascia a ogni esperto **un peso per attributo** (e per decadimento), dentro una
mistura: i pesi del gate restano la lettura della domanda, e più il distacco da LightGBM si
riduce, più sono credibili.

## Il modello

Per un evento con caratteristiche x e un candidato c:

P(c) = Σ_s w_s(x) · P_s(c),  P_s(c) = softmax sui candidati dell'evento di Σ_j θ_{s,j} · f_{s,j}(c)

- **Esperti.** f_{s,j} sono le colonne di corrispondenza della fonte s
  ([features.md](features.md)): per persona, fondo e rete gli attributi di
  `features.match.attributes` per ogni decadimento (oggi 7 × 2 = 14 colonne), per il mercato una
  colonna per attributo. Tutti si normalizzano sugli **stessi** 500 candidati: la mistura è un
  modello di scelta su quell'insieme.
- **θ ≥ 0.** Un esperto resta "scegli ciò che somiglia alla storia di questa fonte". Con pesi
  negativi potrebbe premiare ciò che *non* le somiglia e assorbire segnale d'altro tipo, e il suo
  peso nel gate non si leggerebbe più come "quanto conta questa fonte".
- **Gate.** w(x) = softmax(W x + b) sulle fonti attive. x: log(1 + x) delle tre dimensioni delle
  storie, anni dall'ultimo round, log(1 + dimensione del fondo) con un indicatore di mancante,
  tipo d'investitore e fascia di ruolo in one-hot; le colonne numeriche standardizzate
  sull'addestramento.
- **Maschera.** Una fonte con la storia vuota ha peso 0: il suo esperto darebbe lo stesso
  punteggio a tutti i candidati, e il suo peso non sarebbe identificato.

## Stima

- **Partenza.** Ogni esperto è la somma delle colonne della sua fonte senza decadimento, a una
  temperatura β_s, la migliore su una griglia per spiegare le scelte di training con
  quell'esperto da solo (`fit_betas`): θ parte da β_s sulle colonne senza decadimento e da 0
  sulle altre; il gate parte dal suo ottimo per quegli esperti.
- **Poi tutto insieme.** Si massimizza la verosimiglianza della mistura in θ e nel gate, meno
  `l2` · ‖W‖² e `l2_theta` · ‖θ − θ_0‖², con L-BFGS-B (vincolo θ ≥ 0) e gradienti analitici:
  per il gate w − r (r le responsabilità a posteriori), per θ_s
  Σ_e r_es · (f_s(scelto) − E_{P_s}[f_s]). La verosimiglianza di training non scende sotto
  quella di partenza.
- **Memoria.** Le colonne dei 500 candidati di ogni evento di training si calcolano una volta e
  restano in float32 (circa 7 milioni di righe per W1); ogni passo è un prodotto matrice-vettore.
- **Quanto sono stabili i θ.** Vicino all'ottimo la verosimiglianza è molto piatta: differenze di
  calcolo dell'ordine di 1e-12 (per esempio l'ordine delle somme) spostano il punto in cui L-BFGS
  si ferma. Su W1 i θ cambiano fino a 0,01 (su valori fino a 1,5), il gate fino a 0,06, 232 eventi
  su 5.560 di qualche posizione, e l'MRR resta uguale alla quinta cifra. Il codice è
  deterministico (stessa esecuzione, stessi numeri), ma i θ vanno letti con almeno questa
  incertezza: differenze più piccole di qualche centesimo non dicono niente.
- **Impostazioni.** `models.MoE` in configurazione: `l2` fisso, `l2_theta` scelto sulla
  validazione tra 0,1, 1 e 10 (l'MRR cambia di meno di un errore standard).

## Uscite

`fit`, `score`, `source_weights` (i pesi a priori w_s(x): quanto una persona con queste
caratteristiche segue ciascuna fonte), `responsibilities` (le responsabilità a posteriori: quale
fonte spiega *questa* scelta; usano il round scelto, quindi solo per l'analisi),
`attribute_weights` (i θ). `SplitByAngel` (`models/split.py`) addestra una copia per gli angel e
una per gli altri, come controllo di robustezza dei pesi.

## Test

`tests/test_moe.py`, su `make_random_tables`: una posizione per evento; θ ≥ 0; con `l2_theta`
molto grande θ resta al punto di partenza; verosimiglianza di training ≥ quella di partenza; il
gradiente di θ coincide con le differenze finite; maschere e somme dei pesi; `score` non usa la
risposta.

## Scelte aperte

- θ ≥ 0 invece di θ liberi (per la lettura degli esperti).
- Partenza dalle somme delle colonne (tutti i θ di una fonte uguali) e penalità verso di loro,
  invece di partire da zero.
- Il mercato senza decadimento (non ha una storia della persona da far invecchiare).
- Stima congiunta con L-BFGS invece di un EM a passi alterni.
