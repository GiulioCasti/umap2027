# Disegno della pipeline

Che cosa fa la pipeline, con quali regole e perché. Descrive il codice com'è: chi cambia una
regola aggiorna questo file. Dettagli: le feature in [features.md](features.md), il MoE in
[moe.md](moe.md), i mover in [test_mover.md](test_mover.md), le tabelle PitchBook in
[dati.md](dati.md).

## Domanda e compito

**Domanda.** Quanto è autonoma dal fondo e dalla rete di co-investitori la persona che investe
(partner VC o angel)?

**Compito.** Per ogni nuovo investimento persona → azienda, i candidati sono i round VC dello
stesso trimestre. Un modello li ordina usando le storie di quattro fonti: **persona**, **fondo**,
**rete** di co-investitori, **mercato**. La risposta sono i pesi che il modello migliore dà a
ciascuna fonte (il gate del MoE), letti per tipo d'investitore e per esperienza, e controllati
sui **mover**, le persone che investono per un fondo nuovo.

## Principi

1. **Agnostica rispetto al dataset.** Solo l'adattatore (`adapters/<dataset>/`) legge le tabelle
   grezze; tutto il resto lavora sullo schema comune. Un dataset nuovo = un adattatore nuovo con
   `load(pipeline)`.
2. **Agnostica rispetto al modello.** La pipeline produce eventi, candidati, storie e
   caratteristiche della persona. Un modello è un file con `name`, `fit`, `score` (e, per il
   gate, `source_weights`). Le feature che servono solo ad alcuni modelli (le colonne di
   corrispondenza) si calcolano a parte, quando un modello le chiede.
3. **Il tempo prima di tutto.** Tutto ciò che un modello vede ha data < `cut`; i controlli di
   `checks.py` girano a ogni run e si fermano con un errore.
4. **Codice nel pacchetto, spiegazione nei notebook.** Ogni passaggio è una funzione del
   pacchetto `pipeline`; i notebook la chiamano, spiegano la regola e controllano il risultato.
   `scripts/run.py` chiama le stesse funzioni senza la narrazione.
5. **Configurazione esplicita.** Tagli, finestre, filtri, campionatori, feature, modelli, griglie
   e seed stanno in `config/pipeline.yaml`; le regole di dominio in `config/rules.yaml`. Ogni run
   salva la configurazione che l'ha prodotto.
6. **Su disco solo due cose:** le tabelle comuni (`data/processed/<chiave>/`, con una chiave che
   cambia con la configurazione e il codice che le costruiscono) e i risultati (`results/`).
   Candidati, storie e colonne di corrispondenza si ricostruiscono.
7. **Un dato mancante resta mancante.** Niente zeri al posto di importi ignoti, niente
   imputazioni.

## Architettura

```
 PitchBook ──► 1 Adattatore ──► SCHEMA COMUNE ──► 2 Eventi ──► 3 Candidati ──► 4 Storie ──► 5 Persona ──► [6 Feature]
                                                                                                              │
                                    7 Valutazione ◄── INTERFACCIA DEI MODELLI (fit · score) ◄─────────────────┘
                          8 Controlli di leakage: a ogni run, nessuna informazione con data ≥ cut
```

I numeri sono i passaggi, e le sezioni di `notebooks/01_dati.ipynb`.

## Schema comune

Il contratto tra adattatori e resto della pipeline (`schema.SCHEMA`, controllato da
`schema.validate`: tipi, chiavi, riferimenti, regole come "importo mai zero").

| Tabella | Una riga è |
|---|---|
| `rounds` | un round VC completato e datato: `stage` (Angel, Seed, Early, Later), `amount` (vuoto se non dichiarato), `date_quality` (declared, jan1, repaired) |
| `companies` | un'azienda con almeno un round: settore, gruppo e codice, verticali, paese, anno di fondazione |
| `people` | una persona che investe, con i suoi round da angel e per un'organizzazione |
| `orgs` | un investitore: tipo e categoria PitchBook, anno di fondazione |
| `person_rounds` | una persona in un round: l'entità che rappresenta, il fondo (vuoto per gli angel), `is_angel`, `is_lead` |
| `org_rounds` | un investitore in un round, con i fondi usati e `is_lead` |
| `affiliations` | una persona in un'organizzazione da un anno, con il ruolo dichiarato |
| `org_years` | la dimensione di un investitore alla fine di un anno, ricostruita dai deal datati |
| `startups` | la startup di un round com'era l'anno prima: percorso di finanziamento e team |

Prodotte dalla pipeline, uguali per ogni dataset: `events` (una scelta da prevedere),
`person_features` (le caratteristiche della persona al taglio). Candidati e storie non sono
tabelle: si calcolano un trimestre o un blocco di eventi alla volta.

## I passaggi

### 1. Adattatore (`adapters/pitchbook/`)

- Round VC = `DealType` in `pitchbook.round_types` con `DealStatus = Completed`; importo ignoto
  vuoto, mai zero.
- Date dei round: si ripara solo per interpolazione tra round datati (`dates.repair_steps: [4]`).
  Il passo 3 (primo round all'anno di fondazione) solo con `year_rule: lenient`; i passi 1–2
  mai, perché prendono la data di un esito.
- Persone: solo chi rappresenta un investitore di `Investor`, o un angel; una sola
  rappresentanza per persona e round.
- **Angel** = l'entità rappresentata ha `PrimaryInvestorType` in `pitchbook.angel_types`
  (`Angel (individual)`). Un membro di un `Angel Group` con `angel_group: network` investe da
  angel e il gruppo è un suo co-investitore nella rete (con `org`, il gruppo è il suo fondo).
- Ruoli e affiliazioni dalle posizioni datate (`PersonPositionRelation`) e dai fondi (anno =
  il più tardo tra vintage e arrivo nella società di gestione). `IsCurrent` non si legge mai.
- Dimensione degli investitori ricostruita anno per anno dai deal datati
  (`investor_participations(timed=True)`), mai le misure dichiarate di `Investor`.
- Startup: percorso e team all'anno prima del round (`startups.py`, regole in
  [features.md](features.md), sezione B.1).

### 2. Eventi e split (`events.py`)

- Evento = nuovo investimento persona → azienda: né la persona né l'entità che rappresenta
  avevano investito prima nell'azienda (il follow-on del fondo si legge da `org_rounds`).
- **`cut`** = 1° giorno del trimestre della scelta, in ogni split. Non si taglia alla data della
  scelta: rivelerebbe il giorno del round scelto e metterebbe nelle storie i candidati del
  trimestre già avvenuti, mentre il round scelto non ci sarebbe mai.
- Finestre: W1 = 2022–23 (T = 2022), W2 = 2024–ago 2025 (T = 2024). Test = la finestra;
  validazione = l'anno T−1; training = i 5 anni prima (`events.past_years: 6`). Dopo la scelta
  delle impostazioni, `evaluation.run` riaddestra su training + validazione.
- `min_history: 1`: il primo investimento di una persona nei dati non è un evento (non c'è una
  storia della persona da cui misurare l'autonomia).
- `exclude_jan1_rounds`: i round datati al 1° gennaio o riparati non sono né eventi né
  candidati, perché il loro trimestre non è noto; restano nelle storie.
- `events.movers` marca chi investe per un fondo con cui non ha mai investito: solo per
  l'analisi, mai una colonna vista dai modelli ([test_mover.md](test_mover.md)).

### 3. Candidati (`candidates.py`)

- Tutti i round VC del trimestre della scelta, tranne gli altri round della stessa persona nel
  trimestre, quelli delle aziende già nel suo portafoglio o in quello dell'entità che rappresenta
  nel round scelto (prima del `cut`: come negli eventi, dove un investimento lì è un follow-on e
  mai un evento; se restassero, "il fondo ha già investito" separerebbe i negativi dal round
  scelto per costruzione), e gli altri round dell'azienda scelta
  nello stesso trimestre: sono doppioni, altre chiusure della stessa raccolta o il round
  successivo a poche settimane, mai alternative indipendenti (0,5% delle aziende-trimestre). Hanno
  tutti data ≥ `cut`, quindi nessuno è in una storia.
- **Dentro il mandato** (`eval_sampler.within_mandate`, come variante): i negativi solo tra i round
  con lo stesso stadio e paese del round scelto (`candidates.mandate`), per misurare quanto un
  modello distingue round simili oltre a scartare quelli fuori stadio e paese.
- **500 candidati per evento per tutti i modelli**: il round scelto + 499 negativi uniformi,
  estratti per evento con `seeds.candidates` (stesso campione per ogni modello e in ogni
  gruppo di eventi). L'addestramento usa lo stesso campione (`train_sampler`).
  `eval_sampler.n_negatives: null` = tutti i candidati, solo come controllo finale sul test.

### 4. Storie (`histories.py`)

| Fonte | Storia (data < `cut`) |
|---|---|
| persona | i suoi round nei `history_years` (3) anni prima |
| fondo | i round dell'organizzazione rappresentata nell'evento, negli stessi anni, senza quelli della persona |
| rete | i round dei co-investitori abituali (almeno 2 round in comune nei 3 anni prima), senza quelli della persona; mai l'investitore per cui la persona agisce |
| mercato | tutti i round dei 12 mesi prima |

La rete è a livello di investitori, non di persone: PitchBook conosce il referente di un
investitore solo per circa il 38% delle partecipazioni. Senza il limite di 3 anni la storia del
fondo arriverebbe a 7,5 anni in mediana e la rete a 16,5.

### 5. Caratteristiche della persona (`person_features.py`)

Al taglio: tipo d'investitore, round passati, anni dall'ultimo round, dimensione del fondo
all'anno `cut.year − 1`, fascia di ruolo nel fondo (`person_features.role_groups`). Un valore
mancante resta mancante. Distribuzioni e trattamento nei modelli: [features.md](features.md).

### 6. Colonne di corrispondenza (`features/`)

Per ogni candidato e fonte, il log della quota smussata del valore del candidato nella storia
della fonte, per sette attributi (cinque del round, due della startup). Paesi e quintili usano
solo i round prima del 1° gennaio dell'anno del taglio. Formula, kernel, distribuzioni:
[features.md](features.md).

### 7. Modelli e valutazione (`models/`, `evaluation.py`, `experiments.py`)

- **Interfaccia.** Un modello riceve `ChoiceData` (eventi, tabelle, storie, caratteristiche);
  `score` riceve solo `for_scoring()`, senza il round scelto né le etichette, e non riceve la
  data della scelta. Le tabelle restano intere per i modelli a grafo, che devono rispettare
  `date < cut` da sé.
- **Modelli.** Il punteggio casuale (riferimento), LightGBM LambdaRank (il tetto
  tabellare), MoE (il modello da cui si legge la risposta, [moe.md](moe.md)), `SplitByAngel`
  (una copia del modello per gli angel e una per gli altri: controllo di robustezza), `NeuralMoE`
  (il MoE con un esperto transformer sulla storia di ogni fonte, attenzione alternata sulla riga e
  sulla colonna e lettura del candidato colonna per colonna, solo attributi e niente identificativi
  degli investitori, mercato lineare e gate del MoE: [neural_moe.md](neural_moe.md)),
  `Attention`
  (`models/attention.py`: un transformer su tutti i round passati di persona, fondo e rete. I token
  (`models/tokens.py`, comuni con `NeuralMoE`) sono celle, valore più identità della colonna, come nei modelli tabellari e relazionali recenti
  (Relational Transformer, TabPFN, FT-Transformer): settore, stadio, paese, percorso, lead; importo,
  età dell'azienda, team, anni prima del taglio con il *piecewise linear encoding*; un fondo
  co-investitore per cella, prima i lead e poi i più attivi. Attenzione prima dentro il round, poi tra i round con l'etichetta della
  fonte e la riga della persona. Il candidato è una riga con le stesse celle e i fondi dei round
  precedenti dell'azienda, mai quelli del round candidato; il mercato resta un riassunto. Storia
  senza limite d'anni con `history_years: null`, ma gli eventi restano quelli di
  `histories.history_years`; l'epoca si sceglie sugli ultimi trimestri dell'addestramento, mai sulla
  validazione; usa la GPU se c'è). Parametri,
  griglie e seed: sezioni `models` e `seeds` della configurazione. Ogni run va anche su Weights &
  Biases (`tracking.py`), raggruppata per variante; `results/` resta il riferimento.
- **Metriche.** Posizione del round scelto = 1 + candidati con punteggio più alto + metà dei
  pari (`evaluation.METRICS`): HR@k per k = 1, 5, 10, 20, 50, 100; NDCG@10 = 1/log₂(1 + posizione)
  se il round scelto è tra i primi 10; MRR = media di 1/posizione; AUC = quota degli altri
  candidati messi sotto il round scelto (0,5 per il caso: guarda tutta la classifica). Errore
  standard dal bootstrap a cluster per persona; confronti appaiati con intervallo al 95%. Le
  stesse metriche per gruppo di eventi (tipo d'investitore, fascia di storia, angel o no:
  `groups`, `metrics_by_group`, `compare_by_group`) dividono le stesse posizioni, senza modelli
  nuovi.
- **Validazione e test.** Ogni scelta si fa sulla validazione (`evaluation.validate`); il test
  (`evaluation.run`) solo a configurazione chiusa. Gli iperparametri si cercano solo sulla
  validazione di W1 (`scripts/run.py search`, sweep W&B) e il punto migliore va in
  `models.<famiglia>.params`; gli esperimenti (`scripts/run.py experiments`, sweep W&B) usano
  quelle impostazioni su tutte le finestre, con `sweeps.experiments.ablations` anche le ablazioni (`active_sources`: senza una fonte
  alla volta).

### 8. Controlli di leakage (`checks.py`)

A ogni run: nessun round delle storie con data ≥ `cut`; il round scelto mai in una storia;
nessun candidato prima del `cut`; caratteristiche della persona e riferimenti delle feature
senza informazione dal taglio in poi; nessuna colonna di esito o etichetta tra quelle che un
modello vede quando dà i punteggi. Si riporta, senza errore, quante aziende scelte erano già
nel portafoglio del fondo. Un controllo nuovo va in `checks.py` con il suo test.

## Regole temporali

**Si usano:** misure annuali lette all'anno `cut.year − 1`; anni dei ruoli solo dichiarati
(`year_rule: strict`); dimensione degli investitori ricostruita dai deal datati; affiliazione a
un fondo = il più tardo tra vintage e arrivo; la startup all'anno prima del round.

**Non si usano mai:** `IsCurrent`, `BusinessStatus`, `TotalRaised`, `LastFinancing*`,
`NewInvestors`, `FollowOnInvestors`, i contatori di `Person`, il testo delle aziende
(`Description`, `Keywords`: fotografia del 2024–25), qualunque campo di esito o fotografia;
quantili e normalizzazioni calcolati su dati dal taglio in poi. L'elenco di ogni colonna letta
o scartata, con il motivo, è in `adapters/pitchbook/columns.py`.

**Unica fotografia rimasta:** `investor_type`, il tipo di oggi dell'investitore
(`PrimaryInvestorType`), che cambia raramente.

## Scelte di dominio aperte

Stanno in configurazione e hanno un REMINDER nei notebook:

- `pitchbook.angel_group` (network | org): come trattare i membri dei gruppi di angel.
- `histories.org_includes_person` (oggi false): se la storia del fondo contiene anche i round
  della persona.
- `person_features.role_groups`: come si raggruppano i livelli delle posizioni.

## Codice copiato

`common/` e `adapters/pitchbook/{deals,people,team}.py` vengono da
`tail-unica/the-future-is-not-a-feature` (`src/panel/`), con un commento in testa che dice
l'origine e gli adattamenti; `config/rules.yaml` tiene i blocchi di dominio che usano.
