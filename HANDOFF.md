# Handoff — pipeline dei dati per P1 (UMAP 2027)

24 novembre 2026 · Giulio

> Questo file è l'export del documento di handoff. Stato al 24/11: i moduli della sezione "Moduli da riusare" sono già copiati e adattati (import, rules.yaml, config.py, read_deals senza registry, passi della riparazione come parametro); restano da fare la funzione di affiliazione al fondo e la variante strict della cascata. Va letto da Claude Code prima di creare la pipeline in `UMAP2027/progetto/`. Se il CLAUDE.md di `UMAP2027/` contraddice questo file, per la cartella `progetto/` vale questo file.

## Cosa costruire

Una pipeline che trasforma i dati grezzi in eventi di scelta pronti per qualunque modello: per ogni evento, la persona che sceglie, i round candidati del trimestre e le storie di ciascuna fonte (persona, fondo, rete, mercato) tagliate al momento della scelta. La pipeline è modulare e agnostica rispetto al modello e al dataset, e ogni passaggio è descritto in un notebook Jupyter.

**A cosa serve.** Il paper UMAP 2027 misura quanto la persona che investe (partner VC o angel) è autonoma dal fondo e dalla rete di co-investitori (domanda P1). I modelli previsti sono un mixture of experts con un gate per fonte e LightGBM LambdaRank; altri, come ContextGNN, potranno aggiungersi dopo. La pipeline deve servirli tutti senza modifiche.

**Dataset.** PitchBook (estrazione in `data/pitchbook/`, 134.355 aziende europee) è l'unico dataset da implementare ora. Un secondo dataset (per esempio Crunchbase 2013) è un'opzione futura: deve bastare scrivere un nuovo adattatore.

**Fuori perimetro di questo lavoro**

- Implementare il MoE e LightGBM: qui si definisce solo l'interfaccia che useranno.
- Personas LLM e il vecchio pilota in `../pilot/` (resta come riferimento, non va esteso).
- Predizione degli esiti delle startup.

## Principi di progettazione

La regola guida è che un modello o un dataset nuovo si aggiunge scrivendo un solo modulo, senza toccare gli altri.

1. **Agnostica rispetto al dataset.** Solo l'adattatore conosce le tabelle grezze. Tutto il resto lavora sullo schema comune.
2. **Agnostica rispetto al modello.** La pipeline produce eventi, candidati e storie; non sa quale modello li userà. I modelli si collegano con un'interfaccia unica (`fit`, `score`, opzionale `source_weights`). Le feature specifiche di un modello, come le colonne di corrispondenza per LightGBM, si calcolano in un modulo a parte e solo se richieste.
3. **Ogni passaggio descritto in un notebook Jupyter.** Un notebook unico, una sezione per passaggio: cella markdown (cosa fa, cosa riceve, cosa produce, quali regole applica e perché), celle di codice che chiamano i componenti, cella di controllo con conteggi ed esempi. Il notebook deve potersi leggere come documentazione della pipeline anche senza eseguirlo.
4. **Codice nei moduli, spiegazione nel notebook.** Le funzioni stanno in un pacchetto Python importato dal notebook, così gli esperimenti e i modelli futuri riusano lo stesso codice. Nel notebook niente logica che non stia anche in un modulo.
5. **Niente tabelle intermedie su disco.** I dati si leggono dai CSV di `data/pitchbook/` dentro la pipeline. Su disco vanno solo i risultati dei run, con la configurazione che li ha prodotti.
6. **Il tempo prima di tutto.** Ogni informazione che arriva a un modello deve essere disponibile prima della scelta. Le regole sono nella sezione "Regole temporali e di leakage" e vanno verificate automaticamente a ogni run.
7. **Riuso per copia mirata.** Le regole temporali e di lettura vengono da `tail-unica/the-future-is-not-a-feature` (`src/panel/`). Non si importa il repo: le funzioni necessarie si copiano nel pacchetto, nei punti indicati nella sezione "Moduli da riusare", con un commento che ne indica l'origine.
8. **Configurazione esplicita.** Tagli T, finestre, filtri, campionamento dei negativi e fonti attive stanno in un file di configurazione, non sparsi nel codice. Ogni run salva la configurazione usata.
9. **Lingue.** Codice, nomi e docstring in inglese; celle markdown del notebook e documentazione in italiano.

## Architettura

La pipeline ha due contratti: lo schema comune separa il dataset da tutto il resto, l'interfaccia dei modelli separa la pipeline dai modelli.

```
 PitchBook ──────────┐
 [secondo dataset] ──┤   (opzionale)
                     ▼
              1 Adattatore del dataset
                     │
                     ▼
         ┌── SCHEMA COMUNE (contratto) ──┐
         │ rounds · companies · people · │
         │ orgs · person_rounds · ...    │
         └───────────────┬───────────────┘
                         ▼
              2 Eventi e split           ┐
                         ▼               │
              3 Candidati del trimestre  │  8 Controlli di leakage
                         ▼               │    (nessuna data ≥ t,
              4–5 Storie e caratteristiche│     a ogni run)
                 (persona, fondo, rete,  │
                  mercato, tagliate a t) │
                         ▼               │
              [6 Feature opzionali]      ┘
                         ▼
         ┌── INTERFACCIA DEI MODELLI (contratto) ──┐ ◄── Modelli di verifica (casuale, popolarità, naive-Bayes)
         │   fit · score · source_weights          │ ◄── MoE e LightGBM (dopo questo lavoro)
         └────────────────────┬────────────────────┘ ◄── [ContextGNN e altri] (opzionali)
                              ▼
                       7 Valutazione
```

Tra parentesi quadre ciò che è opzionale. I numeri sono le sezioni del notebook.

## Schema comune

Lo schema comune è il contratto tra adattatori e modelli: ogni adattatore produce queste tabelle in memoria, con questi nomi e tipi, e nient'altro dipende dal dataset. I nomi di colonna sono una proposta; quello che conta è che siano gli stessi per tutti i dataset.

**Tabelle prodotte dall'adattatore**

| Tabella | Una riga è | Colonne principali | Da PitchBook |
| --- | --- | --- | --- |
| `rounds` | un round di finanziamento VC completato e datato | `round_id`, `company_id`, `date`, `quarter`, `stage` (Angel, Seed, Early, Later), `amount` (vuoto se non dichiarato, mai zero) | `Deal`: `DealID`, `DealDate`, `DealType`, `DealSize`, `DealStatus` |
| `companies` | un'azienda | `company_id`, `sector`, `industry_group`, `industry_code`, `verticals` (lista), `country`, `region`, `year_founded`, `text` (opzionale) | `Company`, `CompanyIndustryRelation`, `CompanyVerticalRelation`; testo da `Description` e `Keywords` |
| `people` | una persona che investe | `person_id`, `is_angel` | `Person`, `PersonAffiliatedDealRelation` |
| `orgs` | un investitore istituzionale (il "fondo" del paper) | `org_id`, `org_type`, `size_proxy` | `Investor`: `InvestorID`, `PrimaryInvestorType` |
| `person_rounds` | una persona in un round | `person_id`, `round_id`, `date`, `org_id` (vuoto per gli angel), `is_lead` | `PersonAffiliatedDealRelation` (`RepresentingID`), `DealInvestorRelation.LeadPartnerID` |
| `org_rounds` | un investitore in un round | `org_id`, `round_id`, `date`, `fund_id`, `is_lead` | `DealInvestorRelation` |
| `affiliations` | una persona in un'organizzazione per un periodo | `person_id`, `org_id`, `start_year`, `end_year`, `date_quality` (dichiarata, imputata) | `PersonPositionRelation`, affiliazione dai deal e dal vintage dei fondi (regole copiate da `src/panel/people.py`) |

**Tabelle prodotte dalla pipeline**, uguali per ogni dataset:

| Tabella | Una riga è | Colonne principali |
| --- | --- | --- |
| `events` | una scelta da prevedere | `event_id`, `person_id`, `round_id` scelto, `t`, `quarter`, `org_id` rappresentato a `t`, `split` (train, val, test), `window` |
| `candidates` | un candidato di un evento | `event_id`, `round_id`, `is_chosen`, `is_hard` (stesso settore o stadio del round scelto) |
| `person_features` | le caratteristiche della persona a `t` | `event_id`, `investor_type`, `n_past_rounds`, `role`, `org_size`, `years_since_last` |

Le **storie** non sono una tabella materializzata: sono una funzione `history(source, event)` che restituisce i round della fonte (persona, fondo, rete, mercato) con data minore di `t`, così non si moltiplicano milioni di righe.

**Da verificare nel notebook (passaggio 1):** come si riconosce un angel in PitchBook (`RepresentingID` uguale alla persona, oppure tipo di investitore "Angel") e quante persone ricadono in ciascun caso.

Le tabelle PitchBook sono descritte in `DATA_OVERVIEW.md`.

## I passaggi della pipeline

Ogni passaggio è una sezione del notebook e un modulo del pacchetto. Il punto di partenza è `../Ruolo_governa_strategia/ruolo_governa_strategia.ipynb`, l'esperimento più recente: definisce già round, feature, taglio temporale, candidati e valutazione. La pipeline lo generalizza e lo rende modulare, senza cambiarne le definizioni se non dove indicato.

### 1. Adattatore del dataset

- **Fa:** legge i CSV e produce le tabelle dello schema comune.
- **Riceve:** `data/pitchbook/` (`Person.csv` pesa circa 1 GB: lettura per colonne o a blocchi).
- **Produce:** `rounds`, `companies`, `people`, `orgs`, `person_rounds`, `org_rounds`, `affiliations`.
- **Regole:** round VC = `DealType` in {Seed Round, Early Stage VC, Later Stage VC, Angel (individual)} con `DealStatus = Completed`; persone solo se rappresentano un investitore presente in `Investor` oppure sono angel (studi legali e advisor fuori); importo ignoto vuoto, mai zero; lettura e date con `read_raw`, `nullify`, `parse_date`, `to_num`, copiati in `common/`.
- **Controllo:** conteggi da confrontare con i numeri noti (51.469 persone investitrici; 7.518 con almeno 3 deal prima del 2022), distribuzione dei tipi di round, quota di date al 1° gennaio.

### 2. Eventi e split

- **Fa:** individua le scelte da prevedere.
- **Produce:** `events`.
- **Regole:** nuovo investimento persona → azienda, esclusi i follow-on (la persona o il suo fondo avevano già investito nell'azienda); finestre W1 = 2022–23 (T = 2022) e W2 = 2024–ago 2025 (T = 2024); training sugli eventi dell'anno T−1, validazione su un periodo da fissare in configurazione, test sulla finestra; soglia minima di storia configurabile; opzione per escludere i round datati al 1° gennaio.
- **Controllo:** eventi per finestra (attesi circa 25.171 in W1 e 13.205 in W2 senza soglie), per tipo di investitore e per fascia di storia.

### 3. Candidati

- **Fa:** costruisce l'insieme di scelta di ogni evento.
- **Produce:** `candidates`.
- **Regole:** tutti i round VC dello stesso trimestre, tranne gli altri round scelti dalla stessa persona nel trimestre e le aziende già nel suo portafoglio; per il training un campionatore configurabile (numero di negativi, quota di difficili, definizione di difficile), con seme fisso.
- **Controllo:** dimensione media dell'insieme (circa 3.200 in W1), quota di difficili, il round scelto presente una e una sola volta.

### 4. Storie per fonte

- **Fa:** restituisce, per un evento, i round passati di ogni fonte.
- **Produce:** la funzione `history(source, event)` e il fondo rappresentato a `t`.
- **Regole:** persona = i suoi round prima di `t`; fondo = i round dell'organizzazione rappresentata a `t`, **senza** i round della persona (diverso dall'esperimento attuale, che li include: tenere entrambe le varianti in configurazione); rete = i round dei co-investitori abituali della persona, senza quelli fatti insieme a lei (definizione di "abituale" in configurazione); mercato = tutti i round dei 12 mesi prima di `t`. Ogni round della storia porta data e ruolo (lead o no). Fondo rappresentato a `t` = il più tardo tra vintage e arrivo nella società di gestione.
- **Controllo:** esempio stampato di una persona con le quattro storie a una data; nessuna data ≥ `t`; quota di eventi con fondo o rete vuoti.

### 5. Caratteristiche della persona

- **Fa:** calcola le caratteristiche al tempo `t` per il gate e per le analisi.
- **Produce:** `person_features`.
- **Regole:** tipo di investitore, numero di round passati, ruolo (da `PersonPositionRelation`, per anno, mai `IsCurrent`), dimensione del fondo, anni dall'ultimo investimento; misure dell'investitore ricostruite anno per anno con `investor_participations(timed=True)`.
- **Controllo:** distribuzioni per tipo di investitore; quota di valori mancanti (che restano mancanti, non imputati).

### 6. Feature derivate (opzionali, per modello)

- **Fa:** calcola le feature che solo alcuni modelli chiedono.
- **Produce:** per esempio le colonne di corrispondenza per fonte e attributo (probabilità lisciata di settore, stadio, paese, fascia d'importo ed età del candidato secondo la storia della fonte) e le similarità testuali.
- **Regole:** attributi e regole come nella sezione 3 dell'esperimento attuale (41 gruppi di settore, 25 paesi più "altro", 5 quintili d'importo calcolati solo prima di T, fasce d'età); vocabolario testuale appreso solo prima di T, nome dell'azienda tolto.
- **Controllo:** nessun quantile o vocabolario calcolato con dati ≥ T.

### 7. Valutazione

- **Fa:** misura un ordinamento qualunque.
- **Riceve:** i punteggi di un modello per tutti i candidati degli eventi di test.
- **Produce:** HR@10, HR@100 e MRR come media sugli eventi, con errore standard dal bootstrap a cluster per persona; differenze appaiate tra modelli con IC 95%; posizioni per evento salvate, con la configurazione del run.
- **Regole:** posizione = 1 + candidati con punteggio più alto + metà dei pari merito (come nell'esperimento attuale).

### 8. Controlli di leakage

- **Fa:** verifica le regole temporali su ogni run e si ferma con un errore se una non è rispettata.
- **Controlli:** nessuna data ≥ `t` nelle storie e nelle feature; il round scelto mai nella storia della persona; nessuna colonna di esito tra quelle visibili ai modelli; conteggio delle aziende già nel portafoglio del fondo (non è un errore, ma va riportato).

## Interfaccia dei modelli e della valutazione

Ogni modello, presente o futuro, implementa la stessa interfaccia e riceve gli stessi oggetti; le ablazioni sono una configurazione delle fonti attive, uguale per tutti. Proposta in Python, da rifinire in fase di sviluppo (i tipi possono diventare Polars):

```python
from typing import Protocol
import pandas as pd

SOURCES = ("person", "org", "network", "market")

class ChoiceData(Protocol):
    """What the pipeline hands to every model."""
    events: pd.DataFrame           # one row per choice
    candidates: pd.DataFrame       # one row per (event, candidate)
    person_features: pd.DataFrame  # one row per event
    def history(self, source: str, event_id: str) -> pd.DataFrame: ...

class Ranker(Protocol):
    name: str
    def fit(self, train: ChoiceData, val: ChoiceData,
            active_sources: tuple[str, ...] = SOURCES) -> None: ...
    def score(self, data: ChoiceData) -> pd.DataFrame:
        """Columns: event_id, round_id, score (higher = more likely)."""
    ...

class SourceWeighted(Ranker, Protocol):
    def source_weights(self, data: ChoiceData) -> pd.DataFrame:
        """Columns: event_id, person_id, and one weight per active source."""
    ...
```

- **Modelli da implementare in questo lavoro**, solo per verificare la pipeline: casuale, popolarità di mercato, dimensione del round e profili naive-Bayes di persona e fondo, già presenti nell'esperimento attuale.
- **Modelli che arriveranno dopo:** MoE (v1 e v2), LightGBM LambdaRank, eventualmente ContextGNN. Un modello a grafo può ignorare `history` e leggere direttamente le tabelle dello schema comune: l'interfaccia deve permetterlo (per esempio esponendo anche le tabelle in `ChoiceData`).
- **Valutazione:** una funzione `evaluate(scores, data, config)` che non conosce il modello, più `compare(run_a, run_b)` per le differenze appaiate.

## Struttura del repository e del notebook

Una proposta, da adattare a quello che c'è nella cartella (oggi `progetto/` è un progetto `uv init` con `pyproject.toml`, `main.py`, `.python-version`):

```
UMAP2027/
├── CLAUDE.md                        # da aggiornare: rimanda alla nuova sottocartella
└── progetto/                        # la nuova sottocartella
    ├── CLAUDE.md                    # istruzioni per Claude Code, da questo handoff
    ├── pyproject.toml               # ambiente gestito con uv
    ├── data/pitchbook/              # dati grezzi (gitignored), letti solo dall'adattatore
    ├── config/
    │   ├── pipeline.yaml            # tagli, finestre, filtri, campionamento, fonti attive
    │   └── rules.yaml               # regole di dominio copiate da config/config.yaml
    ├── src/p1pipe/                  # nome del pacchetto da decidere
    │   ├── common/
    │   │   ├── io.py                # copiato: lettura dei CSV
    │   │   └── expressions.py       # copiato: valori mancanti e date
    │   ├── config.py                # carica pipeline.yaml e rules.yaml
    │   ├── schema.py                # tabelle dello schema comune e loro validazione
    │   ├── adapters/
    │   │   └── pitchbook/
    │   │       ├── __init__.py      # passaggio 1: produce lo schema comune
    │   │       ├── deals.py         # copiato e adattato da src/panel/deals.py
    │   │       └── people.py        # copiato e adattato da src/panel/people.py
    │   ├── events.py                # passaggio 2
    │   ├── candidates.py            # passaggio 3
    │   ├── histories.py             # passaggio 4
    │   ├── person_features.py       # passaggio 5
    │   ├── features/                # passaggio 6, un modulo per famiglia di feature
    │   ├── models/                  # interfaccia + modelli di verifica
    │   ├── evaluation.py            # passaggio 7
    │   └── checks.py                # passaggio 8
    ├── notebooks/
    │   └── pipeline.ipynb           # una sezione per passaggio
    ├── tests/                       # test su dati sintetici piccoli
    └── results/                     # solo output dei run + configurazione
```

**Sezioni del notebook**

0. Introduzione: domanda P1, schema della pipeline, come cambiare dataset o modello
1. Adattatore del dataset
2. Eventi e split
3. Candidati
4. Storie per fonte
5. Caratteristiche della persona
6. Feature derivate (opzionali)
7. Modelli di verifica e valutazione
8. Controlli di leakage
9. Riepilogo: conteggi finali e confronto con i numeri noti

Ogni sezione ha la cella markdown di spiegazione, le celle di codice e la cella di controllo, come nei principi.

**Ambiente.** Le funzioni da copiare sono scritte in Polars, quindi la pipeline usa Polars come base (pandas solo dove un modello lo chiede). Ambiente gestito con `uv` dentro `progetto/`; nessuna dipendenza da `the-future-is-not-a-feature`. Sul computer oggi ci sono solo pandas e numpy: Polars va installato. I modelli girano sul server GPU.

**Cartelle esistenti.** `../pilot/` e `../Ruolo_governa_strategia/` restano come riferimento; `../OLD/` non va toccata. I dati PitchBook non si ridistribuiscono e non si versionano.

## Moduli da riusare

Da `the-future-is-not-a-feature` servono sei file, copiati (non importati) nei punti indicati; tutto il resto del repo è specifico del panel per azienda e non serve. In testa a ogni file copiato, un commento con il percorso d'origine e il commit. I file li copia Giulio; Claude Code li adatta.

| Origine | Cosa prendere | Destinazione | Adattamenti |
| --- | --- | --- | --- |
| `src/panel/io.py` | `scan_raw`, `read_raw`, `to_num` | `src/p1pipe/common/io.py` | al posto di `PanelConfig`, il percorso dei dati da `pipeline.yaml` (`data/pitchbook/`); `COMPANY_DATE_COLUMNS` non serve |
| `src/panel/expressions.py` | tutto il file: `MISSING_TOKENS`, `MISSING_TOKENS_WITH_INF`, `nullify`, `parse_date` e le funzioni che i moduli copiati importano (`if_else_null`, `first_match`, `last_non_null`) | `src/p1pipe/common/expressions.py` | nessuno |
| `src/panel/config.py` | la lettura delle regole di dominio (`PanelRules`) e dei percorsi | `src/p1pipe/config.py` | ridurre ai campi usati; aggiungere la lettura di `pipeline.yaml` |
| `config/config.yaml` | i blocchi usati dai moduli copiati: titoli di studio (`degree_rules`, `degree_hierarchy`, `field_rules`, `field_flags`, `name_degree_patterns`), categorie degli investitori (`investor_flags`), riparazione delle date (`date_repair`), regex dei founder | `config/rules.yaml` | solo i blocchi usati; verificare i nomi esatti nel file d'origine |
| `src/panel/deals.py` | `read_deals`, `repair_deal_dates`, `investor_participations` con `INVESTOR_MEASURES`, `companies_losing_rounds` | `src/p1pipe/adapters/pitchbook/deals.py` | `repair_deal_dates`: un parametro con i passi attivi (4 sempre, 3 solo in lenient, 1–2 mai) e il registro `companies_losing_rounds` restituito; `read_deals`: aggiungere `DealType`, `DealStatus`, `DealSize`; usare sempre `timed=True` |
| `src/panel/people.py` | `ROLE_GROUPS`, `experience_events`, `classify_studies`, `education_by_year`, `check_education`, il controllo dei contatori di `Person` | `src/p1pipe/adapters/pitchbook/people.py` | estrarre la regola "affiliazione al fondo = il più tardo tra vintage e arrivo" in una funzione propria (oggi è dentro `experience_events`); aggiungere la variante strict della cascata degli anni |

**Indice di esperienza (analisi aggiuntiva, già pronto):** `src/p1pipe/adapters/pitchbook/team.py` è adattato a righe (persona, anno): `experience_at(rows, experience, education, name_flags, rules)` restituisce `WorkExperienceIndex` e l'istruzione all'anno indicato; `name_degree_flags` legge i titoli dal nome in `Person.FullName`. Per un evento al tempo `t` passare l'anno `t.year - 1`, perché i conteggi di un anno includono i ruoli iniziati in quell'anno. Da verificare al primo run: che `FullName` riporti i titoli come il vecchio `PersonName` della tabella dei board.

**Non servono:** `companies.py` (scheletro del panel), `expansions.py`, le funzioni `aggregate_*` e `attach_*` di `deals.py`, `aggregate_team` e `join_skeleton` di `team.py`, le fasi sui competitor.

## Regole temporali e di leakage

Un'informazione entra nella pipeline solo se era disponibile prima della scelta. Per ogni regola la domanda è: può far entrare qualcosa successivo a `t`?

**Da `the-future-is-not-a-feature`, da riusare così com'è (copiate nel pacchetto)**

- Commutatore `timed` con le as-of join (`attach_person_attributes(..., timed=...)`), con il controllo che le versioni timed e snapshot abbiano le stesse righe.
- Misure dell'investitore ricostruite anno per anno (`investor_participations(timed=True)`). Limite noto: i fondi grandi risultano più piccoli, perché l'estrazione contiene solo i round del perimetro.
- Affiliazione a un fondo = il più tardo tra vintage e arrivo nella società di gestione.
- Lettura (`read_raw`, `nullify` con `MISSING_TOKENS`, `parse_date`, `to_num`) e regole di dominio in `rules.yaml`.

**Da riusare con adattamenti**

- Anno di un ruolo (`experience_events`): variante strict (solo data dichiarata, più la fondazione dell'entità se nata e cessata prima di T) e variante lenient (cascata completa), scelte da configurazione.
- Riparazione delle date dei round (`repair_deal_dates`): il passo 4 (interpolazione tra round datati) sì; il passo 3 (primo round all'anno di fondazione) solo in lenient; i passi 1–2 mai, perché prendono la data di un esito. Tenere il registro di `companies_losing_rounds` come controllo.
- Date al 1° gennaio (44% delle posizioni datate): lavorare per anno; per i round, opzione di esclusione come nell'esperimento attuale.

**Da non usare**

- La politica sui mancanti del vecchio dataset tabellare (colonne o righe eliminate, zeri per i competitor). Qui un dato mancante resta mancante.
- Importo ignoto contato come zero.
- `IsCurrent`, `BusinessStatus`, `TotalRaised`, `LastFinancing*`, `NewInvestors`, `FollowOnInvestors` e qualunque campo di esito o snapshot come informazione per i modelli.
- Quantili, vocabolari e normalizzazioni calcolati su dati successivi a T.

**Campi snapshot da trattare con cautela:** `Company.Description` e `Keywords` (snapshot 2024–25; per le aziende 2022–23 quasi mai citano esiti, ma vanno ripuliti dai nomi e dalle frasi su finanziamenti), `Investor.Preferred*`, `Person.Biography`. Restano fuori dalla versione base e si attivano solo da configurazione.

## Criteri di accettazione e domande aperte

La pipeline è pronta quando riproduce i numeri già noti e quando aggiungere un modello finto non richiede di toccare altro.

**Criteri di accettazione**

- [ ] Il notebook gira dall'inizio alla fine su PitchBook, per T = 2022 e T = 2024, e ogni sezione ha spiegazione, codice e controllo
- [ ] I conteggi coincidono con quelli noti, o le differenze sono spiegate nel notebook: 51.469 persone investitrici, circa 25.171 eventi in W1 e 13.205 in W2, circa 3.200 candidati per evento
- [ ] I modelli di verifica riproducono i risultati di `ruolo_governa_strategia.ipynb` sugli stessi eventi (stessa configurazione), entro l'errore del bootstrap
- [ ] I controlli di leakage passano, e falliscono se si introduce di proposito un round successivo a `t` (test)
- [ ] Un modello finto (per esempio punteggio casuale con seme) si aggiunge con un solo file nuovo e compare nella valutazione senza altre modifiche
- [ ] Un adattatore finto su dati sintetici piccoli produce lo schema comune e fa girare tutta la pipeline (test)
- [ ] Le ablazioni (fonti attive) si attivano solo da configurazione
- [ ] Il CLAUDE.md è aggiornato con la nuova struttura

**Domande aperte**

- Come si riconosce un angel in PitchBook, e quante persone ricadono in ciascun caso.
- Definizione di "co-investitore abituale" per la rete (numero minimo di round in comune, finestra temporale).
- Periodo di validazione dentro o prima della finestra di test.
- Nome del pacchetto.
