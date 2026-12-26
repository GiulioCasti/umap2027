# Disegno della pipeline

Che cosa fa la pipeline, con quali regole e perché. Descrive il codice com'è: chi cambia una
regola aggiorna questo file. Il contesto per l'articolo è in [paper.md](paper.md). Dettagli: le feature in [features.md](features.md), l'AttentionMoE in
[attention_moe.md](attention_moe.md), un'analisi congelata in [naive_bayes.md](naive_bayes.md), le tabelle PitchBook
in [dati.md](dati.md).

## Domanda e compito

**Domanda.** Chi investe in un contesto professionale non decide da solo: ha una storia propria, un fondo e una rete
di co-investitori. Le preferenze di chi deve rappresentare il modello dell'utente? RQ1: le storie contengono segnali
sul prossimo investimento? RQ2: quanto contano persona, fondo e rete? RQ3: per chi cambia, e quando il fondo prende il
posto della storia della persona? Ipotesi e misure, per chi scrive l'articolo: [paper.md](paper.md).

**Compito.** Per ogni nuovo investimento persona → azienda, i candidati sono i round VC dello
stesso trimestre. Un modello li ordina usando le storie di quattro fonti: **persona**, **fondo**,
**rete** di co-investitori, **mercato**. La risposta sono i pesi che il modello migliore dà alle
fonti con una storia, persona, fondo e rete (il gate dell'AttentionMoE; il mercato vi entra come
popolarità comune, e quanto conta lo dice la sua ablazione), letti per tipo d'investitore e per
esperienza.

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
| `uncompleted_rounds` | un round VC mai chiuso (fallito, rimandato, in corso) ma aperto in un trimestre noto, stesse colonne di `rounds`: solo un candidato, mai una scelta |
| `uncompleted_people` | una persona collegata a un round non completato (era in trattativa): per lei quel round non è un candidato |
| `companies` | un'azienda con almeno un round, completato o no: settore, gruppo e codice, verticali, paese, anno di fondazione |
| `people` | una persona che investe, con i suoi round da angel e per un'organizzazione |
| `orgs` | un investitore: tipo e categoria PitchBook, anno di fondazione |
| `person_rounds` | una persona in un round: l'entità che rappresenta, il fondo (vuoto per gli angel), `is_angel`, `is_lead` |
| `org_rounds` | un investitore in un round, con i fondi usati e `is_lead` |
| `affiliations` | una persona in un'organizzazione da un anno, con il ruolo dichiarato |
| `org_years` | la dimensione di un investitore alla fine di un anno, ricostruita dai deal datati |
| `startups` | la startup di un round (completato o no) com'era l'anno prima: percorso di finanziamento e team |

Prodotte dalla pipeline, uguali per ogni dataset: `events` (una scelta da prevedere),
`person_features` (le caratteristiche della persona al taglio). Candidati e storie non sono
tabelle: si calcolano un trimestre o un blocco di eventi alla volta.

## I passaggi

### 1. Adattatore (`adapters/pitchbook/`)

- Round VC = `DealType` in `pitchbook.round_types` con `DealStatus = Completed`; importo ignoto
  vuoto, mai zero.
- **Round non completati** (`build_uncompleted_rounds`, tabella `uncompleted_rounds`): stati di
  `pitchbook.uncompleted_statuses` (falliti, in corso, rimandati), la cui data è quella in cui il round era in
  trattativa o annunciato; fuori `Upcoming` (una data prevista) e le voci di mercato. Solo con una data dichiarata
  diversa dal 1° gennaio (senza, il trimestre non è noto), con un importo (la cifra cercata: manca nel 63% dei falliti
  contro il 19% dei completati, e "importo mancante" direbbe al modello "mai scelto") e se l'azienda non ha un round
  completato nello stesso trimestre (quasi sempre la stessa raccolta). Stanno in una tabella a parte perché storie,
  mercato, portafogli e tagli di riferimento leggono `rounds`: nessuno ci ha investito.
- Date dei round: si ripara solo per interpolazione tra round datati (`deals.repair_deal_dates`). Mai
  l'anno di fondazione (metterebbe i primi round a età zero) né la data di un esito.
- Persone: solo chi rappresenta un investitore di `Investor`, o un angel; una sola
  rappresentanza per persona e round.
- **Angel** = l'entità rappresentata ha `PrimaryInvestorType` in `pitchbook.angel_types`
  (`Angel (individual)`). Un membro di un `Angel Group` con `angel_group: network` investe da
  angel e il gruppo è un suo co-investitore nella rete (con `org`, il gruppo è il suo fondo).
- Ruoli e affiliazioni dalle posizioni datate (`PersonPositionRelation`) e dai fondi (anno =
  il più tardo tra vintage e arrivo nella società di gestione). `IsCurrent` non si legge mai.
- Dimensione degli investitori ricostruita anno per anno dai deal completati e datati
  (`build_org_years`), mai le misure dichiarate di `Investor`.
- Startup: percorso e team all'anno prima del round (`startups.py`, regole in
  [features.md](features.md), sezione B.1).

### 2. Eventi e split (`events.py`)

- Scelta = nuovo investimento persona → azienda: né la persona né l'entità che rappresenta
  avevano investito prima nell'azienda (il follow-on del fondo si legge da `org_rounds`).
- La scelta dev'essere nuova anche per il **fondo della persona al taglio** (`drop_org_portfolio`):
  fuori le scelte in aziende dove quel fondo aveva investito prima del `cut` (lo 0,8% delle scelte,
  quattro su cinque da angel). Il fondo si legge al taglio, mai dal round scelto, e i candidati
  tolgono le stesse aziende.
- **Evento = una persona in un trimestre** con almeno una scelta (`event_id` = finestra|persona|
  trimestre): tutte le scelte del trimestre sono positivi della stessa lista, contro gli stessi
  negativi (il 12–14% degli eventi ne ha più di una). Le scelte sono la risposta: stanno nella
  colonna `choices` (round, azienda, data, entità rappresentata, il suo fondo, se da angel), che un
  modello non vede mai (`for_scoring`); `events.chosen` dà una riga per scelta. La veste (angel o
  fondo) non è un ingresso: è un gruppo d'analisi a posteriori.
- **`cut`** = 1° giorno del trimestre, in ogni split. Non si taglia alla data della scelta:
  rivelerebbe il giorno del round scelto e metterebbe nelle storie i candidati del trimestre già
  avvenuti, mentre il round scelto non ci sarebbe mai.
- Finestre: W1 = 2022–23 (T = 2022), W2 = gennaio 2024–giugno 2025 (T = 2024; luglio–agosto 2025, gli ultimi
  mesi dell'estrazione, hanno solo circa 590 candidati e restano fuori). Test = la finestra;
  validazione = l'anno T−1; training = i 5 anni prima (`events.past_years: 6`). Dopo la scelta
  delle impostazioni, `evaluation.run` addestra una volta sola su training + validazione (nessun modello
  legge la validazione mentre si addestra). Tutto precede il test; senza, tra addestramento e test resterebbe un anno
  di buco. **Robustezza** (`--stage test_train_only`): LightGBM, AttentionMoE e Attention sul test, addestrati sul solo
  training, per dire se l'ordine dei modelli dipende dal riaddestramento. Il risultato principale è quello con il
  riaddestramento, qualunque sia l'esito del controllo.
- La validazione di W2 (2023) sta nel test di W1 (2022–23). Gli addestramenti sono separati, quindi non è leakage, ma
  una scelta **comune alle due finestre** si fa solo sulla validazione di W1. W2 usa le stesse impostazioni senza
  sceglierne nessuna, quindi dice se reggono in un altro periodo; il suo 2023 entra nell'addestramento finale (2018–2023),
  dove è anche l'anno su cui i transformer scelgono il numero di epoche.
- **Dalla configurazione al test.** Ricerca degli iperparametri, tetto delle storie (passaggio 4), poi direttamente il
  test: sulla validazione non resta niente da scegliere. Se una run del test ha un errore di codice, si corregge e si
  rilancia; le impostazioni non cambiano dopo aver visto il test.
- `min_history: 1`: il primo investimento di una persona nei dati non è un evento (non c'è una
  storia della persona da cui misurare l'autonomia).
- `exclude_jan1_rounds`: i round datati al 1° gennaio o riparati non sono né eventi né
  candidati, perché il loro trimestre non è noto; restano nelle storie.

### 3. Candidati (`candidates.py`)

- Tutti i round VC del trimestre, tutte le scelte dell'evento comprese una volta, tranne gli altri
  round della stessa persona nel trimestre che non sono scelte (follow-on, un round non completato per cui era in
  trattativa, ...), quelli delle aziende
  già nel suo portafoglio o in quello del suo fondo al taglio (prima del `cut`: come negli eventi,
  dove un investimento lì non è mai una scelta; se restassero, "il fondo ha già investito"
  separerebbe i negativi dai round scelti per costruzione). Il fondo è quello al taglio, non
  quello del round scelto: per chi cambia fondo, per quale fondo investirà si sa solo dalla risposta, e
  togliere il portafoglio del fondo nuovo toglierebbe, sapendo la risposta, negativi simili alla
  scelta (in W1 validazione sono 296 candidati su 14,9 milioni). Fuori anche gli altri round di
  un'azienda scelta nello stesso trimestre: sono doppioni, altre chiusure della stessa raccolta o
  il round successivo a poche settimane, mai alternative indipendenti (0,5% delle
  aziende-trimestre). Hanno tutti data ≥ `cut`, quindi nessuno è in una storia.
- **Anche i round non completati** (`candidates.uncompleted: true`), in addestramento, validazione e test: erano
  aperti nel trimestre, quindi chi investiva poteva sceglierli; sempre negativi. Sono 89 nella validazione di W1
  (+0,7%, circa 22 per evento), 137 nel test di W1 (+0,6%), 69 e 244 in W2 (+0,7% e +1,9%), 161 e 274 negli
  addestramenti (+0,4% e +0,5%). La quota cresce alla fine dell'estrazione, dove molti round erano ancora in corso.
  `false` li toglie, per il confronto. Limiti: PitchBook registra pochi fallimenti; restano fuori i round
  completati con il trimestre ignoto (l'8% nel 2021–23) e un round si vede solo nel trimestre in cui si chiude, anche
  se era già aperto prima (tra i completati con una data d'annuncio, il 13%, il 70% era stato annunciato in un
  trimestre precedente).
- **Valutazione su tutti i candidati del trimestre** (D2), gli
  stessi per ogni modello, ricerca degli iperparametri compresa: 1.800–3.700 per evento.
  L'addestramento usa una lista di 1.000 candidati per evento (`train_sampler.n_candidates`): le n
  scelte e 1.000 − n negativi uniformi, tutti i candidati se il trimestre ne ha meno, estratti per
  evento con `seeds.candidates` (stesso campione per ogni modello). Più negativi avvicinano la softmax
  dell'addestramento a quella su tutti i candidati, cioè al compito della valutazione.

### 4. Storie (`histories.py`)

| Fonte | Storia (data < `cut`) |
|---|---|
| persona | i suoi round nei `history_years` (3) anni prima |
| fondo | i round del fondo della persona al taglio (`histories.represented_org`: il fondo del suo ultimo round con un fondo prima del taglio, a pari data l'id più piccolo; mai letto dalle scelte), senza quelli della persona |
| rete | i round dei co-investitori abituali (almeno 2 round in comune nei 3 anni prima), senza quelli della persona; mai l'investitore per cui la persona agisce in quei round né il suo fondo al taglio |
| mercato | tutti i round dei 12 mesi prima |

La rete è a livello di investitori, non di persone: PitchBook conosce il referente di un
investitore solo per circa il 38% delle partecipazioni. Senza il limite di 3 anni la storia del
fondo arriverebbe a 7,5 anni in mediana e la rete a 16,5.

**Cosa leggono i modelli** (`features.history`, uguale per tutti: LightGBM tramite le colonne di
corrispondenza, i transformer round per round, il gate tramite le dimensioni delle storie): tutto il
passato, al più i 128 round più recenti, lo stesso tetto per persona, fondo e rete. La regola dei 3
anni (`histories.history_years`) resta per gli eventi (almeno un round nei 3 anni prima).
Quanto taglia un tetto di 128 (validazione W1 / W2): la persona quasi mai (0,2% / 0,6% degli eventi), il fondo il
10% / 12% (il 16% / 18% di quelli con una storia del fondo), la rete il 19% / 23% (il 55% / 61% di quelli con una
rete). Dei round dei 3 anni prima, negli eventi tagliati, il fondo li tiene tutti nel 75% / 69% dei casi, la rete ne
tiene in mediana il 72% / 55%.

**Come si sceglie il tetto** (`sweeps.cap`, `scripts/run.py cap`). Serve un tetto perché il costo dell'attenzione tra i
round cresce con il quadrato della lunghezza. Un numero fisso e non una percentuale: una percentuale accorcia anche le
storie già corte (il 20% lascerebbe 1 round in mediana alla persona e 5 al fondo) e non limita quelle lunghe. I round
più recenti, come nei modelli sequenziali. Il valore è un iperparametro **comune a ogni fonte, modello e finestra**, non
uno della ricerca di ogni famiglia: cambia ciò che i modelli leggono, e con tetti diversi il confronto tra modelli
misurerebbe anche quanta storia hanno letto. La regola, in ordine:

1. dopo la ricerca degli iperparametri (fatta con il tetto in `features.history`), l'AttentionMoE con i suoi `params` a
   64, 128 e 256 round, con il seme `seeds.search` e lo stesso batch per tutti;
2. si prende **il tetto più piccolo con un NDCG@10 entro un errore standard dal migliore** (l'errore del migliore, dal
   bootstrap per persona), sulla sola validazione di W1 (`experiments.choose_cap`);
3. si controlla che le conclusioni non dipendano dal tetto, che taglia soprattutto la rete: tra il valore scelto e il
   doppio, sulla validazione di W1, devono restare uguali l'ordine dei pesi medi di persona, fondo e rete e l'esito
   dell'ablazione della rete (l'intervallo al 95% del calo di AUC contiene lo zero oppure no). Se uno dei due cambia, si
   passa al doppio e si ripete il controllo. Il doppio di 256 si aggiunge con
   `--override "sweeps.cap.values=[256, 512]"`: serve solo al controllo.

Tutto su W1: la validazione di W2 (il 2023) sta nel test di W1 e il tetto è comune alle due finestre.

Limite: gli altri iperparametri sono scelti con il tetto a 128, che parte quindi un po' avvantaggiato.

### 5. Caratteristiche della persona (`person_features.py`)

Al taglio: tipo d'investitore, round passati, anni dall'ultimo round, dimensione del fondo
all'anno `cut.year − 1`, fascia di ruolo nel fondo (`person_features.role_groups`). Un valore
mancante resta mancante. Distribuzioni e trattamento nei modelli: [features.md](features.md).

### 6. Colonne di corrispondenza (`features/`)

Per ogni candidato e fonte, il log della quota smussata del valore del candidato nella storia
della fonte, per sette attributi (cinque del round, due della startup). Paesi e quintili usano
solo i round prima del 1° gennaio dell'anno del taglio. Formula, kernel, distribuzioni:
[features.md](features.md).

Il candidato da solo (`features/candidate.py`), con gli stessi valori per LightGBM e per i transformer:
le sue celle (`round_cells`), solo attributi. Nessun modello vede l'identità dell'azienda o dei suoi
investitori, né quanti co-investitori abituali della persona o del fondo ci hanno già investito: un conteggio così lega il
candidato per identità di azienda e investitori, è un segnale collaborativo, fuori da un approccio content-based.
Misure di quel segnale: [features.md](features.md), sezione B.3.

### 7. Modelli e valutazione (`models/`, `evaluation.py`, `experiments.py`)

- **Interfaccia.** Un modello riceve `ChoiceData` (eventi, tabelle, storie, caratteristiche);
  `score` riceve solo `for_scoring()`, senza le scelte (`choices`) né le etichette, e non riceve la
  data della scelta. Con più scelte nell'evento, l'addestramento dei transformer usa un esempio per scelta: quella
  scelta contro i negativi, le altre scelte dell'evento tolte (né positivi né negativi), con peso
  1/n, così ogni evento pesa 1 come nella valutazione (metriche per evento) e in LightGBM (un gruppo
  per evento, tutte le scelte con etichetta 1). Il numero di epoche dei transformer si sceglie con
  l'NDCG@10 sugli ultimi trimestri dell'addestramento, la stessa metrica della ricerca. Le tabelle restano intere per i modelli a grafo, che devono rispettare
  `date < cut` da sé.
- **Modelli.** Il punteggio casuale (riferimento), LightGBM LambdaRank (il tetto
  tabellare: colonne di corrispondenza, caratteristiche della persona, il candidato da solo, con gli
  stessi valori dei transformer, `features/candidate.py`), `SplitByAngel`
  (una copia del modello per gli angel e una per gli altri: controllo di robustezza in appendice;
  negli esperimenti `AttentionMoE split`, con i `params` dell'AttentionMoE), `AttentionMoE`
  (un mixture of experts con un esperto transformer sulla storia di ogni fonte, attenzione alternata sulla riga e
  sulla colonna e cross-attention del candidato colonna per colonna, solo attributi e niente identificativi
  degli investitori, la riga della persona in ogni esperto con le sole celle della sua fonte; il mercato
  non è un esperto: entra nella popolarità g(c) del candidato, comune ai tre esperti e fuori dal gate,
  che pesa solo persona, fondo e rete: [attention_moe.md](attention_moe.md)),
  `Attention`
  (`models/attention.py`, il modello B: gli **stessi ingressi** dell'`AttentionMoE` e gli stessi pezzi di
  `models/tokens.py`: righe di celle, valore più identità della colonna, come in FT-Transformer e
  TabPFN; settore, stadio, paese, percorso; importo, età dell'azienda, team, stadio come numero, anni
  prima del taglio con il *piecewise linear encoding*; niente lead né identificativi degli investitori; colonne del mercato; la riga della
  persona con gli ingressi del gate dell'`AttentionMoE`. Diverso solo nell'architettura: le righe di
  persona, fondo e rete stanno in un contesto unico con l'etichetta della fonte, attenzione alternata
  sulla colonna e sulla riga, cross-attention del candidato colonna per colonna e un punteggio libero:
  un MLP di [media della cross-attention a | media di a ⊙ q | persona], più la popolarità g(c) del candidato
  (`tokens.Popularity`: un MLP sul token [ROW] del candidato più il mercato, senza storie né
  persona). Il mercato entra solo in g(c): il resto del modello legge il [ROW] senza m. Il candidato da
  solo entra solo in g(c), un numero per candidato. Storie: `features.history`, come ogni modello; l'epoca si
  sceglie sugli ultimi trimestri
  dell'addestramento, mai sulla
  validazione; usa la GPU se c'è). Parametri,
  griglie e seed: sezioni `models` e `seeds` della configurazione. Ogni run (un seme) va anche su
  Weights & Biases (`tracking.py`), raggruppata per variante; `results/` resta il riferimento.
- **Metriche** (D3), per evento e poi in media sugli eventi, ognuno con peso 1. Posizione di un round
  scelto = 1 + candidati con punteggio più alto, le altre scelte comprese, + metà dei pari
  (`evaluation.positions`, `ranks`). `evaluation.METRICS`: HR@k (una scelta nei primi k) per k = 1,
  5, 10, 20, 50, 100; NDCG@k (DCG delle scelte nei primi k sul suo massimo) per k = 5, 10, 20, 50, 100,
  NDCG@10 la principale; MRR (1/posizione della
  prima scelta); AUC (quota dei negativi sotto una scelta, in media sulle scelte; 0,5 per il caso);
  HR@1% e Recall@1% (una scelta, e la quota delle scelte, nel primo 1% della lista): non dipendono
  dalla lunghezza della lista, per gruppi e finestre. Errore standard dal bootstrap a cluster per
  persona; confronti appaiati con intervallo al 95% e il p-value di un t-test appaiato
  con errori raggruppati per persona (`evaluation.paired_t_test`): gli eventi della stessa persona non sono
  indipendenti, le persone sì. Il t-test verifica la differenza media che si riporta e tiene le differenze nulle
  (con l'NDCG@10 la maggioranza delle persone); un test a ranghi non fa né l'uno né l'altro. Con più confronti il
  p-value si corregge con Holm (`evaluation.holm`) dentro ogni famiglia: i confronti della stessa domanda e della
  stessa metrica, W1 e W2 insieme (i modelli tra loro; le ablazioni di un modello; le differenze dell'ipotesi della RQ3;
  il modello diviso per angel). Per gruppo (`groups`, `metrics_by_group`,
  `compare_by_group`): dell'evento (tipo d'investitore, fascia di storia e ruolo nel fondo al taglio, `no fund` per chi
  non ha un fondo) o della scelta
  (angel o no, stadio, lead, sindacato); un gruppo di scelte tiene solo quelle, le altre dell'evento
  non sono né positivi né negativi. Ruolo ed esperienza si sovrappongono (i
  partner hanno storie più lunghe): i pesi per ruolo si leggono anche dentro la stessa fascia
  di storia; il peso del fondo degli angel è 0 per costruzione, non un risultato.
- **Semi.** Ogni modello, il casuale compreso, si addestra e si valuta una volta per seme di
  `seeds.models` (tre, `[0, 1, 2]`), gli stessi per tutti i modelli: una run = (stage,
  finestra, modello, impostazioni, fonte tolta, seme). Con più semi la differenza tra due modelli non si
  confonde con la variabilità del loro addestramento (inizializzazione e ordine dei batch nei transformer);
  sulla validazione quella variabilità (deviazione standard dell'NDCG@10 tra 0,001 e 0,003) è vicina alle differenze più
  piccole tra i modelli (0,002–0,005), quindi un seme solo non basta a leggerle. Per aggiungerne altri si lanciano solo
  quelli nuovi (`--override "seeds.models=[3, 4]"`). Le metriche si calcolano per evento e seme, si mediano sui semi
  per evento, poi il bootstrap per persona come con un seme solo (`evaluation.per_event`, con la
  colonna `seed` delle posizioni); nei confronti appaiati ogni modello si media sui propri semi, poi
  la differenza per evento. I negativi (`seeds.candidates`) e le repliche del bootstrap
  (`seeds.bootstrap`) restano gli stessi per ogni seme. Le posizioni di ogni seme stanno in
  `results/<stage>/<finestra>/<run>_seed=<seme>/`, con una riga per seme in `summary.csv`;
  `experiments.load_positions` le raccoglie tutte per `metrics` e `compare`.
- **Validazione e test.** Ogni scelta si fa sulla validazione (`evaluation.validate`); il test
  (`evaluation.run`) solo a configurazione chiusa. Gli iperparametri si cercano solo sulla
  validazione di W1 (`scripts/run.py search`, sweep W&B bayesiano sullo spazio `models.<famiglia>.space`,
  `sweeps.search.runs` punti per famiglia, 30 per tutte: stesso budget per ogni modello; ogni punto una volta con il seme fisso
  `seeds.search`, diverso dai semi della valutazione, così il punto scelto non è adattato ai semi su
  cui poi si misura; con `--no-wandb` lo stesso algoritmo di W&B gira sulla macchina, senza registrare nulla
  online) e
  il punto con l'NDCG@10 più alto (la metrica principale, D3) va in `models.<famiglia>.params`; gli esperimenti
  (`scripts/run.py experiments`, sweep W&B) usano quelle impostazioni su tutte le finestre, ablazioni comprese.
  Ogni famiglia cerca sia la capacità sia la regolarizzazione: LightGBM alberi, foglie, learning rate, righe minime
  per foglia, quota di colonne per albero (`feature_fraction`), `lambda_l2` e obiettivo; i transformer, con lo stesso
  spazio, larghezza, livelli, learning rate, dropout e weight decay. Restano fissi, uguali per i due transformer,
  batch, teste e livelli dentro il round. `d_model` si ferma a 128 per la memoria della GPU. Se il punto migliore cade
  sul bordo di un intervallo, si allarga quel bordo o lo si scrive come limite.
- **Esperimenti per domanda.** `sweeps.experiments.blocks` elenca le run di ogni domanda del paper, con il nome che
  hanno in `summary.csv`; `--block` ne lancia una parte, `--model` solo quelle di alcuni modelli.
  - `rq1`, *le storie contengono segnali sul prossimo investimento?* Casuale, LightGBM senza storia, LightGBM,
    AttentionMoE, Attention. **LightGBM senza storia** (`LightGBM without history`) è lo stesso modello con il solo
    mercato, il candidato da solo e la descrizione della persona: la differenza con LightGBM viene solo dalle storie.
  - `rq2`, *quanto conta ogni fonte?* Le ablazioni (`active_sources`: senza una fonte alla volta) dell'AttentionMoE, da
    leggere accanto ai pesi del gate, e di LightGBM, che non ha gate né esperti e dice se la classifica delle fonti
    dipende dalla miscela. Si leggono su tutti gli eventi e **tra chi ha un fondo con una storia**: chi non ce l'ha
    ha quasi solo la propria storia, e la sua perdita senza la persona alza la media.
  - la RQ3, *per chi cambia?*, non ha run sue: sono quelle di `rq1` e `rq2` lette per gruppi, solo tra chi ha un
    fondo con una storia. L'ipotesi: chi ha un solo round alle spalle segue il fondo più di chi ne ha dieci o più, nel peso
    del gate e nell'AUC persa senza il fondo (`analysis.contrast`, `evaluation.group_difference`: differenza tra due
    gruppi di eventi, non appaiata, con lo stesso bootstrap e lo stesso t-test raggruppati per persona).
  - `robustness`: l'AttentionMoE diviso per angel, e l'AttentionMoE con un gate uguale per tutti (`gate: shared`: gli
    stessi pesi per ogni persona; se prevede come il gate personale, i pesi per persona descrivono le persone ma non
    servono alla previsione). Il gate dell'AttentionMoE è lineare negli ingressi (`gate: personal`); `gate: mlp`
    (uno strato nascosto) e `gate: row` (lineare sul token [ROW] della riga della persona) sono un controllo sulla validazione di W1, non una scelta: l'andamento dei pesi
    con l'esperienza non viene dalla forma lineare, il gate resta lineare (docs/attention_moe.md, 6). Con `--stage test_train_only` girano invece le run di `train_only`.
  I pesi si leggono sempre accanto alle ablazioni e al placebo, e con la loro stabilità tra i semi
  (`analysis.weight_stability`).
  Ogni run dell'AttentionMoE salva anche i pesi del gate per evento (`weights.parquet`), l'AUC di g e di ogni
  esperto da solo (`alone.parquet`) e di ogni esperto con le storie della sua fonte mescolate tra gli eventi
  dello stesso trimestre (`placebo.parquet`: se l'AUC non cala, l'esperto legge il candidato e non la storia) e,
  per ogni scelta, log P_s del round scelto accanto ai pesi (`responsibilities.parquet`: le responsabilità a
  posteriori ρ_s = w_s P_s(c*) / Σ w_s' P_s'(c*));
  tabelle (`analysis.py`) e figure (`figures.py`) si fanno solo da `results/`, nel notebook `02_modelli`, con gli
  stessi intervalli dei confronti (bootstrap per persona), escludendo i gruppi con meno
  di `evaluation.min_group_events` eventi. I confronti escono anche in `figures/tests.csv`
  (`analysis.tests_table`): differenza, intervallo, p-value e p-value corretto (`p_holm`), per NDCG@10 e AUC.

### 8. Controlli di leakage (`checks.py`)

A ogni run: nessun round delle storie con data ≥ `cut`; un round scelto mai in una storia;
un round non completato mai scelto né in una storia;
nessun candidato prima del `cut`; caratteristiche della persona e riferimenti delle feature
senza informazione dal taglio in poi; nessuna colonna di esito o etichetta tra quelle che un
modello vede quando dà i punteggi; nessuna scelta e nessun candidato in un'azienda del
portafoglio del fondo al taglio. Un controllo nuovo va in `checks.py` con il suo test.

## Regole temporali

**Si usano:** misure annuali lette all'anno `cut.year − 1`; anni dei ruoli solo dichiarati;
dimensione degli investitori ricostruita dai deal datati; affiliazione a
un fondo = il più tardo tra vintage e arrivo; la startup all'anno prima del round.

**Non si usano mai:** `IsCurrent`, `BusinessStatus`, `TotalRaised`, `LastFinancing*`,
`NewInvestors`, `FollowOnInvestors`, i contatori di `Person`, il testo delle aziende
(`Description`, `Keywords`: fotografia del 2024–25), qualunque campo di esito o fotografia;
quantili e normalizzazioni calcolati su dati dal taglio in poi. L'elenco di ogni colonna letta
o scartata, con il motivo, è in `adapters/pitchbook/columns.py`.

**Fotografie rimaste:** tre attributi hanno il valore di oggi, perché PitchBook non ne dà le date.

- `investor_type`, il tipo dell'investitore (`PrimaryInvestorType`), che cambia raramente. Si legge per il fondo
  della persona al taglio ("Angel (individual)" per chi non ne ha), mai dalle scelte.
- Il **paese** (`HQCountry`) e il **settore** (`PrimaryIndustryGroup`) dell'azienda, nei candidati e nelle storie. Se
  un'azienda si è trasferita o ha cambiato attività dopo il round, si legge il valore nuovo. Vale per tutti i candidati
  e per ogni modello, quindi il confronto tra modelli resta alla pari, ma è un limite da dichiarare: il paese rispetto
  alla storia della persona è l'attributo che da solo ordina meglio i candidati (AUC circa 0,80).

## Scelte di dominio aperte

Stanno in configurazione e hanno un REMINDER nei notebook:

- `pitchbook.angel_group` (network | org): come trattare i membri dei gruppi di angel.
- `person_features.role_groups`: come si raggruppano i livelli delle posizioni.

## Codice copiato

`common/` e `adapters/pitchbook/{deals,people}.py` vengono da
`tail-unica/the-future-is-not-a-feature` (`src/panel/`), con un commento in testa che dice
l'origine e gli adattamenti; `config/rules.yaml` tiene i blocchi di dominio che usano.
