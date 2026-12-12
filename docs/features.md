# Le feature dei modelli

Che cosa vede ogni modello, come è calcolato, che distribuzione ha e come viene trattato.

Le feature sono di tre gruppi:

| Gruppo | Unità | Quante | Dove nel codice |
|---|---|---|---|
| A. caratteristiche dell'investitore | una riga per evento | 9 (7 numeriche, 2 categoriche) | `person_features.py`, `features/event.py` |
| B. attributi del candidato | una riga per round; i conteggi d'accesso per (evento, candidato) | 7 categorici per le corrispondenze (5 del round, 2 della startup); 8 celle del candidato da solo (4 categoriche, 4 numeriche); 2 conteggi d'accesso | `features/match.round_attributes`, `features/candidate.py`, tabella `startups` |
| C. colonne di corrispondenza | una riga per (evento, candidato) | 28 numeriche | `features/match.match_features` |

Il candidato entra nei modelli in due modi. Attraverso le colonne di corrispondenza (C), che
confrontano i suoi sette attributi con le storie delle fonti; e da solo (`features/candidate.py`,
gli stessi valori per tutti i modelli): le sue celle (`round_cells`: settore, stadio, paese, percorso;
importo, età dell'azienda, team, stadio come numero), che LightGBM legge come colonne `cand_*` e i
transformer come celle della riga del candidato, e i conteggi d'accesso (B.3).

**Regola temporale.** Tutto ciò che un modello vede ha data < `cut` (1° giorno del trimestre
della scelta). Le misure annuali si leggono all'anno `cut.year − 1`; paesi e quintili usano i
round prima del 1° gennaio dell'anno del taglio; la startup di un round è quella dell'anno
prima del round. I controlli sono in `checks.py`.

**Da dove vengono i numeri.** Attributi `[sector, stage, country, size, age, path, team_size]`,
smussamento verso l'uniforme:

- le caratteristiche dell'investitore su tutti i 58.413 eventi;
- la tabella `startups` su tutti i 141.977 round;
- attributi e corrispondenze sulla validazione di W1 (anno 2021): 5.560 eventi × 500
  candidati (le scelte e negativi uniformi) = 2.780.000 righe.

Sono una fotografia, e non della configurazione attuale: le tabelle A.1, A.2, B.2 e C.3 sono
calcolate con un evento per scelta (non per persona e trimestre), con le storie dei 3 anni prima
(non quelle di `features.history`) e su 500 candidati per evento (non tutti i candidati del
trimestre). Vanno ricalcolate; le misure di B.3 sono già sulla configurazione attuale.

---

## A. Caratteristiche dell'investitore

Descrivono la persona che sceglie, al momento del taglio. Una riga per evento,
da `build_person_features` (persona e fondo) e da `Histories.sizes` (dimensioni delle storie).

### A.1 Numeriche

| Feature | Che cosa misura | Mancanti | Mediana | Media | Dev. std |
|---|---|---|---|---|---|
| `n_person` | round della persona nella storia che leggono i modelli (`features.history`) | 0% | 3 | 6,1 | 11,4 |
| `n_org` | round del fondo della persona al taglio nella sua storia, senza quelli della persona | 0% | 1 | 16,9 | 46,6 |
| `n_network` | round dei co-investitori abituali nella loro storia, senza quelli della persona | 0% | 0 | 103,8 | 311,3 |
| `n_past_rounds` | tutti i round della persona prima del taglio (senza limite di anni) | 0% | 4 | 10,6 | 22,1 |
| `years_since_last` | anni tra l'ultimo round della persona e il taglio | 0% | 0,42 | 0,68 | 0,71 |
| `org_size` | deal datati (di ogni tipo, non solo VC) a cui il fondo ha partecipato fino a `cut.year − 1` | 42,1% | 26 | 89,6 | 188,3 |
| `org_median_round_amount` | importo mediano (milioni) di quegli stessi deal | 43,3% | 2,9 | 7,9 | 29,3 |

**Dimensioni delle storie.**

- Una dimensione 0 vuol dire storia vuota: la fonte non ha niente da dire su quell'evento.
- Le storie sono quelle che leggono i modelli (`features.history`): tutto il passato, al più i
  128 round più recenti per fonte.
- Co-investitore abituale = un altro investitore con almeno 2 round in comune con la persona
  nei 3 anni prima del taglio (`histories.network`). Non è mai l'investitore per cui la
  persona agisce, né il suo fondo al taglio.
- In mediana la rete è vuota e il fondo ha un solo round.

**`n_past_rounds`** misura quasi la stessa cosa di `n_person`: la differenza è il tetto di 128
round di `features.history`.

**`org_size`, `org_median_round_amount`** (tabella `org_years`).

- Sono ricostruite anno per anno dai deal datati (`deals.investor_participations(timed=True)`).
  Non sono le misure che PitchBook dichiara (`TotalInvestments`, `MedianRoundAmount`), che
  sono uno snapshot al momento dell'estrazione.
- Si legge l'anno `cut.year − 1`, o l'ultimo anno precedente in cui il fondo ha investito.
- Limite: l'estrazione contiene solo i deal delle aziende del campione, quindi i fondi grandi
  risultano più piccoli di quanto sono.
- Mancanti: gli angel, che non hanno un fondo (37,9% degli eventi), e i fondi senza deal datati
  prima.

### A.2 Categoriche

| Feature | Categorie (quota degli eventi) |
|---|---|
| `investor_type` | Venture Capital 45,2% · Angel (individual) 37,9% · Corporate 7,9% · Private Equity 3,9% · Other 3,2% · Accelerator 1,1% · Public Investor 0,7% |
| `role_group` | null 37,9% · partner 36,5% · unknown 15,8% · investment 8,2% · other 1,7% |

**`investor_type`** (`events.with_investor_type`).

Si legge al taglio, mai dalle scelte (D1, D1b):

- "Angel (individual)" se la persona non ha un fondo al taglio (il fondo del suo ultimo round con un
  fondo prima del taglio).
- Altrimenti è la categoria di quel fondo: `PrimaryInvestorType` di PitchBook,
  raggruppato da `investor_categories` in `config/rules.yaml`. Per esempio Corporate Venture
  Capital diventa Venture Capital, Family Office diventa Private Equity.
- È il tipo del fondo oggi, cioè uno snapshot: cambia raramente, ma non è datato.

**`role_group`** (`person_features.roles`). Vale per chiunque rappresenti un fondo, di
qualunque tipo.

- È la posizione della persona in quel fondo, presa dalla sua carriera (`affiliations`): la più
  recente iniziata prima dell'anno del taglio e non finita prima. A parità di anno vince il
  gruppo più senior.
- I livelli di PitchBook (`PositionLevel`) sono raggruppati da `person_features.role_groups`
  in `config/pipeline.yaml`:
  - partner: Founder, Partner, Managing Director, CEO, …;
  - investment: Principal, Director, Venture Partner, Vice President, …, e anche Associate e
    Analyst (da soli sarebbero lo 0,4% degli eventi, troppo pochi per un peso del gate);
  - other: i livelli non elencati.
- `null` = angel, senza fondo.
- `unknown` = c'è un fondo, ma nessuna posizione datata. La mancanza non è casuale: dipende da
  quanto PitchBook conosce la persona.
- `IsCurrent` non si legge mai.

### A.3 Come le usano i modelli

| Modello | Numeriche | Categoriche |
|---|---|---|
| AttentionMoE (gate) | `n_person`, `n_org`, `n_network`, `org_size` in log(1+x); `years_since_last`; indicatore 0/1 di mancante per `org_size` e `years_since_last` (il mancante vale 0); `org_median_round_amount` in log(1+x) con il suo indicatore di mancante; tutte standardizzate sull'addestramento (`attention_moe.GateInputs`). Attention riceve le stesse caratteristiche nella riga della persona. **Non usa** `n_past_rounds` (gli stessi round di `n_person`). | one-hot: una colonna 0/1 per categoria vista in addestramento; `null` (la fascia di ruolo degli angel, che non hanno un fondo: lo dice già il tipo d'investitore) e una categoria mai vista valgono tutti zeri |
| LightGBM | tutte tranne `n_past_rounds`, grezze (i mancanti restano mancanti); in più gli attributi del candidato da soli (`cand_*`: settore, stadio, paese, percorso come categorie; importo, età, team, stadio come numero) e i conteggi d'accesso `prior_network` e `prior_org` (sezione B.3), con gli stessi valori che i transformer leggono come celle (`features/candidate.py`) | categoriche native di LightGBM: codici interi del vocabolario dell'addestramento, gli alberi raggruppano le categorie da soli; null o mai vista = mancante |

Il gate dell'AttentionMoE dà a ogni fonte con una storia un logit `W x + b`, quindi ogni categoria ha
un peso proprio verso ogni fonte. Una fonte con la storia vuota (dimensione 0) è mascherata: per quell'evento
il suo peso è 0.

**Perché il one-hot e le categoriche native, non il frequency encoding** (ogni categoria come la sua
quota tra gli eventi di addestramento): sulla validazione di W1 dà lo stesso MRR, e nel gate sposta i
pesi delle categorie rare, perché categorie con quote simili diventano lo stesso numero.

---

## B. Attributi del candidato

I candidati di un evento sono i round VC del trimestre: le scelte della persona più tutti gli altri
(in valutazione, ricerca degli iperparametri compresa) o una lista di 1.000 per evento, le scelte e negativi uniformi (in addestramento). Ogni round ha sette attributi, tutti categorici (`round_attributes`):
cinque del round e due della startup (tabella `startups`). L'elenco è in
`features.match.attributes`.

| Attributo | Valori | Come si calcola |
|---|---|---|
| `sector` | 42 | `industry_group` dell'azienda (gruppi PitchBook); "na" se manca |
| `stage` | 4 | fase del round dal tipo di deal (`pitchbook.round_types`): Angel (individual) → Angel, Seed Round → Seed, Early Stage VC → Early, Later Stage VC → Later |
| `country` | 26 | paese della sede; si tengono i 25 paesi più frequenti tra i round prima del 1° gennaio dell'anno del taglio, gli altri sono "other" |
| `size` | 6 | quintile dell'importo del round (0 = più piccolo, 4 = più grande); i quattro tagli sono i quintili degli importi dei round prima del 1° gennaio dell'anno del taglio; "na" se l'importo non è noto |
| `age` | 7 | anno del round − anno di fondazione, in fasce: 0 → "0", 1 → "1", 2 → "2", 3–4 → "3", 5–7 → "4", 8+ → "5"; "−1" se manca l'anno di fondazione |
| `path` | 3 | percorso di finanziamento della startup fino all'anno prima del round: "first" (nessun deal prima), "non_vc" (almeno un deal non VC), "other" (solo altri tipi, soprattutto round VC) |
| `team_size` | 11 | persone nel team della startup l'anno prima del round, "1"–"10" (10 = dieci o più); "na" se il team non è noto |

### B.1 La tabella `startups`

Una riga per round, costruita dall'adattatore (`adapters/pitchbook/startups.py`,
`build_startups`) con il codice dello studio sulla sopravvivenza. Per un round dell'anno Y ogni
valore usa solo informazione datata Y−1 o prima. Il round è candidato solo di eventi con il
taglio nell'anno Y, quindi la startup è sempre nota prima del taglio.

- **`path`** (`funding_path`). Si guardano i deal completati della startup datati entro Y−1.
  Nessuno → "first". Almeno uno dei tipi di `pitchbook.startups.non_vc_types` (acceleratore,
  angel, grant, spin-off, crowdfunding, debito) → "non_vc". Altrimenti → "other".
- **Team** (`team_spells`, `present`). Sono le persone di `CompanyBoardTeamRelation`
  (management e board) presenti in Y−1.
  - Un periodo nel team inizia alla prima data d'inizio dichiarata. Un fondatore senza data
    inizia all'anno di fondazione, perché fondatore vuol dire esserci dall'inizio. Chi non è
    fondatore e non ha data è escluso. Un inizio prima della fondazione si sposta alla
    fondazione.
  - Il periodo finisce all'ultima data di fine dichiarata, o mai se un incarico non ne ha.
  - `IsCurrent`, cioè lo stato al momento dell'estrazione, non si legge mai.
- **`team_size`** (`combine`). Quante persone sono presenti. Null vuol dire team non noto, non
  vuoto.
- **Copertura.** `team_size` manca nel 15,1% dei round: 24% nel 2010, 13% nel 2021, 10% nel
  2025. Tra i candidati di W1 manca nell'11,8%.

| | Mediana | Media | Dev. std |
|---|---|---|---|
| `team_size` (tutti i round, grezzo) | 3 | 3,5 | 2,8 |

`path` su tutti i round: first 42,0% · non_vc 35,9% · other 22,1%.

**Altre due colonne della tabella, non usate dai modelli:**

- `team_experience` è l'indice di esperienza medio del team. Per ogni persona contano i ruoli
  iniziati entro Y−1 con data dichiarata (`year_rule="strict"`). Ogni gruppo di ruoli entra
  come log(1 + numero), standardizzato sulle persone presenti nei team di quell'anno o prima.
- `team_women` vale vero se nel team c'è almeno una donna.

Le due colonne si possono aggiungere a `features.match.attributes`. Non ci sono perché sulla
validazione di W1 avevano un peso ≈ 0 e senza di esse LightGBM non cambia.

### B.2 Distribuzioni

Quote tra i candidati della validazione di W1 e, tra parentesi, tra i round scelti.

| Attributo | Categorie |
|---|---|
| `stage` | Seed 30,8 (40,9) · Later 29,6 (25,6) · Early 29,1 (27,9) · Angel 10,5 (5,7) |
| `size` | 4: 22,9 (42,2) · 3: 18,6 (24,8) · na: 18,0 (8,4) · 2: 15,7 (13,5) · 1: 14,0 (7,9) · 0: 10,7 (3,1) |
| `age` | 3: 23,3 (23,5) · 4: 21,7 (19,1) · 5: 15,9 (10,8) · 1: 15,3 (19,1) · 2: 13,8 (16,3) · 0: 8,5 (9,7) · −1: 1,6 (1,3) |
| `path` | non_vc 42,4 (41,0) · first 37,9 (38,2) · other 19,7 (20,8) |
| `team_size` | 2: 22,9 (20,7) · 3: 20,5 (21,4) · 4: 13,1 (15,1) · na: 11,8 (11,1) · 1: 11,2 (6,4) · 5: 7,7 (9,1) · 6: 4,5 (5,3) · 10: 3,0 (4,4) · 7: 2,6 (2,9) · 8: 1,6 (1,8) · 9: 1,2 (1,7) |
| `country` | United Kingdom 30,5 (31,7) · France 11,5 (12,2) · Germany 10,1 (14,4) · Spain 6,1 (3,9) · Sweden 5,3 (6,3) · Netherlands 4,1 (3,9) · Switzerland 4,1 (3,5) · Denmark 3,1 (3,0) · Ireland 2,9 (1,4) · Finland 2,9 (2,9) · Belgium 2,6 (2,2) · Italy 2,5 (2,1) · Norway 2,0 (1,6) · Poland 2,0 (1,6) · other 2,0 (1,5) · Estonia 1,4 (2,8) · Austria 1,1 (1,3) · Hungary 1,1 (0,2) · Portugal 1,0 (0,9) · Russia 0,9 (0,5) · Bulgaria 0,7 (0,3) · Lithuania 0,6 (1,0) · Czech Republic 0,6 (0,4) · Luxembourg 0,4 (0,3) · Iceland 0,2 (0,2) · Greece 0,2 (0,1) |
| `sector` | Software 38,9 (49,1) · Commercial Services 9,2 (7,5) · Pharmaceuticals and Biotechnology 5,3 (5,6) · Consumer Non-Durables 4,7 (3,4) · Healthcare Devices and Supplies 4,4 (2,9) · Services (Non-Financial) 3,8 (3,5) · Commercial Products 3,5 (2,4) · Computer Hardware 3,3 (2,5) · Healthcare Technology Systems 3,1 (3,4) · Media 2,6 (1,9) · Other Financial Services 2,4 (2,4) · Transportation 2,1 (1,5) · Healthcare Services 2,0 (2,6) · Consumer Durables 1,9 (1,3) · Retail 1,6 (1,6) · Restaurants, Hotels and Leisure 1,6 (1,1) · Apparel and Accessories 1,2 (0,9) · Energy Equipment 1,0 (0,8) · Insurance 0,8 (1,0) · Agriculture 0,8 (0,5) · IT Services 0,7 (0,5) · Commercial Transportation 0,6 (0,3) · Energy Services 0,6 (0,5) · Chemicals and Gases 0,5 (0,3) · Capital Markets/Institutions 0,5 (0,4) · Communications and Networking 0,5 (0,3) · Exploration, Production and Refining 0,4 (0,2) · Semiconductors 0,4 (0,4) · Containers and Packaging 0,4 (0,3) · Other Materials 0,3 (0,2) · Commercial Banks 0,2 (0,1) · Other Business Products and Services 0,2 (0,2) · Utilities 0,2 (0,2) · Textiles 0,1 (0,1) · Metals, Minerals and Mining 0,1 (0,2) · Construction (Non-Wood) 0,1 (0,1) · Other Energy, Forestry, Other Consumer Products and Services, Other Healthcare < 0,1 |

### B.3 Chi ha già investito nell'azienda: `prior_network`, `prior_org`

Due conteggi d'accesso per (evento, candidato), in `features/candidate.py` (`PRIORS`):

- **`prior_network`**: quanti co-investitori abituali della persona (la rete, `Histories.coinvestors`) hanno
  investito nell'azienda candidata in un round con data < `cut`.
- **`prior_org`**: quanti co-investitori abituali del **fondo della persona al taglio** (`histories.org_at_t`)
  hanno investito nell'azienda candidata in un round con data < `cut`. Co-investitori del fondo = gli
  investitori di `org_rounds` con almeno `histories.network.min_shared_rounds` (2) round in comune con il fondo
  nei `histories.network.window_years` (3) anni prima del taglio, mai il fondo stesso: la regola della rete
  della persona applicata ai round del fondo (`Histories.org_coinvestors`). Vale 0 senza fondo al taglio.
- Il round candidato non conta mai (ha data ≥ `cut`). I due conteggi sono indipendenti: un investitore che sta
  in entrambe le reti conta in entrambi.

**Perché.** Chi ha già investito nell'azienda è una via d'accesso al round. Il fondo stesso non ha un
conteggio, perché le aziende del suo portafoglio non sono candidati (passaggio 3 di [design.md](design.md));
i suoi co-investitori abituali sì, e sono la via d'accesso del fondo, come la rete lo è della persona. Ogni
conteggio appartiene alla sua fonte: c'è solo quando la fonte è attiva, e l'ablazione della fonte lo toglie.

**Quanto separa** (validazione di W1, tutti i candidati): quota di scelte e di non scelti con il conteggio > 0.

| | Scelte | Non scelti |
|---|---|---|
| `prior_org` > 0 | 4,5% | 0,60% |
| `prior_org` > 0 e `prior_network` = 0 | 3,4% | 0,53% |
| almeno uno dei due > 0 | 7,1% | 0,68% |

Tre quarti delle scelte con `prior_org` > 0 non hanno co-investitori della persona nell'azienda: il fondo porta
un accesso che la rete della persona non vede.

**Nei modelli.** LightGBM li legge grezzi, come colonne (il guadagno di `prior_network` va alla rete, quello di
`prior_org` al fondo in `importance_by_source`). I transformer li leggono come celle numeriche, log(1 + conteggio)
con il *piecewise linear encoding*; i confini sono lo 0 e i quantili dei candidati d'addestramento con un
conteggio positivo (`RoundTokenizer.learn_priors`). `Attention` somma le celle delle fonti attive al token [ROW] del
candidato; l'AttentionMoE somma ognuna solo alla copia del candidato dell'esperto della sua fonte
([attention_moe.md](attention_moe.md)).

---

## C. Colonne di corrispondenza: come si usano le storie

### C.1 Le storie

Per ogni evento (persona, `cut`) ogni fonte ha una storia, cioè un insieme di round con data
< `cut` (`histories.py`):

| Fonte | Storia |
|---|---|
| persona | i round della persona |
| fondo | i round del fondo della persona al taglio (`histories.org_at_t`), senza i round della persona |
| rete | i round dei co-investitori abituali (almeno 2 round in comune con la persona nei 3 anni prima), senza i round della persona |
| mercato | tutti i round dei 12 mesi prima del taglio |

Di persona, fondo e rete si legge tutto il passato, al più i 128 round più recenti per fonte
(`features.history`), lo stesso per ogni modello.

### C.2 Il profilo di una fonte

Per ogni attributo `a` e ogni suo valore `v`, la fonte `s` (persona, fondo o rete) ha la quota
smussata di `v` nella sua storia (`profile`):

```
P_s(v) = (w_s(v) + α / K) / (n_s + α)        α = 2  (features.match.alpha)
```

- `w_s(v)` è il numero di round della storia con valore `v`.
- `n_s` è il numero di round della storia.
- `K` è il numero di valori dell'attributo (colonna "Valori" della sezione B).
- Lo smussamento va verso l'uniforme (`features.match.prior: uniform`) e non verso il
  mercato, così il mercato resta solo nella sua fonte. Con `prior: market` al posto di `1/K`
  c'è la quota di `v` nel mercato, `m(v)`. Sulla validazione di W1 l'uniforme dà un MRR più
  alto a LightGBM.

La **colonna di corrispondenza** di un candidato `c` è `log P_s(a(c))`, cioè quanto il valore
del candidato è frequente nella storia della fonte. Nome: `match_<fonte>_<attributo>`.

**Esempio.** Una persona ha 4 round in storia: 3 Software e 1 Biotech. Il settore ha K = 42
valori.

- Candidato Software: (3 + 2/42) / (4 + 2) = 0,51, quindi la colonna vale −0,68.
- Candidato Fintech: (0 + 2/42) / 6 = 0,008, quindi la colonna vale −4,84.

**Storia vuota.** Con `n_s = 0` il profilo è uniforme e la colonna vale `log(1/K)` per tutti i
candidati dell'evento: la fonte non distingue nessun candidato.

**Attributi numerici: densità a kernel** (`features.match.kernel`, oggi `team_size: 1.0`).

- Prima dello smussamento, il peso di ogni round della storia si distribuisce sulle classi
  vicine con un kernel gaussiano. La banda è nelle unità dell'attributo (1 persona).
- Un team di 5 conta circa 0,40 per 5, 0,24 per 4 e per 6, 0,05 per 3 e per 7.
- Ogni round conserva il suo peso totale; ai bordi (1 e 10) il kernel si rinormalizza.
- "na" è un valore a sé e non si distribuisce.

**Decadimento** (`features.match.decays`, oggi `[0.0]`: nessun decadimento).

- Con un decadimento λ > 0 ogni round della storia pesa `exp(−λ · anni prima del taglio)`.
- I pesi sono riscalati a media 1 nell'evento, quindi `n_s` resta il numero di round.
- La colonna si chiama `match_<fonte>_<attributo>_d<λ>`.
- Tolto il decadimento 0,5: con tutto il passato (al più 128 round per fonte) le sue colonne correlavano
  0,81–0,98 (Spearman) con quelle senza, e LightGBM su W1 validazione non cambiava (MRR −0,000
  [−0,004; 0,003], AUC +0,002).

**Mercato.** `match_market_<attributo> = log m(v)`: la popolarità del valore negli ultimi
12 mesi. A ogni valore si aggiunge un minimo (1e-4), così nessuna quota è zero.

Totale: 7 attributi × 3 fonti + 7 del mercato = **28 colonne**, tutte float32,
senza mancanti (un valore assente dalla griglia del mercato è un errore).

### C.3 Distribuzioni

Mediana / media / deviazione standard sulla validazione di W1 (la fotografia descritta
all'inizio).

| Attributo | log(1/K) | Mercato | Persona | Fondo | Rete |
|---|---|---|---|---|---|
| `sector` | −3,74 | −2,86 / −2,54 / 1,44 | −4,14 / −3,46 / 1,73 | −3,74 / −3,58 / 1,52 | −3,74 / −3,50 / 1,46 |
| `stage` | −1,39 | −1,23 / −1,32 / 0,26 | −1,79 / −1,54 / 0,73 | −1,39 / −1,49 / 0,71 | −1,39 / −1,48 / 0,80 |
| `country` | −3,26 | −2,40 / −2,56 / 1,13 | −3,95 / −3,58 / 1,43 | −3,26 / −3,64 / 1,48 | −3,26 / −3,55 / 1,57 |
| `size` | −1,79 | −1,78 / −1,77 / 0,17 | −2,20 / −2,09 / 0,88 | −1,79 / −2,01 / 0,85 | −1,79 / −1,95 / 0,79 |
| `age` | −1,95 | −1,80 / −1,80 / 0,42 | −2,35 / −2,14 / 0,81 | −1,95 / −2,02 / 0,66 | −1,95 / −1,96 / 0,54 |
| `path` | −1,10 | −0,97 / −1,05 / 0,30 | −1,22 / −1,21 / 0,57 | −1,10 / −1,16 / 0,47 | −1,10 / −1,12 / 0,34 |
| `team_size` | −2,40 | −2,06 / −2,08 / 0,68 | −2,32 / −2,38 / 0,66 | −2,40 / −2,39 / 0,54 | −2,40 / −2,34 / 0,44 |

### C.4 Come le usano i modelli

**LightGBM LambdaRank** (`models/lgbm.py`). Le 28 colonne di corrispondenza, 8 caratteristiche
dell'investitore (tutte tranne `n_past_rounds`: 6 numeriche e 2 categoriche), le 8 celle del
candidato da solo (`cand_*`) e i 2 conteggi d'accesso sono le 46 colonne di un modello che ordina
i candidati dell'evento. È il tetto: non dice quale fonte governa la scelta.

**AttentionMoE e Attention** leggono le storie round per round e non le colonne di persona, fondo
e rete; delle colonne di corrispondenza usano solo le 7 del mercato, sommate al token [ROW] del
candidato ([attention_moe.md](attention_moe.md)).

**Ablazioni** (`sources:` in configurazione). Senza una fonte un modello non vede nulla che venga da lei: non le sue righe, non il suo conteggio d'accesso,
non le sue celle della persona (`models.base.SOURCE_CELLS`). Le celle sono: persona → `n_person` e anni dall'ultimo
round (calcolati dai suoi round); fondo → `n_org`, `org_size`, importo mediano del fondo; rete → `n_network`;
mercato → nessuna (le sue quote stanno sul candidato). Non valgono 0 (che vorrebbe dire «storia vuota»): non ci
sono. In LightGBM escono le colonne, nella riga della persona dei transformer le celle si spengono con la maschera,
dagli ingressi x del gate escono le colonne (con i loro indicatori di mancante). Tipo d'investitore e fascia di
ruolo dicono chi è la persona e restano in ogni ablazione. Togliendo la persona, fondo e rete restano quelli
definiti da lei (il fondo del suo ultimo round, i suoi co-investitori abituali): senza di lei non esisterebbero.

---

## Che cosa notare

1. **Fondo e rete spesso non dicono niente.** In mediana la rete ha 0 round in storia e il
   fondo 1. Una storia vuota dà la colonna costante `log(1/K)`, e infatti le mediane di fondo
   e rete coincidono con `log(1/K)`. Il gate maschera le fonti vuote.
2. **Nessun decadimento**: con il decadimento 0,5 le colonne correlano molto con quelle senza e
   LightGBM non cambia (C.2).
3. **Documentazione.** Gli importi non noti (`size: na`) sono il 18% dei candidati ma l'8,4%
   dei round scelti; i round Angel il 10,5% contro il 5,7%; i team di una persona l'11,2%
   contro il 6,4%. I round scelti sono quelli di cui PitchBook conosce gli investitori, e sono
   anche i più documentati. La colonna del mercato ne assorbe una parte.
4. **Categorie rare.** Public Investor (0,7%), 22 settori su 42
   sotto l'1%. Nei profili lo smussamento dà a ogni valore lo stesso peso `α/K`, raro o
   no: la rarità di un valore nel mercato sta solo nella colonna del mercato. Nel gate una
   categoria rara ha un peso stimato su pochi eventi.
5. **Snapshot.** `investor_type` viene dal tipo di oggi dell'investitore (`PrimaryInvestorType`).
   Tutto il resto è datato. Il genere (in `team_women`, non usato) è un attributo fisso della
   persona.
