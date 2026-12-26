# AttentionMoE

Il modello da cui si legge la risposta: un mixture of experts con un esperto per fonte e un gate che
dà a ogni evento il peso di ciascuna fonte. Gli esperti di persona, fondo e rete sono transformer sulla
storia della propria fonte; il mercato non è un esperto ma entra nella **popolarità** g(c) del
candidato, comune a tutti gli esperti. Codice: `src/pipeline/models/attention_moe.py`, classe
`AttentionMoE`; il tokenizer delle righe e i blocchi sono in `src/pipeline/models/tokens.py`, comuni con
`Attention`, che riceve gli stessi ingressi.

Rispetto ad `Attention` (stessi ingressi, capacità alta, nessuna lettura per fonte) tiene separate le
fonti per poter leggere il gate: più si avvicina al suo NDCG@10, più la lettura dei pesi è credibile.

Principio: **ogni esperto fa una cosa sola**. Persona, fondo e rete confrontano *cosa* si sceglie con
la storia della propria fonte; ciò che sceglierebbe chiunque nel periodo (il candidato da solo e il
mercato) sta in g(c), uguale per tutti gli esperti e fuori dal gate. Niente "con chi": nessun conteggio
di chi ha già investito nell'azienda ([features.md](features.md), B.3). Altrimenti un esperto assorbe il segnale di un altro e il suo
peso nel gate non si legge più.

## Il modello

Per un evento con ingressi del gate x e un candidato c, sulle fonti attive con una storia S ⊆ {persona,
fondo, rete}:

log P(c) = log Σ_{s ∈ S} w_s(x) · P_s(c),  log P_s(c) = log_softmax sui candidati dell'evento di
(s_s(c) + g(c))

d è `d_model` (64); T = 10 è il numero di token di una riga (il [ROW] e le nove celle di un round).

### 1. Righe di celle (`tokens.RoundTokenizer`, `tokens.Cells`)

- **Cosa fa.** Un round (della storia o candidato) è una riga di celle, solo attributi, gli stessi delle
  feature di corrispondenza: categorie (settore, stadio, paese, percorso) e numeri (importo come log1p
  dei milioni, età dell'azienda, team, lo stadio come numero, Angel < Seed < Early < Later, e, solo nella
  storia, gli anni prima del taglio). Ogni cella diventa un token: valore più identità della colonna, il
  *feature tokenizer* di FT-Transformer (Gorishniy et al., 2021). I numeri passano per il *piecewise
  linear encoding* (Gorishniy et al., 2022), con soglie dai quantili del solo addestramento e un vettore
  appreso per il valore mancante. Anche una categoria ha un vettore per il valore mancante, distinto da
  quello di un valore mai visto in addestramento. Nella riga della persona un angel non ha la cella della
  fascia di ruolo: non ha un fondo, e il tipo d'investitore dice già che è un angel. Un token [ROW] e le
  celle della riga si guardano per `row_layers` strati di attenzione (GELU, come il resto del modello),
  comuni a tutti gli esperti.
- **Perché.** Lo stesso tokenizer serve storie e candidati, così stanno nello stesso spazio e il
  confronto campo per campo ha senso. **Niente identificativi degli investitori**: con gli ID l'esperto
  persona potrebbe imparare "scegli dove ha già investito la mia rete" e prendersi il peso della rete.
- **Ingressi e uscite.** Le righe di `RoundTokenizer.encode` (`H_*` le storie, `C_*` i candidati) →
  token (righe × T × d).

### 2. Il candidato: mercato e popolarità g(c) (`tokens.Popularity`)

- **Cosa fa.** Una sola copia delle celle del candidato serve tutti gli esperti. Con il mercato attivo,
  le sue quote m (le colonne `match_market_*`: il logaritmo della quota, tra i round dei 12 mesi prima
  del taglio, di ognuno dei sette valori del candidato) diventano sette celle numeriche, come ogni numero
  dei transformer: PLE (intervalli dai quantili delle quote sui candidati dell'addestramento), proiezione
  8 → d, vettore della colonna. I sette token si sommano al token [ROW] del candidato, solo per g:
  g(c) = MLP d → d → 1 (GELU) di [ROW] + Σ token(m_a), un numero per candidato. Gli esperti leggono il
  [ROW] senza m. Con la PLE una quota estrema (una quota nulla vale circa −9,2) cade nel primo intervallo
  invece di essere moltiplicata così com'è, e ogni attributo ha la sua curva.
- **Perché.** g(c) è la popolarità: quanto il candidato sarebbe scelto da un investitore qualunque del
  periodo, per ciò che è e per il mercato. Non vede né le storie, né la persona. Sta fuori dagli esperti e dal gate ed è la stessa per i tre:
  nessun esperto può prendersi il peso di una fonte imparando la popolarità, e ogni P_s è un modello di
  scelta completo (popolarità più confronto con la storia). Il mercato è ciò che vede ogni investitore
  del trimestre, non una fonte della persona: come esperto si contenderebbe il peso del gate con le fonti
  che hanno una storia; dentro g alza o abbassa gli stessi candidati in ogni esperto, e il gate pesa solo
  persona, fondo e rete. Il mercato entra **solo** in g: se entrasse anche nel q degli esperti, chi segue
  le mode farebbe imparare all'esperto persona «candidato di moda + storia come la sua», e quel
  comportamento del mercato gonfierebbe w_persona. Si perdono gli effetti combinati di moda e storia
  (LightGBM li tiene). Quanto conta il mercato lo dice l'ablazione senza mercato.
- **Ingressi e uscite.** Il token [ROW] del candidato (B × K × d) e `C_mkt` (B × K × 7) → g (B × K); il
  [ROW] prosegue senza m. Senza mercato (ablazione) niente proiezione: g legge il solo [ROW].

### 3. Esperti di storia (`tokens.History`, `tokens.RowColumnBlock`, `tokens.column_readout`)

- **Cosa fa.** Come in TabPFN v2 e TabICL, ogni cella resta un token per tutta la rete. Ogni fonte ha
  `layers` blocchi propri (pre-norm) su [SUM_s] e le sue righe (le più recenti, `features.history`):
  ogni blocco fa l'attenzione sulla **colonna** (ogni cella guarda la stessa colonna degli altri round:
  il settore i settori, il paese i paesi), poi quella sulla **riga** (le celle dello stesso round), poi
  un feed-forward. Niente maschera causale (tutta la storia è prima del taglio) e niente posizione: il
  tempo entra come cella degli anni prima del taglio e come bias appreso per testa sugli anni prima del
  taglio, sommato ai logit di ogni attenzione sulla colonna (come il bias temporale di HSTU e la codifica
  temporale di TIN). La storia è il contesto, i candidati sono le righe di test: ogni cella della copia
  del candidato, dopo un MLP dell'esperto (q), guarda la stessa colonna della storia ([SUM_s] è tra le
  chiavi, così una storia di un round ha sempre un posto dove guardare) e mai gli altri candidati (a).
- **Perché.** Il confronto colonna per colonna è quello delle feature di corrispondenza, imparato; il
  bias sul tempo fa decidere a ogni esperto quanto contano i round vecchi. I candidati guardano la storia
  solo nella cross-attention finale, così non si guardano tra loro.
- **Ingressi e uscite.** I token della storia della fonte (B × L × T × d), gli anni prima del taglio,
  u_s (blocco 5) e la copia del candidato (B × K × (T − 1) × d, senza gli anni prima del taglio) → la
  cross-attention a (B × K × (T − 1) × d).

### 4. La persona in ogni esperto (u_s)

- **Cosa fa.** La riga della persona (le stesse celle della riga della persona di `Attention`: 2
  categoriche e 6 numeriche, gli ingressi del gate) passa per le celle comuni e l'attenzione nella riga
  (blocco 1) **con accese solo le celle della fonte s** (`PERSON_CELLS`):
  - persona: `n_person`, `years_since_last`, `role_group`, `investor_type`;
  - fondo: `n_org`, `org_size`, `org_median_round_amount`, `years_since_last`, `role_group`,
    `investor_type`;
  - rete: `n_network`, `years_since_last`, `role_group`, `investor_type`.

  Il token [ROW] che ne esce è u_s e si somma ai 10 token della riga [SUM_s] dell'esperto s.
- **Perché.** Un esperto legge meglio la sua storia se sa quanto è lunga, quanto è recente e di chi è
  (tipo d'investitore e ruolo): una storia di tre round di un angel non si legge come quella di un fondo
  grande. Solo le celle della sua fonte: un esperto che vedesse la dimensione delle storie delle altre
  fonti potrebbe imparare quando sono deboli e prendersi il loro peso. Il gate continua a vedere i suoi
  ingressi x, invariati.
- **Ingressi e uscite.** `U_cat`, `U_num` (B × 8 celle) → u_s (B × 1 × d).

### 5. Punteggio dell'esperto

- **Cosa fa.** s_s(c) = media_f q_fᵀ a_f(c) / √d, il prodotto scalare per colonna mediato sulle celle del
  candidato; log P_s(c) = log_softmax sui candidati dell'evento di s_s(c) + g(c). È bilineare: la matrice
  W_s è la proiezione d'uscita della cross-attention dell'esperto (a = W_o · media pesata dei valori), quindi
  un'altra matrice dopo di essa si fonderebbe con lei e non aggiungerebbe nulla. Il candidato non ha gli anni
  prima del taglio: q ha [ROW] e 8 celle, e la cross-attention legge le stesse colonne della storia.
- **Perché.** s_s non ha termini del solo candidato: quella parte è g, comune. Così s_s misura solo
  quanto il candidato somiglia alla storia della fonte, e la differenza tra gli esperti è tutta nella
  storia.
- **Ingressi e uscite.** q, a (B × K × (T − 1) × d), g (B × K) → log P_s (B × K × |S|).

### 6. Gate e miscela

- **Cosa fa.** Il gate legge gli ingressi x (`attention_moe.GateInputs`: le tre dimensioni
  delle storie, anni dall'ultimo round, dimensione e importo mediano del fondo con i loro indicatori di
  mancante, standardizzati; tipo d'investitore e fascia di ruolo in one-hot), ma pesa **solo le fonti
  attive con una storia**: w(x) = softmax(W x + b), W di forma (|S| × dim x), che parte uniforme (W = 0,
  b = 0). Una fonte con la storia vuota ha peso 0; se nessuna fonte attiva ha una storia (solo nelle
  ablazioni) restano tutte attive, e ognuna legge solo il suo [SUM_s]. La miscela è log Σ_s w_s P_s.
- **Perché.** Il gate sulle sole caratteristiche della persona dà a ogni evento un peso a priori,
  prima di vedere i candidati.
- **Gate uguale per tutti** (`gate: shared`, la run `AttentionMoE shared gate`): w = softmax(b), gli stessi pesi
  per ogni persona, con la stessa maschera delle storie vuote. È il controllo che dice se i pesi per persona
  servono anche alla previsione o descrivono soltanto le persone.
- **Gate MLP** (`gate: mlp`, una variante, non il default): w(x) = softmax(W2 · GELU(W1 x) + b), uno strato
  nascosto largo `d_model` con il dropout del modello, gli stessi ingressi x, la stessa maschera e le stesse
  regole delle ablazioni (le celle di una fonte tolta escono da x); parte uniforme (W2 = 0, b = 0). Con il gate
  lineare su log(1 + n) l'andamento dei pesi con l'esperienza potrebbe venire in parte dalla forma funzionale;
  il gate MLP non la impone. Un controllo sulla validazione di W1, non una scelta: il gate resta lineare.
- **Gate sulla riga della persona** (`gate: row`, una variante, non il default): w = softmax(W u + b), u il token
  [ROW] della riga della persona dopo l'attenzione dentro la riga, con **tutte** le celle accese (quelle delle
  fonti tolte in un'ablazione spente, `models.base.SOURCE_CELLS`): la stessa rappresentazione della persona
  dell'Attention, ottenuta con un passaggio in più della riga negli stessi strati condivisi (non gli u_s degli
  esperti, che hanno accese solo le celle della loro fonte). W (d_model × |S|) parte da zero (pesi uguali);
  il gradiente del gate passa negli strati condivisi. Vede solo i descrittori della persona, mai storie o candidati.
- **Responsabilità a posteriori.** Per ogni scelta c* di ogni evento valutato, `responsibilities.parquet`
  (`AttentionMoE.responsibilities`) salva log P_s(c*) di ogni esperto (le altre scelte dell'evento tolte, come
  nell'addestramento) e i pesi w_s, null per le fonti senza storia o non attive: la responsabilità di s è
  ρ_s = w_s P_s(c*) / Σ_s' w_s' P_s'(c*), il peso dopo aver visto la scelta, da leggere accanto a quello a priori.
- **Ingressi e uscite.** `G_x` (B × dim x), `G_mask` (B × |S|) → log w (B × |S|); con log P_s → log P(c)
  (B × K).

## Stima

- **Riscaldamento** (`warmup_epochs`): ogni esperto da solo con la sua cross-entropy, g compreso, sugli
  eventi in cui la sua fonte ha una storia. Evita il collasso, cioè che l'esperto favorito
  dall'inizializzazione si prenda tutte le responsabilità.
- **Un esempio per scelta:** con più scelte nell'evento, ognuna è un positivo da solo contro i negativi;
  le altre scelte dell'evento si tolgono dai candidati (né positivi né negativi). Ogni esempio pesa
  1/n, così ogni evento pesa 1, come nella valutazione e in LightGBM. La miscela è **per scelta**:
  ogni investimento può seguire una fonte diversa (log Σ_s w_s P_s(c) per ogni scelta c, non
  log Σ_s w_s Π_c P_s(c) con una fonte per tutto l'evento), quindi w_s si legge come la quota delle
  scelte che segue la fonte s.
- **Insieme:** −log Σ_s w_s P_s(scelto) più il weight decay di AdamW. Niente loss di bilanciamento
  del gate: i pesi sono la risposta. Sui logit del gate il gradiente è w_s − r_es; quello di ogni
  esperto è pesato dalla sua responsabilità r_es; g riceve il gradiente di tutti gli esperti.
- **Epoche** (come `Attention`): il numero di epoche congiunte (al massimo `max_epochs`) si sceglie
  con l'NDCG@10 sugli ultimi `early_stopping_quarters` trimestri dell'addestramento, allenando sugli altri. Poi si
  riallena da capo su tutto l'addestramento per quel numero, riscaldamento compreso. La validazione
  non si vede mai.
- **Candidati e calcolo:** quelli di `candidates.train_sampler`; una run per seme di `seeds.models`; GPU se c'è.
- **Ablazioni** (`active_sources`): senza una fonte con una storia sparisce il suo esperto, le sue celle della persona si spengono in ogni u_s e escono da x (`SOURCE_CELLS`:
  la regola in [features.md](features.md), uguale per i tre modelli); senza mercato niente m in g. Con il solo mercato attivo
  il modello non ha esperti e `fit` si ferma con un errore.

## Uscite

- `fit`, `score` (log P(c) della miscela).
- `source_weights`: i pesi w_s(x), colonne `w_person`, `w_org`, `w_network`.
- `alone(data)`: per ogni esperto, sugli eventi in cui la sua fonte ha una storia, l'AUC di g(c) da sola
  e dell'esperto da solo (s_s + g). Va riportata accanto ai pesi: il peso di un esperto che supera g di
  poco non si interpreta.
- `placebo(data, fonte)`: AUC dell'esperto da solo con le storie vere e con le storie mescolate tra
  gli eventi dello stesso trimestre che ne hanno una. Se il calo è piccolo, l'esperto legge il
  candidato e non la storia, e il suo peso non si interpreta. Con la storia si spostano le celle di u_s
  che la descrivono (`shuffle_history`: `n_s`, e per il fondo anche `org_size` e importo mediano), così
  l'esperto non legge mai una storia con la dimensione di un'altra. Il resto di u_s (tipo d'investitore,
  fascia di ruolo, anni dall'ultimo round), e g restano quelli
  dell'evento: il calo misura solo la storia.
- Il tracciamento W&B registra i pesi medi del gate per tipo d'investitore (`tracking.gate_tables`). Ogni run salva in `results/` anche i pesi per evento (`weights.parquet`) e l'AUC di g da sola e di ogni esperto da solo (`alone.parquet`) e di ogni esperto con le storie della sua fonte mescolate (`placebo.parquet`), da leggere accanto ai pesi, e le responsabilità a posteriori di ogni scelta (`responsibilities.parquet`) (`experiments.execute`).

## Controlli da riportare

1. **Placebo per fonte** (`placebo`), per ogni esperto.
2. **Ablazione contro gate:** il calo di AUC togliendo una fonte (il blocco `rq2` di `sweeps.experiments.blocks`),
   confrontato con il suo peso medio. Il calo di AUC misura quanto la fonte serve; i pesi sono la
   lettura per persona. Il mercato ha solo il calo di AUC. Gruppi, placebo e ablazioni in AUC, la metrica
   della RQ2 (D3).
3. **Stabilità tra semi** (`analysis.weight_stability`): per ogni coppia di semi e fonte, la correlazione dei pesi
   evento per evento e la differenza media, sugli eventi in cui la fonte ha una storia. Pesi che cambiano con il
   seme descriverebbero l'inizializzazione, non i dati.
4. **Gate uguale per tutti** (blocco `robustness`): AttentionMoE − `AttentionMoE shared gate`, appaiata. Se è zero,
   i pesi per persona non migliorano la previsione e si leggono solo come descrizione.

## Test

`tests/test_attention_moe.py`, su `make_random_tables`:
- una posizione per evento; punteggi finiti per ogni candidato; `score` uguale con e senza le
  etichette;
- pesi e responsabilità che sommano a 1 sulle tre fonti, con peso 0 per le fonti con storia vuota e per
  quelle inattive;
- con una sola fonte, la miscela coincide con l'esperto;
- niente esperto mercato: il gate ha una riga per fonte con una storia, niente `w_market`, e con il
  solo mercato `fit` si ferma;
- g è uno solo per i tre esperti e cambia con il mercato, mai con le storie o la
  persona; il q degli esperti non cambia con il mercato; senza mercato non c'è la proiezione;
- ogni cella numerica della riga della persona cambia solo gli esperti che la leggono (`n_person` la
  persona, `n_org`, `org_size`, `org_median_round_amount` il fondo, `n_network` la rete,
  `years_since_last` tutti), le categoriche tutti;
- nessun array di investitori né conteggio di chi ha già investito nell'azienda;
- cambiare un candidato non cambia i punteggi degli altri (i candidati non si guardano tra loro);
- stesso seme, stesse posizioni;
- placebo: sui dati sintetici, dove ogni persona ha un gruppo preferito, l'AUC dell'esperto persona
  scende con le storie mescolate;

## Scelte aperte

- Punteggio dell'esperto bilineare senza termine del solo candidato, con la popolarità g(c) fuori e
  comune: lettura del gate contro capacità.
- Mercato dentro g(c) invece che un esperto con un peso nel gate: il gate non dice quanto conta il
  mercato, lo dice l'ablazione.
- La riga della persona in ogni esperto con le sole celle della sua fonte; il gate solo sulle
  caratteristiche x (un peso a priori, prima di vedere i candidati).
- Encoder separati per fonte invece che condivisi.
- Candidati che guardano la storia solo nella cross-attention finale, non in ogni blocco.
- Valori categorici rari: un'eventuale soglia sotto cui un valore diventa "altro".
- Si implementano solo queste scelte: le alternative (MLP al posto del bilineare, celle degli
  investitori, gate con i riassunti) non sono opzioni del codice, per non moltiplicare gli esperimenti.

## Riferimenti

- Celle come token: Gorishniy et al., *Revisiting Deep Learning Models for Tabular Data*, NeurIPS
  2021. PLE: Gorishniy, Rubachev, Babenko, *On Embeddings for Numerical Features in Tabular Deep
  Learning*, NeurIPS 2022. Embedding delle categoriche: Guo, Berkhahn, *Entity Embeddings of
  Categorical Variables*, arXiv 2016.
- Riga poi sequenza: Padhi et al., *Tabular Transformers for Modeling Multivariate Time Series*,
  ICASSP 2021. Pre-norm: Xiong et al., *On Layer Normalization in the Transformer Architecture*,
  ICML 2020.
- Attenzione alternata su riga e colonna, storia come contesto: Hollmann et al., *Accurate predictions on
  small data with a tabular foundation model* (TabPFN v2), Nature 2025; Qu et al., *TabICL*, ICML 2025.
- Tempo come bias nei logit: Zhai et al. (HSTU, sotto); Zhou et al., *Temporal Interest Network for User
  Response Prediction*, WWW 2024.
- Sequenze: Kang, McAuley, *Self-Attentive Sequential Recommendation*, ICDM 2018; Li, Wang, McAuley,
  *Time Interval Aware Self-Attention for Sequential Recommendation*, WSDM 2020; Klenitskiy, Vasilev,
  *Turning Dross Into Gold Loss: is BERT4Rec really better than SASRec?*, RecSys 2023; Zhai et al.,
  *Actions Speak Louder than Words* (HSTU), ICML 2024.
- Candidato come query: Zhou et al., *Deep Interest Network for Click-Through Rate Prediction*, KDD
  2018.
- Mixture of experts: Jacobs et al., *Adaptive Mixtures of Local Experts*, 1991; Jordan, Jacobs,
  *Hierarchical Mixtures of Experts and the EM Algorithm*, 1994; Shazeer et al., *Outrageously Large
  Neural Networks*, ICLR 2017 (la loss di bilanciamento, non usata).
- Scelta discreta: McFadden, *Conditional Logit Analysis of Qualitative Choice Behavior*, 1974;
  Greene, Hensher, *A latent class model for discrete choice analysis*, Transportation Research B 2003.
- Valutazione su candidati campionati: Krichene, Rendle, *On Sampled Metrics for Item
  Recommendation*, KDD 2020.
- Interpretazione: Jain, Wallace, *Attention is not Explanation*, NAACL 2019; Geirhos et al.,
  *Shortcut Learning in Deep Neural Networks*, Nature Machine Intelligence 2020.
