# AttentionMoE

Lo stesso schema del [MoE](moe.md), un esperto per fonte e un gate, ma gli esperti di persona,
fondo e rete sono transformer sulla storia della propria fonte invece di combinazioni lineari di
colonne di corrispondenza. Codice: `src/pipeline/models/attention_moe.py`, classe `AttentionMoE`; il
tokenizer delle righe e i blocchi sono in `src/pipeline/models/tokens.py`, comuni con `Attention`, che riceve
gli stessi ingressi.

Sta tra il MoE (lettura chiara, capacità lineare) e `Attention` (capacità alta, nessuna lettura per
fonte). Se si avvicina all'MRR di `Attention` con pesi del gate coerenti con quelli del MoE, la
lettura dei pesi è più credibile.

Principio: **ogni esperto fa una cosa sola**. Persona, fondo e rete confrontano *cosa* si sceglie con
la storia della propria fonte; il mercato segue le tendenze del periodo; "con chi" entra solo
nell'esperto a cui appartiene. Altrimenti un esperto assorbe il segnale di un altro e il suo peso nel
gate non si legge più.

## Il modello

Per un evento con ingressi del gate x e un candidato c:

log P(c) = logsumexp_s ( log w_s(x) + log P_s(c) ),  P_s = softmax sui candidati dell'evento di s_s(c)

- **Righe.** Un round (della storia o candidato) è una riga di celle, solo attributi, gli stessi
  delle feature di corrispondenza:
  - categorie: settore, stadio, paese, percorso;
  - numeri: importo (log1p dei milioni), età dell'azienda, team, lo stadio come numero (Angel < Seed <
    Early < Later, l'ordine di `pitchbook.round_types`) e, solo nella storia, gli anni prima del
    taglio.

  Ogni cella diventa un token: valore più identità della colonna, il *feature tokenizer* di
  FT-Transformer (Gorishniy et al., 2021). I numeri passano per il *piecewise linear encoding*
  (Gorishniy et al., 2022), con soglie dai quantili del solo addestramento e un vettore appreso per
  il valore mancante. Un token [ROW] riassume la riga con `row_layers` strati di attenzione. Lo
  stesso tokenizer serve storie e candidati, così stanno nello stesso spazio.
- **Niente identificativi degli investitori.** Con gli ID l'esperto persona potrebbe imparare
  "scegli dove ha già investito la mia rete" e prendersi il peso della rete.
- **Esperti di storia (persona, fondo, rete).** Come in TabPFN v2 e TabICL, ogni cella resta un token
  per tutta la rete:
  - prima le celle di un round si guardano tra loro (`row_layers`, comune a tutti gli esperti);
  - poi ogni fonte ha `layers` blocchi propri (pre-norm) su [SUM_s] e le sue righe (le più
    recenti, `features.history`). Ogni blocco fa l'attenzione sulla **colonna** (ogni cella guarda la stessa colonna degli altri
    round: il settore i settori, il paese i paesi), poi quella sulla **riga** (le celle dello stesso round),
    poi un feed-forward;
  - niente maschera causale: tutta la storia è prima del taglio;
  - niente posizione. Il tempo entra due volte: come cella degli anni prima del taglio, e come bias appreso
    per testa sugli anni prima del taglio, sommato ai logit di ogni attenzione sulla colonna (come il bias
    temporale di HSTU e la codifica temporale di TIN). Così ogni esperto impara quanto contano i round
    vecchi.

  La storia è il contesto, i candidati sono le righe di test. Ogni cella del candidato, dopo un MLP
  dell'esperto, guarda la stessa colonna della storia ([SUM_s] è tra le chiavi, così una storia di un round
  ha sempre un posto dove guardare) e mai gli altri candidati. Il punteggio è bilineare per colonna e
  mediato sulle celle del candidato, s_s(c) = media_f c̃_fᵀ W_s a_f(c) / √d: è il confronto campo per campo
  delle feature di corrispondenza, imparato. I candidati guardano la storia solo in questa lettura, e il
  punteggio non ha termini del solo candidato: uno così imparerebbe la popolarità invece di leggere la
  storia.
- **Rete e fondo: chi ha già investito.** L'esperto rete vede anche quanti co-investitori abituali della
  persona hanno già investito nell'azienda candidata prima del taglio (`prior_network`), l'esperto fondo
  quanti co-investitori abituali del fondo al taglio (`prior_org`; [features.md](features.md), B.3): log1p
  del conteggio, PLE. Ognuno entra solo nella copia del candidato del suo esperto, sommato al vettore della
  riga.
  - Il fondo stesso e la persona non hanno un conteggio: le aziende del loro portafoglio non sono candidati
    ([design.md](design.md), passaggio 3), quindi varrebbe sempre 0.
- **Esperto di mercato.** È lineare sulle colonne `match_market_*` (il logaritmo della quota, tra i round
  del mercato, di ogni valore del candidato), s_M(c) = Σ_j θ_j m_j(c), con θ libero di segno e che parte
  da 0 (nessuna preferenza). Un θ_j positivo segue ciò che è frequente nel mercato ora, uno negativo lo
  evita (anti-moda): il peso del mercato nel gate si legge insieme ai segni dei θ. Il weight decay tira i
  θ verso 0. Lineare: un mercato flessibile imparerebbe il gusto medio degli investitori
  dell'addestramento e toglierebbe peso alle fonti con una storia.
- **Gate.** È quello del MoE: stessi ingressi (`moe.GateInputs`) e stesse maschere. Una fonte con la
  storia vuota ha peso 0; un evento senza fonti attive non vuote le tiene tutte.
  w(x) = softmax(W x + b), che parte uniforme (W = 0, b = 0).

## Stima

- **Riscaldamento** (`warmup_epochs`): ogni esperto da solo con la sua cross-entropy, sugli eventi in
  cui la sua fonte ha una storia (il mercato su tutti). Evita il collasso, cioè che l'esperto
  favorito dall'inizializzazione si prenda tutte le responsabilità.
- **Un esempio per scelta:** con più scelte nell'evento, ognuna è un positivo da solo contro i negativi;
  le altre scelte dell'evento si tolgono dai candidati (né positivi né negativi).
- **Insieme:** −log Σ_s w_s P_s(scelto) più il weight decay di AdamW. Niente loss di bilanciamento
  del gate: i pesi sono la risposta. Sui logit del gate il gradiente è w_s − r_es; quello di ogni
  esperto è pesato dalla sua responsabilità r_es.
- **Epoche** (come `Attention`): il numero di epoche congiunte (al massimo `max_epochs`) si sceglie
  sugli ultimi `early_stopping_quarters` trimestri dell'addestramento, allenando sugli altri. Poi si
  riallena da capo su tutto l'addestramento per quel numero, riscaldamento compreso. La validazione
  non si vede mai.
- **Candidati e calcolo:** quelli di `candidates.train_sampler`; una run per seme di `seeds.models`; GPU se c'è.

## Uscite

- `fit`, `score` (log P(c) della miscela).
- `source_weights`: i pesi w_s(x).
- `responsibilities`: le responsabilità a posteriori, una riga per scelta; usano il round scelto, quindi solo per
  l'analisi.
- `expert_scores(data, fonte)`: log P_s(c) del singolo esperto.
- `attribute_weights`: i θ del mercato, nella stessa forma del MoE, così il tracciamento W&B li
  registra come per il MoE.
- `placebo(data, fonte)`: MRR dell'esperto da solo con le storie vere e con le storie mescolate tra
  gli eventi dello stesso trimestre che ne hanno una. Se il calo è piccolo, l'esperto legge il
  candidato e non la storia, e il suo peso non si interpreta. Per rete e fondo i conteggi
  `prior_network` e `prior_org` restano quelli dell'evento: il calo misura solo la storia.

## Controlli da riportare

1. **Placebo per fonte** (`placebo`), per ogni esperto.
2. **Coerenza con il MoE:** correlazione tra i pesi del gate di AttentionMoE e MoE, per evento e per
   gruppo (`evaluation.groups`: tipo d'investitore, fascia di storia, angel), sulla stessa finestra.
3. **Ablazione contro gate:** il calo di MRR togliendo una fonte (le fonti di `sweeps.experiments.ablations`),
   confrontato con il suo peso medio. Il calo di MRR misura quanto la fonte serve; i pesi sono la
   lettura per persona.

Che `prior_network` e `prior_org` usino solo round dell'azienda con data < `cut` è un test
(`tests/test_attention_moe.py`, `tests/test_histories.py`).

## Test

`tests/test_attention_moe.py`, su `make_random_tables`:
- una posizione per evento; punteggi finiti per ogni candidato; `score` uguale con e senza le
  etichette;
- pesi e responsabilità che sommano a 1, con peso 0 per le fonti con storia vuota e per quelle
  inattive;
- con una sola fonte, la miscela coincide con l'esperto;
- un θ del mercato per colonna;
- nessun array di investitori; `prior_network` cambia solo l'esperto rete, `prior_org` solo l'esperto fondo;
- cambiare un candidato non cambia i punteggi degli altri (i candidati non si guardano tra loro);
- stesso seme, stesse posizioni;
- placebo: sui dati sintetici, dove ogni persona ha un gruppo preferito, l'MRR dell'esperto persona
  scende con le storie mescolate;
- `prior_network` conta solo i round prima del taglio; `prior_org` (`tests/test_histories.py`) conta i
  co-investitori del fondo prima del taglio, mai il fondo stesso, 0 senza fondo.

## Scelte aperte

- Punteggio bilineare senza termine del solo candidato invece di un MLP: lettura del gate contro
  capacità.
- Investitori solo come indicatore della rete invece che come ID.
- Mercato lineare con θ libero di segno invece di un MLP (o di θ ≥ 0, che vieterebbe l'anti-moda).
- Gate solo sulle caratteristiche x, per la confrontabilità con il MoE.
- Encoder separati per fonte invece che condivisi.
- Candidati che guardano la storia solo nella lettura finale, non in ogni blocco: il punteggio resta senza
  termini del solo candidato.
- Valori categorici rari: un'eventuale soglia sotto cui un valore diventa "altro".
- Si implementano solo queste scelte: le alternative (MLP, celle degli investitori, gate con i
  riassunti) non sono opzioni del codice, per non moltiplicare gli esperimenti.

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
