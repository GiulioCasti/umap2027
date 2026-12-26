# Contesto per scrivere l'articolo

Il punto d'ingresso per chi scrive l'articolo UMAP 2027: che cosa dice il paper, che cosa è deciso, quali numeri
esistono e dove si trovano, che cosa non va scritto. Rimanda ai documenti del codice per i dettagli. Se questo file
e un documento più vecchio non concordano, vale questo file; se questo file e il codice non concordano, vale il codice
(e questo file va corretto).

Stato: **24 dicembre 2026**. Ricerca degli iperparametri finita, parametri in `config/pipeline.yaml`; tetto delle
storie e test non ancora lanciati, quindi **nessun risultato
finale esiste ancora**: nel testo servono segnaposto.

## 1. Dove e come si scrive

- **Overleaf**, LaTeX in inglese. Nessuna bozza locale: la cartella `paper/` contiene solo `old_paper/` (il paper
  precedente del gruppo, *The Future Is Not a Feature*, sullo stesso dataset: da citare in terza persona).
- **Regole della call** (https://um.org/umap2027/call-for-full-and-short-paper/):
  `\documentclass[sigconf,review,anonymous]{acmart}`; long paper di **8 pagine appendici comprese**, riferimenti
  esclusi (fino a 2 pagine in più); double-blind (autocitazioni in terza persona, codice su un repository anonimo);
  l'uso di strumenti di AI nel disegno, nei dati, nel codice o nell'analisi va descritto nella sezione dei metodi;
  **riferimenti inventati = desk reject**: ogni citazione va verificata. Abstract 22 gennaio 2027, paper 29 gennaio
  2027 (AoE).
- **Stile:** prima una versione completa e precisa, poi si taglia. Ogni scelta con il suo perché. Numeri solo da
  `results/`, dal notebook `02_modelli` o da questo file, mai stimati a memoria. Nel testo nessun riferimento a
  conversazioni o alla storia dello sviluppo.
- **Nomi:** la baseline con il solo mercato si chiama *LightGBM without history* (mai "candidate only").

## 2. La tesi

**Filo.** Chi investe in un contesto professionale non decide da solo: ha una storia propria, un **fondo** che
rappresenta e una **rete** di co-investitori abituali. Le preferenze di chi deve rappresentare il modello dell'utente?
Il tema è il *user modeling* da contesti diversi (proprio, organizzativo, sociale), con pesi leggibili per persona.

**Compito.** Per ogni persona e trimestre in cui fa almeno un nuovo investimento (un **evento**), il modello ordina
tutti i round VC del trimestre (1.800–3.700 candidati) usando le storie di quattro **fonti**: persona, fondo, rete,
mercato. Le scelte del trimestre sono i positivi.

**Content-based, item zero-shot.** Nessun modello usa l'identità di aziende o investitori: né ID, né conteggi di
chi ha già investito nell'azienda, né co-occorrenze. Candidati e storie entrano solo come **attributi dei round**
(settore, stadio, paese, importo, età dell'azienda, percorso di finanziamento, dimensione del team). Motivi da
scrivere:
- quasi metà delle aziende scelte non ha round prima del taglio: per un modello a ID sono item nuovi (cold start);
- un round si sceglie una volta sola: l'item non si ripete, quindi il collaborative filtering classico non si applica;
- fondo e rete usano le scelte di altri, ma solo come profilo di contenuto, mai per identità: restano content-based.

I conteggi d'accesso (quanti co-investitori abituali avevano già investito nell'azienda candidata) sono stati
**tolti** perché collaborativi. Toglierli è costato tra il 3 e il 5% di NDCG@10 sulla validazione, senza cambiare
l'ordine dei modelli (sezione 8). Le misure di quanto separavano: [features.md](features.md), B.3.

## 3. Domande di ricerca (fissate prima del test)

- **RQ1, segnali.** Le storie contengono segnali sul prossimo investimento? Confronto principale: LightGBM − LightGBM
  without history (NDCG@10). Poi AttentionMoE − LightGBM e Attention − AttentionMoE. Ogni esperto da solo contro la
  popolarità del round, e il placebo.
- **RQ2, peso delle fonti.** Quanto contano persona, fondo e rete? Pesi del gate dell'AttentionMoE e ablazioni (calo
  di AUC togliendo una fonte) di AttentionMoE e LightGBM. Si legge su tutti gli eventi **e tra chi ha un fondo con una
  storia**: "persona o fondo" ha senso solo dove ci sono tutte e due.
- **RQ3, per chi cambia.** Quando il fondo prende il posto della storia della persona? Nessuna run in più: le run di
  RQ1 e RQ2 lette per fascia d'esperienza, solo tra chi ha un fondo con una storia.
  - **Ipotesi:** chi ha 1 round alle spalle segue il fondo più di chi ne ha 10 o più.
  - **Misure:** differenza "1" − "10+" del peso del fondo nel gate e dell'AUC persa senza il fondo (AttentionMoE;
    LightGBM come verifica senza gate). Bootstrap per persona, t-test raggruppato per persona, Holm sulle 6
    differenze.
  - **Confermata** se peso e AUC persa dell'AttentionMoE sono sopra lo zero in W1 e W2 (p corretto < 0,05). Se cresce
    solo il peso: si dice come il modello distribuisce l'attenzione, non che il fondo serva di più. Altrimenti: non
    confermata, e si scrive così.
  - **Formulazione:** descrittiva. Con 1 round l'esperto della persona ha poco da leggere, quindi scrivere "la storia
    del fondo descrive meglio le loro scelte", non "seguono il fondo" come comportamento.
  - **Origine dell'ipotesi:** i risultati provvisori sulla validazione di W1 e W2. La conferma più pulita è il test di
    W2 (2024–25), che nessuna scelta ha mai visto.
- **Robustezza:** AttentionMoE diviso per angel; AttentionMoE con un gate uguale per tutti; test senza riaddestramento.

Scartate, da non scrivere come contributi: chi cambia fondo (mover contro stayer, troppo pochi dati); LLM o personas
testuali (dati PitchBook non inviabili a servizi esterni); testo delle aziende (fotografia del 2024–25).

## 4. Dati

Estrazione **PitchBook**: 134.355 aziende europee con persone, investitori, fondi e deal collegati. Licenza: i dati non
si ridistribuiscono (né grezzi né elaborati); la pipeline lavora su uno schema comune che non dipende da PitchBook
(un adattatore per dataset). Tabelle: [dati.md](dati.md); regole: [design.md](design.md).

- **Round:** VC completati e datati (Angel, Seed, Early, Later). Fuori dagli eventi e dai candidati i round datati al
  1° gennaio o con la data riparata (trimestre ignoto), che restano nelle storie.
- **Scelta:** un nuovo investimento persona → azienda (né la persona né l'entità che rappresenta, né il suo fondo al
  taglio, vi avevano investito prima). Niente follow-on.
- **Evento:** una persona in un trimestre con almeno una scelta; tutte le scelte del trimestre sono positivi della
  stessa lista. Serve almeno un round nei 3 anni prima (`min_history: 1`).
- **Taglio (`cut`):** il primo giorno del trimestre. Tutto ciò che un modello vede ha data precedente; i controlli di
  leakage girano a ogni run.
- **Candidati:** tutti i round del trimestre, completati e non completati (falliti, rimandati, in corso: sempre
  negativi, circa lo 0,6%); fuori il portafoglio della persona e del suo fondo al taglio e gli altri round di
  un'azienda scelta nello stesso trimestre. In addestramento 1.000 candidati per evento (le scelte più negativi
  uniformi).
- **Fonti** (storie con data < `cut`):

  | Fonte | Storia |
  |---|---|
  | persona | i suoi round |
  | fondo | i round del fondo della persona al taglio, senza i suoi |
  | rete | i round dei co-investitori abituali (almeno 2 round in comune nei 3 anni prima), senza i suoi |
  | mercato | tutti i round dei 12 mesi prima; entra solo nella popolarità del candidato |

  I modelli leggono al più gli N round più recenti di ogni storia (N comune a fonti, modelli e finestre, scelto dopo
  la ricerca tra 64, 128 e 256; regola in [design.md](design.md), passaggio 4). La rete è a livello di investitori,
  non di persone: PitchBook conosce il referente di un investitore solo per circa il 38% delle partecipazioni.

- **Finestre** (test = la finestra; validazione = l'anno prima; addestramento = i 5 anni prima):

  | Finestra | Split | Trimestri | Eventi | Persone | Scelte | Eventi con più scelte | Angel | Con un fondo al taglio |
  |---|---|---|---|---|---|---|---|---|
  | W1 | train | 2016–2020 | 11.863 | 5.312 | 14.092 | 13,5% | 30,7% | 69,3% |
  | W1 | val | 2021 | 4.456 | 3.268 | 5.515 | 15,7% | 34,4% | 65,6% |
  | W1 | test | 2022–2023 | 7.791 | 4.988 | 9.236 | 12,7% | 33,9% | 66,1% |
  | W2 | train | 2018–2022 | 17.230 | 7.640 | 20.732 | 14,1% | 32,8% | 67,2% |
  | W2 | val | 2023 | 3.160 | 2.559 | 3.658 | 10,8% | 30,6% | 69,4% |
  | W2 | test | 2024 – 2° trim. 2025 | 3.938 | 2.888 | 4.526 | 10,0% | 27,8% | 72,2% |

  Calcolato dalle tabelle comuni (chiave `c394434a0e2f`). "Angel" = tipo d'investitore al taglio `Angel
  (individual)`; mediana dei round passati 3 (W2 test e val: 4). Tipi d'investitore su tutti gli eventi: Venture
  Capital 24.796, Angel 15.543, Corporate 3.030, Private Equity 2.385, Other 1.672, Accelerator 666, Public Investor 346.
  Prima del test ogni modello si **riaddestra su train + validazione**.

## 5. Modelli

Tutti ricevono gli stessi ingressi; differiscono nell'architettura. Dettagli: [attention_moe.md](attention_moe.md),
[features.md](features.md), [design.md](design.md) passaggio 7.

| Modello | Cos'è | Ruolo |
|---|---|---|
| Random | punteggio casuale | riferimento |
| LightGBM without history | LightGBM LambdaRank con il solo mercato, il candidato da solo e la descrizione della persona | popolarità; la differenza con LightGBM viene solo dalle storie |
| LightGBM | LambdaRank su 44 colonne: corrispondenza candidato–storia per fonte e attributo, caratteristiche della persona, candidato da solo | il tetto tabellare |
| AttentionMoE | un esperto transformer per fonte (persona, fondo, rete) sulla storia, round come righe di celle; popolarità g(c) del candidato comune (il mercato entra solo lì); un gate sulle caratteristiche della persona dà i pesi delle fonti | il modello da cui si leggono i pesi |
| Attention | stessi ingressi e stessi blocchi, ma un contesto unico per tutte le fonti e un punteggio libero | quanto costa leggere i pesi: Attention − AttentionMoE |
| AttentionMoE split | una copia per gli angel e una per gli altri | robustezza |
| AttentionMoE shared gate | gli stessi pesi delle fonti per tutti | i pesi per persona servono alla previsione? |

Punti da spiegare: il gate pesa solo le fonti con una storia (peso 0 se vuota); il mercato non ha un peso nel gate
(quanto conta lo dice la sua ablazione); ogni scelta è una miscela (w_s si legge come la quota delle scelte che segue
la fonte s); riscaldamento degli esperti per evitare il collasso; epoche scelte sugli ultimi trimestri
dell'addestramento, mai sulla validazione.

## 6. Valutazione

- **Metriche per evento**, poi media sugli eventi (ognuno con peso 1). Principale **NDCG@10**; anche HR@k, MRR, AUC
  (la metrica delle ablazioni e della RQ2-RQ3), HR@1% e Recall@1% (non dipendono dalla lunghezza della lista).
- **Tutti i candidati del trimestre**, gli stessi per ogni modello: niente metriche su candidati campionati.
- **Incertezza:** bootstrap a cluster per persona; confronti appaiati con intervallo al 95% e t-test appaiato con
  errori raggruppati per persona; Holm dentro ogni famiglia (stessa domanda e metrica, W1 e W2 insieme).
- **Semi:** ogni modello, il casuale compreso, gira con 3 semi (0, 1, 2); metriche mediate sui semi per evento, poi il
  bootstrap. La deviazione standard dell'NDCG@10 tra semi (0,001–0,003) è vicina alle differenze più piccole tra i
  modelli.
- **Iperparametri:** ricerca bayesiana (W&B), **30 punti per ogni modello**, solo sulla validazione di W1, con un seme
  fisso diverso da quelli del test; il punto con l'NDCG@10 più alto. W2 usa la stessa configurazione senza
  ritocchi: è una replica temporale a configurazione congelata. Spazi: LightGBM alberi, foglie, learning rate, righe
  minime per foglia, `feature_fraction`, `lambda_l2`, obiettivo; i due transformer lo stesso spazio (`d_model` 32–128,
  1–3 livelli, learning rate, dropout 0–0,5, weight decay). Batch, teste e livelli dentro il round fissi e uguali.
- **Riaddestramento:** il risultato principale è con i modelli riaddestrati su train + validazione; controllo senza
  riaddestramento (`test_train_only`) deciso prima di aprire il test.
- **Pesi del gate,** sempre insieme a: ablazioni, esperto da solo contro g, placebo (storie mescolate tra eventi dello
  stesso trimestre), stabilità tra semi, gate uguale per tutti. Da soli non sono una spiegazione.

## 7. Esperimenti del test

Blocchi in `config/pipeline.yaml` (`sweeps.experiments.blocks`), W1 e W2, 3 semi:
- `rq1`: Random, LightGBM without history, LightGBM, AttentionMoE, Attention;
- `rq2`: le ablazioni senza persona, senza fondo, senza rete, senza mercato, di AttentionMoE e LightGBM;
- `robustness`: AttentionMoE split, AttentionMoE shared gate;
- `test_train_only`: LightGBM, AttentionMoE, Attention addestrati senza la validazione.

Risultati, quando ci saranno: `results/test/summary.csv`, tabelle e figure da `notebooks/02_modelli.ipynb` con
`FASE = "test"`, figure in `results/test/figures/`, tutti i confronti con p e p di Holm in
`results/test/figures/tests.csv`. Fino ad allora: segnaposto.

## 8. Numeri che esistono già (solo validazione, non sono risultati)

Servono a sapere cosa aspettarsi e a scrivere i segnaposto; **non vanno nel paper come risultati**.

**Ricerca degli iperparametri** (validazione di W1, finita il 24 dicembre, 30 punti per modello, nessuno fallito):

| Modello | Miglior NDCG@10 | HR@10 | MRR | AUC | Configurazione scelta |
|---|---|---|---|---|---|
| LightGBM | 0,0823 | 0,179 | 0,080 | 0,914 | 28 foglie, 722 alberi, lr 0,024, `min_data_in_leaf` 4.903, `feature_fraction` 0,52, `lambda_l2` 1,0, `lambdarank` |
| Attention | 0,0985 | 0,206 | 0,095 | 0,922 | `d_model` 32, 3 livelli, dropout 0,06, lr 0,0014, weight decay 0,039; 14 epoche |
| AttentionMoE | 0,0930 | 0,197 | 0,089 | 0,919 | `d_model` 64, 1 livello, dropout 0,25, lr 0,0018, weight decay 0,087; 14 epoche congiunte |

Errore standard dell'NDCG@10 circa 0,0035. Il casuale vale circa 0,001: i modelli sono circa 75 volte il caso.
Plateau: configurazioni molto diverse stanno entro un errore standard dalla migliore (Attention: 0,0985 con 32 × 3
livelli, 0,0983 con 128 × 1; AttentionMoE: i primi tre entro 0,0005). Le epoche scelte (14 su 20) non toccano il
massimo.

**Indicazioni dai risultati provvisori di dicembre** (validazione, una configurazione più vecchia, con i conteggi
d'accesso: solo la direzione conta): le storie aggiungono molto alla popolarità (LightGBM − without history circa +0,08
/ +0,10 di NDCG@10 su W1 / W2); AttentionMoE supera LightGBM di circa 0,01; la persona è la fonte che pesa di più su
tutti gli eventi, ma tra chi ha un fondo con una storia persona e fondo contano quasi uguale; il peso del fondo scende
con l'esperienza (da circa 0,53 con 1 round a circa 0,19 con 10 o più). Fonte: `../docs/DECISIONI.md`, punto 44.

**Controllo sulla forma del gate** (validazione di W1, configurazione attuale, un seme, tetto 128; resoconto sul
server in `results/variants/gate_report.md`). Stessi iperparametri, tre gate: lineare (quello del paper), MLP con
uno strato nascosto, lineare sul token [ROW] della riga della persona (`gate: row`).

| Gate | NDCG@10 | AUC | Pesi persona / fondo / rete (tutti) | Chi ha un fondo con storia | Peso del fondo: 1 round → 10+ |
|---|---|---|---|---|---|
| lineare | 0,0900 | 0,919 | 0,745 / 0,221 / 0,033 | 0,613 / 0,370 / 0,018 | 0,513 → 0,147 |
| MLP | 0,0923 | 0,920 | 0,751 / 0,229 / 0,020 | 0,605 / 0,381 / 0,014 | 0,540 → 0,143 |
| row | 0,0946 | 0,922 | 0,787 / 0,199 / 0,015 | 0,660 / 0,331 / 0,009 | 0,414 → 0,179 |

Con tutti e tre l'ordine delle fonti è lo stesso e il peso del fondo scende a ogni fascia d'esperienza: la forma
lineare non crea l'andamento della RQ3. Cambiano i livelli dei pesi, quindi il paper si appoggia all'ordine e
all'andamento, non ai valori esatti. Le differenze di NDCG@10 (+0,0023 e +0,0045) sono vicine allo scarto tra due semi
del lineare (0,003): il gate resta lineare, più semplice da leggere (un logit multinomiale sui descrittori della
persona) e separato dagli esperti. Con questi numeri, tra chi ha un fondo con una storia la persona pesa più del
fondo: la frase "contano quasi uguale" dei risultati provvisori non vale più, da rileggere sul test.

## 9. Limiti da dichiarare

- **Fotografie:** paese e settore dell'azienda sono i valori di oggi (PitchBook non ne dà le date); il tipo
  d'investitore pure. Uguale per tutti i modelli, ma il paese è l'attributo più forte.
- **Copertura:** per ogni investitore in un round si vede al più una persona registrata: un round scelto ma non
  registrato conta come negativo. Più della metà dei round non ha nessuna persona registrata.
- **Candidati:** un round compare nel trimestre in cui si chiude, anche se era aperto prima; PitchBook registra pochi
  fallimenti; l'importo di un round si conosce a round chiuso; l'8% dei round completati del 2021–23 ha il trimestre
  ignoto ed è fuori.
- **Cold start degli utenti:** fuori chi non ha round nei 3 anni prima.
- **Iperparametri sul bordo:** LightGBM vuole più regolarizzazione (`min_data_in_leaf` e `feature_fraction` vicini al
  bordo del loro intervallo, su un plateau); i punti scelti dei transformer toccano i bordi dei valori discreti
  (Attention `d_model` 32 e 3 livelli, AttentionMoE 1 livello), ma il secondo punto di Attention sta nell'angolo
  opposto (128, 1 livello) con lo stesso NDCG@10: è un plateau; `d_model` si ferma a 128 per la memoria della GPU
  (due RTX A6000).
- **Doppioni:** circa lo 0,13% dei round sono probabili doppioni della stessa raccolta (stessa azienda, importo
  simile, stessi investitori, entro un anno); il filtro sugli altri round dell'azienda scelta tocca circa l'1% degli
  eventi. Uguali per tutti i modelli.
- **Solo valutazione offline**, nessuno studio con utenti.
- **Dati personali:** profili di investitori reali, identificativi pseudonimi, nessun nome pubblicato, uso di ricerca
  sotto licenza.

## 10. Obiezioni prevedibili e risposte

| Obiezione | Risposta |
|---|---|
| Guadagni piccoli con un modello pesante | Lo scopo non è battere LightGBM ma avere pesi leggibili per persona quasi senza perdere previsione: Attention − AttentionMoE. |
| Valori assoluti bassi | Liste di circa 3.000 candidati: NDCG@10 circa 0,09 contro 0,001 del caso. |
| Perché non SASRec / BERT4Rec | Usano gli ID degli item: con item nuovi (ogni round si sceglie una volta) non funzionano. I nostri transformer sono già sequenziali e content-based. |
| Perché non un LLM | I dati PitchBook non si possono inviare a servizi esterni. |
| Attention is not explanation | I pesi sono sempre accompagnati da ablazioni, placebo, esperto da solo, stabilità tra semi e gate uguale per tutti. |
| Iperparametri cercati solo su W1 | Scelta di metodo: W2 è una replica a configurazione congelata, stesso trattamento per tutti i modelli, ricerca su un plateau. |
| La baseline è regolata meno | Stesso budget (30 punti) e spazio con la regolarizzazione per tutti. |
| Un seme solo | Tre semi per ogni run, metriche mediate per evento. |
| La RQ3 è meccanica | Formulazione descrittiva; conferma su W2. |
| Il gate lineare impone la forma dei pesi | Controllo sulla validazione con un gate MLP e uno sulla riga della persona: stesso ordine delle fonti, stesso calo del fondo con l'esperienza (sezione 8). |

**Temi del related work** (le citazioni vanno verificate una per una; un primo elenco già controllato è in
[attention_moe.md](attention_moe.md), "Riferimenti"): raccomandazione a gruppi e social recommendation; mixture of
experts nei raccomandatori; raccomandatori per il venture capital (in gran parte collaborativi); item cold start e
zero-shot; modelli sequenziali; transformer per dati tabellari; modelli di scelta discreta; interpretazione dei pesi
d'attenzione; valutazione su candidati campionati (perché noi usiamo tutti i candidati).

## 11. Dove trovare cosa

| Cosa | Dove |
|---|---|
| Regole della pipeline e loro motivi | [design.md](design.md) |
| Feature, distribuzioni, attributi | [features.md](features.md) |
| AttentionMoE: formule, stima, controlli, riferimenti | [attention_moe.md](attention_moe.md) |
| Tabelle PitchBook | [dati.md](dati.md) |
| Configurazione (iperparametri scelti, spazi, blocchi, semi) | `config/pipeline.yaml` |
| Registro di tutte le decisioni, con date | `../docs/DECISIONI.md`: i punti più recenti prevalgono su quelli vecchi (es. il 47 sostituisce il 27) |
| Dati spiegati passo passo | `notebooks/01_dati.ipynb` |
| Tabelle e figure del paper | `notebooks/02_modelli.ipynb` |
| Paper precedente sullo stesso dataset | `paper/old_paper/` |

Superati, da non usare per il paper: `../docs/TEXT_OVERVIEW.md` (personas testuali e LLM, abbandonati),
`../docs/FEASIBILITY.md` (studio di fattibilità con modelli e numeri vecchi), [naive_bayes.md](naive_bayes.md)
(analisi congelata).
