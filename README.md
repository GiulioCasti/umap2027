# Chi decide l'investimento: persona, fondo o rete?

Codice della pipeline e degli esperimenti per un articolo a UMAP 2027.

**Domanda.** Chi investe in un contesto professionale non decide da solo: ha una storia propria, un fondo e
una rete di co-investitori. Le preferenze di chi deve rappresentare il modello dell'utente?

- **RQ1.** Le storie contengono segnali sul prossimo investimento?
- **RQ2.** Quanto contano la storia della persona, quella del fondo e quella della rete?
- **RQ3.** Per chi cambia, e quando il fondo prende il posto della storia della persona?

**Compito.** Per ogni persona e trimestre in cui investe, i suoi nuovi investimenti sono le scelte
tra i round VC dello stesso trimestre, completati o no (tutti i candidati del trimestre, 1.800–3.700). Un
modello ordina i candidati usando le storie di quattro **fonti**: la **persona**, il **fondo**
che rappresenta, la **rete** dei suoi co-investitori abituali, il **mercato**. Il modello
principale è un **mixture of experts** con un esperto per ognuna delle tre fonti con una storia
(il mercato entra in tutti come popolarità del candidato): i pesi del suo gate dicono quanto
persona, fondo e rete contano, per tipo d'investitore e per esperienza. LightGBM LambdaRank è il tetto
tabellare; un punteggio casuale è il riferimento.

**Il tempo prima di tutto.** Tutto ciò che un modello vede ha data precedente al primo giorno
del trimestre della scelta (`cut`); nessuna fotografia del database al momento dell'estrazione
entra nei modelli. I controlli di leakage girano a ogni run e fermano tutto se una regola è
violata.

Il disegno completo, con le regole e i loro motivi, è in [docs/design.md](docs/design.md); il contesto per
scrivere l'articolo (tesi, domande, dati, numeri, limiti) in [docs/paper.md](docs/paper.md).

## Dati

La pipeline lavora su un'estrazione **PitchBook** (134.355 aziende europee, con persone,
investitori, fondi e deal collegati; descrizione delle tabelle in [docs/dati.md](docs/dati.md)).
Per licenza **i dati PitchBook non si possono ridistribuire**: non sono nel repository, né grezzi
né elaborati.

| Che cosa | Dove | Stato |
|---|---|---|
| CSV grezzi PitchBook | `data/pitchbook/` | non versionati, mai ridistribuiti |
| Tabelle comuni (schema comune, eventi, caratteristiche della persona) | `data/processed/<chiave>/` | costruite dalla pipeline, non versionate (circa 13 MB) |
| Risultati: posizioni per evento e configurazione di ogni run | `results/` | non versionati |

La **chiave** delle tabelle comuni è un hash delle sezioni della configurazione e del codice che
le costruiscono: cambiandone uno si ottiene una cartella nuova, e una copia salvata non è mai
vecchia. Per far girare gli esperimenti su un'altra macchina basta copiare
`data/processed/<chiave>/` con lo stesso codice e la stessa configurazione.

## Struttura

```
.
├── config/
│   ├── pipeline.yaml        # tutte le impostazioni, in ordine di passaggio: dati, eventi, candidati,
│   │                        #   storie, feature, modelli (parametri e griglie), valutazione, seed
│   └── rules.yaml           # regole di dominio (categorie d'investitore, riparazione delle date)
├── docs/
│   ├── paper.md             # contesto per scrivere l'articolo: tesi, RQ, dati, numeri, limiti
│   ├── design.md            # la specifica: passaggi, regole, regole temporali, scelte aperte
│   ├── features.md          # tutte le feature: calcolo, distribuzioni, uso nei modelli
│   ├── attention_moe.md     # l'AttentionMoE, il modello principale
│   ├── naive_bayes.md       # analisi congelata: ogni fonte da sola con un naive Bayes
│   └── dati.md              # le tabelle PitchBook
├── notebooks/
│   ├── 01_dati.ipynb        # dai CSV alle tabelle comuni, passaggio per passaggio, e i controlli
│   └── 02_modelli.ipynb     # gli esperimenti del paper, una sezione per domanda: lancia le run o legge i risultati
├── scripts/
│   └── run.py               # la riga di comando: tables, search, cap, experiments
├── src/pipeline/            # il pacchetto, un modulo per passaggio
│   ├── adapters/pitchbook/  # 1  dai CSV allo schema comune (l'unico codice che legge i dati grezzi)
│   ├── schema.py            #    lo schema comune e la sua validazione
│   ├── events.py            # 2  eventi, split, taglio
│   ├── candidates.py        # 3  candidati e campionatori
│   ├── histories.py         # 4  storie delle quattro fonti
│   ├── person_features.py   # 5  caratteristiche della persona al taglio
│   ├── features/            # 6  colonne di corrispondenza e caratteristiche dell'evento
│   ├── models/              # 7  interfaccia, riferimento casuale, LightGBM, AttentionMoE, Attention
│   ├── evaluation.py        # 7  metriche, bootstrap, validate e run
│   ├── experiments.py       #    ricerca, blocchi di esperimenti, test (usati da scripts/run.py)
│   ├── analysis.py          #    le tabelle dei risultati, per domanda di ricerca
│   ├── figures.py           #    le figure del paper
│   ├── checks.py            # 8  controlli di leakage
│   ├── store.py             #    salvataggio delle tabelle comuni
│   ├── tracking.py          #    registrazione delle run su Weights & Biases
│   └── common/, config.py   #    lettura dei CSV, configurazione
├── tests/                   # test su dati sintetici piccoli: nessun test legge PitchBook
├── .github/workflows/       # CI: lint, formattazione, test
├── pyproject.toml, uv.lock  # dipendenze (uv)
├── .env.example             # entità e progetto W&B (copiarlo in .env, non versionato)
└── CLAUDE.md                # istruzioni per chi sviluppa con Claude Code
```

## Installazione

Python 3.12 e [uv](https://docs.astral.sh/uv/):

```bash
uv sync --group dev      # ambiente in .venv/, con pytest, ruff e JupyterLab
uv run pytest -q         # meno di un minuto, senza dati: verifica che l'ambiente sia completo
```

I CSV PitchBook vanno in `data/pitchbook/` (il percorso è `data_dir` in `config/pipeline.yaml`).

## Come si usa

Due strade per ogni passaggio, con le stesse funzioni: i **notebook** spiegano ogni regola e
mostrano il risultato di ogni chiamata; la **riga di comando** fa girare tutto senza narrazione,
anche su un server.

| Passaggio | Notebook | Comando | Tempo, memoria |
|---|---|---|---|
| CSV → tabelle comuni | `01_dati.ipynb` (fino alla fine, salva le tabelle) | `scripts/run.py tables` | ~10 s, 2 GB |
| esperimenti sulla validazione, W1 e W2, un blocco per domanda del paper (`sweeps.experiments.blocks`: `rq1`, `rq2`, `robustness`), con le impostazioni scelte; ogni modello una volta per seme di `seeds.models` | `02_modelli.ipynb`, sezione 1 (interruttore `BLOCCHI`) | `scripts/run.py experiments` | LightGBM ~6 min a run su CPU; un transformer circa un'ora a run sulla GPU |
| tabelle, figure e test statistici dei risultati, una sezione per domanda | `02_modelli.ipynb` | — | ~1 min |
| ricerca degli iperparametri bayesiana, solo sulla validazione di W1, su tutti i candidati, ogni punto con il seme `seeds.search` | `02_modelli.ipynb`, sezione 1 (`RICERCA`) | `scripts/run.py search --model LightGBM` (o `AttentionMoE`, `Attention`) | ~1 h LightGBM per seme; i neurali sul server con la GPU |
| test, a configurazione chiusa | `02_modelli.ipynb` con `FASE = "test"` | `scripts/run.py experiments --stage test` | |

Esperimenti e ricerca sono **sweep di Weights & Biases**: la lista delle run sta in
`pipeline/experiments.py`, finestre e metodo nella sezione `sweeps` della configurazione. Lo
sweep si crea al primo lancio, che stampa il suo id; altre macchine (il server, il portatile)
prendono run dallo stesso sweep con `--sweep-id`, a patto di avere lo stesso codice e la stessa
configurazione (si controlla). Con `--no-wandb` non si registra nulla online: gli esperimenti girano
in locale, una run dopo l'altra, e la ricerca usa lo stesso algoritmo bayesiano di W&B sulla macchina
(pacchetto `sweeps`, senza server; non si riprende da dove si è fermata).

```bash
uv run python scripts/run.py tables
uv run python scripts/run.py experiments                       # sweep: crea e lavora -> results/val/
uv run python scripts/run.py experiments --sweep-id <id>       # un'altra macchina sullo stesso sweep
uv run python scripts/run.py experiments --no-wandb --count 3  # in locale, le prime 3 run (prova)
uv run python scripts/run.py experiments --block rq1 rq2       # solo questi blocchi
uv run python scripts/run.py experiments --model random LightGBM            # solo CPU, in parallelo a:
uv run python scripts/run.py experiments --model AttentionMoE Attention     # GPU
uv run python scripts/run.py search --model AttentionMoE          # ricerca: alla fine stampa il punto migliore
uv run python scripts/run.py search --model LightGBM --no-wandb   # la stessa ricerca, senza account W&B
uv run python scripts/run.py cap                               # dopo la ricerca: quanti round leggere di ogni storia
uv run python scripts/run.py experiments --stage test          # solo quando la configurazione è decisa
uv run python scripts/run.py experiments --stage test_train_only   # con il test: senza riaddestrare sulla validazione
```

Tabelle (`pipeline/analysis.py`) e figure (`pipeline/figures.py`) si fanno in `02_modelli`, solo da `results/`.
Per leggere run fatte sul server basta copiarne qui la cartella `results/`. Insieme esce `figures/tests.csv`: i
confronti con intervallo, p-value (t-test appaiato, errori raggruppati per persona) e p-value corretto con Holm.

La ricerca non cambia la configurazione: il punto migliore (l'NDCG@10 più alto,
stampato alla fine) si copia a mano in `models.<famiglia>.params`, e gli esperimenti usano quello.

**Varianti.** Ogni impostazione si cambia senza toccare il file, con `--override` (valori letti
come YAML) o con un file YAML (`--override-file`). Una variante va nella sua cartella, e i suoi
sweep prendono il suo nome:

```bash
uv run python scripts/run.py experiments --override features.match.alpha=5 --out results/variants/alpha5
```

Ogni comando scrive anche quello che stampa in `log/<comando>_<data>_<ora>.log`.

**Weights & Biases.** Ogni run di un modello con un seme diventa
anche una run W&B (con `seed` nella configurazione), per tenere traccia delle varianti e mettere insieme le run del portatile e del server.
Una volta su ogni macchina:

```bash
cp .env.example .env       # entity= e project= del vostro W&B (vuoti: tracking in configurazione)
uv run wandb login
```

- il **gruppo** è la variante (`--variant`, oppure il nome della cartella `--out`; `main` per
  `results/`), il tipo di job lo stadio (`search`, `val`, `test`);
- la **configurazione** contiene tutta `pipeline.yaml`, la macchina, il commit del codice (con
  `-dirty` se ci sono modifiche non committate) e gli `--override`;
- si registrano metriche ed errori standard, i secondi e, per l'AttentionMoE, i pesi medi del gate (persona, fondo,
  rete) per tipo d'investitore.

Si spegne con `--no-wandb` (riga di comando) o `USE_WANDB = False` (sezione 1 di `02_modelli`).
Senza rete: `WANDB_MODE=offline`, poi `uv run wandb sync log/wandb/offline-*`. Le posizioni per
evento restano solo in `results/`, che rimane il riferimento: i confronti appaiati leggono da lì.

## Configurazione

`config/pipeline.yaml` ha una sezione per passaggio, nell'ordine della pipeline. Le ultime
governano gli esperimenti:

- `models`: per ogni modello le impostazioni scelte (`params`, usate da esperimenti e notebook) e i
  lo spazio della ricerca degli iperparametri (`space`, nella forma dei parametri di W&B: valori o
  distribuzioni);
- `sweeps`: la finestra, il metodo (`bayes`) e il numero di punti per famiglia della ricerca, le finestre degli
  esperimenti e le run di ogni domanda (`blocks`);
- `evaluation`: le repliche del bootstrap;
- `seeds`: un seme per i candidati (stesso campione per tutti i modelli), la lista dei semi dei
  modelli (tre, `[0, 1, 2]`: ogni modello, il casuale compreso, gira una volta per seme, gli stessi
  per tutti; le metriche si calcolano per evento e seme e si mediano sui semi per evento prima del
  bootstrap), uno per il bootstrap, uno per la ricerca (`search`, diverso da quelli della valutazione).

Le sezioni che costruiscono le tabelle comuni sono marcate `[key]`: cambiarle ricostruisce le
tabelle (pochi secondi).

## Risultati

```
results/
├── val/
│   ├── summary.csv          # una riga per (finestra, modello, seme): HR@k, NDCG@k, MRR, AUC con errore standard
│   └── W1/<run>_seed=<seme>/, W2/...  # positions.parquet (punteggio e posizione di ogni round scelto) + config.yaml;
│                            #   <run> = random, LightGBM, AttentionMoE, LightGBM_without_org, ...
│   └── figures/             # le figure e tests.csv (i confronti con i p-value corretti), scritti da 02_modelli
├── search/                  # stessa forma: un punto della ricerca per run (seme seeds.search), su W1
├── test/                    # stessa forma
└── variants/<nome>/         # le varianti, ciascuna con la sua val/ (e search/, test/)
```

`config.yaml` di ogni run contiene la configurazione completa che l'ha prodotto. Le posizioni di
tutti i semi di una run si raccolgono con `pipeline.experiments.load_positions(out, stage,
finestra, modello)` (il modello come in `summary.csv`, per esempio `"LightGBM without org"`). Due run
si confrontano evento per evento con `pipeline.evaluation.compare` (differenza appaiata con
bootstrap a cluster per persona); `metrics` e `compare` mediano ciascun modello sui suoi semi per
evento prima del bootstrap.

## Verifiche

- **Controlli di leakage** (`src/pipeline/checks.py`), a ogni run di `validate` e `run`: nessun
  round delle storie dal taglio in poi, un round scelto mai in una storia, nessuna informazione
  della persona o delle feature dal taglio in poi, nessuna colonna di esito o etichetta tra
  quelle che un modello vede.
- **Verifiche nei notebook**: le funzioni composte (`load_tables`, `build_events`,
  `build_person_features`) danno esattamente lo stesso risultato della catena di passaggi, e le
  tabelle salvate sono quelle costruite passo per passo.
- **Test** (`tests/`): ogni passaggio su dati sintetici costruiti nello schema comune, gli
  esperimenti di principio a fine, i controlli che devono fallire se si inserisce di proposito
  un'informazione dal futuro. Nessun test legge PitchBook.

## Sviluppo

```bash
uv run pytest -q             # test
uv run ruff check .          # lint
uv run ruff format .         # formattazione (i notebook sono esclusi)
```

La CI (`.github/workflows/tests.yml`) fa girare lint, controllo della formattazione e test a
ogni push e pull request.

Regole per chi aggiunge codice:
- **un dataset nuovo** = un modulo `src/pipeline/adapters/<nome>/` con `load(pipeline)` che
  restituisce lo schema comune;
- **un modello nuovo** = un file in `src/pipeline/models/` con `name`, `fit`, `score`, e la sua
  voce in `models` della configurazione se ha impostazioni da scegliere;
- **un passaggio nuovo** = una funzione del pacchetto, chiamata da sola nel notebook con la sua
  spiegazione e un controllo;
- **un controllo nuovo** = in `checks.py`, con il suo test;
- codice e docstring in inglese, notebook e documentazione in italiano; Polars come base.

Parte del codice di lettura e di riparazione delle date viene da
[`tail-unica/the-future-is-not-a-feature`](https://github.com/tail-unica/the-future-is-not-a-feature)
(`src/pipeline/common/`, `src/pipeline/adapters/pitchbook/{deals,people}.py`): ogni file
copiato lo dice in testa, con gli adattamenti.
