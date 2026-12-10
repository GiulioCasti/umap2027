# Mover: il controllo dei pesi del gate

## Perché

La risposta sono i pesi del gate del modello migliore. I pesi di un gate non sono spiegazioni
fedeli finché non li valida un intervento (Jain & Wallace 2019; "Can We Trust Gating Weights?",
2026). I mover danno un controllo naturale, nello spirito di Ewens & Rhodes-Kropf (2015), che
separano partner e fondo grazie ai partner che cambiano fondo. In un mover la storia della
persona viene tutta da altri fondi e quella del fondo nuovo non la contiene
(`org_includes_person: false`): le due fonti sono separate di netto.

## Definizione

Un evento è **mover** se:
- ha un fondo rappresentato (`represented_org`, quindi gli angel sono sempre esclusi);
- la persona non ha **mai** fatto un round con quel fondo con data < `cut`;
- la persona ha almeno un round con un **altro** fondo nei `histories.history_years` anni prima
  del `cut`, cioè dentro la sua storia.

Sono circa il 3,5% degli eventi con un fondo, stabili negli anni:

| Anno (W1) | 2016 | 2017 | 2018 | 2019 | 2020 | 2021 (validazione) |
|---|---|---|---|---|---|---|
| eventi con un fondo | 1.304 | 1.533 | 1.769 | 2.009 | 2.461 | 3.260 |
| mover | 55 | 54 | 66 | 62 | 70 | 113 |

Nel test: 195 in W1, 103 in W2.

Alternative scartate:
- tutti gli eventi nei 12 mesi dopo il primo round col fondo nuovo: più casi, ma la storia della
  persona mescola il vecchio fondo e il nuovo;
- l'anno d'inizio delle posizioni (`affiliations`): non dipende dai round, ma ha solo l'anno ed è
  rumoroso.

## Dove sta

- **`events.movers(events, tables, pipeline)`**: `event_id`, `is_mover`, `prev_org_id` (il fondo
  dell'ultimo round con un altro fondo dentro la storia), `prev_shared` (quota dei round del
  vecchio fondo a cui ha partecipato anche il nuovo: se è alta, i due `InvestorID` potrebbero
  essere fondi gemelli dello stesso gestore). È una funzione a parte, **non una colonna di
  `events`**: `events` arriva ai modelli e il gate non deve vedere la marca, altrimenti il
  controllo sarebbe circolare. Legge solo `person_rounds` con data < `cut`.
- **Test** in `tests/test_movers.py`: fondo nuovo con un round precedente altrove → mover; stesso
  fondo → no; round altrove solo prima della storia → no; angel → no; un round dopo il `cut` col
  fondo nuovo non cambia il risultato.
- **`01_dati.ipynb`, 2.6**: conteggi per finestra e split, quota per tipo d'investitore, esempi,
  distribuzione di `prev_shared`.
- **`02_modelli.ipynb`, 3.2**: pesi a priori e responsabilità dell'AttentionMoE per persona e fondo, su
  mover e stayer (gli altri eventi con un fondo), in totale e per fascia di storia, sulla
  validazione. Se il gate legge davvero l'autonomia, il peso della persona non dovrebbe crollare
  nei mover rispetto agli stayer della stessa fascia.

## Analisi congelata: ogni fonte da sola e test sui mover esterno al gate

Il controllo di 3.2 usa il gate stesso. C'era anche un controllo **esterno al gate**, con un
naive Bayes per fonte; il naive Bayes è stato tolto dal codice e l'analisi è sospesa. Il codice
com'era (classe `NaiveBayes` e `source_scores` in `src/pipeline/models/baselines.py`, sezioni 1, 2
e 5 di `notebooks/02_modelli.ipynb`) è nel commit `f6ef9ea`.

**Il modello.** Il naive Bayes della fonte s dava a un candidato la somma delle colonne di
corrispondenza della fonte senza decadimento, `log Π_a P_s(a(c))` (gli attributi indipendenti
dato la fonte); "NB all" era la media dei quattro punteggi. Non si addestrava.

**Le due analisi.**
1. *Ogni fonte da sola*: posizioni di NB persona, fondo, rete, mercato sulla validazione,
   confronti appaiati a coppie (`V.compare`), separati tra angel e non angel. Risultato con la
   configurazione di allora (5 attributi del round, smussamento verso il mercato), MRR W1:
   persona 0,097, fondo 0,066, rete 0,047, mercato 0,016, caso 0,013; tutte le differenze tra
   fonti vicine nette; NB all 0,051, peggio della sola persona. Con 7 attributi e smussamento
   uniforme: persona 0,123, fondo 0,071, rete 0,041.
2. *Test sui mover*: NB persona − NB fondo (differenza appaiata con IC al 95%) su mover e stayer,
   in totale e per fascia di storia, sugli eventi con un fondo di W1 **training + validazione**
   (il naive Bayes non si addestra, quindi il training si poteva usare: 420 mover). Risultato:
   sui mover il fondo nuovo batte la persona (MRR −0,035 [−0,059; −0,010]), sugli stayer pari;
   in fascia 1 il fondo vince anche tra gli stayer (−0,029) ma di più tra i mover (−0,064); dalla
   fascia 2 in su i mover sono troppo pochi. Sul test, la stessa analisi su W1 e W2 uniti.

**Come riprenderla senza naive Bayes** (proposta, non implementata):
- ogni fonte da sola = un MoE con una sola fonte attiva (un esperto, senza gate), sulla
  validazione di W1 e W2: circa 28 minuti con il MoE lineare (un peso per attributo, un esperto
  anche per il mercato), che non è più nel codice: com'era nel commit `31714b9`;
- test sui mover = esperti persona e fondo addestrati apposta su W1 2016–18 (7.263 eventi) e
  valutati sul 2019–21 (245 mover, 7.730 eventi con un fondo): fuori campione e nell'ordine del
  tempo, circa 7 minuti. Un esperto addestrato non si può valutare sugli eventi su cui ha
  imparato, ed è per questo che non basta usare training + validazione come col naive Bayes.

## Fuori

- Un esperto "vecchio fondo" per i mover (distinguerebbe "la persona porta il suo gusto" da
  "porta il gusto del fondo da cui viene").
- Il training e la validazione di W2 nell'analisi di sviluppo: contengono il periodo del test di
  W1.

## Scelte aperte

- La soglia di `prev_shared` oltre cui un mover è un fondo gemello (REMINDER in `01_dati` 2.6).
- Niente ripesatura degli stayer sulla distribuzione delle fasce dei mover: basta il confronto
  per fascia.
