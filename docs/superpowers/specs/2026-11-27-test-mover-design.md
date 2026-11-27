# Test sui mover — disegno

27 novembre 2026

## Perché
Il risultato di P1 saranno i pesi del gate del modello migliore. I pesi di un gate non sono spiegazioni fedeli finché non li valida un intervento (Jain & Wallace 2019; "Can We Trust Gating Weights?", 2026). I mover danno un controllo naturale, nello spirito di Ewens & Rhodes-Kropf (2015), che separano partner e fondo grazie ai partner che cambiano fondo. In un mover la storia della persona viene tutta da altri fondi e quella del fondo nuovo non la contiene (`org_includes_person: false`): le due fonti sono separate di netto.

## Domande
1. Sui mover la persona batte ancora il fondo? NB persona contro NB fondo, differenza appaiata, confrontata con quella degli stayer, in totale e per fascia di storia. Se sì, il gusto viaggia con la persona.
2. (Con il MoE, dopo) I pesi del gate seguono quale esperto mette più in alto il round scelto, anche sui mover?

## Definizione (scelta A)
Un evento è **mover** se:
- ha un fondo rappresentato (`represented_org`, quindi gli angel sono sempre esclusi);
- la persona non ha **mai** fatto un round con quel fondo con data < `cut`;
- la persona ha almeno un round con un **altro** fondo nei `histories.history_years` anni prima del `cut`, cioè dentro la sua storia.

Conteggi (configurazione attuale): W1 train 307, val 113, test 195; W2 test 103, cioè circa il 3,5% degli eventi con un fondo.

## Approcci considerati
- **A. Primo round col fondo nuovo** — scelta: contrasto più pulito, pochi casi.
- B. Tutti gli eventi nei 12 mesi dopo il primo round col fondo nuovo: più casi, ma la storia della persona mescola il vecchio fondo e il nuovo.
- C. Dall'anno d'inizio delle posizioni (`affiliations`): non dipende dai round, ma ha solo l'anno ed è rumorosa.

## Cosa si costruisce
- **`events.movers(events, tables, pipeline) -> pl.DataFrame`**: `event_id`, `is_mover`, `prev_org_id` (il fondo dell'ultimo round con un altro fondo dentro la storia; vuoto se non mover). È una funzione a parte, **non una colonna di `events`**: `events` arriva ai modelli e il gate non deve vedere la marca, altrimenti il test 2 sarebbe circolare. Legge solo `person_rounds` con data < `cut`.
- **Test** in `tests/test_events.py` su dati sintetici: fondo nuovo con un round precedente altrove → mover; stesso fondo → no; round altrove solo prima della storia → no; angel → no; un round dopo il `cut` col fondo nuovo non cambia il risultato.
- **`01_dati.ipynb`, sezione 2**: una cella che chiama `movers`, poi conteggi per finestra e split, quota per tipo di investitore, esempi. Un controllo sul rischio "stesso gestore, due `InvestorID`": quota dei round del vecchio fondo a cui ha partecipato anche il nuovo prima del `cut` (fondi gemelli co-investono spesso); se è alta, la riportiamo e decidiamo se escluderli.
- **`02_esperimenti.ipynb`, nuova sottosezione 7.5 "Test sui mover"**: posizioni di NB persona e NB fondo sugli eventi W1 **train + val** (NB non si addestra, quindi il train si può usare per l'analisi); `compare` persona − fondo su mover e su stayer, in totale e per fascia di storia. Nella sezione 9 la stessa analisi su W1 e W2 **test**, solo con `ESEGUI_TEST`.

## Fuori da questo lavoro
- La parte sui pesi del gate (domanda 2): arriva con il MoE.
- Un esperto "vecchio fondo" per i mover (distinguerebbe "la persona porta il suo gusto" da "porta il gusto del fondo da cui viene"): rimandato.
- W2 train e val nell'analisi di sviluppo: contengono il periodo di W1 test.

## Scelte mie, da controllare
- Il controllo sui fondi gemelli usa le co-partecipazioni e non i nomi: `orgs` non ha il nome e leggerlo vorrebbe dire toccare l'adattatore. Se gli esempi non bastano, si aggiunge `name` a `orgs` dall'adattatore.
- Niente ripesatura degli stayer sulla distribuzione delle fasce dei mover: basta il confronto per fascia.
