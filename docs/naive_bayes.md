# Analisi congelata: ogni fonte da sola, con un naive Bayes

Un naive Bayes per fonte misurava quanto prevede ogni fonte da sola. È stato tolto dal codice e l'analisi è
sospesa. Il codice com'era (classe `NaiveBayes` e `source_scores` in `src/pipeline/models/baselines.py`, sezioni 1
e 2 di `notebooks/02_modelli.ipynb`) è nel commit `f6ef9ea`.

**Il modello.** Il naive Bayes della fonte s dava a un candidato la somma delle colonne di corrispondenza della
fonte senza decadimento, `log Π_a P_s(a(c))` (gli attributi indipendenti dato la fonte); "NB all" era la media dei
quattro punteggi. Non si addestrava.

**L'analisi.** Posizioni di NB persona, fondo, rete, mercato sulla validazione, confronti appaiati a coppie
(`V.compare`), separati tra angel e non angel. Risultato con la configurazione di allora (5 attributi del round,
smussamento verso il mercato), MRR W1: persona 0,097, fondo 0,066, rete 0,047, mercato 0,016, caso 0,013; tutte le
differenze tra fonti vicine nette; NB all 0,051, peggio della sola persona. Con 7 attributi e smussamento uniforme:
persona 0,123, fondo 0,071, rete 0,041.

**Come riprenderla senza naive Bayes** (proposta, non implementata): un MoE con una sola fonte attiva (un esperto,
senza gate), sulla validazione di W1 e W2: circa 28 minuti con il MoE lineare (un peso per attributo, un esperto
anche per il mercato), che non è più nel codice: com'era nel commit `31714b9`.
