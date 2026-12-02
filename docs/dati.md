# Dataset PitchBook: cosa contiene ogni tabella

Estrazione PitchBook (51 CSV, ~4.5 GB), fatta in origine per uno studio sulla sopravvivenza delle startup (`tail-unica/the-future-is-not-a-feature`).
**Il perimetro è definito dalle aziende**: 134.355 aziende con sede in Europa (fondazione mediana: 2016).
Tutto il resto (persone, investitori, fondi, deal) è stato estratto perché collegato a queste aziende, quindi
le persone sono *l'ecosistema attorno* alle startup europee e non un campione indipendente.

## Chiavi e convenzioni

| Entità | Chiave | Formato | Note |
|---|---|---|---|
| Company | `CompanyID` | `10178-65` | |
| Person | `PersonID` | `387677-44P` | suffisso `P` |
| Investor | `InvestorID` | | anche le aziende possono comparire come investitori |
| Deal | `DealID` | | |
| Fund | `FundID` | | |
| LimitedPartner | `LimitedPartnerID` | | |
| ServiceProvider | `ServiceProviderID` | | studi legali, banche, revisori… |

- Gli ID PitchBook sono condivisi tra tipi di entità: campi come `EntityID`, `RepresentingID`, `AffiliateID` e
  `PrimaryCompanyID` possono puntare a un'azienda, un investitore, un service provider, ecc. Per sapere di che tipo si tratta
  serve la colonna di tipo che li accompagna (es. `EntityType`), oppure un join con ciascuna tabella principale.
- Ogni tabella ha `RowID` (id di riga) e `LastUpdated` (data dello snapshot).
- Le relazioni contengono spesso colonne denormalizzate (es. `PersonName`, `CompanyName`), utili per leggere i dati senza fare join.
- Le relazioni puntano spesso a entità **fuori** dalle tabelle principali (es. `PersonBoardSeatRelation` cita 181k aziende, ma solo 134k sono in `Company`).

---

## 👤 Persone (il cuore del progetto)

| Tabella | Righe | Una riga è… |
|---|---|---|
| **Person** | 1.318.626 | **Una persona**: anagrafica (nome, genere, località), ruolo e azienda principali, una biografia testuale e contatori riassuntivi (posizioni attuali/passate, board seat, ruoli di advisory, deal e fondi affiliati). Genere: 78% M, 21% F. Località: ~37% mancante; tra i valori presenti dominano Europa e Americhe. |
| **PersonPositionRelation** | 1.611.914 | **Una posizione lavorativa** di una persona presso un'entità (titolo, livello normalizzato come Founder/CEO/Partner, se è attuale, date di inizio e fine). È la **carriera** della persona. Le entità sono soprattutto aziende (~49%), poi studi legali, VC, PE e banche. Copre 1,2M di persone. |
| **PersonEducationRelation** | 1.246.054 | **Un titolo di studio** di una persona (titolo, indirizzo di studio, istituto, anno di laurea). Copre 728k persone. |
| **PersonBoardSeatRelation** | 550.994 | **Un seggio in un consiglio di amministrazione** occupato da una persona in un'azienda, con l'entità che rappresenta (spesso il VC che l'ha nominata), il ruolo, le date e se è ancora in carica. È la vista dal lato persona. |
| **PersonAdvisoryRelation** | 51.868 | **Un ruolo di advisor** di una persona presso un'entità, con date. |
| **PersonAffiliatedDealRelation** | 1.161.403 | **Una persona collegata a un deal** (round, acquisizione…), di solito come partner dell'investitore che rappresenta. Collega le persone all'attività di investimento. |
| **PersonAffiliatedFundRelation** | 135.786 | **Una persona collegata a un fondo** di un investitore. |

### Team visti dal lato organizzazione
Contengono più o meno la stessa informazione delle tabelle Person*, ma vista dall'organizzazione: **una persona nel team o nel board di un'organizzazione**, con titolo, `IsOnBoard`, chi rappresenta, se è attuale e le date.

| Tabella | Righe | Organizzazione |
|---|---|---|
| CompanyBoardTeamRelation | 535.568 | azienda (management team + board) |
| InvestorBoardTeamRelation | 772.424 | investitore |
| LPBoardTeamRelation | 310.699 | limited partner |
| ServiceProviderBoardTeamRelation | 431.574 | service provider |
| FundTeamRelation | 109.664 | fondo |

---

## 🏢 Aziende

| Tabella | Righe | Una riga è… |
|---|---|---|
| **Company** | 134.355 | **Un'azienda europea**: descrizione, settore e verticali, stato operativo (`BusinessStatus`: Generating Revenue, **Out of Business**, Bankruptcy…, ovvero la vecchia variabile target di sopravvivenza), proprietà, anno di fondazione, sede, ultimi dati finanziari, primo e ultimo round di finanziamento e valutazioni. |
| CompanyLocationRelation | 218.862 | Una sede (HQ o ufficio) di un'azienda. |
| CompanyIndustryRelation | 273.503 | Un codice di settore PitchBook assegnato a un'azienda (primario o secondario). |
| CompanyVerticalRelation | 215.636 | Una verticale tematica (es. FinTech, SaaS) assegnata a un'azienda. |
| CompanyEntityTypeRelation | 147.134 | Un tipo di entità dell'azienda (Company, Investor…). |
| CompanySicCodeRelation / NaicsCode / MorningstarCode | 21k / 114 / 2,5k | Codici di classificazione standard, coperti solo in parte. |
| CompanyEmployeeHistoryRelation | 600.805 | Una rilevazione del numero di dipendenti in una certa data (serie storica della crescita). |
| CompanyFinancialRelation | 559.823 | Un periodo fiscale con i dati di bilancio (ricavi, EBITDA, utile…). |
| CompanyInvestorRelation | 436.379 | Un investitore che detiene o ha detenuto quote dell'azienda, con stato attivo o ex e data di ingresso. |
| CompanyServiceProviderRelation | 127.340 | Un fornitore di servizi (legale, revisione…) di un'azienda. |
| CompanyAffiliateRelation | 129.488 | Un'entità affiliata (controllata, spin-off…) di un'azienda. |
| CompanyBuySideRelation | 66.289 | Un'acquisizione fatta dall'azienda (l'azienda compra un target). |
| CompanyCompetitorRelation | 131.054 | Un concorrente dichiarato di un'azienda. |
| CompanySimilarRelation | 1.340.950 | Un'azienda simile secondo PitchBook, con rank e score (~10 per azienda). È il file più pesante (919 MB). |
| CompanyNewsRelation | 1.858 | Una notizia su un'azienda (copre solo 371 aziende). |

## 💰 Deal

| Tabella | Righe | Una riga è… |
|---|---|---|
| **Deal** | 385.481 | **Un'operazione su un'azienda**: round VC, buyout, M&A, IPO, debito… con data, importo, tipo, valutazione e sintesi testuale. |
| DealInvestorRelation | 506.641 | Un investitore che partecipa a un deal (lead o meno, fondo usato, importo, partner di riferimento). |
| DealSellerRelation | 152.370 | Un venditore o investitore in uscita in un deal (quota venduta, entry ed exit, tempo all'exit). |
| DealServiceProviderRelation | 125.033 | Un advisor coinvolto in un deal, lato buy o sell. |
| DealTrancheRelation | 20.861 | Una tranche di pagamento di un deal. |
| DealDebtLenderRelation | 19.656 | Un finanziatore che partecipa a una linea di debito di un deal. |
| DealDistribBeneficiaryRelation | 40 | Un beneficiario di una distribuzione (trascurabile). |

## 🏦 Investitori, fondi, LP, service provider

| Tabella | Righe | Una riga è… |
|---|---|---|
| **Investor** | 92.909 | **Un investitore** (VC, PE, angel, corporate…): tipo, AUM, dry powder, sede, statistiche di investimento. |
| InvestorLocationRelation / EntityType / Affiliate / ServiceProvider | 116k / 131k / 182k / 226k | Sedi, tipi di entità, affiliati e fornitori di servizi di un investitore. |
| InvestorFundRelation | 64.089 | Un fondo gestito da un investitore. |
| InvestorLimitedPartnerRelation | 101.092 | Un LP che ha investito nei fondi di un investitore. |
| **Fund** | 61.875 | **Un fondo d'investimento**: vintage, dimensione, categoria e tipo, stato, sede. |
| FundInvestorRelation | 66.332 | Il gestore (GP) di un fondo. |
| FundLPCommitmentRelation | 175.321 | Un impegno di capitale di un LP verso un fondo. |
| FundCloseHistoryRelation | 19.934 | Un closing (intermedio o finale) di un fondo. |
| FundServiceProviderRelation | 114.757 | Un fornitore di servizi di un fondo. |
| **LimitedPartner** | 18.248 | **Un investitore istituzionale** (fondo pensione, endowment, family office…) che investe nei fondi. |
| LPServiceProviderRelation | 40.571 | Un fornitore di servizi di un LP. |
| **ServiceProvider** | 14.003 | **Un fornitore di servizi** (studio legale, banca d'affari, revisore…). |

---

## Grafo semplificato (ottica persone)

```
                    PersonEducationRelation
                              │
 PersonAdvisoryRelation ── Person ── PersonPositionRelation ──► Company / Investor / ServiceProvider / LP
                           │   │
     PersonBoardSeatRelation   PersonAffiliatedDealRelation ──► Deal ──► Company
              │                │
              ▼                └─ PersonAffiliatedFundRelation ──► Fund ──► Investor
           Company ◄── Deal ◄── DealInvestorRelation ── Investor
```

Copertura utile: **392k persone** hanno almeno una posizione in una delle 134k aziende europee (con almeno una persona collegata per 117k di queste aziende).
