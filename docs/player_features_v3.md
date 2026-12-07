# Marcatori e cartellini giocatori: feature v3 (spente, validate in walk-forward)

Misura del 2026-12-07 su copia del DB di produzione: 316.072 righe (giocatore-partita), 2023-07 .. 2026-12,
stesse leghe e stagioni del job di addestramento. Walk-forward con 4 fold espansivi per data (il primo 40% delle
righe e' solo training), nessuna riga di training successiva al test, impostazione attuale e candidata
riaddestrate sugli stessi fold (`backend/src/ml/evaluation/player_walk_forward.py`). Famiglia usata per il
confronto: voting soft logreg + HGB con gli iperparametri di produzione (senza la foresta, troppo lenta per
confronti ripetuti): i numeri assoluti non coincidono con quelli del job, i delta si.
Regola: passa solo se log loss e Brier scendono e l'ECE non sale.

## Marcatori (tutti i giocatori entrati, come nel training; 189.647 righe di test)
| Gruppo | Log loss | Brier | ECE | AUC | IC95% delta log loss |
|---|---|---|---|---|---|
| Attuale (v1) | 0,26261 | 0,07300 | 0,00453 | 0,7446 | |
| M minuti/titolarita'/ruolo | 0,26240 | 0,07294 | 0,00425 | 0,7450 | -0,00028 / -0,00013 |
| F forma (v2 tiri + ewm gol) | 0,26228 | 0,07294 | 0,00433 | 0,7458 | -0,00043 / -0,00023 |
| O avversario (tiri/gol concessi) | 0,26201 | 0,07285 | 0,00404 | 0,7466 | -0,00074 / -0,00044 |
| **M+F+O = v3** | **0,26157** | **0,07276** | **0,00323** | **0,7479** | -0,00120 / -0,00086 |

Tutti i gruppi passano, e anche v3 e' migliore su ognuno dei 4 fold (delta log loss da -0,0008 a -0,0012). Sui soli
titolari (popolazione su cui si predice): 0,29914 -> 0,29778, ECE 0,0057 -> 0,0044. Il guadagno e' reale ma
piccolo (0,4% di log loss).

## Cartellini giocatori (solo titolari; 131.066 righe di test)
| Gruppo | Log loss | Brier | ECE | AUC | Esito |
|---|---|---|---|---|---|
| Attuale (v1) | 0,42690 | 0,13009 | 0,00157 | 0,5877 | |
| M minuti | 0,42687 | 0,13009 | 0,00140 | 0,5880 | scartato: nel rumore (IC include 0, un fold peggiora) |
| **F forma (v2 falli + ewm gialli)** | 0,42647 | 0,12998 | 0,00128 | 0,5905 | passa |
| O avversario/arbitro | 0,42649 | 0,12998 | 0,00045 | 0,5904 | passa da solo |
| F+O | 0,42614 | 0,12989 | 0,00161 | 0,5925 | scartato: ECE +0,00004 |

Si adotta solo F (gruppo gia' validato da solo e identico al training in `FEATURE_COLUMNS_V3` dei cartellini).
Guadagno di circa 0,1% di log loss: marginale.

## Come attivarle
`PLAYER_FEATURE_SET=v3` sul servizio che lancia `scorer_training` / `player_cards_training`: il dataset viene
costruito con `with_extra=True` (marcatori: serve la tabella `statistics`, caricata da `load_team_stats`). Il bundle
salva le colonne usate, quindi i modelli v1/v2 in produzione continuano a funzionare e la previsione carica i dati
extra solo se il bundle li usa. Il registro segna `feature_set: v3`. Prima di promuovere, riaddestrare con la
famiglia completa (con foresta) e controllare i gruppi top5/coppe/altri: la promozione passa dai controlli
esistenti (`auto_promote`).

## Riaddestramento con la famiglia di produzione (2026-12-07)
Stesso DB, stessi fold (4 espansivi per data, primo 40% solo training), stessa famiglia del job (`voting` logreg +
HGB + foresta, `n_jobs=2`, nessun campionamento: 316.072 righe). Cartellini solo titolari, come nel job. IC95% con
ricampionamento per partita. Regola: log loss e Brier giu', ECE non oltre +0,01.

| Mercato | Set | Log loss | Brier | ECE | AUC | Delta log loss (IC95%) |
|---|---|---|---|---|---|---|
| Marcatori (189.647 righe) | v1 | 0,26256 | 0,07300 | 0,00424 | 0,7448 | |
| Marcatori | v3 | 0,26151 | 0,07275 | 0,00367 | 0,7483 | -0,00106 [-0,00119; -0,00090] |
| Cartellini (131.066 righe) | v1 | 0,42686 | 0,13008 | 0,00090 | 0,5880 | |
| Cartellini | v3 | 0,42646 | 0,12998 | 0,00298 | 0,5908 | -0,00040 [-0,00057; -0,00023] |

- **Marcatori: passa e regge ovunque.** Tutti e 4 i fold migliorano (delta log loss da -0,0009 a -0,0013, IC95% per
  fold sotto zero), ECE migliore in ogni fold, e tutti i gruppi: top5 0,25949 -> 0,25829, coppe 0,27094 -> 0,26995,
  altri 0,26351 -> 0,26264.
- **Cartellini: passa la regola ma e' marginale.** Guadagno 0,1%; due fold su quattro hanno l'IC che include 0; l'ECE
  sale in 3 fold su 4 (0,0009 -> 0,0030, nella tolleranza); nel gruppo "altri" la log loss e' leggermente peggiore
  (0,43462 -> 0,43483) e nei top5 l'ECE passa da 0,0014 a 0,0069. Non vale il rischio operativo: lasciare v1.
- I valori assoluti col voting completo sono ~0,0001 sotto quelli del confronto senza foresta; i delta coincidono.

### Accensione separata
`PLAYER_FEATURE_SET` vale per entrambi i mercati; `PLAYER_CARDS_FEATURE_SET` (se impostata) vale solo per i
cartellini e ha la precedenza. Per i soli marcatori: `PLAYER_FEATURE_SET=v3` e `PLAYER_CARDS_FEATURE_SET=v1`.
Il serving legge le colonne dal bundle, non dalla variabile.

### Costi del training v3 (macchina qui: 2 core usati, 316k righe)
| | v1 | v3 |
|---|---|---|
| Foresta, un fit completo (marcatori) | 132 s | 282 s |
| Walk-forward voting 4 fold (marcatori) | 328 s | 694 s |
| Job `scorer_training` completo | ~6-7 min (stima) | 823 s, picco 1,5 GB |
| Job `player_cards_training` completo | non misurato | 288 s, picco 1,2 GB |
| Costruzione dataset (marcatori / cartellini) | 46 s / 36 s | 74 s / 54 s |

Le predizioni ogni 10 minuti ricostruiscono lo storico: con un bundle v3 il dataset costa ~28 s (marcatori) e ~18 s
(cartellini) in piu' a ogni giro con partite in arrivo. Gli orari di default sono 04:30 (marcatori) e 04:45
(cartellini): su Railway, piu' lento, i due training possono sovrapporsi (i job sono thread dello stesso processo).

### Percorso di produzione verificato (DB clonato, registro e bucket finti in memoria)
`dataset_for_training` (segue la variabile) -> `train_candidate` (gara tra 4 famiglie, registra `feature_set: v3`)
-> `auto_promote` (AUTOMATICA, actor `auto:scorer_training` / `auto:player_cards_training`; mai `force`) ->
`load_production_bundle` -> `predict_upcoming`. Stato misto: variabile v3 con bundle production v1 continua a
prevedere con le 25 (19) colonne v1 e non carica `statistics`; bundle v3 promosso: il serving costruisce le colonne
extra e le righe coincidono con quelle del training (differenze <1e-3 solo sulle colonne basate sul tasso del ruolo,
per l'ordine dei dati). La promozione dei cartellini e' bloccata dal controllo per gruppo "coppe" (log loss meno di
0,005 sotto la baseline), che blocca anche v1: per i cartellini la promozione e' di fatto manuale.

### Difetto corretto
`predicted_lineups/predict.py` (formazioni probabili SportAPI7) costruiva il frame senza statistiche ne' colonne
extra: con un bundle v3 la previsione falliva con KeyError, catturata e ridotta a `"errore"` nel report (silenziosa);
con un bundle v2 usava NaN al posto delle statistiche. Ora carica `player_match_stats` / `statistics` come le
predizioni ufficiali, solo se il bundle le usa.
