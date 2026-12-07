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
