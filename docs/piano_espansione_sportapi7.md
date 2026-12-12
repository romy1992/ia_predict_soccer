# Piano di espansione SportAPI7 (dicembre 2026 → febbraio 2027)

Stato all'11/12/2026. Quota Pro: 15.000 chiamate al mese, condivisa con la produzione; rinnovo il 10/01.
Il giorno 11/12 restano 6.861 chiamate (12/12: 6.694). Ogni rapporto dei job formazioni e statistiche riporta
`quota_remaining`: ogni fase parte solo dopo aver controllato il consumo reale.

## Regole

- Ogni passo si chiude con il gate stessi fold (log loss, Brier, ECE, confronto col mercato dove esiste).
  Il modello di riferimento è sempre quello di produzione, addestrato su tutti i campionati.
- Se un passo non migliora, si ferma lì e la quota passa al passo successivo.
- La stessa chiave serve anche un altro progetto: 1.000 chiamate al mese restano sempre a lui.
  I job si fermano da soli quando ne restano 1.000 (variabile `SPORTAPI7_QUOTA_RESERVE`, default 1000).
- Margine per i job di produzione: altre 1.500 chiamate. Soglia totale da non pianificare: 2.500.
- Il consumo si vede in Impostazioni, scheda «Quota mensile SportAPI7» (barra con il segno della riserva).
- Addestramento in locale; i riaddestramenti in produzione li lancia l'utente con «Esegui ora».

## Consumo fisso della produzione (stima da verificare con `quota_remaining`)

| Job | Chiamate stimate |
|---|---|
| Formazioni probabili (7 competizioni) | fino a ~100 al giorno |
| Statistiche partite finite (14 competizioni) | ~30-40 al giorno a regime |
| Totale al mese | ~4.000-4.500 |

Restano circa 8.000 chiamate al mese per espandersi (15.000 − ~4.500 produzione − 1.000 altro progetto
− 1.500 margine).

## Fase 0 — dicembre (quota quasi zero)

1. Controllo del deploy: rapporto del job statistiche con `seeded` ≈ 5.477 e `quota_remaining`.
2. Tennis: il prossimo giro pubblica tie-break e game del 1° set; controllo della chiusura degli esiti.
3. Corner: riaddestramento con «Esegui ora» (ora la produzione ha tutto lo storico SportAPI7), poi gate.
4. Pagina `/dashboard/day`: una richiesta su 10 impiega 1,2-3,5 s (picchi di 5,6 s) quando i dati non sono
   in cache; da ottimizzare (0 chiamate).
5. Su Railway (api): cancellare la variabile vuota `PLAYERS_API_KEY`.
6. 31/12: promemoria scikit-learn (già programmato).
7. Licenza RapidAPI/SportAPI7 per l'uso nell'app: da verificare.
8. Se il consumo reale lo permette, campioni piccoli (≤ 500 chiamate): statistiche di servizio del tennis
   e posizioni medie, solo per capire se valgono la Fase 1/2.

## Fase 1 — gennaio, dal rinnovo (~8.000 chiamate)

| # | Passo | Chiamate | Serve a |
|---|---|---|---|
| 1 | Statistiche 2024/25 delle 14 competizioni | ~4.500 | Più storia per corner, gol attesi, cartellini; rifare i gate |
| 2 | Mappa dei tiri 2024/25 dei top 5 | ~1.750 | Marcatori con il doppio dello storico, contro la base di tutti i campionati |
| 3 | Quote storiche 1X2 del 1° tempo (Serie A, Premier, Liga 25/26) | ~1.000 | Modello 1X2 1° tempo confrontato col mercato |
| 4 | Statistiche di servizio tennis (ace, doppi falli, break) su ~750 partite | ~750 | Feature per vincente, game e tie-break; mercati ace se ci sono le quote |
| 5 | Voti dei tifosi (1X2, Goal/No Goal, prima a segnare) sulle ~2.000 partite abbinate più recenti | ~2.000 | «Noi contro loro» e prova come feature (deciso il 12/12) |

Con il passo 5 la Fase 1 sale a ~10.000 chiamate contro ~8.000 disponibili: all'avvio, in base a
`quota_remaining`, l'utente sceglie quale passo slitta a febbraio.

Passo 5, dettagli:
- `/api/v1/event/{id}/votes`. La votazione chiude al calcio d'inizio (12/12: due partite in corso, voti
  fermi per 11 minuti), quindi i voti delle partite passate sono pre-partita e si scaricano a posteriori.
- Insieme, le previsioni API-Football (`/predictions?fixture=`), che non usano la quota SportAPI7
  (API-Sports ha ~5.000 chiamate libere al giorno): prima un job di prova su poche partite passate per
  verificare che la previsione sia quella pre-partita, poi lo storico (~8.000 partite in due giorni).
- Confronto sugli stessi fold, per 1X2 e Goal/No Goal: voti e previsioni esterne contro bookmaker senza
  margine e contro il modello in uso; poi prova come feature con il gate stessi fold.
- Attese basse: i nostri modelli partono dalle quote; le previsioni API-Football usano forma e scontri
  diretti, già nelle quote. I voti sono l'unico segnale diverso (anche come squadra popolare sopravvalutata).

## Fase 2 — febbraio (espansione)

1. Formazioni probabili anche su Serie B, Eredivisie, Liga Portugal, Super Lig, Pro League,
   Conference League, Coppa Italia: marcatori e cartellini giocatori anche lì (~+2.000 al mese, da misurare).
2. Ciò che in Fase 1 ha superato il gate diventa giornaliero (es. statistiche di servizio del tennis).
3. Se la storia 2024/25 ha aiutato, statistiche 2023/24 (~4.500).
4. Posizioni medie, solo se il campione di dicembre è promettente.
5. Voti dei tifosi sulle altre ~3.500 partite abbinate, solo se il primo confronto (Fase 1, passo 5) è promettente.

## Già provato e chiuso (dicembre 2026)

- Cartellini squadra con statistiche SportAPI7 e ricalibrazione sulle quote: nessun guadagno su 3,5-5,5;
  over 6,5 −0,0037, troppo poco per un modello dedicato.
- Cartellini giocatori, 1X2 e doppia chance con statistiche SportAPI7: rumore.
- Marcatori con la mappa dei tiri (solo 25/26-26/27): contro la base di tutti i campionati −0,0001/−0,0010,
  non significativo. Da riprovare con la storia 2024/25 (Fase 1, passo 2).
- Tennis: risultato esatto in set scartato; tie-break e game del 1° set in produzione dall'11/12.
