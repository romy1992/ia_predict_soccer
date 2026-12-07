# Migrazione formazioni probabili: FotMob → SportAPI7

Stato al 2026-12-07. Documento di lavoro: cosa è fatto, cosa è deciso, cosa manca.

## Fatto

- **FantAppero dismesso.** Il middleware non lascia più passare `/players/*` con `X-Service-Key`: servono il login
  del pannello (commit `30fc1d8`, branch `claude/kind-mendel-4nzi42`, non ancora in `main`). Su Railway
  (progetto Soccer-Oracle, ambiente `dev`, servizio `api`) `PLAYERS_API_KEY` è stata svuotata: va cancellata a
  mano dal pannello.
- **Variabili Railway.** Da tenere: `RAPIDAPI_KEY` su `api` e `scheduler`, riusata per SportAPI7 (stesso nome,
  host diverso). Va verificato che sia la chiave dell'account RapidAPI con il piano Pro di SportAPI7. Le variabili
  `FOTMOB_*`, se presenti, non sono più lette e si possono cancellare.

## Situazione SportAPI7

- Dossier del fornitore: un solo endpoint per le formazioni, `GET /api/v1/event/{id}/lineups`, probabili e
  ufficiali insieme, distinte da `confirmed`. Spesso pubblicate circa 1 ora prima; prima può dare 404 (che consuma
  quota). Una probabile anticipata non è garantita: è il punto da misurare per primo.
- La chiave collegata alle sessioni cloud è su un account con piano BASIC (50 chiamate/mese, esaurito; reset verso
  il 19/12). Non si sostituisce: le verifiche passano dalla sonda su Railway (sotto).
- Codice FotMob eliminato (client, job `fotmob_predicted_lineups`, endpoint, test): le parti comuni stanno in
  `service_ia/predicted_lineups/` (nomi, rosa, tipi, validazione, snapshot, predizioni).

## Piano di abbinamento (come FotMob: per nome, mai a caso)

1. **Competizioni**: mappa fissa lega API-Sports → uniqueTournament SportAPI7 (da confermare alla prima
   chiamata): Serie A 23, Premier 17, LaLiga 8, Bundesliga 35, Ligue 1 34, Champions 7, Europa League 679.
   Stagione da `unique-tournament/{id}/seasons`, salvata.
2. **Squadre** (nuovo, tabella `sportapi7_team_map`, imparata una volta): nome con `names_match` + alias; se una
   sola squadra combacia e c'è una sola nostra partita entro 3 h, l'altra si deduce per eliminazione. Poi le
   partite si abbinano per ID squadra + orario.
3. **Partite** (`sportapi7_match_map`): `unique-tournament/{id}/season/{sid}/events/next/0` per competizione
   (circa 8 chiamate/giro), corrispondenza unica come `match_fixture` (scarto massimo 36 h).
4. **Giocatori** (`player_provider_link`, provider `sportapi7`): collegamento salvato → `shortName`
   ("L. Martínez", stesso formato delle formazioni API-Sports) → `name` con la catena FotMob (esatto, token,
   iniziale+cognome, cognome contenuto) → ruolo G/D/M/F solo come spareggio univoco → eliminazione quando arriva
   l'ufficiale (`learn_from_official` esteso a `sportapi7`).
5. **Avvio una tantum**: per le ultime 2–3 giornate, formazioni ufficiali SportAPI7 contro API-Sports della
   stessa partita (nome + eliminazione), circa 200 chiamate. Facoltativo: salvare il numero di maglia
   API-Sports in `player_lineup` come spareggio.

Codice: nuovo pacchetto `service_ia/sportapi7/` (client + parser che produce lo stesso `ParsedLineup` con un ID
neutro); restano invariati abbinamento dei nomi, controlli di affidabilità e calcolo delle probabilità. Le parti comuni
stanno in `service_ia/predicted_lineups/`.

Stima a regime: circa 1.000–1.300 chiamate/mese (circa 10% del Pro), più l'avvio una tantum.

## Job `sportapi7_predicted_lineups` (implementato)

"Formazioni probabili SportAPI7" in Impostazioni, acceso di default, ogni 4 ore; gira nel servizio `scheduler`
(serve `RAPIDAPI_KEY` con il piano SportAPI7 anche lì), "Esegui ora" nel servizio `api`.

- Codice: `backend/src/service_ia/sportapi7/` (`parse.py`, `mapping.py`, `sync.py`, `models.py`). Migrazione
  `5a7e3c9d1b42`: tabelle `sportapi7_season` (stagione per torneo, ricontrollata ogni 7 giorni),
  `sportapi7_team_map`, `sportapi7_match_map`, colonna `provider` sugli snapshot. Migrazione `7e4b2c9a6d13`:
  tabelle rinominate `lineup_snapshot`/`lineup_player`, colonne `provider_match_id`/`provider_player_id`/
  `home_team_provider_id`/`away_team_provider_id`, eliminata `fotmob_match_map` (dati FotMob restano con
  `provider = "fotmob"`).
- Formazioni salvate in `lineup_snapshot`/`lineup_player` con `provider = "sportapi7"` (ID evento in
  `provider_match_id`, ID giocatore in `provider_player_id`); ultimo snapshot con avvisi:
  `GET /predicted-lineups/{fixture_id}`; `/players/*`,
  pannello e `learn_from_official` leggono il provider dallo snapshot. Payload senza le statistiche per giocatore.
- Abbinamento: squadre per collegamento salvato, poi nome, poi eliminazione nella stessa fascia di 3 ore;
  partite entro 36 h (`teams_and_kickoff` entro 3 h, altrimenti `teams_same_day`, che non dà predizioni).
  Giocatori: collegamento `sportapi7` salvato, `shortName`, nome completo (`predicted_lineups.roster`), eliminazione
  all'arrivo dell'ufficiale. Se la squadra scritta sui giocatori non è quella imparata lo snapshot è rifiutato.
- Chiamate per giro: elenco eventi solo per i tornei con partite da abbinare (più la stagione una volta a
  settimana), poi una formazione per partita non aggiornata da 6 ore; un'ufficiale non si richiede più.
  Tetto 80 per giro.
- Variabili: `SPORTAPI7_LINEUP_INTERVAL_MINUTES` (240), `SPORTAPI7_HORIZON_HOURS` (36),
  `SPORTAPI7_REFRESH_HOURS` (6), `SPORTAPI7_MAX_REQUESTS_PER_RUN` (80), `SPORTAPI7_RAPIDAPI_HOST`.

## Sonda SportAPI7 (job `sportapi7_probe`)

Le verifiche si fanno da Railway con la `RAPIDAPI_KEY` del servizio, non dalle sessioni cloud: la chiave non
esce da Railway. Codice in `backend/src/service_ia/sportapi7/` (`client.py`, `competitions.py`, `probe.py`).

- Job "Sonda SportAPI7" in Impostazioni, **spento di default**: si lancia con "Esegui ora" (endpoint
  `POST /jobs/sportapi7-probe`, gira nel servizio `api`). Nessuna scrittura a DB.
- Al massimo 25 chiamate (`SPORTAPI7_PROBE_MAX_REQUESTS`), circa 18–19 in un giro normale: 7 stagioni, 7 elenchi
  `events/next/0`, 1 `events/last/0` di Serie A, 1 formazione ufficiale, fino a 3 formazioni delle partite in
  arrivo nelle prossime 48 h.
- Rapporto nella cronologia job e nei log del servizio `api`, riga `sportapi7_probe report=`:
  - `tournaments`: stagione corrente per ogni ID, `name_ok` se il nome contiene la competizione attesa;
  - `matches`: per lega, eventi abbinati alle nostre partite NS (stessi nomi, scarto massimo 36 h, una sola
    corrispondenza), non abbinati con le nostre partite nella stessa fascia di 3 h (servono per gli alias),
    `one_side` quando combacia una sola squadra (il caso che risolve la tabella squadre);
  - `official_lineup`: ultima partita finita di Serie A, preferendo una a DB con la formazione API-Sports; campi
    presenti e `vs_api_sports` (quanti `shortName` coincidono esatti, normalizzati, per nome completo, nessuno);
  - `upcoming_lineups`: per le prime partite in arrivo, `found` (404 o no), `confirmed`, `hours_to_kickoff`.
- Esito: chiave rifiutata (`not subscribed`) o quota mensile esaurita mettono il job in errore con il
  messaggio di RapidAPI, e quello dice se la `RAPIDAPI_KEY` di Railway è quella del Pro.

Per misurare quanto prima compaiono le probabili basta rilanciare la sonda a distanza di ore prima di una
giornata; la misura stabile la darà il job vero, che salva l'ora del primo snapshot.

## Esito della sonda (2026-12-07, chiave Pro di prova su `api`)

19 chiamate, nessun errore. Verdetto: SportAPI7 è adatto.

- ID dei 7 tornei corretti, stagioni 26/27: Serie A 95836, Premier 96668, LaLiga 97268, Bundesliga 97464,
  Ligue 1 96127, Champions 96518, Europa League 96522.
- Ufficiale Milan-Parma: `confirmed: true`; `shortName`, maglia, data di nascita e ruolo per tutti (panchina
  compresa); `missingPlayers` presente (`type: missing`, `reason` 1/4). Contro la formazione API-Sports, su 47:
  35 `shortName` esatti, 2 normalizzati, 5 per nome completo, 5 da catena/eliminazione.
- Probabili presenti a 8,3, 10,6 e 10,8 ore dal via (`confirmed: false`, 11 titolari, indisponibili). Anticipo
  massimo non ancora misurato (la sonda guarda solo le prime 3 partite entro 48 h).
- Partite abbinate per solo nome: Serie A 11/12, Champions 11/18, Premier 5/10, LaLiga 5/11, Bundesliga 3/9,
  Ligue 1 3/9, Europa League 5/18. Quasi tutti i mancati hanno una squadra che combacia (`one_side`): serve la
  tabella squadre imparata. Nomi SportAPI7 tipici: "SSC Napoli", "Liverpool FC", "Leeds United", "Brighton & Hove
  Albion", "TSG Hoffenheim", "Borussia M'gladbach", "OGC Nice", "LOSC Lille", "Stade Rennais", "Stade Brestois".
- LaLiga: Villarreal-Rayo e Málaga-Barcelona con orario diverso di circa un giorno tra SportAPI7 e il DB
  (abbinate comunque entro 36 h).
- Log: il servizio `api` scriveva a DEBUG (botocore) oltre il limite di Railway e i messaggi venivano scartati;
  corretto in `85b16cc`.

## Aperto

- Se `RAPIDAPI_KEY` su Railway è quella del Pro: lo dice il primo giro della sonda (serve il deploy da `main`).
- Cancellare `PLAYERS_API_KEY` dal pannello Railway; controllare che `CORS_ORIGINS` non contenga domini FantAppero.
- Licenza d'uso commerciale dei dati SportAPI7 (non verificata).
