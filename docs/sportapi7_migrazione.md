# Migrazione formazioni probabili: FotMob → SportAPI7

Stato al 2026-12-07. Documento di lavoro: cosa è fatto, cosa è deciso, cosa manca.

## Fatto

- **FantAppero dismesso.** Il middleware non lascia più passare `/players/*` con `X-Service-Key`: servono il login
  del pannello (commit `30fc1d8`, branch `claude/kind-mendel-4nzi42`, non ancora in `main`). Su Railway
  (progetto Soccer-Oracle, ambiente `dev`, servizio `api`) `PLAYERS_API_KEY` è stata svuotata: va cancellata a
  mano dal pannello.
- **Variabili Railway.** Da tenere: `RAPIDAPI_KEY` su `api` e `scheduler`, riusata per SportAPI7 (stesso nome,
  host diverso). Va verificato che sia la chiave dell'account RapidAPI con il piano Pro di SportAPI7. Nessuna
  variabile `FOTMOB_*` impostata.

## Situazione SportAPI7

- Dossier del fornitore: un solo endpoint per le formazioni, `GET /api/v1/event/{id}/lineups`, probabili e
  ufficiali insieme, distinte da `confirmed`. Spesso pubblicate circa 1 ora prima; prima può dare 404 (che consuma
  quota). Una probabile anticipata non è garantita: è il punto da misurare per primo.
- La chiave collegata alle sessioni cloud è su un account con piano BASIC (50 chiamate/mese, esaurito; reset verso
  il 19/12). Il Pro è su un altro account: per provare dal cloud va sostituita la chiave per l'host
  `sportapi7.p.rapidapi.com` nelle impostazioni dell'ambiente.
- Il job `fotmob_predicted_lineups` resta attivo finché SportAPI7 non è verificato.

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
neutro); restano invariati abbinamento dei nomi, controlli di affidabilità e calcolo delle probabilità. Quando FotMob
sarà eliminato, le parti comuni escono da `fotmob/`.

Stima a regime: circa 1.000–1.300 chiamate/mese (circa 10% del Pro), più l'avvio una tantum.

## Prime chiamate col Pro (5–6)

ID dei tornei; presenza di `shortName`, `jerseyNumber`, `dateOfBirthTimestamp`; `confirmed`; `missingPlayers`;
quanto prima del via compaiono le probabili.

## Aperto

- Su quale account o chiave c'è il Pro, e se `RAPIDAPI_KEY` su Railway è quella.
- Cancellare `PLAYERS_API_KEY` dal pannello Railway; controllare che `CORS_ORIGINS` non contenga domini FantAppero.
- Licenza d'uso commerciale dei dati SportAPI7 (non verificata).
