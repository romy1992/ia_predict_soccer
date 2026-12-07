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
  il 19/12). Non si sostituisce: le verifiche passano dalla sonda su Railway (sotto).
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

## Aperto

- Se `RAPIDAPI_KEY` su Railway è quella del Pro: lo dice il primo giro della sonda (serve il deploy da `main`).
- Cancellare `PLAYERS_API_KEY` dal pannello Railway; controllare che `CORS_ORIGINS` non contenga domini FantAppero.
- Licenza d'uso commerciale dei dati SportAPI7 (non verificata).
