# Anagrafica giocatori (API-Sports + SportAPI7)

Una riga per persona in `player_identity`, con un collegamento per provider in `player_provider_link`
(ID del provider, nome come lo scrive il provider, metodo di abbinamento, fiducia, origine). API-Sports è il
contenitore principale: gli ID di modelli e storico restano i suoi. Migrazione Alembic: `d2e3f4a5b6c7`.

## Come si popola
1. **API-Sports**: ogni giocatore già in `player_lineup` ha un'identità (nessuna chiamata API).
2. **SportAPI7**: il job `sportapi7_predicted_lineups` salva ogni abbinamento univoco trovato e, dal giro dopo, usa il
   collegamento salvato senza rifare il confronto per nome.
3. **Formazione ufficiale**: quando arriva, i titolari SportAPI7 rimasti senza abbinamento si abbinano per eliminazione
   (un solo buco per squadra) e quelli già abbinati vengono confermati.
4. **Manuale / altri progetti**: `POST /players/links`. Un collegamento `manual` o `external_project` non viene mai
   sovrascritto da uno automatico.

## API (sola lettura tranne `links` e `sync`)
Accesso: solo con il login del pannello. L'accesso con `X-Service-Key` (`PLAYERS_API_KEY`) usato da FantAppero è
dismesso dal 2026-12-07.

- `GET /players/lookup?provider=sportapi7&provider_id=123` oppure `?name=Lautaro Martinez&team_id=505&birth_date=1997-08-22`
  → `status` = `found` | `ambiguous` (candidati, nessuna scelta) | `not_found`; `method` e `confidence`.
  La data di nascita esclude gli omonimi con data diversa e alza la fiducia.
- `GET /players/lineups/{fixture_id}?prefer=official|predicted` → formazione con `api_sports_id`, `sportapi7_id` (ufficiale) o
  `provider_player_id` (prevista) e `identity_id` di ogni giocatore. `lineup_type` = `official` (API-Sports, completa) oppure `predicted` (SportAPI7).
  L'ufficiale sostituisce la prevista semplicemente perché esiste.
- `GET /players/lineups?fixture_ids=1,2,3&prefer=official|predicted` → stessa risposta per più partite (massimo 50):
  `{"count", "fixtures": [...]}`.
- `POST /players/links/bulk` `{"links": [{api_sports_id, sportapi7_id?, name?, birth_date?}], "source": ...}` (massimo 500).
- `POST /players/links` `{api_sports_id, sportapi7_id?, name?, birth_date?, source: external_project|manual}`.
- `POST /players/sync` aggiorna l'anagrafica e fa imparare dalle formazioni ufficiali recenti.

## Cosa non fa
Non sceglie tra omonimi senza un criterio (data di nascita, ruolo, recenza di almeno 60 giorni). Un nome non
trovato resta non trovato. Non scambia mai un ID SportAPI7 per un ID API-Sports.

## Campi di ogni giocatore nelle formazioni
`name`, `position` (G/D/M/F, ruolo storico), `api_sports_id` (nullo se non abbinato), `provider_player_id`, `identity_id`,
`status` (`starter` | `bench` | `unavailable`), `mapped` (bool), `method` e `confidence` dell'abbinamento (ufficiale
API-Sports: `provider_id`, 1.0; previsto: nome esatto 0.9, ordine invertito 0.85, iniziale+cognome 0.8, cognome
contenuto 0.75, per eliminazione 0.8, collegamento salvato = la fiducia del collegamento), `shirt_number` (solo
nelle previste) e `absence` per gli indisponibili: `{type, expected_return, expected_return_date, certainty}`.
Nelle previste `unmapped_starters` conta i titolari senza ID API-Sports: chi li ha nel proprio database (rosa, maglia,
data di nascita) può abbinarli e rimandarli con `POST /players/links` o `/links/bulk`; da quel momento restano salvati.

I collegamenti `fotmob` già salvati restano a DB come storico; FotMob non è più usato (dicembre 2026).
