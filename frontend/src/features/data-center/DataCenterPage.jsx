import { useMemo, useState } from "react";
import JobRunProgress from "../shared/JobRunProgress";

function parseCsvInts(value) {
  if (!value || !value.trim()) {
    return undefined;
  }
  const values = value
    .split(",")
    .map((item) => item.trim())
    .filter(Boolean)
    .map((item) => Number(item))
    .filter((item) => Number.isInteger(item));
  return values.length > 0 ? values : undefined;
}

const ROME_TIME = new Intl.DateTimeFormat("it-IT", {
  timeZone: "Europe/Rome",
  day: "2-digit",
  month: "2-digit",
  year: "numeric",
  hour: "2-digit",
  minute: "2-digit",
  second: "2-digit",
});

const JOBS_PAGE_SIZE = 10;

// Avvio del job (non l'ultimo aggiornamento della riga): i job lanciati da «Aggiorna tutto» stanno sopra di lui.
function jobStartIso(row) {
  return row.started_at || row.queued_at || row.timestamp || "";
}

function formatJobTime(iso) {
  if (!iso) {
    return "-";
  }
  const date = new Date(iso);
  return Number.isNaN(date.getTime()) ? iso : ROME_TIME.format(date);
}

function jobStatusClass(status) {
  const value = String(status || "").toLowerCase();
  if (["success", "completed", "ok", "done"].includes(value)) return "value-play";
  if (["failed", "error"].includes(value)) return "value-no-bet";
  if (["running", "queued", "pending"].includes(value)) return "value-borderline";
  return "value-unavailable";
}

export default function DataCenterPage({
  asyncRun,
  onChangeAsyncRun,
  onRunHistoricalImport,
  onRunTodayUpdate,
  onRunFutureSync,
  onRunSettlement,
  jobsRows,
  onRefreshJobs,
  opsMessage,
  health,
  quotaExhausted,
  runRows = {},
}) {
  const [fromDate, setFromDate] = useState("");
  const [toDate, setToDate] = useState("");
  const [targetDate, setTargetDate] = useState("");
  const [daysAhead, setDaysAhead] = useState("7");
  const [statuses, setStatuses] = useState("FT-AET-PEN-ABD");
  const [seasonsInput, setSeasonsInput] = useState("");
  const [leaguesInput, setLeaguesInput] = useState("");
  const [localError, setLocalError] = useState("");
  const [isSubmitting, setIsSubmitting] = useState(false);

  const parsedSeasons = useMemo(() => parseCsvInts(seasonsInput), [seasonsInput]);
  // Dal piu' recente al piu' vecchio per ora di avvio, 10 per pagina.
  const orderedJobs = useMemo(
    () => [...jobsRows].sort((a, b) => (Date.parse(jobStartIso(b)) || 0) - (Date.parse(jobStartIso(a)) || 0)),
    [jobsRows]
  );
  const [jobsPage, setJobsPage] = useState(1);
  const jobsPageCount = Math.max(1, Math.ceil(orderedJobs.length / JOBS_PAGE_SIZE));
  const currentJobsPage = Math.min(jobsPage, jobsPageCount);
  const pagedJobs = orderedJobs.slice((currentJobsPage - 1) * JOBS_PAGE_SIZE, currentJobsPage * JOBS_PAGE_SIZE);
  const parsedLeagues = useMemo(() => parseCsvInts(leaguesInput), [leaguesInput]);

  // `isSubmitting` copre solo l'invio della POST (quasi istantaneo con
  // `async_run`, torna subito a false) - il job in background puo' girare
  // per minuti dopo. Un'azione resta "in corso" finche' il job tracciato in
  // `runRows` non raggiunge uno stato finale (polling via `JobRunProgress`,
  // stesso meccanismo di "Esegui ora" in Impostazioni).
  const isRunActive = (row) => ["queued", "running"].includes(row?.status);
  const importRunning = isSubmitting || isRunActive(runRows.import);
  const todayUpdateRunning = isSubmitting || isRunActive(runRows.todayUpdate);
  const futureSyncRunning = isSubmitting || isRunActive(runRows.futureSync);
  const settlementRunning = isSubmitting || isRunActive(runRows.settlement);

  async function runAction(action) {
    setLocalError("");
    setIsSubmitting(true);
    try {
      await action();
      await onRefreshJobs();
    } catch (err) {
      const message = err instanceof Error ? err.message : String(err);
      setLocalError(message);
    } finally {
      setIsSubmitting(false);
    }
  }

  async function handleHistoricalImport() {
    if (!fromDate || !toDate) {
      setLocalError("Inserisci from_date e to_date per import storico.");
      return;
    }
    if (fromDate > toDate) {
      setLocalError("from_date deve essere minore o uguale a to_date.");
      return;
    }

    await runAction(() =>
      onRunHistoricalImport({
        async_run: asyncRun,
        from_date: fromDate,
        to_date: toDate,
        statuses,
        seasons: parsedSeasons,
        leagues: parsedLeagues,
      })
    );
  }

  async function handleTodayUpdate() {
    await runAction(() =>
      onRunTodayUpdate({
        async_run: asyncRun,
        target_date: targetDate || undefined,
        seasons: parsedSeasons,
        leagues: parsedLeagues,
      })
    );
  }

  async function handleFutureSync() {
    const parsedDays = Number(daysAhead);
    if (!Number.isInteger(parsedDays) || parsedDays < 1) {
      setLocalError("days_ahead deve essere un intero >= 1.");
      return;
    }

    await runAction(() =>
      onRunFutureSync({
        async_run: asyncRun,
        days_ahead: parsedDays,
        seasons: parsedSeasons,
        leagues: parsedLeagues,
      })
    );
  }

  async function handleSettlement() {
    await runAction(() =>
      onRunSettlement({
        async_run: asyncRun,
        from_date: fromDate || undefined,
        to_date: toDate || undefined,
        seasons: parsedSeasons,
        leagues: parsedLeagues,
      })
    );
  }

  return (
    <section className="stack">
      <section className="panel">
        <div className="panel-header">
          <h3>Data Center</h3>
        </div>
        <p className="muted">
          L'azione combinata <strong>"ieri (risultati+quote) + prossimi 7 giorni, tutti i campionati censiti"</strong>{" "}
          si esegue ora dal bottone <strong>"Aggiorna tutto"</strong> nella sidebar (sempre visibile, in ogni
          pagina) - oppure automaticamente ogni giorno tramite il job schedulato "Aggiorna tutto (ieri + prossimi
          giorni)" (attiva/disattiva in <strong>Impostazioni</strong>). Qui sotto trovi invece le azioni granulari su
          partite disputate/prossime - utili per backfill/debug su intervalli o leghe specifiche - eseguibili
          manualmente o gia' coperte dai rispettivi job schedulati (anch'essi in Impostazioni).
        </p>
        <label className="check">
          <input type="checkbox" checked={asyncRun} onChange={(e) => onChangeAsyncRun(e.target.checked)} />
          <span>Esegui azioni sotto in background (async)</span>
        </label>
        {quotaExhausted && (
          <div className="error-box">
            ⚠️ Quota API-Sports al 100% per oggi: "Import storico", "Aggiorna oggi" e "Sync future" sono disabilitati
            (chiamano il provider esterno) fino al reset di mezzanotte UTC. "Settlement finali" resta disponibile
            (lavora solo sui dati gia' a DB, nessuna chiamata API-Sports).
          </div>
        )}
        {localError && <div className="error-box">Errore: {localError}</div>}
        {opsMessage && <pre className="code-block">{opsMessage}</pre>}
      </section>

      <div className="detail-grid">
        <section className="panel">
          <div className="panel-header">
            <h3>Partite disputate</h3>
          </div>
          <p className="muted">
            Recupera risultati, statistiche e quote finali delle partite gia' concluse (per un intervallo di date a
            scelta) e riconcilia il settlement.
          </p>

          <div className="inline-form">
            <label>
              Seasons (csv)
              <input
                value={seasonsInput}
                onChange={(e) => setSeasonsInput(e.target.value)}
                placeholder="es. 2025,2026"
              />
            </label>

            <label>
              Leagues (csv)
              <input
                value={leaguesInput}
                onChange={(e) => setLeaguesInput(e.target.value)}
                placeholder="es. 135,39,140"
              />
            </label>

            <label>
              Statuses
              <input
                value={statuses}
                onChange={(e) => setStatuses(e.target.value)}
                placeholder="FT-AET-PEN-ABD"
              />
            </label>
          </div>

          <div className="inline-form" style={{ marginTop: 10 }}>
            <label>
              From date
              <input type="date" value={fromDate} onChange={(e) => setFromDate(e.target.value)} />
            </label>
            <label>
              To date
              <input type="date" value={toDate} onChange={(e) => setToDate(e.target.value)} />
            </label>
          </div>

          <div className="inline-form" style={{ marginTop: 10 }}>
            <button className="btn-primary" disabled={importRunning || quotaExhausted} onClick={handleHistoricalImport}>
              {importRunning ? (<><span className="spinner spinner-dark" />In corso...</>) : "Import storico"}
            </button>
            <button className="btn-secondary" disabled={settlementRunning} onClick={handleSettlement}>
              {settlementRunning ? (<><span className="spinner spinner-dark" />In corso...</>) : "Settlement finali"}
            </button>
          </div>
          <JobRunProgress row={runRows.import} />
          <JobRunProgress row={runRows.settlement} />
        </section>

        <section className="panel">
          <div className="panel-header">
            <h3>Partite prossime</h3>
          </div>
          <p className="muted">
            Sincronizza le partite non ancora giocate: aggiorna lo stato/quote di una data specifica oppure carica il
            calendario dei prossimi N giorni.
          </p>

          <div className="inline-form">
            <label>
              Target date
              <input type="date" value={targetDate} onChange={(e) => setTargetDate(e.target.value)} />
            </label>
            <button className="btn-primary" disabled={todayUpdateRunning || quotaExhausted} onClick={handleTodayUpdate}>
              {todayUpdateRunning ? (<><span className="spinner" />In corso...</>) : "Aggiorna oggi"}
            </button>
          </div>
          <JobRunProgress row={runRows.todayUpdate} />

          <div className="inline-form" style={{ marginTop: 10 }}>
            <label>
              Days ahead
              <input value={daysAhead} onChange={(e) => setDaysAhead(e.target.value)} />
            </label>
            <button className="btn-primary" disabled={futureSyncRunning || quotaExhausted} onClick={handleFutureSync}>
              {futureSyncRunning ? (<><span className="spinner" />In corso...</>) : "Sync future"}
            </button>
          </div>
          <JobRunProgress row={runRows.futureSync} />
        </section>
      </div>

      <section className="panel">
        <div className="panel-header">
          <h3>Stato servizio</h3>
          <button className="btn-secondary" onClick={onRefreshJobs}>Aggiorna jobs</button>
        </div>
        <details className="service-details">
          <summary>Mostra dettaglio (JSON)</summary>
          <pre className="code-block">{JSON.stringify(health, null, 2)}</pre>
        </details>
      </section>

      <section className="panel">
        <div className="panel-header">
          <h3>Storico jobs</h3>
          <span className="pill">{jobsRows.length}</span>
        </div>

        <div className="table-wrap">
          <table className="table-cards">
            <thead>
              <tr>
                <th>Avvio (ora italiana)</th>
                <th>Job id</th>
                <th>Tipo</th>
                <th>Stato</th>
                <th>Durata (s)</th>
              </tr>
            </thead>
            <tbody>
              {pagedJobs.map((row, idx) => (
                <tr key={`${row.job_id || "job"}-${idx}`}>
                  <td data-label="Avvio">{formatJobTime(jobStartIso(row))}</td>
                  <td data-label="Job id">{row.job_id || "-"}</td>
                  <td data-label="Tipo">{row.job_type || "-"}</td>
                  <td data-label="Stato"><span className={`value-badge ${jobStatusClass(row.status)}`}>{row.status || "-"}</span></td>
                  <td data-label="Durata (s)">{Number(row.duration_seconds || 0).toFixed(2)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        {jobsPageCount > 1 && (
          <div className="jobs-pager">
            <button
              className="btn-secondary"
              disabled={currentJobsPage <= 1}
              onClick={() => setJobsPage(currentJobsPage - 1)}
            >
              ‹ Più recenti
            </button>
            <span>Pagina {currentJobsPage} di {jobsPageCount}</span>
            <button
              className="btn-secondary"
              disabled={currentJobsPage >= jobsPageCount}
              onClick={() => setJobsPage(currentJobsPage + 1)}
            >
              Più vecchi ›
            </button>
          </div>
        )}
      </section>
    </section>
  );
}