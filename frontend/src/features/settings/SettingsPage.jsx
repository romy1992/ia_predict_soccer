import { useEffect, useState } from "react";
import JobRunProgress from "../shared/JobRunProgress";
import AccountCredentialsSection from "./AccountCredentialsSection";

function pad2(value) {
  return String(value).padStart(2, "0");
}

/**
 * Editor inline dell'orario/intervallo di un job (2026-09-09): la forma dei
 * campi dipende da `schedule_kind` (vedi `src/jobs/job_settings.py`) -
 * "daily" mostra un time picker HH:MM, "interval_minutes"/"interval_seconds"
 * un semplice input numerico. Il salvataggio ha effetto immediato lato
 * server (nessun restart), quindi qui basta chiamare `onSave`/`onReset` e
 * lasciare che la riga del job si aggiorni dalla risposta.
 */
function JobScheduleEditor({ job, saving, onSave, onReset }) {
  const schedule = job.schedule || {};
  const [timeValue, setTimeValue] = useState(
    schedule.hour !== undefined ? `${pad2(schedule.hour)}:${pad2(schedule.minute)}` : "00:00"
  );
  const [intervalValue, setIntervalValue] = useState(
    schedule.interval_minutes ?? schedule.interval_seconds ?? 0
  );
  const [localError, setLocalError] = useState("");

  useEffect(() => {
    if (job.schedule_kind === "daily") {
      setTimeValue(`${pad2(job.schedule?.hour ?? 0)}:${pad2(job.schedule?.minute ?? 0)}`);
    } else if (job.schedule_kind === "interval_minutes") {
      setIntervalValue(job.schedule?.interval_minutes ?? 0);
    } else if (job.schedule_kind === "interval_seconds") {
      setIntervalValue(job.schedule?.interval_seconds ?? 0);
    }
  }, [job.schedule_kind, job.schedule?.hour, job.schedule?.minute, job.schedule?.interval_minutes, job.schedule?.interval_seconds]);

  async function handleSaveDaily() {
    setLocalError("");
    const [hourStr, minuteStr] = timeValue.split(":");
    const hour = Number(hourStr);
    const minute = Number(minuteStr);
    if (Number.isNaN(hour) || Number.isNaN(minute)) {
      setLocalError("Orario non valido.");
      return;
    }
    try {
      await onSave(job.job_id, { hour, minute });
    } catch (err) {
      setLocalError(err instanceof Error ? err.message : String(err));
    }
  }

  async function handleSaveInterval() {
    setLocalError("");
    const value = Number(intervalValue);
    if (Number.isNaN(value)) {
      setLocalError("Valore non valido.");
      return;
    }
    const key = job.schedule_kind === "interval_seconds" ? "interval_seconds" : "interval_minutes";
    try {
      await onSave(job.job_id, { [key]: value });
    } catch (err) {
      setLocalError(err instanceof Error ? err.message : String(err));
    }
  }

  async function handleReset() {
    setLocalError("");
    try {
      await onReset(job.job_id);
    } catch (err) {
      setLocalError(err instanceof Error ? err.message : String(err));
    }
  }

  const unitLabel = job.schedule_kind === "interval_seconds" ? "secondi" : "minuti";

  return (
    <div className="settings-job-schedule">
      {job.schedule_kind === "daily" ? (
        <input
          type="time"
          value={timeValue}
          disabled={saving}
          onChange={(e) => setTimeValue(e.target.value)}
          onBlur={handleSaveDaily}
        />
      ) : (
        <div className="settings-job-schedule-interval">
          <input
            type="number"
            min="1"
            value={intervalValue}
            disabled={saving}
            onChange={(e) => setIntervalValue(e.target.value)}
            onBlur={handleSaveInterval}
          />
          <span className="muted">{unitLabel}</span>
        </div>
      )}
      {!job.schedule_is_default && (
        <button className="btn-link" disabled={saving} onClick={handleReset} title="Torna al valore di default">
          ripristina default
        </button>
      )}
      {saving && <small className="muted">Salvataggio...</small>}
      {localError && <small className="error-text">{localError}</small>}
    </div>
  );
}

/**
 * Quota mensile SportAPI7 (2026-12-11). La chiave RapidAPI e' condivisa con un altro progetto: ogni mese
 * gli restano `reserve_calls` chiamate e i job si fermano li'. La tacca sulla barra segna quella soglia.
 */
export function SportApi7QuotaPanel({ quota, loading, error, onRefresh }) {
  const ok = Boolean(quota?.available);
  const percentage = ok ? quota.used_percentage : null;
  const threshold = ok ? quota.reserve_threshold_percentage : null;
  const barClass = !ok ? "" : quota.reserve_reached ? "danger" : percentage >= 80 ? "warning" : "ok";
  const fmt = (value) => (typeof value === "number" ? value.toLocaleString("it-IT") : "?");
  const date = (iso) => (iso ? new Date(iso).toLocaleString("it-IT", { dateStyle: "short", timeStyle: "short" }) : "n/d");
  return (
    <section className="panel" aria-label="Quota mensile SportAPI7">
      <div className="panel-header">
        <h3>Quota mensile SportAPI7</h3>
        {onRefresh && (
          <button className="btn-secondary" onClick={onRefresh} disabled={loading} title="Consuma 1 chiamata SportAPI7">
            {loading ? "Verifica in corso..." : "Aggiorna"}
          </button>
        )}
      </div>
      <p className="muted">
        Formazioni probabili e statistiche partita. La stessa chiave serve anche un altro progetto: ogni mese gli
        restano <strong>{fmt(quota?.reserve_calls ?? 1000)}</strong> chiamate e i job si fermano a quella soglia.
      </p>
      {error && <div className="error-box">Errore: {error}</div>}
      {ok ? (
        <>
          <div className="quota-bar">
            <div className={`quota-bar-fill ${barClass}`} style={{ width: `${Math.min(Math.max(percentage ?? 0, 0), 100)}%` }} />
            {typeof threshold === "number" && (
              <div className="quota-bar-threshold" style={{ left: `${threshold}%` }} title="Soglia: riserva per l'altro progetto" />
            )}
          </div>
          <div className="quota-meta">
            <strong>{percentage}%</strong> usata &middot; {fmt(quota.used)} / {fmt(quota.monthly_limit)} chiamate &middot;{" "}
            {fmt(quota.remaining)} rimaste, di cui <strong>{fmt(quota.usable_remaining)}</strong> per questa app
          </div>
          <small className="muted">
            {quota.reserve_reached
              ? "Soglia raggiunta: i job SportAPI7 sono fermi fino al rinnovo. "
              : `Soglia a ${fmt(quota.monthly_limit - quota.reserve_calls)} chiamate usate. `}
            Rinnovo: {date(quota.reset_at)} &middot; ultimo aggiornamento: {date(quota.updated_at)}
            {quota.message ? ` — ${quota.message}` : ""}
          </small>
        </>
      ) : (
        <div className="info-box">{quota?.message || "Nessun valore registrato."}</div>
      )}
    </section>
  );
}

function quotaBarClass(percentage) {
  if (percentage === null || percentage === undefined) {
    return "";
  }
  if (percentage >= 90) {
    return "danger";
  }
  if (percentage >= 70) {
    return "warning";
  }
  return "ok";
}

/**
 * Pagina Impostazioni: attivazione/disattivazione dei job schedulati in
 * background (nessun restart necessario, effetto dal prossimo giro dello
 * scheduler - vedi `src/jobs/job_settings.py`) + barra di avanzamento della
 * quota giornaliera del provider esterno API-Sports.
 *
 * Il caricamento automatico (mount + polling) legge solo la cache locale
 * (`GET /settings/quota`, nessuna chiamata reale consumata) e puo' quindi
 * mostrare una STIMA disallineata dalla realta'. Il bottone "Aggiorna"
 * invece interroga DAVVERO API-Sports (`POST /settings/quota/refresh`,
 * endpoint ufficiale `/status`) e mostra il numero autoritativo, identico
 * a quello della dashboard account api-sports.io (bug diagnosticato
 * 2026-09-05: la vecchia versione poteva mostrare 0% con la quota reale
 * gia' al 100%, perche' non faceva mai un vero controllo).
 */
/**
 * Avanzamento di un job lanciato con "Esegui ora" (2026-09-21).
 *
 * Non tutti i job sanno dire a che punto sono: solo quelli che popolano
 * `summary.percent` (oggi il ricalcolo previsioni) possono mostrare una
 * barra a percentuale. Per tutti gli altri si usa la barra indeterminata,
 * che dice "sto lavorando" senza inventare un avanzamento che il backend
 * non ha mai comunicato.
 */
/**
 * Avanzamento complessivo di "Aggiorna tutto manualmente" (2026-09-26):
 * conteggio job completati/totali, MAI una percentuale ricavata dai
 * `summary.percent` per-job - solo 1-2 job li comunicano davvero, gli
 * altri sono spinner indeterminati, quindi una media sarebbe un numero
 * inventato. Il job "corrente" mostra comunque la sua barra individuale
 * (vedi `JobRunProgress`) esattamente come nel caso singolo.
 */
function BatchRunProgress({ batchRun, currentJobLabel, onStop }) {
  if (!batchRun.active) {
    return batchRun.message ? <div className="info-box">{batchRun.message}</div> : null;
  }
  const percent = batchRun.total > 0 ? Math.round((batchRun.completed / batchRun.total) * 100) : 0;
  return (
    <div className="settings-batch-progress">
      <div className="panel-header">
        <strong>
          {batchRun.group === "retrain" ? "Retrain tutto manualmente" : "Aggiorna tutto manualmente"}: {batchRun.completed}/{batchRun.total} completati
          {currentJobLabel ? ` — in corso: ${currentJobLabel}` : ""}
        </strong>
        {onStop && (
          <button className="btn-secondary" onClick={onStop} title="Non lancia i job successivi in coda; quello in corso in questo momento finisce comunque">
            Ferma
          </button>
        )}
      </div>
      <div
        className="progress-bar determinate"
        role="progressbar"
        aria-valuemin={0}
        aria-valuemax={100}
        aria-valuenow={percent}
        aria-label="Avanzamento Aggiorna tutto manualmente"
      >
        <div className="progress-bar-value" style={{ width: `${Math.max(4, percent)}%` }} />
      </div>
    </div>
  );
}

export default function SettingsPage({
  onLogout,
  jobs = [],
  isLoading,
  error,
  savingJobId,
  onToggleJob,
  onRefreshJobs,
  scheduleSavingJobId,
  onSaveSchedule,
  onResetSchedule,
  runningJobId,
  runFeedback = {},
  runRows = {},
  onRunJob,
  batchRun = { active: false, total: 0, completed: 0, currentJobId: null },
  onRunAllJobs,
  onStopBatch,
  quota,
  quotaLoading,
  quotaError,
  onRefreshQuota,
  quotaPaused,
  quotaPausedSince,
  sportApi7Quota,
  sportApi7QuotaLoading,
  sportApi7QuotaError,
  onRefreshSportApi7Quota,
}) {
  // Schede (2026-12-10): "quotidiani" (dati e previsioni), "retrain" (addestramenti), "credenziali".
  const [tab, setTab] = useState("quotidiani");
  const isRetrainTab = tab === "retrain";
  const visibleJobs = jobs.filter((job) => (isRetrainTab ? job.group === "retrain" : job.group !== "retrain"));
  const batchHere = (batchRun.group || "quotidiani") === (isRetrainTab ? "retrain" : "quotidiani");
  const percentage = quota?.daily_used_percentage ?? null;
  const barWidth = Math.min(Math.max(percentage ?? 0, 0), 100);
  const barClass = quotaBarClass(percentage);
  const isLive = quota?.source === "live";

  const activeJobs = jobs.filter((job) => job.enabled).length;

  return (
    <section className="stack settings-page">
      <section className="settings-summary">
        <article className="stat-card">
          <span>Account</span>
          <strong className="settings-summary-small">Sessione attiva</strong>
          <button className="btn-secondary" onClick={onLogout}>
            Logout
          </button>
        </article>
        <article className="stat-card">
          <span>Quota API-Sports{quota?.available ? (isLive ? " · reale" : " · stima") : ""}</span>
          <strong>{percentage !== null ? `${percentage}%` : "n/d"}</strong>
          {quota?.available && (
            <div className="quota-bar">
              <div className={`quota-bar-fill ${barClass}`} style={{ width: `${barWidth}%` }} />
            </div>
          )}
        </article>
        <article className="stat-card">
          <span>Quota SportAPI7 (mese)</span>
          <strong>
            {sportApi7Quota?.available ? `${(sportApi7Quota.usable_remaining ?? 0).toLocaleString("it-IT")} disponibili` : "n/d"}
          </strong>
          {sportApi7Quota?.available && (
            <div className="quota-bar">
              <div
                className={`quota-bar-fill ${sportApi7Quota.reserve_reached ? "danger" : sportApi7Quota.used_percentage >= 80 ? "warning" : "ok"}`}
                style={{ width: `${Math.min(Math.max(sportApi7Quota.used_percentage ?? 0, 0), 100)}%` }}
              />
              <div className="quota-bar-threshold" style={{ left: `${sportApi7Quota.reserve_threshold_percentage}%` }} />
            </div>
          )}
        </article>
        <article className="stat-card">
          <span>Job attivi</span>
          <strong>{activeJobs} / {jobs.length}</strong>
          <small className="muted">{quotaPaused ? "Job API-Sports in pausa" : "Nessuna pausa in corso"}</small>
        </article>
      </section>

      <div className="tabs" role="tablist">
        <button type="button" role="tab" aria-selected={tab === "quotidiani"} className={`tab ${tab === "quotidiani" ? "active" : ""}`} onClick={() => setTab("quotidiani")}>
          Job quotidiani
        </button>
        <button type="button" role="tab" aria-selected={tab === "retrain"} className={`tab ${tab === "retrain" ? "active" : ""}`} onClick={() => setTab("retrain")}>
          Retrain modelli
        </button>
        <button type="button" role="tab" aria-selected={tab === "credenziali"} className={`tab ${tab === "credenziali" ? "active" : ""}`} onClick={() => setTab("credenziali")}>
          Credenziali e chiavi
        </button>
      </div>

      {(tab === "quotidiani" || tab === "retrain") && (<>
      {!isRetrainTab && (
      <section className="panel">
        <div className="panel-header">
          <h3>Quota giornaliera API-Sports</h3>
          <button className="btn-secondary" onClick={onRefreshQuota} disabled={quotaLoading}>
            {quotaLoading ? "Verifica in corso..." : "Aggiorna"}
          </button>
        </div>
        <p className="muted">
          {isLive ? (
            <>
              Valore <strong>reale</strong>, letto direttamente da API-Sports (endpoint <code>/status</code>) al
              momento dell'ultimo click su "Aggiorna" - lo stesso numero della dashboard del tuo account.
            </>
          ) : (
            <>
              Valore <strong>stimato</strong> dall'ultima chiamata dati osservata (nessun controllo diretto ancora
              eseguito in questo deploy): puo' non riflettere consumi fatti fuori da questa app. Clicca "Aggiorna" per
              un controllo reale.
            </>
          )}
        </p>

        {quotaError && <div className="error-box">Errore: {quotaError}</div>}

        {quota && quota.available ? (
          <>
            <div className="quota-bar">
              <div className={`quota-bar-fill ${barClass}`} style={{ width: `${barWidth}%` }} />
            </div>
            <div className="quota-meta">
              <strong>{percentage !== null ? `${percentage}%` : "n/d"}</strong> consumata &middot;{" "}
              {quota.daily_used ?? "?"} / {quota.daily_limit ?? "?"} chiamate giornaliere ({quota.daily_remaining ?? "?"}{" "}
              rimanenti){!isLive && " (stima)"}
            </div>
            <small className="muted">
              Minuto corrente: {quota.minute_remaining ?? "?"}/{quota.minute_limit ?? "?"} rimanenti &middot; ultimo
              aggiornamento{" "}
              {quota.updated_at ? new Date(quota.updated_at).toLocaleString("it-IT") : "n/d"}
              {quota.message ? ` — ${quota.message}` : ""}
            </small>
          </>
        ) : (
          <div className="info-box">
            {quota?.message || "Nessuna chiamata API-Sports ancora registrata: clicca \"Aggiorna\" per un controllo reale."}
          </div>
        )}
      </section>
      )}

      {!isRetrainTab && (
        <SportApi7QuotaPanel
          quota={sportApi7Quota}
          loading={sportApi7QuotaLoading}
          error={sportApi7QuotaError}
          onRefresh={onRefreshSportApi7Quota}
        />
      )}

      <section className="panel settings-jobs-panel">
        <div className="panel-header">
          <h3>{isRetrainTab ? "Retrain modelli" : "Job quotidiani (scheduler)"}</h3>
          <div className="panel-header-actions">
            {onRunAllJobs && (
              <button
                className="btn-primary"
                onClick={() => onRunAllJobs(isRetrainTab ? "retrain" : "quotidiani")}
                disabled={batchRun.active}
                title={isRetrainTab
                  ? "Lancia in sequenza tutti i retrain di questa scheda (addestrano sul server) - indipendentemente dall'interruttore acceso/spento"
                  : "Lancia in sequenza, in ordine di priorita', i job di questa scheda (nessun addestramento): quelli gia' inclusi in «Aggiorna tutto (ieri + prossimi giorni)» non ripartono da soli, e un job gia' in esecuzione non viene rilanciato ma atteso - indipendentemente dall'interruttore acceso/spento, che riguarda solo l'esecuzione automatica dello scheduler"}
              >
                {batchRun.active
                  ? (batchHere ? "In corso..." : "Altro giro in corso...")
                  : isRetrainTab ? "Retrain tutto manualmente" : "Aggiorna tutto manualmente"}
              </button>
            )}
            <button className="btn-secondary" onClick={onRefreshJobs} disabled={isLoading}>
              {isLoading ? "Aggiornamento..." : "Aggiorna"}
            </button>
          </div>
        </div>
        <BatchRunProgress
          batchRun={batchHere ? batchRun : { active: false }}
          currentJobLabel={jobs.find((job) => job.job_id === batchRun.currentJobId)?.label}
          onStop={onStopBatch}
        />
        <p className="muted">
          Attiva/disattiva i job che girano in background sul server. Un job disattivato NON viene eseguito finche' non
          lo riattivi: nessun restart di nessun servizio necessario, il cambiamento ha effetto dal prossimo giro dello
          scheduler.
        </p>

        {quotaPaused && !isRetrainTab && (
          <div className="error-box">
            ⏸️ I job che chiamano API-Sports (Aggiorna tutto/Sync oggi/Sync futuro/Sync live) sono stati messi
            automaticamente in pausa il {quotaPausedSince || "oggi"}: la quota giornaliera risultava esaurita al 100%.
            Riprenderanno da soli non appena la quota si resetta (mezzanotte UTC) - un toggle manuale su questi job
            viene corretto di nuovo finche' la pausa e' attiva. Settlement e Retrain modelli non lavorano con
            API-Sports: restano sempre disponibili.
          </div>
        )}

        {error && <div className="error-box">Errore: {error}</div>}

        <div className="settings-jobs-list">
          {visibleJobs.map((job) => (
            <div className="settings-job-row" key={job.job_id}>
              <div className="settings-job-info">
                <strong>
                  {job.label}
                  {job.calls_api_sports && (
                    <span className="pill quota-pill" title="Chiama il provider esterno API-Sports">
                      API-Sports
                    </span>
                  )}
                </strong>
                <small className="muted">{job.description}</small>
                {job.part_of && (
                  <small className="muted">
                    Gira gia' dentro «{jobs.find((j) => j.job_id === job.part_of)?.label || job.part_of}»: nel giro
                    manuale non riparte da solo.
                  </small>
                )}
                {runFeedback[job.job_id] && (
                  <small className={runFeedback[job.job_id].status === "error" ? "error-text" : "muted"}>
                    {runFeedback[job.job_id].message}
                  </small>
                )}
                <JobRunProgress row={runRows[job.job_id] || job.active_run} />
              </div>
              {job.schedule_kind && onSaveSchedule && onResetSchedule && (
                <JobScheduleEditor
                  job={job}
                  saving={scheduleSavingJobId === job.job_id}
                  onSave={onSaveSchedule}
                  onReset={onResetSchedule}
                />
              )}
              {onRunJob && (() => {
                const inCorso = ["queued", "running"].includes(
                  (runRows[job.job_id] || job.active_run)?.status
                );
                const inInvio = runningJobId === job.job_id;
                return (
                  <button
                    className="btn-secondary"
                    disabled={inInvio || inCorso}
                    title="Esegue il job subito, senza aspettare il prossimo giro schedulato (indipendente dal toggle enabled/disabled)"
                    onClick={() => onRunJob(job.job_id)}
                  >
                    {inInvio ? "Avvio..." : inCorso ? "In corso..." : "Esegui ora"}
                  </button>
                );
              })()}
              <label className="switch">
                <input
                  type="checkbox"
                  checked={Boolean(job.enabled)}
                  disabled={savingJobId === job.job_id}
                  onChange={(e) => onToggleJob(job.job_id, e.target.checked)}
                />
                <span className="switch-slider" />
                <span className={job.enabled ? "switch-label on" : "switch-label"}>
                  {job.enabled ? "Attivo" : "Disattivato"}
                </span>
              </label>
            </div>
          ))}
          {visibleJobs.length === 0 && !isLoading && <div className="empty-panel">Nessun job trovato.</div>}
        </div>
      </section>
      </>)}

      {tab === "credenziali" && <AccountCredentialsSection />}
    </section>
  );
}

