"""Profili di feature dei modelli (agente calcio-integrazione, 2026-12-07).

Un modello e' addestrato su UNA trasformazione dei dati; in previsione deve
ricevere la STESSA. Fino ad oggi la trasformazione era una sola e implicita
(righe del mercato, valori mancanti a 0). Tre mercati ne hanno ora una nuova
e i modelli gia' in produzione (pkl sul volume) devono continuare a
funzionare senza essere riaddestrati, quindi la trasformazione e' un
MARCATORE salvato col modello: `extra["feature_set"]` nella riga del
registry. Nessuna variabile globale: ogni run dichiara il proprio profilo e
un run senza marcatore e' `legacy` (comportamento identico a prima).

Profili:
- `legacy`            righe del mercato, mancanti = 0 (tutti i modelli esistenti);
- `xg_nan_v1`         come legacy ma l'xG medio 0 esatto diventa vuoto (NaN) e si
                      aggiunge `xg_available` (U/O 3,5: log loss -0,005);
- `gg_wide_v1`        Goal/No Goal addestrato sul dataset largo: feature delle quote
                      Under/Over 2,5 + statistiche, target Goal dai gol veri;
- `dc_from_1x2_v1`    doppia chance 1X = P(1)+P(X) da un modello 1X2 a tre classi
                      addestrato sulle righe h2h (quote 1X2 + statistiche).
- `goal_dist_v1`      Goal/No Goal e Under/Over 1,5/2,5/3,5 dai gol attesi (agente
                      notte-gol, 2026-12-08): due Poisson (casa, trasferta) con
                      correzione Dixon-Coles, una matrice dei punteggi, ogni mercato
                      e' una somma di celle. Feature: solo quote (U/O 2,5 e 1X2), vedi
                      `src/ml/markets/goal_model`. DEFAULT di Goal/No Goal e U/O 1,5/2,5/3,5 dal 2026-12-09.
- `from_1x2_logit_v1` (2026-12-08) h2h (P(1)) e dc (P(1)+P(X)) derivati da UNA
                      regressione logistica multinomiale sui soli logit delle
                      probabilita' 1X2 senza margine (`MarketLogit3`); stesse righe
                      e stesse colonne di `dc_from_1x2_v1`. DEFAULT di h2h e dc dal 2026-12-09:
                      sugli stessi fold batte il modello in uso (h2h -0,0049 log loss, dc -0,0059,
                      5/5 fold, ECE entro il rumore) e il bookmaker senza margine.
- `corners_dist_v1`   (2026-12-09) Corner Over/Under 8,5/9,5/10,5/11,5 da una distribuzione
                      congiunta dei corner (casa, trasferta): GLM di Poisson a due stadi
                      (forma corner + rating online + gol attesi delle quote gol, poi le quote
                      corner sports-api), margini Binomiale Negativa, copula di Frank; ogni
                      mercato e' una somma di celle. Vedi `src/ml/markets/corner_model`.
                      DEFAULT dei corners_line_* dal 2026-12-09 (nessuno e' in produzione: serve
                      un training esplicito e una promozione).

Modulo puro (nessun accesso a DB/bucket): riceve righe e frame.
"""
from __future__ import annotations

from typing import Any, Mapping, Optional

import pandas as pd

from src.ml.features.team_form_features import XG_AVAILABLE_COLUMN, XG_MEAN_COLUMNS, mask_missing_xg

FEATURE_SET_LEGACY = "legacy"
FEATURE_SET_XG_NAN = "xg_nan_v1"
FEATURE_SET_GG_WIDE = "gg_wide_v1"
FEATURE_SET_DC_FROM_1X2 = "dc_from_1x2_v1"
FEATURE_SET_GOAL_DIST = "goal_dist_v1"
FEATURE_SET_FROM_1X2_LOGIT = "from_1x2_logit_v1"
FEATURE_SET_CORNERS_DIST = "corners_dist_v1"

KNOWN_FEATURE_SETS = (
    FEATURE_SET_LEGACY,
    FEATURE_SET_XG_NAN,
    FEATURE_SET_GG_WIDE,
    FEATURE_SET_DC_FROM_1X2,
    FEATURE_SET_GOAL_DIST,
    FEATURE_SET_FROM_1X2_LOGIT,
    FEATURE_SET_CORNERS_DIST,
)

# Mercati servibili dal modello sui gol (`goal_dist_v1`).
GOAL_DIST_MARKETS = ("goal_no_goal", "under_over_1_5", "under_over_2_5", "under_over_3_5")
# "Mercato" fittizio da cui si costruisce la riga di feature del profilo (U/O 2,5 + 1X2).
GOAL_DIST_SOURCE_MARKET = "goal_model"

# Mercati serviti dal modello corner a distribuzione (`corners_dist_v1`) e "mercato" fittizio della
# loro riga di feature (una sola riga per partita, condivisa dalle quattro linee).
CORNERS_DIST_MARKETS = ("corners_line_8_5", "corners_line_9_5", "corners_line_10_5", "corners_line_11_5")
CORNERS_DIST_SOURCE_MARKET = "corner_model"

# Profilo con cui un training NUOVO addestra il mercato (gli altri restano legacy).
DEFAULT_FEATURE_SET_BY_MARKET: dict[str, str] = {
    # dal 2026-12-09, su decisione dell'utente: le tre linee U/O insieme (stessa matrice dei punteggi,
    # P(>1,5) >= P(>2,5) >= P(>3,5) per costruzione)
    "goal_no_goal": FEATURE_SET_GOAL_DIST,
    "under_over_1_5": FEATURE_SET_GOAL_DIST,
    "under_over_2_5": FEATURE_SET_GOAL_DIST,
    "under_over_3_5": FEATURE_SET_GOAL_DIST,
    "dc": FEATURE_SET_FROM_1X2_LOGIT,
    "h2h": FEATURE_SET_FROM_1X2_LOGIT,
    # dal 2026-12-09: sugli stessi fold batte la ricetta corner precedente (l'ultima in produzione, ritirata
    # il 2026-09-21) su tutte e quattro le linee, 5/5 fold, log loss da -0,017 a -0,029
    **{m: FEATURE_SET_CORNERS_DIST for m in CORNERS_DIST_MARKETS},
}

# Profili applicabili a un mercato SOLO su richiesta esplicita (non di default).
# xg_nan_v1 su U/O 3.5 e' stato misurato e non migliora (verifica con ricetta
# identica: +0.0015 log loss, 1/5 fold): resta disponibile ma il nightly non lo usa.
OPT_IN_FEATURE_SET_BY_MARKET: dict[str, str] = {
    "under_over_3_5": FEATURE_SET_XG_NAN,
}

# Profili precedenti ancora richiedibili (confronto, rollback di un training); `legacy` lo e' sempre.
EXTRA_OPT_IN_FEATURE_SETS: dict[str, tuple[str, ...]] = {
    "dc": (FEATURE_SET_DC_FROM_1X2,),
    "goal_no_goal": (FEATURE_SET_GG_WIDE,),
}

# Esito binario che ogni profilo derivato dalla 1X2 prende dal modello a tre classi.
DERIVED_OUTCOME_BY_MARKET_AND_FEATURE_SET: dict[tuple[str, str], str] = {
    ("dc", FEATURE_SET_DC_FROM_1X2): "1x",
    ("dc", FEATURE_SET_FROM_1X2_LOGIT): "1x",
    ("h2h", FEATURE_SET_FROM_1X2_LOGIT): "home",
}

# Mercato le cui quote costruiscono la riga di feature, per profilo.
_SOURCE_MARKET: dict[tuple[str, str], str] = {
    ("goal_no_goal", FEATURE_SET_GG_WIDE): "under_over_2_5",
    ("dc", FEATURE_SET_DC_FROM_1X2): "h2h",
    **{(m, FEATURE_SET_GOAL_DIST): GOAL_DIST_SOURCE_MARKET for m in GOAL_DIST_MARKETS},
    **{(m, FEATURE_SET_CORNERS_DIST): CORNERS_DIST_SOURCE_MARKET for m in CORNERS_DIST_MARKETS},
    ("dc", FEATURE_SET_FROM_1X2_LOGIT): "h2h",
    ("h2h", FEATURE_SET_FROM_1X2_LOGIT): "h2h",
}

# Colonna col target a tre classi (0 casa, 1 pareggio, 2 trasferta) del profilo dc.
LABEL_1X2_COLUMN = "y_1x2"

_META_COLUMNS = ["market", "id_fixture", "season", "league", "prediction_at"]


def default_feature_set(market: str) -> str:
    return DEFAULT_FEATURE_SET_BY_MARKET.get(market, FEATURE_SET_LEGACY)


def derived_outcome(market: str, feature_set: str) -> Optional[str]:
    """Esito derivato dalla 1X2 ("home", "1x") per i profili che addestrano un modello a tre classi."""
    return DERIVED_OUTCOME_BY_MARKET_AND_FEATURE_SET.get((market, feature_set))


def resolve_feature_set(market: str, requested: Optional[str] = None) -> str:
    """`requested` esplicito (anche `legacy`) > profilo di default del mercato.
    Un profilo sconosciuto o non applicabile al mercato fallisce subito."""
    value = (requested or default_feature_set(market)).strip().lower()
    if value not in KNOWN_FEATURE_SETS:
        raise ValueError(f"feature_set non valido: {requested!r}. Ammessi: {', '.join(KNOWN_FEATURE_SETS)}")
    allowed = {DEFAULT_FEATURE_SET_BY_MARKET.get(market), OPT_IN_FEATURE_SET_BY_MARKET.get(market),
               *EXTRA_OPT_IN_FEATURE_SETS.get(market, ())}
    if value != FEATURE_SET_LEGACY and value not in allowed:
        raise ValueError(f"feature_set {value!r} non applicabile al mercato {market!r}")
    return value


def feature_set_of_run(run: Optional[Mapping[str, Any]]) -> str:
    """Profilo con cui e' stato addestrato il run del registry. Nessun
    marcatore (tutti i run precedenti a questo cambiamento) = `legacy`.
    Un marcatore sconosciuto NON si ripiega in silenzio su legacy: sarebbe
    servire un modello con la trasformazione sbagliata."""
    if not run:
        return FEATURE_SET_LEGACY
    value = None
    extra = run.get("extra")
    if isinstance(extra, Mapping):
        value = extra.get("feature_set")
    if value is None:
        metrics = run.get("metrics")
        if isinstance(metrics, Mapping):
            value = metrics.get("feature_set")
    if value is None:
        value = run.get("feature_set")
    if value in (None, ""):
        return FEATURE_SET_LEGACY
    value = str(value)
    if value not in KNOWN_FEATURE_SETS:
        raise ValueError(f"feature_set sconosciuto nel registry: {value!r}")
    return value


def source_market(market: str, feature_set: str = FEATURE_SET_LEGACY) -> str:
    """Mercato le cui quote producono la riga di feature di `market` con
    quel profilo (goal_no_goal largo -> under_over_2_5, dc da 1X2 -> h2h)."""
    return _SOURCE_MARKET.get((market, feature_set), market)


def source_market_for_run(market: str, run: Optional[Mapping[str, Any]]) -> str:
    return source_market(market, feature_set_of_run(run))


def apply_feature_set(frame: pd.DataFrame, feature_set: str) -> pd.DataFrame:
    """Trasformazione di profilo su un frame GIA' riempito con 0 (come in
    training: `build_dataset` fa `fillna(0)` prima). Identica in training e
    in previsione. Solo `xg_nan_v1` cambia i valori."""
    if feature_set == FEATURE_SET_XG_NAN:
        out = frame.copy()
        for column in XG_MEAN_COLUMNS:
            if column not in out.columns:
                out[column] = 0.0  # assente = non noto: diventa vuoto subito sotto
        return mask_missing_xg(out)
    return frame


def build_model_input(
    frame: pd.DataFrame,
    feature_names: Optional[list[str]],
    feature_set: str = FEATURE_SET_LEGACY,
) -> tuple[pd.DataFrame, list[str]]:
    """(X pronta per il modello, colonne attese e assenti dal frame).

    Una colonna attesa e assente vale 0.0 come nel training (dove il mancante
    era 0): per i profili con xG vuoto la trasformazione e' applicata DOPO,
    cosi' una colonna xG assente diventa vuota come lo e' una riga senza xG.
    Senza `feature_names` (run vecchi senza elenco) restano tutte le colonne."""
    X = frame.drop(columns=_META_COLUMNS + [LABEL_1X2_COLUMN], errors="ignore").copy()
    absent: list[str] = []
    if feature_names:
        # `xg_available` e' prodotta dal profilo, non dal frame: non e' una colonna "assente".
        derived = {XG_AVAILABLE_COLUMN} if feature_set == FEATURE_SET_XG_NAN else set()
        missing = [name for name in feature_names if name not in X.columns]
        absent = [name for name in missing if name not in derived]
        for name in missing:
            X[name] = 0.0
    X = apply_feature_set(X, feature_set)
    if feature_names:
        X = X[list(feature_names)]
    return X, absent


def build_model_input_for_run(
    frame: pd.DataFrame, run: Optional[Mapping[str, Any]]
) -> tuple[pd.DataFrame, list[str]]:
    feature_names = list((run or {}).get("feature_names") or [])
    return build_model_input(frame, feature_names, feature_set_of_run(run))


def feature_set_extra(feature_set: str) -> dict[str, Any]:
    """Frammento di `extra` del registry che marca il profilo (anche legacy,
    cosi' un run nuovo e' riconoscibile da uno vecchio senza marcatore)."""
    return {"feature_set": feature_set}
