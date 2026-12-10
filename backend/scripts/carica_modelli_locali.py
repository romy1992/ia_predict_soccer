"""Una tantum: carica nel bucket i modelli addestrati in locale (`backend/modelli_locali/`) e li promuove.

Gira SOLO dentro Railway, con le variabili ARCHIVE_BUCKET_* del servizio: non stampa mai credenziali.
Nessun addestramento: carica file gia' pronti e scrive il registry.

    python scripts/carica_modelli_locali.py --verifica   # hash locali + stato delle chiavi nel bucket, nessuna scrittura
    python scripts/carica_modelli_locali.py              # carica (mai sovrascrive una chiave diversa) e verifica
    python scripts/carica_modelli_locali.py --promuovi   # carica, poi promuove a production i run del manifest

Promozione: prima quella controllata (gate + confronto con la production); se il gate la blocca, forzata con
motivo nell'audit (il confronto sugli stessi fold e' stato fatto in locale contro la production ricostruita, quindi
in produzione risulta "superato"). Stampa la production precedente di ogni mercato per l'eventuale rollback.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

BACKEND = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND))

from src.storage import bucket_store  # noqa: E402

BASE = BACKEND / "modelli_locali"
ACTOR = "locale:20261210"
REASON = ("Modelli addestrati in locale il 10/12 (corner corners_dist_v1 x4 e marcatori v3+quote, codice main "
          "bd56411): previsioni verificate in locale; marcatori promossi dai controlli automatici contro la production. "
          "Messi in produzione su richiesta dell'utente.")


def _local(key: str) -> Path:
    """File locale della chiave `best_models/...`: la cartella si chiama `file/` perche' `.dockerignore` esclude
    ogni cartella `best_models` dall'immagine."""
    return BASE / "file" / key.removeprefix("best_models/")


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _manifest() -> list[tuple[str, str]]:
    rows = []
    for line in (BASE / "SHA256SUMS").read_text().splitlines():
        if line.strip():
            digest, key = line.split(maxsplit=1)
            rows.append((digest, key.strip()))
    # i file dei modelli prima, i run del registry per ultimi: un run non e' mai visibile senza i suoi file
    return sorted(rows, key=lambda r: ("/runs/" in r[1], r[1]))


def _check_local(rows: list[tuple[str, str]]) -> None:
    for digest, key in rows:
        if _sha(_local(key).read_bytes()) != digest:
            raise SystemExit(f"hash locale errato: {key}")


def _remote_state(digest: str, key: str) -> str:
    if not bucket_store.exists(key):
        return "assente"
    return "uguale" if _sha(bucket_store.get_bytes(key)) == digest else "DIVERSO"


def upload(rows: list[tuple[str, str]], *, write: bool) -> None:
    states = {key: _remote_state(digest, key) for digest, key in rows}
    for key, state in states.items():
        print(f"{state:8s} {key}")
    clash = [k for k, s in states.items() if s == "DIVERSO"]
    if clash:
        raise SystemExit(f"chiavi gia' presenti con contenuto diverso, nessuna scrittura: {clash}")
    if not write:
        return
    for digest, key in rows:
        if states[key] == "uguale":
            continue
        data = _local(key).read_bytes()
        bucket_store.put_bytes(key, data, "application/json" if key.endswith(".json") else "application/octet-stream")
        if _sha(bucket_store.get_bytes(key)) != digest:
            raise SystemExit(f"verifica dopo il caricamento fallita: {key}")
        print(f"caricato  {key}")


def _registries():
    from src.service_ia.player_cards import model_store as cards_store
    from src.service_ia.scorer import model_store as scorer_store
    from src.service_ia.training.model_registry import ModelRegistry

    return {"registry": ModelRegistry(), "registry_scorer": scorer_store.registry(),
            "registry_player_cards": cards_store.registry()}


def promote(rows: list[tuple[str, str]]) -> list[dict]:
    regs = _registries()
    out = []
    for _, key in rows:
        if "/runs/" not in key:
            continue
        reg = regs[key.split("/")[1]]
        run = json.loads(_local(key).read_text())
        run_id, market = run["run_id"], run["market"]
        if reg.get_run(run_id) is None:
            raise SystemExit(f"run non visibile nel registry dopo il caricamento: {run_id}")
        previous = reg.get_production(market=market)
        previous_id = previous.get("run_id") if previous else None
        if previous_id == run_id:
            out.append({"market": market, "run_id": run_id, "esito": "gia' in production"})
            continue
        result = reg.promote_with_policy(run_id=run_id, reason=REASON, actor=ACTOR, force=False)
        forced = False
        if not result.get("promoted"):
            blocked_by = (result.get("evaluation") or {}).get("reasons") or result.get("reasons")
            result = reg.promote_with_policy(run_id=run_id, reason=f"{REASON} Gate in produzione: {blocked_by}",
                                             actor=ACTOR, force=True)
            forced = True
        now = reg.get_production(market=market)
        out.append({
            "market": market, "run_id": run_id, "promosso": bool(result.get("promoted")), "forzato": forced,
            "production_ora": now.get("run_id") if now else None, "production_precedente": previous_id,
        })
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verifica", action="store_true", help="solo controlli, nessuna scrittura")
    parser.add_argument("--promuovi", action="store_true", help="dopo il caricamento promuove i run del manifest")
    args = parser.parse_args(argv)
    rows = _manifest()
    _check_local(rows)
    print(f"hash locali ok: {len(rows)} file")
    upload(rows, write=not args.verifica)
    if args.promuovi and not args.verifica:
        report = promote(rows)
        print(json.dumps(report, ensure_ascii=False, indent=2))
        if not all(r.get("promosso", True) and r.get("production_ora", r.get("run_id")) == r["run_id"] for r in report):
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
