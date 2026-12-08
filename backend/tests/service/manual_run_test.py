import pytest

from src.jobs import manual_run


def test_run_jobs_in_ordine_e_continua_dopo_un_fallimento(monkeypatch):
    chiamate = []

    def ok():
        chiamate.append("scorer_training")
        return {"status": "ok"}

    def ko():
        chiamate.append("player_cards_training")
        raise RuntimeError("boom")

    def retrain():
        chiamate.append("ml_training")
        return {}

    monkeypatch.setattr(manual_run, "JOBS", {"scorer_training": ok, "player_cards_training": ko, "ml_training": retrain})
    manual_run.run_jobs(["scorer_training", "player_cards_training", "ml_training"])
    assert chiamate == ["scorer_training", "player_cards_training", "ml_training"]


def test_main_rifiuta_job_sconosciuti_senza_avviare_lo_scheduler(monkeypatch):
    monkeypatch.setattr(manual_run.scheduler, "start_scheduler", lambda: pytest.fail("non deve partire"))
    with pytest.raises(SystemExit):
        manual_run.main(["data_sync_today"])
    with pytest.raises(SystemExit):
        manual_run.main([])
