"""Job-Zustand in der DB (R3.4): Drosselung des Fortschritts, Feldprüfung, Mapping."""
import pytest

from app import job_store
from app.db_models import Video


def test_update_rejects_unknown_fields():
    with pytest.raises(ValueError):
        job_store.update_sync("x", created_at="y")
    with pytest.raises(ValueError):
        job_store.update_sync("x", nonsense=1)


def test_progress_writer_throttles(monkeypatch):
    calls = []
    monkeypatch.setattr(job_store, "update_sync", lambda jid, _lock_timeout_ms=None, **v: calls.append(v) or True)
    clock = [100.0]
    monkeypatch.setattr(job_store.time, "monotonic", lambda: clock[0])

    w = job_store.ProgressWriter("j", interval=1.0)
    w(1, "a")             # erster Aufruf wird geschrieben
    w(2, "b")             # < 1 s und < 5 % → verworfen
    w(7, "c")             # Sprung ≥ 5 % → geschrieben
    clock[0] += 1.5
    w(8, "d")             # Intervall abgelaufen → geschrieben
    assert [c["progress"] for c in calls] == [1, 7, 8]


def test_progress_writer_survives_db_errors(monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("db weg")
    monkeypatch.setattr(job_store, "update_sync", boom)
    job_store.ProgressWriter("j")(50, "x")  # darf die Verarbeitung nicht abbrechen


def test_job_from_video_maps_fields():
    v = Video(job_id="j1", filename="a.mov", status="done", progress=100, message="ok",
              output_path="/o/j1.mp4", input_path="", speed_ms=4.2, output_fps=30.0,
              is_training_contribution=False, training_consent=False)
    job = job_store.job_from_video(v)
    assert (job.job_id, job.status, job.speed_ms, job.output_fps) == ("j1", "done", 4.2, 30.0)
