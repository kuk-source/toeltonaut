"""Videoverarbeitung und Fine-Tuning schließen sich gegenseitig aus (cpu_slot)."""
import threading
import time

from app import core, job_store, trainer
from app.cpu_slot import CpuSlot
from app.models import JobState


def test_slot_is_exclusive_and_fifo():
    slot = CpuSlot()
    order, waits = [], []
    slot.acquire("video:a")

    def take(owner):
        slot.acquire(owner, on_wait=waits.append)
        order.append(owner)
        time.sleep(0.01)
        slot.release()

    t1 = threading.Thread(target=take, args=("training:1",))
    t1.start()
    time.sleep(0.05)
    t2 = threading.Thread(target=take, args=("video:b",))
    t2.start()
    time.sleep(0.05)
    assert order == []                       # beide warten auf video:a
    assert slot.waiting() == ["training:1", "video:b"]
    slot.release()
    t1.join(2), t2.join(2)
    assert order == ["training:1", "video:b"]  # wer zuerst wartet, kommt zuerst dran
    assert waits == ["video:a", "video:a"]     # Halter wird als Blocker gemeldet
    assert slot.holder is None and slot.waiting() == []


def test_slot_free_does_not_call_on_wait():
    slot = CpuSlot()
    called = []
    with slot.hold("video:x", on_wait=called.append):
        assert slot.holder_kind() == "video"
    assert called == [] and slot.holder is None


def test_slot_released_on_exception():
    slot = CpuSlot()
    try:
        with slot.hold("training:1"):
            raise RuntimeError("kaputt")
    except RuntimeError:
        pass
    assert slot.holder is None
    with slot.hold("video:y"):   # kein Deadlock danach
        pass


def test_training_waits_for_running_video(monkeypatch, tmp_path):
    """Training startet erst, wenn das laufende Video fertig ist; Status solange 'waiting'."""
    slot = CpuSlot()
    monkeypatch.setattr("app.cpu_slot.cpu_slot", slot)
    started = threading.Event()

    def fake_finetune(**kw):
        assert slot.holder == "training:7"
        started.set()
        return {"train_loss": 0.1, "epochs_run": 1, "num_samples": 3}

    monkeypatch.setattr(trainer, "run_finetuning", fake_finetune)
    with trainer._lock:
        trainer._states[7] = trainer.TrainingState(job_id=7)
    zip_path = tmp_path / "x.zip"
    zip_path.write_bytes(b"")

    slot.acquire("video:abc")
    t = threading.Thread(target=trainer.start_training_thread,
                         args=(7, str(zip_path), "", "", str(tmp_path / "m.pth"), "postgresql://x"))
    t.start()
    time.sleep(0.1)
    with trainer._lock:
        st = trainer._states[7]
        assert st.status == "waiting"
        assert "Videoverarbeitung" in st.message
    assert not started.is_set()
    slot.release()
    t.join(5)
    assert started.is_set()
    with trainer._lock:
        assert trainer._states[7].status in ("done", "error")  # DB-Update scheitert im Test → evtl. error
        trainer._states.pop(7, None)
    assert slot.holder is None


def test_video_waits_for_training(monkeypatch):
    """Video-Worker wartet auf laufendes Training und meldet das im Job-Status."""
    slot = CpuSlot()
    monkeypatch.setattr(core, "cpu_slot", slot)
    updates, processed = [], []
    job = JobState(job_id="j1", input_path="/u/j1.mp4", output_path="/o/j1.mp4")
    monkeypatch.setattr(job_store, "get_sync", lambda jid: job)
    monkeypatch.setattr(job_store, "update_sync", lambda jid, **v: updates.append(v) or True)
    monkeypatch.setattr(core, "_process_job", lambda jid: processed.append(slot.holder))

    slot.acquire("training:1")
    t = threading.Thread(target=core._run_processing, args=("j1",))
    t.start()
    time.sleep(0.1)
    assert processed == []
    assert updates and updates[-1]["message"] == core.WAIT_FOR_TRAINING_MSG
    slot.release()
    t.join(2)
    assert processed == ["video:j1"]
    assert slot.holder is None


def test_queued_status_message_shows_training_wait(monkeypatch):
    slot = CpuSlot()
    monkeypatch.setattr(core, "cpu_slot", slot)

    class Q:
        current = "j1"
        def position(self, jid):
            return {"j1": 0, "j2": 1}.get(jid)

    monkeypatch.setattr(core, "_queue", Q())
    assert core._queued_status_message("j1") == "Warte auf Verarbeitung..."
    with slot.hold("training:3"):
        assert core._queued_status_message("j1") == core.WAIT_FOR_TRAINING_MSG
        assert "1 Video davor" in core._queued_status_message("j2")
    assert core._queued_status_message("zz") is None


def test_process_job_keeps_annotations_and_reports_stale(monkeypatch):
    """Vor dem Lauf: alte Frames aufräumen (annotierte bleiben), danach processed_at +
    Hinweis auf annotierte Frames ohne neue Erkennung."""
    calls, updates = [], []
    job = JobState(job_id="j2", input_path="/u/j2.mp4", output_path="/o/j2.mp4")
    monkeypatch.setattr(job_store, "get_sync", lambda jid: job)
    monkeypatch.setattr(job_store, "update_sync", lambda jid, **v: updates.append(v) or True)
    monkeypatch.setattr(job_store, "prepare_rerun_sync", lambda jid: calls.append("prepare") or 3)
    monkeypatch.setattr(job_store, "finish_rerun_sync", lambda jid: calls.append("finish") or 2)

    class P:
        def process(self, *a, **k):
            calls.append("process")
            return "Tölt", None, 4.0, 30.0

    monkeypatch.setattr(core, "get_processor", lambda: P())
    core._process_job("j2")
    assert calls == ["prepare", "process", "finish"]
    assert updates[-1]["status"] == "done"
    assert "2 annotierte Frames ohne neue Erkennung" in updates[-1]["message"]
