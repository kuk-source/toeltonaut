"""Warteschlange mit einem Worker (Sprint 3, R3.3)."""
import threading
import time

from app.job_queue import JobQueue


def test_jobs_run_one_at_a_time_in_order():
    running, order, overlap = [], [], []
    gate = threading.Event()

    def runner(job_id):
        if running:
            overlap.append(job_id)
        running.append(job_id)
        if job_id == "a":
            gate.wait(2)
        time.sleep(0.01)
        order.append(job_id)
        running.remove(job_id)

    q = JobQueue(runner)
    assert q.submit("a") == 0
    time.sleep(0.05)                      # a läuft
    assert q.submit("b") == 1             # a davor
    assert q.submit("c") == 2             # a, b davor
    assert q.position("c") == 2
    assert q.submit("b") == 1             # doppelt einreihen ändert nichts
    gate.set()
    q.join()
    assert order == ["a", "b", "c"]
    assert not overlap
    assert q.position("a") is None


def test_worker_survives_failing_job():
    done = []

    def runner(job_id):
        if job_id == "bad":
            raise RuntimeError("kaputt")
        done.append(job_id)

    q = JobQueue(runner)
    q.submit("bad")
    q.submit("ok")
    q.join()
    assert done == ["ok"]
