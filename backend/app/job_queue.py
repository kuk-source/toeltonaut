"""Verarbeitungs-Warteschlange mit genau einem Worker (Sprint 3, R3.3).

Vorher startete jeder Upload einen eigenen Thread. Alle teilten sich denselben
VideoProcessor (YOLO-Tracker mit Zustand) – parallele Jobs störten sich gegenseitig und
konkurrierten um die CPU. Jetzt läuft immer nur ein Video, weitere warten in FIFO-Reihenfolge.
"""
from __future__ import annotations

import logging
import queue
import threading
from typing import Callable

logger = logging.getLogger(__name__)


class JobQueue:
    def __init__(self, runner: Callable[[str], None], name: str = "video-worker") -> None:
        self._runner = runner
        self._name = name
        self._q: "queue.Queue[str]" = queue.Queue()
        self._waiting: list[str] = []
        self._current: str | None = None
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None

    def submit(self, job_id: str) -> int:
        """Reiht einen Job ein. Rückgabe: Anzahl Jobs vor ihm (0 = kommt als Nächstes dran)."""
        with self._lock:
            if job_id in self._waiting or job_id == self._current:
                return self._ahead(job_id)
            self._waiting.append(job_id)
            ahead = self._ahead(job_id)
            if self._thread is None or not self._thread.is_alive():
                self._thread = threading.Thread(target=self._work, daemon=True, name=self._name)
                self._thread.start()
        self._q.put(job_id)
        return ahead

    def position(self, job_id: str) -> int | None:
        """Jobs vor diesem (0 = nächster/aktueller); None = nicht in der Warteschlange."""
        with self._lock:
            if job_id == self._current:
                return 0
            if job_id not in self._waiting:
                return None
            return self._ahead(job_id)

    def _ahead(self, job_id: str) -> int:
        idx = self._waiting.index(job_id) if job_id in self._waiting else 0
        return idx + (1 if self._current is not None else 0)

    @property
    def current(self) -> str | None:
        return self._current

    def _work(self) -> None:
        while True:
            job_id = self._q.get()
            with self._lock:
                if job_id in self._waiting:
                    self._waiting.remove(job_id)
                self._current = job_id
            try:
                self._runner(job_id)
            except Exception:
                logger.exception("Job %s im Worker fehlgeschlagen", job_id)
            finally:
                with self._lock:
                    self._current = None
                self._q.task_done()

    def join(self) -> None:
        """Wartet, bis alle eingereihten Jobs fertig sind (Tests)."""
        self._q.join()
