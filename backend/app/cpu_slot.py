"""Gegenseitiger Ausschluss von Videoverarbeitung und Fine-Tuning (CPU-Last).

Beide Arbeiten sind CPU-gebunden und dauern Minuten bis Stunden. Liefen sie gleichzeitig,
bremsten sie sich gegenseitig aus. Der Video-Worker (job_queue) und der Trainings-Thread
holen sich deshalb vor der Arbeit denselben ``cpu_slot``.

Faire FIFO-Vergabe: Wer zuerst wartet, kommt zuerst dran. Ein wartendes Training
wird also nach dem laufenden Video gestartet, nicht erst wenn die Video-Warteschlange
leer ist – und umgekehrt.

Kein Deadlock beim Neustart: Der Slot lebt nur im Speicher; nach einem Neustart ist er
frei. Niemand hält ihn verschachtelt (kein zweites acquire innerhalb der Arbeit).
"""
from __future__ import annotations

import logging
import threading
from collections import deque
from contextlib import contextmanager
from typing import Callable, Iterator

logger = logging.getLogger(__name__)


class CpuSlot:
    def __init__(self) -> None:
        self._cond = threading.Condition()
        self._holder: str | None = None
        self._waiting: deque[tuple[object, str]] = deque()

    def _blocker(self, token: object) -> str | None:
        """Wer vor ``token`` dran ist (Halter oder früher Wartender); None = frei für token."""
        if self._holder is not None:
            return self._holder
        if self._waiting and self._waiting[0][0] is not token:
            return self._waiting[0][1]
        return None

    def acquire(self, owner: str, on_wait: Callable[[str], None] | None = None) -> None:
        """Slot belegen; blockiert, solange ein anderer ihn hält oder früher wartet.

        ``on_wait(blocker)`` wird höchstens einmal aufgerufen (außerhalb der Sperre),
        wenn gewartet werden muss – z. B. um den Status „wartet auf …“ zu setzen.
        """
        token = object()
        with self._cond:
            self._waiting.append((token, owner))
            blocker = self._blocker(token)
        if blocker is not None and on_wait is not None:
            try:
                on_wait(blocker)
            except Exception:
                logger.exception("Warte-Callback für %s fehlgeschlagen", owner)
        with self._cond:
            try:
                while self._blocker(token) is not None:
                    self._cond.wait()
            except BaseException:
                self._waiting = deque(w for w in self._waiting if w[0] is not token)
                self._cond.notify_all()
                raise
            self._waiting.popleft()
            self._holder = owner

    def release(self) -> None:
        with self._cond:
            self._holder = None
            self._cond.notify_all()

    @contextmanager
    def hold(self, owner: str, on_wait: Callable[[str], None] | None = None) -> Iterator[None]:
        self.acquire(owner, on_wait)
        try:
            yield
        finally:
            self.release()

    @property
    def holder(self) -> str | None:
        with self._cond:
            return self._holder

    def holder_kind(self) -> str | None:
        """'video' / 'training' / None – Art der Arbeit, die den Slot gerade hält."""
        h = self.holder
        return h.split(":", 1)[0] if h else None

    def waiting(self) -> list[str]:
        with self._cond:
            return [owner for _, owner in self._waiting]


# Ein Slot für den ganzen Prozess – Owner-Namen: "video:<job_id>", "training:<id>"
cpu_slot = CpuSlot()


def kind_of(owner: str | None) -> str | None:
    return owner.split(":", 1)[0] if owner else None
