"""Minimal background job runner (threads) with progress stored in SQLite."""
from __future__ import annotations

import json
import threading
import time
import traceback
from collections import deque
from typing import Any, Callable

from . import db
from .config import LOG_DIR


class Cancelled(Exception):
    pass


class Job:
    def __init__(self, job_id: int):
        self.id = job_id
        self.cancel_event = threading.Event()
        self.log_path = LOG_DIR / f"job-{job_id}.log"
        self.samples: deque[tuple[float, float]] = deque()  # (time, progress) for speed/ETA
        self._last_write = 0.0

    def progress(self, pct: float, message: str | None = None) -> None:
        if self.cancel_event.is_set():
            raise Cancelled()
        now, pct = time.time(), max(0.0, min(1.0, pct))
        if self.samples and pct - self.samples[-1][1] > 0.02 and now - self.samples[-1][0] < 5:
            self.samples.clear()  # a jump (e.g. resuming past already-stored items) is not real speed
        self.samples.append((now, pct))
        while len(self.samples) > 2 and now - self.samples[0][0] > 600:  # 10-minute window
            self.samples.popleft()
        if now - self._last_write >= 1.0 or pct >= 1.0:  # bulk syncs report many times a second
            self._last_write = now
            db.ex("UPDATE jobs SET progress = ?, message = COALESCE(?, message), updated_at = ? WHERE id = ?",
                  (pct, message, db.now(), self.id))

    def eta_seconds(self) -> float | None:
        if len(self.samples) < 2:
            return None
        (t0, p0), (t1, p1) = self.samples[0], self.samples[-1]
        if p1 - p0 < 0.002 or t1 - t0 < 30:  # too little movement to extrapolate (e.g. while an archive downloads)
            return None
        return (1.0 - p1) * (t1 - t0) / (p1 - p0)

    def log(self, line: str) -> None:
        with self.log_path.open("a", encoding="utf-8") as f:
            f.write(line.rstrip() + "\n")

    def check(self) -> None:
        if self.cancel_event.is_set():
            raise Cancelled()


_running: dict[int, Job] = {}


def start(kind: str, title: str, fn: Callable[[Job], Any]) -> int:
    job_id = db.ex("INSERT INTO jobs(kind, title, status, progress, created_at, updated_at) VALUES(?, ?, 'running', 0, ?, ?)",
                   (kind, title, db.now(), db.now()))
    job = Job(job_id)
    _running[job_id] = job

    def run():
        try:
            result = fn(job)
            db.ex("UPDATE jobs SET status = 'done', progress = 1, result = ?, updated_at = ? WHERE id = ?",
                  (json.dumps(result, default=str), db.now(), job_id))
        except Cancelled:
            db.ex("UPDATE jobs SET status = 'cancelled', message = 'Cancelled', updated_at = ? WHERE id = ?", (db.now(), job_id))
        except Exception as e:
            job.log(traceback.format_exc())
            db.ex("UPDATE jobs SET status = 'failed', message = ?, updated_at = ? WHERE id = ?",
                  (f"{type(e).__name__}: {e}"[:1000], db.now(), job_id))
        finally:
            _running.pop(job_id, None)

    threading.Thread(target=run, daemon=True, name=f"job-{job_id}").start()
    return job_id


def cancel(job_id: int) -> bool:
    job = _running.get(job_id)
    if not job:
        return False
    job.cancel_event.set()
    return True


def eta(job_id: int) -> float | None:
    live = _running.get(job_id)
    return live.eta_seconds() if live else None


def is_running(kind: str) -> bool:
    return db.one("SELECT 1 AS x FROM jobs WHERE kind = ? AND status = 'running'", (kind,)) is not None


def mark_orphans() -> None:
    """Jobs left 'running' by a previous server process cannot still be running."""
    db.ex("UPDATE jobs SET status = 'failed', message = 'Server restarted while running', updated_at = ? WHERE status = 'running'",
          (db.now(),))


def get(job_id: int) -> dict | None:
    row = db.one("SELECT * FROM jobs WHERE id = ?", (job_id,))
    if row and row.get("result"):
        row["result"] = json.loads(row["result"])
    log = LOG_DIR / f"job-{job_id}.log"
    if row is not None:
        live = _running.get(job_id)
        row["eta_seconds"] = live.eta_seconds() if live else None
        row["log_tail"] = log.read_text(encoding="utf-8", errors="replace")[-4000:] if log.exists() else ""
    return row
