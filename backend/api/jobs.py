"""Background job manager for long-running ML work (training, batch generation, evaluation).

Every heavy operation started from the dashboard runs as a tracked job so the
UI can poll progress, read recent log lines, and cancel it. GPU-bound jobs are
serialised with a single lock because the target machine has a 4 GB GPU: two
concurrent trainings would run out of memory.
"""

from __future__ import annotations

import threading
import time
import traceback
import uuid
from collections import deque
from datetime import datetime
from typing import Any, Callable, Optional

from fastapi import APIRouter, HTTPException

router = APIRouter()


class JobCancelled(Exception):
    """Raised inside a job body when the user requested cancellation."""


class Job:
    def __init__(self, kind: str, title: str, params: Optional[dict] = None):
        self.id = uuid.uuid4().hex[:12]
        self.kind = kind
        self.title = title
        self.params = params or {}
        self.status = "queued"
        self.progress = 0.0
        self.message = "Waiting for the GPU to become free…"
        self.created_at = datetime.now().isoformat(timespec="seconds")
        self.started_at: Optional[str] = None
        self.finished_at: Optional[str] = None
        self.result: Any = None
        self.error: Optional[str] = None
        self.metrics: dict = {}
        self.logs: deque[str] = deque(maxlen=200)
        self._cancel = threading.Event()

    # --- helpers used by job bodies -------------------------------------
    def update(self, progress: Optional[float] = None, message: Optional[str] = None,
               **metrics) -> None:
        if progress is not None:
            self.progress = float(max(0.0, min(100.0, progress)))
        if message is not None:
            self.message = message
            self.log(message)
        if metrics:
            self.metrics.update(metrics)

    def log(self, line: str) -> None:
        self.logs.append(f"[{datetime.now().strftime('%H:%M:%S')}] {line}")

    def check_cancelled(self) -> None:
        if self._cancel.is_set():
            raise JobCancelled()

    @property
    def cancel_requested(self) -> bool:
        return self._cancel.is_set()

    def to_dict(self, include_logs: bool = False) -> dict:
        data = {
            "id": self.id,
            "kind": self.kind,
            "title": self.title,
            "params": self.params,
            "status": self.status,
            "progress": round(self.progress, 2),
            "message": self.message,
            "created_at": self.created_at,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "result": self.result,
            "error": self.error,
            "metrics": self.metrics,
        }
        if include_logs:
            data["logs"] = list(self.logs)
        return data


class JobManager:
    def __init__(self):
        self._jobs: dict[str, Job] = {}
        self._lock = threading.Lock()
        self._gpu_lock = threading.Lock()

    def submit(
        self,
        kind: str,
        title: str,
        body: Callable[[Job], Any],
        params: Optional[dict] = None,
        uses_gpu: bool = True,
    ) -> Job:
        job = Job(kind, title, params)
        with self._lock:
            self._jobs[job.id] = job

        def runner():
            gpu_lock = self._gpu_lock if uses_gpu else None
            acquired = False
            try:
                if gpu_lock is not None:
                    while not gpu_lock.acquire(timeout=0.5):
                        if job.cancel_requested:
                            raise JobCancelled()
                    acquired = True
                job.status = "running"
                job.started_at = datetime.now().isoformat(timespec="seconds")
                job.update(message="Started")
                job.result = body(job)
                job.status = "completed"
                job.progress = 100.0
                job.update(message="Completed")
            except JobCancelled:
                job.status = "cancelled"
                job.update(message="Cancelled by user")
            except Exception as error:  # noqa: BLE001 - surface every failure to the UI
                job.status = "failed"
                job.error = str(error) or error.__class__.__name__
                job.log(traceback.format_exc(limit=6))
                job.message = f"Failed: {job.error}"
            finally:
                job.finished_at = datetime.now().isoformat(timespec="seconds")
                if acquired:
                    gpu_lock.release()
                try:
                    import torch

                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                except Exception:  # noqa: BLE001
                    pass

        threading.Thread(target=runner, name=f"job-{kind}-{job.id}", daemon=True).start()
        return job

    def get(self, job_id: str) -> Job:
        job = self._jobs.get(job_id)
        if job is None:
            raise KeyError(job_id)
        return job

    def list(self) -> list[Job]:
        with self._lock:
            return sorted(self._jobs.values(), key=lambda j: j.created_at, reverse=True)

    def active(self, kind: Optional[str] = None) -> list[Job]:
        return [
            job for job in self.list()
            if job.status in ("queued", "running") and (kind is None or job.kind == kind)
        ]


job_manager = JobManager()


def wait_for(job: Job, timeout: float = 5.0) -> None:
    """Testing helper: wait briefly for a job to leave the queued state."""
    deadline = time.time() + timeout
    while job.status == "queued" and time.time() < deadline:
        time.sleep(0.05)


@router.get("/jobs")
def list_jobs():
    return {"jobs": [job.to_dict() for job in job_manager.list()]}


@router.get("/jobs/{job_id}")
def get_job(job_id: str):
    try:
        return job_manager.get(job_id).to_dict(include_logs=True)
    except KeyError as error:
        raise HTTPException(404, f"Unknown job {job_id}") from error


@router.post("/jobs/{job_id}/cancel")
def cancel_job(job_id: str):
    try:
        job = job_manager.get(job_id)
    except KeyError as error:
        raise HTTPException(404, f"Unknown job {job_id}") from error
    if job.status not in ("queued", "running"):
        return {"status": job.status, "message": "Job already finished."}
    job._cancel.set()
    job.log("Cancellation requested — stopping at the next safe point.")
    return {"status": "cancelling"}


class ConsoleJob:
    """Stand-in for :class:`Job` so CLI scripts can reuse job bodies verbatim."""

    def __init__(self):
        import sys

        self.progress = 0.0
        self.message = ""
        self.metrics: dict = {}
        # Windows consoles default to cp1252; never crash a long job over a symbol.
        for stream in (sys.stdout, sys.stderr):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except (AttributeError, ValueError):
                pass

    def update(self, progress=None, message=None, **metrics):
        if progress is not None:
            self.progress = progress
        if message is not None:
            self.message = message
            print(f"[{self.progress:5.1f}%] {message}", flush=True)
        self.metrics.update(metrics)

    def log(self, line: str) -> None:
        print(line, flush=True)

    def check_cancelled(self) -> None:
        return None
