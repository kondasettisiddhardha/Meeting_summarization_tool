"""
Cooperative Job Cancellation Registry for BREVORA.
Tracks per-job threading.Event cancel flags in-process so cached models
remain loaded in memory while active pipelines abort cleanly.
"""
from __future__ import annotations

import threading
import time
from typing import Dict, Optional


class CancelledError(Exception):
    """Raised cooperatively inside a worker thread when its job has been cancelled."""


# Alias for internal clarity
JobCancelledError = CancelledError

_CANCEL_LOCK = threading.Lock()
_CANCEL_FLAGS: Dict[str, threading.Event] = {}


def register_job(job_id: str) -> threading.Event:
    """Create and store a fresh cancel Event for job_id."""
    ev = threading.Event()
    with _CANCEL_LOCK:
        _CANCEL_FLAGS[job_id] = ev
    return ev


def get_cancel_event(job_id: Optional[str]) -> Optional[threading.Event]:
    """Return the active threading.Event for job_id, or None if unregistered."""
    if not job_id:
        return None
    with _CANCEL_LOCK:
        return _CANCEL_FLAGS.get(job_id)


def request_cancel(job_id: str) -> bool:
    """Set the cancel flag for an active job. Returns True if found in registry."""
    with _CANCEL_LOCK:
        ev = _CANCEL_FLAGS.get(job_id)
    if ev is None:
        return False
    ev.set()
    return True


def cancel_all_jobs() -> int:
    """Set cancel flags on every registered active job (called on server shutdown)."""
    with _CANCEL_LOCK:
        events = list(_CANCEL_FLAGS.values())
    for ev in events:
        ev.set()
    return len(events)


def unregister_job(job_id: str) -> None:
    """Remove job_id from the active cancel-flag registry when it finishes."""
    if not job_id:
        return
    with _CANCEL_LOCK:
        _CANCEL_FLAGS.pop(job_id, None)


def is_cancelled(job_id: Optional[str]) -> bool:
    """Return True if job_id currently has its cancel flag set."""
    ev = get_cancel_event(job_id)
    return bool(ev is not None and ev.is_set())


def check_cancelled(job_id: Optional[str]) -> None:
    """Raise CancelledError immediately if job_id's cancel flag is set."""
    if is_cancelled(job_id):
        raise CancelledError(f"Job '{job_id}' was cancelled.")


def interruptible_wait(seconds: float, job_id: Optional[str] = None) -> None:
    """
    Wait up to `seconds`, waking up immediately with CancelledError if the
    job is cancelled during the wait (used instead of time.sleep on retries).
    """
    delay = max(0.0, float(seconds))
    ev = get_cancel_event(job_id)
    if ev is not None:
        if ev.wait(timeout=delay):
            raise CancelledError(f"Job '{job_id}' was cancelled during wait.")
    else:
        time.sleep(delay)
