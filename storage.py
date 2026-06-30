"""Content store and append-only audit log.

Per planning.md §6: the content store is an in-process dict keyed by
content_id; the audit log is an append-only JSON file. Both are deliberately
simple for the prototype and swappable for SQLite without touching the API
contract.
"""

import hashlib
import json
import os
import threading
from datetime import datetime, timezone

AUDIT_LOG_PATH = os.environ.get("AUDIT_LOG_PATH", "audit_log.json")

# content_id -> record dict. In-memory; resets when the process restarts.
_content = {}

# A lock so concurrent requests don't interleave reads/writes of the JSON file
# or the content dict. Flask's dev server is single-threaded by default, but
# this keeps us honest if it isn't.
_lock = threading.Lock()


def _now() -> str:
    """ISO-8601 UTC timestamp with a trailing Z, e.g. 2026-06-29T14:32:10.123Z."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.") + \
        f"{datetime.now(timezone.utc).microsecond // 1000:03d}Z"


def text_hash(text: str) -> str:
    """SHA-256 of the submitted text. We store the hash, not the raw text."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


# --- Content store -------------------------------------------------------

def save_content(record: dict) -> None:
    with _lock:
        _content[record["content_id"]] = record


def get_content(content_id: str):
    with _lock:
        return _content.get(content_id)


def set_status(content_id: str, status: str) -> bool:
    """Update a record's status. Returns False if the id is unknown."""
    with _lock:
        record = _content.get(content_id)
        if record is None:
            return False
        record["status"] = status
        return True


def record_appeal(content_id: str, appeal: dict):
    """Flip status to under_review and store the appeal alongside the original
    decision (the original classification fields are left untouched, so the
    contest stays auditable). Returns the record, or None if the id is unknown.
    """
    with _lock:
        record = _content.get(content_id)
        if record is None:
            return None
        record["status"] = "under_review"
        record.setdefault("appeals", []).append(appeal)
        return record


# --- Audit log -----------------------------------------------------------

def _read_log() -> list:
    if not os.path.exists(AUDIT_LOG_PATH):
        return []
    try:
        with open(AUDIT_LOG_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    except (json.JSONDecodeError, OSError):
        # A corrupt/empty file shouldn't crash a submission; start fresh.
        return []


def append_audit(entry: dict) -> None:
    """Append one structured entry to the append-only JSON audit log."""
    with _lock:
        log = _read_log()
        log.append(entry)
        with open(AUDIT_LOG_PATH, "w", encoding="utf-8") as f:
            json.dump(log, f, indent=2)


def get_log(content_id: str = None) -> list:
    """Return audit entries, optionally filtered to one content_id."""
    with _lock:
        log = _read_log()
    if content_id:
        return [e for e in log if e.get("content_id") == content_id]
    return log


def now() -> str:
    return _now()
