"""Append-only JSONL audit log: every external call and every chat turn's steps.

Never receives key values. With `LOG_MESSAGES=false`, message text is replaced by
"[redacted]" (use `AuditLog.text()` for any user or assistant text).
"""

import json
from datetime import UTC, datetime
from pathlib import Path
from threading import Lock
from typing import Any


class AuditLog:
    def __init__(self, path: str | Path, log_messages: bool = True) -> None:
        self.path = Path(path)
        self.log_messages = log_messages
        self._lock = Lock()

    def text(self, value: str | None) -> str | None:
        return value if self.log_messages or value is None else "[redacted]"

    def record(self, event: str, **fields: Any) -> None:
        entry = {"ts": datetime.now(UTC).isoformat(timespec="milliseconds"), "event": event}
        entry.update(fields)
        line = json.dumps(entry, ensure_ascii=False, default=str)
        with self._lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as f:
                f.write(line + "\n")

    def read(self, session_id: str | None = None, limit: int = 200) -> list[dict[str, Any]]:
        """Most recent entries (optionally for one session), oldest first."""
        if not self.path.exists():
            return []
        rows = []
        for line in self.path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if session_id is None or row.get("session_id") == session_id:
                rows.append(row)
        return rows[-limit:]
