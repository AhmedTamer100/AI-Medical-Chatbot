"""Session endpoints: the audit trace of a conversation, and clearing it."""

from typing import Annotated, Any

from fastapi import APIRouter, Depends

from app.core.dependencies import get_audit_log, get_session_store
from app.core.exceptions import NotFound
from app.infrastructure.audit import AuditLog
from app.infrastructure.db.base import SessionStore

router = APIRouter(prefix="/sessions", tags=["sessions"])


@router.get("/{session_id}/trace")
def trace(
    session_id: str,
    audit: Annotated[AuditLog, Depends(get_audit_log)],
    sessions: Annotated[SessionStore, Depends(get_session_store)],
) -> dict[str, Any]:
    state = sessions.load(session_id)
    steps = audit.read(session_id)
    if state is None and not steps:
        raise NotFound(f"Session {session_id!r} not found.")
    return {
        "session_id": session_id,
        "state": state.model_dump(mode="json") if state else None,
        "steps": steps,
    }


@router.delete("/{session_id}")
def delete_session(
    session_id: str, sessions: Annotated[SessionStore, Depends(get_session_store)]
) -> dict[str, Any]:
    if not sessions.delete(session_id):
        raise NotFound(f"Session {session_id!r} not found.")
    return {"session_id": session_id, "deleted": True}
