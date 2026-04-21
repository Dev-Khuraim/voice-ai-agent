from fastapi import APIRouter, HTTPException

from app.agent.memory import session_store

router = APIRouter(prefix="/sessions", tags=["sessions"])


@router.get("/")
def list_sessions():
    return {"active_sessions": session_store.active_count}


@router.delete("/{session_id}", status_code=204)
def delete_session(session_id: str):
    session = session_store._sessions.get(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found")
    session_store.delete(session_id)
