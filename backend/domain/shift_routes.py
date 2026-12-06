"""Expose evening shift dispatch for the shared listening room."""
from fastapi import APIRouter, Depends
from core.access import allow
from core.db import transaction
from domain.dispatch_service import (
    ClaimInput, ReturnInput, ShiftInput, _plain_shift, claim, open_shift, queue, returned, shift,
)

router = APIRouter(tags=["Shift dispatch"])


@router.post("/shifts", status_code=201)
def open(form: ShiftInput, actor=Depends(allow("admin"))):
    with transaction() as conn:
        return open_shift(conn, form, actor["username"])


@router.get("/shifts/{code}")
def inspect(code: str, _actor=Depends(allow())):
    with transaction() as conn:
        return {
            "shift": _plain_shift(shift(conn, code)),
            "claims": conn.execute(
                "SELECT id, session_code, body_code, stopper_code, technician, depth_mm, "
                "attempt, note, late, claimed_at, returned_at, tone_try_no FROM shift_claims "
                "WHERE shift_code=%s ORDER BY id",
                (code,),
            ).fetchall(),
        }


@router.get("/shifts/{code}/queue")
def queue_view(code: str, _actor=Depends(allow())):
    with transaction() as conn:
        return queue(conn, code)


@router.post("/shifts/{code}/claims", status_code=201)
def take(code: str, body: ClaimInput, actor=Depends(allow("operator", "admin"))):
    with transaction() as conn:
        return claim(conn, code, body, actor["username"])


@router.post("/shifts/{code}/claims/{claim_id}/return", status_code=201)
def give_back(code: str, claim_id: int, body: ReturnInput, actor=Depends(allow("operator", "admin"))):
    with transaction() as conn:
        return returned(conn, code, claim_id, body, actor)
