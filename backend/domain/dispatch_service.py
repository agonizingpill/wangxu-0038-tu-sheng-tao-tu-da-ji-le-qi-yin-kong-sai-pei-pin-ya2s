"""Dispatch the next sweep segment to one technician per shared bench.

Rules enforced here:

* a shift admits at most ``segment_quota`` claimed segments, even when two
  technicians submit claims at the same instant (the shift row is locked);
* while a segment is out, its bench, body and stopper stay with one technician
  (partial unique indexes back this up);
* a late measurement returns against the claim it was ordered for, so it does
  not consume the new shift's quota;
* the very next dispatch reads every returned measurement, including late ones.
"""
from statistics import median
from typing import Annotated

from psycopg.types.json import Jsonb
from pydantic import BaseModel, Field, StringConstraints

from core.errors import DomainError
from domain.dispatch import proposal, rank
from domain.sessions import working
from domain.tones import ToneInput, record

ShiftRef = Annotated[str, StringConstraints(strip_whitespace=True, pattern=r"^[A-Z0-9-]{3,36}$")]


class ShiftInput(BaseModel):
    code: ShiftRef
    segment_quota: int = Field(ge=1, le=20)
    urgent_sessions: list[ShiftRef] = Field(default_factory=list)


class ClaimInput(BaseModel):
    session_code: ShiftRef | None = None
    note: str | None = Field(default=None, max_length=200)


class ReturnInput(BaseModel):
    tone: ToneInput
    note: str | None = Field(default=None, max_length=200)


def shift(conn, code):
    row = conn.execute("SELECT * FROM shifts WHERE code=%s", (code,)).fetchone()
    if not row:
        raise DomainError(404, "Shift not found")
    return row


def _plain_shift(row):
    """Return a shift row with JSON-friendly urgency list."""
    if row is None:
        return None
    return {**row, "urgent_sessions": sorted(_urgent(row))}


def open_shift(conn, form, actor):
    known = {
        row["code"]
        for row in conn.execute("SELECT code FROM fitting_sessions").fetchall()
    }
    urgent = list(dict.fromkeys(form.urgent_sessions))
    missing = [code for code in urgent if code not in known]
    if missing:
        raise DomainError(404, f"Fitting session {missing[0]} not found")
    row = conn.execute(
        "INSERT INTO shifts(code,segment_quota,urgent_sessions,opened_by) "
        "VALUES (%s,%s,%s,%s) RETURNING *",
        (form.code, form.segment_quota, Jsonb(urgent), actor),
    ).fetchone()
    return _plain_shift(row)


def _urgent(current):
    sessions = current.get("urgent_sessions") or ()
    return set(getattr(sessions, "obj", sessions))


def _open_benches(conn):
    """Sessions that can still be swept: not delivered and nothing held out."""
    return conn.execute(
        "SELECT s.code, b.code AS body_code, b.target_hz, b.tolerance_hz, "
        "       st.code AS stopper_code, st.stroke_mm "
        "  FROM fitting_sessions s "
        "  JOIN clay_bodies b ON b.code = s.body_code "
        "  JOIN tuning_stoppers st ON st.code = s.stopper_code "
        " WHERE NOT EXISTS (SELECT 1 FROM matched_sets m WHERE m.session_code = s.code) "
        "   AND NOT EXISTS (SELECT 1 FROM shift_claims c "
        "                    WHERE c.returned_at IS NULL "
        "                      AND (c.session_code = s.code "
        "                           OR c.body_code = s.body_code "
        "                           OR c.stopper_code = s.stopper_code)) "
        " ORDER BY s.code"
    ).fetchall()


def _probes(conn, session_code):
    """Real sweep peaks, including any segment returned late."""
    return conn.execute(
        "SELECT try_no, depth_mm, f1, f2, f3, kind FROM bench_tones "
        " WHERE session_code=%s AND kind='probe' ORDER BY try_no",
        (session_code,),
    ).fetchall()


def _recent_returns(conn, session_code):
    """The last few returned measurements for this bench, for the reason text."""
    return conn.execute(
        "SELECT depth_mm, f1, f2, f3, returned_at FROM shift_returns "
        " WHERE session_code=%s ORDER BY returned_at DESC LIMIT 3",
        (session_code,),
    ).fetchall()


def _candidate(conn, bench, urgent=False):
    probes = _probes(conn, bench["code"])
    frame = {
        "code": bench["body_code"],
        "body_code": bench["body_code"],
        "target_hz": bench["target_hz"],
        "tolerance_hz": bench["tolerance_hz"],
    }
    stopper = {"code": bench["stopper_code"], "stroke_mm": bench["stroke_mm"]}
    found = proposal(probes, frame, stopper, session_code=bench["code"], urgent=urgent)
    if found is None:
        return None
    found["probe_count"] = len(probes)
    found["distinct_depths"] = len({round(float(row["depth_mm"]), 4) for row in probes})
    recent = _recent_returns(conn, bench["code"])
    if recent:
        latest = recent[0]
        peak = median([latest["f1"], latest["f2"] / 2, latest["f3"] / 3])
        found["reason"] += (
            f"；已纳入刚交回的 {float(latest['depth_mm']):.2f} mm 实测（{peak:.1f} Hz）"
        )
        found["recent_returns"] = [
            {"depth_mm": float(row["depth_mm"]),
             "fundamental_hz": round(median([row["f1"], row["f2"] / 2, row["f3"] / 3]), 2)}
            for row in recent
        ]
    return found


def queue(conn, code):
    """Rank open benches without consuming shift quota."""
    current = shift(conn, code)
    urgent = _urgent(current)
    candidates = [
        item
        for item in (
            _candidate(conn, bench, bench["code"] in urgent)
            for bench in _open_benches(conn)
        )
        if item
    ]
    return {"shift": code, "candidates": rank(candidates)}


def claim(conn, code, form, actor):
    """Lock the shift, check quota, then pick and record the next segment."""
    current = conn.execute("SELECT * FROM shifts WHERE code=%s FOR UPDATE", (code,)).fetchone()
    if not current:
        raise DomainError(404, "Shift not found")
    used = conn.execute(
        "SELECT count(*) AS n FROM shift_claims WHERE shift_code=%s", (code,)
    ).fetchone()["n"]
    if used >= current["segment_quota"]:
        raise DomainError(409, "Shift segment quota is exhausted")

    benches = _open_benches(conn)
    if form.session_code:
        benches = [bench for bench in benches if bench["code"] == form.session_code]
        if not benches:
            raise DomainError(409, "Bench is already claimed or delivered")
    urgent = _urgent(current)
    candidates = [
        item
        for item in (
            _candidate(conn, bench, bench["code"] in urgent)
            for bench in benches
        )
        if item
    ]
    candidates = rank(candidates)
    if not candidates:
        raise DomainError(409, "No bench has an unsampled segment left")

    chosen = candidates[0]
    attempt = conn.execute(
        "SELECT coalesce(max(attempt),0)+1 AS n FROM shift_claims WHERE session_code=%s",
        (chosen["session_code"],),
    ).fetchone()["n"]
    row = conn.execute(
        "INSERT INTO shift_claims(shift_code,session_code,body_code,stopper_code,technician,"
        "depth_mm,attempt,note) VALUES (%s,%s,%s,%s,%s,%s,%s,%s) RETURNING *",
        (code, chosen["session_code"], chosen["body_code"], chosen["stopper_code"],
         actor, chosen["depth_mm"], attempt, form.note),
    ).fetchone()
    chosen["claim_id"] = row["id"]
    chosen["attempt"] = row["attempt"]
    chosen["technician"] = actor
    chosen["shift"] = code
    chosen["remaining_quota"] = current["segment_quota"] - used - 1
    return chosen


def returned(conn, code, claim_id, form, actor_user):
    """Record the measured clip and close the claim under its original order."""
    actor = actor_user["username"]
    # ``code`` is the shift the work is being handed back under; a late
    # segment may reference a shift that has already closed, so the claim row
    # itself is the authority for the original order.
    shift(conn, code)
    row = conn.execute(
        "SELECT * FROM shift_claims WHERE id=%s FOR UPDATE", (claim_id,)
    ).fetchone()
    if not row:
        raise DomainError(404, "Shift claim not found")
    if row["returned_at"] is not None:
        raise DomainError(409, "This segment was already returned")
    if row["technician"] != actor:
        raise DomainError(403, "Only the assigned technician can return this segment")

    _, _frame, plug = working(conn, row["session_code"])
    if form.tone.depth_mm > plug["stroke_mm"]:
        raise DomainError(409, "Test insertion exceeds the stopper travel")
    if form.tone.kind.value != "probe":
        raise DomainError(409, "A dispatched sweep segment must be returned as a probe")
    if abs(form.tone.depth_mm - row["depth_mm"]) > 0.05:
        raise DomainError(409, "Returned depth differs from the dispatched segment")

    tone = record(conn, row["session_code"], form.tone)
    late = row["shift_code"] != code
    conn.execute(
        "UPDATE shift_claims SET returned_at=now(), tone_try_no=%s, late=%s, "
        "note=coalesce(%s,note) WHERE id=%s",
        (tone["try_no"], late, form.note, claim_id),
    )
    # The segment keeps its original shift code, so it never consumes the
    # current shift's quota; the next dispatch reads it as a normal probe.
    return {
        "claim_id": claim_id,
        "original_shift": row["shift_code"],
        "returned_during_shift": code,
        "late_for_new_shift": late,
        "session_code": row["session_code"],
        "depth_mm": tone["depth_mm"],
        "try_no": tone["try_no"],
        "tone": tone,
    }
