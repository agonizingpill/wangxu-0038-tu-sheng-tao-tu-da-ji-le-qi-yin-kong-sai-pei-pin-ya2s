-- Evening shared listening room: one claim per bench per shift.
CREATE TABLE shifts (
    code text PRIMARY KEY,
    started_at timestamptz NOT NULL DEFAULT now(),
    segment_quota integer NOT NULL CHECK (segment_quota > 0),
    urgent_sessions jsonb NOT NULL DEFAULT '[]'::jsonb,
    opened_by text NOT NULL REFERENCES users(username)
);

-- Every segment dispatched to a technician consumes its shift quota.  A late
-- sweep belongs to the order it was measured for, so the claim keeps its
-- original shift code and is never counted against the current one.
CREATE TABLE shift_claims (
    id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    shift_code text NOT NULL REFERENCES shifts(code),
    session_code text NOT NULL REFERENCES fitting_sessions(code),
    body_code text NOT NULL REFERENCES clay_bodies(code),
    stopper_code text NOT NULL REFERENCES tuning_stoppers(code),
    technician text NOT NULL REFERENCES users(username),
    depth_mm float NOT NULL CHECK (depth_mm >= 0),
    attempt integer NOT NULL CHECK (attempt > 0),
    note text,
    tone_try_no integer,
    -- A late sweep keeps the order it was measured for.
    late boolean NOT NULL DEFAULT false,
    claimed_at timestamptz NOT NULL DEFAULT now(),
    returned_at timestamptz,
    UNIQUE (shift_code, session_code, attempt)
);

-- While a segment is out, the bench, its body and its stopper stay with one
-- technician.  These partial unique indexes are the
-- serialisation point: two concurrent claims cannot both win.
CREATE UNIQUE INDEX shift_claims_open_bench
    ON shift_claims (session_code) WHERE returned_at IS NULL;
CREATE UNIQUE INDEX shift_claims_open_body
    ON shift_claims (body_code) WHERE returned_at IS NULL;
CREATE UNIQUE INDEX shift_claims_open_stopper
    ON shift_claims (stopper_code) WHERE returned_at IS NULL;

-- Recently returned real measurements: the next dispatch reads these first.
CREATE VIEW shift_returns AS
SELECT c.shift_code, c.session_code, c.stopper_code, c.depth_mm, c.returned_at,
       t.try_no, t.f1, t.f2, t.f3
  FROM shift_claims c
  JOIN bench_tones t
    ON t.session_code = c.session_code
   AND t.try_no = c.tone_try_no
 WHERE c.returned_at IS NOT NULL;
