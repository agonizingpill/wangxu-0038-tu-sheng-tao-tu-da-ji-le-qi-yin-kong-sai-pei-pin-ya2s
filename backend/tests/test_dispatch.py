"""Pure arithmetic checks for the evening dispatch estimator."""
import pytest

from domain.dispatch import fundamental, proposal, rank

BODY = {"body_code": "BODY-A", "target_hz": 435.0, "tolerance_hz": 4.0}
STOPPER = {"code": "STOP-A", "stroke_mm": 10.0}


def sweep(depths, *, target=435.0):
    probes = []
    for depth in depths:
        f1 = 470 - 5 * depth
        probes.append({"depth_mm": depth, "f1": f1, "f2": 2 * f1, "f3": 3 * f1})
    return proposal(probes, BODY, STOPPER, session_code="SESS-A")


def test_fundamental_collapses_harmonics():
    hz, spread = fundamental({"f1": 435, "f2": 872, "f3": 1306})
    assert abs(hz - 435) < 1
    assert spread <= 2


def test_empty_bench_starts_shallow():
    found = proposal([], BODY, STOPPER, session_code="SESS-A")
    assert found["depth_mm"] == 1.0
    assert found["confidence"] == 0.0
    assert "行程" in found["reason"]


def test_every_prescription_stays_inside_travel():
    for stroke in (0.05, 0.2, 1.0, 6.5, 10.0, 30.0):
        comfit = {"code": "STOP-A", "stroke_mm": stroke}
        for depths in ((), (0.0,), (0.0, min(0.1, stroke)), (1.0, 2.0, 3.0)):
            usable = [d for d in depths if d <= stroke]
            probes = [
                {"depth_mm": d, "f1": 470 - 3 * d, "f2": 2 * (470 - 3 * d), "f3": 3 * (470 - 3 * d)}
                for d in usable
            ]
            found = proposal(probes, BODY, comfit, session_code="SESS-A")
            assert found is None or 0.0 <= found["depth_mm"] <= stroke


def test_confidence_grows_with_sweep_breadth():
    few = sweep([1, 2])
    many = sweep([1, 2, 3, 4, 5, 6, 7])
    assert many["confidence"] > few["confidence"]
    assert many["confidence"] <= 1.0


def test_target_gap_is_flagged_and_sampled():
    found = sweep([1, 2, 3])
    assert found["priority"] == "gap"
    assert found["target_depth_mm"] is not None
    assert found["gap_mm"] > 0
    assert "缺测" in found["reason"]


def test_dense_sweep_continues_near_target():
    found = sweep([1, 2, 3, 4, 5, 6, 7, 8])
    assert found["priority"] == "routine"
    assert abs(found["depth_mm"] - found["target_depth_mm"]) <= 0.3


def test_single_probe_widens_span_instead_of_extrapolating():
    found = sweep([1])
    assert found["priority"] == "gap"
    assert found["target_depth_mm"] is None
    assert found["depth_mm"] > 1


def test_urgent_outranks_gap_and_routine():
    urgent = sweep([1, 2, 3])
    urgent["priority"] = "urgent"
    urgent["session_code"] = "SESS-B"
    joined = sweep([1, 2, 3])
    order = rank([joined, urgent])
    assert order[0]["priority"] == "urgent"


def test_sweep_uses_median_across_harmonics():
    rng = [{"depth_mm": d, "f1": 470 - 5 * d, "f2": 2 * (470 - 5 * d) + 3,
            "f3": 3 * (470 - 5 * d) - 2} for d in (1, 2, 3, 4, 5, 6, 7)]
    found = proposal(rng, BODY, STOPPER, session_code="SESS-A")
    assert 430 <= found["estimated_hz"] <= 440
