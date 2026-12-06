"""Estimate bench pitch and prescribe the next insertion segment.

The workshop shares one listening room between technicians.  A dispatcher
therefore has to answer two questions for every bench: how far the tuning
curve has been mapped, and which insertion depth is still missing near the
target pitch.  This module keeps that arithmetic free of database access so
it can be exercised without a live bench.
"""
from statistics import median

import numpy as np
from sklearn.linear_model import HuberRegressor

# Depths closer than this to an existing probe count as already sampled.
MIN_CLEARANCE_MM = 0.15
MAX_CLEARANCE_MM = 0.30
CLEARANCE_RATIO = 0.03
GRID_STEP_MM = 0.10

PRIORITY_WEIGHTS = {"urgent": 3, "gap": 2, "routine": 1}


def fundamental(row):
    """Collapse the three harmonic peaks onto one fundamental and a spread."""
    peaks = (float(row["f1"]), float(row["f2"]) / 2, float(row["f3"]) / 3)
    return median(peaks), max(peaks) - min(peaks)


def _grouped(rows):
    """Return distinct depths, their median fundamentals and peak spreads."""
    grouped, spreads = {}, []
    for row in rows:
        hz, spread = fundamental(row)
        depth = round(float(row["depth_mm"]), 4)
        grouped.setdefault(depth, []).append(hz)
        spreads.append((hz, spread))
    depths = sorted(grouped)
    values = [median(grouped[depth]) for depth in depths]
    return depths, values, spreads


def _curve(depths, values):
    """Build a robust depth-to-fundamental predictor."""
    depths = np.asarray(depths, dtype=float)
    values = np.asarray(values, dtype=float)
    if len(depths) >= 3:
        features = np.column_stack((depths / 5.0, (depths / 5.0) ** 2))
        model = HuberRegressor(epsilon=1.35, alpha=.003, max_iter=1000).fit(features, values)

        def predict(points):
            points = np.atleast_1d(np.asarray(points, dtype=float))
            features = np.column_stack((points / 5.0, (points / 5.0) ** 2))
            return np.maximum(model.predict(features), 1.0)

    elif len(depths) == 2:
        slope = (values[1] - values[0]) / (depths[1] - depths[0])

        def predict(points):
            points = np.atleast_1d(np.asarray(points, dtype=float))
            # Extrapolate the straight tuning slope so a target outside the
            # sampled span still gets a depth inside the stopper travel.
            return np.maximum(values[0] + slope * (points - depths[0]), 1.0)

    else:
        def predict(points):
            points = np.atleast_1d(np.asarray(points, dtype=float))
            return np.full(points.shape, max(values[0], 1.0))

    return predict


def _at(predict, depth):
    return float(predict(depth)[0])


def _grid(stroke):
    """Candidate insertion depths across the stopper travel, in steps."""
    stroke = float(stroke)
    points = {0.0, stroke}
    step = GRID_STEP_MM
    count = int(stroke // step)
    points.update(round(index * step, 2) for index in range(1, count + 1))
    return np.asarray(sorted(point for point in points if 0.0 <= point <= stroke))


def _clearance(stroke):
    """Minimum unsampled spacing that still counts as a fresh segment."""
    return max(MIN_CLEARANCE_MM, min(MAX_CLEARANCE_MM, float(stroke) * CLEARANCE_RATIO))


def _clamp(depth, stroke):
    """Keep a prescribed depth inside the physical stopper travel."""
    return round(max(0.0, min(float(depth), float(stroke))), 2)


def _confidence(spreads, depths, grouped_values, predict, tolerance, stroke):
    """Rate how much the measured sweeps support the current pitch estimate."""
    if not spreads:
        return 0.0
    consistency = median(max(0.0, 1.0 - spread / max(hz, 1.0)) for hz, spread in spreads)
    breadth = min(1.0, len(set(depths)) / 7.0)
    coverage = min(1.0, (max(depths) - min(depths)) / max(float(stroke), 1.0))
    residuals = [abs(_at(predict, depth) - value) for depth, value in zip(depths, grouped_values)]
    fit = 1.0 / (1.0 + median(residuals) / max(float(tolerance), 1.0))
    score = 0.5 * breadth + 0.3 * coverage + 0.2 * fit
    return round(min(1.0, max(0.0, consistency * score)), 4)


def proposal(probes, frame, stopper, *, session_code, urgent=False):
    """Return the next segment prescription, or ``None`` if nothing is left."""
    stroke = float(stopper["stroke_mm"])
    target = float(frame["target_hz"])
    tolerance = float(frame["tolerance_hz"])
    rows = list(probes)

    if not rows:
        depth = _clamp(1.0, stroke)
        return {
            "session_code": session_code,
            "body_code": frame["body_code"],
            "stopper_code": stopper["code"],
            "target_hz": target,
            "stroke_mm": stroke,
            "depth_mm": depth,
            "estimated_hz": target,
            "confidence": 0.0,
            "priority": "urgent" if urgent else "routine",
            "target_depth_mm": None,
            "gap_mm": round(stroke, 2),
            "context": "急件等定塞深" if urgent else "开台未扫",
            "reason": (
                f"{'急件' if urgent else '待测'}：尚无扫试记录，塞件行程 0–{stroke:.1f} mm；"
                f"先取 {depth:.2f} mm 建立音高曲线，暂以目标 {target:.1f} Hz 为基准，把握 0.00"
            ),
        }

    depths, values, spreads = _grouped(rows)
    clearance = _clearance(stroke)
    sampled = np.asarray(depths, dtype=float)
    grid = _grid(stroke)
    distances = np.min(np.abs(grid[:, None] - sampled[None, :]), axis=1)
    available = grid[distances >= clearance - 1e-9]
    if len(available) == 0:
        return None

    if len(depths) < 2:
        # A single depth cannot identify a tuning curve.  Widen the sweep to
        # the depth farthest from what has been measured instead of
        # extrapolating from one point.
        open_gap = float(np.max(distances))
        depth = _clamp(float(grid[int(np.argmax(distances))]), stroke)
        estimated = float(values[0])
        confidence = _confidence(
            spreads, depths, values,
            lambda points: np.full(np.atleast_1d(np.asarray(points, float)).shape, values[0]),
            tolerance, stroke,
        )
        return {
            "session_code": session_code,
            "body_code": frame["body_code"],
            "stopper_code": stopper["code"],
            "target_hz": target,
            "stroke_mm": stroke,
            "depth_mm": depth,
            "estimated_hz": round(estimated, 2),
            "confidence": confidence,
            "priority": "urgent" if urgent else "gap",
            "target_depth_mm": None,
            "gap_mm": round(open_gap, 2),
            "context": "急件等定塞深" if urgent else "扫试跨度不足",
            "reason": (
                f"{'急件优先' if urgent else '扫试跨度不足'}：目前只有 {len(depths)} 个深度"
                f"（{min(depths):.2f} mm）实测，无法拟合音高曲线；"
                f"先补最远的 {depth:.2f} mm（行程 0–{stroke:.1f} mm 内），"
                f"拉开跨度后再估计目标塞深，把握 {confidence:.2f}"
            ),
        }

    predict = _curve(depths, values)
    predicted = predict(grid)
    target_depth = float(grid[int(np.argmin(np.abs(predicted - target)))])
    gap = float(np.min(np.abs(sampled - target_depth)))
    if urgent:
        priority = "urgent"
    elif gap > clearance + 1e-9:
        priority = "gap"
    else:
        priority = "routine"

    # Prefer a depth as close to the estimated target setting as possible;
    # estimated pitch breaks ties between the two neighbouring sides.
    available_hz = predict(available)
    first = np.lexsort((np.abs(available_hz - target), np.abs(available - target_depth)))[0]
    depth = _clamp(float(available[first]), stroke)
    estimated = max(1.0, _at(predict, depth))
    confidence = _confidence(spreads, depths, values, predict, tolerance, stroke)
    target_hz = _at(predict, target_depth)
    difference = estimated - target

    if gap > clearance + 1e-9:
        lead = "急件优先" if urgent else "目标音附近缺测"
        gap_text = f"目标深度 {target_depth:.2f} mm 的 {clearance:.2f} mm 内没有实测"
        context = "急件等定塞深" if urgent else "目标音附近缺测"
    else:
        lead = "急件优先" if urgent else "继续细化目标"
        gap_text = f"目标深度 {target_depth:.2f} mm 附近已有测点，改在相邻深度细化"
        context = "急件等定塞深" if urgent else "继续细化目标"
    reason = (
        f"{lead}：已扫 {len(depths)} 个深度（{min(depths):.2f}–{max(depths):.2f} mm）；"
        f"三阶谐波估计最接近目标 {target:.1f} Hz 的塞深约 {target_depth:.2f} mm"
        f"（拟合 {target_hz:.1f} Hz）；{gap_text}；"
        f"下一段 {depth:.2f} mm（行程 0–{stroke:.1f} mm 内），预计 {estimated:.1f} Hz"
        f"（差 {difference:+.1f} Hz），把握 {confidence:.2f}"
    )
    if urgent:
        context = "急件等定塞深"
    elif priority == "gap":
        context = "目标音附近缺测"
    else:
        context = "继续细化目标"
    return {
        "session_code": session_code,
        "body_code": frame["body_code"],
        "stopper_code": stopper["code"],
        "target_hz": target,
        "stroke_mm": stroke,
        "depth_mm": depth,
        "estimated_hz": round(estimated, 2),
        "confidence": confidence,
        "priority": priority,
        "target_depth_mm": round(target_depth, 2),
        "gap_mm": round(gap, 2),
        "reason": reason,
        "context": context,
    }


def rank(candidates):
    """Order open benches: urgent first, then the widest target-depth gap."""
    return sorted(
        candidates,
        key=lambda item: (
            -PRIORITY_WEIGHTS[item["priority"]],
            -item["gap_mm"],
            item["confidence"],
            item["session_code"],
        ),
    )
