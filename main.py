#!/usr/bin/env python3
"""Undervisited Radar: rank games most likely to break out in 30 days.

Mechanistic forecaster. For every game under the visit cap we fit a
log-linear trend to its daily visits, shrink the slope toward the
platform-wide drift measured on established games, project a level and
a growth path, and integrate over how long the growth might last.
That gives a per-game breakout probability. A small Monte Carlo over
week types (nothing / quiet / normal / viral), weighted by a posterior
built from the platform drift, then decides how many games to list.
Pure standard library, fixed random seed, fully deterministic.
"""

import json
import math
import os
import random
import statistics
from pathlib import Path

VISIT_CAP = 25000
BREAKOUT_TARGET = 100000
RNG_SEED = 12345
SIMS_PER_KIND = 6000

WEEK_KINDS = (
    ("nothing", -0.0235, 0, 0),
    ("quiet", -0.008, 2, 4),
    ("normal", 0.001, 4, 8),
    ("viral", 0.0265, 11, 18),
)

# Discount weights for ranks 1..10: 1 / log2(rank + 1).
DISCOUNT_WEIGHTS = [1.0 / math.log2(rank + 1) for rank in range(1, 11)]
DISCOUNT_PREFIX = [0.0]
for _w in DISCOUNT_WEIGHTS:
    DISCOUNT_PREFIX.append(DISCOUNT_PREFIX[-1] + _w)

# Sum of 0.59^t for t = 1..30, used by the spike correction.
SPIKE_DECAY_SUM = sum(0.59 ** t for t in range(1, 31))


def clip(value, low, high):
    if value < low:
        return low
    if value > high:
        return high
    return value


def sigmoid(z):
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    e = math.exp(z)
    return e / (1.0 + e)


def exp_clipped(x):
    return math.exp(clip(x, -30.0, 30.0))


def to_float(value, default=0.0):
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def ols(xs, ys):
    """Ordinary least squares on (xs, ys).

    Returns (intercept, slope, slope standard error, t statistic).
    A single point carries no slope information, so a deliberately
    large error is reported for it and the slope is trusted little.
    """
    n = len(xs)
    if n == 1:
        return ys[0], 0.0, 9.0, 0.0
    xbar = sum(xs) / n
    ybar = sum(ys) / n
    sxx = sum((x - xbar) ** 2 for x in xs)
    sxy = sum((x - xbar) * (y - ybar) for x, y in zip(xs, ys))
    slope = sxy / sxx if sxx > 0 else 0.0
    intercept = ybar - slope * xbar
    if n > 2 and sxx > 0:
        ssr = sum((y - (intercept + slope * x)) ** 2 for x, y in zip(xs, ys))
        s2 = ssr / n
        se = math.sqrt(s2 / sxx) if s2 > 0 else 0.01
        se = max(se, 0.01)
    else:
        # Two points fit exactly, so the residual-based error is zero
        # and the 0.01 floor applies.
        se = 0.01
    t_stat = slope / se if se != 0 else 0.0
    return intercept, slope, se, t_stat


def nonzero_points(daily):
    points = []
    for i, v in enumerate(daily):
        fv = to_float(v, 0.0)
        if fv > 0:
            points.append((i, fv))
    return points


def platform_drift(games):
    """Median log-slope over established games, plus how many there are."""
    slopes = []
    for game in games:
        if not isinstance(game, dict):
            continue
        if to_float(game.get("days_since_release")) < 14:
            continue
        if to_float(game.get("visits")) < 1000:
            continue
        daily = game.get("daily_visits") or []
        points = nonzero_points(daily)
        if len(points) < 10:
            continue
        xs = [i for i, _ in points]
        ys = [math.log(v) for _, v in points]
        _, slope, _, _ = ols(xs, ys)
        slopes.append(slope)
    if not slopes:
        return 0.0, 0
    return statistics.median(slopes), len(slopes)


def future_total(level, growth, duration):
    """Projected visits over the next 30 days.

    Positive growth compounds for `duration` days and then holds the
    reached level; negative growth decays for the whole window.
    """
    if abs(growth) < 1e-9:
        return 30.0 * level
    eg = exp_clipped(growth)
    denom = eg - 1.0
    if denom == 0:
        return 30.0 * level
    if growth >= 0:
        egd = exp_clipped(growth * duration)
        return level * eg * (egd - 1.0) / denom + (30 - duration) * level * egd
    return level * eg * (exp_clipped(growth * 30) - 1.0) / denom


def game_probability(game, drift):
    visits = to_float(game.get("visits"))
    favorites = to_float(game.get("favorites"))
    session = to_float(game.get("avg_session_min"))
    daily = game.get("daily_visits") or []
    if not daily:
        return 0.0
    points = nonzero_points(daily)
    nz = len(points)
    if nz == 0:
        return 0.0

    xs = [i for i, _ in points]
    ys = [math.log(v) for _, v in points]
    values = [v for _, v in points]
    last_idx = len(daily) - 1
    last_value = to_float(daily[-1])

    if nz == 1:
        slope = 0.0
        se = 9.0
        t_stat = 0.0
        fitted = values[0]
    else:
        intercept, slope, se, t_stat = ols(xs, ys)
        fitted = exp_clipped(intercept + slope * last_idx)

    # Shrink the fitted slope toward the platform drift; the prior
    # variance 0.0025 controls how hard the shrinkage pulls.
    g_shrunk = (slope / (se * se) + drift / 0.0025) / (1.0 / (se * se) + 1.0 / 0.0025)

    if nz >= 3:
        med_last3 = statistics.median(values[-3:])
        level = math.exp(
            0.918033 * math.log(max(fitted, 1e-12))
            + 0.081967 * math.log(max(med_last3, 1e-12))
        )
    elif nz == 2:
        level = fitted * 0.849351
    else:
        level = fitted * 0.435373

    if nz >= 5:
        gc = g_shrunk
    elif nz >= 3:
        gc = g_shrunk * 0.473330 + drift * 0.526670
    elif nz == 2:
        gc = g_shrunk * 0.216406 + drift * 0.783594
    else:
        gc = drift + 0.019095

    scenarios = (
        (clip(gc - se, -0.3, 0.45), 0.25),
        (clip(gc, -0.3, 0.45), 0.5),
        (clip(gc + se, -0.3, 0.45), 0.25),
    )

    fav_pct = favorites / max(visits, 1.0) * 100.0

    dmed = math.exp(
        1.419991
        + 0.009670 * fav_pct
        + 0.022459 * session
        + 0.147248 * math.log1p(max(t_stat, 0.0))
    )
    if nz <= 4:
        dmed *= 1.106707
    dmed *= math.exp(1.138560 * drift * 10)
    dmed = clip(dmed, 1.0, 28.0)

    q = sigmoid(
        -0.408047
        + 0.111368 * clip(t_stat, -5.0, 20.0)
        + 4.152965 * max(gc, 0.0)
        + 0.015877 * fav_pct
        + 0.050735 * session
        + (0.415462 if nz <= 4 else 0.0)
    )

    # Duration distribution: growers get a lognormal around dmed,
    # non-growers an exponential decay, mixed by q.
    mu = math.log(dmed)
    sigma = 0.390553
    norm_const = sigma * math.sqrt(2.0 * math.pi)
    duration_weights = []
    for d in range(31):
        x = max(float(d), 0.5)
        pdf = math.exp(-((math.log(x) - mu) ** 2) / (2.0 * sigma * sigma)) / (x * norm_const)
        duration_weights.append(q * pdf + (1.0 - q) * math.exp(-d / 2.0))
    total_w = sum(duration_weights)
    if total_w > 0:
        duration_weights = [w / total_w for w in duration_weights]
    else:
        duration_weights = [1.0 / 31.0] * 31

    # Spike correction: a recent isolated peak that has already fallen
    # back caps the projection at a decayed continuation of the tail.
    spike_cap = None
    peak_idx = max(range(len(daily)), key=lambda i: to_float(daily[i]))
    peak = to_float(daily[peak_idx])
    if peak > 0:
        others = [
            to_float(v)
            for i, v in enumerate(daily)
            if i != peak_idx and to_float(v) > 0
        ]
        isolation = peak / statistics.median(others) if others else 1.0
        post = last_value / peak if peak_idx < last_idx else 1.0
        if isolation >= 4.311849 and (last_idx - peak_idx) <= 5 and post < 0.505001:
            spike_cap = last_value * SPIKE_DECAY_SUM + level * 7.819553

    young_plateau = 5 <= nz <= 7 and fitted > 800 and slope < 0.05

    need = BREAKOUT_TARGET - visits
    prob = 0.0
    for growth, w_scenario in scenarios:
        inner = 0.0
        for duration, w_duration in enumerate(duration_weights):
            fut = future_total(level, growth, duration)
            if spike_cap is not None and fut > spike_cap:
                fut = spike_cap
            if young_plateau:
                fut *= 0.691843
            z = math.log(max(fut, 1.0) / need) / 0.229298
            inner += w_duration * sigmoid(z)
        prob += w_scenario * inner

    # Flat, well-observed games keep a small breakout chance even when
    # the trend projection says almost none.
    if nz >= 10 and abs(slope) < 0.02 and abs(t_stat) < 2:
        floor = 0.007882 + 0.000016 * fav_pct + 0.000838 * session
        if floor > prob:
            prob = floor

    return clip(prob, 0.0, 1.0)


def sample_breakouts(rng, odds, count):
    """Draw `count` pool indices without replacement, odds-weighted."""
    indices = list(range(len(odds)))
    remaining_odds = list(odds)
    total = sum(remaining_odds)
    chosen = set()
    for _ in range(min(count, len(indices))):
        if total <= 0:
            break
        r = rng.random() * total
        acc = 0.0
        pos = len(remaining_odds) - 1
        for j, ov in enumerate(remaining_odds):
            acc += ov
            if r < acc:
                pos = j
                break
        total -= remaining_odds[pos]
        chosen.add(indices.pop(pos))
        remaining_odds.pop(pos)
    return chosen


def choose_list_length(ranked_probs, drift, established_count):
    """Pick k in 0..10 maximising expected points under the week posterior."""
    if not ranked_probs:
        return 0
    sigma = 0.006 if established_count >= 20 else 0.02
    raw = [
        math.exp(-((drift - center) ** 2) / (2.0 * sigma * sigma))
        for _, center, _, _ in WEEK_KINDS
    ]
    raw_total = sum(raw)
    posterior = [r / raw_total for r in raw] if raw_total > 0 else [0.25] * 4

    pool = ranked_probs[:80]
    odds = []
    for p in pool:
        cp = clip(p, 0.001, 0.999)
        odds.append(cp / (1.0 - cp))

    rng = random.Random(RNG_SEED)
    expected = [0.0] * 11
    for kind_index, (name, _center, lo, hi) in enumerate(WEEK_KINDS):
        weight = posterior[kind_index] / SIMS_PER_KIND
        for _ in range(SIMS_PER_KIND):
            if name == "nothing":
                expected[0] += weight * 5.0
                continue
            count = rng.randint(lo, hi)
            breakouts = sample_breakouts(rng, odds, count)
            b = len(breakouts)
            numerator = 0.0
            for k in range(11):
                if k > 0 and (k - 1) in breakouts:
                    numerator += DISCOUNT_WEIGHTS[k - 1]
                m = max(k, min(b, 10))
                denom = DISCOUNT_PREFIX[m]
                score = numerator / denom if denom > 0 else 0.0
                points = 2.0 * (
                    (1 if score >= 0.2 else 0)
                    + (1 if score >= 0.4 else 0)
                    + (1 if score >= 0.6 else 0)
                )
                expected[k] += weight * points

    best_k = 0
    best_value = expected[0]
    for k in range(1, 11):
        if expected[k] > best_value:
            best_value = expected[k]
            best_k = k
    return best_k


def rank_snapshot(data):
    games = data.get("games") if isinstance(data, dict) else None
    if not isinstance(games, list):
        games = []
    drift, established_count = platform_drift(games)

    scored = []
    for game in games:
        if not isinstance(game, dict) or "id" not in game:
            continue
        if to_float(game.get("visits")) >= VISIT_CAP:
            continue
        scored.append((game["id"], game_probability(game, drift)))

    try:
        scored.sort(key=lambda item: (-item[1], item[0]))
    except TypeError:
        scored.sort(key=lambda item: (-item[1], str(item[0])))

    unique = []
    seen = set()
    for game_id, prob in scored:
        marker = game_id if isinstance(game_id, (str, int, float)) else str(game_id)
        if marker in seen:
            continue
        seen.add(marker)
        unique.append((game_id, prob))

    k = choose_list_length([p for _, p in unique], drift, established_count)
    return [game_id for game_id, _ in unique[:k]]


def main():
    input_dir = Path(os.environ.get("MAKEFUN_INPUT_DIR", "/input"))
    output_dir = Path(os.environ.get("MAKEFUN_OUTPUT_DIR", "/output"))
    output_dir.mkdir(parents=True, exist_ok=True)
    files = sorted(input_dir.glob("*.in")) if input_dir.is_dir() else []
    for path in files:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            data = {"games": []}
        ranked = rank_snapshot(data)
        payload = json.dumps({"ranked": ranked}, separators=(",", ":")) + "\n"
        (output_dir / (path.stem + ".out")).write_text(payload, encoding="utf-8")


if __name__ == "__main__":
    main()
