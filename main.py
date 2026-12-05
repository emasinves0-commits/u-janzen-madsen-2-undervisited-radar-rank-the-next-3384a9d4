#!/usr/bin/env python3
"""Undervisited Radar: rank the games most likely to break out.

Reads one snapshot of game records and writes a ranked list of at
most 10 game ids under 25,000 total visits that are likeliest to
pass 100,000 visits within the next 30 days, likeliest first. An
empty list means nothing is expected to break out.

Two forecasters score every eligible game. A mechanistic model fits
a log-linear trend to the daily visits, shrinks its slope toward
the platform drift, and projects 30 days forward over a mixture of
growth durations driven by favorites share and session length. A
gradient-boosted tree ensemble (depth 3, 60 rounds, 33 features)
was fitted on the twelve public practice snapshots. Their
probabilities are blended 50/50 in logit space with temperature
1.15. The platform drift and the 90th percentile of established
games' slopes give a posterior over the four week kinds (nothing,
quiet, normal, viral); both forecasters are re-evaluated at each
kind's drift centre and averaged under that posterior. Finally the
list length is chosen exactly: hit patterns of the top 10 are
enumerated against a Poisson-binomial distribution of the remaining
breakouts, conditioned on each kind's breakout-count range, and
the length maximising expected hidden-test points wins (2 points
per score bar 0.2/0.4/0.6 passed, 5 for an empty list on an empty
week). When no kind's count range is feasible for the snapshot,
the same enumeration runs unconditioned on the blended
probabilities. Pure standard library, no randomness: two runs
write identical bytes.
"""

import json
import math
import os
import statistics
from pathlib import Path

VISIT_CAP = 25000
BREAKOUT_TARGET = 100000

# Discount weights for ranks 1..10: 1 / log2(rank + 1), and prefixes.
DISCOUNT = [1.0 / math.log2(rank + 1) for rank in range(1, 11)]
IDEAL = []
_running = 0.0
for _w in DISCOUNT:
    _running += _w
    IDEAL.append(_running)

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


def logit(p):
    p = clip(p, 1e-6, 1.0 - 1e-6)
    return math.log(p / (1.0 - p))


def exp_clipped(x):
    return math.exp(clip(x, -30.0, 30.0))


def to_float(value, default=0.0):
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def nonzero_points(daily):
    points = []
    for i, v in enumerate(daily):
        fv = to_float(v, 0.0)
        if fv > 0:
            points.append((i, fv))
    return points


# ------------------------------------------------------------------
# Mechanistic forecaster
# ------------------------------------------------------------------

def ols_mech(xs, ys):
    """Least squares returning (intercept, slope, slope SE, t stat).

    A single point carries no slope information, so a deliberately
    large error is reported and the slope is trusted little.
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
        se = 0.01
    t_stat = slope / se if se != 0 else 0.0
    return intercept, slope, se, t_stat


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


_MECH_CACHE = {}


def _mech_prep(game):
    """Drift-independent pieces of the mechanistic model, cached.

    The trend fit, level, spike cap and plateau flag do not depend
    on the drift the model is evaluated at, and the model is
    evaluated once per week kind, so they are computed once.
    """
    daily = game.get("daily_visits") or []
    key = (
        str(game.get("id")),
        to_float(game.get("visits")),
        to_float(game.get("favorites")),
        to_float(game.get("avg_session_min")),
        tuple(to_float(v) for v in daily),
    )
    cached = _MECH_CACHE.get(key)
    if cached is not None:
        return cached
    visits = key[1]
    favorites = key[2]
    session = key[3]
    if not daily:
        _MECH_CACHE[key] = None
        return None
    points = nonzero_points(daily)
    nz = len(points)
    if nz == 0:
        _MECH_CACHE[key] = None
        return None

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
        intercept, slope, se, t_stat = ols_mech(xs, ys)
        fitted = exp_clipped(intercept + slope * last_idx)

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

    # Spike correction: a recent isolated peak that has already
    # fallen back caps the projection at a decayed continuation of
    # the tail plus a level allowance.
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

    # A young game already plateauing at a high level is discounted.
    young_plateau = 5 <= nz <= 7 and fitted > 800 and slope < 0.05

    prep = (
        visits,
        session,
        nz,
        slope,
        se,
        t_stat,
        level,
        favorites / max(visits, 1.0) * 100.0,
        spike_cap,
        young_plateau,
    )
    _MECH_CACHE[key] = prep
    return prep


def mech_probability(game, drift):
    """Breakout probability from the mechanistic model at `drift`."""
    prep = _mech_prep(game)
    if prep is None:
        return 0.0
    visits, session, nz, slope, se, t_stat, level, fav_pct, spike_cap, young_plateau = prep

    # Shrink the fitted slope toward the platform drift; the prior
    # variance 0.0025 controls how hard the shrinkage pulls.
    g_shrunk = (slope / (se * se) + drift / 0.0025) / (1.0 / (se * se) + 1.0 / 0.0025)

    # Young games have little trend evidence, so their growth centre
    # leans on the drift more heavily.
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

    # Median growth duration: staying power (favorites share,
    # session length, trend strength) stretches it; launches and
    # an upward platform drift stretch it a little more.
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

    # Weight of the lognormal (sustained growth) component against
    # the exponential (quick fade) component.
    q = sigmoid(
        -0.408047
        + 0.111368 * clip(t_stat, -5.0, 20.0)
        + 4.152965 * max(gc, 0.0)
        + 0.015877 * fav_pct
        + 0.050735 * session
        + (0.415462 if nz <= 4 else 0.0)
    )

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

    need = BREAKOUT_TARGET - visits
    prob = 0.0
    _exp = math.exp
    _log = math.log
    for growth, w_scenario in scenarios:
        # future_total inlined with per-scenario terms hoisted out
        # of the duration loop; the arithmetic is unchanged.
        if abs(growth) < 1e-9:
            flat_fut = 30.0 * level
            inner = 0.0
            for w_duration in duration_weights:
                fut = flat_fut
                if spike_cap is not None and fut > spike_cap:
                    fut = spike_cap
                if young_plateau:
                    fut *= 0.691843
                inner += w_duration * sigmoid(_log(max(fut, 1.0) / need) / 0.229298)
            prob += w_scenario * inner
            continue
        eg = _exp(clip(growth, -30.0, 30.0))
        denom = eg - 1.0
        if denom == 0:
            futs = [30.0 * level] * 31
        elif growth >= 0:
            futs = []
            for duration in range(31):
                egd = _exp(clip(growth * duration, -30.0, 30.0))
                futs.append(level * eg * (egd - 1.0) / denom + (30 - duration) * level * egd)
        else:
            futs = [level * eg * (_exp(clip(growth * 30, -30.0, 30.0)) - 1.0) / denom] * 31
        inner = 0.0
        for fut, w_duration in zip(futs, duration_weights):
            if spike_cap is not None and fut > spike_cap:
                fut = spike_cap
            if young_plateau:
                fut *= 0.691843
            inner += w_duration * sigmoid(_log(max(fut, 1.0) / need) / 0.229298)
        prob += w_scenario * inner

    # Flat, well-observed games keep a small breakout chance even
    # when the trend projection says almost none: some start rising
    # only after the snapshot, and staying power hints at which.
    if nz >= 10 and abs(slope) < 0.02 and abs(t_stat) < 2:
        floor = 0.007882 + 0.000016 * fav_pct + 0.000838 * session
        if floor > prob:
            prob = floor

    return clip(prob, 0.0, 1.0)


# ------------------------------------------------------------------
# Tree ensemble: 33 features, depth-3 trees fitted on practice data
# ------------------------------------------------------------------

def ols_feat(xs, ys):
    """Least squares returning (intercept, slope, SE, t, resid SD)."""
    n = len(xs)
    if n == 1:
        return ys[0], 0.0, 9.0, 0.0, 0.3
    xbar = sum(xs) / n
    ybar = sum(ys) / n
    sxx = sum((x - xbar) ** 2 for x in xs)
    slope = sum((x - xbar) * (y - ybar) for x, y in zip(xs, ys)) / sxx if sxx > 0 else 0.0
    intercept = ybar - slope * xbar
    if n > 2 and sxx > 0:
        ssr = sum((y - (intercept + slope * x)) ** 2 for x, y in zip(xs, ys))
        rsd = math.sqrt(ssr / max(n - 2, 1))
        se = max(rsd / math.sqrt(sxx), 0.005)
    else:
        rsd = 0.3
        se = 0.01
    return intercept, slope, se, slope / se, rsd


def drift_features(games):
    """Platform drift and slope q90 over established games.

    Established games (released 14+ days ago, 1,000+ visits, 10+
    nonzero days) reveal the week kind: their median log-slope is
    the drift and the 90th percentile tracks how fast the fastest
    established games are growing.
    """
    slopes = []
    for game in games:
        if not isinstance(game, dict):
            continue
        if to_float(game.get("days_since_release")) < 14:
            continue
        if to_float(game.get("visits")) < 1000:
            continue
        points = nonzero_points(game.get("daily_visits") or [])
        if len(points) < 10:
            continue
        _, slope, _, _, _ = ols_feat(
            [i for i, _ in points], [math.log(v) for _, v in points]
        )
        slopes.append(slope)
    if not slopes:
        return 0.0, 0.0
    slopes.sort()
    n = len(slopes)
    return statistics.median(slopes), slopes[min(n - 1, int(0.9 * n))]


def future30(level, growth, duration):
    """30-day projection used by the feature projections."""
    if abs(growth) < 1e-9:
        return 30.0 * level
    eg = math.exp(clip(growth, -0.6, 0.6))
    if growth >= 0:
        egd = math.exp(clip(growth * duration, -18, 18))
        return level * eg * (egd - 1.0) / (eg - 1.0) + (30 - duration) * level * egd
    return level * eg * (math.exp(clip(growth * 30, -18, 18)) - 1.0) / (eg - 1.0)


def _feature_base(game):
    """Drift-independent feature pieces, computed once per game.

    Returns the 33-feature template (drift-dependent entries left
    as placeholders) plus the values needed to fill them in.
    """
    daily = game.get("daily_visits") or []
    points = nonzero_points(daily)
    n = len(daily)
    visits = to_float(game.get("visits"))
    favorites = to_float(game.get("favorites"))
    session = to_float(game.get("avg_session_min"))
    need = max(float(BREAKOUT_TARGET) - visits, 1.0)

    if points:
        xs = [i for i, _ in points]
        ys = [math.log(v) for _, v in points]
        values = [v for _, v in points]
        intercept, slope, se, t_stat, rsd = ols_feat(xs, ys)
        fitted = math.exp(clip(intercept + slope * (n - 1), -20, 20))
        med3 = statistics.median(values[-3:])
        level = math.exp(0.7 * math.log(max(fitted, 1e-9)) + 0.3 * math.log(max(med3, 1e-9)))
        recent = points[-7:]
        if len(recent) >= 3:
            slope7 = ols_feat([i for i, _ in recent], [math.log(v) for _, v in recent])[1]
        else:
            slope7 = slope
        curv = 0.0
        if len(points) >= 5:
            fx = [float(i) for i in xs]
            mx = sum(fx) / len(fx)
            u = [x - mx for x in fx]
            s2 = sum(t * t for t in u)
            s3 = sum(t ** 3 for t in u)
            s4 = sum(t ** 4 for t in u)
            sy = sum(ys)
            suy = sum(t * y for t, y in zip(u, ys))
            suuy = sum(t * t * y for t, y in zip(u, ys))
            den = s4 - s2 * s2 / len(fx) - (s3 * s3 / s2 if s2 else 0)
            if den:
                curv = (suuy - s2 * sy / len(fx) - (s3 * suy / s2 if s2 else 0)) / den
        peak = max(values)
        peak_idx = xs[values.index(peak)]
        others = [v for i, v in points if i != peak_idx]
        isolation = peak / statistics.median(others) if others else 1.0
        post = values[-1] / peak if peak_idx < n - 1 else 1.0
        fade = values[0] / max(values[-1], 1.0)
        if len(points) >= 6:
            recent_ratio = math.log(
                (sum(values[-3:]) / 3) / max(sum(values[-6:-3]) / 3, 1e-9)
            )
        else:
            recent_ratio = 0.0
        last = to_float(daily[-1]) if daily else 0.0
    else:
        slope = t_stat = slope7 = curv = 0.0
        se = 9.0
        rsd = 0.3
        level = 0.0
        isolation = 1.0
        post = 1.0
        fade = 1.0
        recent_ratio = 0.0
        last = 0.0
        peak_idx = 0

    fav_pct = 100.0 * favorites / max(visits, 1.0)
    launch = 1.0 if len(points) <= 4 else 0.0
    young = 1.0 if len(points) <= 7 else 0.0
    flat = 1.0 if (len(points) >= 10 and abs(slope) < 0.03) else 0.0
    lev = max(level, 1e-9)

    template = [
        math.log(lev + 1),                                        # log_level
        math.log(last + 1),                                       # log_last
        slope,                                                    # slope
        min(se, 2.0),                                             # se
        clip(t_stat, -5, 15),                                     # tstat
        slope7,                                                   # slope7
        slope7 - slope,                                           # accel
        clip(curv * 100, -5, 5),                                  # curv
        float(len(points)),                                       # nz
        math.log1p(to_float(game.get("days_since_release"), 1.0)),  # age_log
        launch,                                                   # launch
        young,                                                    # young
        fav_pct,                                                  # fav_pct
        session,                                                  # sess
        math.log(need / (30 * lev)),                              # need_ratio
        visits / 100000.0,                                        # visits_frac
        0.0,                                                      # proj30 (drift)
        0.0,                                                      # proj10 (drift)
        0.0,                                                      # proj5 (drift)
        math.log(max(30 * lev, 1e-9) / need),                     # proj_flat
        math.log(max(isolation, 1e-9)),                           # spike_iso
        float((n - 1 - peak_idx) if points else 0),               # spike_age
        post,                                                     # spike_post
        rsd,                                                      # vol
        math.log(max(fade, 1e-9)),                                # fade
        recent_ratio,                                             # recent_ratio
        0.0,                                                      # drift
        slope * session / 10.0,                                   # slope_x_sess
        launch * session / 10.0,                                  # launch_x_sess
        flat * session / 10.0,                                    # flat_x_sess
        slope * fav_pct / 10.0,                                   # slope_x_fav
        0.0,                                                      # g_shrunk (drift)
        math.log(lev / (need / 30.0)),                            # level_over_need_day
    ]
    return template, lev, need, slope, se, bool(points)


_FEATURE_CACHE = {}


def game_features(game, drift):
    """The 33 features the trees were trained on, in fixed order."""
    daily = game.get("daily_visits") or []
    key = (
        str(game.get("id")),
        to_float(game.get("visits")),
        to_float(game.get("favorites")),
        to_float(game.get("avg_session_min")),
        to_float(game.get("days_since_release"), 1.0),
        tuple(to_float(v) for v in daily),
    )
    base = _FEATURE_CACHE.get(key)
    if base is None:
        base = _feature_base(game)
        _FEATURE_CACHE[key] = base
    template, lev, need, slope, se, has_points = base
    if has_points:
        g_shrunk = (slope / (se * se) + drift / 0.0025) / (1.0 / (se * se) + 1.0 / 0.0025)
    else:
        g_shrunk = drift
    features = list(template)
    features[16] = math.log(max(future30(lev, g_shrunk, 30), 1e-9) / need)
    features[17] = math.log(max(future30(lev, g_shrunk, 10), 1e-9) / need)
    features[18] = math.log(max(future30(lev, g_shrunk, 5), 1e-9) / need)
    features[26] = drift
    features[31] = g_shrunk
    return features


GBM_INIT = -3.5022840716414287
GBM_LR = 0.06

# Depth-3 trees fitted on the twelve practice snapshots. A node is
# [feature, threshold, left, right]; a leaf is its value.
TREES=[
[17,-0.9337175128080942,[28,0.44000000000000006,[26,0.028464328109617847,-0.891117,-0.00140739],[16,-1.4764578535983126,-0.328193,2.17637]],[4,7.487032306037969,[21,1.0,2.49551,-0.69174],[3,0.01,1.52197,11.9466]]],
[17,-0.9337175128080942,[14,1.766993171074244,[20,0.37421944463727996,1.49482,-0.76209],[26,0.005717838440459634,-0.977106,-0.305587]],[30,0.06420061931364218,[18,-0.7686136513913949,-0.392889,1.63047],[23,0.22385941108429058,8.91194,1.14078]]],
[17,-0.9337175128080942,[17,-1.6352591321192387,[26,0.005717838440459634,-0.947486,-0.33388],[15,0.022800000000000004,2.07495,-0.312459]],[16,0.6729040303612314,[26,0.0028125126056827406,-0.70984,1.6006],[12,3.822495606326889,1.72541,5.84353]]],
[17,-0.9337175128080942,[28,0.44000000000000006,[26,0.028464328109617847,-0.867227,0.0224604],[31,0.0007474483827234757,-0.556711,1.56171]],[22,0.798872211047681,-0.446363,[30,0.03634663268416973,-0.0150876,4.2479]]],
[17,-0.9337175128080942,[19,-1.7669931710742437,[26,0.005717838440459634,-0.964886,-0.265551],[22,0.6773982746161601,-0.740757,1.40326]],[17,-0.10538402268964232,[12,5.730571073013741,-0.450069,2.11708],3.78668]],
[17,-0.9337175128080942,[28,0.44000000000000006,[26,0.028464328109617847,-0.850105,0.0318734],[31,0.009121994605256816,-0.398205,1.60513]],[26,0.0028125126056827406,[25,0.16104869053343915,-0.769909,1.1646],[22,0.8511610486891386,-0.317135,3.28013]]],
[18,-1.9076968768399616,[12,7.372215732871471,[26,0.028464328109617847,-0.957194,-0.294885],[26,0.003245858917971251,-0.716548,0.949699]],[22,0.6597584959964578,-0.814649,[26,-0.007267655188249313,0.00533924,2.25014]]],
[18,-1.9076968768399616,[12,7.372215732871471,[26,0.028464328109617847,-0.952376,-0.285168],[26,0.003245858917971251,-0.704928,0.872782]],[22,0.6597584959964578,-0.805536,[18,-0.8170602019361555,0.735443,2.49887]]],
[18,-1.9076968768399616,[12,7.372215732871471,[23,0.12424930663987908,-0.274009,-0.948136],[26,0.003245858917971251,-0.693215,0.803846]],[22,0.6597584959964578,-0.796371,[12,4.128465707734001,0.26483,1.91409]]],
[17,-1.7090822242844055,[12,7.434114432276416,[26,0.028464328109617847,-0.981025,0.0502126],[26,0.003245858917971251,-0.688622,0.800577]],[22,0.6713143450910392,-0.799241,[3,0.01,-0.117863,1.66867]]],
[18,-1.9076968768399616,[12,7.372215732871471,[23,0.12424930663987908,-0.23744,-0.938571],[26,0.003245858917971251,-0.669347,0.685081]],[26,-0.0188314146958448,-0.815511,[23,0.3,1.40726,-0.734905]]],
[17,-1.7090822242844055,[26,0.005717838440459634,[12,7.571560480147737,-0.96536,-0.533943],[18,-3.6759348001864707,-0.841392,0.490811]],[17,-0.5121897091411501,[15,0.024301999999999994,1.20947,-0.422064],[27,0.13012386744515528,-0.55077,1.87205]]],
[18,-1.9076968768399616,[12,7.372215732871471,[23,0.12424930663987908,-0.207022,-0.929278],[26,0.003245858917971251,-0.647299,0.642462]],[26,-0.0188314146958448,-0.808924,[23,0.3,1.17409,-0.727576]]],
[17,-1.7090822242844055,[26,0.005717838440459634,[12,7.571560480147737,-0.958496,-0.509377],[14,3.8146036733216393,0.479893,-0.828346]],[17,-0.5121897091411501,[15,0.024301999999999994,1.03655,-0.425122],[27,0.13012386744515528,-0.559437,1.58021]]],
[18,-1.9076968768399616,[12,7.372215732871471,[26,0.028300768558876283,-0.960113,-0.348946],[20,0.3184537311185346,0.815722,-0.535033]],[26,-0.0188314146958448,-0.801937,[12,4.030286581692512,0.0121965,1.19204]]],
[0,6.103331570811757,[26,0.003245858917971251,[20,1.0141591426001242,-0.962133,-0.39055],[13,14.5,-0.806189,0.661676]],[16,0.6671603645515151,[15,0.033476,0.922679,-0.287841],[15,0.05556,0.667231,1.72916]]],
[17,-1.7090822242844055,[26,0.005717838440459634,[12,7.571560480147737,-0.94759,-0.477085],[18,-3.6759348001864707,-0.814709,0.476408]],[22,0.6713143450910392,-0.792628,[3,0.01,-0.308634,1.04055]]],
[0,6.103331570811757,[26,0.003245858917971251,[20,1.0141591426001242,-0.954817,-0.37158],[13,14.5,-0.794586,0.607528]],[26,-0.0188314146958448,-0.796105,[17,-0.24471604109467843,0.244418,1.42888]]],
[17,-1.7090822242844055,[12,7.434114432276416,[26,0.028464328109617847,-0.95649,0.196338],[0,5.185962286487214,-0.496493,0.800998]],[12,3.285271472852715,[17,-1.2327022436660282,0.332138,-0.556532],[18,-1.5039655579151427,-0.642725,1.00457]]],
[17,-1.7090822242844055,[26,0.005717838440459634,[12,7.571560480147737,-0.935502,-0.444587],[1,4.219399561994113,-0.8004,0.47329]],[22,0.6713143450910392,-0.791703,[3,0.01,-0.327358,0.871697]]],
[1,5.214935757608986,[29,1.4300000000000002,[1,5.003946305945459,-0.940232,-0.24048],[9,4.505208285490515,0.92032,-0.728936]],[26,0.005717838440459634,[0,6.31002686388742,-0.700748,0.185881],[13,15.26,0.113719,1.58344]]],
[1,5.214935757608986,[29,1.4300000000000002,[1,5.003946305945459,-0.935591,-0.233657],[18,-4.0036958858597185,-0.720074,0.875937]],[22,0.5821575937062967,-0.847085,[13,12.9,-0.118422,0.893942]]],
[0,6.103331570811757,[26,0.003245858917971251,[20,1.0141591426001242,-0.939789,-0.318508],[13,14.5,-0.763341,0.564282]],[26,-0.0188314146958448,-0.799107,[17,-0.24471604109467843,0.128303,1.17408]]],
[1,5.214935757608986,[29,1.4300000000000002,[1,5.003946305945459,-0.927858,-0.212228],[9,4.505208285490515,0.891302,-0.712558]],[22,0.5821575937062967,-0.839034,[12,3.3026221774906075,-0.426819,0.678041]]],
[1,5.214935757608986,[29,1.4300000000000002,[1,5.003946305945459,-0.92287,-0.206138],[19,-3.932538990281421,-0.704194,0.854073]],[26,-0.0036683211582018275,[0,6.511408753281206,-0.858223,-0.0120504],[13,17.6,0.141402,1.13051]]],
[22,0.6260805860805861,[29,1.6130000000000007,-0.922495,[15,0.04561,0.321592,-0.366876]],[14,3.6323532853533216,[26,0.0028125126056827406,-0.246898,0.66937],-0.863191]],
[22,0.6260805860805861,[29,1.6130000000000007,-0.916969,[30,-0.0072141141695445336,0.3153,-0.36273]],[19,-3.6323532853533216,-0.856089,[26,-0.0188314146958448,-0.818857,0.489162]]],
[22,0.6260805860805861,[20,0.32491314455774933,[9,4.060443010546419,-0.398786,0.427587],-0.911486],[1,4.5217885770490405,-0.848714,[3,0.01,-0.412447,0.532191]]],
[22,0.6260805860805861,[29,1.6130000000000007,-0.905997,[25,-0.05436120921888738,-0.353103,0.335659]],[19,-3.6323532853533216,-0.842178,[13,12.8,-0.196217,0.618456]]],
[26,-0.0036683211582018275,[19,-1.39327839359151,[3,0.062030520329948935,-0.919043,-0.195666],[26,-0.0188314146958448,-0.704049,0.430793]],[0,6.671800578901324,[12,7.425175980321122,-0.370001,0.517502],[22,0.8623601005449568,-0.72802,1.04616]]],
[22,0.6260805860805861,[20,0.32491314455774933,[9,4.060443010546419,-0.375938,0.445617],-0.897504],[19,-3.6323532853533216,-0.831514,[3,0.01,-0.420727,0.468693]]],
[12,5.577149218572879,[27,0.1437171483377749,[23,0.17337273239618414,-0.924187,-0.467256],[1,6.360092451342563,-0.515624,0.766837]],[26,0.005717838440459634,[24,-1.1543758631865637,0.762158,-0.506016],[7,0.005988685499413028,1.24677,0.0908762]]],
[26,-0.0036683211582018275,[14,1.3932783935915098,[3,0.01792898684699189,0.404888,-0.693181],[3,0.062030520329948935,-0.9073,-0.185745]],[9,4.638575260615212,[2,-0.016651174760293583,-0.63967,0.467862],-0.796488]],
[12,4.692473559913749,[24,-0.15415067982725836,[18,-0.7521354278833206,-0.534992,0.414466],-0.904326],[26,-0.0188314146958448,-0.801914,[9,4.660595470925703,0.542073,-0.755658]]],
[22,0.6260805860805861,[29,1.6130000000000007,-0.884126,[25,-0.05436120921888738,-0.320424,0.392189]],[1,4.5217885770490405,-0.812304,[3,0.01,-0.424949,0.416897]]],
[12,4.692473559913749,[24,-0.15415067982725836,[18,-0.7521354278833206,-0.520864,0.382951],-0.896716],[26,-0.0188314146958448,-0.791197,[9,4.660595470925703,0.497864,-0.740497]]],
[22,0.6260805860805861,[20,0.32491314455774933,[9,4.060443010546419,-0.350214,0.505719],-0.875812],[14,3.6323532853533216,[3,0.011063690622979934,-0.296209,0.434688],-0.80072]],
[12,5.577149218572879,[27,0.1437171483377749,[23,0.17337273239618414,-0.913189,-0.419459],[1,6.360092451342563,-0.499599,0.663145]],[26,0.005717838440459634,[24,-1.1543758631865637,0.655572,-0.488154],[7,0.005988685499413028,1.08129,0.0218766]]],
[26,-0.0036683211582018275,[14,1.3932783935915098,[3,0.01792898684699189,0.37537,-0.668098],[3,0.062030520329948935,-0.887821,-0.157677]],[0,6.671800578901324,[29,0.6219999999999982,-0.289355,0.845632],[22,0.8623601005449568,-0.720234,0.82314]]],
[12,4.692473559913749,[24,-0.15415067982725836,[4,1.2479087511916716,0.966287,-0.333001],-0.883595],[25,-0.0974446084909341,-0.771922,[3,0.010383602505017409,-0.337418,0.539229]]],
[26,-0.0188314146958448,-0.852785,[13,17.0,[19,-1.393581173942214,-0.503559,0.311422],[3,0.011020922802130245,-0.194125,0.874028]]],
[22,0.6260805860805861,[20,0.32491314455774933,[9,4.060443010546419,-0.332342,0.524067],-0.860103],[14,3.6323532853533216,[3,0.011063690622979934,-0.276228,0.388543],-0.787649]],
[26,0.005717838440459634,[1,6.127305389303458,[7,-0.34261163655126414,-0.0846985,-0.900259],[26,-0.0188314146958448,-0.724256,0.143692]],[13,17.029999999999998,[17,-0.4187655817666046,-0.524835,0.404229],[23,0.15751482828816982,-0.278773,1.13228]]],
[12,4.692473559913749,[24,-0.15415067982725836,[4,1.2479087511916716,0.953168,-0.320556],-0.871564],[9,4.6318021357460255,[26,-0.0188314146958448,-0.716299,0.405264],-0.75383]],
[22,0.6260805860805861,[20,0.32491314455774933,[9,4.060443010546419,-0.324012,0.535446],-0.848309],[19,-3.6323532853533216,-0.772259,[29,0.5580000000000006,0.0646711,1.07248]]],
[26,-0.0188314146958448,-0.829243,[9,4.653960350157523,[29,0.3840000000000009,0.0416233,1.04202],-0.78677]],
[26,0.005717838440459634,[1,6.127305389303458,[7,-0.34261163655126414,-0.0552567,-0.890423],[23,0.22741789830457618,0.223204,-0.466631]],[18,-0.8760998931954689,[4,1.8906769163382742,0.671209,-0.541801],0.715725]],
[12,4.692473559913749,[24,-0.15415067982725836,[4,1.2479087511916716,0.901451,-0.308739],-0.861255],[25,-0.0974446084909341,-0.74492,[3,0.010383602505017409,-0.315369,0.457197]]],
[26,-0.0188314146958448,-0.816515,[13,17.0,[19,-1.393581173942214,-0.470012,0.246158],[3,0.011020922802130245,-0.199927,0.745488]]],
[22,0.6260805860805861,[29,1.6130000000000007,-0.833837,[30,-0.0072141141695445336,0.458627,-0.270328]],[12,2.6363930120080052,[23,0.18967007544901351,-0.864607,-0.0620243],[3,0.010211055488952157,-0.416063,0.351123]]],
[9,4.632777753240562,[31,-0.0114008714796182,[31,-0.12214398070502838,0.424855,-0.837231],[29,0.6599999999999999,0.0371388,1.17207]],-0.801906],
[26,-0.0188314146958448,-0.805308,[13,17.0,[14,1.3935811739422133,0.228995,-0.452264],[31,-0.009678770021835112,-0.681921,0.524413]]],
[26,0.005717838440459634,[1,6.127305389303458,[7,-0.34261163655126414,-0.0275233,-0.87674],[9,3.1088231583866497,-0.275174,0.397562]],[18,-0.8760998931954689,[4,1.8906769163382742,0.631338,-0.530822],0.647592]],
[9,4.632777753240562,[3,0.010930777799941584,[7,0.12686801957735896,-0.653539,0.393449],[13,16.8,-0.0746476,0.695377]],-0.789474],
[26,-0.0188314146958448,-0.792412,[12,2.6363930120080052,[8,10.0,-0.031556,-0.737194],[14,1.4022405588627642,0.529761,-0.0697826]]],
[22,0.6260805860805861,[20,0.32491314455774933,[9,4.060443010546419,-0.29151,0.580834],-0.817299],[19,-3.6323532853533216,-0.742862,[12,2.651670902401093,-0.49602,0.244873]]],
[26,0.005717838440459634,[1,6.127305389303458,[7,-0.34261163655126414,-0.00644585,-0.864862],[9,3.1088231583866497,-0.279759,0.373697]],[13,17.029999999999998,[16,1.173961633365467,-0.47966,0.361023],[25,0.1438235464389825,1.10424,-0.0374611]]],
[26,-0.0188314146958448,-0.778472,[9,4.653960350157523,[29,0.3840000000000009,0.0165694,0.833305],-0.743514]],
[22,0.6260805860805861,[29,1.6130000000000007,-0.806147,[3,0.013475810559367547,0.490207,-0.247039]],[1,4.5217885770490405,-0.728101,[17,-0.33506221763794264,-0.0608307,0.46631]]],
[26,-0.0188314146958448,-0.767597,[12,2.6363930120080052,[8,10.0,-0.0132642,-0.717443],[3,0.01009733083494843,-0.444487,0.28263]]],
]


def _tree_value(node, features):
    while isinstance(node, list):
        node = node[2] if features[node[0]] <= node[1] else node[3]
    return node


def gbm_probability(features):
    score = GBM_INIT + GBM_LR * sum(_tree_value(tree, features) for tree in TREES)
    return sigmoid(clip(score, -30.0, 30.0))


# ------------------------------------------------------------------
# Week kinds, blend, and exact list-length choice
# ------------------------------------------------------------------

# (name, min breakouts, max breakouts, prior share of hidden tests)
KINDS = (
    ("nothing", 0, 0, 2 / 17),
    ("quiet", 2, 4, 6 / 17),
    ("normal", 4, 8, 3 / 17),
    ("viral", 11, 18, 6 / 17),
)

# Drift centre each kind's forecasters are re-evaluated at.
KIND_CENTERS = {
    "nothing": -0.0201,
    "quiet": -0.0073,
    "normal": 0.0039,
    "viral": 0.0297,
}

# Gaussian fit of (drift, slope q90) per kind on practice weeks:
# (drift mean, drift sd, q90 mean, q90 sd).
KIND_PARAMS = {
    "nothing": (-0.02011441933444506, 0.0025, 0.05927682030172527, 0.01762079791495343),
    "quiet": (-0.007243885071040654, 0.002624918685734132, 0.09235020998575992, 0.015),
    "normal": (0.003925403321371208, 0.0025, 0.1295000783357615, 0.015),
    "viral": (0.02964655239796064, 0.0025, 0.16930671303887398, 0.015),
}

BLEND_TEMPERATURE = 1.15


def kind_posterior(drift, q90):
    """Posterior over week kinds from drift and slope q90."""
    log_weights = []
    for name, _lo, _hi, prior in KINDS:
        md, sd, mq, sq = KIND_PARAMS[name]
        lw = (
            math.log(prior)
            - 0.5 * ((drift - md) / sd) ** 2
            - math.log(sd)
            - 0.5 * ((q90 - mq) / sq) ** 2
            - math.log(sq)
        )
        log_weights.append(lw)
    top = max(log_weights)
    weights = [math.exp(x - top) for x in log_weights]
    total = sum(weights)
    return [w / total for w in weights]


def blended_probability(game, center):
    """50/50 logit blend of the trees and the mechanistic model."""
    p_tree = gbm_probability(game_features(game, center))
    p_mech = mech_probability(game, center)
    return sigmoid(BLEND_TEMPERATURE * (0.5 * logit(p_tree) + 0.5 * logit(p_mech)))


def _rest_distribution(rest):
    """Poisson-binomial counts 0..18 plus a >=19 overflow bucket."""
    dist = [1.0] + [0.0] * 19
    for pi in rest:
        nd = [0.0] * 20
        for c in range(20):
            if dist[c] == 0:
                continue
            nd[c] += dist[c] * (1.0 - pi)
            nd[min(c + 1, 19)] += dist[c] * pi
        dist = nd
    return dist


def _mask_gains(top):
    """Yield (probability, hits, gains) per top-10 hit pattern.

    gains[k] is the discounted gain of listing the first k games
    under this pattern.
    """
    for mask in range(1 << len(top)):
        pp = 1.0
        hits = 0
        gains = [0.0] * 11
        for i in range(len(top)):
            if mask >> i & 1:
                pp *= top[i]
                hits += 1
                for k in range(i + 1, 11):
                    gains[k] += DISCOUNT[i]
            else:
                pp *= 1.0 - top[i]
        yield pp, hits, gains


def _bar_points(score):
    return 2.0 * ((score >= 0.2) + (score >= 0.4) + (score >= 0.6))


def choose_list_length(probs_by_kind, posterior, mean_probs):
    """Exact expected-points maximiser over list lengths 0..10.

    probs_by_kind[k] holds blended probabilities aligned with the
    ranked order, re-evaluated at kind k's drift centre. For each
    kind with real posterior weight, top-10 hit patterns are
    enumerated against the Poisson-binomial distribution of the
    remaining games, keeping only weeks whose breakout total falls
    in the kind's range. If no breakout kind's range is feasible
    (a snapshot with fewer eligible games than every range needs),
    the enumeration falls back to the unconditioned distribution
    of the posterior-mean probabilities.
    """
    expected = [0.0] * 11
    any_feasible = False
    for ki, (name, lo, hi, _prior) in enumerate(KINDS):
        weight = posterior[ki]
        if weight < 1e-4:
            continue
        if name == "nothing":
            expected[0] += weight * 5.0
            continue
        probs = probs_by_kind[ki]
        top = probs[:10]
        dist = _rest_distribution(probs[10:])
        z_total = 0.0
        acc = [0.0] * 11
        for pp, hits, gains in _mask_gains(top):
            if pp < 1e-12:
                continue
            for c in range(19):
                total = hits + c
                if total < lo or total > hi:
                    continue
                wt = pp * dist[c]
                if wt < 1e-15:
                    continue
                z_total += wt
                denom_n = min(total, 10)
                for k in range(1, 11):
                    score = gains[k] / IDEAL[max(k, denom_n) - 1]
                    acc[k] += wt * _bar_points(score)
        if z_total > 0:
            any_feasible = True
            for k in range(11):
                expected[k] += weight * acc[k] / z_total

    if not any_feasible:
        # Unconditioned fallback: score every length against the
        # raw breakout distribution of the blended probabilities.
        top = mean_probs[:10]
        dist = _rest_distribution(mean_probs[10:])
        expected = [0.0] * 11
        for pp, hits, gains in _mask_gains(top):
            if pp < 1e-12:
                continue
            for c in range(20):
                wt = pp * dist[c]
                if wt < 1e-15:
                    continue
                total = hits + c
                if total == 0:
                    expected[0] += wt * 5.0
                    continue
                denom_n = min(total, 10)
                for k in range(1, 11):
                    score = gains[k] / IDEAL[max(k, denom_n) - 1]
                    expected[k] += wt * _bar_points(score)

    best = 0
    for k in range(1, 11):
        if expected[k] > expected[best]:
            best = k
    return best


def rank_snapshot(data):
    games = data.get("games") if isinstance(data, dict) else None
    if not isinstance(games, list):
        games = []

    eligible = []
    seen = set()
    for game in games:
        if not isinstance(game, dict) or "id" not in game:
            continue
        if to_float(game.get("visits")) >= VISIT_CAP:
            continue
        marker = game["id"] if isinstance(game["id"], (str, int, float)) else str(game["id"])
        if marker in seen:
            continue
        seen.add(marker)
        eligible.append(game)
    if not eligible:
        return []

    drift, q90 = drift_features(games)
    posterior = kind_posterior(drift, q90)

    # Blended probability per kind, re-evaluated at each centre,
    # then averaged under the posterior for the ranking itself.
    probs_by_kind = []
    for name, _lo, _hi, _prior in KINDS:
        center = KIND_CENTERS[name]
        probs_by_kind.append([blended_probability(game, center) for game in eligible])
    mean_probs = [
        sum(posterior[ki] * probs_by_kind[ki][i] for ki in range(len(KINDS)))
        for i in range(len(eligible))
    ]

    order = sorted(
        range(len(eligible)),
        key=lambda i: (-mean_probs[i], str(eligible[i]["id"])),
    )
    ranked_ids = [eligible[i]["id"] for i in order]
    ranked_by_kind = [[probs_by_kind[ki][i] for i in order] for ki in range(len(KINDS))]
    ranked_mean = [mean_probs[i] for i in order]

    k = choose_list_length(ranked_by_kind, posterior, ranked_mean)
    return ranked_ids[:k]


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
