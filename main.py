#!/usr/bin/env python3
"""Undervisited Radar: rank games most likely to break out in 30 days.

Two forecasters are blended per week kind (nothing / quiet / normal /
viral): a mechanistic trend x staying-power-duration model, and a
gradient-boosted tree ensemble fitted on the 12 public practice
snapshots. Platform drift gives a posterior over the week kind;
probabilities are recomputed under each kind's drift. List length
maximises expected test points under the log-discount score, computed
exactly by enumerating top-10 hit patterns against a
Poisson-binomial count of the remaining breakouts, conditioned on
each kind's breakout range. Pure standard library, deterministic.
"""

import json
import math
import os
import statistics
from pathlib import Path

VISIT_CAP = 25000
TARGET = 100000

# (name, min breakouts, max breakouts, prior, drift mean, drift sd,
#  slope-q90 mean, slope-q90 sd); fitted on the practice snapshots.
KINDS = (
    ("nothing", 0, 0, 2 / 17, -0.020114, 0.0025, 0.059277, 0.017621),
    ("quiet", 2, 4, 6 / 17, -0.007244, 0.002625, 0.092350, 0.015),
    ("normal", 4, 8, 3 / 17, 0.003925, 0.0025, 0.129500, 0.015),
    ("viral", 11, 18, 6 / 17, 0.029647, 0.0025, 0.169307, 0.015),
)

W = [1.0 / math.log2(i + 2) for i in range(10)]
IDEAL = []
_s = 0.0
for _w in W:
    _s += _w
    IDEAL.append(_s)

SPIKE_DECAY_SUM = sum(0.59 ** t for t in range(1, 31))


def clip(v, lo, hi):
    return lo if v < lo else hi if v > hi else v


def sigmoid(z):
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    e = math.exp(z)
    return e / (1.0 + e)


def logit(p):
    p = clip(p, 1e-6, 1 - 1e-6)
    return math.log(p / (1.0 - p))


def to_float(v, default=0.0):
    try:
        return float(v)
    except (TypeError, ValueError):
        return default


def ols_f(xs, ys):
    """OLS for features: (intercept, slope, slope se, t, resid sd)."""
    n = len(xs)
    if n == 1:
        return ys[0], 0.0, 9.0, 0.0, 0.3
    mx = sum(xs) / n
    my = sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    sl = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx if sxx > 0 else 0.0
    inter = my - sl * mx
    if n > 2 and sxx > 0:
        ssr = sum((y - (inter + sl * x)) ** 2 for x, y in zip(xs, ys))
        rsd = math.sqrt(ssr / max(n - 2, 1))
        se = max(rsd / math.sqrt(sxx), 0.005)
    else:
        rsd, se = 0.3, 0.01
    return inter, sl, se, sl / se, rsd


def ols_m(xs, ys):
    """OLS for the mechanistic model: (intercept, slope, se, t)."""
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
        se = max(math.sqrt(s2 / sxx), 0.01) if s2 > 0 else 0.01
    else:
        se = 0.01
    return intercept, slope, se, slope / se


def nonzero_points(daily):
    pts = []
    for i, v in enumerate(daily):
        fv = to_float(v)
        if fv > 0:
            pts.append((i, fv))
    return pts


def drift_feats(games):
    """Median and q90 log-slope over established games, and their count."""
    slopes = []
    for game in games:
        if not isinstance(game, dict):
            continue
        if to_float(game.get("days_since_release")) < 14:
            continue
        if to_float(game.get("visits")) < 1000:
            continue
        pts = nonzero_points(game.get("daily_visits") or [])
        if len(pts) < 10:
            continue
        _, sl, _, _ = ols_m([i for i, _ in pts], [math.log(v) for _, v in pts])
        slopes.append(sl)
    if not slopes:
        return 0.0, 0.0, 0
    slopes.sort()
    return statistics.median(slopes), slopes[min(len(slopes) - 1, int(0.9 * len(slopes)))], len(slopes)


def future30(level, g, dur):
    if abs(g) < 1e-9:
        return 30.0 * level
    eg = math.exp(clip(g, -0.6, 0.6))
    if g >= 0:
        egd = math.exp(clip(g * dur, -18, 18))
        return level * eg * (egd - 1.0) / (eg - 1.0) + (30 - dur) * level * egd
    return level * eg * (math.exp(clip(g * 30, -18, 18)) - 1.0) / (eg - 1.0)


def game_feats(g, drift):
    """33 features for the tree ensemble, in training order."""
    dv = g.get("daily_visits") or []
    nz = [(i, float(v)) for i, v in enumerate(dv) if to_float(v) > 0]
    n = len(dv)
    visits = to_float(g.get("visits"))
    favp = 100.0 * to_float(g.get("favorites")) / max(visits, 1.0)
    sess = to_float(g.get("avg_session_min"))
    need = max(float(TARGET) - visits, 1.0)
    if nz:
        inter, sl, se, ts, rsd = ols_f([i for i, _ in nz], [math.log(v) for _, v in nz])
        fitted = math.exp(clip(inter + sl * (n - 1), -20, 20))
        med3 = statistics.median([v for _, v in nz[-3:]])
        level = math.exp(0.7 * math.log(max(fitted, 1e-9)) + 0.3 * math.log(max(med3, 1e-9)))
        rec = nz[-7:]
        sl7 = ols_f([i for i, _ in rec], [math.log(v) for _, v in rec])[1] if len(rec) >= 3 else sl
        curv = 0.0
        if len(nz) >= 5:
            xs = [float(i) for i, _ in nz]
            ys = [math.log(v) for _, v in nz]
            mx = sum(xs) / len(xs)
            u = [x - mx for x in xs]
            s2 = sum(t * t for t in u)
            s3 = sum(t ** 3 for t in u)
            s4 = sum(t ** 4 for t in u)
            sy = sum(ys)
            suy = sum(t * y for t, y in zip(u, ys))
            suuy = sum(t * t * y for t, y in zip(u, ys))
            den = s4 - s2 * s2 / len(xs) - (s3 * s3 / s2 if s2 else 0.0)
            if den:
                curv = (suuy - s2 * sy / len(xs) - (s3 * suy / s2 if s2 else 0.0)) / den
        peak = max(v for _, v in nz)
        pidx = [i for i, v in nz if v == peak][0]
        others = [v for i, v in nz if i != pidx]
        iso = peak / statistics.median(others) if others else 1.0
        post = (nz[-1][1] / peak) if pidx < n - 1 else 1.0
        fade = nz[0][1] / max(nz[-1][1], 1.0)
        if len(nz) >= 6:
            recent = math.log((sum(v for _, v in nz[-3:]) / 3.0) / max(sum(v for _, v in nz[-6:-3]) / 3.0, 1e-9))
        else:
            recent = 0.0
        last = float(dv[-1]) if dv else 0.0
    else:
        sl = ts = sl7 = curv = 0.0
        se, rsd, level, iso, post, fade, recent, last, pidx = 9.0, 0.3, 0.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0
    gshr = (sl / (se * se) + drift / 0.0025) / (1.0 / (se * se) + 1.0 / 0.0025) if nz else drift
    launch = 1.0 if len(nz) <= 4 else 0.0
    young = 1.0 if len(nz) <= 7 else 0.0
    flat = 1.0 if (len(nz) >= 10 and abs(sl) < 0.03) else 0.0
    lev = max(level, 1e-9)
    return [
        math.log(lev + 1), math.log(last + 1), sl, min(se, 2.0), clip(ts, -5.0, 15.0),
        sl7, sl7 - sl, clip(curv * 100, -5.0, 5.0), float(len(nz)),
        math.log1p(to_float(g.get("days_since_release"), 1.0)), launch, young,
        favp, sess, math.log(need / (30 * lev)), visits / 100000.0,
        math.log(max(future30(lev, gshr, 30), 1e-9) / need),
        math.log(max(future30(lev, gshr, 10), 1e-9) / need),
        math.log(max(future30(lev, gshr, 5), 1e-9) / need),
        math.log(max(30 * lev, 1e-9) / need),
        math.log(max(iso, 1e-9)), float((n - 1 - pidx) if nz else 0), post,
        rsd, math.log(max(fade, 1e-9)), recent, drift,
        sl * sess / 10.0, launch * sess / 10.0, flat * sess / 10.0, sl * favp / 10.0,
        gshr, math.log(lev / (need / 30.0)),
    ]


def mech_future(level, growth, duration):
    if abs(growth) < 1e-9:
        return 30.0 * level
    eg = math.exp(clip(growth, -30.0, 30.0))
    denom = eg - 1.0
    if denom == 0:
        return 30.0 * level
    if growth >= 0:
        egd = math.exp(clip(growth * duration, -30.0, 30.0))
        return level * eg * (egd - 1.0) / denom + (30 - duration) * level * egd
    return level * eg * (math.exp(clip(growth * 30, -30.0, 30.0)) - 1.0) / denom


def mech_p(game, drift):
    """Mechanistic breakout probability (trend x staying-power duration)."""
    visits = to_float(game.get("visits"))
    favorites = to_float(game.get("favorites"))
    session = to_float(game.get("avg_session_min"))
    daily = game.get("daily_visits") or []
    if not daily:
        return 0.0
    pts = nonzero_points(daily)
    nz = len(pts)
    if nz == 0:
        return 0.0
    xs = [i for i, _ in pts]
    ys = [math.log(v) for _, v in pts]
    values = [v for _, v in pts]
    last_idx = len(daily) - 1
    last_value = to_float(daily[-1])
    if nz == 1:
        slope, se, t_stat, fitted = 0.0, 9.0, 0.0, values[0]
    else:
        intercept, slope, se, t_stat = ols_m(xs, ys)
        fitted = math.exp(clip(intercept + slope * last_idx, -30.0, 30.0))
    g_shrunk = (slope / (se * se) + drift / 0.0025) / (1.0 / (se * se) + 1.0 / 0.0025)
    if nz >= 3:
        med_last3 = statistics.median(values[-3:])
        level = math.exp(0.918033 * math.log(max(fitted, 1e-12)) + 0.081967 * math.log(max(med_last3, 1e-12)))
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
    dmed = math.exp(1.419991 + 0.009670 * fav_pct + 0.022459 * session + 0.147248 * math.log1p(max(t_stat, 0.0)))
    if nz <= 4:
        dmed *= 1.106707
    dmed *= math.exp(1.138560 * drift * 10)
    dmed = clip(dmed, 1.0, 28.0)
    q = sigmoid(-0.408047 + 0.111368 * clip(t_stat, -5.0, 20.0) + 4.152965 * max(gc, 0.0)
                + 0.015877 * fav_pct + 0.050735 * session + (0.415462 if nz <= 4 else 0.0))
    mu = math.log(dmed)
    sigma_d = 0.390553
    norm_const = sigma_d * math.sqrt(2.0 * math.pi)
    duration_weights = []
    for d in range(31):
        x = max(float(d), 0.5)
        pdf = math.exp(-((math.log(x) - mu) ** 2) / (2.0 * sigma_d * sigma_d)) / (x * norm_const)
        duration_weights.append(q * pdf + (1.0 - q) * math.exp(-d / 2.0))
    total_w = sum(duration_weights)
    if total_w > 0:
        duration_weights = [w / total_w for w in duration_weights]
    else:
        duration_weights = [1.0 / 31.0] * 31
    spike_cap = None
    peak_idx = max(range(len(daily)), key=lambda i: to_float(daily[i]))
    peak = to_float(daily[peak_idx])
    if peak > 0:
        others = [to_float(v) for i, v in enumerate(daily) if i != peak_idx and to_float(v) > 0]
        isolation = peak / statistics.median(others) if others else 1.0
        post = last_value / peak if peak_idx < last_idx else 1.0
        if isolation >= 4.311849 and (last_idx - peak_idx) <= 5 and post < 0.505001:
            spike_cap = last_value * SPIKE_DECAY_SUM + level * 7.819553
    young_plateau = 5 <= nz <= 7 and fitted > 800 and slope < 0.05
    need = TARGET - visits
    prob = 0.0
    for growth, w_scenario in scenarios:
        inner = 0.0
        for duration, w_duration in enumerate(duration_weights):
            fut = mech_future(level, growth, duration)
            if spike_cap is not None and fut > spike_cap:
                fut = spike_cap
            if young_plateau:
                fut *= 0.691843
            z = math.log(max(fut, 1.0) / need) / 0.229298
            inner += w_duration * sigmoid(z)
        prob += w_scenario * inner
    if nz >= 10 and abs(slope) < 0.02 and abs(t_stat) < 2:
        floor = 0.007882 + 0.000016 * fav_pct + 0.000838 * session
        if floor > prob:
            prob = floor
    return clip(prob, 0.0, 1.0)


# Gradient-boosted trees fitted on the 12 public practice snapshots
# (depth 3, 60 rounds). A node is [feature, threshold, left, right];
# a leaf is its value. Feature order matches game_feats.
GBM_INIT = -3.5022840716414287
GBM_LR = 0.06
TREES=[
[17,-0.93371751,[28,0.44,[26,0.028464328,-0.891117,-0.00140739],[16,-1.4764579,-0.328193,2.17637]],[4,7.4870323,[21,1.0,2.49551,-0.69174],[3,0.01,1.52197,11.9466]]],
[17,-0.93371751,[14,1.7669932,[20,0.37421944,1.49482,-0.76209],[26,0.0057178384,-0.977106,-0.305587]],[30,0.064200619,[18,-0.76861365,-0.392889,1.63047],[23,0.22385941,8.91194,1.14078]]],
[17,-0.93371751,[17,-1.6352591,[26,0.0057178384,-0.947486,-0.33388],[15,0.0228,2.07495,-0.312459]],[16,0.67290403,[26,0.0028125126,-0.70984,1.6006],[12,3.8224956,1.72541,5.84353]]],
[17,-0.93371751,[28,0.44,[26,0.028464328,-0.867227,0.0224604],[31,0.00074744838,-0.556711,1.56171]],[22,0.79887221,-0.446363,[30,0.036346633,-0.0150876,4.2479]]],
[17,-0.93371751,[19,-1.7669932,[26,0.0057178384,-0.964886,-0.265551],[22,0.67739827,-0.740757,1.40326]],[17,-0.10538402,[12,5.7305711,-0.450069,2.11708],3.78668]],
[17,-0.93371751,[28,0.44,[26,0.028464328,-0.850105,0.0318734],[31,0.0091219946,-0.398205,1.60513]],[26,0.0028125126,[25,0.16104869,-0.769909,1.1646],[22,0.85116105,-0.317135,3.28013]]],
[18,-1.9076969,[12,7.3722157,[26,0.028464328,-0.957194,-0.294885],[26,0.0032458589,-0.716548,0.949699]],[22,0.6597585,-0.814649,[26,-0.0072676552,0.00533924,2.25014]]],
[18,-1.9076969,[12,7.3722157,[26,0.028464328,-0.952376,-0.285168],[26,0.0032458589,-0.704928,0.872782]],[22,0.6597585,-0.805536,[18,-0.8170602,0.735443,2.49887]]],
[18,-1.9076969,[12,7.3722157,[23,0.12424931,-0.274009,-0.948136],[26,0.0032458589,-0.693215,0.803846]],[22,0.6597585,-0.796371,[12,4.1284657,0.26483,1.91409]]],
[17,-1.7090822,[12,7.4341144,[26,0.028464328,-0.981025,0.0502126],[26,0.0032458589,-0.688622,0.800577]],[22,0.67131435,-0.799241,[3,0.01,-0.117863,1.66867]]],
[18,-1.9076969,[12,7.3722157,[23,0.12424931,-0.23744,-0.938571],[26,0.0032458589,-0.669347,0.685081]],[26,-0.018831415,-0.815511,[23,0.3,1.40726,-0.734905]]],
[17,-1.7090822,[26,0.0057178384,[12,7.5715605,-0.96536,-0.533943],[18,-3.6759348,-0.841392,0.490811]],[17,-0.51218971,[15,0.024302,1.20947,-0.422064],[27,0.13012387,-0.55077,1.87205]]],
[18,-1.9076969,[12,7.3722157,[23,0.12424931,-0.207022,-0.929278],[26,0.0032458589,-0.647299,0.642462]],[26,-0.018831415,-0.808924,[23,0.3,1.17409,-0.727576]]],
[17,-1.7090822,[26,0.0057178384,[12,7.5715605,-0.958496,-0.509377],[14,3.8146037,0.479893,-0.828346]],[17,-0.51218971,[15,0.024302,1.03655,-0.425122],[27,0.13012387,-0.559437,1.58021]]],
[18,-1.9076969,[12,7.3722157,[26,0.028300769,-0.960113,-0.348946],[20,0.31845373,0.815722,-0.535033]],[26,-0.018831415,-0.801937,[12,4.0302866,0.0121965,1.19204]]],
[0,6.1033316,[26,0.0032458589,[20,1.0141591,-0.962133,-0.39055],[13,14.5,-0.806189,0.661676]],[16,0.66716036,[15,0.033476,0.922679,-0.287841],[15,0.05556,0.667231,1.72916]]],
[17,-1.7090822,[26,0.0057178384,[12,7.5715605,-0.94759,-0.477085],[18,-3.6759348,-0.814709,0.476408]],[22,0.67131435,-0.792628,[3,0.01,-0.308634,1.04055]]],
[0,6.1033316,[26,0.0032458589,[20,1.0141591,-0.954817,-0.37158],[13,14.5,-0.794586,0.607528]],[26,-0.018831415,-0.796105,[17,-0.24471604,0.244418,1.42888]]],
[17,-1.7090822,[12,7.4341144,[26,0.028464328,-0.95649,0.196338],[0,5.1859623,-0.496493,0.800998]],[12,3.2852715,[17,-1.2327022,0.332138,-0.556532],[18,-1.5039656,-0.642725,1.00457]]],
[17,-1.7090822,[26,0.0057178384,[12,7.5715605,-0.935502,-0.444587],[1,4.2193996,-0.8004,0.47329]],[22,0.67131435,-0.791703,[3,0.01,-0.327358,0.871697]]],
[1,5.2149358,[29,1.43,[1,5.0039463,-0.940232,-0.24048],[9,4.5052083,0.92032,-0.728936]],[26,0.0057178384,[0,6.3100269,-0.700748,0.185881],[13,15.26,0.113719,1.58344]]],
[1,5.2149358,[29,1.43,[1,5.0039463,-0.935591,-0.233657],[18,-4.0036959,-0.720074,0.875937]],[22,0.58215759,-0.847085,[13,12.9,-0.118422,0.893942]]],
[0,6.1033316,[26,0.0032458589,[20,1.0141591,-0.939789,-0.318508],[13,14.5,-0.763341,0.564282]],[26,-0.018831415,-0.799107,[17,-0.24471604,0.128303,1.17408]]],
[1,5.2149358,[29,1.43,[1,5.0039463,-0.927858,-0.212228],[9,4.5052083,0.891302,-0.712558]],[22,0.58215759,-0.839034,[12,3.3026222,-0.426819,0.678041]]],
[1,5.2149358,[29,1.43,[1,5.0039463,-0.92287,-0.206138],[19,-3.932539,-0.704194,0.854073]],[26,-0.0036683212,[0,6.5114088,-0.858223,-0.0120504],[13,17.6,0.141402,1.13051]]],
[22,0.62608059,[29,1.613,-0.922495,[15,0.04561,0.321592,-0.366876]],[14,3.6323533,[26,0.0028125126,-0.246898,0.66937],-0.863191]],
[22,0.62608059,[29,1.613,-0.916969,[30,-0.0072141142,0.3153,-0.36273]],[19,-3.6323533,-0.856089,[26,-0.018831415,-0.818857,0.489162]]],
[22,0.62608059,[20,0.32491314,[9,4.060443,-0.398786,0.427587],-0.911486],[1,4.5217886,-0.848714,[3,0.01,-0.412447,0.532191]]],
[22,0.62608059,[29,1.613,-0.905997,[25,-0.054361209,-0.353103,0.335659]],[19,-3.6323533,-0.842178,[13,12.8,-0.196217,0.618456]]],
[26,-0.0036683212,[19,-1.3932784,[3,0.06203052,-0.919043,-0.195666],[26,-0.018831415,-0.704049,0.430793]],[0,6.6718006,[12,7.425176,-0.370001,0.517502],[22,0.8623601,-0.72802,1.04616]]],
[22,0.62608059,[20,0.32491314,[9,4.060443,-0.375938,0.445617],-0.897504],[19,-3.6323533,-0.831514,[3,0.01,-0.420727,0.468693]]],
[12,5.5771492,[27,0.14371715,[23,0.17337273,-0.924187,-0.467256],[1,6.3600925,-0.515624,0.766837]],[26,0.0057178384,[24,-1.1543759,0.762158,-0.506016],[7,0.0059886855,1.24677,0.0908762]]],
[26,-0.0036683212,[14,1.3932784,[3,0.017928987,0.404888,-0.693181],[3,0.06203052,-0.9073,-0.185745]],[9,4.6385753,[2,-0.016651175,-0.63967,0.467862],-0.796488]],
[12,4.6924736,[24,-0.15415068,[18,-0.75213543,-0.534992,0.414466],-0.904326],[26,-0.018831415,-0.801914,[9,4.6605955,0.542073,-0.755658]]],
[22,0.62608059,[29,1.613,-0.884126,[25,-0.054361209,-0.320424,0.392189]],[1,4.5217886,-0.812304,[3,0.01,-0.424949,0.416897]]],
[12,4.6924736,[24,-0.15415068,[18,-0.75213543,-0.520864,0.382951],-0.896716],[26,-0.018831415,-0.791197,[9,4.6605955,0.497864,-0.740497]]],
[22,0.62608059,[20,0.32491314,[9,4.060443,-0.350214,0.505719],-0.875812],[14,3.6323533,[3,0.011063691,-0.296209,0.434688],-0.80072]],
[12,5.5771492,[27,0.14371715,[23,0.17337273,-0.913189,-0.419459],[1,6.3600925,-0.499599,0.663145]],[26,0.0057178384,[24,-1.1543759,0.655572,-0.488154],[7,0.0059886855,1.08129,0.0218766]]],
[26,-0.0036683212,[14,1.3932784,[3,0.017928987,0.37537,-0.668098],[3,0.06203052,-0.887821,-0.157677]],[0,6.6718006,[29,0.622,-0.289355,0.845632],[22,0.8623601,-0.720234,0.82314]]],
[12,4.6924736,[24,-0.15415068,[4,1.2479088,0.966287,-0.333001],-0.883595],[25,-0.097444608,-0.771922,[3,0.010383603,-0.337418,0.539229]]],
[26,-0.018831415,-0.852785,[13,17.0,[19,-1.3935812,-0.503559,0.311422],[3,0.011020923,-0.194125,0.874028]]],
[22,0.62608059,[20,0.32491314,[9,4.060443,-0.332342,0.524067],-0.860103],[14,3.6323533,[3,0.011063691,-0.276228,0.388543],-0.787649]],
[26,0.0057178384,[1,6.1273054,[7,-0.34261164,-0.0846985,-0.900259],[26,-0.018831415,-0.724256,0.143692]],[13,17.03,[17,-0.41876558,-0.524835,0.404229],[23,0.15751483,-0.278773,1.13228]]],
[12,4.6924736,[24,-0.15415068,[4,1.2479088,0.953168,-0.320556],-0.871564],[9,4.6318021,[26,-0.018831415,-0.716299,0.405264],-0.75383]],
[22,0.62608059,[20,0.32491314,[9,4.060443,-0.324012,0.535446],-0.848309],[19,-3.6323533,-0.772259,[29,0.558,0.0646711,1.07248]]],
[26,-0.018831415,-0.829243,[9,4.6539604,[29,0.384,0.0416233,1.04202],-0.78677]],
[26,0.0057178384,[1,6.1273054,[7,-0.34261164,-0.0552567,-0.890423],[23,0.2274179,0.223204,-0.466631]],[18,-0.87609989,[4,1.8906769,0.671209,-0.541801],0.715725]],
[12,4.6924736,[24,-0.15415068,[4,1.2479088,0.901451,-0.308739],-0.861255],[25,-0.097444608,-0.74492,[3,0.010383603,-0.315369,0.457197]]],
[26,-0.018831415,-0.816515,[13,17.0,[19,-1.3935812,-0.470012,0.246158],[3,0.011020923,-0.199927,0.745488]]],
[22,0.62608059,[29,1.613,-0.833837,[30,-0.0072141142,0.458627,-0.270328]],[12,2.636393,[23,0.18967008,-0.864607,-0.0620243],[3,0.010211055,-0.416063,0.351123]]],
[9,4.6327778,[31,-0.011400871,[31,-0.12214398,0.424855,-0.837231],[29,0.66,0.0371388,1.17207]],-0.801906],
[26,-0.018831415,-0.805308,[13,17.0,[14,1.3935812,0.228995,-0.452264],[31,-0.00967877,-0.681921,0.524413]]],
[26,0.0057178384,[1,6.1273054,[7,-0.34261164,-0.0275233,-0.87674],[9,3.1088232,-0.275174,0.397562]],[18,-0.87609989,[4,1.8906769,0.631338,-0.530822],0.647592]],
[9,4.6327778,[3,0.010930778,[7,0.12686802,-0.653539,0.393449],[13,16.8,-0.0746476,0.695377]],-0.789474],
[26,-0.018831415,-0.792412,[12,2.636393,[8,10.0,-0.031556,-0.737194],[14,1.4022406,0.529761,-0.0697826]]],
[22,0.62608059,[20,0.32491314,[9,4.060443,-0.29151,0.580834],-0.817299],[19,-3.6323533,-0.742862,[12,2.6516709,-0.49602,0.244873]]],
[26,0.0057178384,[1,6.1273054,[7,-0.34261164,-0.00644585,-0.864862],[9,3.1088232,-0.279759,0.373697]],[13,17.03,[16,1.1739616,-0.47966,0.361023],[25,0.14382355,1.10424,-0.0374611]]],
[26,-0.018831415,-0.778472,[9,4.6539604,[29,0.384,0.0165694,0.833305],-0.743514]],
[22,0.62608059,[29,1.613,-0.806147,[3,0.013475811,0.490207,-0.247039]],[1,4.5217886,-0.728101,[17,-0.33506222,-0.0608307,0.46631]]],
[26,-0.018831415,-0.767597,[12,2.636393,[8,10.0,-0.0132642,-0.717443],[3,0.010097331,-0.444487,0.28263]]],
]


def gbm_p(x):
    f = GBM_INIT
    for tree in TREES:
        node = tree
        while isinstance(node, list):
            node = node[2] if x[node[0]] <= node[1] else node[3]
        f += GBM_LR * node
    return sigmoid(f)


def kind_posterior(drift, q90, n_est):
    if n_est == 0:
        return [k[3] for k in KINDS]
    lws = []
    for _name, _lo, _hi, pr, md, sd, mq, sq in KINDS:
        lws.append(math.log(pr) - 0.5 * ((drift - md) / sd) ** 2 - math.log(sd)
                   - 0.5 * ((q90 - mq) / sq) ** 2 - math.log(sq))
    mx = max(lws)
    ws = [math.exp(v - mx) for v in lws]
    tot = sum(ws)
    return [v / tot for v in ws]


def choose_k(p_by_kind, post):
    """List length maximising expected hidden-test points, computed exactly."""
    expected = [0.0] * 11
    for ki, (name, lo, hi, _pr, _md, _sd, _mq, _sq) in enumerate(KINDS):
        w = post[ki]
        if w < 0.002:
            continue
        if name == "nothing":
            expected[0] += w * 5.0
            continue
        p = p_by_kind[ki]
        top, rest = p[:10], p[10:]
        dist = [1.0] + [0.0] * 19
        for pi in rest:
            nd = [0.0] * 20
            for c in range(20):
                if dist[c]:
                    nd[c] += dist[c] * (1.0 - pi)
                    nd[min(c + 1, 19)] += dist[c] * pi
            dist = nd
        for conditioned in (True, False):
            z_tot = 0.0
            acc = [0.0] * 11
            for mask in range(1 << len(top)):
                pp = 1.0
                hits = 0
                gains = [0.0] * 11
                for i in range(len(top)):
                    if mask >> i & 1:
                        pp *= top[i]
                        hits += 1
                        for k in range(i + 1, 11):
                            gains[k] += W[i]
                    else:
                        pp *= 1.0 - top[i]
                if pp < 1e-12:
                    continue
                for c in range(19):
                    total = hits + c
                    if conditioned and (total < lo or total > hi):
                        continue
                    wt = pp * dist[c]
                    if wt < 1e-15:
                        continue
                    z_tot += wt
                    dn = min(total, 10)
                    for k in range(1, 11):
                        sc = gains[k] / IDEAL[max(k, dn) - 1]
                        acc[k] += wt * 2.0 * ((sc >= 0.2) + (sc >= 0.4) + (sc >= 0.6))
            if z_tot > 1e-12:
                for k in range(11):
                    expected[k] += w * acc[k] / z_tot
                break
    return max(range(11), key=lambda k: expected[k])


def rank_snapshot(data):
    games = data.get("games") if isinstance(data, dict) else None
    if not isinstance(games, list):
        games = []
    drift, q90, n_est = drift_feats(games)
    post = kind_posterior(drift, q90, n_est)
    elig = [g for g in games if isinstance(g, dict) and "id" in g and to_float(g.get("visits")) < VISIT_CAP]
    if not elig:
        return []
    p_by_kind = []
    active = [ki for ki in range(4) if post[ki] >= 0.002]
    if not active:
        active = [max(range(4), key=lambda ki: post[ki])]
    base = None
    for ki, (_name, _lo, _hi, _pr, center, _sd, _mq, _sq) in enumerate(KINDS):
        if ki not in active:
            p_by_kind.append(base)
            continue
        pk = []
        for g in elig:
            pg = gbm_p(game_feats(g, center))
            pm = mech_p(g, center)
            pk.append(sigmoid(1.15 * (0.5 * logit(pg) + 0.5 * logit(pm))))
        p_by_kind.append(pk)
        if base is None:
            base = pk
    p_by_kind = [pk if pk is not None else base for pk in p_by_kind]
    pmean = [sum(post[ki] * p_by_kind[ki][i] for ki in range(4)) for i in range(len(elig))]
    order = sorted(range(len(elig)), key=lambda i: (-pmean[i], str(elig[i]["id"])))
    ranked = []
    kept = []
    seen = set()
    for i in order:
        gid = str(elig[i]["id"])
        if gid not in seen:
            seen.add(gid)
            ranked.append(gid)
            kept.append(i)
    pk_sorted = [[p_by_kind[ki][i] for i in kept] for ki in range(4)]
    k = choose_k(pk_sorted, post)
    return ranked[:k]


def main():
    input_dir = Path(os.environ.get("MAKEFUN_INPUT_DIR", "/input"))
    output_dir = Path(os.environ.get("MAKEFUN_OUTPUT_DIR", "/output"))
    output_dir.mkdir(parents=True, exist_ok=True)
    files = sorted(input_dir.glob("*.in")) if input_dir.is_dir() else []
    for path in files:
        try:
            data = json.loads(path.read_text(encoding="utf-8-sig"))
        except Exception:
            data = {"games": []}
        try:
            ranked = rank_snapshot(data)
        except Exception:
            ranked = []
        payload = json.dumps({"ranked": ranked}, separators=(",", ":")) + "\n"
        (output_dir / (path.stem + ".out")).write_text(payload, encoding="utf-8")


if __name__ == "__main__":
    main()
