#!/usr/bin/env python3
"""Undervisited Radar forecaster: rank games likely to break out.

Reads one snapshot of game records and writes a ranked list of at
most 10 eligible games (under 25,000 visits) judged likeliest to
pass 100,000 visits within the next 30 days.

Two forecasters are blended 50/50 in logit space (temperature
1.15): a mechanistic model (log-linear trend shrunk toward the
platform drift, integrated over a lognormal/exponential growth
duration mixture, with a faded-spike cap and a flat-game floor)
and a gradient-boosted tree ensemble (depth 3, 60 rounds, 33
features) trained on the twelve public practice snapshots. Both
are re-evaluated at each week kind's drift centre (nothing /
quiet / normal / viral) and averaged under a kind posterior
built from platform drift and slope q90. The list length is
chosen exactly by enumerating top-10 hit patterns against a
Poisson-binomial count of the remaining breakouts, conditioned
on each kind's count range, maximising expected test points;
when that conditioning has no signal, an unconditioned version
of the same enumeration decides. Pure standard library, no
randomness: repeated runs write identical bytes.
"""

import json
import math
import os
import statistics
from pathlib import Path

VISIT_CAP = 25000
BREAKOUT_TARGET = 100000

# Discount weights for ranks 1..10: 1 / log2(rank + 1), and their
# prefix sums IDEAL[m] = sum of the first m weights.
WEIGHTS = [1.0 / math.log2(rank + 1) for rank in range(1, 11)]
IDEAL = []
_running = 0.0
for _w in WEIGHTS:
    _running += _w
    IDEAL.append(_running)

# Week kinds: name, breakout-count range, prior, drift centre,
# and Gaussian parameters (drift mean/sd, slope-q90 mean/sd).
KINDS = (
    ("nothing", 0, 0, 2.0 / 17.0, -0.0201,
     -0.02011441933444506, 0.0025, 0.05927682030172527, 0.01762079791495343),
    ("quiet", 2, 4, 6.0 / 17.0, -0.0073,
     -0.007243885071040654, 0.002624918685734132, 0.09235020998575992, 0.015),
    ("normal", 4, 8, 3.0 / 17.0, 0.0039,
     0.003925403321371208, 0.0025, 0.1295000783357615, 0.015),
    ("viral", 11, 18, 6.0 / 17.0, 0.0297,
     0.02964655239796064, 0.0025, 0.16930671303887398, 0.015),
)

# Gradient-boosted ensemble: intercept, learning rate, trees.
# A tree is a leaf value (a float) or [feature, threshold, left,
# right]; a game goes left when feature <= threshold.
GBM_INIT = -3.5022840716414287
GBM_LR = 0.06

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


def daily_values(game):
    daily = game.get("daily_visits") or []
    if not isinstance(daily, list):
        return []
    return [to_float(v) for v in daily]


def nonzero_points(values):
    return [(i, v) for i, v in enumerate(values) if v > 0]


def ols_trend(xs, ys):
    """Least squares; returns intercept, slope, slope error,
    t statistic, residual sd. One point gets a large error."""
    n = len(xs)
    if n == 1:
        return ys[0], 0.0, 9.0, 0.0, 0.3
    xbar = sum(xs) / n
    ybar = sum(ys) / n
    sxx = sum((x - xbar) ** 2 for x in xs)
    sxy = sum((x - xbar) * (y - ybar) for x, y in zip(xs, ys))
    slope = sxy / sxx if sxx > 0 else 0.0
    intercept = ybar - slope * xbar
    if n > 2 and sxx > 0:
        ssr = sum((y - (intercept + slope * x)) ** 2 for x, y in zip(xs, ys))
        rsd = math.sqrt(ssr / max(n - 2, 1))
        se = max(rsd / math.sqrt(sxx), 0.005)
    else:
        rsd = 0.3
        se = 0.01
    return intercept, slope, se, slope / se, rsd


def platform_stats(games):
    """Median and q90 log-slope over established games (14+ days
    old, 1,000+ visits, 10+ nonzero daily counts)."""
    slopes = []
    for game in games:
        if not isinstance(game, dict):
            continue
        if to_float(game.get("days_since_release")) < 14:
            continue
        if to_float(game.get("visits")) < 1000:
            continue
        points = nonzero_points(daily_values(game))
        if len(points) < 10:
            continue
        _, slope, _, _, _ = ols_trend(
            [i for i, _ in points], [math.log(v) for _, v in points])
        slopes.append(slope)
    if not slopes:
        return 0.0, 0.0
    slopes.sort()
    drift = statistics.median(slopes)
    q90 = slopes[min(len(slopes) - 1, int(0.9 * len(slopes)))]
    return drift, q90


def future30(level, growth, duration):
    """30-day projection: positive growth compounds for
    `duration` days then holds; negative growth decays."""
    if abs(growth) < 1e-9:
        return 30.0 * level
    eg = math.exp(clip(growth, -0.6, 0.6))
    if growth >= 0:
        egd = math.exp(clip(growth * duration, -18.0, 18.0))
        return level * eg * (egd - 1.0) / (eg - 1.0) + (30 - duration) * level * egd
    return level * eg * (math.exp(clip(growth * 30, -18.0, 18.0)) - 1.0) / (eg - 1.0)


def game_features(game, drift):
    """The 33 tree features for one game, in training order."""
    values = daily_values(game)
    points = nonzero_points(values)
    n = len(values)
    visits = to_float(game.get("visits"))
    favorites = to_float(game.get("favorites"))
    session = to_float(game.get("avg_session_min"))
    need = max(float(BREAKOUT_TARGET) - visits, 1.0)

    if points:
        xs = [i for i, _ in points]
        ys = [math.log(v) for _, v in points]
        intercept, slope, se, t_stat, rsd = ols_trend(xs, ys)
        fitted = math.exp(clip(intercept + slope * (n - 1), -20.0, 20.0))
        med3 = statistics.median([v for _, v in points[-3:]])
        level = math.exp(
            0.7 * math.log(max(fitted, 1e-9))
            + 0.3 * math.log(max(med3, 1e-9)))
        recent = points[-7:]
        if len(recent) >= 3:
            slope7 = ols_trend(
                [i for i, _ in recent], [math.log(v) for _, v in recent])[1]
        else:
            slope7 = slope
        curvature = 0.0
        if len(points) >= 5:
            fx = [float(i) for i, _ in points]
            mx = sum(fx) / len(fx)
            u = [x - mx for x in fx]
            s2 = sum(t * t for t in u)
            s3 = sum(t ** 3 for t in u)
            s4 = sum(t ** 4 for t in u)
            sy = sum(ys)
            suy = sum(t * y for t, y in zip(u, ys))
            suuy = sum(t * t * y for t, y in zip(u, ys))
            den = s4 - s2 * s2 / len(fx) - (s3 * s3 / s2 if s2 else 0.0)
            if den:
                curvature = (
                    suuy - s2 * sy / len(fx)
                    - (s3 * suy / s2 if s2 else 0.0)) / den
        peak = max(v for _, v in points)
        peak_idx = [i for i, v in points if v == peak][0]
        others = [v for i, v in points if i != peak_idx]
        isolation = peak / statistics.median(others) if others else 1.0
        post = points[-1][1] / peak if peak_idx < n - 1 else 1.0
        fade = points[0][1] / max(points[-1][1], 1.0)
        if len(points) >= 6:
            recent_ratio = math.log(
                (sum(v for _, v in points[-3:]) / 3.0)
                / max(sum(v for _, v in points[-6:-3]) / 3.0, 1e-9))
        else:
            recent_ratio = 0.0
        last = values[-1] if values else 0.0
    else:
        slope = 0.0
        se = 9.0
        t_stat = 0.0
        slope7 = 0.0
        curvature = 0.0
        rsd = 0.3
        level = 0.0
        isolation = 1.0
        post = 1.0
        fade = 1.0
        recent_ratio = 0.0
        last = 0.0
        peak_idx = 0

    if points:
        g_shrunk = (slope / (se * se) + drift / 0.0025) / (
            1.0 / (se * se) + 1.0 / 0.0025)
    else:
        g_shrunk = drift
    fav_pct = 100.0 * favorites / max(visits, 1.0)
    nz = len(points)
    launch = 1.0 if nz <= 4 else 0.0
    young = 1.0 if nz <= 7 else 0.0
    flat = 1.0 if (nz >= 10 and abs(slope) < 0.03) else 0.0
    lev = max(level, 1e-9)

    # Order: log_level, log_last, slope, se, tstat, slope7, accel,
    # curv, nz, age_log, launch, young, fav_pct, sess, need_ratio,
    # visits_frac, proj30, proj10, proj5, proj_flat, spike_iso,
    # spike_age, spike_post, vol, fade, recent_ratio, drift,
    # slope_x_sess, launch_x_sess, flat_x_sess, slope_x_fav,
    # g_shrunk, level_over_need_day.
    return [
        math.log(lev + 1.0),
        math.log(last + 1.0),
        slope,
        min(se, 2.0),
        clip(t_stat, -5.0, 15.0),
        slope7,
        slope7 - slope,
        clip(curvature * 100.0, -5.0, 5.0),
        float(nz),
        math.log1p(to_float(game.get("days_since_release"), 1.0)),
        launch,
        young,
        fav_pct,
        session,
        math.log(need / (30.0 * lev)),
        visits / 100000.0,
        math.log(max(future30(lev, g_shrunk, 30), 1e-9) / need),
        math.log(max(future30(lev, g_shrunk, 10), 1e-9) / need),
        math.log(max(future30(lev, g_shrunk, 5), 1e-9) / need),
        math.log(max(30.0 * lev, 1e-9) / need),
        math.log(max(isolation, 1e-9)),
        float((n - 1 - peak_idx) if points else 0),
        post,
        rsd,
        math.log(max(fade, 1e-9)),
        recent_ratio,
        drift,
        slope * session / 10.0,
        launch * session / 10.0,
        flat * session / 10.0,
        slope * fav_pct / 10.0,
        g_shrunk,
        math.log(lev / (need / 30.0)),
    ]


TREES = [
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


def tree_value(node, features):
    while isinstance(node, list):
        node = node[2] if features[node[0]] <= node[1] else node[3]
    return node


def gbm_probability(features):
    score = GBM_INIT + GBM_LR * sum(tree_value(tree, features) for tree in TREES)
    return sigmoid(clip(score, -30.0, 30.0))


def ols_mech(xs, ys):
    """Least squares for the mechanistic model; the slope error
    uses mean squared residual over n with a 0.01 floor."""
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
    return intercept, slope, se, slope / se


def mech_future(level, growth, duration):
    """30-day projection for the mechanistic model."""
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


def mech_probability(game, drift):
    """Mechanistic breakout probability at a given platform drift."""
    visits = to_float(game.get("visits"))
    favorites = to_float(game.get("favorites"))
    session = to_float(game.get("avg_session_min"))
    values = daily_values(game)
    if not values:
        return 0.0
    points = nonzero_points(values)
    nz = len(points)
    if nz == 0:
        return 0.0
    need = float(BREAKOUT_TARGET) - visits
    if need <= 0:
        return 1.0

    xs = [i for i, _ in points]
    ys = [math.log(v) for _, v in points]
    point_values = [v for _, v in points]
    last_idx = len(values) - 1
    last_value = values[-1]

    if nz == 1:
        slope = 0.0
        se = 9.0
        t_stat = 0.0
        fitted = point_values[0]
    else:
        intercept, slope, se, t_stat = ols_mech(xs, ys)
        fitted = exp_clipped(intercept + slope * last_idx)

    # Shrink the slope toward drift (prior variance 0.0025).
    g_shrunk = (slope / (se * se) + drift / 0.0025) / (
        1.0 / (se * se) + 1.0 / 0.0025)

    if nz >= 3:
        med_last3 = statistics.median(point_values[-3:])
        level = math.exp(
            0.918033 * math.log(max(fitted, 1e-12))
            + 0.081967 * math.log(max(med_last3, 1e-12)))
    elif nz == 2:
        level = fitted * 0.849351
    else:
        level = fitted * 0.435373

    # Young games have their growth pulled further toward drift.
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

    # Median growth duration from staying-power signals.
    dmed = math.exp(
        1.419991
        + 0.009670 * fav_pct
        + 0.022459 * session
        + 0.147248 * math.log1p(max(t_stat, 0.0)))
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
        + (0.415462 if nz <= 4 else 0.0))

    # Duration mixture: lognormal for growers, exponential else.
    mu = math.log(dmed)
    sigma = 0.390553
    norm_const = sigma * math.sqrt(2.0 * math.pi)
    duration_weights = []
    for d in range(31):
        x = max(float(d), 0.5)
        pdf = math.exp(
            -((math.log(x) - mu) ** 2) / (2.0 * sigma * sigma)) / (x * norm_const)
        duration_weights.append(q * pdf + (1.0 - q) * math.exp(-d / 2.0))
    total_w = sum(duration_weights)
    if total_w > 0:
        duration_weights = [w / total_w for w in duration_weights]
    else:
        duration_weights = [1.0 / 31.0] * 31

    # A faded isolated spike caps the projection.
    spike_cap = None
    peak_idx = max(range(len(values)), key=lambda i: values[i])
    peak = values[peak_idx]
    if peak > 0:
        others = [v for i, v in enumerate(values) if i != peak_idx and v > 0]
        isolation = peak / statistics.median(others) if others else 1.0
        post = last_value / peak if peak_idx < last_idx else 1.0
        if isolation >= 4.311849 and (last_idx - peak_idx) <= 5 and post < 0.505001:
            spike_cap = last_value * SPIKE_DECAY_SUM + level * 7.819553

    young_plateau = 5 <= nz <= 7 and fitted > 800 and slope < 0.05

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

    # Flat games keep a small floor: a few rise only later.
    if nz >= 10 and abs(slope) < 0.02 and abs(t_stat) < 2:
        floor = 0.007882 + 0.000016 * fav_pct + 0.000838 * session
        if floor > prob:
            prob = floor

    return clip(prob, 0.0, 1.0)


def kind_posterior(drift, q90):
    """Posterior over week kinds from platform drift and slope q90."""
    log_weights = []
    for _, _, _, prior, _, mean_d, sd_d, mean_q, sd_q in KINDS:
        lw = (math.log(prior)
              - 0.5 * ((drift - mean_d) / sd_d) ** 2 - math.log(sd_d)
              - 0.5 * ((q90 - mean_q) / sd_q) ** 2 - math.log(sd_q))
        log_weights.append(lw)
    top = max(log_weights)
    weights = [math.exp(x - top) for x in log_weights]
    total = sum(weights)
    return [w / total for w in weights]


def poisson_binomial(probs):
    """Breakout-count distribution: 20 buckets, 19 = 19 or more."""
    dist = [1.0] + [0.0] * 19
    for p in probs:
        nxt = [0.0] * 20
        for c in range(20):
            if dist[c] == 0:
                continue
            nxt[c] += dist[c] * (1.0 - p)
            nxt[min(c + 1, 19)] += dist[c] * p
        dist = nxt
    return dist


def bar_points(score):
    return 2.0 * ((score >= 0.2) + (score >= 0.4) + (score >= 0.6))


def choose_k_unconditional(probs):
    """Unconditioned list length, used only when the
    kind-conditioned choice has no signal."""
    top = probs[:10]
    dist = poisson_binomial(probs[10:])
    expected = [0.0] * 11
    for mask in range(1 << len(top)):
        pp = 1.0
        hits = 0
        gains = [0.0] * 11
        for i in range(len(top)):
            if mask >> i & 1:
                pp *= top[i]
                hits += 1
                for k in range(i + 1, 11):
                    gains[k] += WEIGHTS[i]
            else:
                pp *= 1.0 - top[i]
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
                expected[k] += wt * bar_points(
                    gains[k] / IDEAL[max(k, denom_n) - 1])
    return max(range(11), key=lambda k: expected[k])


def choose_k(probs_by_kind, posterior, mean_probs):
    """Exact list length maximising expected test points: per
    kind, top-10 hit patterns against the Poisson-binomial count
    of the rest, conditioned on the kind's count range."""
    if not mean_probs:
        return 0
    expected = [0.0] * 11
    for ki, (_, lo, hi, _, _, _, _, _, _) in enumerate(KINDS):
        w = posterior[ki]
        if w < 1e-4:
            continue
        if lo == 0 and hi == 0:
            expected[0] += w * 5.0
            continue
        probs = probs_by_kind[ki]
        top = probs[:10]
        dist = poisson_binomial(probs[10:])
        mass = 0.0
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
                        gains[k] += WEIGHTS[i]
                else:
                    pp *= 1.0 - top[i]
            if pp < 1e-12:
                continue
            for c in range(19):
                total = hits + c
                if total < lo or total > hi:
                    continue
                wt = pp * dist[c]
                if wt < 1e-15:
                    continue
                mass += wt
                denom_n = min(total, 10)
                for k in range(1, 11):
                    acc[k] += wt * bar_points(
                        gains[k] / IDEAL[max(k, denom_n) - 1])
        if mass > 0:
            for k in range(11):
                expected[k] += w * acc[k] / mass
    if max(expected) <= 0.0:
        return choose_k_unconditional(mean_probs)
    return max(range(11), key=lambda k: expected[k])


def rank_snapshot(data):
    games = data.get("games") if isinstance(data, dict) else None
    if not isinstance(games, list):
        games = []
    drift, q90 = platform_stats(games)
    posterior = kind_posterior(drift, q90)

    eligible = []
    seen = set()
    for game in games:
        if not isinstance(game, dict):
            continue
        game_id = game.get("id")
        if not isinstance(game_id, str) or game_id in seen:
            continue
        if to_float(game.get("visits")) >= VISIT_CAP:
            continue
        seen.add(game_id)
        eligible.append(game)
    if not eligible:
        return []

    # Blend both forecasters at each kind's drift centre.
    probs_by_kind = []
    for _, _, _, _, centre, _, _, _, _ in KINDS:
        kind_probs = []
        for game in eligible:
            p_gbm = gbm_probability(game_features(game, centre))
            p_mech = mech_probability(game, centre)
            kind_probs.append(
                sigmoid(1.15 * (0.5 * logit(p_gbm) + 0.5 * logit(p_mech))))
        probs_by_kind.append(kind_probs)

    mean_probs = [
        sum(posterior[ki] * probs_by_kind[ki][i] for ki in range(len(KINDS)))
        for i in range(len(eligible))
    ]
    order = sorted(
        range(len(eligible)),
        key=lambda i: (-mean_probs[i], eligible[i]["id"]))
    ranked_ids = [eligible[i]["id"] for i in order]
    ranked_by_kind = [
        [probs_by_kind[ki][i] for i in order] for ki in range(len(KINDS))]
    ranked_mean = [mean_probs[i] for i in order]

    k = choose_k(ranked_by_kind, posterior, ranked_mean)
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
