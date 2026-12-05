"""Undervisited Radar forecaster.

Ranks eligible games (under 25,000 visits) by their chance of
reaching 100,000 visits within 30 days.  A mechanistic probability
(log-linear trend, drift-shrunk growth, spell-duration mixture
driven by favorites share and session length, spike caps, a floor
for flat games) is blended 50/50 in logit space (temperature 1.15)
with a gradient-boosted tree ensemble (depth 3, 60 rounds, 33
features).  Week kind (nothing/quiet/normal/viral) is inferred
from platform drift and the 90th-percentile established slope;
both forecasters are re-evaluated at each kind's drift centre and
averaged under that posterior.  List length maximises expected
hidden points exactly, via top-10 hit-pattern enumeration against
a Poisson-binomial count distribution conditioned on each kind's
breakout range.  Pure standard library, deterministic.
"""

import json
import math
import os
import statistics
import sys

# ----------------------------------------------------------------------
# small numeric helpers
# ----------------------------------------------------------------------

def clamp(x, lo, hi):
    return lo if x < lo else hi if x > hi else x


def sigmoid(z):
    return 1.0 / (1.0 + math.exp(-clamp(z, -30.0, 30.0)))


def logit(p):
    p = clamp(p, 1e-6, 1.0 - 1e-6)
    return math.log(p / (1.0 - p))


def ols(xs, ys):
    """Least squares line. Returns (intercept, slope, slope_se, t, resid_sd)."""
    n = len(xs)
    if n == 1:
        return ys[0], 0.0, 9.0, 0.0, 0.3
    mx = sum(xs) / n
    my = sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx if sxx > 0 else 0.0
    inter = my - slope * mx
    if n > 2 and sxx > 0:
        ssr = sum((y - (inter + slope * x)) ** 2 for x, y in zip(xs, ys))
        rsd = math.sqrt(ssr / max(n - 2, 1))
        se = max(rsd / math.sqrt(sxx), 0.005)
    else:
        rsd, se = 0.3, 0.01
    return inter, slope, se, slope / se, rsd


def future_total(level, g, days):
    """30-day visit total if daily visits grow at rate g for `days`
    days and then hold (g >= 0), or decay at g for all 30 days."""
    if abs(g) < 1e-12:
        return 30.0 * level
    eg = math.exp(clamp(g, -0.6, 0.6))
    if g >= 0:
        egd = math.exp(clamp(g * days, -18.0, 18.0))
        return level * eg * (egd - 1.0) / (eg - 1.0) + (30.0 - days) * level * egd
    return level * eg * (math.exp(clamp(g * 30.0, -18.0, 18.0)) - 1.0) / (eg - 1.0)


# ----------------------------------------------------------------------
# per-game summary of the 14-day history
# ----------------------------------------------------------------------

def summarise(game):
    dv = game.get("daily_visits") or []
    pts = [(i, float(v)) for i, v in enumerate(dv) if v and float(v) > 0]
    n = len(dv)
    visits = float(game.get("visits", 0))
    fav_pct = 100.0 * float(game.get("favorites", 0)) / max(visits, 1.0)
    sess = float(game.get("avg_session_min", 0))
    need = max(100000.0 - visits, 1.0)
    s = {
        "id": game.get("id"),
        "visits": visits,
        "fav_pct": fav_pct,
        "sess": sess,
        "need": need,
        "nz": len(pts),
        "age": float(game.get("days_since_release", 1)),
        "last": float(dv[-1]) if dv else 0.0,
    }
    if pts:
        xs = [i for i, _ in pts]
        ys = [math.log(v) for _, v in pts]
        inter, sl, se, ts, rsd = ols(xs, ys)
        fitted = math.exp(clamp(inter + sl * (n - 1), -20.0, 20.0))
        med3 = statistics.median([v for _, v in pts[-3:]])
        recent = pts[-7:]
        sl7 = ols([i for i, _ in recent], [math.log(v) for _, v in recent])[1] if len(recent) >= 3 else sl
        # quadratic curvature of log visits (centred moments)
        curv = 0.0
        if len(pts) >= 5:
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
        peak = max(v for _, v in pts)
        pidx = next(i for i, v in pts if v == peak)
        others = [v for i, v in pts if i != pidx]
        iso = peak / statistics.median(others) if others else 1.0
        post = (pts[-1][1] / peak) if pidx < n - 1 else 1.0
        fade = pts[0][1] / max(pts[-1][1], 1.0)
        if len(pts) >= 6:
            rr = math.log((sum(v for _, v in pts[-3:]) / 3.0) / max(sum(v for _, v in pts[-6:-3]) / 3.0, 1e-9))
        else:
            rr = 0.0
        # mechanistic fit uses its own slope error: residual variance
        # over n (not n-2), floored at 0.01
        if len(pts) > 2:
            mx2 = sum(xs) / len(xs)
            sxx2 = sum((x - mx2) ** 2 for x in xs)
            ssr2 = sum((y - (inter + sl * x)) ** 2 for x, y in zip(xs, ys))
            s2v = ssr2 / len(xs)
            se_m = max(math.sqrt(s2v / sxx2), 0.01) if s2v > 0 and sxx2 > 0 else 0.01
        elif len(pts) == 2:
            se_m = 0.01
        else:
            se_m = 9.0
        post_last = (s["last"] / peak) if pidx < n - 1 else 1.0
        s.update(sl=sl, se=se, ts=ts, rsd=rsd, fitted=fitted, med3=med3,
                 sl7=sl7, curv=curv, iso=iso, post=post, fade=fade,
                 recent_ratio=rr, peak_age=float(n - 1 - pidx),
                 se_m=se_m, ts_m=(sl / se_m if se_m else 0.0),
                 post_last=post_last, fitted_m=math.exp(clamp(inter + sl * (n - 1), -30.0, 30.0)))
    else:
        s.update(sl=0.0, se=9.0, ts=0.0, rsd=0.3, fitted=0.0, med3=0.0,
                 sl7=0.0, curv=0.0, iso=1.0, post=1.0, fade=1.0,
                 recent_ratio=0.0, peak_age=float(max(n - 1, 0)),
                 se_m=9.0, ts_m=0.0, post_last=1.0, fitted_m=0.0)
    return s


def platform_drift(games):
    """Median and 90th-percentile log-slope of established games."""
    slopes = []
    for g in games:
        if g.get("days_since_release", 0) < 14 or g.get("visits", 0) < 1000:
            continue
        pts = [(i, v) for i, v in enumerate(g.get("daily_visits") or []) if v and float(v) > 0]
        if len(pts) < 10:
            continue
        slopes.append(ols([i for i, _ in pts], [math.log(float(v)) for _, v in pts])[1])
    if not slopes:
        return 0.0, 0.0
    slopes.sort()
    return statistics.median(slopes), slopes[min(len(slopes) - 1, int(0.9 * len(slopes)))]


# ----------------------------------------------------------------------
# mechanistic breakout probability
# ----------------------------------------------------------------------
# Sum of 0.59^t for t = 1..30: decayed continuation of a spike tail.
SPIKE_DECAY_SUM = sum(0.59 ** t for t in range(1, 31))


def mech_probability(s, drift):
    nz = s["nz"]
    if nz == 0:
        return 0.0
    fitted = s["fitted_m"]
    # current level: fitted trend endpoint, lightly anchored to the
    # median of the last three observed days; short histories shrink
    if nz >= 3:
        level = math.exp(0.918033 * math.log(max(fitted, 1e-12))
                         + 0.081967 * math.log(max(s["med3"], 1e-12)))
    elif nz == 2:
        level = fitted * 0.849351
    else:
        level = fitted * 0.435373
    # slope shrunk toward the platform drift (prior variance 0.0025),
    # then blended back toward drift again for very short histories
    se = s["se_m"]
    g_shrunk = (s["sl"] / (se * se) + drift / 0.0025) / (1.0 / (se * se) + 1.0 / 0.0025)
    if nz >= 5:
        gc = g_shrunk
    elif nz >= 3:
        gc = g_shrunk * 0.473330 + drift * 0.526670
    elif nz == 2:
        gc = g_shrunk * 0.216406 + drift * 0.783594
    else:
        gc = drift + 0.019095
    scenarios = ((clamp(gc - se, -0.3, 0.45), 0.25),
                 (clamp(gc, -0.3, 0.45), 0.5),
                 (clamp(gc + se, -0.3, 0.45), 0.25))
    fav_pct = s["fav_pct"]
    sess = s["sess"]
    ts = s["ts_m"]
    # median growth-spell length from staying-power signals
    dmed = math.exp(1.419991 + 0.009670 * fav_pct + 0.022459 * sess
                    + 0.147248 * math.log1p(max(ts, 0.0)))
    if nz <= 4:
        dmed *= 1.106707
    dmed = clamp(dmed * math.exp(1.138560 * drift * 10.0), 1.0, 28.0)
    # probability the game is a genuine grower (vs a fading blip)
    q = sigmoid(-0.408047 + 0.111368 * clamp(ts, -5.0, 20.0)
                + 4.152965 * max(gc, 0.0) + 0.015877 * fav_pct
                + 0.050735 * sess + (0.415462 if nz <= 4 else 0.0))
    # duration weights: lognormal around dmed for growers,
    # exponential decay for the rest, mixed by q
    mu = math.log(dmed)
    sigma_d = 0.390553
    norm_const = sigma_d * math.sqrt(2.0 * math.pi)
    weights = []
    for d in range(31):
        x = max(float(d), 0.5)
        pdf = math.exp(-((math.log(x) - mu) ** 2) / (2.0 * sigma_d * sigma_d)) / (x * norm_const)
        weights.append(q * pdf + (1.0 - q) * math.exp(-d / 2.0))
    tot = sum(weights)
    weights = [w / tot for w in weights] if tot > 0 else [1.0 / 31.0] * 31
    # an isolated recent peak that already fell back caps the future
    spike_cap = None
    if s["iso"] >= 4.311849 and s["peak_age"] <= 5 and s["post_last"] < 0.505001:
        spike_cap = s["last"] * SPIKE_DECAY_SUM + level * 7.819553
    young_plateau = 5 <= nz <= 7 and fitted > 800 and s["sl"] < 0.05
    need = s["need"]
    prob = 0.0
    for growth, w_scen in scenarios:
        inner = 0.0
        for duration, w_dur in enumerate(weights):
            fut = future_total(level, growth, duration)
            if spike_cap is not None and fut > spike_cap:
                fut = spike_cap
            if young_plateau:
                fut *= 0.691843
            inner += w_dur * sigmoid(math.log(max(fut, 1.0) / need) / 0.229298)
        prob += w_scen * inner
    # flat, well-observed games keep a small floor chance: a few
    # start rising only inside the 30 days, invisible at snapshot
    if nz >= 10 and abs(s["sl"]) < 0.02 and abs(ts) < 2:
        floor = 0.007882 + 0.000016 * fav_pct + 0.000838 * sess
        if floor > prob:
            prob = floor
    return clamp(prob, 0.0, 1.0)


# ----------------------------------------------------------------------
# gradient-boosted trees over 33 features
# ----------------------------------------------------------------------

def feature_vector(s, drift):
    nz = s["nz"]
    if nz:
        level = math.exp(0.7 * math.log(max(s["fitted"], 1e-9)) + 0.3 * math.log(max(s["med3"], 1e-9)))
    else:
        level = 0.0
    lev = max(level, 1e-9)
    se = s["se"]
    if nz:
        gshr = (s["sl"] / (se * se) + drift / 0.0025) / (1.0 / (se * se) + 1.0 / 0.0025)
    else:
        gshr = drift
    need = s["need"]
    launch = 1.0 if nz <= 4 else 0.0
    young = 1.0 if nz <= 7 else 0.0
    flat = 1.0 if (nz >= 10 and abs(s["sl"]) < 0.03) else 0.0
    return [
        math.log(lev + 1.0),                                   # log_level
        math.log(s["last"] + 1.0),                             # log_last
        s["sl"],                                               # slope
        min(se, 2.0),                                          # se
        clamp(s["ts"], -5.0, 15.0),                            # tstat
        s["sl7"],                                              # slope7
        s["sl7"] - s["sl"],                                    # accel
        clamp(s["curv"] * 100.0, -5.0, 5.0),                   # curv
        float(nz),                                             # nz
        math.log1p(s["age"]),                                  # age_log
        launch,                                                # launch
        young,                                                 # young
        s["fav_pct"],                                          # fav_pct
        s["sess"],                                             # sess
        math.log(need / (30.0 * lev)),                         # need_ratio
        s["visits"] / 100000.0,                                # visits_frac
        math.log(max(future_total(lev, gshr, 30), 1e-9) / need),   # proj30
        math.log(max(future_total(lev, gshr, 10), 1e-9) / need),   # proj10
        math.log(max(future_total(lev, gshr, 5), 1e-9) / need),    # proj5
        math.log(max(30.0 * lev, 1e-9) / need),                # proj_flat
        math.log(max(s["iso"], 1e-9)),                         # spike_iso
        s["peak_age"] if nz else 0.0,                          # spike_age
        s["post"],                                             # spike_post
        s["rsd"],                                              # vol
        math.log(max(s["fade"], 1e-9)),                        # fade
        s["recent_ratio"],                                     # recent_ratio
        drift,                                                 # drift
        s["sl"] * s["sess"] / 10.0,                            # slope_x_sess
        launch * s["sess"] / 10.0,                             # launch_x_sess
        flat * s["sess"] / 10.0,                               # flat_x_sess
        s["sl"] * s["fav_pct"] / 10.0,                         # slope_x_fav
        gshr,                                                  # g_shrunk
        math.log(lev / (need / 30.0)),                         # level_over_need_day
    ]


GBM_INIT = -3.5022840716414287
GBM_LR = 0.06
# Fitted trees: node = [feature, threshold, left, right]; leaf = value.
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
[22,0.6260805860805861,[29,1.6130000000000007,-0.833837,[30,-0.0072141141695445336,0.458627,-0.270328]],[12,2.6363930120080052,[23,0.18967007544901351,-0.864607,-0.0620243], [3,0.010211055488952157,-0.416063,0.351123]]],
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


def gbm_probability(x):
    total = GBM_INIT
    for tree in TREES:
        node = tree
        while isinstance(node, list):
            node = node[2] if x[node[0]] <= node[1] else node[3]
        total += GBM_LR * node
    return sigmoid(total)


# ----------------------------------------------------------------------
# week-kind posterior and exact list-length choice
# ----------------------------------------------------------------------

# (name, min breakouts, max breakouts, prior, drift centre,
#  drift mean, drift sd, q90 mean, q90 sd)
KINDS = [
    ("nothing", 0, 0, 2.0 / 17.0, -0.0201,
     -0.02011441933444506, 0.0025, 0.05927682030172527, 0.01762079791495343),
    ("quiet", 2, 4, 6.0 / 17.0, -0.0073,
     -0.007243885071040654, 0.002624918685734132, 0.09235020998575992, 0.015),
    ("normal", 4, 8, 3.0 / 17.0, 0.0039,
     0.003925403321371208, 0.0025, 0.1295000783357615, 0.015),
    ("viral", 11, 18, 6.0 / 17.0, 0.0297,
     0.02964655239796064, 0.0025, 0.16930671303887398, 0.015),
]

RANK_W = [1.0 / math.log2(i + 2) for i in range(10)]
IDEAL = []
_acc = 0.0
for _w in RANK_W:
    _acc += _w
    IDEAL.append(_acc)


def kind_posterior(drift, q90):
    log_w = []
    for (_name, _lo, _hi, prior, _centre, md, sd, mq, sq) in KINDS:
        log_w.append(math.log(prior)
                     - 0.5 * ((drift - md) / sd) ** 2 - math.log(sd)
                     - 0.5 * ((q90 - mq) / sq) ** 2 - math.log(sq))
    mx = max(log_w)
    ws = [math.exp(v - mx) for v in log_w]
    tot = sum(ws)
    return [w / tot for w in ws]


def _kind_expected(p, lo, hi, conditioned):
    """Unnormalised expected points per list length under one kind.

    Top-10 hit patterns are enumerated exactly; the remaining games
    follow a Poisson-binomial breakout-count distribution (index 19
    is the >=19 bucket).  With conditioned=True, weeks are kept
    only when their total breakout count lies in [lo, hi], and the
    second return value is the kept probability mass.
    """
    top = p[:10]
    dist = [1.0] + [0.0] * 19
    for pi in p[10:]:
        nd = [0.0] * 20
        qi = 1.0 - pi
        for c in range(20):
            if dist[c] == 0.0:
                continue
            nd[c] += dist[c] * qi
            nd[c + 1 if c < 19 else 19] += dist[c] * pi
        dist = nd
    acc = [0.0] * 11
    z_total = 0.0
    m = len(top)
    for mask in range(1 << m):
        pp = 1.0
        hits = 0
        gains = [0.0] * 11
        for i in range(m):
            if (mask >> i) & 1:
                pp *= top[i]
                hits += 1
                wi = RANK_W[i]
                for k in range(i + 1, 11):
                    gains[k] += wi
            else:
                pp *= 1.0 - top[i]
        if pp < 1e-12:
            continue
        for c in range(19 if conditioned else 20):
            total_hits = hits + c
            if conditioned and (total_hits < lo or total_hits > hi):
                continue
            wt = pp * dist[c]
            if wt < 1e-15:
                continue
            z_total += wt
            if total_hits == 0:
                acc[0] += wt * 5.0
                continue
            denom_n = min(total_hits, 10)
            for k in range(1, 11):
                sc = gains[k] / IDEAL[max(k, denom_n) - 1]
                acc[k] += wt * 2.0 * ((sc >= 0.2) + (sc >= 0.4) + (sc >= 0.6))
    return acc, z_total


def choose_length(p_by_kind, post):
    """List length 0..10 maximising expected hidden points."""
    expected = [0.0] * 11
    for ki, (name, lo, hi, _prior, _c, _md, _sd, _mq, _sq) in enumerate(KINDS):
        w = post[ki]
        if w < 1e-4:
            continue
        if name == "nothing":
            expected[0] += w * 5.0
            continue
        acc, z_total = _kind_expected(p_by_kind[ki], lo, hi, True)
        if z_total > 0:
            for k in range(11):
                expected[k] += w * acc[k] / z_total
    if all(v == 0.0 for v in expected):
        # Conditioning was impossible (fewer eligible games than any
        # kind's minimum breakout count, e.g. the two-game example):
        # fall back to the unconditioned count distribution.
        for ki, (name, lo, hi, _prior, _c, _md, _sd, _mq, _sq) in enumerate(KINDS):
            w = post[ki]
            if w < 1e-4:
                continue
            if name == "nothing":
                expected[0] += w * 5.0
                continue
            acc, _z = _kind_expected(p_by_kind[ki], lo, hi, False)
            for k in range(11):
                expected[k] += w * acc[k]
    best = 0
    for k in range(1, 11):
        if expected[k] > expected[best]:
            best = k
    return best


# ----------------------------------------------------------------------
# ranking one snapshot
# ----------------------------------------------------------------------

def rank_snapshot(snapshot):
    games = snapshot.get("games") or []
    drift, q90 = platform_drift(games)
    post = kind_posterior(drift, q90)
    rows = []
    for g in games:
        if float(g.get("visits", 0)) >= 25000:
            continue
        rows.append(summarise(g))
    if not rows:
        return []
    p_by_kind = []
    for (_name, _lo, _hi, _prior, centre, _md, _sd, _mq, _sq) in KINDS:
        probs = []
        for s in rows:
            p_gbm = gbm_probability(feature_vector(s, centre))
            p_mech = mech_probability(s, centre)
            probs.append(sigmoid(1.15 * (0.5 * logit(p_gbm) + 0.5 * logit(p_mech))))
        p_by_kind.append(probs)
    p_mean = [sum(post[ki] * p_by_kind[ki][i] for ki in range(4)) for i in range(len(rows))]
    order = sorted(range(len(rows)), key=lambda i: (-p_mean[i], rows[i]["id"]))
    ranked_ids = [rows[i]["id"] for i in order]
    pk = [[p_by_kind[ki][i] for i in order] for ki in range(4)]
    k = choose_length(pk, post)
    return ranked_ids[:k]


# ----------------------------------------------------------------------
# entrypoint: /input/<id>.in -> /output/<id>.out
# ----------------------------------------------------------------------

def run_case(in_path, out_path):
    with open(in_path, "rb") as fh:
        snapshot = json.loads(fh.read().decode("utf-8-sig"))
    answer = {"ranked": rank_snapshot(snapshot)}
    out_dir = os.path.dirname(out_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write(json.dumps(answer) + "\n")


def main(argv):
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    if len(argv) >= 3:
        run_case(argv[1], argv[2])
        return 0
    if len(argv) == 2:
        stem = os.path.splitext(os.path.basename(argv[1]))[0]
        run_case(argv[1], os.path.join(out_dir, stem + ".out"))
        return 0
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    names = []
    if os.path.isdir(in_dir):
        names = sorted(n for n in os.listdir(in_dir) if n.endswith(".in"))
    for name in names:
        stem = name[:-3]
        run_case(os.path.join(in_dir, name), os.path.join(out_dir, stem + ".out"))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
