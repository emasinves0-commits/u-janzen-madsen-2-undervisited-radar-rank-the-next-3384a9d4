#!/usr/bin/env python3
"""Undervisited Radar forecaster.

Reads one snapshot of game records per input file and writes a ranked list
of at most 10 game ids (visits under 25,000) most likely to pass 100,000
visits within 30 days.

Model: each game gets a breakout probability from a mechanistic projection.
A game's daily visits are summarised by a level and a log-growth rate fitted
to its 14 daily counts. Growth is projected forward for a random duration D
whose distribution depends on the game's favorites share and session length
(its staying power), plus a small late-rise component for flat games and a
separate launch model for games with only a few days of history. Spikes
(one-day jumps that decay) are projected with their decay. The platform
drift, estimated from established games, shifts growth and gives a posterior
over the kind of week (nothing / quiet / normal / viral). The final list
length is chosen by Monte Carlo: outcome sets are sampled from the
kind-conditional probabilities and the length maximising expected test
points under the log-discount score is kept, so a week where nothing is
likely to break out yields an empty list.

Parameters were fitted on the 12 public practice snapshots.
Deterministic: fixed seed, stable ordering.
"""
import json
import math
import os
import random
import sys

# ---- fitted parameters (practice snapshots) ----
# Two mechanistic variants are fitted and averaged (ensemble). Variant B adds
# a growth t-statistic to the staying-power mixture, young-game level decay,
# and a launch level shrink. Each variant has its own logistic head.
TH_A = [-35.3887, 45.3607, 41.4974, -0.618, 0.0327, 0.0356, 1.1726, -0.6427,
        1.0847, 0.0921, 0.0275, 0.1477, -0.7754, 0.0758, -1.8846, -1.6212,
        -1.4242, 0.3069, -4.7762, 0.0091, 0.0318, 0.3994, 5.449, 6.3284,
        -42.2203]
TH_B = [-7.9723, 45.3607, 41.4974, -0.6733, -0.0293, 0.0437, 1.5546, -0.7562,
        1.1065, 0.0879, 0.0279, 0.0832, -0.7077, 0.2668, -0.8846, -1.6554,
        -1.2902, 0.1758, -5.0034, 0.0212, 0.026, 0.3962, 19408.2947, 6.2382,
        -42.2203, 0.2571, 0.382, -44.3607]
HEAD_A = [0.002, 0.685, 0.368, -0.06, -0.192, 0.061, -0.013, -0.307, -0.046,
          0.02, -0.805, -0.097]
HEAD_B = [-0.047, 0.71, 0.247, -0.086, -0.209, 0.157, -0.041, -0.168, -0.101,
          -0.053, -0.645, -0.011]

GGRID = [(-15 + i) / 100.0 for i in range(66)]          # -0.15 .. 0.50
DGRID = list(range(31))                                  # 0 .. 30
TAUGRID = [0, 4, 8, 12, 16, 20]
G2 = GGRID[::2]
KINDS = [("nothing", -0.0235, 0.0025, 2 / 17), ("quiet", -0.008, 0.005, 6 / 17),
         ("normal", 0.001, 0.0025, 3 / 17), ("viral", 0.0265, 0.0025, 6 / 17)]
W = [1.0 / math.log2(i + 2) for i in range(10)]
IDEAL = []
_s = 0.0
for _w in W:
    _s += _w
    IDEAL.append(_s)

# SUNIT[g][d] = sum_{t=1..30} exp(g * min(t, d)); PS[g][d][t] prefix sums.
SUNIT = []
PS = []
for _g in GGRID:
    _row = []
    _prow = []
    for _d in DGRID:
        _cum = [0.0]
        _acc = 0.0
        for _t in range(1, 31):
            _acc += math.exp(_g * min(_t, _d))
            _cum.append(_acc)
        _row.append(_acc)
        _prow.append(_cum)
    SUNIT.append(_row)
    PS.append(_prow)
DW0 = [math.exp(-0.5 * ((d - 0.3) / 0.8) ** 2) for d in DGRID]
_s0 = sum(DW0)
DW0 = [x / _s0 for x in DW0]


def expit(x):
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-x))
    e = math.exp(x)
    return e / (1.0 + e)


def phi(x):
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def ols(xs, ys):
    n = len(xs)
    mx = sum(xs) / n
    my = sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    if sxx == 0:
        return 0.0, my, 0.3, 0.3
    sl = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx
    inter = my - sl * mx
    resid = [y - (inter + sl * x) for x, y in zip(xs, ys)]
    rsd = math.sqrt(sum(r * r for r in resid) / max(n - 2, 1)) if n > 2 else 0.3
    return sl, inter, rsd, rsd / math.sqrt(sxx)


def median(vals):
    if not vals:
        return 0.0
    s = sorted(vals)
    m = len(s) // 2
    return s[m] if len(s) % 2 else 0.5 * (s[m - 1] + s[m])


def game_features(g, delta):
    dv = g.get("daily_visits") or []
    n = len(dv)
    nz = [(k, v) for k, v in enumerate(dv) if v > 0]
    if len(nz) >= 3:
        sl, inter, rsd, se = ols([k for k, _ in nz], [math.log(v + 1) for _, v in nz])
        lfit = math.exp(inter + sl * (n - 1)) - 1.0
    else:
        sl, rsd, se = 0.0, 0.3, 0.3
        lfit = float(dv[-1]) if dv else 0.0
    rec = nz[-7:]
    if len(rec) >= 3:
        sl7, _, _, se7 = ols([k for k, _ in rec], [math.log(v + 1) for _, v in rec])
    else:
        sl7, se7 = sl, se
    curv = 0.0
    if len(nz) >= 5:
        xs = [float(k) for k, _ in nz]
        ys = [math.log(v + 1) for _, v in nz]
        # quadratic coefficient via normal equations on centred x
        mx = sum(xs) / len(xs)
        u = [x - mx for x in xs]
        s2 = sum(t * t for t in u)
        s3 = sum(t ** 3 for t in u)
        s4 = sum(t ** 4 for t in u)
        sy = sum(ys)
        suy = sum(t * y for t, y in zip(u, ys))
        suuy = sum(t * t * y for t, y in zip(u, ys))
        denom = s4 - s2 * s2 / len(xs) - s3 * s3 / s2 if s2 else 0.0
        if denom != 0:
            curv = (suuy - s2 * sy / len(xs) - s3 * suy / s2) / denom
    med = median([v for _, v in nz])
    peak = max(dv) if dv else 0
    peakday = dv.index(peak) if dv else 0
    pre = [v for k, v in nz if k < peakday]
    pre_med = median(pre)
    jump = peak / max(pre_med, 1.0)
    pre_slope = 0.0
    if len(pre) >= 3:
        pre_slope, _, _, _ = ols([k for k, v in nz if k < peakday],
                                 [math.log(v + 1) for k, v in nz if k < peakday])
    spike = jump >= 6 and pre_slope < 0.06 and peakday >= 6 and len(nz) >= 5
    visits = g.get("visits", 0)
    return {
        "id": str(g.get("id")),
        "visits": visits,
        "favp": 100.0 * g.get("favorites", 0) / max(visits, 1),
        "sess": float(g.get("avg_session_min", 0.0)),
        "slope": sl, "se": se, "rsd": rsd, "sl7": sl7, "se7": se7, "curv": curv,
        "Lfit": max(lfit, 0.0),
        "L3": (sum(dv[-3:]) / 3.0) if n >= 3 else (sum(dv) / n if n else 0.0),
        "last": float(dv[-1]) if dv else 0.0,
        "first": float(nz[0][1]) if nz else 0.0,
        "med": med, "peak": float(peak), "peakday": peakday,
        "spike": spike, "nz": len(nz), "need": 100000 - visits, "delta": delta,
    }


def interp_row(g):
    """SUNIT row interpolated at growth g (list over DGRID)."""
    if g <= GGRID[0]:
        return SUNIT[0]
    if g >= GGRID[-1]:
        return SUNIT[-1]
    i = int((g + 0.15) * 100)
    if i < 0:
        i = 0
    if i > len(GGRID) - 2:
        i = len(GGRID) - 2
    w = (g - GGRID[i]) / (GGRID[i + 1] - GGRID[i])
    a, b = SUNIT[i], SUNIT[i + 1]
    return [a[d] * (1 - w) + b[d] * w for d in range(31)]


def tail_sum(g, d, tau):
    """sum_{u=31-tau..30} exp(g*min(u,d)) via prefix tables."""
    if tau <= 0:
        return 0.0
    if g <= GGRID[0]:
        i, w = 0, 0.0
    elif g >= GGRID[-1]:
        i, w = len(GGRID) - 2, 1.0
    else:
        i = int((g + 0.15) * 100)
        i = max(0, min(i, len(GGRID) - 2))
        w = (g - GGRID[i]) / (GGRID[i + 1] - GGRID[i])
    a = PS[i][d][30] - PS[i][d][30 - tau]
    b = PS[i + 1][d][30] - PS[i + 1][d][30 - tau]
    return a * (1 - w) + b * w


def p_game(f, delta, th, variant):
    (lsk, lam7, gamL, a0, a1, a2, a3, a4, b0, b1, b2, b3, lslnd, mugl, lsggl,
     bspk, dql, dmul, c0, c1, c2, c3, muglr, lsgglr, lsn) = th[:25]
    a5 = th[25] if variant == "B" else 0.0
    kappa = expit(th[26]) if variant == "B" else 1.0
    sigl = 0.3 * expit(th[27]) if variant == "B" else 0.0
    sk = math.exp(lsk)
    sign = 0.05 + 0.25 * expit(lsn)
    slnd = math.exp(lslnd)
    lam = expit(lam7)
    gam = expit(gamL)
    favp, sess = f["favp"], f["sess"]
    need = f["need"]
    if need <= 0:
        return 1.0
    lnneed = math.log(need)
    if f["spike"]:
        lb = max(f["med"], 1.0)
        excess = max(f["peak"] - lb, 0.0)
        decay = 0.59 ** (13 - f["peakday"])
        s30 = lb * sum(math.exp(delta * t) for t in range(1, 31)) + excess * decay * 0.59 / 0.41
        return 1.0 - phi((lnneed - math.log(max(s30, 1.0))) / 0.6)
    gobs = lam * f["slope"] + (1 - lam) * f["sl7"]
    seff = math.sqrt(lam * lam * f["se"] ** 2 + (1 - lam) ** 2 * f["se7"] ** 2)
    tstat = min(max(gobs / max(seff, 1e-9), -2.0), 10.0)
    launch = f["nz"] <= 4
    q = expit(a0 + (dql if launch else 0.0) + a1 * favp + a2 * sess
              + a3 * delta * 100 + a4 * f["curv"] * 100 + a5 * tstat)
    mulnd = b0 + b1 * favp + b2 * sess + b3 * f["curv"] * 100 + (dmul if launch else 0.0)
    dw = []
    for d in DGRID:
        dw.append(math.exp(-0.5 * ((math.log(max(d, 0.05)) - mulnd) / slnd) ** 2))
    sw = sum(dw)
    Wd = [q * (x / sw) + (1 - q) * DW0[i] for i, x in enumerate(dw)]
    WD_SUB = sum(Wd[d] for d in range(0, 31, 2))
    if launch:
        levl = max(f["last"], 1.0) * kappa
        sggl = math.exp(lsggl)
        prec_o = 1.0 / max(f["se"], 0.05) ** 2
        prec_p = 1.0 / sggl ** 2
        gmean = (f["slope"] * prec_o + mugl * prec_p) / (prec_o + prec_p)
        gsd = max(math.sqrt(1.0 / (prec_o + prec_p)), 0.03)
        if f["first"] > 1.3 * max(f["last"], 1.0):
            gmean += bspk
        gmean = min(max(gmean, -0.2), 0.55)
        gw = [math.exp(-0.5 * ((gg - gmean) / gsd) ** 2) for gg in GGRID]
        sgw = sum(gw)
        if sgw <= 0.0:
            gw = [1.0 if gg == min(GGRID, key=lambda x: abs(x - gmean)) else 0.0 for gg in GGRID]
            sgw = 1.0
        P = 0.0
        for gi, gg in enumerate(GGRID):
            if gw[gi] < 1e-3 * sgw:
                continue
            row = SUNIT[gi]
            acc = 0.0
            for d in range(0, 31, 2):
                acc += Wd[d] * (1.0 - phi((lnneed - math.log(max(levl * row[d], 1e-9))) / (sign + sigl)))
            P += (gw[gi] / sgw) * acc / WD_SUB
        return min(max(P, 0.0), 1.0)
    level = math.exp(gam * math.log(max(f["Lfit"], 1e-6)) + (1 - gam) * math.log(max(f["L3"], 1e-6)))
    if variant == "B" and f["nz"] <= 7:
        level *= math.exp(min(gobs, 0.0) * 5.0)
    wsh = 1.0 / (1.0 + sk * seff * seff / 0.0025)
    g = delta + (gobs - delta) * wsh
    row = interp_row(g)
    if g < 0:
        s30f = level * row[30]
        sigf = math.sqrt(sign * sign + f["rsd"] ** 2 / max(f["nz"], 1))
        P = 1.0 - phi((lnneed - math.log(max(s30f, 1e-9))) / sigf)
    else:
        P = 0.0
        for d in range(31):
            P += Wd[d] * (1.0 - phi((lnneed - math.log(max(level * row[d], 1e-9))) / sign))
    plr = expit(c0 + c1 * favp + c2 * sess + c3 * math.log(level + 1))
    if plr > 0.001:
        # coarse late-rise: 3 growth rates x 3 start days at the median
        # duration, with extra spread to absorb duration uncertainty
        sgglr = math.exp(lsgglr)
        siglr = math.sqrt(max(sign, 0.35) ** 2 + 0.3 ** 2)
        cum = 0.0
        dmed = 30
        for d in range(31):
            cum += Wd[d]
            if cum >= 0.5:
                dmed = d
                break
        gdec = min(max(g, -0.2), 0.05) if variant == "B" else 0.0
        Plr = 0.0
        for gg, gwgt in ((muglr - sgglr, 0.25), (muglr, 0.5), (muglr + sgglr, 0.25)):
            srow = interp_row(gg)
            for tau in (2, 9, 16):
                s = level * math.exp(gdec * tau) * (srow[dmed] - tail_sum(gg, dmed, tau))
                Plr += gwgt / 3.0 * (1.0 - phi((lnneed - math.log(max(s, 1e-9))) / siglr))
        P = P + (1 - P) * plr * min(Plr, 1.0)
    return min(max(P, 0.0), 1.0)


def head_apply(P, f, head):
    p = min(max(P, 1e-6), 1 - 1e-6)
    lp = math.log(p / (1 - p))
    level = math.exp(0.5 * math.log(max(f["Lfit"], 1e-6)) + 0.5 * math.log(max(f["L3"], 1e-6)))
    s30max = interp_row(min(max(f["slope"], -0.15), 0.5))[30]
    feas = min(max(math.log(max(level * s30max, 1e-9) / max(f["need"], 1)), -3.0), 3.0)
    tstat = min(max(f["slope"] / max(f["se"], 1e-9), -2.0), 10.0)
    needr = math.log(max(f["need"], 1) / (30.0 * max(level, 1.0)))
    launch = 1.0 if f["nz"] <= 4 else 0.0
    youngplat = 1.0 if (f["nz"] <= 7 and f["slope"] < 0.05 and f["L3"] > 500) else 0.0
    x = [1.0, lp, feas, tstat, needr, f["favp"], f["sess"], launch,
         f["slope"] * launch, youngplat, f["sl7"] - f["slope"], f["curv"] * 100]
    return expit(sum(b * xi for b, xi in zip(head, x)))


def score_of(picks, T):
    if not picks:
        return 1.0 if not T else 0.0
    if not T:
        return 0.0
    gain = sum(W[i] for i, p in enumerate(picks) if p in T)
    n = max(len(picks), min(len(T), 10))
    return gain / IDEAL[n - 1]


def predict(snapshot):
    games = snapshot.get("games") or []
    est = []
    for g in games:
        dv = g.get("daily_visits") or []
        if len(dv) >= 3:
            sl, _, _, _ = ols(list(range(len(dv))), [math.log(v + 1) for v in dv])
            if g.get("visits", 0) >= 25000:
                est.append(sl)
    delta = median(est)
    elig = [game_features(g, delta) for g in games if g.get("visits", 0) < 25000]
    if not elig:
        return []
    lws = [math.log(pr) - 0.5 * ((delta - mu) / sd) ** 2 - math.log(sd)
           for name, mu, sd, pr in KINDS]
    mx = max(lws)
    ws = [math.exp(x - mx) for x in lws]
    tot = sum(ws)
    post = [(KINDS[i][0], ws[i] / tot, KINDS[i][1]) for i in range(4)]
    Pk = {}
    for name, pw, mu in post:
        if pw < 0.02:
            continue
        Pk[name] = [0.5 * (head_apply(p_game(f, mu, TH_A, "A"), f, HEAD_A)
                           + head_apply(p_game(f, mu, TH_B, "B"), f, HEAD_B))
                    for f in elig]
    pmean = [sum(pw * Pk[name][i] for name, pw, _ in post if name in Pk) for i in range(len(elig))]
    order = sorted(range(len(elig)), key=lambda i: (-pmean[i], elig[i]["id"]))
    ranked = [elig[i]["id"] for i in order]
    ids = [f["id"] for f in elig]
    rng = random.Random(12345)
    names = [k[0] for k in post]
    weights = [k[1] for k in post]
    # breakout-count ranges per week kind (weeks are kept only in range)
    ranges = {"nothing": (0, 0), "quiet": (2, 4), "normal": (4, 8), "viral": (11, 18)}
    odds = {}
    for name, P in Pk.items():
        odds[name] = [p / max(1.0 - p, 1e-9) for p in P]
    pts = [0.0] * 11
    nsim = 1200
    for _ in range(nsim):
        r = rng.random()
        acc = 0.0
        name = names[-1]
        for nm, wgt in zip(names, weights):
            acc += wgt
            if r <= acc:
                name = nm
                break
        if name == "nothing" or name not in Pk:
            T = set()
        else:
            lo, hi = ranges[name]
            m = rng.randint(lo, hi)
            m = min(m, len(ids))
            od = odds[name]
            # exponential-race sampling without replacement, odds-weighted
            keys = [(-math.log(max(rng.random(), 1e-12)) / max(od[i], 1e-12), i)
                    for i in range(len(ids))]
            keys.sort()
            T = set(ids[i] for _, i in keys[:m])
        for k in range(11):
            s = score_of(ranked[:k], T)
            if not T:
                pts[k] += 5.0 if k == 0 else 0.0
            else:
                pts[k] += 2.0 * ((s >= 0.2) + (s >= 0.4) + (s >= 0.6))
    best = max(range(11), key=lambda k: pts[k])
    return ranked[:best]


def main():
    if len(sys.argv) >= 3:
        pairs = [(sys.argv[1], sys.argv[2])]
    else:
        idir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
        odir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
        pairs = []
        try:
            names = sorted(os.listdir(idir))
        except OSError:
            names = []
        for nm in names:
            if nm.endswith(".in"):
                pairs.append((os.path.join(idir, nm), os.path.join(odir, nm[:-3] + ".out")))
    for ipath, opath in pairs:
        try:
            with open(ipath, "rb") as fh:
                snap = json.loads(fh.read().decode("utf-8-sig"))
            picks = predict(snap)
        except Exception:
            picks = []
        od = os.path.dirname(opath)
        if od:
            os.makedirs(od, exist_ok=True)
        with open(opath, "w", encoding="utf-8") as fh:
            fh.write(json.dumps({"ranked": picks}) + "\n")


if __name__ == "__main__":
    main()
