import json
import math
import os
import random
import statistics
import sys

PARAMS = {
    "w_last3": 0.081967,
    "k_nz1": 0.435373,
    "k_nz2": 0.849351,
    "m_nz2": 0.216406,
    "m_nz34": 0.473330,
    "g_nz1": 0.019095,
    "d0": 1.419991,
    "d_fav": 0.009670,
    "d_sess": 0.022459,
    "d_t": 0.147248,
    "d_launch": 1.106707,
    "d_drift": 1.138560,
    "q0": -0.408047,
    "q_t": 0.111368,
    "q_g": 4.152965,
    "q_fav": 0.015877,
    "q_sess": 0.050735,
    "q_launch": 0.415462,
    "sigma_d": 0.390553,
    "tau": 0.229298,
    "spike_iso": 4.311849,
    "spike_post": 0.505001,
    "spike_base": 7.819553,
    "young_plateau": 0.691843,
    "flat0": 0.007882,
    "flat_fav": 0.000016,
    "flat_sess": 0.000838,
}

RANK_WEIGHTS = [1.0 / math.log2(i + 1) for i in range(1, 11)]
DECAY_SUM = sum(0.59 ** t for t in range(1, 31))
WEEK_CENTERS = {
    "nothing": -0.0235,
    "quiet": -0.008,
    "normal": 0.001,
    "viral": 0.0265,
}
WEEK_RANGES = {
    "nothing": (0, 0),
    "quiet": (2, 4),
    "normal": (4, 8),
    "viral": (11, 18),
}


def clip(x, lo, hi):
    return lo if x < lo else hi if x > hi else x


def sigmoid(z):
    return 1.0 / (1.0 + math.exp(-clip(z, -30.0, 30.0)))


def ols(xs, ys):
    n = len(xs)
    mx = sum(xs) / n
    my = sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    if sxx <= 0:
        return my, 0.0, 9.0, 0.0
    slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx
    intercept = my - slope * mx
    resid = [y - (intercept + slope * x) for x, y in zip(xs, ys)]
    var = sum(r * r for r in resid) / max(n - 2, 1)
    se = max(math.sqrt(var / sxx), 0.01)
    return intercept, slope, se, slope / se


def platform_drift(games):
    slopes = []
    for game in games:
        if game.get("days_since_release", 0) < 14:
            continue
        if game.get("visits", 0) < 1000:
            continue
        pts = [(i, math.log(v)) for i, v in enumerate(game.get("daily_visits", [])) if v > 0]
        if len(pts) >= 10:
            slopes.append(ols([p[0] for p in pts], [p[1] for p in pts])[1])
    if not slopes:
        return 0.0, 0
    return statistics.median(slopes), len(slopes)


def future_total(level, growth, duration):
    if level <= 0:
        return 0.0
    g = clip(growth, -0.3, 0.45)
    if abs(g) < 1e-9:
        return level * 30.0
    eg = math.exp(g)
    if g >= 0:
        egd = math.exp(clip(g * duration, -30.0, 30.0))
        return level * eg * (egd - 1.0) / (eg - 1.0) + (30.0 - duration) * level * egd
    eg30 = math.exp(clip(g * 30.0, -30.0, 30.0))
    return level * eg * (eg30 - 1.0) / (eg - 1.0)


def breakout_probability(game, drift):
    daily = game.get("daily_visits", [])
    visits = game.get("visits", 0)
    need = 100000.0 - visits
    if need <= 0 or not daily:
        return 0.0
    last_idx = len(daily) - 1
    pts = [(i, math.log(v)) for i, v in enumerate(daily) if v > 0]
    nz = len(pts)
    if nz == 0:
        return 0.0
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    if nz >= 2:
        intercept, slope, se, tstat = ols(xs, ys)
        fitted_level = math.exp(intercept + slope * last_idx)
        growth = (slope / (se * se) + drift / 0.0025) / (1.0 / (se * se) + 1.0 / 0.0025)
    else:
        slope, se, tstat = 0.0, 9.0, 0.0
        fitted_level = math.exp(ys[0])
        growth = drift
    recent = [v for v in daily if v > 0][-3:]
    last3 = statistics.median(recent) if recent else 0.0
    if nz >= 3:
        level = math.exp(
            (1.0 - PARAMS["w_last3"]) * math.log(max(fitted_level, 1.0))
            + PARAMS["w_last3"] * math.log(max(last3, 1.0))
        )
    elif nz == 2:
        level = fitted_level * PARAMS["k_nz2"]
    else:
        level = fitted_level * PARAMS["k_nz1"]
    if nz >= 5:
        center_g = growth
    elif nz >= 3:
        center_g = growth * PARAMS["m_nz34"] + drift * (1.0 - PARAMS["m_nz34"])
    elif nz == 2:
        center_g = growth * PARAMS["m_nz2"] + drift * (1.0 - PARAMS["m_nz2"])
    else:
        center_g = drift + PARAMS["g_nz1"]
    fav_pct = game.get("favorites", 0) / max(visits, 1) * 100.0
    session = float(game.get("avg_session_min", 0.0))
    d_median = math.exp(
        PARAMS["d0"]
        + PARAMS["d_fav"] * fav_pct
        + PARAMS["d_sess"] * session
        + PARAMS["d_t"] * math.log1p(max(tstat, 0.0))
    )
    if nz <= 4:
        d_median *= PARAMS["d_launch"]
    d_median = clip(d_median * math.exp(PARAMS["d_drift"] * drift * 10.0), 1.0, 28.0)
    q_grow = sigmoid(
        PARAMS["q0"]
        + PARAMS["q_t"] * clip(tstat, -5.0, 20.0)
        + PARAMS["q_g"] * max(center_g, 0.0)
        + PARAMS["q_fav"] * fav_pct
        + PARAMS["q_sess"] * session
        + (PARAMS["q_launch"] if nz <= 4 else 0.0)
    )
    mu = math.log(d_median)
    d_weights = []
    for d in range(31):
        dd = max(float(d), 0.5)
        grow_part = math.exp(-0.5 * ((math.log(dd) - mu) / PARAMS["sigma_d"]) ** 2) / dd
        d_weights.append(q_grow * grow_part + (1.0 - q_grow) * math.exp(-d / 2.0))
    total_w = sum(d_weights)
    d_weights = [w / total_w for w in d_weights]
    peak = max(daily)
    peak_idx = daily.index(peak)
    others = [v for i, v in enumerate(daily) if v > 0 and i != peak_idx]
    isolation = peak / statistics.median(others) if others else 1.0
    post_ratio = daily[-1] / peak if peak > 0 and peak_idx < last_idx else 1.0
    spike = isolation >= PARAMS["spike_iso"] and (last_idx - peak_idx) <= 5 and post_ratio < PARAMS["spike_post"]
    young_plateau = 5 <= nz <= 7 and fitted_level > 800 and slope < 0.05
    g_values = [center_g - se, center_g, center_g + se]
    g_weights = [0.25, 0.5, 0.25]
    prob = 0.0
    for gv, gw in zip(g_values, g_weights):
        for d, dw in enumerate(d_weights):
            fut = future_total(level, gv, float(d))
            if spike:
                fut = min(fut, daily[-1] * DECAY_SUM + level * PARAMS["spike_base"])
            if young_plateau:
                fut *= PARAMS["young_plateau"]
            prob += gw * dw * sigmoid(math.log(max(fut, 1.0) / need) / PARAMS["tau"])
    if nz >= 10 and abs(slope) < 0.02 and abs(tstat) < 2.0:
        floor = PARAMS["flat0"] + PARAMS["flat_fav"] * fav_pct + PARAMS["flat_sess"] * session
        prob = max(prob, floor)
    return clip(prob, 0.0, 1.0)


def expected_score(pick_count, breakouts):
    if not breakouts:
        return 1.0 if pick_count == 0 else 0.0
    earned = sum(RANK_WEIGHTS[i] for i in range(pick_count) if i in breakouts)
    denom = sum(RANK_WEIGHTS[: max(pick_count, min(len(breakouts), 10))])
    return earned / denom if denom else 0.0


def choose_list_length(ranked_probs, drift, established_count):
    if not ranked_probs:
        return 0
    sigma = 0.006 if established_count >= 20 else 0.02
    logw = {k: -((drift - c) ** 2) / (2.0 * sigma * sigma) for k, c in WEEK_CENTERS.items()}
    top = max(logw.values())
    posterior = {k: math.exp(v - top) for k, v in logw.items()}
    norm = sum(posterior.values())
    posterior = {k: v / norm for k, v in posterior.items()}
    pool = ranked_probs[:80]
    odds = []
    for p in pool:
        pc = clip(p, 0.001, 0.999)
        odds.append(pc / (1.0 - pc))
    rng = random.Random(12345)
    sims_per_kind = 1200
    samples = []
    for kind, (lo, hi) in WEEK_RANGES.items():
        weight = posterior[kind] / sims_per_kind
        for _ in range(sims_per_kind):
            count = 0 if kind == "nothing" else rng.randint(lo, hi)
            chosen = set()
            avail = list(range(len(pool)))
            avail_w = list(odds)
            for _draw in range(min(count, len(pool))):
                total = sum(avail_w)
                if total <= 0:
                    break
                r = rng.random() * total
                acc = 0.0
                for j, w in enumerate(avail_w):
                    acc += w
                    if acc >= r:
                        chosen.add(avail[j])
                        del avail[j]
                        del avail_w[j]
                        break
            samples.append((weight, chosen, kind))
    best_k = 0
    best_value = -1.0
    for k in range(11):
        value = 0.0
        for weight, chosen, kind in samples:
            if kind == "nothing":
                value += weight * (5.0 if k == 0 else 0.0)
            else:
                sc = expected_score(k, chosen)
                value += weight * 2.0 * ((sc >= 0.2) + (sc >= 0.4) + (sc >= 0.6))
        if value > best_value:
            best_value = value
            best_k = k
    return best_k


def rank_snapshot(snapshot):
    games = snapshot.get("games", [])
    drift, established = platform_drift(games)
    scored = []
    for game in games:
        if game.get("visits", 0) >= 25000:
            continue
        scored.append((game.get("id"), breakout_probability(game, drift)))
    scored.sort(key=lambda item: (-item[1], item[0]))
    ranked_ids = [item[0] for item in scored[:10]]
    ranked_probs = [item[1] for item in scored]
    k = choose_list_length(ranked_probs, drift, established)
    return ranked_ids[:k]


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    names = sorted(n for n in os.listdir(in_dir) if n.endswith(".in"))
    for name in names:
        with open(os.path.join(in_dir, name), "r", encoding="utf-8-sig") as fh:
            snapshot = json.load(fh)
        picks = rank_snapshot(snapshot)
        out_name = name[:-3] + ".out"
        with open(os.path.join(out_dir, out_name), "w", encoding="utf-8") as fh:
            fh.write(json.dumps({"ranked": picks}, separators=(",", ":")) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
