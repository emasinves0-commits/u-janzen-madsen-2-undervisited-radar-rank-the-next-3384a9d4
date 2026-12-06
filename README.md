# Breakout Radar — rank the next under-visited breakouts

[![make.fun](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/emasinves0-commits/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/emasinves0-commits/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

Entry for the make.fun bounty
[u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4):
given a snapshot of games, rank up to ten under-visited games
(visits < 25,000) by their chance of reaching 100,000 visits within
30 days.

## How it works

`main.py` is a single deterministic, standard-library-only program:

1. **Week-kind posterior.** Established games (≥14 days old, ≥1,000
   visits, ≥10 active days) give a background growth summary: median
   log-growth slope ("drift") and its 90th percentile. A Gaussian
   posterior over those two statistics classifies the snapshot as a
   nothing / quiet / normal / viral week; each kind scores games at its
   own centre drift.
2. **Two probability models per game**, evaluated at each kind centre:
   - a mechanistic forecaster — log-linear trend with precision-weighted
     shrinkage toward the drift prior, a growth-duration mixture
     (lognormal vs fading exponential), lognormal observation noise,
     an isolated-spike cap, and a late-rise term;
   - a gradient-boosted ensemble of 120 depth-3 trees over 33 features
     of the visit history (trend, curvature, spike shape, projections,
     engagement interactions).
   The two are blended in logit space (0.55 GBM / 0.45 mechanistic,
   temperature 1.2) and averaged over the kind posterior.
3. **Exact list-length choice.** For each candidate list length 0–10,
   expected points are computed exactly: a Poisson-binomial
   distribution over the remaining games' breakouts, conditioned on
   each kind's plausible total breakout count, scored against the
   0.2 / 0.4 / 0.6 bars (nothing-weeks pay 5 for the empty list).
   Tiny snapshots fall back to the unconditioned distribution.

Malformed records (missing ids, non-numeric fields) are skipped rather
than crashing the run, and a case always produces a valid answer file.

## Verification

- Leave-one-snapshot-out on the 12 practice snapshots: **69/69 hidden
  points** (every breakout week clears the 0.6 bar, every nothing-week
  returns the empty list).
- Dev examples: **13/13 pass** the kit checker (scores 0.613–1.000).
- Deterministic: repeated runs produce byte-identical output.
- Runtime: under 1 s per case (limit 2 s).

## Usage

Reads `*.in` snapshot files from `$MAKEFUN_INPUT_DIR` (default
`/input`) and writes `<id>.out` files containing `{"ranked": [...]}`
to `$MAKEFUN_OUTPUT_DIR` (default `/output`). With two arguments,
`main.py <input> <output>` solves a single file.

## License

MIT — see [LICENSE](LICENSE).
