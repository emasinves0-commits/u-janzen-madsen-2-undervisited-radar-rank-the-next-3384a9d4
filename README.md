# Undervisited Radar — Breakout Forecaster

[![make.fun](https://make.fun/badge/main/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![make.fun](https://make.fun/badge/rank/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![make.fun](https://make.fun/badge/reward/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

From one snapshot of game records, this program lists the
under-25,000-visit games likeliest to pass 100,000 visits within
30 days, strongest first.

## Method

Two forecasters are blended 50/50 in logit space (temperature 1.15):

- **Mechanistic projection.** A log-linear trend per game, its slope
  shrunk toward the established-game platform drift (young launches
  pulled harder), run forward under three growth scenarios. Growth
  duration follows a staying-power lognormal — favorites share,
  session length, trend strength — mixed with a short exponential
  tail; a faded one-day spike caps the projection, a young plateau
  is discounted, and flat well-observed games keep a small floor.
- **Boosted trees.** Sixty depth-3 trees over 33 features: level,
  slope and uncertainty, acceleration, curvature, 5/10/30-day
  projections, spike shape, volatility, and launch/flat interactions
  with session length and favorites share.

Platform drift and its 90th percentile give a posterior over the
four week kinds (nothing, quiet, normal, viral); both models are
re-evaluated at each kind's drift centre and averaged under it.

The list length is chosen exactly: top-10 hit patterns are
enumerated against a Poisson-binomial rest, conditioned on each
kind's breakout-count range, maximising expected points over the
0.2/0.4/0.6 bars — the empty list included, for empty weeks.
Snapshots too small for that conditioning use the same enumeration
unconditioned.

## Interface

`main.py`, standard library only, deterministic (identical bytes on
re-runs), a fraction of the 2-second cap per case. Reads
`/input/<id>.in`, writes `/output/<id>.out` as `{"ranked": [...]}`
with at most ten eligible ids; directories follow
`MAKEFUN_INPUT_DIR` / `MAKEFUN_OUTPUT_DIR` when set.

Public examples: 100/100, all 13 cases passed.
