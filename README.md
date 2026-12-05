# Undervisited Radar Forecaster

[![make.fun](https://make.fun/badge/main/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![make.fun](https://make.fun/badge/rank/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![make.fun](https://make.fun/badge/reward/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

A deterministic Python forecaster for the make.fun bounty
"Undervisited Radar: Rank the Next Roblox Breakout". Given one
snapshot of game records, it ranks the games under 25,000 total
visits that are most likely to pass 100,000 visits within the next
30 days, likeliest first, at most ten of them.

## How it works

Two forecasters score every eligible game:

- A mechanistic model fits a log-linear trend to each game's daily
  visits, shrinks the slope toward the platform-wide drift measured
  on established games, and integrates over how long the growth
  might last. Growth duration follows a mixture of a lognormal
  (for growers) and an exponential decay, driven by the trend's
  t statistic, the favorites share, and the session length — the
  snapshot's staying-power signals. A recent one-day spike that has
  already fallen back caps the projection, a young plateau is
  discounted, and flat, well-observed games keep a small floor
  probability.
- A gradient-boosted tree ensemble (depth 3, 60 rounds, 33
  features: trend and uncertainty, level, projections at several
  growth durations, spike shape, and launch/flat interactions with
  session length) fitted on the twelve public practice snapshots.

The two probabilities are blended 50/50 in logit space with
temperature 1.15. The platform drift and the 90th-percentile slope
of established games give a posterior over the four week kinds
(nothing / quiet / normal / viral); both forecasters are
re-evaluated at each kind's drift centre and averaged under that
posterior, so a viral week's rising tide lifts every projection.

The list length is chosen exactly, not sampled: hit patterns of the
top ten picks are combined with a Poisson-binomial distribution of
the remaining breakouts, conditioned on each kind's breakout-count
range, and the length maximising the expected hidden-test points
(2 points per score bar 0.2 / 0.4 / 0.6, 5 points for an empty list
on a week where nothing broke out) wins. If conditioning leaves
every expected value at zero, the same calculation runs
unconditioned.

## Running it

Pure Python standard library, no randomness, no network. The entry
reads each `/input/<id>.in` snapshot and writes
`/output/<id>.out` as `{"ranked": [...]}`; the directories honour
the `MAKEFUN_INPUT_DIR` / `MAKEFUN_OUTPUT_DIR` environment
variables. Two runs on the same snapshot write identical bytes.

On the public examples it scores 100/100 (13/13): the brief's
example at 1.000 and the twelve practice snapshots at 0.613, 0.613,
0.765, 0.684, 0.601, 0.637, 0.805, 0.936, 0.927, 1.000, 1.000 and
1.000.
