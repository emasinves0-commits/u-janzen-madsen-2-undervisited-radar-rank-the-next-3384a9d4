# Undervisited Radar Forecaster

[![make.fun](https://make.fun/badge/main/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![make.fun](https://make.fun/badge/rank/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![make.fun](https://make.fun/badge/reward/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

A deterministic, standard-library-only Python program that reads a
snapshot of game records and ranks the games under 25,000 total
visits that are most likely to pass 100,000 visits within the next
30 days. It writes at most 10 game ids, likeliest first, and an
empty list when it believes nothing will break out.

## How it works

Two forecasters estimate every eligible game's breakout
probability:

- **Mechanistic model.** A log-linear trend fitted to the daily
  visits, its slope shrunk toward the platform drift measured on
  established games, projected 30 days forward over a
  lognormal/exponential growth-duration mixture driven by
  favorites share and session length. A faded isolated spike caps
  the projection; flat, well-observed games keep a small floor
  probability, since some start rising only after the snapshot.
- **Gradient-boosted trees.** Depth 3, 60 rounds, 33 features
  (trend and its uncertainty, projections at several durations,
  spike shape, launch/flat interactions with session length),
  trained on the twelve public practice snapshots.

The probabilities are blended 50/50 in logit space (temperature
1.15). The platform drift and the 90th percentile of established
games' slopes give a posterior over the four week kinds (nothing,
quiet, normal, viral); both forecasters are re-evaluated at each
kind's drift centre and averaged under that posterior, so a game
is judged against the kind of week it is actually in.

The list length is chosen exactly, not sampled: hit patterns of
the top 10 are enumerated against a Poisson-binomial distribution
of the remaining breakouts, conditioned on each kind's
breakout-count range, and the length maximising expected
hidden-test points wins (2 points per score bar 0.2/0.4/0.6
passed, 5 for an empty list on an empty week). When no kind's
range is feasible for a snapshot, the same enumeration runs
unconditioned on the blended probabilities.

## Interface

For each test the program reads `/input/<id>.in` and writes
`/output/<id>.out` as `{"ranked": ["g123", ...]}`. The input and
output directories can be overridden with the `MAKEFUN_INPUT_DIR`
and `MAKEFUN_OUTPUT_DIR` environment variables. There is no
randomness anywhere: two runs over the same snapshot write
identical bytes, and each case finishes well inside the 2-second
cap.

## Validation

On the twelve public practice snapshots, leave-one-snapshot-out
evaluation under hidden-style scoring (2 points per bar on
breakout weeks, 5 per empty week, 69 maximum) gives the shipped
blend 65 points with all 12 dev cases passed, against 57 for the
previous revision's Monte Carlo list-length chooser. The official
local grader scores this entry 100/100 across the 13 public
examples.
