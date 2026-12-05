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
  favorites share and session length. A faded isolated spike
  caps the projection; flat, well-observed games keep a small
  floor probability.
- **Gradient-boosted trees.** Depth 3, 60 rounds, 33 features
  (trend and its uncertainty, projections at several durations,
  spike shape, launch/flat interactions with session length),
  trained on the twelve public practice snapshots.

The probabilities are blended 50/50 in logit space (temperature
1.15), re-evaluated at each week kind's drift centre (nothing /
quiet / normal / viral) and averaged under a kind posterior
built from platform drift and slope q90. The list length is
chosen exactly: top-10 hit patterns are enumerated against a
Poisson-binomial count of the remaining breakouts, conditioned
on each kind's count range, maximising expected test points (2
per score bar 0.2/0.4/0.6; 5 for an empty list on an empty
week), with an unconditioned fallback when conditioning has no
signal.

## Running it

The entrypoint is `main.py` (Python 3.13, standard library
only). For every `<id>.in` file in the input directory it writes
`<id>.out` containing `{"ranked": [...]}`. The directories
default to `/input` and `/output` and can be overridden with the
`MAKEFUN_INPUT_DIR` and `MAKEFUN_OUTPUT_DIR` environment
variables. The program uses no randomness, so repeated runs on
the same snapshot produce identical output.
