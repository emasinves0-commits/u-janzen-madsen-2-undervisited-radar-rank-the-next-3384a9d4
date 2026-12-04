# Undervisited Radar: Rank the Next Roblox Breakout

[![make.fun](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/emasinves0-commits/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/emasinves0-commits/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

A forecaster for the make.fun bounty: given a snapshot of game records
(visits, favorites, session length, age, 14 daily visit counts), rank up to
10 games under 25,000 visits that are most likely to pass 100,000 visits
within the next 30 days.

## Approach

Each game gets a breakout probability from a mechanistic projection:

- **Trend**: a log-linear fit over the nonzero daily counts gives a level and
  a growth rate; the growth rate is shrunk toward the platform drift
  (estimated from established games) by its standard error.
- **Staying power**: growth is projected for a random duration `D`. The
  distribution of `D` depends on the game's favorites share and average
  session length, fitted on the practice snapshots. A mixture component
  covers games whose apparent growth is noise.
- **Launches**: games with at most 4 days of history use a growth posterior
  that combines their observed ramp with a fitted prior.
- **Spikes**: one-day jumps (peak at least 6x the prior median) are projected
  with their observed decay instead of as growth.
- **Late risers**: flat games get a small probability of starting to grow
  inside the 30-day window.
- **Week kind**: the platform drift gives a posterior over nothing / quiet /
  normal / viral weeks; probabilities are recomputed per kind.
- **List length**: Monte Carlo samples breakout sets conditioned on the
  week's breakout-count range and picks the list length that maximises
  expected points under the log-discount score, so a likely-empty week
  produces an empty list.

A small logistic head on top of the mechanistic probability (trend,
acceleration, level, need ratio) is fitted on the same practice data.

## Run

```
python3 main.py            # reads $MAKEFUN_INPUT_DIR/*.in, writes $MAKEFUN_OUTPUT_DIR/*.out
python3 main.py in out     # single file
```

Pure Python standard library, deterministic (fixed seed).
