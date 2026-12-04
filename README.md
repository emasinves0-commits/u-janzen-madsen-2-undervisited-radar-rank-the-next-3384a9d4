# Undervisited Radar Forecaster

[![make.fun](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/emasinves0-commits/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/emasinves0-commits/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

A mechanistic probabilistic forecaster that ranks under-25,000-visit games by
their chance of passing 100,000 visits within 30 days.

## How it works

- Fits a log-linear trend to each game's nonzero daily visits and shrinks the
  growth rate toward the platform drift estimated from established games.
- Projects growth over a random duration drawn from a lognormal mixture whose
  median depends on favorites share, session length, and trend significance;
  launch growth is shrunk harder because two or three points are weak evidence.
- Corrects one-day spikes with a 0.59/day decay projection and discounts
  young high-level plateaus.
- Converts the projected 30-day total into a breakout probability against the
  visits still needed to reach 100,000.
- Chooses the list length by Monte Carlo: breakout sets are sampled under a
  week-kind posterior (nothing/quiet/normal/viral) inferred from platform
  drift, and the length maximising expected test points wins — including the
  empty list on nothing weeks.

Pure Python standard library, deterministic (fixed seed), reads
`$MAKEFUN_INPUT_DIR/*.in` and writes `$MAKEFUN_OUTPUT_DIR/*.out`.
