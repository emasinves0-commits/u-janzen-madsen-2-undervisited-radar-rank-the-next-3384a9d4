# Undervisited Radar — Rank the Next Breakouts

A mechanistic forecaster that ranks undervisited games by their chance of
breaking out (reaching 100,000 visits) within the next 30 days.

For each eligible game the model fits a log-linear trend to its daily
visits, shrinks the slope toward the platform drift measured on
established games, and blends the fitted level with the recent median.
Growth is projected over an uncertain duration — a lognormal for growers,
an exponential decay for the rest, mixed by a grower probability driven by
trend strength, favorites ratio, and session length. Recent isolated
spikes that have already collapsed are capped, young plateaus are damped,
and flat well-observed games keep a small probability floor. Finally, a
seeded Monte Carlo over week types (nothing, quiet, normal, viral),
weighted by a drift-based posterior, chooses how many games to list, so
quiet weeks return short or empty lists and viral weeks return long ones.

Pure Python 3 standard library, deterministic, no dependencies.

[![make.fun](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/emasinves0-commits/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/emasinves0-commits/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
