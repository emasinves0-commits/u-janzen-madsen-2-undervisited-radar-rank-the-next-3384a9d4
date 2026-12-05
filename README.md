# Undervisited Radar — Rank the Next Breakouts

Ranks games under 25,000 visits by their chance of reaching 100,000
visits within 30 days. Two forecasters are blended per week kind
(nothing / quiet / normal / viral): a mechanistic trend model whose
growth duration depends on favorites share and session length, and a
gradient-boosted tree ensemble fitted on the 12 public practice
snapshots. Platform drift gives a posterior over the week kind, and
the list length maximises expected test points under the
log-discount score, computed exactly.

Pure Python 3 standard library, deterministic, no dependencies.

[![make.fun](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
