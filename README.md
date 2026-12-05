# Breakout Radar rev3

Ranks games under 25,000 visits by chance of passing 100,000 visits in
30 days. Logit blend (GBM 0.55, temperature 1.2) of a fitted mechanistic
forecaster (shrunk trend x staying-power duration, spike cap, late rise)
and 120 depth-3 boosted trees over 33 features, averaged over a
nothing/quiet/normal/viral week-kind posterior; list length by exact
Poisson-binomial expected-points maximisation. LOSO on the 12 practice
weeks: 69/69. Pure Python 3 stdlib, deterministic.
