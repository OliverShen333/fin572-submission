# Momentum and width selection

Volatility is expanding sample standard deviation based on at least twelve observed returns. The ranking signal uses the scale known at the preceding close. Each leg's equal weights translate into factor exposures using the scale at the formation close. The exposure earns the following month's return. A missing payoff contributes zero. One-way turnover is half the sum of absolute changes in exposures.

The median split assigns a neutral side to ties at the median. The buffer uses average ranks and retains the incumbent side within the rank band. Entrants and months with no more eligible factors than the width use the median split. Training compares net return across widths, then reports the maximum-mean width and the smallest width within one HAC standard error. Validation applies those choices and carries position state across the boundary. The evaluation uses the maximum-mean training choice. The descriptive evaluation grid summarizes outcomes at every candidate width.

Interval estimates use a Bartlett HAC covariance with a finite-sample correction or a seeded circular block bootstrap. Draw indices are paired across estimates that enter a comparison.
