# Factor construction

The 43 factors, their pools and the agreement table are built from the raw extracts in `raw/wrds` and the public files in `raw/public`. All returns are fractions. Standard and industry-neutral versions are built together.

## Tasks

| Task | Reads | Writes |
| --- | --- | --- |
| `core_panels` | Monthly stock records, security history, link table, annual accounting | Annual signals, holdings with next-month returns, industry returns, monthly price signals |
| `daily_statistics_a` to `daily_statistics_h` | Daily stock records, daily factor returns | Sufficient statistics per security and month for one residue class of years each |
| `daily_signals` | The eight statistics files, monthly stock records | Idiosyncratic volatility, Amihud illiquidity, volume distribution, market beta |
| `distress_signals` | Monthly stock records, annual accounts, security history, S&P 500 extracts and daily volatility | June distress scores |
| `portfolios` | All signals and holdings | Monthly returns of 43 factors in the raw sign convention |
| `factor_panel` | Portfolio returns, archive factors, construction commands | Signed training and validation panels for the rebuilt and archive factors, agreement table, pool definitions |
| `factor_panel_extension` | The same, plus monthly stock records | Evaluation panel, the 20-group industry returns and MG20 momentum |
| `factor_comparison` | Reference statistics in `reference/factors` | Differences for the quantities that the reference statistics cover, written to `results/factor_comparison.csv`. No other task reads it |

## Sorts

Securities are common shares of US firms on the three exchanges that are eligible by the dated security classification at the formation close, with positive market equity and no delisting flag in the formation month. Stocks are split into two size groups at the NYSE median of market equity and into three signal groups at the NYSE 30th and 70th percentiles. Percentiles average the two neighbors at an integer rank. A signal that takes at most three distinct values uses those values as the groups, and the largest value is placed in the top group. The factor is half the sum of the two top-group returns minus half the sum of the two bottom-group returns, value weighted with the market equity at the formation close. The size factor is the average return of the small groups minus that of the large groups.

The industry-neutral version subtracts the equal-weighted mean of the signal within the 49 industry groups of the SIC mapping before the signal split. A security without an industry has no neutral assignment. Industry returns that the neutral version holds are value weighted by the same weights.

Annual factors form in June of year t from accounting for fiscal years ending in year t-1 (at least six months before formation) and December market equity of year t-1, and hold for twelve months. Monthly factors form at each month end and hold for the next month.

## Accounting signals

A Compustat annual record joins a security only when a link between the security and the company is valid on the fiscal year end. Where both extracts hold the same company and fiscal year end, the extension record is used. Lags are rebuilt after the join from the security's own prior formation years, so a lag is missing when the prior record was not attached. Balance sheet items `txp`, `dlc`, `che`, `xint`, `mibt`, `pstk`, `txdi`, `re` and `invt` are zero when missing. Share counts are split-adjusted Compustat shares. The quality score ranks profitability, growth and safety components within each formation year and needs monthly records from 72 months before the formation month.

The distress signal uses the twelve-month Campbell, Hilscher and Szilagyi coefficients, accounting available six months after fiscal year end, three months of daily stock-return volatility and stock returns relative to the S&P 500. Each of its eight features is clipped at the fifth and ninety-fifth percentiles within the June cross-section.

MG20 uses two-digit SIC groups and value weights at the prior month end. The monthly momentum payoff is the equal-weighted return of industries above the prior month's return median minus the equal-weighted return of those below it.

## Daily statistics

Each calendar year of daily records is reduced to sums of cross-products per security and month. Idiosyncratic volatility is the residual standard deviation of a regression of daily excess returns on the daily market, size and value factors, summed over three calendar months (at least 45 observations). Amihud illiquidity is the 12-month mean of the absolute return divided by dollar volume (at least 200 valid days). The volume distribution is the position of the five-day mean volume among the previous 50 sessions. Market beta regresses 60 months of monthly excess returns on the monthly market excess return (at least 24 months), with daily factors compounded within each month. Daily factor returns come from the archived public file through the end of 2021 and from the database extract afterwards.

## Pools and agreement

For each factor and each version, the agreement table holds the correlation and the mean gap in basis points between the rebuilt and the archive monthly series in the raw sign convention, for the full sample and three sub-periods. A version passes when the full-sample correlation is at least 0.95 and the absolute mean gap is at most 10 basis points. `pool43` holds all factors, `pool40` the standard passes, `pool37_neutral` the industry-neutral passes. `pool37_prior` is `pool43` without the factors listed in `config/pools.toml`. The signed panel multiplies the factors named in the construction commands by minus one.

## Return history

Monthly stock history begins in 1950 and provides the lookback for long-term reversal, market beta and quality. Daily stock history starts in 1960.
