# Replication tasks

The package reproduces the manuscript's historical return and spanning estimates and the evidence behind its comparisons with the published tables and figures.
The estimates use the authors' public Stata replication archive, reconstructed benchmark inputs, and independent comparisons with manuscript fixtures.
The authors' archive is at <https://doi.org/10.7910/DVN/M8XUF0> (CC0).

## Run the replication tasks

The Stata tasks require licensed Stata 18 (SE or MP).
Put Stata on `PATH` before running the launcher (for example with `module load stata/18.0` on a module system).
Use the following targets for the archive evidence and its manuscript comparisons.

```sh
./run_all.sh --workdir "$RUN_DIRECTORY" --only replication_manuscript_spanning,replication_manuscript_archive,replication_manuscript_decomposition,replication_manuscript_models
```

The spanning comparison runs without Stata and can be selected on its own. The Stata program uses the community commands `estout`, `esttab`, `eststo`, and `unique` from the checked public manifest. Table 7 uses the grouped Mata regression in `src/fmbuffer/replication/stata/grouped_ols.do`.

## Benchmarks and estimation

| Input | Construction | Source files in the manifest |
| --- | --- | --- |
| External regressors | Market, size, value, and risk-free rate from the three-factor file. Profitability and investment from the five-factor file. Momentum from the monthly momentum file. | `ff3_monthly_vintage.zip`, `ff_sample_monthly.zip`, `ff_momentum_monthly_vintage.zip` |
| q-factors | The sample of 648 months used in the manuscript | `q_factors_short.csv` |
| Principal components | The authors' code applied to their daily factors, with rolling and expanding windows | `archive_factors_daily.dta`, `archive_factors.dta` |

The three-factor SMB enters both the archive table estimates and the standalone spanning regressions. The latter use six-lag HAC inference on the common 689-month sample. Each series uses the manuscript's historical endpoint. The market, value, and risk-free series must agree across the benchmark inputs.

| Task family | Evidence |
| --- | --- |
| `archive_monthly` | Tables 1 to 6, IA Tables A3 to A6, and the volatility targets of IA Figure A1 |
| `archive_model_variants` | The stated models of IA Tables A3 and A6 for comparison with the authors' code |
| `archive_loadings` | Table 7 |
| `archive_pc_shard_*` | Principal components by estimation year, window, and factor style |
| `archive_pc_tables` | Tables 9 and 10, IA Tables A8 to A10, both directions of the Figure 1 and Figure 2 curves, and three alternative Figure 2 specifications |
| `archive_systematic_three`, `archive_systematic_sixty`, `archive_systematic_components`, `archive_systematic_rolling` | Table 8 and the expanding and rolling results for IA Table A7 |
| `archive_bootstrap_industries`, `archive_bootstrap_factors`, `archive_decomposition` | Table 11 for industries and factors, including the missing-return and larger-bootstrap sensitivity |

## Comparison outputs

The historical registers contain published values and their comparison tolerances. The comparison files record the published value, computed value, and signed difference for each cell. The summary counts observations within the register's tolerances. Typical tolerances are 0.01 for coefficients and 0.05 for t-statistics. Counts use exact equality. Figure 2's published text supplies a lower bound of 22 for the first crossing of the low-component curve.

The `replication_manuscript_*` tasks compare the generated evidence with separate fixtures from the manuscript in `reference/replication_registers`. They report measured differences at manuscript precision. For example, the Table 4 fixture expects 27 of 39 historical cells within tolerance and the full core fixture expects 954 of 966. Figure 2 reports its chart count and two text anchors separately. The chart readings at 2, 3, 4 and 5 components are readings of the printed line. The values at 7 and 10 components are the rolling-window curve values that the manuscript reports for its own curve; the manuscript makes no claim that these two points agree with the printed line, so their register rows say nothing about the print.

For Table 11, the industry and factor point estimates come from draw zero. Their bootstrap standard errors are reported separately using three Monte Carlo standard errors for the comparison. The manuscript's 21 of 36 count includes the individual-stock row and uses the table comparison tolerances, so it is reported alongside the stock fixtures.

## Stock-level evidence

The authors did not publish the stock panel or the code behind Table 12, IA Table A2 and the stock row of Table 11. These tasks reconstruct a panel from the CRSP exports and compares it with the printed cells; its cells are a reconstruction, not a reproduction of the authors' panel.

Use `--with-stock-level --only replication_manuscript_stock` for the stock estimates and their manuscript comparison. This runs Table 11 for stocks, Table 12, and IA Table A2 using ordinary common stocks from the CRSP exports and the authors' daily and monthly factors. Betas use the preceding three months of daily returns in excess of the risk-free rate. Table 11 for stocks uses 100 bootstrap samples of 2,000 stocks. The stock comparison requires Stata and uses the stock workspace in `config/resources.toml`.

## Optional evidence

- Use `--with-optional --only replication_manuscript_simulation` to reconstruct IA Table A1 from its written Gaussian specification with 100,000 draws per loading parameter. The comparison records the manuscript's 8 of 30 observation. It also reports Monte Carlo standard errors and estimates using latent-factor controls.
- Use `--with-optional --only replication_manuscript_variance` to measure how the discrepancy changes across the industry shock variances. The stock-specific shock variance is held constant, and each industry shock setting uses 2,000 draws per loading parameter. This comparison supports the manuscript's qualitative observation about lower industry shock variance.
- Use `--with-optional --only original_tables_archive` for a single CSV stacking the archival regression estimates.
- Use `--with-optional --only replication_cells_rebuilt` to run the published-table comparison on rebuilt factors. The launcher constructs the additional daily factors, grouped factors, industry returns, and characteristic momentum inputs for the rebuilt factors.

## Verification

Run `PYTHONPATH=src python -m unittest discover -s tests` for unit checks. The smoke tests, which run each distinct command of these tasks in the sandbox, are listed in [running.md](running.md). `tests/smoke_replication.py --directory "$OUT"` runs 45 commands that need no Stata. With Stata, add `--stata` for the 19 stock-level commands on generated stocks (60 stocks, every month and weekday of the original sample, random returns) and `--public "$RUN_DIRECTORY/raw/public"` for the 16 Stata commands of the rebuilt factors. The latter run the authors' own program on the authors' public archive files presented as the rebuilt inputs, with a generated 49-industry momentum series; they check that the commands execute and write their declared outputs, not that the rebuilt factors reproduces anything. The fixtures use generated values, so the estimates of these smoke runs carry no meaning.
