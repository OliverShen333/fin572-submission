"""Compare computed historical estimates with values from the published tables and figures.

The register identifies each published value by table, strategy or model, and metric.
Estimates are keyed by the line of the authors' program that produced them.
Typical tolerances are 0.01 for coefficients, 0.05 for t-statistics, 0.1 for
adjusted R-squared in percent, and exact equality for counts.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

REGISTER = "reference/replication_registers/printed_cells.csv"
GROUPS = ["1-5", "6-10", "11-15", "16-20", "21-25", "26-30", "31-35", "36-41"]
CHARACTERISTICS = ["imom", "imom2", "sz_mom", "bm_mom", "sz_bm_mom", "kmeans25", "ward25", "kmeans25_big", "ward25_big", "composite"]
MODELS = ["CAPM", "FF3", "FF5", "FF7", "FF9"]
CORE_TABLES = ("1", "2", "3", "4", "5", "6", "8", "9", "10", "A4", "A5", "A7", "A9", "A10")
CORRELATION_LINE = 989
SHIFTED_LINE = {9003: 571}
TERM_ALIASES = dict(ts="tsmom1", cs="csfmom1", fm="csfmom1", neutral="csfmom2", industry="imom")


def coefficient(group, metric):
    constant = group[group.term == "_cons"]
    if len(constant) != 1:
        raise ValueError(f"Expected one constant, found {len(constant)} for {metric}")
    constant = constant.iloc[0]
    if metric == "alpha":
        return constant.b * 100
    if metric in ("t", "t_alpha"):
        return constant.t
    if metric.lower() == "n":
        return constant.n
    if "r2" in metric:
        return constant.r2 * 100
    term = metric.split("_", 1)[1]
    term = TERM_ALIASES.get(term, term)
    return group[group.term == term].iloc[0]["t" if metric.startswith("t_") else "b"]


def raw_table(register, raw):
    """Tables 1 and A3: factor-level exports of the authors' block."""
    table = raw.set_index("factorname")
    values = []
    for row in register.itertuples():
        factor, leg = row.strategy.split(":")
        column = row.metric if leg == "factorret" else {"alpha": "alpha_in", "t_alpha": "t_in_alpha"}[row.metric]
        values.append(table.loc[factor, column])
    return pd.Series(values, index=register.index)


def monthly_table(register, estimates, correlations):
    values = []
    for row in register.itertuples():
        line = SHIFTED_LINE.get(int(float(row.source_line)), int(float(row.source_line)))
        group = estimates[estimates.line == line]
        if row.table in ("2", "A4", "A5"):
            left, high = row.strategy.split("/")
            group = group[group.dep.str.contains(rf"L{left}H{high}(?:p|$)")]
        if row.table == "2.4":
            group = group[group.dep == ("csfmom1" if row.variant == "original" else "csfmom_adj")]
        if row.table == "6":
            if row.panel == "A":
                group = group[group.dep == row.strategy]
            if row.panel == "C":
                position = group[group.term == row.strategy].index[0]
                group = group.loc[position - 6:position + 1]
        if line == CORRELATION_LINE:
            values.append(correlations.loc[row.strategy, row.model])
        else:
            values.append(coefficient(group, row.metric))
    return pd.Series(values, index=register.index)


def beta_table(register, estimates, number):
    """Table 8 and IA Table A7 from the systematic-industry regressions."""
    values = []
    for row in register.itertuples():
        metric = row.metric
        if row.target == "imom" and row.spec == "FF5":
            index = 0
        else:
            index = int(row.model[2:]) if number == 3 else MODELS.index(row.model) + 1
        code = (100 if row.target == "imom" else 200) + (20 if row.spec in ("FF5+emom", "FF5+imom") else 10) + index
        group = estimates[estimates.line == code]
        if metric in ("beta", "beta_t"):
            term = row.spec.split("+")[1]
            values.append(group[group.term == term].iloc[0]["b" if metric == "beta" else "t"])
        else:
            values.append(coefficient(group, metric))
    return pd.Series(values, index=register.index)


def pc_table(register, estimates):
    values = []
    for row in register.itertuples():
        if row.table == "10":
            code = 1100 + (10 if row.model == "FF5" else 20) + CHARACTERISTICS.index(row.row) + 1
        elif row.table == "A9":
            code = 1030 + (9 if row.row == "all" else GROUPS.index(row.row) + 1)
        elif row.table == "A10":
            code = 1050 + (0 if row.row == "None" else GROUPS.index(row.row) + 1)
        else:
            code = (1000 if row.table == "9" else 2000) + (10 if row.model == "FF5" else 20) + GROUPS.index(row.row) + 1
        group = estimates[estimates.line == code]
        if "beta_pc" in row.metric:
            term = "csfmom" + row.metric[-1]
            values.append(group[group.term == term].iloc[0]["t" if row.metric.startswith("t_") else "b"])
        else:
            values.append(coefficient(group, row.metric))
    return pd.Series(values, index=register.index)


def curve_cells(register, high, low):
    values = []
    column = "imom_talpha_net1"
    for row in register.itertuples():
        if row.metric == "endpoint":
            values.append(high.loc[41, "fmom_talpha1"] - low.loc[41, "fmom_talpha1"])
        elif row.metric == "crossing_count":
            values.append(low.index[low[column].abs() < 1.96].min())
        else:
            values.append(high.loc[int(row.row), column])
    return pd.Series(values, index=register.index)


def loadings_table(register, table7):
    """Table 7: adjusted R-squared and jackknife standard error of the grouped regressions, in percent."""
    values = []
    for row in register.itertuples():
        model = MODELS.index(row.model) + 1
        spec = ["static", "time", "industry", "time_industry"].index(row.spec) + 1
        estimate = table7[(table7.model == model) & (table7.spec == spec)].iloc[0]
        if estimate.nsamples != 63:
            raise ValueError("Table 7 needs 63 jackknife samples")
        values.append(estimate["R2" if row.metric == "r2" else "se"] * 100)
    return pd.Series(values, index=register.index)


BOOTSTRAP_COLUMNS = dict(total="mom", autocov="autocov", crosscov="crosscov", auto_return="autocov_ret", cross_return="crosscov_ret",
                         mean_effect="meaneff")


def bootstrap_table(register, draws):
    """Table 11 for industries and factors: draw zero is the point estimate and the others give its standard error."""
    values = []
    for row in register.itertuples():
        column = BOOTSTRAP_COLUMNS[row.metric]
        frame = draws[row.model]
        if len(frame) != 501:
            raise ValueError(f"Table 11 needs the point estimate and 500 bootstrap draws for {row.model}; found {len(frame)} rows")
        value = frame.loc[frame.bs == 0, column].iloc[0] if row.spec == "value" else frame.loc[frame.bs > 0, column].std()
        values.append(value * (1 if column in ("autocov", "crosscov") else 100))
    return pd.Series(values, index=register.index)


def scale_table(register, scale):
    """IA Figure A1: the annual volatility of each scaled series in percent."""
    return pd.Series([scale[row.strategy].iloc[0] * np.sqrt(12) * 100 for row in register.itertuples()], index=register.index)


def compare_cells(register, tables):
    """Return the published value, computed value, and difference for each comparison."""
    register = register.copy()
    register["computed_value"] = np.nan
    for items, produce in tables:
        mask = register.table.isin(items)
        if mask.any():
            register.loc[mask, "computed_value"] = produce(register[mask])
    published = register.published_value.astype(float)
    register["difference"] = register.computed_value - published
    register["within_tolerance"] = register.difference.abs() <= register.tolerance.astype(float) + 1e-12
    crossing = (register.table == "Fig_2") & (register.metric == "crossing_count")
    register.loc[crossing, "within_tolerance"] = register.loc[crossing, "difference"] > 0
    register["sign_preserved"] = np.sign(register.computed_value) == np.sign(published)
    return register


def classify(scored, draws):
    """Use three Monte Carlo standard errors for comparisons of unseeded bootstrap standard deviations."""
    scored["class"] = "P"
    unseeded = (scored.table == "11") & (scored.spec == "se")
    scored.loc[unseeded, "class"] = "U"
    scored["standard_error"] = np.nan
    scored["within_tolerance"] = scored["within_tolerance"].astype("boolean").mask(unseeded)
    scored["within_three_se"] = pd.Series(pd.NA, index=scored.index, dtype="boolean")
    for index, row in scored[unseeded].iterrows():
        count = int((draws[row.model].bs > 0).sum())
        value = scored.at[index, "computed_value"]
        scored.at[index, "standard_error"] = value / np.sqrt(2 * (count - 1))
        scored.at[index, "within_three_se"] = abs(scored.at[index, "difference"]) <= 3 * scored.at[index, "standard_error"] + 1e-12
    return scored


def summarize(scored):
    """Count the historical comparisons under each tolerance rule."""
    rows = []
    subsets = list(scored.groupby("table", sort=False))
    appendix = scored.table == "A7"
    panels_cd = appendix & scored.panel.isin(("C", "D"))
    figure = scored.table == "Fig_2"
    subsets.extend([
        ("core_tables", scored[scored.table.isin(CORE_TABLES) & ~panels_cd]),
        ("A7_panels_ab", scored[appendix & ~panels_cd]),
        ("A7_panels_cd", scored[panels_cd]),
        ("Fig_2_text", scored[figure & (scored.variant == "text")]),
        ("Fig_2_chart", scored[figure & (scored.variant == "chart")]),
    ])
    for table, group in subsets:
        exact = group[group["class"] == "P"]
        unseeded = group[group["class"] == "U"]
        rows.append(dict(table=table, cells=len(group), class_p_cells=len(exact), class_p_within_tolerance=int(exact.within_tolerance.sum()),
                         class_u_cells=len(unseeded), class_u_within_three_se=int(unseeded.within_three_se.sum())))
    return pd.DataFrame(rows)


ROLLING_PC_BETAS = "results/replication/archive/beta_3_rolling_estimates.csv"
ORDINARY_BETAS = "results/replication/archive/beta_1_estimates.csv"
ROLLING_PC_CELLS = "results/replication_cells_rolling_components.csv"


def rolling_components():
    register = pd.read_csv(REGISTER, keep_default_na=False, dtype=str)
    register = register[(register.table == "A7") & register.panel.isin(("C", "D"))]
    rolling = pd.read_csv(ROLLING_PC_BETAS)
    ordinary = pd.read_csv(ORDINARY_BETAS)

    def estimates(rows):
        baseline = (rows.target == "imom") & (rows.spec == "FF5")
        return pd.concat([beta_table(rows[baseline], ordinary, 1), beta_table(rows[~baseline], rolling, 3)])

    compare_cells(register, [(["A7"], estimates)]).to_csv(ROLLING_PC_CELLS, index=False)


def run(source):
    results = Path(f"results/replication/{source}")
    register = pd.read_csv(REGISTER, keep_default_na=False, dtype=str)
    register = register[register.table != ""]
    monthly = pd.read_csv(results / "monthly_estimates.csv")
    correlations = pd.read_csv(results / "monthly_correlations.csv").set_index("rowname")
    correlations = correlations.rename(columns={"csfmom1": "fm"}, index={"csfmom1": "fm"})
    pc = pd.read_csv(results / "pc_estimates.csv")
    beta = {number: pd.read_csv(results / f"beta_{number}_estimates.csv") for number in (1, 2, 3)}
    curves = [pd.read_csv(results / f"curve_{name}_first.csv").set_index("nofactors") for name in ("high", "low")]

    def appendix_systematic(rows):
        panels_cd = rows.panel.isin(("C", "D"))
        repeated_benchmark = panels_cd & (rows.target == "imom") & (rows.spec == "FF5")
        return pd.concat([beta_table(rows[~panels_cd], beta[2], 2),
                          beta_table(rows[repeated_benchmark], beta[1], 1),
                          beta_table(rows[panels_cd & ~repeated_benchmark], beta[3], 3)])

    draws = {"Industries": pd.read_csv(results / "bootstrap_industries.csv"), "Factors": pd.read_csv(results / "bootstrap_factors.csv")}
    tables = [
        (["1"], lambda r: raw_table(r, pd.read_csv(results / "table_1_raw.csv"))),
        (["A3"], lambda r: raw_table(r, pd.read_csv(results / "table_a3_raw.csv"))),
        (["2", "2.4", "3", "4", "5", "6", "A4", "A5", "A6"], lambda r: monthly_table(r, monthly, correlations)),
        (["7"], lambda r: loadings_table(r, pd.read_csv(results / "table_7_raw.csv"))),
        (["11"], lambda r: bootstrap_table(r, draws)),
        (["IA_Fig_A1"], lambda r: scale_table(r, pd.read_csv(results / "figure_a1_scale.csv"))),
        (["8"], lambda r: beta_table(r, beta[1], 1)),
        (["A7"], appendix_systematic),
        (["Fig_1", "Fig_2"], lambda r: curve_cells(r, *curves)),
        (["9", "10", "A8", "A9", "A10"], lambda r: pc_table(r, pc)),
    ]
    scored = classify(compare_cells(register, tables), draws)
    if scored.computed_value.isna().any():
        raise ValueError("Missing estimates for " + ", ".join(scored.loc[scored.computed_value.isna(), "table"].unique()))
    scored.to_csv(f"results/replication_cells_{source}.csv", index=False)
    summarize(scored).to_csv(f"results/replication_summary_{source}.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("source", choices=("archive", "rebuilt", "rolling_components"))
    args = parser.parse_args()
    if args.source == "rolling_components":
        rolling_components()
    else:
        run(args.source)


if __name__ == "__main__":
    main()
