"""Fill the inputs that the authors' archive does not contain.

The authors' regressions read an external factor file and the q-factors, which
the archive omits. This task builds both from the public files named in the
data manifest: the three-factor monthly file for the market, size, value and
risk-free series, the five-factor monthly file for profitability and
investment, and the momentum file for the momentum factor. All series end in
the last month of the original sample.
"""
import argparse
import csv
from pathlib import Path
import re

import pandas as pd

from fmbuffer.buffer.common import setup
from fmbuffer.data.benchmarks import public_monthly

EXTERNAL_COLUMNS = ["mktrf", "smb", "hml", "rmw", "cma", "umd", "rf"]
Q_COLUMNS = ["r_mkt", "r_me", "r_ia", "r_roe"]


def external_factors(public, cutoff):
    three = public_monthly(public / "ff3_monthly_vintage.zip", ["mktrf", "smb", "hml", "rf"], cutoff)
    five = public_monthly(public / "ff_sample_monthly.zip", ["mktrf", "smb", "hml", "rmw", "cma", "rf"], cutoff)
    momentum = public_monthly(public / "ff_momentum_monthly_vintage.zip", ["umd"], cutoff)
    # SMB comes from the three-factor file, which is the one that carries it in a form
    # that reproduces the printed three-factor results.
    merged = three.join(five[["rmw", "cma"]], how="inner", validate="one_to_one")
    merged = merged.join(momentum, how="inner", validate="one_to_one")
    for column in ("mktrf", "hml", "rf"):
        difference = (five[column].reindex(merged.index) - merged[column]).abs().max()
        if difference > 1e-9:
            raise ValueError(f"Three-factor and five-factor files disagree on {column}: {difference}")
    return merged[EXTERNAL_COLUMNS]


def q_factors(path, cutoff):
    records = []
    with path.open(newline="") as stream:
        rows = csv.reader(stream)
        header = [name.strip().lower() for name in next(rows)]
        for row in rows:
            key = int(row[header.index("year")]) * 100 + int(row[header.index("month")])
            if key <= cutoff:
                records.append([key, *[float(row[header.index(name)]) / 100 for name in Q_COLUMNS]])
    return pd.DataFrame(records, columns=["yyyymm", *Q_COLUMNS]).set_index("yyyymm").sort_index()


def run(root):
    cutoff = setup(root)["months"]["validation_end"]
    public = Path("raw/public")
    factors = external_factors(public, cutoff)
    q = q_factors(public / "q_factors_short.csv", cutoff)
    out = Path("work/replication")
    out.mkdir(parents=True, exist_ok=True)
    factors.to_csv(out / "external_factors.csv", float_format="%.12g")
    q.to_csv(out / "q_factors.csv", float_format="%.12g")


FLIPPED = re.compile(r"foreach var in (.*?) \{\n\s*qui replace factorret = -factorret")


def rebuilt_monthly(root):
    """The factor returns of the rebuilt panel in the orientation of the authors' file, which the program signs itself."""
    cutoff = setup(root)["months"]["validation_end"]
    program = Path("raw/public/momentum_commands.do").read_text()
    flipped = FLIPPED.search(program)[1].split()
    panel = pd.concat([pd.read_csv(f"work/rebuilt_{part}_panel.csv.gz", float_precision="round_trip") for part in ("training", "validation")],
                      ignore_index=True)
    panel = panel.loc[panel.yyyymm <= cutoff].rename(columns=dict(
        factor="factorname", standard_return="factorret", industry_neutral_return="factorret_in"))
    panel.loc[panel.factorname.isin(flipped), ["factorret", "factorret_in"]] *= -1
    panel["factorid"] = pd.factorize(panel.factorname)[0] + 1
    out = Path("work/replication/rebuilt/inputs")
    out.mkdir(parents=True, exist_ok=True)
    panel[["factorid", "factorname", "yyyymm", "factorret", "factorret_in"]].to_stata(out / "fmfactors.dta", write_index=False, version=118)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("part", nargs="?", choices=("external", "rebuilt_monthly"), default="external")
    args = parser.parse_args()
    (rebuilt_monthly if args.part == "rebuilt_monthly" else run)(args.root)


if __name__ == "__main__":
    main()
