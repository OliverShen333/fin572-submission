"""Run every factor task on generated read-only extracts inside the sandbox."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from zipfile import ZipFile

import numpy as np
import pandas as pd

from fmbuffer.factors.returns import ANNUAL_FACTORS, DAILY_FACTORS, FORMATION_FACTORS
from fmbuffer.runner.contracts import load_tasks
from fmbuffer.runner.receipts import digest

ROOT = Path(__file__).resolve().parents[1]
FACTORS = sorted([*ANNUAL_FACTORS, *FORMATION_FACTORS, *DAILY_FACTORS])
STOCKS = 60
FIRST_YEAR, LAST_YEAR = 1985, 2002
MONTHS = {"sample_start": 199701, "training_start": 199803, "alternate_training_start": 199806, "training_end": 199912,
          "validation_start": 200001, "validation_end": 200112, "evaluation_start": 200201, "evaluation_end": 200212}
INDUSTRY_CODES = (" 1 Agric  Agriculture\n     0100-0999 Agricultural and mining\n 2 Food  Food\n     2000-3999 Manufacturing\n"
                  " 3 Serv  Services\n     4000-5999 Trade and transport\n")


def write_csv(path, frame):
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)
    path.chmod(0o444)


def month_ends(first, last):
    return pd.date_range(f"{first}-01-31", f"{last}-12-31", freq="ME")


def prepare_config(root):
    config = root / "config/analysis_settings.toml"
    lines = []
    for line in config.read_text().splitlines():
        name = line.split(" = ")[0]
        lines.append(f"{name} = {MONTHS[name]}" if name in MONTHS and " = " in line else line)
    config.write_text("\n".join(lines) + "\n")
    (root / "config/analysis_settings.sha256").write_text(digest(config) + "\n")


def extracts(workdir, rng):
    permnos = np.arange(10001, 10001 + STOCKS)
    exchange = np.where(np.arange(STOCKS) < 24, "N", np.where(np.arange(STOCKS) < 40, "A", "Q"))
    sic = rng.integers(100, 6000, STOCKS)
    flags = dict(usincflg="Y", issuertype="CORP", securitytype="EQTY", securitysubtype="COM", sharetype="NS",
                 conditionaltype="RW", tradingstatusflg="A")
    base = workdir / "raw/wrds/base"
    extension = workdir / "raw/wrds/extension"
    history = pd.DataFrame({"permno": permnos, "permco": permnos, "secinfostartdt": f"{FIRST_YEAR - 1}-12-31", "secinfoenddt": np.nan,
                            "securitybegdt": [f"{year}-12-31" for year in rng.integers(FIRST_YEAR - 40, FIRST_YEAR, STOCKS)], "primaryexch": exchange, "siccd": sic, **flags})
    write_csv(base / "security_history.csv.gz", history)
    write_csv(extension / "security_history.csv.gz", history.iloc[:0])
    evaluation = workdir / "raw/wrds/evaluation"
    write_csv(evaluation / "security_history.csv.gz", history)
    gvkeys = [f"{index:06d}" for index in permnos]
    links = pd.DataFrame({
        "gvkey": gvkeys, "linkprim": "P", "liid": "01", "linktype": "LC", "lpermno": permnos, "lpermco": permnos,
        "linkdt": f"{FIRST_YEAR - 1}-12-31", "linkenddt": np.nan})
    write_csv(base / "ccm_links_full_history.csv.gz", links)
    write_csv(evaluation / "ccm_links.csv.gz", links)
    dates = month_ends(FIRST_YEAR, LAST_YEAR)
    index = pd.MultiIndex.from_product([permnos, dates], names=["permno", "mthcaldt"]).to_frame(index=False)
    index["permco"] = index.permno
    price = 20*np.exp(np.cumsum(rng.normal(0, .08, (STOCKS, len(dates))), axis=1) + rng.normal(0, 1, (STOCKS, 1)))
    monthly = index.assign(mthprc=price.ravel(), shrout=np.repeat(rng.uniform(200, 6000, STOCKS), len(dates)), mthcumfacshr=1.0, mthvol=rng.integers(1000, 9000, len(index)),
                           mthdelflg="N", siccd=np.repeat(sic, len(dates)), primaryexch=np.repeat(exchange, len(dates)), **flags)
    monthly["mthcap"] = monthly.mthprc*monthly.shrout
    monthly["mthret"] = rng.normal(.01, .08, len(monthly)).clip(-.9, 2)
    write_csv(base / "monthly_history.csv.gz", monthly.loc[monthly.mthcaldt.dt.year.lt(FIRST_YEAR + 1)])
    write_csv(base / "crsp_monthly.csv.gz", monthly.loc[monthly.mthcaldt.dt.year.ge(FIRST_YEAR + 1)])
    write_csv(extension / "crsp_monthly.csv.gz", monthly.iloc[:0])
    write_csv(evaluation / "crsp_monthly.csv.gz", monthly.loc[monthly.mthcaldt.dt.year.eq(LAST_YEAR)])
    years = np.arange(FIRST_YEAR - 2, LAST_YEAR + 1)
    key = pd.MultiIndex.from_product([gvkeys, years], names=["gvkey", "year"]).to_frame(index=False)
    funda = pd.DataFrame({"gvkey": key.gvkey, "datadate": pd.to_datetime(key.year.astype(str) + "-12-31"),
                          "fyear": key.year, "fyr": 12, "indfmt": "INDL", "consol": "C", "popsrc": "D", "datafmt": "STD",
                          "curcd": "USD", "sich": np.nan, "costat": "A"})
    names = ("at act lct lt che dlc dltt dp capx sale cogs ib ni oiadp oibdp pi invt ppent re txp txdi xint xsga dltis dltr "
             "dlcch sstk prstkc dv pstk pstkrv mibt seq ceq pstkl txditc csho ajex").split()
    scale = rng.lognormal(4, 1, len(funda))
    for name in names:
        funda[name] = scale*rng.uniform(.05, 1.0, len(funda)) if name not in ("csho", "ajex") else rng.uniform(1, 5, len(funda))
    funda["dltis"] = funda.dltis.where(rng.uniform(size=len(funda)) < .5, 0.0)
    funda["at"] = scale*2
    funda["lt"] = scale
    write_csv(base / "compustat_annual.csv.gz", funda)
    write_csv(extension / "compustat_annual.csv.gz", funda.iloc[:0])
    write_csv(evaluation / "compustat_annual.csv.gz", funda.loc[funda.fyear.eq(LAST_YEAR)])
    days = pd.bdate_range(f"{FIRST_YEAR - 1}-01-01", f"{LAST_YEAR}-12-31")
    index_level = np.exp(np.cumsum(rng.normal(0, .01, len(days))))*1000
    prices = pd.DataFrame({"datadate": days, "prccddiv": index_level})
    fallback = pd.DataFrame({"datadate": dates, "prccm": np.linspace(100, 500, len(dates)), "dvpsxm": .2})
    cap = pd.DataFrame({"mthcaldt": dates, "indno": 1000500, "mthtotval": 1e9})
    members = pd.DataFrame({"permno": permnos, "indno": 1000500,
                            "mbrstartdt": dates[0], "mbrenddt": pd.NaT})
    for name, table in (("sp500_daily", prices), ("sp500_monthly_prices", fallback),
                        ("sp500_monthly_cap", cap), ("sp500_membership", members)):
        write_csv(base / f"{name}.csv.gz", table)
        write_csv(extension / f"{name}.csv.gz", table.iloc[:0])
    for year in range(1960, 2026):
        part = f"crsp_daily_part_{year - 1960:02d}.csv.gz"
        target = (base if year < 2005 else extension) / part
        if 1989 <= year <= LAST_YEAR:
            stamp = days[days.year == year]
            table = pd.MultiIndex.from_product([permnos, stamp], names=["permno", "dlycaldt"]).to_frame(index=False)
            table["dlyret"] = rng.normal(0, .02, len(table))
            table["dlyprc"] = rng.uniform(5, 50, len(table))
            table["dlyvol"] = rng.integers(0, 10000, len(table))
            write_csv(target, table)
        else:
            write_csv(target, pd.DataFrame({"permno": [], "dlycaldt": [], "dlyret": [], "dlyprc": [], "dlyvol": []}))
    write_csv(workdir / "raw/wrds/benchmarks/ff_daily.csv.gz", pd.DataFrame({
        "date": [pd.Timestamp(year=2022, month=1, day=3)], "mktrf": [.001], "smb": [0.], "hml": [0.], "rf": [0.]}))
    public = workdir / "raw/public"
    public.mkdir(parents=True, exist_ok=True)
    rows = [f"{day:%Y%m%d},{rng.normal(.04, 1):.2f},{rng.normal(0, .5):.2f},{rng.normal(0, .5):.2f},0.01"
            for day in pd.bdate_range(f"{FIRST_YEAR - 4}-06-01", f"{LAST_YEAR}-12-31")]
    with ZipFile(public / "ff_daily.zip", "w") as archive:
        archive.writestr("factors_daily.csv", "Daily factors\n,Mkt-RF,SMB,HML,RF\n" + "\n".join(rows) + "\n\nCopyright notice\n")
    with ZipFile(public / "industry_codes.zip", "w") as archive:
        archive.writestr("codes.txt", INDUSTRY_CODES)
    flips = " ".join(FACTORS[:3])
    do_text = ("foreach var in size booktomarket " + " ".join(name for name in FACTORS if name not in ("size", "booktomarket"))
               + " {\n  display 1\n}\nforeach var in " + flips + " {\n\tqui replace factorret = -factorret\n}\n")
    (public / "momentum_commands.do").write_text(do_text)
    keys = month_ends(1997, LAST_YEAR)
    ym = keys.year*100 + keys.month
    archive = pd.MultiIndex.from_product([ym, FACTORS], names=["yyyymm", "factorname"]).to_frame(index=False)
    archive["factorret"] = rng.normal(0, .03, len(archive))
    archive["factorret_in"] = rng.normal(0, .03, len(archive))
    archive.to_stata(public / "archive_factors.dta", write_index=False, version=118)
    for path in public.iterdir():
        path.chmod(0o444)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--max-running", type=int, default=2)
    args = parser.parse_args()
    base = Path(tempfile.mkdtemp(prefix="factors.", dir=args.directory.resolve()))
    release, workdir = base / "package", base / "run"
    shutil.copytree(ROOT, release, ignore=shutil.ignore_patterns(".git", "__pycache__"))
    prepare_config(release)
    for name in ("work", "results", "receipts", "logs"):
        (workdir / name).mkdir(parents=True)
    (workdir / ".fmbuffer").touch()
    extracts(workdir, np.random.default_rng(1))
    tasks = load_tasks(release)
    compute = [task for task in tasks.values() if task.entry.startswith("fmbuffer.factors.")]
    specs = [(task.entry, task.args) for task in compute]
    if len(set(specs)) != len(specs):
        raise RuntimeError("Smoke commands must exercise each distinct task invocation")
    reduced = []
    for task in [tasks["acquire_public"], tasks["acquire_wrds"], *compute]:
        reduced.append(f"[tasks.{task.name}]")
        record = task._asdict()
        record.pop("name")
        if task.kind == "acquire":
            record.update(kind="boundary", entry="", args=[])
        for key, value in record.items():
            reduced.append(f"{key} = {json.dumps(value)}")
        if task.kind == "acquire":
            for name in task.outputs:
                path = workdir / name
                if not path.exists():
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_text("not read by factor tasks\n")
                    path.chmod(0o444)
    stage_file = release / "config/stages.toml"
    stage_file.write_text("\n".join(reduced) + "\n")
    for path in sorted(release.rglob("*"), reverse=True):
        path.chmod(0o555 if path.is_dir() or path.name == "run_all.sh" else 0o444)
    release.chmod(0o555)
    env = {**os.environ, "PYTHONPATH": str(release / "src"), "PYTHONDONTWRITEBYTECODE": "1",
           "FMBUFFER_PYTHON": str(Path(sys.executable).absolute())}
    subprocess.run([str(release / "run_all.sh"), "--workdir", str(workdir), "--local", "--skip-stata",
                    "--max-running", str(args.max_running), "--only", ",".join(task.name for task in compute)],
                   cwd=release, check=True, env=env)
    for task in compute:
        record = json.loads((workdir / "receipts" / f"{task.name}.json").read_text())
        if record["exit_status"] or set(record["outputs"]) != set(task.outputs):
            raise RuntimeError(f"Factor smoke failed for {task.name}")
    panel = pd.read_csv(workdir / "work/rebuilt_evaluation_panel.csv.gz")
    agreement = pd.read_csv(workdir / "results/factor_agreement.csv")
    industries = pd.read_csv(workdir / "work/industry_returns.csv.gz")
    mg20 = pd.read_csv(workdir / "work/mg20_momentum.csv.gz")
    if mg20["return"].count() < 12:
        raise RuntimeError("MG20 momentum is missing")
    if panel.factor.nunique() != 43 or len(agreement) != 43 or industries.industry.nunique() < 2:
        raise RuntimeError("Factor outputs are incomplete")
    standard = panel.groupby("factor").standard_return.count()
    neutral = panel.groupby("factor").industry_neutral_return.count()
    if not ((standard > 0) & (neutral > 0)).all():
        raise RuntimeError("At least one factor has no return in a sort convention")
    print(f"{len(compute)} factor invocations; evaluation panel {panel.yyyymm.min()}-{panel.yyyymm.max()} with "
          f"{int((standard > 0).sum())} factors observed; {len(industries)} industry months in {workdir}", flush=True)


if __name__ == "__main__":
    main()
