"""Run the replication commands against generated read-only inputs, and list the commands that cannot run here.

Every distinct command of the replication tasks is either executed in the real sandbox or listed with the reason it
is not. Stata commands run only with --stata (stock-level tasks) and --public (tasks of the rebuilt factors).
"""
import argparse
import gzip
import json
from pathlib import Path
import shutil
import sys
import tempfile
from zipfile import ZipFile

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fmbuffer.replication import cells, contract, decomposition, model_variants, paper_comparison, stata, stock_level, tables  # noqa: E402
from fmbuffer.runner.contracts import Task, load_tasks  # noqa: E402
from fmbuffer.runner.execute import execute  # noqa: E402

PROGRAM = (
    "foreach var in drop_me {\n\tdrop if factorname==\"`var'\"\n}\n"
    "foreach var in marketbeta f00 {\n\tqui replace factorret = -factorret if factorname==\"`var'\"\n}\n"
)


def archive_member(path, rows, header):
    body = "\n".join(",".join(str(value) for value in row) for row in rows)
    with ZipFile(path, "w") as archive:
        archive.writestr("data.csv", f"{header}\n,a,b\n{body}\n")
    path.chmod(0o444)


def read_only(path, text=None, frame=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    if frame is not None:
        frame.to_csv(path, index=False)
    else:
        path.write_text(text)
    path.chmod(0o444)


def fixtures(workdir):
    (workdir / ".fmbuffer").touch()
    for name in ("logs", "receipts", "quarantine", "work"):
        (workdir / name).mkdir()
    public = workdir / "raw/public"
    public.mkdir(parents=True)
    read_only(public / "momentum_commands.do", PROGRAM)
    archive_fixtures(workdir)
    for part, month in (("training", 199001), ("validation", 200101)):
        panel = pd.DataFrame(dict(yyyymm=[month, month], factor=["marketbeta", "size"], standard_return=[0.1, 0.2],
                                  industry_neutral_return=[0.3, 0.4]))
        read_only(workdir / f"work/rebuilt_{part}_panel.csv.gz", frame=panel)
    estimates = pd.DataFrame(dict(line=[405], dep=["imomL1H1p2"], term=["_cons"], b=[0.0036], t=[4.4], n=[700], r2=[0.05]))
    other = pd.DataFrame(dict(bs=[0], mom=[1.0], rowname=["fm"], nofactors=[2], factorname=["f00"], alpha=[0.5]))
    estimates = pd.concat([estimates, estimates.assign(line=110)], ignore_index=True)
    for source in ("archive", "rebuilt"):
        for name in contract.cells_task(source)["inputs"]:
            if not name.startswith("reference/"):
                read_only(workdir / name, frame=estimates if name.endswith("_estimates.csv") else other)
    read_only(workdir / cells.ROLLING_PC_BETAS, frame=estimates)
    archive = pd.read_stata(public / "archive_factors.dta")
    archive["factorid"] = pd.factorize(archive.factorname)[0] + 1
    scaled = workdir / decomposition.FACTORS
    scaled.parent.mkdir(parents=True, exist_ok=True)
    archive.to_stata(scaled, write_index=False)
    scaled.chmod(0o444)
    factors = workdir / model_variants.FACTOR_INPUT
    archive.to_stata(factors, write_index=False)
    factors.chmod(0o444)
    import numpy as np
    rng = np.random.default_rng(1)
    months = archive.yyyymm.unique()
    q_subset = months[:40]
    q_data = pd.DataFrame(rng.normal(size=(len(q_subset), 4)), columns=("R_MKT", "R_ME", "R_IA", "R_ROE"))
    read_only(public / "q_factors_short.csv", frame=q_data.assign(year=q_subset // 100, month=q_subset % 100))
    strategies = workdir / model_variants.STRATEGY_INPUT
    pd.DataFrame(dict(yyyymm=months, csfmom1=rng.normal(size=len(months)), tsmom1=rng.normal(size=len(months)))).to_stata(
        strategies, write_index=False)
    strategies.chmod(0o444)
    read_only(workdir / paper_comparison.SOURCES["archive"]["curves"], frame=pd.DataFrame(
        dict(variant=["expanding"], nofactors=[3], imom_talpha_net1=[0.983])))


def archive_fixtures(workdir):
    """Forty-three factors and twenty industries from the start of the original sample to its last month, and the benchmarks."""
    import numpy as np

    rng = np.random.default_rng(1)
    months = pd.period_range(pd.Period(year=1963, month=7, freq="M"), pd.Period(year=2021, month=12, freq="M"))
    keys = months.year * 100 + months.month
    public = workdir / "raw/public"
    names = [f"f{i:02}" for i in range(43)] + ["drop_me"]
    factors = pd.DataFrame([dict(factorname=name, yyyymm=int(key), factorret=rng.normal(0, .02), factorret_in=rng.normal(0, .02))
                            for name in names for key in keys])
    factors.to_stata(public / "archive_factors.dta", write_index=False)
    industries = pd.DataFrame([dict(dateindex=(int(key) // 100 - 1926) * 12 + int(key) % 100, yyyymm=int(key), industryid=i,
                                      mgindustryret=rng.normal(0, .04)) for key in keys for i in range(1, 21)])
    industries.to_stata(public / "archive_industries.dta", write_index=False)
    shared = rng.normal(0, 1, (len(keys), 3)).round(2)
    size = rng.normal(0, 1, (len(keys), 2)).round(2)
    profitability_investment = rng.normal(0, 1, (len(keys), 2)).round(2)
    momentum = rng.normal(0, 1, len(keys)).round(2)
    archive_member(public / "ff3_monthly_vintage.zip", [[k, m, s3, h, rf] for k, (m, h, rf), (s3, _) in zip(keys, shared, size)], "header")
    archive_member(public / "ff_sample_monthly.zip", [[k, m, s5, h, r, c, rf]
                   for k, (m, h, rf), (_, s5), (r, c) in zip(keys, shared, size, profitability_investment)], "header")
    archive_member(public / "ff_momentum_monthly_vintage.zip", zip(keys, momentum), "header")


def stock_fixtures(workdir):
    """Compressed exports of one ordinary stock for every year, and the authors' factor files."""
    first, last = stock_level.FIRST_YEAR, stock_level.LAST_YEAR
    monthly_header = ",".join(stock_level.MONTHLY_COLUMNS)
    for part in ("base", "extension"):
        rows = [f"1,{year}-01-31,0.10,100,N,EQTY,COM,NS,Y,CORP,RW,A" for year in range(first - 3, last + 1)
                if (year < 2005) == (part == "base")]
        path = workdir / f"raw/wrds/{part}/crsp_monthly.csv.gz"
        path.parent.mkdir(parents=True, exist_ok=True)
        with gzip.open(path, "wt") as stream:
            stream.write(monthly_header + "\n" + "\n".join(rows) + "\n")
        path.chmod(0o444)
    for year in range(first, last + 1):
        path = workdir / stock_level.daily_file(year)
        path.parent.mkdir(parents=True, exist_ok=True)
        with gzip.open(path, "wt") as stream:
            stream.write(f"permno,dlycaldt,dlyret\n1,{year}-01-02,0.01\n")
        path.chmod(0o444)
    days = [stock_level.day_key(year, 1, 2) for year in range(first, last + 1)]
    months = [stock_level.day_key(year, 1, 2) // 100 for year in range(first, last + 1)]
    factors = {name: 0.001 for name in stock_level.FACTORS}
    pd.DataFrame(dict(yyyymm=months, rf=0.0002, **factors)).to_stata(workdir / "raw/public/archive_three_factors_monthly.dta", write_index=False)
    pd.DataFrame(dict(yyyymmdd=days, rf=0.0001, **factors)).to_stata(workdir / "raw/public/archive_three_factors_daily.dta", write_index=False)


def stock_fixtures_stata(workdir):
    """Sixty stocks with every month of 1960 to 2021 and every weekday of 1963 to 2021, for the Stata commands."""
    import numpy as np

    rng = np.random.default_rng(7)
    first, last = stock_level.FIRST_YEAR, stock_level.LAST_YEAR
    permnos = np.arange(1, 61)
    monthly_header = ",".join(stock_level.MONTHLY_COLUMNS)
    for part in ("base", "extension"):
        rows = [f"{permno},{year}-{month:02}-28,{rng.normal(0.01, 0.08):.5f},{rng.uniform(100, 5000):.1f},N,EQTY,COM,NS,Y,CORP,RW,A"
                for year in range(1960, last + 1) if (year < 2005) == (part == "base")
                for month in range(1, 13) for permno in permnos]
        path = workdir / f"raw/wrds/{part}/crsp_monthly.csv.gz"
        path.parent.mkdir(parents=True, exist_ok=True)
        with gzip.open(path, "wt") as stream:
            stream.write(monthly_header + "\n" + "\n".join(rows) + "\n")
        path.chmod(0o444)
    days = pd.bdate_range(f"{first}-01-01", f"{last}-12-31")
    keys = (days.year * 10000 + days.month * 100 + days.day).to_numpy()
    for year in range(first, last + 1):
        path = workdir / stock_level.daily_file(year)
        path.parent.mkdir(parents=True, exist_ok=True)
        year_keys = keys[days.year == year]
        frame = pd.DataFrame(dict(permno=np.repeat(permnos, len(year_keys)),
                                  dlycaldt=[f"{key // 10000}-{key // 100 % 100:02}-{key % 100:02}" for key in np.tile(year_keys, len(permnos))],
                                  dlyret=rng.normal(0.0005, 0.02, len(permnos) * len(year_keys)).round(5)))
        with gzip.open(path, "wt") as stream:
            frame.to_csv(stream, index=False)
        path.chmod(0o444)
    monthly_keys = sorted({key // 100 for key in keys})
    factors = lambda n: {name: rng.normal(0, 0.02, n).round(5) for name in stock_level.FACTORS}
    pd.DataFrame(dict(yyyymm=monthly_keys, rf=0.0002, **factors(len(monthly_keys)))).to_stata(
        workdir / "raw/public/archive_three_factors_monthly.dta", write_index=False)
    pd.DataFrame(dict(yyyymmdd=keys, rf=0.0001, **factors(len(keys)))).to_stata(
        workdir / "raw/public/archive_three_factors_daily.dta", write_index=False)


def rebuilt_fixtures(workdir, public):
    """Present the authors' public archive files as the supplied inputs of the rebuilt factors; read-only links."""
    import numpy as np

    (workdir / ".fmbuffer").touch()
    for name in ("logs", "receipts", "quarantine", "work", "results"):
        (workdir / name).mkdir()
    (workdir / "raw").mkdir()
    (workdir / "raw/public").mkdir()
    for path in public.iterdir():
        (workdir / "raw/public" / path.name).symlink_to(path.resolve())
    folder = workdir / tables.REBUILT_INPUTS
    folder.mkdir(parents=True)
    for name, source in tables.AUTHOR_FILES["archive"].items():
        (folder / name).symlink_to((workdir / source).resolve())
    months = pd.read_stata(public / "archive_factors.dta", columns=["yyyymm"]).yyyymm.dropna().unique()
    pd.DataFrame(dict(yyyymm=months, imom2=np.random.default_rng(3).normal(size=len(months)))).to_stata(
        folder / "ff49_industry_momentum.dta", write_index=False)
    (folder / "ff49_industry_momentum.dta").chmod(0o444)


def run_dependency_order(names, specs, release, workdir, width=8):
    """Execute the named tasks with the real sandbox, each as soon as its parents inside the selection are done."""
    from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait

    done, active, pending = set(), {}, list(names)
    with ThreadPoolExecutor(max_workers=width) as pool:
        while pending or active:
            for name in list(pending):
                if set(specs[name]["parents"]) & set(names) <= done and len(active) < width:
                    pending.remove(name)
                    active[pool.submit(execute, task_for(name, specs[name]), release, workdir,
                                       dict(memory_mib=8192, cpus=1, minutes=120), {})] = name
            finished, _ = wait(active, return_when=FIRST_COMPLETED)
            for future in finished:
                name = active.pop(future)
                future.result()
                receipt = json.loads((workdir / "receipts" / f"{name}.json").read_text())
                if receipt["exit_status"] or set(receipt["outputs"]) != set(specs[name]["outputs"]):
                    raise RuntimeError(f"Replication smoke failed for {name}")
                print(f"{name}: {len(receipt['outputs'])} artifacts, {receipt['elapsed_seconds']:.2f}s", flush=True)
                done.add(name)


def stock_score_fixtures(workdir):
    """Provide small generated inputs for the stock comparison."""
    import numpy as np

    rng = np.random.default_rng(4)
    out = workdir / stock_level.RESULTS
    columns = ("autocov", "crosscov", "autocov_ret", "crosscov_ret", "mom")
    for group in range(1, stock_level.GROUPS + 1):
        frame = pd.DataFrame(rng.normal(size=(10, len(columns))), columns=columns)
        frame = frame.assign(bs=range(group * 10 - 9, group * 10 + 1), sd_mom=2.0)
        read_only(out / f"bootstrap_{group}.csv", frame=frame)
    a = [dict(model=model, method=method, value=0.1) for model in range(1, 6) for method in ("FMB", "Pooled")]
    b = [dict(model=model, term=term, b=0.1, t=2, N=1000, r2=0.05)
         for model in range(1, 7) for term in (("Lret",) if model % 2 else ("Lsret", "Lret_e"))]
    models = [(0, "imom_FF6")] + [(model, regression) for model in range(1, 6)
                                for regression in ("smom_FF5", "smom_FF6_imom", "imom_FF6_smom")]
    regressions = [dict(model=model, regression=regression, alpha=0.5, t=2, r2=0.04) for model, regression in models]
    for name, rows in (("panelA", a), ("panelB", b), ("regressions", regressions)):
        read_only(out / f"{name}.csv", frame=pd.DataFrame(rows))


def prepare_release(base):
    release = base / "package"
    shutil.copytree(ROOT, release, ignore=shutil.ignore_patterns(".git", "__pycache__"))
    register = release / "reference/replication_registers"
    for filename in ("printed_cells.csv", "manuscript_archive.json", "manuscript_stock.json"):
        (register / filename).chmod(0o644)
    (register / "printed_cells.csv").write_text(
        "table,variant,strategy,model,panel,source_line,metric,published_value,tolerance,target,spec\n"
        "2,,1/1,mean,,405,alpha,0.36,0.01,,\n"
        "A7,,,None,C,,alpha,0.36,0.01,imom,FF5\n"
        "A3,,f00:factorret,FF5,,,alpha,0.50,0.01,,\n")
    (register / "manuscript_archive.json").write_text(json.dumps([
        dict(claim="Core historical comparison", source="summary", where={"table": "core_tables"},
             field="class_p_within_tolerance", manuscript_value=1),
        dict(claim="Expanding curve", source="curves", where={"variant": "expanding", "nofactors": 3},
             field="imom_talpha_net1", manuscript_value=0.983, decimals=3),
    ]))
    (register / "manuscript_models.json").chmod(0o644)
    (register / "manuscript_models.json").write_text(json.dumps([
        dict(claim="Stated strategy model sample", source="a6", where={"model": "stated", "metric": "n"},
             field="computed_value", manuscript_value=40),
    ]))
    (register / "manuscript_decomposition.json").chmod(0o644)
    (register / "manuscript_decomposition.json").write_text(json.dumps([
        dict(claim="Bootstrap draw count", source="decomposition",
             where={"rule": "bootstrap_standard_error", "model": "Factors", "metric": "total"},
             field="draws", manuscript_value=2),
    ]))
    (register / "manuscript_stock.json").write_text(json.dumps([
        dict(claim="Stock comparisons", source="stock", where={"item": "12"}, method="rows", manuscript_value=40),
    ]))
    for path in sorted(release.rglob("*"), reverse=True):
        path.chmod(0o555 if path.is_dir() else 0o444)
    release.chmod(0o555)
    return release


def task_for(name, spec):
    record = {key: tuple(value) if isinstance(value, list) else value for key, value in spec.items()}
    return Task(name, **record)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--stata", action="store_true", help="Also run the stock-level Stata commands on generated stocks (needs Stata)")
    parser.add_argument("--public", type=Path, help="With --stata: the public input folder of a run directory; runs the rebuilt-factor Stata commands on it")
    args = parser.parse_args()
    if args.public and not args.stata:
        parser.error("--public requires --stata")
    base = Path(tempfile.mkdtemp(prefix="replication.", dir=args.directory.resolve()))
    workdir = base / "run"
    workdir.mkdir()
    fixtures(workdir)
    if args.stata:
        stata.locate()
        stock_fixtures_stata(workdir)
    else:
        stock_fixtures(workdir)
        stock_score_fixtures(workdir)
    release = prepare_release(base)
    archive, rebuilt = contract.blocks("archive"), contract.blocks("rebuilt")
    stock = {name: spec for name, spec in contract.stock_blocks().items()
             if args.stata or name.startswith("stock_inputs_") or name == "stock_level"}
    simulated = contract.simulation_blocks()
    for spec in simulated.values():
        if spec["args"][0] in ("simulate", "variance"):
            spec["args"] += ["--draws", "2"]
    runnable = {"replication_inputs": archive["replication_inputs"], "rebuilt_monthly_factors": rebuilt["rebuilt_monthly_factors"],
                "original_tables_archive": archive["original_tables_archive"],
                "original_tables_rebuilt": rebuilt["original_tables_rebuilt"],
                "archive_replication": archive["archive_replication"],
                "replication_cells_archive": archive["replication_cells_archive"],
                "replication_cells_rebuilt": rebuilt["replication_cells_rebuilt"],
                "replication_cells_rolling_components": archive["replication_cells_rolling_components"],
                "archive_decomposition": dict(archive["archive_decomposition"], args=["--draws", "2"]),
                "archive_model_variants": archive["archive_model_variants"],
                **stock, **simulated, **contract.manuscript_blocks()}
    for name, spec in runnable.items():
        task = task_for(name, spec)
        execute(task, release, workdir, dict(memory_mib=4096, cpus=1, minutes=5), {})
        receipt = json.loads((workdir / "receipts" / f"{name}.json").read_text())
        if receipt["exit_status"] or set(receipt["outputs"]) != set(task.outputs):
            raise RuntimeError(f"Replication smoke failed for {name}")
        print(f"{name}: {len(receipt['outputs'])} artifacts, {receipt['elapsed_seconds']:.2f}s", flush=True)
    rebuilt_names = []
    if args.public:
        rebuilt_run = base / "run_rebuilt"
        rebuilt_run.mkdir()
        rebuilt_fixtures(rebuilt_run, args.public)
        specs = dict(contract.blocks("rebuilt"))
        specs["replication_inputs"] = contract.blocks("archive")["replication_inputs"]
        execute(task_for("replication_inputs", specs["replication_inputs"]), release, rebuilt_run, dict(memory_mib=4096, cpus=1, minutes=5), {})
        rebuilt_names = [name for name, spec in specs.items() if name.startswith("rebuilt_") and spec["entry"] == "fmbuffer.replication.tables"]
        run_dependency_order(rebuilt_names, specs, release, rebuilt_run)
    stacked = pd.read_csv(workdir / "results/tables_archive.csv")
    assert set(stacked.block) == {"monthly", "pc", "beta_1", "beta_2", "beta_3"}, set(stacked.block)
    simulation = pd.read_csv(workdir / contract.simulation.RESULT)
    assert len(simulation) == 36 and simulation.published_value.notna().sum() == 30
    assert simulation.draws.eq(8).all() and simulation.monte_carlo_se.notna().all()
    tasks = load_tasks(release)
    not_run = []
    for task in tasks.values():
        if task.entry.startswith("fmbuffer.replication.") and task.name not in runnable and task.name not in rebuilt_names:
            reason = ("requires Stata; run with --stata (stock level) or --stata --public (rebuilt factors); the archive commands run in the full replication" if task.kind == "compute" else "requires estimation outputs")
            not_run.append(f"{task.name}: {task.entry} {' '.join(task.args)} ({reason})")
    try:
        found = stata.locate()
    except stata.StataUnavailable:
        found = "none found"
    print(f"Stata on this machine: {found}")
    print("Commands requiring a licensed run or its estimation outputs:")
    for line in not_run:
        print("  " + line)
    print(f"{len(runnable) + len(rebuilt_names)} commands executed in the sandbox, {len(not_run)} listed for a human to read", flush=True)


if __name__ == "__main__":
    main()
