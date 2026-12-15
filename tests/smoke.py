"""Run every compute command against generated read-only inputs."""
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

from fmbuffer.runner.contracts import Task, load_tasks, requirements
from fmbuffer.runner.execute import execute
from fmbuffer.runner.receipts import digest

ROOT = Path(__file__).resolve().parents[1]


def fixture(path, frame):
    frame.to_csv(path, index=False)
    path.chmod(0o444)


def prepare(root, workdir):
    config = root / "config/analysis_settings.toml"
    text = config.read_text()
    replacements = {
        "sample_start": 199701, "training_start": 199803, "alternate_training_start": 199806,
        "training_end": 199912, "validation_start": 200001, "validation_end": 200112,
        "evaluation_start": 200201, "evaluation_end": 200212,
        "bootstrap_draws": 4, "counterfactual_draws": 3,
    }
    for name, value in replacements.items():
        text = "\n".join(f"{name} = {value}" if line.startswith(f"{name} = ") else line for line in text.splitlines()) + "\n"
    config.write_text(text)
    (root / "config/analysis_settings.sha256").write_text(digest(config) + "\n")

    (workdir / "work").mkdir(parents=True)
    (workdir / ".fmbuffer").touch()
    rng = np.random.default_rng(1)
    periods = pd.period_range("199701", "200212", freq="M")
    keys = periods.year*100+periods.month
    factors = ["marketbeta", "idiosyncraticvol", *[f"factor_{i:02}" for i in range(41)]]
    panel = pd.MultiIndex.from_product([keys, factors], names=["yyyymm", "factor"]).to_frame(index=False)
    panel["standard_return"] = rng.normal(0, .03, len(panel))
    panel["industry_neutral_return"] = rng.normal(0, .025, len(panel))
    panel["pool43"] = True
    panel["pool40"] = panel.factor.isin(factors[:40])
    panel["pool37_neutral"] = panel.factor.isin(factors[:37])
    panel["pool37_prior"] = panel.factor.isin(factors[6:])
    for source in ("rebuilt", "archive"):
        sample = panel.copy()
        if source == "archive":
            sample.standard_return += rng.normal(0, .004, len(panel))
        fixture(workdir / f"work/{source}_training_panel.csv.gz", sample.loc[sample.yyyymm <= 199912])
        fixture(workdir / f"work/{source}_validation_panel.csv.gz",
                sample.loc[sample.yyyymm.between(200001, 200112)])
    fixture(workdir / "work/rebuilt_evaluation_panel.csv.gz", panel)
    industry = pd.MultiIndex.from_product([keys, range(1, 21)], names=["yyyymm", "industry"]).to_frame(index=False)
    industry["return"] = rng.normal(0, .04, len(industry))
    fixture(workdir / "work/industry_returns.csv.gz", industry)
    bench = pd.DataFrame(rng.normal(0, .03, (len(keys), 6)), columns=["mktrf", "smb", "hml", "rmw", "cma", "umd"])
    bench["rf"] = rng.normal(0, .003, len(keys))
    dates = periods.to_timestamp(how="end").normalize()
    five = ["mktrf", "smb", "hml", "rmw", "cma", "rf"]
    public = workdir / "raw/public"
    public.mkdir(parents=True)
    wrds = workdir / "raw/wrds/benchmarks"
    wrds.mkdir(parents=True)
    for name, fields, wrds_name in (("five", five, "ff5_monthly"), ("momentum", ["umd"], "ff3_mom_monthly")):
        source = public / f"ff_benchmark_{name}.zip"
        with ZipFile(source, "w") as archive:
            archive.writestr("benchmark.csv", (100*bench[fields]).assign(
                yyyymm=keys).set_index("yyyymm").to_csv(header=False))
        source.chmod(0o444)
        fixture(wrds / f"{wrds_name}.csv.gz", bench[fields].assign(date=dates))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--max-running", type=int, default=1)
    args = parser.parse_args()
    base = Path(tempfile.mkdtemp(prefix="compute.", dir=args.directory))
    release = base / "package"
    workdir = base / "run"
    shutil.copytree(ROOT, release, ignore=shutil.ignore_patterns(".git", "__pycache__"))
    prepare(release, workdir)
    sentinel = base / "private.csv"
    sentinel.write_text("concealed")
    probe = release / "src/fmbuffer/probe.py"
    probe.write_text(
        "from pathlib import Path\n"
        "assert len(Path('/proc/net/route').read_text().splitlines()) == 1\n"
        "inaccessible = " + repr([str(sentinel), "/job/reference/fixture.csv"]) + "\n"
        "for filename in inaccessible:\n"
        "    assert not Path(filename).is_file(), filename\n"
        "for filename in ('work/rebuilt_training_panel.csv.gz', '/package/src/fmbuffer/probe.py'):\n"
        "    try:\n"
        "        Path(filename).write_text('change')\n"
        "    except OSError:\n"
        "        continue\n"
        "    raise AssertionError(filename)\n"
        "Path('results/probe.txt').write_text('isolated')\n"
    )
    (release / "reference/fixture.csv").write_text("concealed")
    for path in sorted(release.rglob("*"), reverse=True):
        path.chmod(0o555 if path.is_dir() or path.name == "run_all.sh" else 0o444)
    release.chmod(0o555)

    tasks = load_tasks(release)
    # Factor, replication and paper commands have their own smoke runs; gated tasks need switches this run does not set.
    families = {"buffer", "data", "oos"}
    compute = [task for task in tasks.values()
               if task.kind == "compute" and not requirements(task) and task.entry.split(".")[1] in families]
    names = [task.name for task in compute]
    specs = [(task.entry, task.args) for task in compute]
    if len(set(specs)) != len(specs):
        raise RuntimeError("Smoke commands must exercise each distinct task invocation")
    reduced = []
    for task in tasks.values():
        reduced.append(f"[tasks.{task.name}]")
        record = task._asdict()
        record.pop("name")
        supplied = task.kind in {"acquire", "boundary"} or (task.kind == "compute" and task.entry.startswith("fmbuffer.factors."))
        if supplied:
            record.update(kind="boundary", entry="", args=[])
        for key, value in record.items():
            reduced.append(f"{key} = {json.dumps(value)}")
        if supplied:
            for name in task.outputs:
                path = workdir / name
                if not path.exists():
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_text("boundary fixture\n")
                    path.chmod(0o444)
    stage_file = release / "config/stages.toml"
    stage_file.chmod(0o644)
    stage_file.write_text("\n".join(reduced) + "\n")
    stage_file.chmod(0o444)
    subprocess.run(
        [sys.executable, "-m", "fmbuffer.runner.driver", "--root", str(release), "--status",
         "--workdir", str(workdir), "--only", "buffer_training"],
        cwd=release, env={**os.environ, "PYTHONPATH": str(release / "src")}, check=True,
    )
    env = {**os.environ, "PYTHONPATH": str(release / "src"), "PYTHONDONTWRITEBYTECODE": "1"}
    python = str(Path(sys.executable).absolute())
    env["FMBUFFER_PYTHON"] = python
    command = [str(release / "run_all.sh"), "--workdir", str(workdir), "--local", "--skip-stata",
               "--max-running", str(args.max_running), "--only", ",".join(names)]
    subprocess.run(command, cwd=release, check=True, env=env)
    probe_task = Task("isolation_check", "compute", "fmbuffer.probe", (),
                      ("work/rebuilt_training_panel.csv.gz",), ("results/probe.txt",), ())
    execute(probe_task, release, workdir, dict(memory_mib=1024, cpus=1, minutes=1), {})
    assert (workdir / "results/probe.txt").read_text() == "isolated"
    assert sentinel.read_text() == "concealed"
    print("Sandbox denied access to private files, reference files and read-only inputs", flush=True)
    receipts_before = {}
    for task in compute:
        receipt = workdir / "receipts" / f"{task.name}.json"
        record = json.loads(receipt.read_text())
        if record["exit_status"] or set(record["outputs"]) != set(task.outputs):
            raise RuntimeError(f"Compute smoke failed for {task.name}")
        receipts_before[task.name] = receipt.stat().st_mtime_ns
        print(f"{task.name}: {len(record['outputs'])} artifacts, {record['elapsed_seconds']:.2f}s", flush=True)
    subprocess.run(command, cwd=release, check=True, env=env)
    for name, mtime in receipts_before.items():
        if (workdir / "receipts" / f"{name}.json").stat().st_mtime_ns != mtime:
            raise RuntimeError(f"Resume changed the receipt for {name}")
    print(f"{len(compute)} compute invocations and receipt reuse verified in {workdir}", flush=True)


if __name__ == "__main__":
    main()
