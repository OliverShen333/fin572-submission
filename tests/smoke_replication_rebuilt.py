"""Exercise every reconstructed-input command with synthetic read-only extracts."""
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

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))

import smoke_factors as fixture
from fmbuffer.replication_rebuilt import contract
from fmbuffer.runner.contracts import load_tasks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    args = parser.parse_args()
    base = Path(tempfile.mkdtemp(prefix="replication.", dir=args.directory.resolve()))
    release, workdir = base / "package", base / "run"
    shutil.copytree(ROOT, release, ignore=shutil.ignore_patterns(".git", "__pycache__"))
    for name in ("stages.toml", "analysis_settings.toml", "analysis_settings.sha256"):
        (release / "config" / name).chmod(0o644)
    fixture.STOCKS = 240
    fixture.prepare_config(release)
    for name in ("work", "results", "receipts", "logs", "quarantine"):
        (workdir / name).mkdir(parents=True)
    (workdir / ".fmbuffer").touch()
    rng = np.random.default_rng(1)
    fixture.extracts(workdir, rng)
    for path in (workdir / "raw/wrds").rglob("crsp_daily_part_*.csv.gz"):
        table = pd.read_csv(path)
        table["dlyprevcap"] = rng.uniform(100., 1000., len(table))
        path.chmod(0o644)
        fixture.write_csv(path, table)
    public = workdir / "raw/public"
    months = pd.period_range(str(fixture.FIRST_YEAR), str(fixture.LAST_YEAR + 1), freq="M")
    for name, columns in (("ff3_monthly_vintage.zip", 4), ("ff_sample_monthly.zip", 6), ("ff_momentum_monthly_vintage.zip", 1)):
        rows = []
        for month in months:
            market = float(np.sin(month.ordinal) + .2)
            values = [market, .2, .3, .01] if columns == 4 else [market, .2, .3, .4, .5, .01] if columns == 6 else [.1]
            rows.append(",".join(map(str, [month.year * 100 + month.month, *values])))
        with ZipFile(public / name, "w") as archive:
            archive.writestr("data.csv", "benchmark\n" + "\n".join(rows))
        (public / name).chmod(0o444)
    tasks = load_tasks(release)
    specs = contract.blocks(fixture.MONTHS["sample_start"], fixture.MONTHS["validation_end"])
    selected = [task for task in tasks.values() if task.entry.startswith("fmbuffer.factors.")]
    own = [name for name, spec in specs.items() if spec["entry"].startswith("fmbuffer.replication_rebuilt.") or name == "rebuilt_monthly_factors"]
    blocks = []
    for task in [tasks["acquire_public"], tasks["acquire_wrds"], *selected]:
        record = dict(task._asdict())
        record.pop("name")
        if task.kind == "acquire":
            record.update(kind="boundary", entry="", args=[])
            for name in task.outputs:
                path = workdir / name
                if not path.exists():
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_text("unused input\n")
                    path.chmod(0o444)
        blocks.append(f"[tasks.{task.name}]\n" + "\n".join(f"{key} = {json.dumps(value)}" for key, value in record.items()))
    for name in own:
        blocks.append(f"[tasks.{name}]\n" + "\n".join(f"{key} = {json.dumps(value)}" for key, value in specs[name].items()))
    (release / "config/stages.toml").write_text("\n\n".join(blocks) + "\n")
    for path in sorted(release.rglob("*"), reverse=True):
        path.chmod(0o555 if path.is_dir() or path.name == "run_all.sh" else 0o444)
    release.chmod(0o555)
    env = dict(os.environ, PYTHONPATH=str(release / "src"), PYTHONDONTWRITEBYTECODE="1", FMBUFFER_PYTHON=str(Path(sys.executable).absolute()))
    subprocess.run([str(release / "run_all.sh"), "--workdir", str(workdir), "--local", "--skip-stata", "--max-running", "8",
                    "--with-optional", "--only", ",".join(own)], cwd=release, env=env, check=True)
    for name in own:
        receipt = json.loads((workdir / "receipts" / f"{name}.json").read_text())
        if receipt["exit_status"] or set(receipt["outputs"]) != set(specs[name]["outputs"]):
            raise RuntimeError(f"Invalid smoke receipt: {name}")
    for name in ["fmfactors.dta", *contract.estimation.REBUILT_SUPPLIED]:
        frame = pd.read_stata(workdir / "work/replication/rebuilt/inputs" / name)
        print(f"{name}: {len(frame)} rows, {list(frame.columns)}", flush=True)
    print(f"Executed {len(own)} reconstructed-input commands with {len(selected)} factor commands in {workdir}", flush=True)


if __name__ == "__main__":
    main()
