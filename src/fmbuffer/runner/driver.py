"""Launcher of the reproduction: prepares a run directory, plans the task graph and runs the tasks (also the task worker)."""
import argparse
import fcntl
import functools
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import tomli

from . import local_executor, slurm
from .contracts import load_tasks, plan, requirements
from .execute import execute
from .preflight import MARKER, acquisition_space, check_environment, check_wrds_access, package_checks, prepare
from .storage import guard


def parse():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True, help=argparse.SUPPRESS)
    parser.add_argument("--task", help=argparse.SUPPRESS)
    parser.add_argument("--array-spec", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--workdir", type=Path, required=True, help="Run directory; it holds raw data, work files, results and receipts")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--local", action="store_true", help="Run tasks as processes on this machine instead of submitting them to Slurm")
    mode.add_argument("--slurm", action="store_true", help="Submit tasks as Slurm arrays (the default)")
    parser.add_argument("--detach", action="store_true", help="Run the controller in the background and return at once")
    parser.add_argument("--status", action="store_true", help="Print the state of each task of the run directory and exit")
    parser.add_argument("--only", help="Comma-separated task targets; their parents are added")
    parser.add_argument("--max-running", type=int, help="Tasks running at the same time (default: max_running in config/resources.toml)")
    parser.add_argument("--skip-stata", action="store_true", help="Omit the tasks that need Stata and everything that depends on them")
    parser.add_argument("--with-stock-level", action="store_true", help="Include the stock-level tasks (Stata, large daily files)")
    parser.add_argument("--with-optional", action="store_true", help="Allow optional evidence named through --only")
    parser.add_argument("--wrds-user", help="WRDS user name (default: WRDS_USERNAME or PGUSER)")
    parser.add_argument("--verify-raw", action="store_true", help="Verify supplied WRDS exports against config/wrds_manifest.csv instead of downloading")
    args = parser.parse_args()
    if args.with_optional and not args.only:
        parser.error("--with-optional requires explicit targets in --only")
    return args


def active_process(path):
    try:
        os.kill(json.loads(path.read_text())["pid"], 0)
    except (OSError, ValueError, KeyError):
        return False
    return True


def status(tasks, workdir):
    if not (workdir / MARKER).is_file():
        raise ValueError(f"{workdir} has no {MARKER} marker, so it is not a run directory of this package. Pass the directory that the run was started with")
    ledger = workdir / "logs/jobs.json"
    jobs = json.loads(ledger.read_text()) if ledger.is_file() else {}
    queued = slurm.accounting(jobs.values(), "squeue") if jobs else {}
    totals = dict(queued=0, running=0, done=0, failed=0, waiting=0)
    for name in tasks:
        path = workdir / "receipts" / f"{name}.json"
        state = queued.get(jobs.get(name))
        if state:
            label = "running" if state == "RUNNING" else "queued"
        elif active_process(workdir / "logs" / f"{name}.active"):
            label = "running"
        elif path.is_file():
            label = "failed" if json.loads(path.read_text())["exit_status"] else "done"
        else:
            label = "waiting"
        totals[label] += 1
        print(f"{name:<32} {label}")
    print(" ".join(f"{key}={value}" for key, value in totals.items()))


def main():
    args = parse()
    root, workdir = args.root.resolve(), args.workdir.resolve()
    package_checks(root)
    tasks = load_tasks(root)
    with (root / "config/resources.toml").open("rb") as stream:
        resources = tomli.load(stream)
    limits = resources["limits"]
    choose = functools.partial(task_resources, resources)
    if args.task or args.array_spec:
        name = args.task or json.loads(args.array_spec.read_text())[int(os.environ["SLURM_ARRAY_TASK_ID"])]
        execute(tasks[name], root, workdir, choose(name), guard(limits))
        return
    targets = args.only.split(",") if args.only else tasks
    selected = plan(tasks, targets, args.skip_stata, args.with_stock_level, include_optional=args.with_optional)
    if args.only and not args.with_optional:
        optional_plan = plan(tasks, targets, args.skip_stata, args.with_stock_level, include_optional=True)
        omitted = [target for target in targets if target in optional_plan and target not in selected]
        if omitted:
            raise ValueError(f"Use --with-optional to select {', '.join(omitted)}.")
    if args.status:
        status(selected, workdir)
        return
    check_environment(root)
    enabled = {gate for task in selected.values() for gate in requirements(task)}
    if "stata" in enabled and not any(shutil.which(name) for name in ("stata", "stata-se", "stata-mp")):
        raise RuntimeError("Stata is required for the selected tasks but was not found on PATH. Put Stata 18 on PATH, or use --skip-stata to omit these tasks")
    workers = args.max_running if args.max_running is not None else limits["max_running"]
    cap = min(limits[key] for key in ("max_running", "submit_limit", "array_width", "array_running"))
    if not 1 <= workers <= cap:
        raise ValueError(f"--max-running must be between 1 and {cap}")
    for tool in ("bwrap", "strace"):
        if any(task.kind in {"compute", "compare", "paper"} for task in selected.values()) and not shutil.which(tool):
            raise RuntimeError(f"{tool} was not found on PATH. Compute tasks run in a sandbox that needs bwrap and strace")
    if not args.local and any(task.kind in {"compute", "compare", "paper"} for task in selected.values()):
        for name in ("sbatch", "sacct", "squeue", "scancel"):
            if not shutil.which(name):
                raise RuntimeError(f"{name} was not found on PATH. Slurm is the default executor; use --local to run on this machine")
    needs = limits["stock_workspace_gib" if args.with_stock_level else "workspace_gib"]
    download_space = acquisition_space(root, workdir, selected)
    prepare(root, workdir, download_space + (needs if not args.only else 0), guard(limits))
    check_wrds_access(root, workdir, selected, args.wrds_user or os.getenv("WRDS_USERNAME") or os.getenv("PGUSER"))
    inherited = os.environ.pop("FMBUFFER_LOCK", "")
    descriptor = os.fdopen(int(inherited), "a") if inherited else (workdir / "logs/driver.lock").open("a")
    with descriptor as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.detach:
            command = [sys.executable, "-m", __spec__.name, *[arg for arg in sys.argv[1:] if arg != "--detach"]]
            with (workdir / "logs/controller.log").open("a") as log:
                child = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=log, stderr=log,
                                         preexec_fn=os.setsid,
                                         env={**os.environ, "FMBUFFER_LOCK": str(lock.fileno())},
                                         pass_fds=(lock.fileno(),))
            print(f"Controller PID {child.pid}")
            return
        launch(args, selected, root, workdir, choose, limits, workers)


def launch(args, selected, root, workdir, choose, limits, workers):
    compute = {}
    for name, task in selected.items():
        if task.kind in {"acquire", "boundary"}:
            options = ()
            if name == "acquire_wrds":
                if args.wrds_user:
                    options += ("--wrds-user", args.wrds_user)
                if args.verify_raw:
                    options += ("--verify-raw",)
            execute(task, root, workdir, choose(name), guard(limits), options)
        else:
            compute[name] = task
    backend = local_executor if args.local else slurm
    backend.run(compute, root, workdir, choose, limits, workers)


def task_resources(resources, name):
    return {**resources["default"], **resources.get(name, {})}


if __name__ == "__main__":
    try:
        main()
    except (KeyError, OSError, RuntimeError, ValueError) as exc:
        sys.exit(str(exc))
