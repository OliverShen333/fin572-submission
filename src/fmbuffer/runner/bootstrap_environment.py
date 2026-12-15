"""Create the Python environment of a run directory from requirements.txt (needs network access)."""
import argparse
import fcntl
import os
from pathlib import Path
import subprocess
import sys
import venv

from .preflight import MARKER, prepare
from .receipts import digest
from .storage import guard


def main():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--workdir", type=Path, required=True)
    parser.add_argument("--status", action="store_true")
    args, _ = parser.parse_known_args()
    root, workdir = args.root.resolve(), args.workdir.resolve()
    if sys.version_info[:2] != (3, 9):
        raise RuntimeError(f"Python 3.9 is required; this is {sys.version_info[0]}.{sys.version_info[1]}. Run with a Python 3.9 interpreter or set FMBUFFER_PYTHON to one")
    environment = workdir / "environment"
    interpreter = environment / "bin/python"
    if args.status:
        if not (workdir / MARKER).is_file() or not interpreter.is_file():
            raise RuntimeError(f"No Python environment in {workdir}. Run the launcher once without --status, or set FMBUFFER_PYTHON to a prepared environment")
        print(interpreter)
        return
    if os.getenv("SLURM_JOB_ID"):
        raise RuntimeError("The Python environment is created with network access. Run the launcher on a login node or any machine with network access first")
    prepare(root, workdir, 1, guard({}))
    if environment.is_symlink():
        raise ValueError(f"Invalid environment path: {environment}")
    requirements = root / "requirements.txt"
    identity = digest(requirements)
    binding = environment / "requirements.sha256"
    with (workdir / "logs/environment.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not interpreter.is_file():
            venv.EnvBuilder(with_pip=True).create(environment)
        if not binding.is_file() or binding.read_text().strip() != identity:
            subprocess.run([str(interpreter), "-m", "pip", "install", "-r", str(requirements)], stdout=sys.stderr, check=True)
            binding.write_text(identity + "\n")
    print(interpreter)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, subprocess.CalledProcessError) as exc:
        sys.exit(str(exc))
