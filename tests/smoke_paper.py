"""Exercise every paper command with provided read-only inputs through the task sandbox."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import shutil
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fmbuffer.runner.contracts import load_tasks  # noqa: E402
from fmbuffer.runner.execute import execute  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--inputs", type=Path, required=True)
    args = parser.parse_args()
    base = Path(tempfile.mkdtemp(prefix="paper.", dir=args.directory))
    root, run = base / "package", base / "run"
    shutil.copytree(ROOT, root, ignore=shutil.ignore_patterns(".git", "__pycache__"))
    for name in ("work", "results", "paper_build", "receipts", "logs", "quarantine"):
        (run / name).mkdir(parents=True)
    tasks = load_tasks(root)
    names = (*("paper_noise_"+letter for letter in "abcdefgh"), "paper_tables_figures", "paper_figures", "paper_numbers", "compare", "paper_pdf")
    outputs = {name for key in names for name in tasks[key].outputs}
    for key in names:
        for name in tasks[key].inputs:
            if name.startswith("reference/") or name in outputs:
                continue
            source = args.inputs / name
            if not source.is_file():
                raise ValueError(f"Smoke input unavailable: {name}")
            destination = run / name
            destination.parent.mkdir(parents=True, exist_ok=True)
            if not destination.exists():
                destination.symlink_to(source.resolve())
    for path in sorted(root.rglob("*"), reverse=True):
        path.chmod(0o555 if path.is_dir() else 0o444)
    root.chmod(0o555)
    observed = []
    def run_command(key):
        execute(tasks[key], root, run, dict(cpus=1, memory_mib=4096, minutes=15), {})
        return dict(command=key, entry=tasks[key].entry, arguments=list(tasks[key].args), outcome="executed")
    with ThreadPoolExecutor(max_workers=8) as pool:
        observed.extend(pool.map(run_command, names[:8]))
    for key in names[8:]:
        observed.append(run_command(key))
    print(json.dumps(dict(directory=str(base), commands=observed), indent=2), flush=True)


if __name__ == "__main__":
    main()
