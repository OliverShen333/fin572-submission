"""Validate the package and prepare a distinct run directory."""
from importlib import metadata
import os
import sys

from .storage import GIB, check_storage
from fmbuffer.data.checks import read_manifest, url_for

MARKER = ".fmbuffer"
DIRECTORIES = ("raw", "work", "results", "paper_build", "receipts", "logs", "quarantine")


def package_checks(root):
    from fmbuffer.oos.settings_guard import verify_settings

    verify_settings(root)
    source = root / "src"
    for directory in (source, source / "fmbuffer"):
        modules = {path.stem for path in directory.glob("*.py")}
        packages = {path.name for path in directory.iterdir() if path.is_dir()}
        collisions = modules & packages
        if collisions:
            raise ValueError(f"A module and a package share a name in {directory}: {sorted(collisions)}")


def check_environment(root):
    if sys.version_info[:2] != (3, 9):
        raise RuntimeError(f"Python 3.9 is required; this is {sys.version_info[0]}.{sys.version_info[1]}. Set FMBUFFER_PYTHON to a Python 3.9 interpreter")
    for line in (root / "requirements.txt").read_text().splitlines():
        name, required = line.split("==")
        try:
            installed = metadata.version(name)
        except metadata.PackageNotFoundError:
            raise RuntimeError(f"{name} is not installed. Install the pinned versions with: pip install -r requirements.txt") from None
        if installed != required:
            raise RuntimeError(f"{name} {installed} is installed but requirements.txt pins {required}. Reinstall with: pip install -r requirements.txt")


def prepare(root, workdir, needed_gib, storage_guard):
    if workdir == root or root in workdir.parents or workdir in root.parents:
        raise ValueError("The run directory must be separate from the package directory and must not contain it")
    check_storage(workdir, needed_gib, **storage_guard)
    workdir.mkdir(parents=True, exist_ok=True)
    if (workdir / MARKER).is_symlink() or any(workdir.iterdir()) and not (workdir / MARKER).is_file():
        raise ValueError(f"Unrecognized populated run directory: {workdir}")
    (workdir / MARKER).touch(exist_ok=True)
    for name in DIRECTORIES:
        dest = workdir / name
        if dest.is_symlink():
            raise ValueError(f"Run directory is a symbolic link: {dest}")
        dest.mkdir(exist_ok=True)
        if not os.access(dest, os.W_OK):
            raise ValueError(f"Run directory is unwritable: {dest}")


def acquisition_space(root, workdir, selected):
    total = 0
    for task, manifest, folder in (("acquire_public", "data", "public"), ("acquire_wrds", "wrds", "wrds")):
        if task not in selected or selected[task].kind != "acquire":
            continue
        for record in read_manifest(root / f"config/{manifest}_manifest.csv"):
            if manifest == "data":
                url_for(record)
            elif not (root / "config/wrds_queries" / record["query"]).is_file():
                raise ValueError(f"Missing SQL for {record['file']}")
            path = workdir / "raw" / folder / record["file"]
            if not path.is_file():
                total += int(record["bytes"])
    return total / GIB


def check_wrds_access(root, workdir, selected, username):
    if "acquire_wrds" not in selected or selected["acquire_wrds"].kind != "acquire" or username:
        return
    expected = read_manifest(root / "config/wrds_manifest.csv")
    missing = [row["file"] for row in expected if not (workdir / "raw/wrds" / row["file"]).is_file()]
    if missing:
        raise ValueError(f"WRDS username required for {len(missing)} missing artifacts. First missing export: {missing[0]}")
