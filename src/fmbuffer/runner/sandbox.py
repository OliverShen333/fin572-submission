"""Build an isolated mount table from a task's contract."""
import os
from pathlib import Path
import sys

from .receipts import artifact_path


def command(task, root, workdir, workspace, cpus):
    argv = [
        "bwrap", "--die-with-parent", "--unshare-all", "--clearenv",
        "--proc", "/proc", "--dev", "/dev", "--tmpfs", "/runtime",
        "--dir", "/env", "--dir", "/home", "--dir", "/runtime/user",
        "--setenv", "HOME", "/runtime/user", "--setenv", "TMPDIR", "/runtime",
        "--setenv", "PATH", "/usr/bin:/bin", "--setenv", "PYTHONPATH", "/package/src",
        "--setenv", "PYTHONDONTWRITEBYTECODE", "1", "--setenv", "LC_ALL", "C.UTF-8",
    ]
    for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "NUMBA_NUM_THREADS"):
        argv.extend(["--setenv", variable, str(cpus)])
    for location in ("/usr", "/bin", "/lib", "/lib64", "/etc/ld.so.cache", "/etc/ld.so.conf.d"):
        if Path(location).exists():
            argv.extend(["--ro-bind", location, location])
    if task.kind == "paper":
        for location in ("/etc/texlive", "/var/lib/texmf"):
            if Path(location).is_dir():
                argv.extend(["--ro-bind", location, location])
    prefix = Path(os.path.abspath(sys.prefix))
    base = Path(os.path.abspath(sys.base_prefix))
    for location in dict.fromkeys((base, prefix)):
        if location != Path("/usr"):
            argv.extend(["--ro-bind", str(location), str(location)])
    for name in ("src", "config"):
        argv.extend(["--ro-bind", str(root / name), f"/package/{name}"])
    if task.kind == "paper":
        argv.extend(["--ro-bind", str(root / "paper"), "/package/paper"])
    argv.extend(["--bind", str(workspace), "/job"])
    for name in task.inputs:
        source = artifact_path(root, workdir, name).resolve(strict=True)
        alias = f"/job/{name}"
        argv.extend(["--ro-bind", str(source), alias])
    argv.extend([
        "--chdir", "/job", "--",
        "strace", "-f", "-qq", "-s", "4096", "-e", "trace=%file", "-o", "/job/.file_access",
        os.path.abspath(sys.executable), "-m", task.entry, "--root", "/package", *task.args,
    ])
    return argv
