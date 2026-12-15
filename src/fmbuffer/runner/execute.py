"""Dispatch one task, verify its binding and publish declared artifacts."""
from importlib import metadata
import os
from pathlib import Path
import resource
import shutil
import signal
import subprocess
import sys
import tempfile
import time

from .receipts import binding, current, digest, output_path, publish_json
from .sandbox import command
from .storage import check_storage
from .trace import check_trace


def execute(task, root, workdir, resources, storage_guard, login_options=()):
    if task.kind == "boundary":
        missing = [name for name in task.outputs if not (workdir / name).is_file()]
        if missing:
            raise ValueError(f"{task.name} requires artifacts: {', '.join(missing)}")
        return
    slurm = "SLURM_JOB_ID" in os.environ
    if slurm:
        check_storage(workdir, 0, **storage_guard)
    if current(task, root, workdir):
        return
    started = time.monotonic()
    inputs = binding(task, root, workdir)
    log_path = workdir / "logs" / f"{task.name}.log"
    receipt_path = workdir / "receipts" / f"{task.name}.json"
    job_id = os.getenv("SLURM_JOB_ID", "")
    workspace = None
    outputs = {}
    progress = workdir / "logs" / f"{task.name}.active"
    publish_json(progress, {"pid": os.getpid()})
    error = ""
    try:
        if task.kind == "acquire":
            args = [sys.executable, "-m", task.entry, "--root", str(root), *task.args, *login_options]
            cwd = workdir
        else:
            workspace = Path(tempfile.mkdtemp(prefix=f"{task.name}.", dir=workdir / "work"))
            for name in (*task.inputs, *task.outputs):
                path = workspace / name
                path.parent.mkdir(parents=True, exist_ok=True)
                if name in task.inputs:
                    path.touch()
            args = command(task, root, workdir, workspace, resources["cpus"])
            cwd = workspace
        with log_path.open("a") as log:
            limit = resources["memory_mib"] * (1 << 20)

            def prepare_child():
                os.setsid()
                if not (slurm or task.kind == "acquire"):
                    resource.setrlimit(resource.RLIMIT_AS, (limit, limit))

            process = subprocess.Popen(
                args, cwd=cwd, stdout=log, stderr=subprocess.STDOUT, preexec_fn=prepare_child,
            )
            try:
                status = process.wait(timeout=resources["minutes"] * 60)
            except BaseException:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
                raise
            if status:
                raise RuntimeError(f"Exit {status}. See {log_path}")
        if workspace:
            check_trace(workspace / ".file_access", task)
            files = {str(p.relative_to(workspace)) for p in workspace.rglob("*") if p.is_file() or p.is_symlink()}
            expected = set(task.inputs) | set(task.outputs) | {".file_access"}
            if files != expected:
                raise RuntimeError(f"Artifact contract differs. Missing {expected - files}. Extra {files - expected}.")
            for name in task.outputs:
                if (workspace / name).is_symlink():
                    raise RuntimeError(f"Output is a symbolic link: {name}")
            if binding(task, root, workdir) != inputs:
                raise RuntimeError("Task inputs or sources changed during execution")
            for name in task.outputs:
                dest = output_path(workdir, name)
                dest.parent.mkdir(parents=True, exist_ok=True)
                (workspace / name).replace(dest)
            (workspace / ".file_access").replace(workdir / "logs" / f"{task.name}.trace")
            shutil.rmtree(workspace)
            workspace = None
        outputs = {name: digest(workdir / name) for name in task.outputs}
        if slurm:
            check_storage(workdir, 0, **storage_guard)
    except BaseException as exc:
        error = str(exc)
        if workspace is not None:
            folder = workdir / "quarantine" / task.name
            folder.mkdir(exist_ok=True)
            workspace.replace(folder / workspace.name)
        if slurm:
            check_storage(workdir, 0, **storage_guard)
        raise
    finally:
        progress.unlink(missing_ok=True)
        publish_json(receipt_path, {
            "binding": inputs, "outputs": outputs, "exit_status": int(bool(error)),
            "elapsed_seconds": time.monotonic() - started,
            "max_rss_kib": resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss,
            "libraries": {dist.metadata["Name"]: dist.version for dist in metadata.distributions()},
            "job_id": job_id, "error": error,
        })
