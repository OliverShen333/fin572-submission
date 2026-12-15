"""Submit topologically ready task groups as bounded Slurm arrays."""
import shlex
import subprocess
import sys
import time

from .receipts import current, publish_json


def accounting(ids, command="sacct"):
    if not ids:
        return {}
    jobs = ",".join(sorted({value.split("_")[0] for value in ids}))
    if command == "squeue":
        args = ["squeue", "-h", "-r", "-j", jobs, "-o", "%i|%T"]
    else:
        args = ["sacct", "-X", "-n", "-P", "-j", jobs, "-o", "JobID,State"]
    result = subprocess.run(args, capture_output=True, text=True)
    if result.returncode:
        return {}
    return dict(line.strip().split("|", 1) for line in result.stdout.splitlines() if "|" in line)


def resources_key(resources):
    return tuple(resources[key] for key in ("cpus", "memory_mib", "minutes"))


def submit(batch, tasks, jobs, resources, root, workdir, limits):
    cpus, memory, minutes = resources
    width = len(batch)
    concurrency = min(width, limits["array_running"])
    declaration = workdir / "logs" / ("dispatch." + batch[0] + ".json")
    publish_json(declaration, batch)
    args = [
        "sbatch", "--parsable", "--kill-on-invalid-dep=yes",
        f"--array=0-{width-1}%{concurrency}",
        f"--job-name={batch[0]}", f"--cpus-per-task={cpus}", f"--mem={memory}M", f"--time={minutes}",
        f"--output={workdir / 'logs' / (batch[0] + '.slurm.%A_%a')}",
    ]
    # The controller submits only after validating every parent receipt.
    # Completed allocations can already be absent from the scheduler.
    worker = [sys.executable, "-m", "fmbuffer.runner.driver", "--root", str(root),
              "--workdir", str(workdir), "--array-spec", str(declaration)]
    args.extend(["--wrap", shlex.join(worker)])
    return subprocess.check_output(args, text=True).strip().split(";")[0]


def groups(ready, choose_resources, max_running, limits, occupied):
    grouped = {}
    count, cpus = occupied
    for name in ready:
        spec = resources_key(choose_resources(name))
        if spec[0] > limits["total_cpus"]:
            raise ValueError(f"{name} exceeds available CPUs")
        if count >= max_running or cpus + spec[0] > limits["total_cpus"]:
            continue
        batch = grouped.setdefault(spec, [])
        if len(batch) >= limits["array_width"]:
            continue
        batch.append(name)
        count += 1
        cpus += spec[0]
    return grouped


def run(tasks, root, workdir, choose_resources, limits, max_running):
    jobs = {}
    active = {}
    successful = set()
    pending = dict(tasks)
    unseen = {}
    completed = {}
    ledger = workdir / "logs/jobs.json"
    publish_json(ledger, {})
    try:
        while pending or active:
            for name, task in list(pending.items()):
                if set(task.parents).intersection(tasks) <= successful and current(task, root, workdir):
                    successful.add(name)
                    del pending[name]
            ready = [name for name, task in pending.items() if set(task.parents).intersection(tasks) <= successful]
            occupied = (len(active), sum(value[1] for value in active.values()))
            for resources, batch in groups(ready, choose_resources, max_running, limits, occupied).items():
                job_id = submit(batch, tasks, jobs, resources, root, workdir, limits)
                for position, name in enumerate(batch):
                    element = f"{job_id}_{position}"
                    jobs[name] = element
                    active[element] = (name, resources[0])
                    del pending[name]
                publish_json(ledger, jobs)
            if not active:
                if pending:
                    raise RuntimeError("No eligible tasks fit the Slurm resource limits")
                break
            queued = accounting(active, "squeue")
            states = accounting(active)
            for job, (name, _) in list(active.items()):
                state = states.get(job, "").split()
                status = state[0].rstrip("+") if state else ""
                if status == "COMPLETED":
                    if not current(tasks[name], root, workdir):
                        elapsed = time.monotonic() - completed.setdefault(job, time.monotonic())
                        if elapsed >= 90:
                            raise RuntimeError(f"Invalid receipt for {name}, job {job} after receipt visibility wait")
                        continue
                    successful.add(name)
                    del active[job]
                elif status in {"FAILED", "CANCELLED", "TIMEOUT", "OUT_OF_MEMORY", "NODE_FAIL", "DEPENDENCY", "BOOT_FAIL", "PREEMPTED", "DEADLINE"}:
                    raise RuntimeError(f"{name} job {job}: {status}")
                elif job not in queued and not status:
                    if current(tasks[name], root, workdir):
                        successful.add(name)
                        del active[job]
                    elif time.monotonic() - unseen.setdefault(job, time.monotonic()) > 90:
                        raise RuntimeError(f"{name} job {job} has no accounting record or receipt")
                else:
                    unseen.pop(job, None)
            if active:
                time.sleep(5)
    except BaseException:
        if active:
            subprocess.run(["scancel", *active], check=False)
        raise
