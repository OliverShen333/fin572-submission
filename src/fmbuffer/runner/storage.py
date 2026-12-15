"""Bound allocations by filesystem space and user quota."""
import os
import re
import shutil
import subprocess

GIB = 1 << 30
QUOTA_SECONDS = 60
QUOTA_ATTEMPTS = 3
UNITS = {"": 1 / 1024, "K": 1 / 1024, "M": 1, "G": 1024, "T": 1024**2}


def guard(limits):
    """Storage settings from config/resources.toml; environment variables override them for one run."""
    return dict(
        stop_gib=float(os.getenv("FMBUFFER_QUOTA_STOP_GIB") or limits.get("quota_stop_gib", 0)),
        shared_mount_suffix=os.getenv("FMBUFFER_SHARED_MOUNT_SUFFIX") or limits.get("shared_mount_suffix", ""),
    )


def quota():
    if not shutil.which("quota"):
        return {}
    for attempt in range(QUOTA_ATTEMPTS):
        try:
            result = subprocess.run(["quota", "-s", "-w"], capture_output=True, text=True, timeout=QUOTA_SECONDS)
            break
        except subprocess.TimeoutExpired:
            if attempt == QUOTA_ATTEMPTS - 1:
                raise ValueError("The quota command did not answer; usage cannot be checked")
    usage = {}
    for line in result.stdout.splitlines():
        fields = line.split()
        if len(fields) < 4:
            continue
        values = [re.fullmatch(r"([0-9.]+)([KMGT]?)\*?", field) for field in fields[1:4]]
        if all(values):
            usage[fields[0]] = tuple(float(value[1]) * UNITS[value[2]] / 1024 for value in values)
    return usage


def check_storage(path, needed_gib, stop_gib=0, shared_mount_suffix=""):
    """stop_gib 0 leaves only the filesystem limits; shared_mount_suffix names a mount whose usage is also held below stop_gib."""
    probe = next(p for p in (path, *path.parents) if p.exists())
    free_gib = shutil.disk_usage(probe).free / GIB
    usage = quota()
    if shutil.which("findmnt"):
        filesystem = subprocess.check_output(
            ["findmnt", "-n", "-o", "SOURCE", "-T", str(probe)], text=True
        ).strip()
        if filesystem in usage:
            used, soft, hard = usage[filesystem]
            limits = [limit for limit in (soft, hard, stop_gib) if limit]
            if limits and used >= min(limits):
                raise ValueError(f"Usage on {filesystem} is {used:.1f} GiB. Limit is {min(limits):.1f} GiB.")
            if limits:
                free_gib = min(free_gib, min(limits) - used)
        for mount, (used, _, _) in usage.items():
            if stop_gib and shared_mount_suffix and mount.endswith(shared_mount_suffix) and used >= stop_gib:
                raise ValueError(f"Shared usage is {used:.1f} GiB. Limit is {stop_gib:.1f} GiB.")
    if free_gib < needed_gib:
        raise ValueError(f"{path} needs {needed_gib:.1f} GiB and has {free_gib:.1f} GiB available")
