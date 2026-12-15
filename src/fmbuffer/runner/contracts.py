"""Task graph and artifact ownership."""
from functools import lru_cache
from typing import NamedTuple
from pathlib import PurePosixPath
import re

import tomli


class Task(NamedTuple):
    name: str
    kind: str
    entry: str
    args: tuple
    inputs: tuple
    outputs: tuple
    parents: tuple
    gate: str = ""


def requirements(task):
    """All switches required by a task, including compound requirements."""
    return (task.gate,) if isinstance(task.gate, str) and task.gate else tuple(task.gate)


def load_tasks(root):
    with (root / "config/stages.toml").open("rb") as stream:
        records = tomli.load(stream)["tasks"]
    tasks = {}
    for name, record in records.items():
        record = {**record}
        for key in ("args", "inputs", "outputs", "parents"):
            record[key] = tuple(record[key])
        if isinstance(record.get("gate"), list):
            record["gate"] = tuple(record["gate"])
        tasks[name] = Task(name, **record)
    validate(tasks, root)
    return tasks


def validate(tasks, root):
    producers = {}
    descendants = {}
    visiting = set()

    def ancestors(name):
        if name in visiting:
            raise ValueError(f"Cyclic task dependency at {name}")
        if name not in descendants:
            visiting.add(name)
            parents = tasks[name].parents
            if len(parents) != len(set(parents)):
                raise ValueError(f"Repeated parents for {name}")
            reach = {parent: ancestors(parent) for parent in parents}
            for parent, indirect in reach.items():
                redundant = indirect.intersection(parents)
                if redundant:
                    raise ValueError(f"Redundant parents for {name}: {sorted(redundant)} via {parent}")
            descendants[name] = set(parents).union(*reach.values())
            visiting.remove(name)
        return descendants[name]

    for name, task in tasks.items():
        if set(requirements(task)) - {"stata", "stock", "optional"}:
            raise ValueError(f"Invalid task requirements: {name}")
        if not re.fullmatch(r"[a-z][a-z_]*", name):
            raise ValueError(f"Invalid task name: {name}")
        # A boundary task runs nothing: it declares artifacts that the caller supplies (the smoke tests use it to isolate one task family).
        if task.kind not in {"acquire", "compute", "compare", "paper", "boundary"}:
            raise ValueError(f"Invalid task kind: {task.kind}")
        if task.kind != "boundary":
            module = root / "src" / (task.entry.replace(".", "/") + ".py")
            if not task.entry.startswith("fmbuffer.") or not module.is_file():
                raise ValueError(f"Missing task module: {task.entry}")
        for artifact in (*task.inputs, *task.outputs):
            path = PurePosixPath(artifact)
            if len(path.parts) < 2 or path.parts[0] not in {"raw", "work", "results", "paper_build", "reference"} or ".." in path.parts or str(path) != artifact:
                raise ValueError(f"Invalid artifact: {artifact}")
            if path.parts[0] == "reference" and (artifact in task.outputs or task.kind != "compare"):
                raise ValueError(f"Reference access for {name}: {artifact}")
        for artifact in task.outputs:
            if artifact in producers:
                raise ValueError(f"Output has multiple producers: {artifact}")
            producers[artifact] = name

    for name, task in tasks.items():
        dependencies = ancestors(name)
        for artifact in task.inputs:
            if not artifact.startswith("reference/") and producers.get(artifact) not in dependencies:
                raise ValueError(f"Input has no upstream producer for {name}: {artifact}")


def plan(tasks, targets, skip_stata, stock_level, include_optional=False):
    selected = {}
    enabled = {"stata": not skip_stata, "stock": stock_level, "optional": include_optional}

    @lru_cache(maxsize=None)
    def available(name):
        task = tasks[name]
        return all(enabled[gate] for gate in requirements(task)) and all(available(parent) for parent in task.parents)

    def visit(name):
        if name not in selected:
            task = tasks[name]
            for parent in task.parents:
                visit(parent)
            selected[name] = task

    for name in targets:
        if available(name):
            visit(name)
    return selected
