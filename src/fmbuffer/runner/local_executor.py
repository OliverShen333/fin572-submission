"""Local process pool with dependency and CPU limits."""
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait

from .execute import execute
from .storage import guard


def run(tasks, root, workdir, choose_resources, limits, max_running):
    completed = set()
    pending = dict(tasks)
    active = {}
    with ProcessPoolExecutor(max_workers=max_running) as pool:
        while pending or active:
            occupied = sum(cpus for _, cpus in active.values())
            for name, task in list(pending.items()):
                if (set(task.parents) & tasks.keys()) - completed:
                    continue
                resources = choose_resources(name)
                cpus = resources["cpus"]
                if len(active) >= max_running or occupied + cpus > limits["total_cpus"]:
                    continue
                future = pool.submit(execute, task, root, workdir, resources, guard(limits))
                active[future] = (name, cpus)
                occupied += cpus
                del pending[name]
            if not active:
                if pending:
                    raise ValueError("Tasks exceed the available CPU limit")
                break
            finished, _ = wait(active, return_when=FIRST_COMPLETED)
            for future in finished:
                name, _ = active.pop(future)
                future.result()
                completed.add(name)
