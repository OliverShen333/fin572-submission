"""Check task-local file operations against the declared artifact paths."""
import posixpath
import re

OPEN = re.compile(r'\b(?:open|openat|openat2|creat)\((?:-?\w+, )?"([^"]+)"(.*) = ([0-9]+)')
REMOVE = re.compile(r'\b(?:unlink|unlinkat|rename|renameat|renameat2)\((?:-?\w+, )?"([^"]+)"(.*) = 0')
WRITE_FLAGS = ("O_WRONLY", "O_RDWR", "O_CREAT", "O_TRUNC", "O_APPEND")


def check_trace(path, task):
    inputs = set(task.inputs)
    outputs = set(task.outputs) | {".file_access"}
    with path.open(errors="replace") as stream:
        for line in stream:
            event = OPEN.search(line)
            removal = REMOVE.search(line)
            if event is None and removal is None:
                continue
            target, flags = (event or removal).group(1, 2)
            absolute = posixpath.normpath(posixpath.join("/job", target))
            if not absolute.startswith("/job/"):
                continue
            artifact = absolute.removeprefix("/job/")
            if "O_DIRECTORY" in flags or artifact == ".":
                continue
            if removal or any(flag in flags for flag in WRITE_FLAGS):
                if artifact not in outputs:
                    raise ValueError(f"Undeclared write by {task.name}: {artifact}")
            elif artifact not in inputs and artifact not in outputs:
                raise ValueError(f"Undeclared read by {task.name}: {artifact}")
