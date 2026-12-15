"""Content hashes and atomic task receipts."""
import hashlib
import json
from pathlib import Path
import tempfile


def digest(path):
    checksum = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            checksum.update(block)
    return checksum.hexdigest()


def publish_json(path, value):
    with tempfile.NamedTemporaryFile(dir=path.parent, mode="w", delete=False) as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
    Path(stream.name).replace(path)


def source_digest(root, kind):
    paths = [*root.glob("src/**/*"), *root.glob("config/**/*"), root / "requirements.txt"]
    if kind == "paper":
        paths.extend(root.glob("paper/**/*"))
    source = hashlib.sha256()
    for path in sorted(p for p in paths if p.is_file() and "__pycache__" not in p.parts and p.suffix != ".pyc"):
        source.update(str(path.relative_to(root)).encode())
        source.update(bytes.fromhex(digest(path)))
    return source.hexdigest()


def artifact_path(root, workdir, name):
    return (root if name.startswith("reference/") else workdir) / name


def binding(task, root, workdir):
    return {
        "source": source_digest(root, task.kind),
        "inputs": {name: digest(artifact_path(root, workdir, name)) for name in task.inputs},
    }


def current(task, root, workdir):
    receipt = workdir / "receipts" / f"{task.name}.json"
    try:
        record = json.loads(receipt.read_text())
        return (
            record["exit_status"] == 0
            and record["binding"] == binding(task, root, workdir)
            and record["outputs"] == {name: digest(workdir / name) for name in task.outputs}
        )
    except (OSError, KeyError, ValueError):
        return False


def output_path(root, name):
    location = root / name
    for parent in location.parents:
        if parent == root.parent:
            break
        if parent.is_symlink():
            raise ValueError(f"Output directory is a symbolic link: {parent}")
    return location
