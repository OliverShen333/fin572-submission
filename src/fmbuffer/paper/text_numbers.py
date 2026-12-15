"""Resolve every manuscript macro from explicitly selected result cells."""
import argparse
import csv
import json
import math
from pathlib import Path
import re

from fmbuffer.runner.receipts import digest

MACRO = re.compile(r"\\PaperNumber\{([a-z]+)\}")
OUTSIDE = "Computed outside the package"  # reason of the typed numbers whose calculation is not part of the package


def resolve(binding, cache=None):
    source = Path(binding["source"])
    if source.parts[0] != "results" or ".." in source.parts:
        raise ValueError("Numeric bindings must read result artifacts")
    if cache is not None and source in cache:
        rows = cache[source]
    else:
        with source.open() as stream:
            rows = list(csv.DictReader(stream))
        if cache is not None:
            cache[source] = rows
    selected = [row for row in rows if all(str(row.get(key)) == str(value) for key, value in binding["where"].items())]
    if len(selected) != 1:
        raise ValueError(f"Expected one result cell at {source}: {binding['where']}; found {len(selected)}")
    if binding.get("schema") and selected[0].get("schema") != binding["schema"]:
        raise ValueError(f"Table schema differs at {source}: {binding['where']}")
    value = float(selected[0][binding["column"]]) * binding.get("multiplier", 1)
    if binding.get("absolute"):
        value = abs(value)
    if not math.isfinite(value):
        raise ValueError(f"Nonfinite manuscript value: {source}")
    sign = "+" if binding.get("explicit_plus") else ""
    rendered = format(value, f"{sign}{',' if binding.get('thousands') else ''}.{binding['decimals']}f")
    if float(format(value, f".{binding['decimals']}f")) == 0:
        rendered = rendered.lstrip("-")
    return rendered, dict(source=str(source), sha256=digest(source), where=binding["where"], column=binding["column"])


def used_keys(paper):
    return {key for path in paper.rglob("*.tex") for key in MACRO.findall(path.read_text())}


def uncomputed_claims(paper):
    records = json.loads((paper / "claims_not_computed.json").read_text())
    for row in records:
        path = paper / row["file"]
        text = path.read_text()
        offset = row["offset"]
        if digest(path) != row["file_sha256"] or text[offset:offset+len(row["number"])] != row["number"]:
            raise ValueError(f"Typed claim location differs: {row['key']}")
        if text[:offset].count("\n")+1 != row["line"]:
            raise ValueError(f"Typed claim line differs: {row['key']}")
    return records


def run(root):
    paper = root / "paper"
    bindings = json.loads((paper / "number_bindings.json").read_text())
    used = used_keys(paper)
    if used != set(bindings):
        raise ValueError("paper/number_bindings.json and the numbers in the manuscript source disagree: "
                         f"unbound keys {sorted(used - set(bindings))[:5]}, unused bindings {sorted(set(bindings) - used)[:5]}")
    typed = uncomputed_claims(paper)
    Path("results/typed_numbers.json").write_text(json.dumps(typed, indent=2)+"\n")
    outside = sum(row["reason"] == OUTSIDE for row in typed)
    print(f"Typed numbers: {len(typed)}, of which {outside} are computed outside the package", flush=True)
    values, unresolved, errors, cache = {}, [], {}, {}
    for key in sorted(used):
        binding = bindings.get(key)
        if not binding or not binding.get("source"):
            unresolved.append(key)
            continue
        try:
            rendered, evidence = resolve(binding, cache)
        except (ValueError, OSError, KeyError) as exc:
            unresolved.append(key)
            errors[key] = str(exc)
            continue
        values[key] = dict(value=rendered, **evidence)
    Path("results/text_numbers.json").write_text(json.dumps(dict(values=values, used=sorted(used), unresolved=unresolved, errors=errors), indent=2) + "\n")
    if unresolved:
        raise ValueError("Missing numeric bindings: " + ", ".join(unresolved))
    definitions = [r"\expandafter\def\csname paper@" + key + r"\endcsname{" + item["value"] + "}" for key, item in values.items()]
    Path("paper_build/numbers.tex").write_text("\n".join(definitions) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    run(parser.parse_args().root)


if __name__ == "__main__":
    main()
