"""Compare generated table cells and text with hashed aggregate references."""
import argparse
import csv
import difflib
import hashlib
import json
from pathlib import Path
import re

import tomli

from .rules import measure, summarize

NUMBER = re.compile(r"(?<![A-Za-z0-9.])(?:(?<!-)[-+])?\d+(?:\.\d+)?(?![A-Za-z0-9.])")


def table_schema(text):
    text = text.replace("$-$", "").replace("$+$", "")
    text = text.replace(r"\bfseries", "").replace(r"\boldmath", "")
    text = NUMBER.sub("#", text)
    return hashlib.sha256(" ".join(text.split()).encode()).hexdigest()


def cells(text):
    text = text.replace("$-$", "-").replace("$+$", "+")
    text = re.sub(r"(?<=\d)\{,\}(?=\d)", "", text)
    if r"\midrule" in text:
        text = text.split(r"\midrule", 1)[1]
    text = re.sub(r"\\(?:begin|end)\{[^}]+\}(?:\{[^}]*\})?", "", text)
    text = re.sub(r"\\(?:multicolumn|cmidrule)(?:\([^)]*\))?\{[^}]*\}", "", text)
    return [match.group() for match in NUMBER.finditer(text)]


def text_class(text):
    if re.search(r"elapsed|runtime|seconds|wall time", text, re.I):
        return "timing"
    if re.search(r"(?:[A-Za-z]:)?/[^ ]+|directory|location", text, re.I):
        return "run_location"
    if re.search(r"source|provenance|input|capture", text, re.I):
        return "provenance"
    return "content"


def compare_table(identity, expected, actual, rules):
    left, right = cells(expected), cells(actual)
    rows = []
    if len(left) != len(right):
        rows.append(dict(id=f"{identity}:numeric_token_count", category="E", reference=len(left), computed=len(right),
                         **measure(len(left), len(right), "E", rules)))
        change = "\n".join(difflib.unified_diff(expected.splitlines(), actual.splitlines(), lineterm=""))
        rows.append(dict(id=f"{identity}:structure", category="T", text_category="structure", reference=expected, computed=actual,
                         **measure(expected, actual, "T", rules)))
        return rows
    for index in range(max(len(left), len(right))):
        a = left[index] if index < len(left) else None
        b = right[index] if index < len(right) else None
        key = f"{identity}:cell:{index}"
        if a is None or b is None:
            rows.append(dict(id=key, category="E", reference=a, computed=b,
                             **measure(a, b, "E", rules)))
        else:
            precision = len(a.split(".")[1]) if "." in a else 0
            category = "P" if precision else "E"
            if category == "E":
                a, b = int(a), float(b)
            rows.append(dict(id=key, category=category, reference=a, computed=b,
                             **measure(a, b, category, rules, precision)))
    left_text = NUMBER.sub("#", expected)
    right_text = NUMBER.sub("#", actual)
    if left_text != right_text:
        change = "\n".join(difflib.unified_diff(left_text.splitlines(), right_text.splitlines(), lineterm=""))
        rows.append(dict(id=f"{identity}:text", category="T", text_category=text_class(change),
                         reference=left_text, computed=right_text,
                         **measure(left_text, right_text, "T", rules)))
    return rows


def run(root):
    with (root / "config/comparison_tolerances.toml").open("rb") as stream:
        rules = tomli.load(stream)
    manifest = json.loads(Path("reference/paper/manifest.json").read_text())
    rows, availability = [], []
    for item in manifest:
        reference = Path("reference/paper") / item["file"]
        if hashlib.sha256(reference.read_bytes()).hexdigest() != item["sha256"]:
            raise ValueError(f"Reference checksum differs: {item['file']}")
        computed = Path("paper_build") / item["file"]
        available = computed.is_file()
        availability.append(dict(id=item["id"], available=available))
        if available:
            rows.extend(compare_table(item["id"], reference.read_text(), computed.read_text(), rules))
    claims = json.loads(Path('reference/paper/prose_numbers.json').read_text())
    numbers = json.loads(Path('results/text_numbers.json').read_text())
    for claim in claims:
        key = claim['key']
        if key not in numbers['used']:
            continue
        if key not in numbers['values']:
            availability.append(dict(id='prose:'+key, available=False, reason=numbers['errors'].get(key, 'Unresolved numeric binding')))
            continue
        value = numbers['values'][key]['value']
        printed, rendered = claim['value'].replace(',', ''), value.replace(',', '')
        rows.append(dict(id='prose:'+key, category='P', reference=claim['value'], computed=value,
                         **measure(printed, rendered, 'P', rules, precision=len(printed.split('.')[1]) if '.' in printed else 0)))
    destination = Path("results")
    with (destination / "comparison.csv").open("w") as stream:
        fields = ["id", "category", "reference", "computed", "identical", "evaluated", "within_rule", "absolute_difference", "relative_difference", "text_category"]
        writer = csv.DictWriter(stream, fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    (destination / "comparison_summary.json").write_text(json.dumps(dict(
        total_cells=len(rows), categories=summarize(rows), table_availability=availability,
        text_categories=[dict(category=category, count=len(group), ids=[row['id'] for row in group])
                         for category in ('timing', 'run_location', 'provenance', 'content', 'structure')
                         for group in [[row for row in rows if row.get('text_category') == category]]],
        alignment="Numeric tokens in rendered table order. Tables with unequal numeric token counts have only count and structure comparisons; equal counts do not establish semantic alignment."), indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    run(parser.parse_args().root)


if __name__ == "__main__":
    main()
