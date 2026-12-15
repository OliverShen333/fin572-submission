"""Write docs/code_to_claim_map.md from paper/objects.json, the manuscript source and config/stages.toml.

Run: python -m fmbuffer.paper.claim_map --root .   (add --check to verify that docs/code_to_claim_map.md is up to date)
"""
import argparse
import csv
import json
from pathlib import Path
import re

from fmbuffer.runner.contracts import load_tasks

# Tables of the original paper and the task families that produce their estimates.
ORIGINAL_TABLES = {
    "1": "archive_monthly", "2": "archive_monthly", "3": "archive_monthly", "4": "archive_monthly", "5": "archive_monthly",
    "6": "archive_monthly", "A3": "archive_monthly", "A4": "archive_monthly", "A5": "archive_monthly", "A6": "archive_monthly",
    "IA_Fig_A1": "archive_monthly", "2.4": "archive_monthly", "7": "archive_loadings",
    "8": "archive_systematic_three", "A7": "archive_systematic_three", "A8": "archive_pc_tables", "9": "archive_pc_tables",
    "10": "archive_pc_tables", "A9": "archive_pc_tables", "A10": "archive_pc_tables", "Fig_1": "archive_pc_tables",
    "Fig_2": "archive_pc_tables", "11": "archive_bootstrap_industries", "12": "stock_tables", "A2": "stock_tables",
}
STOCK_ITEMS = {"11": "`stock_bootstrap_a` to `stock_bootstrap_j`", "12": "`stock_tables`", "A2": "`stock_tables`"}
ANALYSIS = (
    ("Median split, buffer, scaled exposure, turnover", "momentum.strategies"),
    ("Training choices and validation estimates", "buffer.grid"),
    ("Sampling intervals and training optimism", "buffer.bootstrap"),
    ("Randomized ranking and turnover calibration", "buffer.counterfactual"),
    ("Matched availability, source gaps and band spells", "buffer.diagnostics"),
    ("Walk-forward, smoothed and Sharpe choices", "buffer.policies"),
    ("Noise sensitivity", "buffer.noise_selection"),
    ("Evaluation performance and width curves", "oos.evaluate"),
    ("Factor and industry momentum spanning", "oos.original_strategies"),
)
SHARD = re.compile(r"_(?:[a-j]|part_\d+|shard_[a-j])$")


def balanced(text, start):
    """The text inside the braces that open at text[start]."""
    depth = 0
    for index in range(start, len(text)):
        if text[index] == "{":
            depth += 1
        elif text[index] == "}":
            depth -= 1
            if depth == 0:
                return text[start + 1:index]
    return ""


def bibliography(root):
    """Author-year text for every key of paper/references.bib: 'Arnott, Kalesnik and Linnainmaa (2023)'."""
    text = (root / "paper/references.bib").read_text()
    names = {}
    for entry in re.finditer(r"@\w+\{([^,\s]+),(.*?)\n\}", text, re.S):
        fields = {name.lower(): value for name, value in re.findall(r"(\w+)\s*=\s*[{\"]+(.*?)[}\"]+\s*,?\s*(?=\n|$)", entry.group(2))}
        if "author" not in fields or "year" not in fields:
            continue
        authors = [name.split(",")[0].strip() for name in fields["author"].split(" and ")]
        authors = [re.sub(r"[{}\\]", "", name) for name in authors]
        joined = authors[0] if len(authors) == 1 else ", ".join(authors[:-1]) + " and " + authors[-1]
        names[entry.group(1)] = f"{joined} ({fields['year']})"
    return names


def clean(text, citations):
    text = re.sub(r"\\cite[tp]?\{([^}]*)\}", lambda m: "; ".join(citations[key.strip()] for key in m.group(1).split(",")), text)
    text = re.sub(r"\\(?:label|ref)\{[^}]*\}", "", text)
    text = re.sub(r"\\[A-Za-z]+\*?", "", text).replace("{", "").replace("}", "").replace("$", "").replace("~", " ")
    text = " ".join(text.split()).replace("|", "/")
    return re.split(r"\.(?= [A-Z])", text, maxsplit=1)[0].rstrip(".")


def caption(main, item, citations):
    if item["kind"] == "figure":
        anchor = main.find(Path(item["file"]).name)
        found = main.find("\\caption{", anchor) if anchor >= 0 else -1
    else:
        anchor = main.find("\\label{" + item["id"] + "}")
        found = main.rfind("\\caption{", 0, anchor) if anchor >= 0 else -1
        if found < 0 or anchor - found > 1500:
            found = main.find("\\caption{", anchor) if anchor >= 0 else -1
    return clean(balanced(main, found + len("\\caption")), citations) if found >= 0 else ""


def original_label(key):
    """Display name of a register key: '3' is Table 3, 'A3' is IA Table A3, 'Fig_2' is Figure 2, '2.4' is Section 2.4."""
    if key.startswith("IA_Fig_"):
        return "IA Figure " + key[len("IA_Fig_"):]
    if key.startswith("Fig_"):
        return "Figure " + key[len("Fig_"):]
    if "." in key:
        return "Section " + key
    return ("IA Table " if key[0].isalpha() else "Table ") + key


def natural_order(key):
    kind = 0 if key[0].isdigit() and "." not in key else 1 if key[0] == "A" else 2 if "Fig" in key else 3
    return (kind, [int(part) if part.isdigit() else part for part in re.split(r"(\d+)", key)])


def family(name):
    return SHARD.sub("", name)


def render(root):
    tasks = load_tasks(root)
    producer = {output: task for task in tasks.values() for output in task.outputs}
    objects = json.loads((root / "paper/objects.json").read_text())
    main = (root / "paper/main.tex").read_text()
    citations = bibliography(root)
    lines = ["# Code to claim map", "",
             "Generated by `python -m fmbuffer.paper.claim_map --root .` from `paper/objects.json`, `paper/main.tex` and `config/stages.toml`.", "",
             "## Analysis outputs", "", "| Claim or estimate | Producer |", "| --- | --- |"]
    lines += [f"| {claim} | `{module}` |" for claim, module in ANALYSIS]
    lines += ["", "## Manuscript tables and figures", "",
              f"{len(objects)} objects: {sum(o['kind'] == 'table' for o in objects)} tables and {sum(o['kind'] == 'figure' for o in objects)} figures. "
              "Each is written to `paper_build` by the named task.", "",
              "| Object | Kind | Caption | Producing task | Module |", "| --- | --- | --- | --- | --- |"]
    for item in objects:
        task = producer["paper_build/" + item["file"]]
        lines.append(f"| `{item['id']}` | {item['kind']} | {caption(main, item, citations)} | `{task.name}` | `{task.entry}` |")
    lines += ["", "## Tables and figures of the original paper", "",
              "Each printed cell is compared with the computed estimate; the register is `reference/replication_registers/printed_cells.csv` "
              "and `stock_level_cells.csv`.", "", "| Table or figure | Printed cells | Producing task |", "| --- | --- | --- |"]
    counts = {}
    with (root / "reference/replication_registers/printed_cells.csv").open() as stream:
        for row in csv.DictReader(stream):
            counts[row["table"]] = counts.get(row["table"], 0) + 1
    for table in sorted(counts, key=natural_order):
        name = ORIGINAL_TABLES[table]
        if name not in tasks:
            raise ValueError(f"Unknown producer {name} for {table}")
        lines.append(f"| {original_label(table)} | {counts[table]} | `{name}` |")
    stock = {}
    with (root / "reference/replication_registers/stock_level_cells.csv").open() as stream:
        for row in csv.DictReader(stream):
            stock[row["item"]] = stock.get(row["item"], 0) + 1
    for item in sorted(stock):
        lines.append(f"| {original_label(item)} (stock level) | {stock[item]} | {STOCK_ITEMS[item]} |")
    lines += ["", "IA Table A1 is produced by `replication_simulation_a` to `replication_simulation_h` and compared in `replication_simulation`.",
              "", "## Result groups", "",
              "One row per task family; shard letters are collapsed. Gate names the option that enables the family.", "",
              "| Tasks | Kind | Gate | Module and first argument | Outputs |", "| --- | --- | --- | --- | --- |"]
    groups = {}
    for task in tasks.values():
        if task.kind in ("boundary", "acquire"):
            continue
        groups.setdefault((family(task.name), task.kind, task.entry), []).append(task)
    for (name, kind, entry), members in groups.items():
        args = members[0].args
        outputs = sorted({output for member in members for output in member.outputs})
        shown = ", ".join(f"`{output}`" for output in outputs[:3]) + (f" and {len(outputs) - 3} more" if len(outputs) > 3 else "")
        gate = ", ".join(sorted({g for member in members for g in ((member.gate,) if isinstance(member.gate, str) else member.gate) if g})) or "none"
        label = f"`{name}`" if len(members) == 1 else f"`{name}_*` ({len(members)})"
        lines.append(f"| {label} | {kind} | {gate} | `{entry}`{' `' + args[0] + '`' if args else ''} | {shown} |")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    text = render(args.root.resolve())
    target = args.root / "docs/code_to_claim_map.md"
    if args.check:
        raise SystemExit(0 if target.read_text() == text else "docs/code_to_claim_map.md is out of date")
    target.write_text(text)


if __name__ == "__main__":
    main()
