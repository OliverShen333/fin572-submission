"""Compare generated replication evidence with the manuscript's reported quantities."""
import argparse
import json
from pathlib import Path

import pandas as pd

from . import cells, model_variants


REGISTER = "reference/replication_registers/manuscript_{}.json"
OUTPUT = "results/replication_manuscript_{}.csv"
SOURCES = {
    "archive": {
        "summary": "results/replication_summary_archive.csv",
        "rolling_components": "results/replication_cells_rolling_components.csv",
        "curves": "results/replication/archive/curve_alternatives.csv",
        "cells": "results/replication_cells_archive.csv",
    },
    "spanning": {
        "means": "results/archive_replication.csv",
        "spanning": "results/archive_spanning.csv",
    },
    "decomposition": {
        "decomposition": "results/replication_decomposition.csv",
        "published": cells.REGISTER,
    },
    "models": {
        "a3": model_variants.A3_OUTPUT,
        "a6": model_variants.A6_OUTPUT,
        "cells": "results/replication_cells_archive.csv",
    },
    "variance": {"variance": "results/replication_simulation_variance.csv"},
    "simulation": {"simulation": "results/replication_simulation.csv"},
    "stock": {
        "stock": "results/stock_level.csv",
        "cells": "results/replication_cells_archive.csv",
    },
}


def value(frame, fixture):
    selected = frame
    for column, expected in fixture["where"].items():
        selected = selected[selected[column].isin(expected if isinstance(expected, list) else [expected])]
    if selected.empty:
        raise ValueError(f"No generated rows for {fixture['claim']}")
    method = fixture.get("method", "value")
    field = fixture.get("field")
    if method == "rows":
        return len(selected)
    if method == "count":
        return int(selected[field].sum())
    if method == "min":
        return selected[field].min()
    if method == "max":
        return selected[field].max()
    if method == "median_absolute_difference":
        return selected.difference.abs().median()
    if method == "max_absolute_difference":
        return selected.difference.abs().max()
    if method == "precision_count":
        return int((selected.difference.abs() <= selected.tolerance + 1e-12).sum())
    if len(selected) != 1:
        raise ValueError(f"Expected one generated row for {fixture['claim']}, found {len(selected)}")
    row = selected.iloc[0]
    if method == "zero_inside_hac_interval":
        return int(row.ci95_low_monthly_pct_hac6 <= 0 <= row.ci95_high_monthly_pct_hac6)
    return row[field]


def compare(fixtures, frames):
    results = []
    for fixture in fixtures:
        parts = fixture.get("parts", [fixture])
        observed = sum(part.get("weight", 1) * value(frames[part["source"]], dict(part, claim=fixture["claim"]))
                       for part in parts)
        expected = fixture["manuscript_value"]
        decimals = fixture.get("decimals")
        if pd.isna(observed):
            raise ValueError(f"Missing generated estimate for {fixture['claim']}")
        results.append(dict(
            claim=fixture["claim"],
            manuscript_value=expected,
            computed_value=observed,
            difference=observed - expected,
            within_manuscript_precision=(observed == expected if decimals is None else round(float(observed), decimals) == expected),
        ))
    return pd.DataFrame(results)


def run(group):
    fixtures = json.loads(Path(REGISTER.format(group)).read_text())
    frames = {name: pd.read_csv(path, dtype={"table": str, "item": str, "strategy": str, "row": str})
              for name, path in SOURCES[group].items()}
    if group == "decomposition":
        published = frames["published"]
        published = published[(published.table == "11") & (published.spec == "se")]
        bootstrap = frames["decomposition"].query("rule == 'bootstrap_standard_error'")
        merged = bootstrap.merge(published[["model", "metric", "published_value", "tolerance"]],
                                 on=["model", "metric"], validate="one_to_one")
        frames["bootstrap"] = merged.assign(difference=merged.value - merged.published_value)
    if group == "models":
        manuscript_cells = frames["cells"].query("table == 'A3'")
        stated = manuscript_cells[["strategy", "metric", "published_value", "tolerance"]].merge(
            frames["a3"], on=["strategy", "metric"], validate="one_to_one")
        if len(stated) != len(manuscript_cells):
            raise ValueError("Incomplete comparison of IA Table A3")
        frames["a3_stated"] = stated.assign(difference=stated.computed_value - stated.published_value)
    compare(fixtures, frames).to_csv(OUTPUT.format(group), index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("group", choices=SOURCES)
    run(parser.parse_args().group)


if __name__ == "__main__":
    main()
