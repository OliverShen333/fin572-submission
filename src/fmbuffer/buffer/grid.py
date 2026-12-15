"""Score the width grid and apply the training choices to validation."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .common import NORMAL_95, POOLS, SOURCES, hac, load, month_keys, paths, setup, wide, window
from .selection import choose
from fmbuffer.oos.settings_guard import selection_months
from fmbuffer.runner.receipts import digest

OUTPUT = Path("results/buffer")


def scenarios(source, months, config):
    cost = config["primary_cost"]
    start = months["training_start"]
    for pool in POOLS:
        yield f"{source}_{pool}", pool, start, cost, 0
    yield f"{source}_alternate_start", "pool43", months["alternate_training_start"], cost, 0
    yield f"{source}_delayed", "pool43", start, cost, 1
    for other_cost in (5, 30):
        yield f"{source}_cost_{other_cost}", "pool43", start, other_cost, 0


def score(paths_by_width, scenario, widths, start, end, cost, initial_cash_months=0):
    holdings = {}
    for width in widths:
        frame = window(paths_by_width[width][0], start, end, initial_cash_months=initial_cash_months).copy()
        frame["net_return"] = frame.gross_return - cost / 10000 * frame.one_way_turnover
        holdings[width] = frame
    base = holdings[0]
    monthly, rows, deltas = [], [], []
    for width, frame in holdings.items():
        gross_delta = 10000 * (frame.gross_return - base.gross_return)
        net_delta = 10000 * (frame.net_return - base.net_return)
        deltas.append(net_delta.to_numpy())
        row = dict(scenario=scenario, width=width, cost_bps=cost, months=len(frame),
                   gross_return_bps=10000*frame.gross_return.mean(),
                   net_return_bps=10000*frame.net_return.mean(),
                   turnover=frame.one_way_turnover.mean(),
                   turnover_reduction_pct=100*(1-frame.one_way_turnover.mean()/base.one_way_turnover.mean()))
        for label, values in (("gross", gross_delta), ("net", net_delta)):
            mean, se, _ = hac(values)
            row.update({f"{label}_delta_bps": mean, f"{label}_hac_se_bps": se,
                        f"{label}_ci_low_bps": mean-NORMAL_95*se,
                        f"{label}_ci_high_bps": mean+NORMAL_95*se})
        rows.append(row)
        monthly.append(frame.assign(yyyymm=month_keys(frame.index), scenario=scenario, width=width, cost_bps=cost))
    return rows, monthly, np.column_stack(deltas)


def run(root, period):
    settings = setup(root)
    months, config = settings["months"], settings["estimation"]
    widths = config["widths"]
    training = period == "training"
    selections = {} if training else json.loads((OUTPUT / "selected_width.json").read_text())
    if not training and selections["settings_sha256"] != digest(root / "config/analysis_settings.toml"):
        raise ValueError("config/analysis_settings.toml has changed since results/buffer/selected_width.json was written. Run the training task again")
    all_rows, all_monthly, chosen_rows = [], [], []
    for source in SOURCES:
        panel = load(source, period, months)
        if training:
            selection_months(panel, months["training_end"])
        cache = {}
        for scenario, pool, start, cost, delay in scenarios(source, months, config):
            key = (pool, delay)
            if key not in cache:
                cache[key] = paths(wide(panel, pool), widths, delay)
            begin = start if training else months["validation_start"]
            end = months["training_end" if training else "validation_end"]
            rows, monthly, deltas = score(cache[key], scenario, widths, begin, end, cost,
                                          initial_cash_months=delay if training else 0)
            all_rows.extend(rows)
            all_monthly.extend(monthly)
            if training:
                selections[scenario] = {**choose(deltas, widths), "training_months": len(deltas), "training_end": end}
            else:
                by_width = {row["width"]: row for row in rows}
                for rule in ("one_se", "maximum_mean"):
                    chosen_rows.append({**by_width[selections[scenario][rule]], "rule": rule,
                                        "validation_best_width": widths[int(np.argmax(deltas.mean(axis=0)))]})
    pd.DataFrame(all_rows).to_csv(OUTPUT / f"{period}_grid.csv", index=False)
    pd.concat(all_monthly, ignore_index=True).to_csv(OUTPUT / f"{period}_monthly.csv", index=False)
    if training:
        selections["settings_sha256"] = digest(root / "config/analysis_settings.toml")
        (OUTPUT / "selected_width.json").write_text(json.dumps(selections, indent=2, allow_nan=False) + "\n")
    else:
        pd.DataFrame(chosen_rows).to_csv(OUTPUT / "validation_selected.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("period", choices=("training", "validation"))
    args = parser.parse_args()
    run(args.root, args.period)


if __name__ == "__main__":
    main()
