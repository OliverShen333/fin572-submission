"""Stack the regression estimates of the Stata tasks into one table of estimates."""
import argparse
from pathlib import Path

import pandas as pd

from .contract import assembly


def run(source):
    spec = assembly(source)
    frames = []
    for name in spec["inputs"]:
        frame = pd.read_csv(name)
        if "term" not in frame:
            continue
        frame.insert(0, "block", Path(name).stem.removesuffix("_estimates"))
        frames.append(frame)
    pd.concat(frames, ignore_index=True).to_csv(spec["outputs"][0], index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("source")
    args = parser.parse_args()
    run(args.source)


if __name__ == "__main__":
    main()
