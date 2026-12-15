"""Guards that run before a computation reads strategy payoffs.

`verify_settings` enforces the settings lock: config/analysis_settings.sha256 records the checksum of
config/analysis_settings.toml, and every analysis task refuses to run when the two differ. The month checks reject
panels with invalid or repeated keys and cap the months that selection may read.
"""
import csv
import gzip

import numpy as np
import pandas as pd

from fmbuffer.runner.receipts import digest

# Last month of the original paper's sample: selection and training never read later months.
SELECTION_CAP = 202112


def verify_settings(root):
    path = root / "config/analysis_settings.toml"
    expected = (root / "config/analysis_settings.sha256").read_text().strip()
    if digest(path) != expected:
        raise ValueError("config/analysis_settings.toml differs from the checksum recorded in config/analysis_settings.sha256. "
                         "Restore the file, or record the updated checksum if the settings were changed on purpose")


def read_panel(path, first=None, last=None):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", newline="") as stream:
        months = np.array([int(row["yyyymm"]) for row in csv.DictReader(stream)])
    if not len(months) or (months % 100 < 1).any() or (months % 100 > 12).any():
        raise ValueError(f"Invalid month keys: {path}")
    if first is not None and months.min() != first:
        raise ValueError(f"Expected initial month {first}: {path}")
    if last is not None and months.max() > last:
        raise ValueError(f"Month {months.max()} exceeds allowed month {last}: {path}")
    panel = pd.read_csv(path)
    if not np.array_equal(months, panel.yyyymm.to_numpy()):
        raise ValueError(f"Month keys changed while reading: {path}")
    if panel.duplicated(["yyyymm", "factor"]).any():
        raise ValueError(f"Repeated factor months: {path}")
    return panel


def selection_months(panel, limit):
    limit = min(limit, SELECTION_CAP)
    if panel.empty or panel.yyyymm.max() > limit:
        raise ValueError(f"Selection accepts months through {limit}")
