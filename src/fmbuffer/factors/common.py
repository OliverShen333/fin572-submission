"""Raw-extract readers, industry maps and the sort conventions shared by every factor."""
import json
import re
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from fmbuffer.data import evaluation_scope

SECURITY_FLAGS = ["primaryexch", "securitytype", "securitysubtype", "sharetype", "issuertype",
                  "usincflg", "conditionaltype", "tradingstatusflg"]
EXTRACT_GROUPS = ("base", "extension")
EVALUATION_EXTRACTS = Path("raw/wrds/evaluation")


def read_extract(name, date_column, through, **kwargs):
    """Concatenate the base and extension extracts, keeping rows dated through the end of month `through`."""
    end = pd.Period(str(through), freq="M").end_time.normalize()
    frames = []
    for group in EXTRACT_GROUPS:
        path = Path("raw/wrds") / group / name
        if path.exists():
            frames.append(pd.read_csv(path, **kwargs))
    if not frames:
        raise FileNotFoundError(f"No extract named {name}")
    data = pd.concat(frames, ignore_index=True).drop_duplicates()
    stamp = pd.to_datetime(data[date_column], errors="coerce")
    return data.loc[stamp.isna() | stamp.le(end)].reset_index(drop=True)


def evaluation_boundary(evaluation_start):
    return pd.Period(str(evaluation_start), freq="M").start_time


def read_evaluation_extract(name, **kwargs):
    """Read an evaluation extract and keep the rows its query selects; rows the query returned are all kept."""
    data = pd.read_csv(EVALUATION_EXTRACTS / name, **kwargs)
    if name == "ccm_links.csv.gz":
        return evaluation_scope.scope_ccm_links(data)
    if name == "compustat_annual.csv.gz":
        return evaluation_scope.scope_compustat_annual(data)
    if name == "security_history.csv.gz":
        return evaluation_scope.scope_security_history(data)
    if name == "crsp_monthly.csv.gz":
        history = pd.read_csv(EVALUATION_EXTRACTS / "security_history.csv.gz")
        return evaluation_scope.scope_crsp_monthly(data, evaluation_scope.security_list(history))
    return data


def splice_extract(history, name, date_column, through, evaluation_start, *, end_column=None, **kwargs):
    """Append dated records or partition effective intervals at the evaluation boundary."""
    boundary = evaluation_boundary(evaluation_start)
    end = pd.Period(str(through), freq="M").end_time.normalize()
    stamp = pd.to_datetime(history[date_column], errors="coerce")
    if end_column is None:
        history = history.loc[stamp.lt(boundary)]
    else:
        history = history.loc[stamp.isna() | stamp.lt(boundary)].copy()
        historical_end = pd.to_datetime(history[end_column], errors="coerce")
        cutoff = boundary - pd.Timedelta(days=1)
        history[end_column] = historical_end.fillna(cutoff).clip(upper=cutoff)
    if end < boundary:
        return history.reset_index(drop=True)

    continuation = read_evaluation_extract(name, **kwargs)
    stamp = pd.to_datetime(continuation[date_column], errors="coerce")
    if end_column is None:
        continuation = continuation.loc[stamp.between(boundary, end)]
    else:
        continuation_end = pd.to_datetime(continuation[end_column], errors="coerce")
        active = (stamp.isna() | stamp.le(end)) & (continuation_end.isna() | continuation_end.ge(boundary))
        continuation = continuation.loc[active].copy()
        continuation[date_column] = stamp.loc[active].fillna(boundary).clip(lower=boundary)
        history[date_column] = pd.to_datetime(history[date_column], errors="coerce")
        continuation[end_column] = continuation_end.loc[active]
    return pd.concat([history, continuation], ignore_index=True).drop_duplicates(ignore_index=True)


def security_history(through, evaluation_start):
    name = "security_history.csv.gz"
    history = read_extract(name, "secinfostartdt", through)
    return splice_extract(history, name, "secinfostartdt", through, evaluation_start, end_column="secinfoenddt")


def percentiles(values, probabilities):
    """Stata-style percentiles: average the two neighbors at an integer rank."""
    array = np.asarray(values, dtype=float)
    array = array[np.isfinite(array)]
    if not len(array):
        return np.full(len(probabilities), np.nan)
    return np.percentile(array, np.array(probabilities)*100, method="averaged_inverted_cdf")


def industry49_lookup(path="raw/public/industry_codes.zip"):
    """Map four-digit SIC codes to the 49 industry groups; valid unlisted codes fall in group 49."""
    lookup = np.full(10000, 49, dtype=np.int16)
    with zipfile.ZipFile(path) as archive:
        text = archive.read(archive.namelist()[0]).decode("utf-8-sig")
    group = None
    for line in text.splitlines():
        header = re.match(r"^\s*(\d+)\s+[A-Za-z]", line)
        if header:
            group = int(header.group(1))
        span = re.match(r"^\s*(\d{4})-(\d{4})", line)
        if span:
            lookup[int(span.group(1)):int(span.group(2)) + 1] = group
    return lookup


def map_industry(sic, lookup):
    """Industry group for each SIC code; invalid or missing codes are missing."""
    sic = pd.Series(sic)
    valid = sic.between(1, 9998)
    values = lookup[sic.fillna(0).astype(int).clip(0, 9999).to_numpy()].astype(float)
    return pd.Series(np.where(valid, values, np.nan), index=sic.index)


def industry20_map(root):
    """Two-digit SIC to the 20 industry groups of the industry momentum study."""
    groups = json.loads((Path(root) / "config/industry_groups.json").read_text())["groups"]
    table = np.full(100, 20, dtype=np.int16)
    for group in groups:
        for low, high in group["ranges"]:
            table[low:high + 1] = group["id"]
    return table


def regular_common_shares(frame):
    return (
        frame.securitytype.eq("EQTY") & frame.securitysubtype.eq("COM") & frame.sharetype.eq("NS")
        & frame.issuertype.isin(["ACOR", "CORP"]) & frame.usincflg.eq("Y")
        & frame.primaryexch.isin(["N", "A", "Q"]) & frame.conditionaltype.eq("RW")
        & frame.tradingstatusflg.eq("A")
    )


def dated_attributes(rows, history):
    """Attach security attributes in force on each row date, keep regular common shares with positive size."""
    columns = ["permno", "secinfostartdt", "secinfoenddt", "siccd", *SECURITY_FLAGS]
    history = history[columns].copy()
    for column in ("secinfostartdt", "secinfoenddt"):
        history[column] = pd.to_datetime(history[column], errors="coerce")
    history = history.dropna(subset=["secinfostartdt"]).drop_duplicates()
    history = history.sort_values(["secinfostartdt", "permno", "secinfoenddt"])
    history = history.drop_duplicates(["permno", "secinfostartdt"], keep="last")
    history = history.rename(columns={name: f"hist_{name}" for name in ["siccd", *SECURITY_FLAGS]})
    matched = pd.merge_asof(rows.sort_values(["mthcaldt", "permno"]), history, by="permno",
                            left_on="mthcaldt", right_on="secinfostartdt", direction="backward")
    inside = matched.secinfostartdt.notna() & (matched.secinfoenddt.isna() | matched.mthcaldt.le(matched.secinfoenddt))
    for column in ["siccd", *SECURITY_FLAGS]:
        dated = matched[f"hist_{column}"]
        use = inside & dated.notna()
        matched[column] = matched[column].where(~use, dated)
    keep = regular_common_shares(matched) & matched.me.gt(0) & matched.mthdelflg.eq("N")
    return matched.loc[keep, ["permno", "permco", "mthcaldt", "me", "siccd", "primaryexch"]].copy()


def ccm_links(through, valid_types=("LC", "LU"), valid_primary=("P", "C"), *, evaluation_start=None):
    options = {"dtype": {"gvkey": "string"}}
    links = read_extract("ccm_links_full_history.csv.gz", "linkdt", through, **options)
    if evaluation_start is not None:
        links = splice_extract(links, "ccm_links.csv.gz", "linkdt", through, evaluation_start,
                               end_column="linkenddt", **options)
    links = links.loc[links.linktype.isin(valid_types) & links.linkprim.isin(valid_primary)].copy()
    for column in ("linkdt", "linkenddt"):
        links[column] = pd.to_datetime(links[column], errors="coerce")
    return links[["lpermno", "gvkey", "linkdt", "linkenddt"]]


def link_valid(permno, gvkey, date, links):
    """Whether some link joins the security to the company on the given date."""
    table = pd.DataFrame({"permno": np.asarray(permno), "gvkey": pd.Series(gvkey).astype("string").to_numpy(),
                          "date": np.asarray(date)})
    table["row"] = np.arange(len(table))
    unique = table.dropna(subset=["permno", "gvkey", "date"]).drop_duplicates(["permno", "gvkey", "date"])
    merged = unique.merge(links, left_on=["permno", "gvkey"], right_on=["lpermno", "gvkey"], how="inner")
    inside = (merged.linkdt.isna() | (merged.linkdt <= merged.date)) & (merged.linkenddt.isna() | (merged.linkenddt >= merged.date))
    good = merged.loc[inside, ["permno", "gvkey", "date"]].drop_duplicates()
    good["valid"] = True
    return table.merge(good, on=["permno", "gvkey", "date"], how="left").valid.eq(True).to_numpy()
