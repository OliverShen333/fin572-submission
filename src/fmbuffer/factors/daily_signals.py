"""Signals built from daily stock records: idiosyncratic volatility, Amihud illiquidity, volume distribution and market beta.

Each calendar year of daily records is reduced to sufficient statistics per security and month, which are then
summed over trailing calendar months. Daily factor returns come from the archived public file through December
2021 and from the database extract afterwards.
"""
import io
import re
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

FACTORS = ["mkt_rf", "smb", "hml"]
EARLIEST_DAILY_YEAR = 1960
VINTAGE_END = pd.Timestamp(2021, 12, 31)  # last day of the archived daily factor file, the end of the original sample
DAILY_COLUMNS = ["permno", "dlycaldt", "dlyret", "dlyprc", "dlyvol"]
STAT_COLUMNS = ["ss", "nvar", "nonzero", "a", "an"]


def french_daily(through):
    """Daily market, size, value and risk-free returns as fractions, with trading-session numbers."""
    with zipfile.ZipFile("raw/public/ff_daily.zip") as archive:
        text = archive.read(next(name for name in archive.namelist() if name.lower().endswith(".csv"))).decode("utf-8-sig")
    lines = [line for line in text.splitlines() if re.match(r"^\d{8},", line) and line[:8] <= VINTAGE_END.strftime("%Y%m%d")]
    table = pd.read_csv(io.StringIO("\n".join(lines)), names=["date", "mkt_rf", "smb", "hml", "rf"])
    table["date"] = pd.to_datetime(table.date.astype(str), format="%Y%m%d")
    table[["mkt_rf", "smb", "hml", "rf"]] /= 100
    later = Path("raw/wrds/benchmarks/ff_daily.csv.gz")
    if later.exists():
        extra = pd.read_csv(later, parse_dates=["date"]).rename(columns={"mktrf": "mkt_rf"})
        table = pd.concat([table, extra.loc[extra.date.gt(VINTAGE_END)]], ignore_index=True)
    table = table.loc[table.date.le(pd.Period(str(through), freq="M").end_time)]
    table = table.drop_duplicates("date", keep="last").sort_values("date").rename(columns={"date": "dlycaldt"})
    table["month"] = table.dlycaldt.dt.to_period("M")
    table["session"] = np.arange(len(table))
    table["month_end"] = table.dlycaldt.eq(table.groupby("month").dlycaldt.transform("max"))
    table["lag_mkt"] = table.mkt_rf.shift().fillna(0)
    return table.reset_index(drop=True)


def read_year(year, through, tail_only=False):
    path = Path("raw/wrds") / ("base" if year < 2005 else "extension") / f"crsp_daily_part_{year - EARLIEST_DAILY_YEAR:02d}.csv.gz"
    frame = pd.read_csv(path, usecols=DAILY_COLUMNS, parse_dates=["dlycaldt"])
    frame = frame.loc[frame.dlycaldt.le(pd.Period(str(through), freq="M").end_time)]
    return frame.loc[frame.dlycaldt.ge(f"{year}-10-01")] if tail_only else frame


def regression_terms(data):
    """Per security and month sums of the cross-products needed for a daily factor regression."""
    data = data.loc[data.dlyret.notna()]
    terms = data[["permno", "month"]].copy()
    terms["y"] = data.dlyret - data.rf
    terms["yy"] = terms.y**2
    terms["n"] = 1.0
    names = [*FACTORS, "lag_mkt"]
    for name in names:
        terms[name] = data[name]
        terms[name + "_y"] = data[name]*terms.y
        for other in names:
            terms[name + "_" + other] = data[name]*data[other]
    return terms.groupby(["permno", "month"], sort=False).sum()


def volume_distribution(work, current, window=50, recent=5):
    """Position of the latest five-day mean volume within the previous 50 sessions' volumes."""
    formation = current & work.month_end
    rows = np.flatnonzero(formation.to_numpy())
    index = rows[:, None] - np.arange(window - 1, -1, -1)[None, :]
    safe = index.clip(0)
    volume = work.dlyvol.to_numpy()[safe]
    permno = work.permno.to_numpy()
    same = (permno[safe] == permno[rows, None]).all(axis=1)
    contiguous = work.session.sub(work.groupby("permno").session.shift(window - 1)).eq(window - 1).to_numpy()[rows]
    good = same & contiguous & np.isfinite(volume).all(axis=1) & (volume >= 0).all(axis=1)
    event = volume[:, -recent:].mean(axis=1)
    rank = ((volume < event[:, None]).sum(axis=1) + .5*(volume == event[:, None]).sum(axis=1))/window
    result = work.loc[formation, ["permno", "month"]].copy()
    result["gkm"] = np.where(good, rank, np.nan)
    return result.set_index(["permno", "month"])


def first_year(first):
    """Daily history starts seven years before the first month, bounded by the earliest extract year."""
    return max(EARLIEST_DAILY_YEAR, first//100 - 7)


def year_statistics(year, factors, through):
    """Statistics for one calendar year; the prior year's last quarter supplies session history for volume ranks."""
    current_rows = read_year(year, through)
    if year > EARLIEST_DAILY_YEAR:
        previous = read_year(year - 1, through)
        previous = previous.sort_values(["permno", "dlycaldt"]).groupby("permno").tail(60)
        data = pd.concat([previous, current_rows], ignore_index=True)
    else:
        data = current_rows
    data = data.merge(factors, on="dlycaldt", how="inner", validate="many_to_one").sort_values(["permno", "session"], ignore_index=True)
    current = data.dlycaldt.dt.year.eq(year)
    stats = regression_terms(data.loc[current])
    rows = data.loc[current, ["permno", "month", "dlyret", "dlyprc", "dlyvol"]].copy()
    rows["ss"] = rows.dlyret**2
    rows["nvar"] = rows.dlyret.notna().astype(float)
    rows["nonzero"] = rows.dlyret.ne(0) & rows.dlyret.notna()
    rows["a"] = (1e6*rows.dlyret.abs()/(rows.dlyprc*rows.dlyvol)).where(rows.dlyprc.gt(0) & rows.dlyvol.gt(0))
    rows["an"] = rows.a.notna().astype(float)
    sums = rows.groupby(["permno", "month"])[["ss", "nvar", "nonzero", "a", "an"]].sum()
    return stats.join(sums).join(volume_distribution(data, current), how="outer")


def rolling_months(frame, window):
    """Sum statistics over trailing calendar months, not trailing rows."""
    frame = frame.sort_index()
    dates = frame.index.get_level_values("month").astype("int64").to_numpy()
    result = np.zeros(frame.shape)
    for rows in frame.groupby(level="permno", sort=False).indices.values():
        total = np.vstack([np.zeros(frame.shape[1]), np.cumsum(frame.iloc[rows].to_numpy(), axis=0)])
        left = np.searchsorted(dates[rows], dates[rows] - window + 1)
        result[rows] = total[1:] - total[left]
    return pd.DataFrame(result, index=frame.index, columns=frame.columns)


def regression(stats, names, minimum, dof):
    """Residual volatility and summed slope from sufficient statistics of a regression with intercept."""
    n = stats.n.to_numpy()
    x = stats[names].to_numpy()
    y = stats.y.to_numpy()
    xy = stats[[name + "_y" for name in names]].to_numpy() - x*(y/n)[:, None]
    xx = np.stack([stats[[name + "_" + other for other in names]].to_numpy() for name in names], axis=1)
    xx -= x[:, :, None]*x[:, None, :]/n[:, None, None]
    ok = (n >= minimum) & (np.linalg.eigvalsh(xx)[:, 0] > 1e-14)
    beta = np.full((len(n), len(names)), np.nan)
    beta[ok] = np.linalg.solve(xx[ok], xy[ok, :, None]).squeeze(2)
    residual = stats.yy.to_numpy() - y*y/n - np.einsum("ij,ij->i", xy, beta)
    volatility = np.sqrt(np.maximum(residual, 0)/(n - dof))
    return pd.Series(volatility, index=stats.index), pd.Series(beta.sum(axis=1), index=stats.index)


def market_beta(monthly, factors, index):
    """Sixty-month regression of excess stock returns on the monthly market excess return."""
    compounded = factors.assign(gross=1 + factors.mkt_rf + factors.rf, risk_free=1 + factors.rf).groupby("month")[["gross", "risk_free"]].prod() - 1
    rows = monthly.loc[monthly.month.le(index.get_level_values("month").max())].merge(compounded, on="month")
    terms = rows[["permno", "month"]].copy()
    terms["y"] = rows.mthret - rows.risk_free
    terms["mkt_rf"] = rows.gross - rows.risk_free
    terms = terms.loc[terms.y.notna() & terms.mkt_rf.notna()]
    terms["n"], terms["yy"] = 1.0, terms.y**2
    terms["mkt_rf_y"], terms["mkt_rf_mkt_rf"] = terms.mkt_rf*terms.y, terms.mkt_rf**2
    terms = terms.set_index(["permno", "month"]).sort_index()
    return regression(rolling_months(terms, 60), ["mkt_rf"], 24, 2)[1]


def signals(statistics, monthly, factors):
    """Idiosyncratic volatility, Amihud, volume distribution and market beta per security and month."""
    result = pd.DataFrame(index=statistics.index)
    observed = statistics.loc[statistics.n.notna()]
    regression_columns = [name for name in observed if name not in STAT_COLUMNS + ["gkm"]]
    result["idiosyncraticvol"] = regression(rolling_months(observed[regression_columns], 3), FACTORS, 45, 4)[0]
    amihud = rolling_months(observed[["a", "an"]], 12)
    result["amihud"] = (amihud.a/amihud.an).where(amihud.an.ge(200))
    # CHS imputes volatility across the formation cross-section when the current month has no daily returns.
    variance = rolling_months(observed[["ss", "nvar", "nonzero"]], 3)
    result["sigma"] = np.sqrt(252*variance.ss/(variance.nvar - 1).where(variance.nvar.gt(1))).where(variance.nonzero.ge(5))
    result["gkm_voldist"] = statistics.gkm
    result["marketbeta"] = market_beta(monthly, factors, statistics.index)
    return result
