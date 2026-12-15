"""June-formed accounting signals for the annual-sort factors.

A Compustat annual record is attached to a security only when a CRSP-Compustat link between that
security and the company is valid on the fiscal year end. Lagged accounting values are rebuilt after
that attachment from the exact prior formation years of the same security. A set of balance sheet
and income items missing in the extract are treated as zero before any ratio is formed.
"""
import numpy as np
import pandas as pd

from .common import ccm_links, dated_attributes, industry49_lookup, map_industry, read_extract, splice_extract

ACCOUNTING_FIELDS = ("at act lct lt che dlc dltt dp capx sale cogs ib ni oiadp oibdp invt ppent re txp txdi xint xsga "
                     "dltis dltr dlcch sstk prstkc dv pstkrv seq ceq pstk pstkl txditc").split()
LAG_FIELDS = {
    1: "at act lct che dlc dp capx sale cogs ib invt ppent be dltt txp".split(),
    2: ["capx", "sale", "invt"],
    3: ["capx", "sale"],
    4: ["sale"],
    5: ["sale"],
}
ZERO_FILLED = ["txp", "dlc", "che", "xint", "mibt", "pstk", "txdi", "re", "invt"]
CARRIED = ACCOUNTING_FIELDS + ["be", "available_month", "datadate", "indfmt", "curcd"] + [
    f"l{lag}_{field}" for lag, fields in LAG_FIELDS.items() for field in fields]
STATIC = {"available_month", "datadate", "indfmt", "curcd"}


def divide(numerator, denominator):
    return numerator/denominator.where(denominator.ne(0))


def read_accounting(through, evaluation_start=None):
    """Annual accounting records, partitioned on fiscal date for evaluation."""
    options = {"dtype": {"gvkey": "string"}, "parse_dates": ["datadate"]}
    name = "compustat_annual.csv.gz"
    pulls = read_extract(name, "datadate", through, **options)
    if evaluation_start is not None:
        pulls = splice_extract(pulls, name, "datadate", through, evaluation_start, **options)
    return pulls


def standard_format(pulls):
    return pulls.loc[pulls.indfmt.eq("INDL") & pulls.curcd.eq("USD")].drop_duplicates()


def latest_standard(pulls):
    """Industrial-format dollar records; the extension record is used where both extracts hold the same fiscal year end."""
    return standard_format(pulls).drop_duplicates(["gvkey", "datadate"], keep="last")


def latest_pull(pulls):
    """Where both extracts hold the same company and fiscal year end, the extension record is used."""
    return standard_format(pulls.drop_duplicates(["gvkey", "datadate"], keep="last"))


def zero_fill(data):
    data = data.copy()
    for field in ZERO_FILLED:
        data[field] = 0.0 if field not in data else data[field].fillna(0)
    return data


def accounting_records(data):
    """One record per company and formation year with book equity, availability and exact-year lags."""
    data = data.loc[~data.duplicated(["gvkey", "datadate"], keep=False)].copy()
    data["formation_year"] = data.datadate.dt.year + 1
    data = data.sort_values("datadate").drop_duplicates(["gvkey", "formation_year"], keep="last")
    data["at"] = data["at"].where(data["at"].ne(0))
    equity = data.seq.combine_first(data.ceq + data.pstk).combine_first(data["at"] - data["lt"])
    preferred = data.pstkrv.combine_first(data.pstkl).combine_first(data.pstk).fillna(0)
    data["be"] = equity + data.txditc.fillna(0) - preferred
    data["available_month"] = (data.datadate + pd.DateOffset(months=6)).dt.to_period("M")
    key = ["gvkey", "formation_year"]
    lag_source = data[key + sorted(set().union(*LAG_FIELDS.values()))].copy()
    for lag, fields in LAG_FIELDS.items():
        prior = lag_source[key + fields].rename(columns={field: f"l{lag}_{field}" for field in fields})
        prior["formation_year"] += lag
        data = data.merge(prior, on=key, how="left", validate="one_to_one")
    return data


def adjusted_shares(raw):
    """Split-adjusted shares outstanding per company and formation year."""
    data = raw.loc[~raw.duplicated(["gvkey", "datadate"], keep=False)].copy()
    data["formation_year"] = data.datadate.dt.year + 1
    data = data.sort_values("datadate").drop_duplicates(["gvkey", "formation_year"], keep="last")
    data["shares"] = (data.csho*data.ajex).where(data.csho.gt(0) & data.ajex.gt(0))
    return data[["gvkey", "formation_year", "shares"]]


def formation_universe(monthly, history, links, raw, first_year, last_year):
    """Securities held at the June close with company link, December size, industry and adjusted shares."""
    june = dated_attributes(monthly.loc[monthly.mthcaldt.dt.month.eq(6)], history)
    keys = ["permno", "mthcaldt"]
    linked = june[keys].merge(links, left_on="permno", right_on="lpermno")
    linked = linked.loc[(linked.linkdt.isna() | linked.linkdt.le(linked.mthcaldt))
                        & (linked.linkenddt.isna() | linked.linkenddt.ge(linked.mthcaldt))]
    linked = linked[keys + ["gvkey"]].drop_duplicates()
    june = june.merge(linked.loc[~linked.duplicated(keys, keep=False)], on=keys, how="left", validate="one_to_one")
    june["formation_year"] = june.mthcaldt.dt.year
    december = monthly.loc[monthly.mthcaldt.dt.month.eq(12), ["permno", "mthcaldt", "me"]].copy()
    december["formation_year"] = december.mthcaldt.dt.year + 1
    june = june.merge(december.drop(columns="mthcaldt").rename(columns={"me": "december_me"}),
                      on=["permno", "formation_year"], how="left", validate="one_to_one")
    shares = adjusted_shares(raw)
    for lag, column in ((0, "shares"), (1, "l1_shares"), (5, "l5_shares")):
        prior = shares.rename(columns={"shares": column}).copy()
        prior["formation_year"] += lag
        june[column] = june[["gvkey", "formation_year"]].merge(prior, on=["gvkey", "formation_year"], how="left",
                                                               validate="many_to_one")[column].to_numpy()
    lookup = industry49_lookup()
    june["industry"] = map_industry(june.siccd, lookup).to_numpy()
    june["sic2"] = (june.siccd//100).where(june.siccd.between(1, 9998))
    return june.loc[june.formation_year.between(first_year, last_year)].reset_index(drop=True)


def attach_records(universe, records, links):
    """Join records through the link valid on the fiscal year end, then rebuild lags from the attached values."""
    keep = ["gvkey", "formation_year"] + CARRIED
    candidate = records[keep].merge(links, on="gvkey", how="inner")
    inside = (candidate.linkdt.isna() | (candidate.linkdt <= candidate.datadate)) \
        & (candidate.linkenddt.isna() | (candidate.linkenddt >= candidate.datadate))
    candidate = candidate.loc[inside].rename(columns={"lpermno": "permno"}).drop(columns=["linkdt", "linkenddt"])
    candidate = candidate.sort_values("datadate").drop_duplicates(["permno", "formation_year"], keep="last")
    drop = [name for name in CARRIED if name in universe] + ["gvkey"]
    joined = universe.drop(columns=drop).merge(candidate, on=["permno", "formation_year"], how="left", validate="one_to_one")
    usable = joined.available_month.le(joined.mthcaldt.dt.to_period("M")).to_numpy()
    for column in CARRIED:
        if column not in STATIC:
            joined.loc[~usable, column] = np.nan
    for column in [name for name in joined if name[0] == "l" and name[1:2].isdigit() and name[2] == "_"]:
        lag, field = int(column[1]), column[3:]
        if field not in joined:
            continue
        prior = joined[["permno", "formation_year", field]].copy()
        prior["formation_year"] += lag
        joined[column] = joined[["permno", "formation_year"]].merge(prior, on=["permno", "formation_year"], how="left",
                                                                     validate="one_to_one")[field].to_numpy(dtype=float)
    return joined


def accounting_signals(x):
    at, l1_at = x["at"], x.l1_at
    dec_me = x.december_me
    be, l1_be = x.be, x.l1_be
    dlc, dltt = x.dlc.fillna(0), x.dltt.fillna(0)
    avg_at = (at + l1_at)/2
    s = pd.DataFrame(index=x.index)
    accrual = ((x.act - x.l1_act) - (x.che - x.l1_che) - ((x.lct - x.l1_lct) - (x.dlc - x.l1_dlc) - (x.txp - x.l1_txp)) - x.dp)
    s["accruals"] = divide(accrual, avg_at)
    s["assetgrowth"] = divide(at, l1_at) - 1
    s["booktomarket"] = divide(be, dec_me).where(be.gt(0) & dec_me.gt(0))
    s["cashflowtoequity"] = divide(x.ib + divide(x.dp*dec_me, at - be) + x.txdi.fillna(0), dec_me).where((at - be).gt(0))
    sales_to_assets = divide(x.sale, at).where(x.sale.gt(0)).clip(upper=5)
    prior_sales_to_assets = divide(x.l1_sale, l1_at).where(x.l1_sale.gt(0)).clip(upper=5)
    s["aturnoverchg"] = sales_to_assets - prior_sales_to_assets
    s["debtissuance"] = pd.Series(np.where(x.dltis.gt(0), 1.0, -1.0), index=x.index).where(x.dltis.notna())
    s["earningsprice"] = divide(x.ib, dec_me).where(dec_me.gt(0)).clip(-2, 1)
    ev = x.me + dlc + dltt + x.pstkrv.fillna(0) - x.che
    s["enterprisemultiple"] = divide(ev, x.oibdp).where(ev.gt(.01) & x.oibdp.gt(.01) & be.gt(0)).clip(upper=100)
    s["grossprofitability"] = divide(x.sale - x.cogs, at).where(x.sale.gt(0))
    s["inventorygrowth"] = divide(x.invt - x.l1_invt, avg_at).where(x.invt.ge(0) & x.l1_invt.ge(0))
    s["netoperatingassets"] = divide((at - x.che) - (at - dlc - dltt - be), l1_at)
    capex_ratios = [divide(x.capx, x.sale).clip(0, 3)]
    for lag in (1, 2, 3):
        capex_ratios.append(divide(x[f"l{lag}_capx"], x[f"l{lag}_sale"]).clip(0, 3))
    avg_capex_ratio = sum(capex_ratios[1:])/3
    s["abnormalinvestment"] = divide(capex_ratios[0], avg_capex_ratio).where(avg_capex_ratio.gt(0)).clip(upper=5)
    s["leverage"] = divide(dltt, dec_me)
    nyse = x.primaryexch.eq("N") & s[["accruals", "booktomarket"]].notna().all(axis=1)
    reference = s[["accruals", "booktomarket"]].where(nyse, axis=0).groupby(x.formation_year)
    z = (s[["accruals", "booktomarket"]] - reference.transform("mean"))/reference.transform("std")
    s["accruals_beme"] = z.booktomarket - z.accruals
    working_cap = (x.act - x.che) - (x.lct - dlc)
    prior_working_cap = (x.l1_act - x.l1_che) - (x.l1_lct - x.l1_dlc.fillna(0))
    s["netwcap_changes"] = divide(working_cap - prior_working_cap, at).clip(upper=1)
    s["oscore"] = (
        -1.32 - .407*np.log(at.where(at.gt(0))) + 6.03*divide(x["lt"], at)
        - 1.43*divide(x.act - x.lct, at) + .076*divide(x.lct, x.act)
        - 1.72*x["lt"].gt(at) - 2.37*divide(x.ib, at) - 1.83*divide(x.oiadp, x["lt"])
        + .285*(x.ib.lt(0) & x.l1_ib.lt(0)) - .521*divide(x.ib - x.l1_ib, x.ib.abs() + x.l1_ib.abs())
    ).where(x["lt"].ge(0))
    s["profitmargin"] = divide(x.oiadp, x.sale).where(x.sale.gt(0))
    s["profitability"] = divide(x.oiadp, at)
    s["returnonequity"] = divide(x.ib, be)
    sales = x[["sale", "l1_sale", "l2_sale", "l3_sale", "l4_sale", "l5_sale"]]
    sales = sales.where(sales.gt(0).all(axis=1), axis=0)
    ranks = pd.concat([sales.iloc[:, k]/sales.iloc[:, k + 1] for k in range(5)], axis=1)
    ranks = ranks.groupby(x.formation_year).rank()
    ranks = (ranks - 1)/(ranks.groupby(x.formation_year).transform("max") - 1)
    s["salesgrowth"] = (ranks*[5, 4, 3, 2, 1]).sum(axis=1, min_count=5)
    s["salestoprice"] = divide(x.sale, dec_me).where(x.sale.ge(0) & dec_me.gt(0)).clip(upper=50)
    s["shareissuance1"] = np.sign(x.shares - x.l1_shares)
    s["shareissuance5"] = np.sign(x.shares - x.l5_shares)
    s["sustainablegrowth"] = (divide(be, l1_be) - 1).where(be.gt(0) & l1_be.gt(0))
    s["total_xfin"] = divide(x.sstk - x.prstkc + x.dltis - x.dltr + x.dlcch.fillna(0) - x.dv, at)
    s["zscore"] = (1.2*divide(x.act - x.lct, at) + 1.4*divide(x.re, at) + 3.3*divide(x.ni + x.xint + x.txp, at)
                   + .6*divide(dec_me, x["lt"]) + divide(x.sale, at)).where(x.sale.gt(0))
    prior_capex = (x.l1_capx + x.l2_capx)/2
    capex_growth = divide(x.capx - prior_capex, prior_capex).where(prior_capex.gt(.01)).clip(-1, 5)
    s["indadjcapxgrowth"] = capex_growth - capex_growth.groupby([x.formation_year, x.sic2], dropna=False).transform("mean")
    prior_sales = (x.l1_sale + x.l2_sale)/2
    prior_inventory = (x.l1_invt + x.l2_invt)/2
    s["salesminusinventory"] = divide(x.sale - prior_sales, prior_sales) - divide(x.invt - prior_inventory, prior_inventory)
    s["investmenttocapital"] = divide(x.capx, x.l1_ppent).where(x.l1_ppent.gt(0))
    s["invgrowthrate"] = (divide(x.capx, x.l1_capx) - 1).where(x.capx.gt(0) & x.l1_capx.gt(.01)).clip(upper=10)
    s["investmenttoassets"] = divide(x.ppent - x.l1_ppent + x.invt - x.l1_invt, l1_at)
    s["ffprofitability"] = divide(x.sale - x[["cogs", "xsga", "xint"]].sum(axis=1, min_count=1), be).where(be.gt(0))
    s["piotroskiF"] = piotroski(x, accrual)
    return s.replace([np.inf, -np.inf], np.nan)


def piotroski(x, accrual):
    """Nine-test score in which an ordinary missing value ranks above every real value."""
    at, lag_at = x["at"], x.l1_at

    def compare(a, b, operator, eligible):
        return operator(a.fillna(np.inf), b.fillna(np.inf)).where(eligible)

    positive_sales = x.sale.ge(0) & x.l1_sale.ge(0)
    measures = [
        x.ib.gt(0).where(x.ib.notna()),
        x.oibdp.gt(0).where(x.oibdp.notna()),
        compare(divide(x.ib, at), divide(x.l1_ib, lag_at), pd.Series.ge, x[["ib", "at", "l1_ib", "l1_at"]].notna().all(axis=1)),
        accrual.le(0).where(accrual.notna()),
        compare(divide(x.dltt.fillna(0), at), divide(x.l1_dltt.fillna(0), lag_at), pd.Series.le, at.notna() & lag_at.notna()),
        compare(divide(x.act, x.lct), divide(x.l1_act, x.l1_lct), pd.Series.ge, x[["act", "lct", "l1_act", "l1_lct"]].notna().all(axis=1)),
        x.shares.fillna(np.inf).le(x.l1_shares.fillna(np.inf)),
        compare(divide(x.sale - x.cogs, x.sale), divide(x.l1_sale - x.l1_cogs, x.l1_sale), pd.Series.gt, positive_sales),
        compare(divide(x.sale, at), divide(x.l1_sale, lag_at), pd.Series.gt, positive_sales & at.notna() & lag_at.notna()),
    ]
    return pd.concat(measures, axis=1).astype(float).sum(axis=1, min_count=9)


def build(monthly, history, pulls, first, through, *, evaluation_start=None):
    """Signals for every June formation from 1962 through the last formation year inside the sample."""
    links = ccm_links(through, evaluation_start=evaluation_start)
    last_year = int(str(through)[:4]) - (1 if int(str(through)[4:]) < 6 else 0)
    universe = formation_universe(monthly, history, links, standard_format(pulls), first//100 - 1, last_year)
    records = accounting_records(zero_fill(latest_pull(pulls)))
    joined = attach_records(universe, records, links)
    signals = accounting_signals(joined)
    return joined, signals, records, links
