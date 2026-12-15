"""Quality-minus-junk score from profitability, growth and safety ranks (June formation)."""
import numpy as np
import pandas as pd

from .annual_signals import divide
from .common import dated_attributes, link_valid

LAGS = {
    5: ["adj_at", "adj_be"],
    12: ["adj_at", "adj_be", "roe"],
    24: ["roe"],
    36: ["roe"],
    48: ["roe"],
    60: ["adj_gp", "adj_ib", "adj_cf", "adj_sale"],
    72: ["adj_at", "adj_be"],
}
RECORD_FIELDS = ["at", "act", "lct", "che", "dlc", "dltt", "dp", "capx", "sale", "cogs", "ib", "pi", "mibt", "pstk", "lt", "re",
                 "ni", "xint", "txp", "be", "csho", "ajex", "oiadp", "l1_ib", "l1_act", "l1_lct", "l1_che", "l1_dlc", "l1_txp"]


def snapshot(monthly, history, raw, links):
    """January and June securities with the latest company record available six months after its fiscal year end."""
    rows = monthly.loc[monthly.mthcaldt.dt.month.isin([1, 6])]
    dated = dated_attributes(rows, history)
    keys = ["permno", "mthcaldt"]
    linked = dated.merge(links, left_on="permno", right_on="lpermno")
    linked = linked.loc[(linked.linkdt.isna() | linked.linkdt.le(linked.mthcaldt))
                        & (linked.linkenddt.isna() | linked.linkenddt.ge(linked.mthcaldt))][keys + ["gvkey"]].drop_duplicates()
    linked = dated.merge(linked.loc[~linked.duplicated(keys, keep=False)], on=keys, validate="one_to_one")
    accounts = raw[["gvkey", "datadate"]].copy()
    accounts = accounts.loc[~accounts.duplicated(["gvkey", "datadate"], keep=False)]
    accounts["available"] = accounts.datadate + pd.DateOffset(months=6)
    panel = pd.merge_asof(linked.sort_values(["mthcaldt", "gvkey"]), accounts.sort_values(["available", "gvkey", "datadate"]),
                          by="gvkey", left_on="mthcaldt", right_on="available", direction="backward",
                          tolerance=pd.Timedelta(days=365))
    panel = panel.loc[panel.available.notna()].copy()
    panel["month"] = panel.mthcaldt.dt.to_period("M")
    december = monthly.loc[monthly.month.dt.month.eq(12), ["permno", "month", "me"]].copy()
    december["formation_year"] = december.month.dt.year + 1
    panel["formation_year"] = panel.month.dt.year
    return panel.merge(december[["permno", "formation_year", "me"]].rename(columns={"me": "december_me"}),
                       on=["permno", "formation_year"], how="left", validate="many_to_one")


def rank_z(value, formation_year):
    ranks = value.groupby(formation_year).rank(method="average")
    grouped = ranks.groupby(formation_year)
    return divide(ranks - grouped.transform("mean"), grouped.transform("std"))


def score(formation, panel):
    for lag, fields in LAGS.items():
        prior = panel[["permno", "month"] + fields].rename(columns={field: f"l{lag}_{field}" for field in fields})
        prior["month"] += lag
        formation = formation.merge(prior, on=["permno", "month"], how="left", validate="one_to_one")
    x = formation
    gp = x.sale - x.cogs
    profitability = pd.DataFrame({
        "gross_profits": divide(gp, x["at"]), "roe": x.roe.where(x.be.gt(0)), "roa": divide(x.ib, x["at"]),
        "cashflow": divide(x.cashflow, x["at"]), "gross_margin": divide(gp, x.sale).where(x.sale.gt(0)),
        "accruals": divide(x.dp - (x.wc - x.l1wc), x["at"]),
    })
    growth = pd.DataFrame({
        "gross_profits": divide((x.adj_gp - x.l12_adj_at) - (x.l60_adj_gp - x.l72_adj_at), x.l5_adj_at),
        "roe": divide((x.adj_ib - x.l12_adj_be) - (x.l60_adj_ib - x.l72_adj_be), x.l5_adj_be),
        "roa": divide((x.adj_ib - x.l12_adj_at) - (x.l60_adj_ib - x.l72_adj_at), x.l5_adj_at),
        "cashflow": divide((x.adj_cf - x.l12_adj_at) - (x.l60_adj_cf - x.l72_adj_at), x.l5_adj_at),
        "gross_margin": divide(x.adj_gp - x.l60_adj_gp, x.l60_adj_sale),
    })
    assets = x["at"] + 0.1*(x.december_me - x.be)
    oscore = (
        -1.32 - 0.407*np.log(assets.where(assets.gt(0))) + 6.03*divide(x.dlc + x.dltt, assets)
        - 1.43*divide(x.act - x.lct, assets) + 0.076*divide(x.lct, x.act) - 1.72*x["lt"].gt(x["at"])
        - 1.83*divide(x.pi, x["lt"]) + 0.285*(x.ib.lt(0) & x.l1ib.lt(0))
        - 0.521*divide(x.ib - x.l1ib, x.ib.abs() + x.l1ib.abs())
    )
    ebit = x.oiadp
    roe_history = x[["roe", "l12_roe", "l24_roe", "l36_roe", "l48_roe"]]
    roe_dispersion = roe_history.std(axis=1, ddof=1).mask(roe_history.count(axis=1).eq(1), 0.0)
    safety = pd.DataFrame({
        "leverage": divide(-(x.dltt + x.dlc + x.mibt + x.pstk), x["at"]), "oscore": oscore,
        "zscore": divide(1.2*x.wc + 1.4*x.re + 3.3*ebit + 0.6*x.december_me + x.sale, x["at"]),
        "roe_volatility": roe_dispersion,
    })
    pillars = pd.DataFrame(index=x.index)
    for name, components in {"profitability": profitability, "growth": growth, "safety": safety}.items():
        components = components.replace([np.inf, -np.inf], np.nan)
        if name == "safety":
            components = components.where(components.notna().all(axis=1), axis=0)
        ranks = components.apply(rank_z, formation_year=x.formation_year)
        if name == "profitability":
            combined = ranks.fillna(0).sum(axis=1).where(components.notna().any(axis=1))
        else:
            combined = ranks.sum(axis=1, min_count=ranks.shape[1])
        pillars[name] = rank_z(combined, x.formation_year)
    any_component = pd.concat([profitability, growth, safety], axis=1).notna().any(axis=1)
    x["qmj"] = rank_z(pillars.fillna(0).sum(axis=1).where(any_component), x.formation_year)
    return x


def build(monthly, history, accounting_all, records, links):
    """Quality score for June formations using the attached-record accounting of `records`."""
    panel = snapshot(monthly, history, accounting_all, links)
    actual = records.drop_duplicates(["gvkey", "datadate"])
    use = [field for field in RECORD_FIELDS if field in actual]
    merged = panel[["gvkey", "datadate"]].merge(actual[["gvkey", "datadate"] + use], on=["gvkey", "datadate"],
                                                how="left", validate="many_to_one")
    for column in use:
        panel[column] = merged[column].to_numpy()
    valid = link_valid(panel.permno, panel.gvkey, panel.datadate, links)
    panel.loc[~valid, use] = np.nan
    panel["wc"] = panel.act - panel.lct - panel.che + panel.dlc + panel.txp
    prior = panel[["permno", "month", "wc", "ib"]].rename(columns={"wc": "prev_wc", "ib": "prev_ib"})
    prior["month"] += 12
    aligned = panel[["permno", "month"]].merge(prior, on=["permno", "month"], how="left", validate="one_to_one")
    panel["l1wc"], panel["l1ib"] = aligned.prev_wc.to_numpy(), aligned.prev_ib.to_numpy()
    panel["cashflow"] = panel.ib + panel.dp - (panel.wc - panel.l1wc) - panel.capx
    panel["roe"] = divide(panel.ib, panel.be)
    panel["adj_shares"] = (panel.csho*panel.ajex).where(panel.csho.gt(0) & panel.ajex.gt(0))
    for field, value in {"at": panel["at"], "gp": panel.sale - panel.cogs, "be": panel.be, "ib": panel.ib,
                         "cf": panel.cashflow, "sale": panel.sale}.items():
        panel["adj_" + field] = divide(value, panel.adj_shares)
    formation = panel.loc[panel.month.dt.month.eq(6) & panel.month.ge(pd.Period(year=1963, month=6, freq="M"))].copy()
    formation["formation_year"] = formation.month.dt.year
    scored = score(formation, panel)
    return scored[["permno", "formation_year", "qmj"]]
