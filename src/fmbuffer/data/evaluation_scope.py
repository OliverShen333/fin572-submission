"""Row scope of the four evaluation extracts.

The evaluation SQL in `config/wrds_queries/evaluation_*.sql` selects rows by three rules:

* dated records (monthly stock rows, annual accounting rows) fall inside the evaluation window;
* the monthly stock rows and the security-history rows belong to securities that were common stock on the
  NYSE, AMEX or Nasdaq at some time in the window (the security list);
* link records overlap the window.

`scope_*` apply the same rules to a frame read from a broader extract, so a reader who supplies broader exports
gets the rows the queries return. Applied to rows the queries returned, every function is the identity.
"""
import pandas as pd

WINDOW_START = pd.Timestamp(year=2022, month=1, day=1)
WINDOW_END = pd.Timestamp(year=2026, month=1, day=1)
EXCHANGES = ("N", "A", "Q")


def _stamp(column):
    return pd.to_datetime(column, errors="coerce")


def security_list(history):
    """Permanent identifiers of common stock listed on the major exchanges at some time in the window."""
    ends = _stamp(history["secinfoenddt"])
    kept = (history["securitytype"].eq("EQTY") & history["securitysubtype"].eq("COM")
            & history["primaryexch"].isin(EXCHANGES) & _stamp(history["secinfostartdt"]).lt(WINDOW_END)
            & (ends.isna() | ends.ge(WINDOW_START)))
    return pd.Index(history.loc[kept, "permno"].unique())


def scope_security_history(history):
    listed = security_list(history)
    return history.loc[history["permno"].isin(listed) & _stamp(history["secinfostartdt"]).lt(WINDOW_END)]


def scope_crsp_monthly(monthly, listed):
    month_end = _stamp(monthly["mthcaldt"])
    return monthly.loc[month_end.ge(WINDOW_START) & month_end.lt(WINDOW_END) & monthly["permno"].isin(listed)]


def scope_compustat_annual(annual):
    fiscal = _stamp(annual["datadate"])
    kept = (fiscal.ge(WINDOW_START) & fiscal.lt(WINDOW_END) & annual["datafmt"].eq("STD")
            & annual["consol"].eq("C") & annual["popsrc"].eq("D"))
    return annual.loc[kept]


def scope_ccm_links(links):
    start, end = _stamp(links["linkdt"]), _stamp(links["linkenddt"])
    return links.loc[(start.isna() | start.lt(WINDOW_END)) & (end.isna() | end.ge(WINDOW_START))]
