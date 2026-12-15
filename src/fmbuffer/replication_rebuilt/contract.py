"""Declarations of the tasks that reconstruct the inputs of the original tables from the rebuilt factors."""
from fmbuffer.replication import contract as estimation

from .common import DEST, WORK, LETTERS, SHARDS, daily_file, years

MONTHLY = ["raw/wrds/base/monthly_history.csv.gz", "raw/wrds/base/crsp_monthly.csv.gz", "raw/wrds/extension/crsp_monthly.csv.gz"]
HISTORY = [f"raw/wrds/{group}/security_history.csv.gz" for group in ("base", "extension")]
ACCOUNTING = [f"raw/wrds/{group}/compustat_annual.csv.gz" for group in ("base", "extension")] + ["raw/wrds/base/ccm_links_full_history.csv.gz"]
BENCHMARKS = ["raw/public/ff3_monthly_vintage.zip", "raw/public/ff_sample_monthly.zip", "raw/public/ff_momentum_monthly_vintage.zip"]
SIGNALS = [f"work/factors/{name}.parquet" for name in ("annual_signals", "distress_signals", "holdings", "monthly_formation", "daily_signals")]


def blocks(first=196307, last=202112):
    named = estimation.blocks("rebuilt")
    named.pop("rebuilt_replication_inputs")
    for name, spec in named.items():
        if name != "rebuilt_monthly_factors" and "rebuilt_monthly_factors" in spec["parents"]:
            spec["parents"].remove("rebuilt_monthly_factors")

    def add(name, entry, args, inputs, outputs, parents):
        named[name] = dict(kind="compute", entry=f"fmbuffer.replication_rebuilt.{entry}", args=args,
                           inputs=sorted(inputs), outputs=sorted(outputs), parents=sorted(parents), gate="optional")

    members = [f"rebuilt_memberships_{letter}" for letter in LETTERS]
    for shard, name in enumerate(members):
        add(name, "memberships", [str(shard)], SIGNALS, [f"{WORK}/memberships_{shard}.parquet"], ["factor_panel"])
    add("rebuilt_characteristics", "characteristics", ["panel"],
        [*MONTHLY, *HISTORY, *ACCOUNTING, *BENCHMARKS, "work/factors/annual_signals.parquet", "work/factors/monthly_formation.parquet",
         *[f"work/factors/daily_statistics_{shard}.parquet" for shard in range(SHARDS)]],
        [f"{WORK}/characteristics.parquet"], ["factor_panel"])
    add("rebuilt_characteristic_ranks", "characteristics", ["ranks"], [f"{WORK}/characteristics.parquet"],
        [f"{WORK}/ranks_{kind}.parquet" for kind in ("small", "big")], ["rebuilt_characteristics"])
    cluster_tasks = [f"rebuilt_clusters_{letter}" for letter in LETTERS]
    for shard, name in enumerate(cluster_tasks):
        add(name, "characteristics", ["clusters", str(shard)], [f"{WORK}/ranks_{kind}.parquet" for kind in ("small", "big")],
            [f"{WORK}/clusters_{kind}_{shard}.parquet" for kind in ("small", "big")], ["rebuilt_characteristic_ranks"])
    add("rebuilt_characteristic_momentum", "pack", ["characteristics"],
        [f"{WORK}/characteristics.parquet", *[f"{WORK}/clusters_{kind}_{shard}.parquet" for kind in ("small", "big") for shard in range(SHARDS)]],
        [f"{DEST}/characteristicmomentum{suffix}.dta" for suffix in ("", "_big")], cluster_tasks)
    daily_tasks = [f"rebuilt_daily_{letter}" for letter in LETTERS]
    for shard, name in enumerate(daily_tasks):
        add(name, "daily", [str(shard)],
            [*MONTHLY, *HISTORY, f"{WORK}/characteristics.parquet", *[f"{WORK}/memberships_{index}.parquet" for index in range(SHARDS)],
             *[daily_file(year) for year in years(first, last, shard)]],
            [f"{WORK}/{kind}_{shard}.parquet" for kind in ("daily_factors", "daily_industries", "beta_daily")],
            [*members, "rebuilt_characteristics"])
    add("rebuilt_daily_inputs", "pack", ["factors"],
        [f"{WORK}/{kind}_{shard}.parquet" for kind in ("daily_factors", "daily_industries") for shard in range(SHARDS)],
        [f"{DEST}/fmfactors_daily.dta", f"{DEST}/industryreturns_daily.dta"], daily_tasks)
    add("rebuilt_industry_inputs", "industries", [],
        [*MONTHLY, *HISTORY, "raw/public/industry_codes.zip", "work/factors/annual_signals.parquet", "work/factors/industry_returns.parquet"],
        [f"{DEST}/{name}.dta" for name in ("industryreturns", "lewellenmomentum", "ff49_industry_momentum")], ["factor_panel"])
    add("rebuilt_replication_inputs", "pack", ["beta_controls"],
        [f"{DEST}/fmfactors.dta", f"{DEST}/fmfactors_daily.dta", *BENCHMARKS, "raw/public/ff_daily.zip",
         *[f"{WORK}/beta_daily_{shard}.parquet" for shard in range(SHARDS)]],
        [f"{DEST}/fm_{frequency}factors3.dta" for frequency in ("monthly", "daily")],
        ["rebuilt_monthly_factors", "rebuilt_daily_inputs", "rebuilt_industry_inputs", "rebuilt_characteristic_momentum"])
    return named
