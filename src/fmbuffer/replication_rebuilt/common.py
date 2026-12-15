"""Shared keys, sample bounds and serialization for the replication inputs."""
from pathlib import Path

from fmbuffer.buffer.common import setup

WORK = Path("work/replication_rebuilt")
DEST = Path("work/replication/rebuilt/inputs")
SHARDS = 8
LETTERS = "abcdefgh"
ALIASES = dict(size="smb", booktomarket="hml", ffprofitability="rmw", assetgrowth="cma",
               ltrev="ltrev", idiosyncraticvol="rvar", qmj="qmj", marketbeta="bab")


def bounds(root):
    months = setup(root)["months"]
    return months["sample_start"], months["validation_end"]


def years(first, last, shard):
    return range(first // 100 + shard, last // 100 + 1, SHARDS)


def daily_file(year):
    group = "base" if year < 2005 else "extension"
    return f"raw/wrds/{group}/crsp_daily_part_{year - 1960:02d}.csv.gz"


def write_stata(frame, name):
    DEST.mkdir(parents=True, exist_ok=True)
    dates = {"date": "td"} if "date" in frame else None
    frame.to_stata(DEST / name, write_index=False, version=118, convert_dates=dates)
