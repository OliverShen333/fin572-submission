# Inputs

The public manifest specifies each artifact's name, endpoint, byte length and SHA-256. Endpoint fields identify captures and releases when the provider uses them in its URL. An archive may be supplied as a verified file in `raw/public` if the provider no longer serves those bytes. Industry groups use inclusive two-digit SIC ranges and a residual category for valid codes.

WRDS exports require a subscription to CRSP, Compustat and the CRSP/Compustat link table. Use `--wrds-user` or set `WRDS_USERNAME`. PostgreSQL credential discovery supports a password file. Acquisition runs on a login node or any machine with network access. Query text and the expected sizes, row counts and hashes are in `config`.
The run records a checksum and a classification for each export in `raw/wrds/checksums.json`.
`--only acquire_wrds --verify-raw` verifies supplied files.
Differences between extracts of the same source use comparison class V (see [running.md](running.md)).

## WRDS manifest

`config/wrds_manifest.csv` has one row per export.

| Column | Meaning |
| --- | --- |
| `file` | Path below `raw/wrds`; the first folder names the group (`base`, `extension`, `evaluation`, `benchmarks`) |
| `query` | SQL file in `config/wrds_queries` that produces the export |
| `rows` | Expected number of data rows; empty when the row count is not pinned |
| `bytes` | Size of the gzip-compressed export; for the four `evaluation` exports it is an upper bound used for the free-space check, not a measurement |
| `sha256` | Checksum of the compressed export; empty when not pinned |
| `csv_sha256` | Checksum of the uncompressed CSV, which is unchanged when only the compression differs; empty when not pinned |

An export is classified `reference` when its compressed checksum equals `sha256` and `rows` is set, or when its row count equals `rows` and its uncompressed checksum equals `csv_sha256`.
Otherwise it is classified `source_extract`, and its differences from the reference results are reported in class V.
An empty value is not pinned: it can never match.
Four `evaluation` exports and 28 `extension` exports have no `csv_sha256`; the four `evaluation` exports have neither `rows` nor `sha256`.

The analysis consumes these factor-panel columns.

| Field | Meaning |
| --- | --- |
| `yyyymm` | Integer month key |
| `factor` | Unique factor name within a month |
| `standard_return` | Signed standard factor return |
| `industry_neutral_return` | Signed industry-neutral factor return |
| `pool43`, `pool40`, `pool37_neutral`, `pool37_prior` | Pool membership |

The rebuilt and archive panels each provide separate training and validation files. The rebuilt evaluation panel includes prehistory for volatility and portfolio state. Industry returns use `yyyymm`, `industry` and `return`. Benchmarks use `yyyymm`, `mktrf`, `smb`, `hml`, `rmw`, `cma` and `umd`. Returns are fractions.

## Factor construction

All 43 factors are computed from raw extracts. The inputs of the June-formed distress score include S&P 500 index levels, market values and dated constituent membership, alongside annual accounts and CRSP stock returns. The pool definitions and agreement table are written to `results/pool_definitions.csv` and `results/factor_agreement.csv`. The reference statistics in `reference/factors` are used by the comparison task `factor_comparison`. See [factor construction](factors.md).

### Evaluation accounting and market inputs

The annual sorts use the WRDS accounting pull of the evaluation extracts for fiscal dates in the evaluation period. Earlier fiscal dates come from the historical sample pulls and remain available for lagged accounting variables. Monthly CRSP observations switch at the evaluation start. Security attributes and CCM links use the corresponding pull on either side of that boundary, with effective intervals split at the boundary. The 2022 to 2025 statistics depend on the four evaluation extracts that a WRDS pull returns; two sets of extracts that were compared differ in row counts as well as in values (see the README).
