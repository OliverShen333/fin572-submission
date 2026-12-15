# Factor momentum and rank buffers

This repository reproduces the results of *Does Factor Momentum Explain Industry Momentum? A Replication and a Rank Buffer to Save Trading Cost*.
The paper replicates "Factor Momentum" by Arnott, Kalesnik and Linnainmaa (*The Review of Financial Studies*, 2023) and extends it with a rank buffer that reduces trading cost.
The package estimates cross-sectional factor momentum with volatility scaling, compares median-split and rank-buffer allocations, and evaluates the choices made on a training period on validation and evaluation samples.
The Python package is named `fmbuffer` (factor momentum buffer).
To cite the work, see [CITATION.cff](CITATION.cff).

## Layout

| Path | Content |
| --- | --- |
| `run_all.sh` | Single entry point: environment, data acquisition, tasks, manuscript and comparison |
| `config/` | Task graph (`stages.toml`), resource limits, analysis settings and their checksum, comparison tolerances, input manifests and the SQL of the WRDS exports |
| `src/fmbuffer/` | The code: `data`, `factors`, `momentum`, `buffer`, `oos`, `replication`, `replication_rebuilt`, `compare`, `paper` and `runner` |
| `paper/` | Manuscript source, references, numeric bindings and the register of typed numbers (see [paper/README.md](paper/README.md)) |
| `reference/` | Aggregate reference results that only the comparison tasks read: manuscript tables, printed values of the original paper and factor statistics |
| `docs/` | Method, data, factor construction, replication and test documentation, and the map from results to code |
| `tests/` | Unit tests and smoke tests |
| `CITATION.cff`, `LICENSE` | How to cite the work, and the MIT license of the code |

## Requirements

| Requirement | Detail |
| --- | --- |
| Python | 3.9 on Linux. The launcher creates a virtual environment in the run directory from the pinned `requirements.txt` (about 0.7 GiB) unless `FMBUFFER_PYTHON` names a prepared one. The first launch needs network access for `pip` and for the public downloads. |
| WRDS | A subscription with access to CRSP (stock and index tables), Compustat (annual and quarterly) and the CRSP/Compustat Merged link table. `acquire_wrds` writes 98 exports (about 3.0 GiB compressed) from the queries in `config/wrds_queries`, on a machine with network access; pass `--wrds-user` or set `WRDS_USERNAME`. Exports may instead be supplied as files whose checksums match `config/wrds_manifest.csv`. |
| Sandbox | `bwrap` (bubblewrap) and `strace`. Every compute, comparison and manuscript task runs in the sandbox, on Slurm as well as with `--local`. |
| Scheduler | Slurm (`sbatch`, `sacct`, `squeue`, `scancel`), or `--local` for one machine (a process pool; 8 CPUs and 48 GB of memory are enough for the whole chain). |
| LaTeX | `pdflatex` and `bibtex` with the packages named in `paper/main.tex` (amsmath, booktabs, natbib, tikz, threeparttable, hyperref and others). Without them the manuscript PDF is not built. |
| Stata | Stata 18 (SE or MP), only for the replication of the original tables. `--skip-stata` omits those tasks and everything that depends on them. |
| Disk | The run directory without the WRDS exports is about 1.8 GiB. The WRDS exports add about 3.0 GiB, the public inputs 83 MiB and the Python environment about 0.7 GiB. The launcher refuses to start with less than `workspace_gib` free (40 GiB, or `stock_workspace_gib`, 100 GiB, with `--with-stock-level`) in `config/resources.toml`. |
| Runtime | Typical wall time on Slurm with 8 concurrent tasks: 20 to 36 minutes for the tasks that need no Stata, and 35 to 42 minutes more for the Stata tasks, the manuscript and the comparison. With `--local` on 8 CPUs the whole chain takes about 57 minutes. |

## Run

There are two modes.
Both start from a machine with network access, such as a login node.

**Full reproduction** needs WRDS access and a licensed Stata 18.
It runs every task: factors, the replication of the original tables, the rank buffer, the out-of-sample evaluation, the manuscript build and the comparison with the reported numbers.

```sh
module load stata/18.0   # example for a module system; any way of putting Stata 18 on PATH works
./run_all.sh --workdir "$RUN_DIRECTORY" --max-running 8
```

**Python-only reproduction** needs no Stata.
`--skip-stata` computes the factors, the replication in Python, the rank buffer and the out-of-sample results.
It builds neither the manuscript nor the comparison, because both depend on Stata results.
A later full run in the same run directory reuses the finished tasks and adds the rest.

```sh
./run_all.sh --workdir "$RUN_DIRECTORY" --max-running 8 --skip-stata
```

Slurm is the default executor; add `--local` to run on one machine.
`--detach` starts a background controller and `--status` prints the state of each task of the run directory.
Repeating a command reuses artifacts whose receipts and hashes match.
`--only` accepts comma-separated task targets, and `--with-optional` allows optional evidence named in `--only`.
`--verify-raw` checks supplied WRDS exports against the manifest instead of downloading them.
`./run_all.sh --help` lists every option.
The resource limits in `config/resources.toml` are examples for a small shared cluster; lower limits only make a run slower.
Storage limits (`quota_stop_gib`, `shared_mount_suffix`) are described there; the defaults add no limit beyond the filesystem quota.
See [docs/running.md](docs/running.md) for single tasks, receipts and tests.

Stock-level tasks are opt-in through `--with-stock-level`.
They reconstruct a stock-level panel from the CRSP exports because the authors did not publish theirs, and from it the stock-level beta estimates, Table 12 and Internet Appendix Table A2.
These cells are a reconstruction, not a reproduction of the authors' panel.

## Output

The run directory holds the following folders.

| Folder | Content |
| --- | --- |
| `raw/` | Public downloads and WRDS exports |
| `work/` | Intermediate files: factor panels and reconstructed inputs |
| `results/` | Result tables, the numeric values used in the manuscript and `comparison.csv` with `comparison_summary.json` |
| `paper_build/` | Generated tables and figures, `manuscript.pdf`, `coverage.json` and `measurements.json` |
| `receipts/`, `logs/` | One receipt per task (source and artifact hashes, elapsed time, peak memory, exit status) and the logs |
| `quarantine/` | Workspaces of failed tasks |

## Data availability

The public inputs (the authors' replication archive, Kenneth R. French Data Library files, q-factors and industry definitions) are downloaded by the launcher.
`config/data_manifest.csv` records the address, size and SHA-256 of each file, and a file becomes visible only after it matches.
The WRDS exports are not distributed: the queries are in `config/wrds_queries`, and a reader with a WRDS subscription produces them with the launcher.
`reference/` contains aggregate results only (table bodies, printed values of the original paper, factor statistics); it holds no row-level CRSP or Compustat data.
The code of this repository is released under the MIT license ([LICENSE](LICENSE)).
WRDS, CRSP, Compustat, Stata and the Kenneth R. French Data Library keep their own terms.
The authors' replication archive is available at <https://doi.org/10.7910/DVN/M8XUF0> and is released under CC0.

## Results of the evaluation period depend on the WRDS extracts

The statistics for 2022 to 2025 depend on the four evaluation extracts (`evaluation_ccm_links`, `evaluation_compustat_annual`, `evaluation_crsp_monthly`, `evaluation_security_history`) that the reader's WRDS access returns.
WRDS revises its records over time, so an extract pulled on another date can differ slightly from the one behind the reported results, and the numbers of the evaluation period can differ with it.
The differences lie in the tables of the evaluation period and in the prose numbers bound to them. The training and validation results and the replication of the original tables do not depend on these extracts.
The evaluation SQL in `config/wrds_queries/evaluation_*.sql` is the query text behind the reported results.


## Documentation

- [docs/running.md](docs/running.md): task targets, receipts, comparison classes and tests.
- [docs/data.md](docs/data.md), [docs/methods.md](docs/methods.md), [docs/factors.md](docs/factors.md): inputs and methods.
- [docs/replication.md](docs/replication.md): the replication of the original tables and what is optional.
- [docs/code_to_claim_map.md](docs/code_to_claim_map.md): every table, figure and result group with its producing task.
- [paper/README.md](paper/README.md): the manuscript, its numeric bindings and the typed numbers.
