# Running individual tasks

`config/stages.toml` lists the module, arguments, parents, inputs and outputs of each task.
Run a subset with `--only TASK[,TASK]`; the launcher adds the parents.
Use `--only acquire_public` or `--only acquire_wrds` for data acquisition.
Inputs outside the run directory are not read.
Computation runs with the package source and the declared inputs mounted read-only.
Each task writes in its own workspace; the launcher verifies the declared paths and moves the outputs to their destinations.
Failed workspaces move to `quarantine/`.

Receipts cover source and artifact hashes, elapsed time, peak resident memory, package versions and exit status.
The source digest of a receipt covers every file under `src`, `config` and `requirements.txt`, so a change to any of them reruns the tasks that depend on it.
Logs include the trace of the files that a task opened.

## Settings lock

`config/analysis_settings.toml` holds the months, widths, costs, resampling settings and the seed of every random draw.
`config/analysis_settings.sha256` records its checksum, and every analysis task refuses to run when the two differ.
After a deliberate change to the settings, record the updated checksum with `sha256sum config/analysis_settings.toml | cut -d' ' -f1 > config/analysis_settings.sha256`.
Selections written by the training task carry the checksum of the settings that produced them, and the later tasks check it.

## Comparison classes

`config/comparison_tolerances.toml` defines the classes of the comparison with the reference results.
Each compared value belongs to one class and each class has one rule.
Results are reported per class as counts and measured differences, without an overall verdict.

| Class | Used for | Rule |
| --- | --- | --- |
| E | Identifiers and counts | Equal |
| A | Analytic quantities, such as factor statistics | `abs(computed - reference) <= atol + rtol * abs(reference)` |
| P | Printed table cells and numbers quoted in the text | Equal after rounding both values (half to even) to the printed decimals |
| F | Single-precision values | Within `ulp` representable float32 values, or within the relative tolerance `rtol` |
| S | Estimates with a standard error | Within `standard_errors` standard errors, or within the relative tolerance `rtol` |
| U | Cells that depend on random draws the authors did not seed | Within `standard_errors` standard errors of the draws; never reported as a match of the estimate |
| V | Differences between two extracts of the same source | The distribution of the differences is reported; there is no rule |
| T | Text and run diagnostics | Reported separately from numeric differences; there is no rule |

## Tests

Unit tests: `PYTHONPATH=src python -m unittest discover -s tests`.
Use an absolute interpreter path: the sandbox test starts the interpreter by path.

Smoke tests run the real task commands in the sandbox against generated read-only inputs and small outputs.
Together they cover every distinct command of the task graph except those that need a license or a live service, which the scripts list in their output.
Run them through Slurm on a compute node (they need `bwrap` and `strace`):

| Script | Commands covered | Options |
| --- | --- | --- |
| `tests/smoke.py` | The ungated buffer, benchmark and evaluation commands (15), then a second invocation that must reuse every receipt, and an isolation probe that must be denied access to private, reference and read-only paths | `--directory DIR`, `--max-running N` |
| `tests/smoke_factors.py` | The factor-construction commands (15) on generated extracts | `--directory DIR`, `--max-running N` |
| `tests/smoke_replication.py` | The replication commands that need no Stata (45), including the optional simulations with few draws | `--directory DIR`; add `--stata` (needs Stata) to run the 19 stock-level commands on generated stocks; add `--public DIR` (with `--stata`) to run the 16 Stata commands of the rebuilt factors on the public archive files presented as inputs |
| `tests/smoke_replication_rebuilt.py` | The commands that reconstruct the inputs of the original tables from the rebuilt factors (31 reconstruction commands, run together with the 15 factor commands) | `--directory DIR` |
| `tests/smoke_paper.py` | The 13 manuscript commands: eight noise shards, tables and figures, numbers, comparison, PDF | `--directory DIR`, `--inputs RUN` (the run directory of a finished full run that supplies the results) |

Example (the module lines are an example for a module system; the time limit allows for the Stata commands):

```sh
sbatch --cpus-per-task=8 --mem=32G --time=03:00:00 --wrap 'module purge; module load stata/18.0; PYTHONPATH=src python tests/smoke_replication.py --directory "$OUT" --stata --public "$RUN_DIRECTORY/raw/public"'
```
