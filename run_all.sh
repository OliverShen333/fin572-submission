#!/usr/bin/env bash
set -euo pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export PYTHONPATH="$root/src"
export PYTHONDONTWRITEBYTECODE=1
python="${FMBUFFER_PYTHON:-}"
if [[ -z "$python" ]]; then
    for argument in "$@"; do
        case "$argument" in
            -h|--help)
                cat <<'HELP'
Usage: run_all.sh --workdir DIR [--local | --slurm] [--detach] [--status]
                  [--only TASK[,TASK]] [--max-running N] [--skip-stata]
                  [--with-stock-level] [--with-optional] [--wrds-user NAME] [--verify-raw]

  --workdir DIR       Run directory; it holds raw data, work files, results and receipts
  --local             Run tasks as processes on this machine instead of submitting them to Slurm
  --slurm             Submit tasks as Slurm arrays (the default)
  --detach            Run the controller in the background and return at once
  --status            Print the state of each task of the run directory and exit
  --only TASKS        Comma-separated task targets; their parents are added
  --max-running N     Tasks running at the same time (default: max_running in config/resources.toml)
  --skip-stata        Omit the tasks that need Stata and everything that depends on them
  --with-stock-level  Include the stock-level tasks (Stata, large daily files)
  --with-optional     Allow optional evidence named through --only (requires --only)
  --wrds-user NAME    WRDS user name (default: WRDS_USERNAME or PGUSER)
  --verify-raw        Verify supplied WRDS exports against config/wrds_manifest.csv instead of downloading
HELP
                exit 0
                ;;
        esac
    done
    python="$(python3 -m fmbuffer.runner.bootstrap_environment --root "$root" "$@")"
fi
exec "$python" -m fmbuffer.runner.driver --root "$root" "$@"
