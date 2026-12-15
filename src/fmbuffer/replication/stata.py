"""Locate a Stata installation and run do-files in batch mode.

Stata is commercial software. Tasks that need it are gated by the launcher
option --skip-stata. A reader without a license omits them and receives every
other result.
"""
import glob
import os
from pathlib import Path
import re
import shutil
import subprocess

EXECUTABLES = ("stata-se", "stata-mp", "stata")
INSTALLATIONS = ("/usr/licensed/stata*", "/usr/local/stata*", "/usr/local/bin", "/opt/stata*", "/Applications/Stata/StataSE.app/Contents/MacOS")
ERROR = re.compile(r"^r\(\d+\);", re.M)


class StataUnavailable(RuntimeError):
    pass


def locate():
    """Return the Stata executable: FMBUFFER_STATA, the search path, then common installation folders."""
    explicit = os.environ.get("FMBUFFER_STATA")
    if explicit:
        if not Path(explicit).is_file():
            raise StataUnavailable(f"FMBUFFER_STATA does not name a file: {explicit}")
        return explicit
    for name in EXECUTABLES:
        found = shutil.which(name)
        if found:
            return found
    for pattern in INSTALLATIONS:
        for folder in sorted(glob.glob(pattern), reverse=True):
            for name in EXECUTABLES:
                candidate = Path(folder) / name
                if candidate.is_file() and os.access(candidate, os.X_OK):
                    return str(candidate)
    raise StataUnavailable("Stata was not found. Set FMBUFFER_STATA or run the launcher with --skip-stata.")


def check_log(text, marker):
    """A batch run exits with status zero after a Stata error, so the log decides."""
    errors = ERROR.findall(text)
    if errors:
        raise RuntimeError(f"Stata reported {errors[0]}")
    if not re.search(rf"^{re.escape(marker)}$", text, re.M):
        raise RuntimeError(f"Stata log does not end with {marker}")


def run(do_path, marker, arguments=(), executable=None, timeout=None, defined=None):
    """Run do_path in the console and verify the output. Returns the output text.

    The commands come through standard input so that Stata writes no log file next to the process; every file the
    program names has an absolute path. Globals in `defined` are set before the program starts.
    """
    executable = executable or locate()
    do_path = Path(do_path)
    commands = "".join(f'global {name} "{value}"\n' for name, value in (defined or {}).items())
    commands += " ".join([f'do "{do_path}"', *arguments]) + "\nexit, clear\n"
    result = subprocess.run([executable, "-q"], input=commands, cwd=do_path.parent, timeout=timeout,
                            capture_output=True, text=True)
    text = result.stdout
    if result.returncode:
        raise RuntimeError(f"Stata exit status {result.returncode}: {result.stderr[-400:]}")
    try:
        check_log(text, marker)
    except RuntimeError as exc:
        raise RuntimeError(f"{exc} in {do_path}. Last lines: {text[-600:]}") from exc
    return text
