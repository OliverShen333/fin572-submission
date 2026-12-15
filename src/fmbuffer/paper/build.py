"""Build the manuscript only when numeric and object coverage is complete."""
import argparse
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile

from fmbuffer.runner.receipts import digest
from .text_numbers import OUTSIDE, uncomputed_claims, used_keys


def coverage(root):
    numbers = json.loads(Path("results/text_numbers.json").read_text())
    used = used_keys(root / "paper")
    bindings = json.loads((root / "paper/number_bindings.json").read_text())
    if used != set(bindings):
        raise ValueError("paper/number_bindings.json and the numbers in the manuscript source disagree: "
                         f"unbound keys {sorted(used - set(bindings))[:5]}, unused bindings {sorted(set(bindings) - used)[:5]}")
    typed = uncomputed_claims(root / "paper")
    outside = sum(row["reason"] == OUTSIDE for row in typed)
    print(f"Typed numbers: {len(typed)}, of which {outside} are computed outside the package", flush=True)
    missing = sorted(used-set(numbers["values"]))
    main = (root / "paper/main.tex").read_text()
    inputs = re.findall(r"\\input\{(ext/[^}]+)\}", main)
    figures = re.findall(r"\\includegraphics(?:\[[^]]*\])?\{([^}]+)\}", main)
    absent = [name for name in inputs if not Path("paper_build/tables", Path(name).name).with_suffix(".tex").is_file()]
    absent.extend(name for name in figures if not Path("paper_build", name).is_file())
    long_tables = sum(path.read_text().count(r'\begin{longtable}') for path in Path('paper_build/tables').glob('*.tex'))
    return dict(used_keys=len(used), resolved_keys=len(used)-len(missing), missing_keys=missing, typed_numbers=len(typed), typed_numbers_outside_package=outside,
                table_objects=main.count(r'\begin{table}')+long_tables, table_includes=len(inputs), figure_objects=len(figures), missing_objects=absent)


def run(root):
    measured = coverage(root)
    Path("paper_build/coverage.json").write_text(json.dumps(measured, indent=2) + "\n")
    if measured["missing_keys"] or measured["missing_objects"]:
        raise ValueError("Manuscript coverage is incomplete; see coverage.json")
    # The sandbox removes its runtime filesystem when the document task exits.
    build = Path(tempfile.mkdtemp())
    shutil.copytree(root / "paper", build, dirs_exist_ok=True)
    for path in build.rglob("*"):
        path.chmod(0o755 if path.is_dir() else 0o644)
    build.chmod(0o755)
    (build / "ext").mkdir(exist_ok=True)
    for source in Path("paper_build/tables").glob("*.tex"):
        shutil.copyfile(source, build / "ext" / source.name)
    shutil.copytree("paper_build/figures", build / "figures", dirs_exist_ok=True)
    shutil.copyfile("paper_build/numbers.tex", build / "numbers.tex")
    latex = ("pdflatex", "-halt-on-error", "-interaction=nonstopmode", "-output-directory="+str(build), str(build/"main.tex"))
    environment = dict(os.environ, TEXINPUTS=str(build)+"//:", BIBINPUTS=str(build)+":",
                       TEXFORMATS='/var/lib/texmf/web2c//:', openout_any="r")
    for command in (latex, ("bibtex", str(build/"main")), latex, latex):
        result = subprocess.run(command, env=environment, capture_output=True, text=True)
        if result.returncode:
            raise RuntimeError("Document command error: " + result.stdout[-3000:] + result.stderr[-1000:])
    log = (build / "main.log").read_text()
    if "Undefined control sequence" in log or "undefined references" in log or "undefined citations" in log:
        lines = [line for line in log.splitlines() if "ndefined" in line][:5]
        raise ValueError("The LaTeX log reports an undefined command, reference or citation: " + " | ".join(lines))
    pages = re.search(r"Output written on .*?\((\d+) pages?", log)
    if not pages:
        raise ValueError("LaTeX page count unavailable")
    shutil.copyfile(build / "main.pdf", "paper_build/manuscript.pdf")
    measured.update(pages=int(pages.group(1)), pdf_sha256=digest(Path("paper_build/manuscript.pdf")),
                    layout_warnings=[line for line in log.splitlines() if 'Overfull' in line or 'Float too large' in line])
    Path("paper_build/measurements.json").write_text(json.dumps(measured, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    run(parser.parse_args().root)


if __name__ == "__main__":
    main()
