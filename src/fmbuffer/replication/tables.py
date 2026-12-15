"""Run the authors' Stata blocks on one factor source and export their estimates.

Each task stages its declared inputs under the file names that the authors'
program reads, assembles a do-file from the authors' own lines, runs it in a
scratch folder and publishes the declared outputs. Only file locations, the
external benchmark files and the loop drivers that split the work into tasks
differ from the authors' program.
"""
import argparse
import contextlib
import re
import shutil
import tempfile
from pathlib import Path

import pandas as pd

from fmbuffer.buffer.common import random_seed
from . import stata
from .authors_code import AuthorCode, strip_directories

SOURCES = ("archive", "rebuilt")
LAST_MONTH = 202112  # the original paper's sample ends in month 202112
PC_SHARDS = 8
PC_RUNS = 216
ADO = ("estadd", "estout", "estpost", "eststo", "esttab", "unique", "_eststo")
HELPER = Path(__file__).with_name("stata") / "grouped_ols.do"

AUTHOR_FILES = {
    "archive": {
        "fmfactors.dta": "raw/public/archive_factors.dta",
        "fmfactors_daily.dta": "raw/public/archive_factors_daily.dta",
        "industryreturns.dta": "raw/public/archive_industries.dta",
        "industryreturns_daily.dta": "raw/public/archive_industries_daily.dta",
        "characteristicmomentum.dta": "raw/public/characteristic_returns.dta",
        "characteristicmomentum_big.dta": "raw/public/characteristic_large.dta",
        "lewellenmomentum.dta": "raw/public/archive_external_momentum.dta",
        "fm_monthlyfactors3.dta": "raw/public/archive_three_factors_monthly.dta",
        "fm_dailyfactors3.dta": "raw/public/archive_three_factors_daily.dta",
    },
}

REBUILT_INPUTS = "work/replication/rebuilt/inputs/"
AUTHOR_FILES["rebuilt"] = {name: REBUILT_INPUTS + name for name in AUTHOR_FILES["archive"]}
AUTHOR_FILES["rebuilt"]["ff49_industry_momentum.dta"] = REBUILT_INPUTS + "ff49_industry_momentum.dta"
IMOM_MERGE = 'merge 1:1 yyyymm using "ff49_industry_momentum.dta", nogenerate keep(1 3) keepusing(imom2)'

POSTFILE = """postfile out int line str40 dep str30 term double b t n r2 using "estimates.dta", replace
program define record
args line
matrix b=e(b)
matrix v=e(V)
local names : colnames b
local j=0
foreach term of local names {
local ++j
post out (`line') ("`e(depvar)'") ("`term'") (b[1,`j']) (b[1,`j']/sqrt(v[`j',`j'])) (e(N)) (e(r2_a))
}
end
"""
CORRELATION_EXPORT = """matrix C=r(C)
preserve
clear
svmat double C, names(col)
gen str40 rowname=""
local rows : rownames C
local i=0
foreach name of local rows {
local ++i
qui replace rowname="`name'" in `i'
}
export delimited using "correlations.csv", replace
restore"""
ESTIMATES_EXPORT = 'postclose out\nuse "estimates.dta", clear\nexport delimited using "estimates.csv", replace\n'
REGRESSION = re.compile(r"^\s*(qui )?regress ")
STORE = re.compile(r"^\s*estimates store ")
SCALING_CHECK = """use "imom_etc.dta", clear
keep yyyymm imom
merge 1:1 yyyymm using "cstsmom.dta", nogenerate keepusing(csfmom?)
keep if ~missing(csfmom1)
assert yyyymm<=@LAST_MONTH@
foreach var of varlist imom csfmom* {
 qui summ `var'
 qui replace `var' = (0.1 / sqrt(12)) * `var' / `r(sd)'
}
collapse (sd) imom csfmom1 csfmom2
export delimited using "figure_sd.csv", replace
""".replace("@LAST_MONTH@", str(LAST_MONTH))


FILE_ARGUMENT = re.compile(r'\b((?:use|save|using|do)\s+|saving\()"([^"/\n]+)"')


def prelude():
    return 'adopath ++ "@BASE@/ado"\nset linesize 240\n'


def write_do(path, text, base):
    """Write a do-file whose file names are absolute, so that no file is found through the working directory."""
    text = FILE_ARGUMENT.sub(lambda match: f'{match[1]}"{path.parent}/{match[2]}"', text)
    path.write_text(text.replace("@BASE@", str(base)))


def monthly_lines(code, source):
    """Pairs of the authors' line number and text. The rebuilt industry returns carry one classification, so the
    loop over classifications is replaced by its first iteration and the 49-industry momentum series is merged."""
    numbered = lambda first, last: [(n, code.lines[n - 1]) for n in range(first, last + 1)]
    if source == "archive":
        return numbered(1, 1091)
    return (numbered(1, 224) + [(0, "local industryspec=1")] + numbered(239, 363) + numbered(369, 371)
            + [(0, IMOM_MERGE)] + numbered(378, 1091))


def monthly_do(code, source="archive"):
    """The authors' lines for the factor and industry tables with a record call after each regression."""
    parts = []
    for number, line in monthly_lines(code, source):
        parts.append(line)
        if number == 114:
            parts.append('export delimited using "table_1.csv", replace')
        if number == 155:
            parts.append('export delimited using "table_a3.csv", replace')
        if number >= 384 and REGRESSION.match(line):
            parts.append(f"record {number}")
        if number == 989:
            parts.append(CORRELATION_EXPORT)
    body = strip_directories("\n".join(parts))
    return prelude() + POSTFILE + body + "\n" + ESTIMATES_EXPORT + SCALING_CHECK + 'display "MONTHLY_COMPLETE"\n'


def bootstrap_do(code, industries, seed):
    """Table 11 for industries or for factors. The authors' program sets no seed."""
    header = f"set seed {seed}\nlocal industry={int(industries)}\n"
    return prelude() + header + code.cut("industry_bootstrap") + 'export delimited using "draws.csv", replace\ndisplay "BOOTSTRAP_COMPLETE"\n'


def pc_run_do(code):
    text = code.cut("pc_setup") + code.cut("pc_estimation")
    for name in ("fmfactors_clean", "fmfactors_daily_clean"):
        text = text.replace(f'"{name}.dta"', f'"@BASE@/{name}.dta"')
    return ('adopath ++ "@BASE@/ado"\nargs stylectr b_rolling yyyy\n'
            'local factor_style=cond(`stylectr\'==1,"factorret","factorret_in")\n' + text + 'display "PC_COMPLETE"\n')


def pc_table_do(code):
    """Tables 9 and 10 and the two figure curves, with a record call after each stored model."""
    lines = [prelude() + POSTFILE.replace("estimates.dta", "pc_estimates.dta").rstrip("\n")]
    window, section = "", 0
    script = []
    for reverse in (0, 1):
        script.append(f"local breverse={reverse}")
        script.extend(code.cut("pc_table_9").splitlines())
        script.append(f'export delimited using "curve_{reverse}.csv", replace')
    for variant in ("expanding", "scaled_scores", "industry"):
        block = code.cut("pc_table_9").replace("nofactors=2/41", "nofactors=3/3").replace("nofactors'>2", "nofactors'>3")
        if variant == "expanding":
            block = block.replace('"pcfactors_rolling2.dta"', '"pcfactors2.dta"')
        elif variant == "scaled_scores":
            block = block.replace("pc2 - pc1", "spc2 - spc1")
        else:
            block = block.replace('local depvar = "composite"', 'local depvar = "imom"')
        script.extend(("local breverse=0", block, f'gen str16 variant = "{variant}"',
                       f'export delimited using "curve_{variant}.csv", replace'))
    for name in ("rolling", "expanding"):
        block = code.cut("pc_table_10")
        if name == "rolling":
            block = block.replace('"pcfactors2.dta"', '"pcfactors_rolling2.dta"')
        script.append(f'global win "{name}"')
        script.extend(block.splitlines())
        script.append("")
    for line in script:
        lines.append(line)
        if line.startswith("global win"):
            window, section = line.split('"')[1], 0
        if line.startswith("* Does PC"):
            section = 1
        if STORE.match(line):
            model = line.strip().split()[-1]
            base = (1000 if window == "rolling" else 2000) + 100 * section + 10 * ("abcde".index(model[4]) + 1)
            lines.append(f"local key={base}+{model[5:]}")
            lines.append("record `key'")
    closing = 'postclose out\nuse "pc_estimates.dta", clear\nexport delimited using "pc_estimates.csv", replace\ndisplay "PC_TABLES_COMPLETE"\n'
    return "\n".join(lines) + "\n" + closing


def systematic_setup(code, rolling=False):
    """Principal components in the three-month regressions are the expanding ones."""
    text = code.cut("systematic_setup")
    if not rolling:
        for name in ("pcfactors", "daily_pc_factors"):
            text = text.replace(f'"{name}_rolling1.dta"', f'"{name}1.dta"')
    return text


def beta_do(code, number, rolling=False):
    """One horizon and factor set of the systematic-industry regressions, or Table 7 for number 0."""
    if number == 0:
        return (prelude() + HELPER.read_text() + "\n" + code.cut("industry_loadings")
                + 'export delimited using "table7.csv", replace\ndisplay "BETA_COMPLETE"\n')
    horizon = 60 if number == 2 else 3
    start = 6 if number == 3 else 1
    text = prelude() + f"local lookback={horizon}\nforvalues iset={start}/{start + 4} {{\n" + systematic_setup(code, rolling)
    text += f"if `iset'>{start} {{\n" + code.cut("systematic_append")
    text += f"forvalues iset={start}/{start + 4} {{\n" + code.cut("systematic_estimation").replace("systematic3.dta", f"systematic{horizon}.dta")
    text += f"if `iset'>{start} {{\n" + code.cut("systematic_stack")
    # The PC panel repeats the industry-only benchmark from Table 8 on the same observations.
    text += (code.cut("table_8_pc_setup") + code.cut("table_8_pc_industry")) if number == 3 else code.cut("table_8_industry")
    text += 'estimates save "last", replace\n'
    text += code.cut("table_8_pc_tail") if number == 3 else code.cut("table_8_systematic")
    return instrument_betas(text) + 'display "BETA_COMPLETE"\n'


def instrument_betas(text):
    """Add a record call after each stored model from the point where the strategies are loaded."""
    start = text.index('use "imoms.dta"')
    lines = [prelude() + POSTFILE.rstrip("\n"), *text[len(prelude()):start].splitlines()]
    section = 0
    for line in text[start:].splitlines():
        if line.startswith("estimates clear"):
            section += 1
        lines.append(line)
        if line.strip().startswith("estimates store "):
            model = line.strip().split()[-1]
            lines.append(f"local key={100 * section + (10 if model[4] == 'a' else 20)}+{model[5:]}")
            lines.append("record `key'")
    return "\n".join(lines) + "\n" + ESTIMATES_EXPORT


@contextlib.contextmanager
def make_folder():
    """A scratch folder holding the Stata helper commands; it is removed afterwards."""
    scratch = Path(tempfile.mkdtemp(prefix="stata."))
    try:
        ado = scratch / "ado"
        ado.mkdir()
        for name in ADO:
            shutil.copy(Path("raw/public/stata_ado") / f"{name}.ado", ado / f"{name}.ado")
        yield scratch
    finally:
        if Path.cwd() != Path("/job"):  # inside the sandbox the scratch folder is memory that disappears with the task
            shutil.rmtree(scratch, ignore_errors=True)


def link_author_files(scratch, source, names):
    for name in names:
        (scratch / name).symlink_to(Path(AUTHOR_FILES[source][name]).resolve())


def stage_external(scratch):
    factors = pd.read_csv("work/replication/external_factors.csv")
    for name in ("fffactors.dta", "fffactors_2021dec.dta"):
        factors.to_stata(scratch / name, write_index=False, version=118)
    pd.read_csv("work/replication/q_factors.csv").to_stata(scratch / "qfactors.dta", write_index=False, version=118)


def stage_derived(scratch, source, names):
    for name in names:
        (scratch / name).symlink_to(Path(f"work/replication/{source}/{DERIVED[name]}").resolve())


DERIVED = {
    "fmfactors_clean.dta": "fmfactors_clean.dta",
    "fmfactors_daily_clean.dta": "fmfactors_daily_clean.dta",
    "temp_factors2.dta": "scaled_factors.dta",
    "imom_etc.dta": "industry_strategies.dta",
    "characteristicmomentum_strategies.dta": "characteristic_strategies.dta",
}


def publish(scratch, mapping, source):
    for name, destination in mapping.items():
        target = Path(destination.format(source=source))
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(scratch / name, target)


def check_sample(scratch):
    for name, key, last in (("fmfactors.dta", "yyyymm", LAST_MONTH), ("industryreturns.dta", "yyyymm", LAST_MONTH)):
        if (scratch / name).exists() and pd.read_stata(scratch / name, columns=[key])[key].max() > last:
            raise ValueError(f"{name} extends beyond the original sample")


def author_code():
    return AuthorCode.read(Path("raw/public/momentum_commands.do"))


MONTHLY_OUTPUTS = {
    "estimates.csv": "results/replication/{source}/monthly_estimates.csv",
    "table_1.csv": "results/replication/{source}/table_1_raw.csv",
    "table_a3.csv": "results/replication/{source}/table_a3_raw.csv",
    "correlations.csv": "results/replication/{source}/monthly_correlations.csv",
    "figure_sd.csv": "results/replication/{source}/figure_a1_scale.csv",
    "fmfactors_clean.dta": "work/replication/{source}/fmfactors_clean.dta",
    "fmfactors_daily_clean.dta": "work/replication/{source}/fmfactors_daily_clean.dta",
    "temp_factors2.dta": "work/replication/{source}/scaled_factors.dta",
    "imom_etc.dta": "work/replication/{source}/industry_strategies.dta",
    "characteristicmomentum_strategies.dta": "work/replication/{source}/characteristic_strategies.dta",
    "cstsmom.dta": "work/replication/{source}/factor_strategies.dta",
}


def run_monthly(source):
    names = ["fmfactors.dta", "fmfactors_daily.dta", "industryreturns.dta", "characteristicmomentum.dta",
             "characteristicmomentum_big.dta", "lewellenmomentum.dta"]
    if source == "rebuilt":
        names.append("ff49_industry_momentum.dta")
    with make_folder() as scratch:
        link_author_files(scratch, source, names)
        check_sample(scratch)
        stage_external(scratch)
        write_do(scratch / "monthly.do", monthly_do(author_code(), source), scratch)
        stata.run(scratch / "monthly.do", "MONTHLY_COMPLETE")
        publish(scratch, MONTHLY_OUTPUTS, source)


def run_bootstrap(source, industries, seed):
    with make_folder() as scratch:
        link_author_files(scratch, source, ("industryreturns.dta",))
        stage_derived(scratch, source, ("temp_factors2.dta",))
        write_do(scratch / "bootstrap.do", bootstrap_do(author_code(), industries, seed), scratch)
        stata.run(scratch / "bootstrap.do", "BOOTSTRAP_COMPLETE")
        name = "industries" if industries else "factors"
        publish(scratch, {"draws.csv": f"results/replication/{{source}}/bootstrap_{name}.csv"}, source)


def pc_runs(shard):
    for index in range(shard, PC_RUNS, PC_SHARDS):
        yield 1968 + index // 4, 1 + index % 2, index // 2 % 2


def run_pc_shard(source, shard):
    with make_folder() as scratch:
        stage_derived(scratch, source, ("fmfactors_clean.dta", "fmfactors_daily_clean.dta"))
        program = pc_run_do(author_code())
        pieces = {"monthly": [], "daily": []}
        for year, style, rolling in pc_runs(shard):
            folder = scratch / "pc" / f"{year}_{style}_{rolling}"
            folder.mkdir(parents=True)
            write_do(folder / "pc.do", program, scratch)
            stata.run(folder / "pc.do", "PC_COMPLETE", [str(style), str(rolling), str(year)])
            name = ("_rolling" if rolling else "") + str(style)
            for kind, prefix in (("monthly", "pcfactors"), ("daily", "daily_pc_factors")):
                frame = pd.read_stata(folder / f"{prefix}{name}.dta")
                pieces[kind].append(frame.assign(style=style, rolling=rolling))
        for kind, frames in pieces.items():
            out = Path(f"work/replication/{source}/pc_{kind}_shard_{shard}.parquet")
            out.parent.mkdir(parents=True, exist_ok=True)
            pd.concat(frames, ignore_index=True).to_parquet(out, index=False)


def stage_pc_files(scratch, source, kind, wanted):
    """Concatenate the shards into the principal-component files that the authors' program reads."""
    frames = pd.concat([pd.read_parquet(f"work/replication/{source}/pc_{kind}_shard_{k}.parquet") for k in range(PC_SHARDS)], ignore_index=True)
    prefix = "pcfactors" if kind == "monthly" else "daily_pc_factors"
    # Daily observations are scored separately for each estimation month that includes them.
    key = ["yyyymm", "factorid"] if kind == "monthly" else ["yyyymm", "yyyymmdd"]
    for (style, rolling), part in frames.groupby(["style", "rolling"]):
        if (style, rolling) not in wanted:
            continue
        part = part.drop(columns=["style", "rolling"])
        if part.duplicated(key).any():
            raise ValueError(f"Duplicate principal-component rows in {prefix}")
        part.sort_values(key).to_stata(scratch / (prefix + ("_rolling" if rolling else "") + str(style) + ".dta"), write_index=False, version=118)


def run_pc_tables(source):
    with make_folder() as scratch:
        stage_derived(scratch, source, ("imom_etc.dta", "characteristicmomentum_strategies.dta"))
        stage_pc_files(scratch, source, "monthly", {(2, 0), (2, 1)})
        write_do(scratch / "pc_tables.do", pc_table_do(author_code()), scratch)
        stata.run(scratch / "pc_tables.do", "PC_TABLES_COMPLETE")
        alternatives = pd.concat([pd.read_csv(scratch / f"curve_{variant}.csv")
                                  for variant in ("expanding", "scaled_scores", "industry")], ignore_index=True)
        alternatives[["variant", "nofactors", "imom_talpha_net1"]].to_csv(scratch / "curve_alternatives.csv", index=False)
        publish(scratch, {"curve_alternatives.csv": "results/replication/{source}/curve_alternatives.csv",
                          "pc_estimates.csv": "results/replication/{source}/pc_estimates.csv",
                          "curve_0.csv": "results/replication/{source}/curve_high_first.csv",
                          "curve_1.csv": "results/replication/{source}/curve_low_first.csv"}, source)


def industry_wide(path, key):
    data = pd.read_stata(path, columns=[key, "industryid", "mgindustryret"], convert_categoricals=False)
    data = data[data.industryid <= 20]
    wide = data.pivot(index=key, columns="industryid", values="mgindustryret")
    wide.columns = [f"mg_{int(i)}" for i in wide.columns]
    return wide.reset_index()


def run_beta(source, number, rolling=False):
    with make_folder() as scratch:
        link_author_files(scratch, source, ("fm_monthlyfactors3.dta", "fm_dailyfactors3.dta"))
        if number == 0:
            link_author_files(scratch, source, ("industryreturns_daily.dta",))
        else:
            industry_wide(AUTHOR_FILES[source]["industryreturns.dta"], "yyyymm").to_stata(scratch / "mgindustryreturns_monthly.dta", write_index=False, version=118)
            industry_wide(AUTHOR_FILES[source]["industryreturns_daily.dta"], "yyyymmdd").to_stata(scratch / "mgindustryreturns_daily.dta", write_index=False, version=118)
        stage_external(scratch)
        if number == 3:
            for kind in ("monthly", "daily"):
                stage_pc_files(scratch, source, kind, {(1, int(rolling))})
        write_do(scratch / "beta.do", beta_do(author_code(), number, rolling), scratch)
        stata.run(scratch / "beta.do", "BETA_COMPLETE")
        if number == 0:
            publish(scratch, {"table7.csv": "results/replication/{source}/table_7_raw.csv"}, source)
        else:
            flavor = "_rolling" if rolling else ""
            publish(scratch, {"estimates.csv": f"results/replication/{{source}}/beta_{number}{flavor}_estimates.csv"}, source)


PARTS = {
    "monthly": lambda source, seed: run_monthly(source),
    "bootstrap_industries": lambda source, seed: run_bootstrap(source, True, seed),
    "bootstrap_factors": lambda source, seed: run_bootstrap(source, False, seed),
    "pc_tables": lambda source, seed: run_pc_tables(source),
    **{f"pc_shard_{k}": (lambda source, seed, k=k: run_pc_shard(source, k)) for k in range(PC_SHARDS)},
    **{f"beta_{k}": (lambda source, seed, k=k: run_beta(source, k)) for k in range(4)},
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("source", choices=SOURCES)
    parser.add_argument("part", choices=sorted(PARTS))
    parser.add_argument("--rolling", action="store_true", help="Use rolling principal components for the archive industry regressions")
    args = parser.parse_args()
    if args.rolling:
        if (args.source, args.part) != ("archive", "beta_3"):
            parser.error("--rolling is available for archive beta_3")
        run_beta(args.source, 3, rolling=True)
    else:
        PARTS[args.part](args.source, random_seed(args.root))


if __name__ == "__main__":
    main()
