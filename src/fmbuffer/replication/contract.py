"""Declarations of the replication tasks, built from the modules that run them.

The launcher reads config/stages.toml; tests/test_replication.py checks that the file agrees with these declarations.
"""
from . import cells, decomposition, model_variants, paper_comparison, simulation, tables

ADO = [f"raw/public/stata_ado/{name}.ado" for name in tables.ADO]
PROGRAM = "raw/public/momentum_commands.do"
FILLED = ["work/replication/external_factors.csv", "work/replication/q_factors.csv"]
PUBLIC_INPUTS = {
    "external_factors": ["raw/public/ff3_monthly_vintage.zip", "raw/public/ff_sample_monthly.zip",
                         "raw/public/ff_momentum_monthly_vintage.zip", "raw/public/q_factors_short.csv"],
}


def author_files(source, names):
    return [tables.AUTHOR_FILES[source][name] for name in names]


SHARD_NAMES = "abcdefgh"
BETA_NAMES = {0: "loadings", 1: "systematic_three", 2: "systematic_sixty", 3: "systematic_components"}


REBUILT_SUPPLIED = ["fmfactors_daily.dta", "industryreturns.dta", "industryreturns_daily.dta", "characteristicmomentum.dta",
                    "characteristicmomentum_big.dta", "lewellenmomentum.dta", "fm_monthlyfactors3.dta", "fm_dailyfactors3.dta",
                    "ff49_industry_momentum.dta"]


def upstream(source):
    """Tasks that supply the files that the authors' archive provides, when the source is not the archive."""
    return [] if source == "archive" else ["rebuilt_monthly_factors", "rebuilt_replication_inputs"]


def rebuilt_inputs():
    folder = tables.REBUILT_INPUTS
    return {
        "rebuilt_monthly_factors": dict(
            kind="compute", entry="fmbuffer.replication.inputs", args=["rebuilt_monthly"],
            inputs=sorted(["work/rebuilt_training_panel.csv.gz", "work/rebuilt_validation_panel.csv.gz", PROGRAM]),
            outputs=[folder + "fmfactors.dta"], parents=["factor_panel"], gate="optional"),
        "rebuilt_replication_inputs": dict(
            kind="boundary", entry="", args=[], inputs=[], outputs=sorted(folder + name for name in REBUILT_SUPPLIED),
            parents=["factor_panel"], gate="optional"),
    }


def specs(source):
    work = f"work/replication/{source}"
    results = f"results/replication/{source}"
    monthly_outputs = [value.format(source=source) for value in tables.MONTHLY_OUTPUTS.values()]
    shards = {kind: [f"{work}/pc_{kind}_shard_{k}.parquet" for k in range(tables.PC_SHARDS)] for kind in ("monthly", "daily")}
    base = [PROGRAM, *ADO]
    result = {}

    def add(name, part, inputs, outputs, parents, gate="stata"):
        result[name] = dict(kind="compute", entry="fmbuffer.replication.tables", args=[source, part],
                            inputs=sorted(inputs), outputs=sorted(outputs), parents=sorted(parents),
                            gate=[gate, "optional"] if source == "rebuilt" else gate)

    first = f"{source}_monthly"
    names = ["fmfactors.dta", "fmfactors_daily.dta", "industryreturns.dta", "characteristicmomentum.dta",
             "characteristicmomentum_big.dta", "lewellenmomentum.dta"]
    if source != "archive":
        names.append("ff49_industry_momentum.dta")
    add(first, "monthly", base + FILLED + author_files(source, names), monthly_outputs, ["replication_inputs", *upstream(source)])
    for name, label in (("industries", "industries"), ("factors", "factors")):
        add(f"{source}_bootstrap_{name}", f"bootstrap_{label}", base + [f"{work}/scaled_factors.dta"]
            + author_files(source, ["industryreturns.dta"]), [f"{results}/bootstrap_{name}.csv"], [first])
    for k in range(tables.PC_SHARDS):
        add(f"{source}_pc_shard_{SHARD_NAMES[k]}", f"pc_shard_{k}", base + [f"{work}/fmfactors_clean.dta", f"{work}/fmfactors_daily_clean.dta"],
            [f"{work}/pc_monthly_shard_{k}.parquet", f"{work}/pc_daily_shard_{k}.parquet"], [first])
    shard_parents = [f"{source}_pc_shard_{SHARD_NAMES[k]}" for k in range(tables.PC_SHARDS)]
    add(f"{source}_pc_tables", "pc_tables", base + [f"{work}/industry_strategies.dta", f"{work}/characteristic_strategies.dta"] + shards["monthly"],
        [f"{results}/pc_estimates.csv", f"{results}/curve_high_first.csv", f"{results}/curve_low_first.csv",
         f"{results}/curve_alternatives.csv"], shard_parents)
    systematic = base + FILLED + author_files(source, ["fm_monthlyfactors3.dta", "fm_dailyfactors3.dta"])
    add(f"{source}_{BETA_NAMES[0]}", "beta_0", systematic + author_files(source, ["industryreturns_daily.dta"]), [f"{results}/table_7_raw.csv"], ["replication_inputs", *upstream(source)])
    industry = author_files(source, ["industryreturns.dta", "industryreturns_daily.dta"])
    add(f"{source}_{BETA_NAMES[1]}", "beta_1", systematic + industry, [f"{results}/beta_1_estimates.csv"], ["replication_inputs", *upstream(source)])
    add(f"{source}_{BETA_NAMES[2]}", "beta_2", systematic + industry, [f"{results}/beta_2_estimates.csv"], ["replication_inputs", *upstream(source)])
    add(f"{source}_{BETA_NAMES[3]}", "beta_3", systematic + industry + shards["monthly"] + shards["daily"],
        [f"{results}/beta_3_estimates.csv"], shard_parents)
    if source == "archive":
        add("archive_systematic_rolling", "beta_3", systematic + industry + shards["monthly"] + shards["daily"],
            [cells.ROLLING_PC_BETAS], shard_parents)
        result["archive_systematic_rolling"]["args"].append("--rolling")
        result["replication_cells_rolling_components"] = dict(
            kind="compare", entry="fmbuffer.replication.cells", args=["rolling_components"],
            inputs=sorted([cells.REGISTER, cells.ORDINARY_BETAS, cells.ROLLING_PC_BETAS]),
            outputs=[cells.ROLLING_PC_CELLS], parents=["archive_systematic_rolling", "archive_systematic_three"], gate="stata")
        result["archive_model_variants"] = dict(
            kind="compute", entry="fmbuffer.replication.model_variants", args=[],
            inputs=sorted([model_variants.FACTOR_INPUT, model_variants.STRATEGY_INPUT,
                           model_variants.BENCHMARK_INPUT, model_variants.Q_INPUT]),
            outputs=sorted([model_variants.A3_OUTPUT, model_variants.A6_OUTPUT]),
            parents=[first], gate="stata")
        result["archive_decomposition"] = dict(
            kind="compute", entry="fmbuffer.replication.decomposition", args=[],
            inputs=sorted([decomposition.FACTORS, decomposition.INDUSTRIES]), outputs=[decomposition.OUTPUT],
            parents=[first], gate="stata")
    return result


def assembly(source):
    results = f"results/replication/{source}"
    inputs = [f"{results}/monthly_estimates.csv", f"{results}/pc_estimates.csv", f"{results}/table_7_raw.csv",
              f"{results}/bootstrap_industries.csv", f"{results}/bootstrap_factors.csv",
              *[f"{results}/beta_{k}_estimates.csv" for k in (1, 2, 3)]]
    parents = [f"{source}_pc_tables", f"{source}_bootstrap_industries", f"{source}_bootstrap_factors", *[f"{source}_{name}" for name in BETA_NAMES.values()]]
    return dict(kind="compute", entry="fmbuffer.replication.assemble", args=[source], inputs=sorted(inputs),
                outputs=[f"results/tables_{source}.csv"], parents=sorted(parents), gate=["stata", "optional"])


def inputs_task():
    return dict(kind="compute", entry="fmbuffer.replication.inputs", args=[], inputs=sorted(PUBLIC_INPUTS["external_factors"]),
                outputs=sorted(FILLED), parents=["acquire_public"], gate="")


def cells_task(source):
    results = f"results/replication/{source}"
    inputs = ["reference/replication_registers/printed_cells.csv", f"{results}/table_1_raw.csv", f"{results}/table_a3_raw.csv",
              f"{results}/monthly_estimates.csv", f"{results}/monthly_correlations.csv", f"{results}/pc_estimates.csv",
              f"{results}/beta_1_estimates.csv", f"{results}/beta_2_estimates.csv", f"{results}/beta_3_estimates.csv",
              f"{results}/curve_high_first.csv", f"{results}/curve_low_first.csv", f"{results}/table_7_raw.csv",
              f"{results}/bootstrap_industries.csv", f"{results}/bootstrap_factors.csv", f"{results}/figure_a1_scale.csv"]
    return dict(kind="compare", entry="fmbuffer.replication.cells", args=[source], inputs=sorted(inputs),
                outputs=[f"results/replication_cells_{source}.csv", f"results/replication_summary_{source}.csv"],
                parents=assembly(source)["parents"], gate=["stata", "optional"] if source == "rebuilt" else "stata")


def archive_strategies_task():
    return dict(kind="compute", entry="fmbuffer.replication.archive_strategies", args=[],
                inputs=sorted(["raw/public/archive_factors.dta", "raw/public/archive_industries.dta", PROGRAM, FILLED[0]]),
                outputs=sorted(["results/archive_replication.csv", "results/archive_spanning.csv", "results/archive_strategy_returns.csv"]),
                parents=["replication_inputs"], gate="")


def blocks(source):
    named = {**({"replication_inputs": inputs_task(), "archive_replication": archive_strategies_task()}
                if source == "archive" else rebuilt_inputs()), **specs(source),
             f"original_tables_{source}": assembly(source), f"replication_cells_{source}": cells_task(source)}
    return named


def manuscript_blocks():
    parents = {
        "archive": (["replication_cells_archive", "replication_cells_rolling_components"], "stata"),
        "spanning": (["archive_replication"], ""),
        "simulation": (["replication_simulation"], "optional"),
        "variance": (["replication_simulation_variance"], "optional"),
        "models": (["archive_model_variants", "replication_cells_archive"], "stata"),
        "decomposition": (["archive_decomposition"], "stata"),
        "stock": (["replication_cells_archive", "stock_level"], ["stock", "stata"]),
    }
    return {
        f"replication_manuscript_{group}": dict(
            kind="compare", entry="fmbuffer.replication.paper_comparison", args=[group],
            inputs=sorted([paper_comparison.REGISTER.format(group), *sources.values()]),
            outputs=[paper_comparison.OUTPUT.format(group)], parents=parents[group][0], gate=parents[group][1])
        for group, sources in paper_comparison.SOURCES.items()
    }


def stock_blocks():
    """The optional stock-level tasks: inputs, betas, Table 11 for stocks, Table 12 and IA Table A2."""
    from . import stock_level as level

    work = "work/stock_level"
    results = "results/replication/stock_level"
    named = {}

    def add(name, kind, entry, args, inputs, outputs, parents):
        named[name] = dict(kind=kind, entry=entry, args=args, inputs=sorted(inputs), outputs=sorted(outputs),
                           parents=sorted(set(parents)),
                           gate="stock" if args[0] in {"monthly", "daily"} else ["stock", "stata"])

    module = "fmbuffer.replication.stock_level"
    monthly_outputs = [f"{work}/monthly.dta", f"{work}/membership.parquet", f"{work}/factors_monthly.dta", f"{work}/factors_daily.parquet"]
    add("stock_inputs_monthly", "compute", module, ["monthly"],
        ["raw/wrds/base/crsp_monthly.csv.gz", "raw/wrds/extension/crsp_monthly.csv.gz",
         "raw/public/archive_three_factors_monthly.dta", "raw/public/archive_three_factors_daily.dta"],
        monthly_outputs, ["acquire_public", "acquire_wrds"])
    letters = level.SHARD_NAMES
    for k in range(level.SHARDS):
        add(f"stock_inputs_daily_{letters[k]}", "compute", module, ["daily", str(k)],
            [f"{work}/membership.parquet", f"{work}/factors_daily.parquet", *[level.daily_file(year) for year in level.years(k)]],
            [f"{work}/daily_{year}.dta" for year in level.years(k)], ["stock_inputs_monthly"])
    shard_of = {year: k for k in range(level.SHARDS) for year in level.years(k)}
    for k in range(level.SHARDS):
        needed = {year + offset for year in level.years(k) for offset in (0, -1) if year + offset >= level.FIRST_YEAR}
        add(f"stock_betas_{letters[k]}", "compute", module, ["betas", str(k)], [f"{work}/daily_{year}.dta" for year in needed],
            [f"{work}/betas_{year}.parquet" for year in level.years(k)],
            [f"stock_inputs_daily_{letters[shard_of[year]]}" for year in needed])
    for g in range(level.GROUPS):
        add(f"stock_bootstrap_{level.GROUP_NAMES[g]}", "compute", module, ["bootstrap", str(g)], [f"{work}/monthly.dta"],
            [f"{results}/bootstrap_{g + 1}.csv"], ["stock_inputs_monthly"])
    beta_files = [f"{work}/betas_{year}.parquet" for year in range(level.FIRST_YEAR, level.LAST_YEAR + 1)]
    add("stock_tables", "compute", module, ["tables"],
        [f"{work}/monthly.dta", f"{work}/factors_monthly.dta", "raw/public/archive_industries.dta", *FILLED[:1], *beta_files],
        [f"{results}/panelA.csv", f"{results}/panelB.csv", f"{results}/regressions.csv"],
        ["replication_inputs", *[f"stock_betas_{letters[k]}" for k in range(level.SHARDS)]])
    add("stock_level", "compare", module, ["cells"],
        [level.REGISTER, *[f"{results}/bootstrap_{g + 1}.csv" for g in range(level.GROUPS)],
         f"{results}/panelA.csv", f"{results}/panelB.csv", f"{results}/regressions.csv"],
        ["results/stock_level.csv"], ["stock_tables", *[f"stock_bootstrap_{level.GROUP_NAMES[g]}" for g in range(level.GROUPS)]])
    return named


def simulation_blocks():
    entry = "fmbuffer.replication.simulation"
    named = {}
    for shard, letter in enumerate(SHARD_NAMES):
        named[f"replication_simulation_{letter}"] = dict(kind="compute", entry=entry, args=["simulate", "--shard", str(shard)],
                                                         inputs=[], outputs=[str(simulation.shard_path(shard))], parents=[], gate="optional")
    named["replication_simulation"] = dict(kind="compare", entry=entry, args=["compare"], parents=list(named),
                                           inputs=[simulation.REGISTER, *[str(simulation.shard_path(i)) for i in range(simulation.SHARDS)]],
                                           outputs=[simulation.RESULT], gate="optional")
    for shard, letter in enumerate(SHARD_NAMES):
        named[f"simulation_variance_{letter}"] = dict(
            kind="compute", entry=entry, args=["variance", "--shard", str(shard)],
            inputs=[], outputs=[str(simulation.variance_path(shard))], parents=[], gate="optional")
    named["replication_simulation_variance"] = dict(
        kind="compare", entry=entry, args=["compare_variance"],
        inputs=[simulation.REGISTER, *[str(simulation.variance_path(i)) for i in range(simulation.SHARDS)]],
        outputs=[simulation.VARIANCE_RESULT], parents=[f"simulation_variance_{letter}" for letter in SHARD_NAMES],
        gate="optional")
    return named
