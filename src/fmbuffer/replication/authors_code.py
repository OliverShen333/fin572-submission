"""Cut the authors' Stata programs into blocks and adapt only their file paths.

The authors' program is a single long do-file that reads and writes files in
their own folders. Each block below is a line range of that file. The text of a
block is never edited except for the directory part of file names (every file
lives in the current directory of the task) and for the few driver lines that
replace a loop header or select a branch. Anchors guard against cutting a
different version of the file.
"""
import hashlib
import re
from pathlib import Path

MOMENTUM_COMMANDS_SHA256 = "ba7a7ffc464540bb433cebd2a5a9c3b5633d30f9eeb6b59c1fec804d8fbfd42f"
FACTOR_CONSTRUCTION_SHA256 = "d2629598cc35fc0d628ba926d9afd0ae40ecf63affaf1fa1fc567e163ba42a59"

DIRECTORY = re.compile(r'"~/[^"]*/')

# name: (first line, last line, ((line, text that must occur on it), ...))
BLOCKS = {
    "clean_monthly": (1, 39, ((9, "fmfactors.dta"), (39, "fmfactors_clean.dta"))),
    "clean_daily": (44, 73, ((44, "fmfactors_daily.dta"), (73, "fmfactors_daily_clean.dta"))),
    "table_1": (79, 114, ((79, "Table 1: List of factors"),)),
    "table_a3": (118, 155, ((118, "Table A1: List of factors"),)),
    "scaled_strategies": (161, 224, ((161, "fmfactors_clean.dta"), (224, "temp_factors2.dta"))),
    "industry_loop": (237, 364, ((237, "forvalues industryspec=1/3"),)),
    "industry_selected": (239, 363, ((239, "industryspec'==1"),)),
    "industry_merge": (369, 380, ((369, "industrymomentum1.dta"), (380, "imom_etc.dta"))),
    "industry_merge_head": (369, 371, ((369, "industrymomentum1.dta"),)),
    "monthly_tables_head": (378, 1091, ((378, "fffactors.dta"),)),
    "monthly_tables": (384, 1091, ((384, "Table 2: Industry momentum"),)),
    "industry_loadings": (1094, 1217, ((1094, "Table 7: Do factor loadings vary"),)),
    "pc_setup": (1380, 1438, ((1380, "file name for different rolling-specifications"),)),
    "pc_estimation": (1440, 1548, ((1440, "forvalues mo=1/12"),)),
    "pc_table_9": (1556, 1651, ((1556, "pcfactors_rolling2.dta"), (1651, "sort nofactors"))),
    "pc_table_10": (1658, 1769, ((1658, "Table 10: Industry and other forms"),)),
    "systematic_setup": (1794, 1969, ((1794, "iset'==1"),)),
    "systematic_append": (1971, 1974, ((1971, "fm_monthly_systematic"),)),
    "systematic_estimation": (1991, 2076, ((1991, "display(`iset')"),)),
    "systematic_stack": (2078, 2083, ((2078, "imoms.dta"),)),
    "table_8_industry": (2089, 2125, ((2089, "Table 8: Momentum in systematic industries"),)),
    "table_8_systematic": (2127, 2144, ((2127, "Panel B: Systematic industries"),)),
    "table_8_pc_setup": (2146, 2159, ((2146, "Appendix: PC factors"),)),
    "table_8_pc_industry": (2164, 2180, ((2164, "local ctr = 0"),)),
    "table_8_pc_tail": (2181, 2202, ()),
    "industry_bootstrap": (2212, 2315, ((2212, "industry'==1"),)),
    "stock_draw_scaling": (2452, 2457, ((2452, "foreach var of varlist mom autocov_ret crosscov_ret"),)),
}


def sha256(text):
    return hashlib.sha256(text.encode()).hexdigest()


def strip_directories(text):
    """Remove the directory part of quoted file names written as ~/folder/.../name."""
    return DIRECTORY.sub('"', text)


class AuthorCode:
    """The authors' do-file with its line numbering."""

    def __init__(self, text):
        self.lines = text.splitlines()

    @classmethod
    def read(cls, path, expected_sha256=MOMENTUM_COMMANDS_SHA256):
        data = Path(path).read_bytes()
        if hashlib.sha256(data).hexdigest() != expected_sha256:
            raise ValueError(f"Unexpected version of the authors' program: {path}")
        return cls(data.decode())

    def cut(self, name):
        first, last, anchors = BLOCKS[name]
        for number, expected in anchors:
            if expected not in self.lines[number - 1]:
                raise ValueError(f"Block {name}: line {number} does not contain {expected!r}")
        return strip_directories("\n".join(self.lines[first - 1:last])) + "\n"

    def span(self, first, last):
        return strip_directories("\n".join(self.lines[first - 1:last])) + "\n"
