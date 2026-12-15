# Manuscript

The manuscript source is `paper/main.tex` with `references.bib`.
Table bodies and figures are generated from result artifacts; the bodies that describe the replication are rendered from the templates in `paper/templates`.
`reference/paper` holds the table bodies of the manuscript text that the comparison task reads.
The generated manuscript contains no author information.

## Numbers in the text

The numeric task resolves every `PaperNumber` key through `number_bindings.json`.
A binding identifies an aggregate CSV in `results`, a unique row selector, a column, a unit multiplier and a display precision.
The task records the hash of the input with each resolved value, and it refuses reference artifacts and ambiguous, missing or nonfinite result cells.
The document builder checks every used numeric key and included object before it invokes LaTeX.
Missing bindings or objects prevent the build, which needs an installed `pdflatex` format and `bibtex`.

`reference/paper` is available only to comparison tasks.
Its manifest records the hash of each reference table and of its source text.
Comparisons report numerical token counts, numeric differences and textual differences separately.
Tables with different numeric token counts are reported as structural differences, because token order alone does not establish a cell alignment.

## Typed numbers

Numbers that the package does not compute stay typed in the manuscript.
`claims_not_computed.json` records each of them with its location in the source and the reason it is typed.
The register lists 317 typed numbers.
Of these, 169 are computed outside the package: they come from calculations that the package does not run, such as comparisons of the authors' archive with printed values.
The others are descriptive parameters, identifiers and quoted statistics of the original paper (61), and counts that no result cell holds, that come from optional tasks or that come from comparisons the package does not run (83).
The numeric task publishes the register as `results/typed_numbers.json` and prints these counts.
A manuscript edit that removes a computed numeric key or changes a registered typed number prevents the build.
