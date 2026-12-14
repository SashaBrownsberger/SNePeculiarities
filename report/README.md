# Methodology report: AASTeX v7 (ApJ) template

The text is unwritten. Each section has a `% PROMPT:` comment listing what it should cover. These comments do not appear in the PDF.

## Uploading to Overleaf
1. Upload `report_overleaf.zip` (or zip this folder yourself): Overleaf, then New Project, then Upload Project.
2. Menu, then Settings: set the Compiler to pdfLaTeX and the TeX Live version to 2025 or later. AASTeX v7 (`aastex701.cls`) ships with TeX Live 2025. On older versions, switch the `\documentclass` line to `aastex631`. The fallback is commented in `main.tex`.

**Compiling locally:** `aastex701.cls` and `aasjournalv7.bst` (from CTAN's aastex package) are included in this folder. Older local TeX installations (e.g. TeX Live 2019) do not ship them; LaTeX picks up the copies here automatically. Build with `pdflatex main; bibtex main; pdflatex main; pdflatex main`.
3. Edit the `\affiliation` and `\email` placeholders. AASTeX v7 refuses to compile without them. Add your ORCID or delete the `[0000-...]` argument.

## Files
- `main.tex`: the document. The class option sets the layout: `twocolumn` is the journal look; no option gives a single column, which is roomier for long derivations.
- `macros.tex`: notation, kept in step with the `pvscan` code. It also defines these writing aids:
  - `derivation` environment: a boxed, numbered, step-by-step derivation.
  - `assumption` and `checkpoint` environments: flag an approximation, or the numerical test that verifies a result.
  - `\todo{...}` and `\placeholder`: notes to yourself. They are hidden when `\showtodosfalse` is set.
- `references.bib`: the reading list, typed from memory. Replace the entries with NASA ADS exports before circulating. `\nocite{*}` in `main.tex` currently prints every entry.
- `figures/`: preliminary figures from blind and simulated runs. Regenerate them with the scripts in `scripts/`, then copy them here.
  - `injection_example_void_R80.pdf`: from `plot_injection_example.py`.
  - `null_maxdchi2_comp_tophat_nominal.pdf`: from `run_sensitivity_and_injection.py`.
  - `sensmap_sky_comp_tophat_nominal.png` and `validation_comp_tophat_nominal.png`: from `build_sensitivity_map.py`.
  - `highz_overview_nominal.png`: from `run_highz_phenom.py`.

## Compiling locally
Run `latexmk -pdf main.tex`. This needs `aastex701.cls` and `aasjournalv7.bst`, both from CTAN (package `aastex`).
