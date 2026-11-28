# Overleaf-Ready JMLR Manuscript Bundle

This folder is self-contained and compiles directly on Overleaf.

## Contents
- `main.tex` — Complete JMLR-styled manuscript (normalizer exploits & closure, architectural attachment & shift transfer, pretrained $D_4$ benchmark & causal interventions, proofs, and auxiliary appendices).
- `references.bib` — Clean BibTeX bibliography (`natbib` / `plainnat`, 43 verified entries).
- `figures/fig1_*.pdf` through `figures/fig9_*.pdf` — High-resolution vector PDF figures matching `/home/anas.hajbi/plots_for_equivariance/`.

## Compiling in Overleaf
1. Zip the entire `fugres_equivaraince/` (or `paper/`) folder and upload into a new Overleaf project.
2. Ensure the compiler is **pdfLaTeX** and main document is `main.tex`.
3. Click **Recompile**. All packages used are built into standard Overleaf TeX Live.

## Before JMLR Submission
1. Download `jmlr2e.sty` from https://github.com/JmlrOrg/jmlr-style-file and place it next to `main.tex`.
2. Follow the commented preamble toggle at the top of `main.tex` to swap the standalone preamble for `\usepackage{jmlr2e}`.
3. Replace the placeholder email `anas.hajbi@institution.edu` with your institutional email address.
