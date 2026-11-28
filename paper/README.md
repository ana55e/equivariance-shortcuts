# Overleaf-Ready Official JMLR Manuscript Bundle

This folder is self-contained, typeset directly with the official `jmlr2e.sty`, and compiles out of the box on Overleaf (`pdfLaTeX` + `BibTeX`).

## Contents
- `main.tex` — Complete JMLR manuscript using `\usepackage{jmlr2e}` (`\jmlrheading`, `\ShortHeadings`, `\begin{keywords}`, `\acks`, float placement, 0 em dashes, 0 prose semicolons).
- `jmlr2e.sty` — Official JMLR style file.
- `references.bib` — Clean BibTeX bibliography (`plainnat`, 46 verified entries, all cited).
- `figures/fig1_*.pdf` through `figures/fig9_*.pdf` — High-resolution vector PDF figures.

## Compiling in Overleaf
1. Zip this folder (or `paper/` from the repository) and upload it into a new Overleaf project.
2. Ensure the compiler is **pdfLaTeX** and the main document is `main.tex`.
3. Click **Recompile**. For an arXiv preprint without the JMLR header/editor line, change `\usepackage{jmlr2e}` to `\usepackage[preprint]{jmlr2e}`.

## Before Final Submission
1. Add your public code/data repository URL in `main.tex`.
2. Verify the wording of `\acks{...}` (funding and compute disclosure for the past 36 months).
