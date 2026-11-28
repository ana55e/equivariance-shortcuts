# Overleaf-Ready JMLR Manuscript Bundle

This folder is self-contained and compiles directly on Overleaf (`6.0 in` JMLR text width).

## Contents
- `main.tex` — Complete JMLR-styled manuscript (normalizer exploits & closure, architectural attachment & shift transfer, pretrained $D_4$ benchmark & causal interventions, proofs, auxiliary analyses, and Tier-1 control tables).
- `references.bib` — Clean BibTeX bibliography (`natbib` / `plainnat`, 46 verified entries, all cited).
- `figures/fig1_*.pdf` through `figures/fig9_*.pdf` — High-resolution vector PDF figures.

## Compiling in Overleaf
1. Zip the entire `paper/` folder and upload it into a new Overleaf project.
2. Ensure the compiler is **pdfLaTeX** and the main document is `main.tex`.
3. Click **Recompile**. All packages used are built into standard Overleaf TeX Live.

## Before JMLR Submission
1. Download `jmlr2e.sty` from https://github.com/JmlrOrg/jmlr-style-file and place it next to `main.tex`.
2. Follow the 6-step commented switchover checklist at the top of `main.tex` (swap the standalone header for `\usepackage{jmlr2e}`, remove conflicting preamble declarations, wrap keywords in `\begin{keywords}...\end{keywords}`, add `\acks{...}` before `\appendix`, and keep `placeins` + the float-placement block).
3. Add your public code/data repository URL in the manuscript before submission.
