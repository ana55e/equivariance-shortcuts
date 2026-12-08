# Closing Equivariance Shortcuts: Per-Channel Normalized Regularization, Cross-Architecture Symmetry Transfer, and Modular Equivariance Buffering

Code, complete experimental data release, publication figure generator, and manuscript.


---

## Overview

Soft equivariance regularization trains standard vision backbones with a differentiable feature-map symmetry penalty $\lambda_e \mathcal{L}_{\mathrm{equi}}(\Phi(g\cdot x), \rho_g \Phi(x))$, requiring **zero extra parameters and $1\times$ inference cost**. This study addresses three linked questions across controlled $32\times 32$ benchmarks (SmallCNN, regular-representation `FlipGCNN`, TinyViT, and a parallel CNN--ViT hybrid) and a $224\times 224$ ImageNet-pretrained benchmark (five backbones $\times$ four datasets $\times$ three label fractions $\times$ four arms $\times$ three seeds, plus targeted $1\%$-label causal interventions):

1. **Making the loss shortcut-proof (`total` / `split` / stop-gradient exploits & $\mathcal{L}_{\mathrm{equi}}^{\mathrm{channel}}$):**
   - Globally pooled total-variance normalization (`total`) triggers spatial flattening and channel dominance ($\mathrm{EffCh} \to 0.03\text{--}0.05$) mostly without static templates.
   - Spatially split global normalization (`split`) triggers **single-channel static symmetric-carrier injection** ($\mathrm{EffCh} = 0.024 \approx 1/C$, $\mathrm{FixedFrac} = 0.844$), understating true per-channel flip defect by up to **$23.5\times$** ($D_{\mathrm{pat}} = 0.0077$ vs. $D_{\mathrm{pc}} = 0.181$).
   - Stop-gradient denominators reverse the radial gradient sign and trigger spatial-variance collapse on toy/small runs.
   - **Per-channel live-variance normalization ($\mathcal{L}_{\mathrm{equi}}^{\mathrm{channel}}$)** closes the three exploits we identify ($\mathrm{EffCh} \in [0.87, 0.97]$, $\mathrm{FixedFrac} \le 0.11$, $D_{\mathrm{pc}}/D_{\mathrm{pat}} \in [0.98, 1.08]$) without a projector or negative samples, and yields $2.3\times\text{--}23\times$ lower flip $D_{\mathrm{pc}}$ than SER's patch-wise contrastive loss at the same attachment point under `equi`.

2. **Where to attach the constraint inside an architecture:**
   - Trivial layerwise mirror-symmetric kernels (`MirrorKernel`) annihilate odd edge detectors and trail late-stage $\mathcal{L}_{\mathrm{equi}}^{\mathrm{channel}}$ by **3.5–7.2 pp**, whereas unregularized early layers naturally retain mirror-paired filters ($D_{\mathrm{map}} \ll D_{\mathrm{map,diag}}$).
   - A parameter-matched regular-representation horizontal-flip G-CNN (`FlipGCNN`, 343k vs. 348k params) confirms this mechanism (**81.97%** C10-50k, **62.77%** C10-5k, **85.54%** C10-`bcrop`), beating soft-regularized CNNs from scratch while underscoring soft equivariance's role for pretrained, attention, and hybrid architectures.
   - Dropping positional embeddings (`hardshift`, exact $D_{\mathrm{shift4}} = 0$) drops standalone TinyViT by **−9.65 pp** (50k), **−3.75 pp** (5k), and **−7.35 pp** (`RandomCrop`), whereas the Parallel Hybrid loses only **−1.03 pp**, **−0.02 pp**, and **−0.71 pp** ($10.3\times$ smaller under `RandomCrop`).

3. **When soft equivariance helps or harms at pretrained scale ($224\times 224$):**
   - Across the 720-run pretrained $D_4$ grid (EuroSAT, PCam, CIFAR-100, Oxford-IIIT Pets), $D_4$ augmentation cuts held-out $D_{\mathrm{pc}}^{D_4}$ by a median of **18.6%**, whereas $\mathcal{L}_{\mathrm{equi}}^{\mathrm{channel}}$ cuts it by **93.7%–96.0%**.
   - On true-$D_4$ PCam ($f=0.01$), `equi` improves MaxViT-T, CoAtNet-0, and ViT-S/16 over both `none` and `aug` (and ties `none` on Parallel Hybrid while beating `aug`), and discrete $D_4$ training transfers to unseen $15^\circ\text{--}45^\circ$ rotations and lower continuous $\mathrm{LEE}_{\mathrm{rot}}$ / $\mathrm{LEE}_{\mathrm{trans}}$.
   - **Controlled $f=0.01$ interventions** (1 img/class on Pets, 5 imgs/class on CIFAR-100):
     - *Attachment intervention (`t2_phi_both` vs. matched-weight `t2_le3_ours`):* Keeping $\lambda_e = 3$ on `fused` leaves ResNet-50 `layer3` (`cnn_branch`) anchored ($0.62\text{--}0.71$) and stays within $8$ pp of $\lambda_e = 1$; applying $\lambda_e = 1$ on `fused` plus $\lambda_e = 1$ on each branch drives both branches down (`cnn_branch` $0.03\text{--}0.16$, `vit_branch` $0.002\text{--}0.02$) and loses a further $25\text{--}30$ pp (Pets) and $8.5\text{--}12.3$ pp (C100) relative to the matched $\lambda_e = 3$ control (**8.2%–11.8%** Pets, **29.8%–33.0%** C100).
     - *True-symmetry flip control (`t2_flip`):* Even under a true symmetry (`hflip`), monolithic CoAtNet-0 and ViT-S/16 degrade sharply at 1% labels (pointing to post-saturation backbone drift once $\mathcal{L}_{\mathrm{CE}} \approx 0$), whereas Parallel Hybrid `hflip augequi` preserves 1% Pets (**62.15%**) and gains **+1.56 pp** on 1% CIFAR-100 (**57.98%**).
     - *$\lambda_e$ sweep (`t2_le0.1`, `t2_le0.3`):* $\lambda_e = 0.1$ improves CoAtNet-0 (+2.2 pp) and ViT-S/16 (+1.2 pp) on PCam 1% (Parallel Hybrid flat) and restores Parallel Hybrid on false-$D_4$ Pets (+18.3 pp, $16.5\times$ lower defect vs. `none`, $14.6\times$ vs. `aug`) and CIFAR-100 (+7.0 pp), while monolithic backbones still drop sharply even at $\lambda_e = 0.1$.

---

## Repository Structure

```text
equivariance-shortcuts/
├── README.md                          # Project overview, key findings, and reproduction guide
├── requirements.txt                   # Portable Python / PyTorch / timm dependencies
├── .gitignore
├── src/
│   ├── experiment.py                  # Tier 1: 32x32 mechanistic lab (SmallCNN, FlipGCNN, TinyViT, Parallel Hybrid)
│   ├── experiment_tier_2.py           # Tier 2: 224x224 ImageNet-pretrained benchmark & causal interventions
│   ├── collect_results.py             # Collects result folders into full_summary/full_stages CSVs
│   ├── parse_logs.py                  # Parses training stdout logs into full_logs/full_log_curves CSVs
│   └── aggregate.py                   # Lightweight multi-seed CLI summary aggregator
├── data/                              # Complete aggregated experimental CSV release
│   ├── full_summary.csv               # Per-run metrics and configs across all studies
│   ├── full_summary_rescored.csv      # Rescored Tier-1 normalizer runs (EffCh, FixedFrac, Dpc)
│   ├── full_stages.csv                # Stage-level diagnostic rows across architectures
│   ├── full_stages_rescored.csv       # Rescored stage-level diagnostics
│   ├── full_logs.csv                  # Parsed training-log summaries
│   └── full_log_curves.csv            # Epoch/step training curves
├── figures/
│   ├── generate_figures.py            # Standalone script reproducing all 9 figures from data/
│   └── fig1..fig9.{pdf,png}           # All 9 paper figures (vector PDF + 300 DPI PNG)
└── paper/                             # Self-contained Overleaf-ready JMLR LaTeX bundle
    ├── main.tex                       # Complete JMLR draft (official jmlr2e.sty, 0 errors)
    ├── jmlr2e.sty                     # Official JMLR style file
    ├── references.bib                 # 46 verified BibTeX references (all cited)
    ├── README.md                      # Overleaf compile & preprint toggle instructions
    └── figures/fig1..fig9.pdf         # Synced vector PDFs referenced by main.tex
```

---

## Quick Start

### 1. Environment Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Reproduce All 9 Paper Figures (No GPU Required)

```bash
python figures/generate_figures.py
```

### 3. Reproducing Tier-1 Experiments (`src/experiment.py`)

```bash
# Exact float64 sanity gates on SmallCNN, FlipGCNN, hardflip, hardshift
python src/experiment.py --sanity-only

# Main 60-epoch CIFAR-10 per-channel loss comparison (all 4 arms, 3 seeds)
python src/experiment.py --epochs 60 --arms none,equi,aug,augequi --equi-norm channel --seed 0 1 2 --out results_e60_chan

# Regular-representation FlipGCNN control (50k, 5k at 300 epochs, and RandomCrop)
python src/experiment.py --epochs 60 --archs cnn --arms none --hard gflip --seed 0 1 2 --out results_e60_gcnn
python src/experiment.py --epochs 300 --subset 5000 --archs cnn --arms none --hard gflip --seed 0 1 2 --out results_d5k_gcnn
python src/experiment.py --epochs 60 --archs cnn --arms none --hard gflip --base-aug crop --seed 0 1 2 --out results_e60_bcrop_gcnn

# CIFAR-100 with RandomCrop (all 4 arms, 3 seeds)
python src/experiment.py --epochs 60 --dataset cifar100 --base-aug crop --arms none,equi,aug,augequi --equi-norm channel --seed 0 1 2 --out results_e60_c100_bcrop

# SER patch-wise contrastive loss at our attachment point
python src/experiment.py --epochs 60 --arms none,equi,aug,augequi --equi-norm ser --le 0.5 --seed 0 1 2 --out results_e60_ser
```

### 4. Reproducing Tier-2 Benchmark & Interventions (`src/experiment_tier_2.py`)

```bash
# Main 720-run D4 grid (4 datasets x 5 backbones x 3 label fractions x 4 arms x 3 seeds)
python src/experiment_tier_2.py --datasets eurosat  --seed 0 1 2 --out t2_eurosat
python src/experiment_tier_2.py --datasets pcam     --seed 0 1 2 --out t2_pcam
python src/experiment_tier_2.py --datasets cifar100 --seed 0 1 2 --out t2_cifar100
python src/experiment_tier_2.py --datasets pets     --seed 0 1 2 --out t2_pets

# True-symmetry hflip control at 1% labels
python src/experiment_tier_2.py --datasets pets,cifar100 --backbones ours,coatnet0,vit_s16 \
    --fracs 0.01 --groups flip --arms aug,equi,augequi --seed 0 1 2 --out t2_flip

# Lambda sensitivity sweep at 1% labels (equi arm)
python src/experiment_tier_2.py --datasets pets,cifar100,pcam --backbones ours,coatnet0,vit_s16 \
    --fracs 0.01 --arms equi --le 0.1 --seed 0 1 2 --out t2_le0.1
python src/experiment_tier_2.py --datasets pets,cifar100,pcam --backbones ours,coatnet0,vit_s16 \
    --fracs 0.01 --arms equi --le 0.3 --seed 0 1 2 --out t2_le0.3

# Attachment intervention: --phi both (1+1+1) vs matched-total-weight --phi fused --le 3
python src/experiment_tier_2.py --datasets pets,cifar100 --backbones ours \
    --fracs 0.01 --arms equi,augequi --phi both --seed 0 1 2 --out t2_phi_both
python src/experiment_tier_2.py --datasets pets,cifar100 --backbones ours \
    --fracs 0.01 --arms equi,augequi --phi fused --le 3 --seed 0 1 2 --out t2_le3_ours
```

### 5. Collecting Results & Parsing Training Logs

```bash
python src/collect_results.py --out-dir data
python src/parse_logs.py logs/ --out-dir data
```

### 6. Compiling the Manuscript (`paper/`)

Zip `paper/` and upload to Overleaf (`pdfLaTeX` + `BibTeX`), or compile locally:

```bash
cd paper
pdflatex main.tex && bibtex main && pdflatex main.tex && pdflatex main.tex
```

See [paper/README.md](paper/README.md) for switching to the official `jmlr2e.sty` style file before journal submission.

---

## Citation

```bibtex
@article{hajbi2026closing,
  title         = {Closing Equivariance Shortcuts: Per-Channel Normalized Regularization,
                   Cross-Architecture Symmetry Transfer, and Modular Equivariance Buffering},
  author        = {Hajbi, Anas},
  journal       = {arXiv preprint arXiv:2612.08152},
  year          = {2026},
  eprint        = {2612.08152},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV},          
  doi           = {10.48550/arXiv.2612.08152},
  url           = {https://arxiv.org/abs/2612.08152}
}
```

