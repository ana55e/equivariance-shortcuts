"""Generate all 9 publication-quality figures (PDF + 300 DPI PNG) for the JMLR manuscript.

Outputs:
  - figures/fig{1..9}_*.{pdf,png}
  - paper/figures/fig{1..9}_*.pdf  (for self-contained Overleaf compile)
"""
import shutil
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from matplotlib.lines import Line2D

REPO_ROOT = Path(__file__).resolve().parent.parent
ROOT = REPO_ROOT / 'data'
OUT_DIR = REPO_ROOT / 'figures'
LATEX_FIG_DIR = REPO_ROOT / 'paper' / 'figures'
OUT_DIR.mkdir(parents=True, exist_ok=True)
LATEX_FIG_DIR.mkdir(parents=True, exist_ok=True)

# ------------------------------------------------------------------ Editorial Styling
plt.rcParams.update({
    'font.family': 'DejaVu Sans',
    'mathtext.fontset': 'stix',
    'font.size': 9.5,
    'axes.titlesize': 10.5,
    'axes.titleweight': 'bold',
    'axes.labelsize': 9.5,
    'axes.labelweight': 'medium',
    'xtick.labelsize': 8.5,
    'ytick.labelsize': 8.5,
    'legend.fontsize': 8.2,
    'legend.frameon': True,
    'legend.facecolor': '#FFFFFF',
    'legend.edgecolor': '#CBD5E1',
    'legend.framealpha': 0.94,
    'axes.spines.top': False,
    'axes.spines.right': False,
    'axes.edgecolor': '#475569',
    'axes.linewidth': 0.85,
    'axes.facecolor': '#FAFBFD',
    'figure.facecolor': '#FFFFFF',
    'grid.color': '#E2E8F0',
    'grid.linewidth': 0.7,
    'grid.alpha': 0.85,
    'savefig.dpi': 300,
    'pdf.fonttype': 42,
    'ps.fonttype': 42,
})

# Cohesive colorblind-safe palette
C = {
    'navy':    '#1E293B',
    'slate':   '#64748B',
    'coral':   '#DC2626',
    'rose':    '#E11D48',
    'amber':   '#D97706',
    'gold':    '#F59E0B',
    'teal':    '#0D9488',
    'emerald': '#059669',
    'indigo':  '#4338CA',
    'sky':     '#0284C7',
    'violet':  '#7C3AED',
    'muted':   '#94A3B8',
}

ARM_COLORS = {
    'none':    '#64748B',
    'aug':     '#0284C7',
    'equi':    '#059669',
    'augequi': '#4338CA',
}
ARM_LABELS = {
    'none':    'None',
    'aug':     'Aug',
    'equi':    'Equi (chan)',
    'augequi': 'Aug+Equi (chan)',
}
BB_COLORS = {
    'resnet50': '#64748B',
    'vit_s16':  '#D97706',
    'coatnet0': '#0284C7',
    'maxvit_t': '#7C3AED',
    'ours':     '#059669',
}
BB_LABELS = {
    'resnet50': 'ResNet-50',
    'vit_s16':  'ViT-S/16',
    'coatnet0': 'CoAtNet-0',
    'maxvit_t': 'MaxViT-T',
    'ours':     'Parallel Hybrid',
}


def save_fig(fig, name):
    png_path = OUT_DIR / f'{name}.png'
    pdf_path = OUT_DIR / f'{name}.pdf'
    fig.savefig(png_path, dpi=300, bbox_inches='tight', pad_inches=0.08)
    fig.savefig(pdf_path, bbox_inches='tight', pad_inches=0.08)
    shutil.copy2(pdf_path, LATEX_FIG_DIR / f'{name}.pdf')
    plt.close(fig)
    print(f"Saved {name}.pdf/.png")


def load_merged(base_csv, resc_csv, key_cols):
    df = pd.read_csv(ROOT / base_csv, low_memory=False)
    dr = pd.read_csv(ROOT / resc_csv, low_memory=False)
    resc_keys = set(zip(*(dr[c] for c in key_cols)))
    mask = [k not in resc_keys for k in zip(*(df[c] for c in key_cols))]
    return pd.concat([df[mask], dr], ignore_index=True)


df = load_merged('full_summary.csv', 'full_summary_rescored.csv', ['folder', 'run'])
st = load_merged('full_stages.csv', 'full_stages_rescored.csv', ['folder', 'run', 'transform', 'stage'])

# Canonical T1 60e C10 norm dataset (deduped none/aug)
e60_folders = (
    [f'results_e60_s{s}' for s in (0, 1, 2)]
    + [f'results_e60_split_s{s}' for s in (0, 1, 2)]
    + [f'results_e60_chan_s{s}' for s in (0, 1, 2)]
    + ['results_e60_ser']
)
t1_norm = df[df['folder'].isin(e60_folders)].copy()
t1_norm = t1_norm[
    t1_norm['arm'].isin(['equi', 'augequi'])
    | (t1_norm['folder'].str.startswith('results_e60_s') & t1_norm['arm'].isin(['none', 'aug']))
].copy()
t1_norm['sym'] = t1_norm['sym'].fillna('')
t1_norm['loss'] = t1_norm['loss'].fillna('')

t2 = df[df['folder'].isin(['t2_eurosat', 't2_pcam', 't2_cifar100', 't2_pets'])].copy()


def mstd(sub, col):
    vals = pd.to_numeric(sub[col], errors='coerce').dropna()
    return float(vals.mean()), (float(vals.std(ddof=1)) if len(vals) > 1 else 0.0)


# ==============================================================================
# FIGURE 1: Three-Way Reward-Hacking Taxonomy & Per-Channel Fix (Prop. 3.1)
# ==============================================================================
def make_fig1():
    # 8.6 in wide -> 6.0/8.6 = 0.698x in JMLR, so >=10.0 pt here prints at >=7.0 pt!
    fig = plt.figure(figsize=(8.6, 7.5))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.05, 1.05], hspace=0.42, wspace=0.28)

    # --- Panel A (top full width): Naive D_pat vs True D_pc dumbbell on 60e C10 flip
    ax = fig.add_subplot(gs[0, :])
    entries = [
        ('Hybrid', 'hybrid', 'equi', 'total',   'Hybrid · Total (E)'),
        ('Hybrid', 'hybrid', 'equi', 'split',   'Hybrid · Split (E)'),
        ('Hybrid', 'hybrid', 'augequi', 'split','Hybrid · Split (AE)'),
        ('Hybrid', 'hybrid', 'equi', 'ser',     'Hybrid · SER (E)'),
        ('Hybrid', 'hybrid', 'augequi', 'channel', 'Hybrid · Channel (AE)'),
        ('ViT',    'vit',    'equi', 'split',   'ViT · Split (E)'),
        ('ViT',    'vit',    'equi', 'ser',     'ViT · SER (E)'),
        ('ViT',    'vit',    'augequi', 'channel', 'ViT · Channel (AE)'),
        ('CNN',    'cnn',    'equi', 'split',   'CNN · Split (E)'),
        ('CNN',    'cnn',    'augequi', 'channel', 'CNN · Channel (AE)'),
    ]
    y_pos = np.arange(len(entries))
    d_naive, d_true, labels = [], [], []
    for _, arch, arm, loss, lab in entries:
        sub = t1_norm[(t1_norm['arch'] == arch) & (t1_norm['sym'] == 'flip') & (t1_norm['arm'] == arm) & (t1_norm['loss'] == loss)]
        d_naive.append(mstd(sub, 'D_flip')[0])
        d_true.append(mstd(sub, 'Dpc_flip')[0])
        labels.append(lab)

    for i, (dn, dt) in enumerate(zip(d_naive, d_true)):
        is_chan = 'Channel' in labels[i]
        col = C['emerald'] if is_chan else C['coral']
        ax.plot([dn, dt], [i, i], color=col, lw=2.5, alpha=0.88, zorder=2)
        ratio = dt / max(dn, 1e-6)
        if ratio > 2.2:
            mid = np.sqrt(dn * dt)
            gap_str = f'{ratio:.1f}× gap' if ratio < 3.5 else f'{ratio:.0f}× gap'
            if i == 5:
                ax.text(mid, i + 0.22, gap_str, ha='center', va='top',
                        fontsize=9.6, fontweight='bold', color=C['coral'])
            else:
                ax.text(mid, i - 0.28, gap_str, ha='center', va='bottom',
                        fontsize=9.6, fontweight='bold', color=C['coral'])
        elif is_chan:
            ax.text(max(dn, dt) * 1.24, i, f'{dt:.3f} (≈1×)', ha='left', va='center',
                    fontsize=9.6, fontweight='bold', color=C['emerald'])

    ax.scatter(d_naive, y_pos, s=56, color='#FFFFFF', edgecolor=C['navy'], lw=1.7, zorder=4, label=r'Naive global $D_{\mathrm{pat}}$')
    ax.scatter(d_true, y_pos, s=62, color=C['coral'], edgecolor='#FFFFFF', lw=0.7, zorder=5, label=r'True $D_{\mathrm{pc}}$ (baseline)')
    chan_idx = [i for i, l in enumerate(labels) if 'Channel' in l]
    ax.scatter([d_true[i] for i in chan_idx], chan_idx, s=66, color=C['emerald'], edgecolor='#FFFFFF', lw=0.7, zorder=6, label=r'True $D_{\mathrm{pc}}$ (Channel, ours)')

    ax.set_xscale('log')
    ax.set_xlim(1.3e-3, 1.35)
    ax.set_ylim(-0.7, len(entries) + 0.95)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=9.6)
    ax.tick_params(axis='x', labelsize=9.6)
    ax.invert_yaxis()
    ax.set_xlabel('Horizontal-Flip Equivariance Defect (log, ↓ lower is better)', fontsize=10.4)
    ax.set_title('A. Illusion vs. Reality: Naive Global $D_{\\mathrm{pat}}$ vs. True Per-Channel $D_{\\mathrm{pc}}$ (60e C10)', fontsize=11.0, fontweight='bold')
    ax.grid(True, axis='x', linestyle='--')
    ax.legend(loc='lower center', fontsize=9.1, ncol=3, columnspacing=0.9, handletextpad=0.35)

    # --- Panel B (bottom left): Exploit Phase Space (eff_channels vs fixed_frac)
    ax = fig.add_subplot(gs[1, 0])
    ax.axhspan(0.42, 1.0, xmin=0.0, xmax=0.33, color='#FEE2E2', alpha=0.45, zorder=0)
    ax.axhspan(0.0, 0.16, xmin=0.73, xmax=1.0, color='#DCFCE7', alpha=0.55, zorder=0)
    ax.text(0.03, 0.96, 'Shortcut Regime\n($\\mathrm{EffCh}\\!\\to\\!1/C$, $\\mathrm{Fix}\\!\\to\\!1$)',
            fontsize=9.4, fontweight='bold', color='#991B1B', va='top')
    ax.text(0.86, 0.175, 'Healthy\nZone', fontsize=9.5, fontweight='bold', color='#065F46', ha='center', va='bottom')

    loss_styles = {
        'total':   (C['amber'],   's', 'Total norm'),
        'split':   (C['coral'],   'D', 'Split norm'),
        'ser':     (C['violet'],  '^', 'SER loss'),
        'channel': (C['emerald'], 'o', 'Channel (ours)'),
    }
    flip_e60 = t1_norm[(t1_norm['sym'] == 'flip') & (t1_norm['arm'].isin(['equi', 'augequi']))]
    for loss_k, (col, mk, lab) in loss_styles.items():
        sub = flip_e60[flip_e60['loss'] == loss_k]
        ax.scatter(sub['eff_channels'], sub['fixed_frac'], c=col, marker=mk, s=56,
                   alpha=0.88, edgecolor='#FFFFFF', lw=0.6, zorder=4, label=lab)

    ax.axvline(1/64, color='#991B1B', ls=':', lw=1.1, alpha=0.7)

    ax.annotate('Hybrid Split\n(Fix=0.84)',
                xy=(0.024, 0.844), xytext=(0.15, 0.62),
                arrowprops=dict(arrowstyle='->', color='#991B1B', lw=1.0),
                fontsize=9.4, fontweight='bold', color='#991B1B')
    ax.annotate('Hybrid SER\n(Fix=0.38–0.49)',
                xy=(0.37, 0.43), xytext=(0.50, 0.50),
                arrowprops=dict(arrowstyle='->', color=C['violet'], lw=1.0),
                fontsize=9.4, color=C['violet'], fontweight='bold')
    ax.annotate('Total norm\ncollapse',
                xy=(0.08, 0.08), xytext=(0.24, 0.16),
                arrowprops=dict(arrowstyle='->', color='#B45309', lw=1.0),
                fontsize=9.4, color='#92400E', fontweight='bold',
                bbox=dict(boxstyle='round,pad=0.14', fc='#FAFBFD', ec='none', alpha=0.90))

    ax.set_xlim(-0.03, 1.04)
    ax.set_ylim(-0.03, 1.00)
    ax.tick_params(labelsize=9.6)
    ax.set_xlabel(r'Channel Participation $\mathrm{EffCh}$ (↑)', fontsize=10.2)
    ax.set_ylabel(r'Static Share $\mathrm{FixedFrac}$ (↓)', fontsize=10.2)
    ax.set_title('B. Exploit Phase Space (3 Archs)', fontsize=10.8, fontweight='bold')
    ax.grid(True, linestyle='--')
    ax.legend(loc='upper right', fontsize=9.0, borderpad=0.25, labelspacing=0.22, handletextpad=0.3)

    # --- Panel C (bottom right): Accuracy vs True Dpc_flip Pareto Frontier (60e C10)
    ax = fig.add_subplot(gs[1, 1])
    arch_mk = {'cnn': 's', 'vit': '^', 'hybrid': 'o'}
    for arch, mk in arch_mk.items():
        for arm, col in [('none', C['slate']), ('aug', C['sky'])]:
            sub = t1_norm[(t1_norm['arch'] == arch) & (t1_norm['arm'] == arm) & (t1_norm['sym'].isin(['', 'flip']))]
            xm, xs = mstd(sub, 'Dpc_flip')
            ym, ys = mstd(sub, 'acc')
            ax.errorbar(xm, ym*100, yerr=ys*100, fmt=mk, color=col, ms=7.2, capsize=2.5, lw=1.3,
                        markeredgecolor='#FFFFFF', markeredgewidth=0.6, zorder=4)
        for loss_k, col in [('split', C['coral']), ('ser', C['violet']), ('channel', C['emerald'])]:
            sub = t1_norm[(t1_norm['arch'] == arch) & (t1_norm['sym'] == 'flip') & (t1_norm['arm'] == 'augequi') & (t1_norm['loss'] == loss_k)]
            xm, xs = mstd(sub, 'Dpc_flip')
            ym, ys = mstd(sub, 'acc')
            ms = 9.2 if (arch == 'hybrid' and loss_k == 'channel') else 7.2
            ax.errorbar(xm, ym*100, yerr=ys*100, fmt=mk, color=col, ms=ms, capsize=2.5, lw=1.3,
                        markeredgecolor='#FFFFFF', markeredgewidth=0.7, zorder=5)

    hyb_pts = []
    for arm, loss_k in [('none', ''), ('aug', ''), ('augequi', 'channel')]:
        sub = t1_norm[(t1_norm['arch'] == 'hybrid') & (t1_norm['arm'] == arm) & (t1_norm['sym'].isin(['', 'flip'])) & (t1_norm['loss'] == loss_k)]
        hyb_pts.append((mstd(sub, 'Dpc_flip')[0], mstd(sub, 'acc')[0]*100))
    ax.plot([p[0] for p in hyb_pts], [p[1] for p in hyb_pts], color=C['emerald'], ls='--', lw=1.4, alpha=0.72, zorder=2)

    ax.annotate('Hybrid + Ch AE\n81.95%, $D_{\\mathrm{pc}}=0.021$',
                xy=hyb_pts[2], xytext=(0.0022, 82.65),
                arrowprops=dict(arrowstyle='->', color=C['emerald'], lw=1.2),
                fontsize=9.4, fontweight='bold', color='#065F46')
    ax.annotate('ViT + Ch AE\n$D_{\\mathrm{pc}}=0.0024$',
                xy=(0.00238, 75.6), xytext=(0.0026, 78.3),
                arrowprops=dict(arrowstyle='->', color=C['emerald'], lw=1.1),
                fontsize=9.4, fontweight='bold', color='#065F46')

    ax.set_xscale('log')
    ax.set_xlim(1.5e-3, 1.0)
    ax.set_ylim(69.6, 84.8)
    ax.tick_params(labelsize=9.6)
    ax.set_xlabel(r'True Flip Defect $D_{\mathrm{pc}}$ (log, ↓)', fontsize=10.2)
    ax.set_ylabel('CIFAR-10 Test Acc (%, ↑)', fontsize=10.2)
    ax.set_title('C. Accuracy–Equivariance Pareto', fontsize=10.8, fontweight='bold')
    ax.grid(True, linestyle='--')

    handles = [
        Line2D([0], [0], marker='o', color='w', markerfacecolor=C['navy'], ms=6.2, label='Hybrid'),
        Line2D([0], [0], marker='o', color='w', markerfacecolor=C['slate'], ms=6.2, label='None'),
        Line2D([0], [0], marker='s', color='w', markerfacecolor=C['navy'], ms=5.8, label='CNN'),
        Line2D([0], [0], marker='o', color='w', markerfacecolor=C['sky'], ms=6.2, label='Aug'),
        Line2D([0], [0], marker='^', color='w', markerfacecolor=C['navy'], ms=6.2, label='ViT'),
        Line2D([0], [0], marker='o', color='w', markerfacecolor=C['coral'], ms=6.2, label='Split AE'),
        Line2D([0], [0], marker='o', color='w', markerfacecolor=C['violet'], ms=6.2, label='SER AE'),
        Line2D([0], [0], marker='o', color='w', markerfacecolor=C['emerald'], ms=6.2, label='Ch AE'),
    ]
    ax.legend(handles=handles, loc='lower left', ncol=4, fontsize=7.9, columnspacing=0.45,
              handletextpad=0.22, borderpad=0.22, labelspacing=0.18)

    save_fig(fig, 'fig1_reward_hacking_taxonomy')


# ==============================================================================
# FIGURE 2: Hard vs Soft Equivariance, Mirror-Pair Mechanism, Attachment Point
# ==============================================================================
def make_fig2():
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.35), gridspec_kw={'width_ratios': [1.15, 1.10, 0.95]})
    fig.subplots_adjust(wspace=0.28)

    # --- Panel A: Mirror Hard-Flip vs Soft Channel vs Regular-Rep FlipGCNN (60e C10)
    ax = axes[0]
    archs = ['cnn', 'vit', 'hybrid']
    arch_names = ['SmallCNN', 'TinyViT', 'Par. Hybrid']
    hf_df = df[df['folder'] == 'results_e60_hardflip']
    gc_df = df[df['folder'] == 'results_e60_gcnn']
    x = np.array([0.0, 1.12, 2.12])
    w = 0.165
    series = [
        ('None',            C['slate'],   lambda a: t1_norm[(t1_norm['arch'] == a) & (t1_norm['arm'] == 'none')]),
        ('Mirror (Hard)',   C['coral'],   lambda a: hf_df[hf_df['arch'] == a]),
        ('Equi (chan)',     C['emerald'], lambda a: t1_norm[(t1_norm['arch'] == a) & (t1_norm['sym'] == 'flip') & (t1_norm['arm'] == 'equi') & (t1_norm['loss'] == 'channel')]),
        ('Aug+Equi (ch)',   C['indigo'],  lambda a: t1_norm[(t1_norm['arch'] == a) & (t1_norm['sym'] == 'flip') & (t1_norm['arm'] == 'augequi') & (t1_norm['loss'] == 'channel')]),
    ]
    hf_vals, ae_vals = [], []
    # For SmallCNN (i=0), shift the 4 bars left by 0.5*w so a 5th bar (FlipGCNN) fits symmetrically!
    bar_x_ae = []
    for k, (lab, col, fn) in enumerate(series):
        means, stds, xpos = [], [], []
        for i, a in enumerate(archs):
            m, s = mstd(fn(a), 'acc')
            means.append(m * 100)
            stds.append(s * 100)
            off = (k - 2.0) * w if i == 0 else (k - 1.5) * w
            xpos.append(x[i] + off)
        if lab == 'Mirror (Hard)':
            hf_vals = means
        if lab == 'Aug+Equi (ch)':
            ae_vals = means
            bar_x_ae = xpos
        ax.bar(xpos, means, width=w*0.90, yerr=stds, color=col, capsize=2.2,
               edgecolor='#FFFFFF', lw=0.6, label=lab, zorder=3)

    # 5th bar on SmallCNN: Regular-representation FlipGCNN (343k params, exact flip & shift!)
    gc_m, gc_s = mstd(gc_df, 'acc')
    gc_x = x[0] + 2.0 * w
    ax.bar([gc_x], [gc_m * 100], width=w*0.90, yerr=[gc_s * 100], color=C['teal'], hatch='///',
           capsize=2.2, edgecolor='#FFFFFF', lw=0.6, label='FlipGCNN (reg. rep)', zorder=3)

    # Crisp annotations
    ax.annotate(f'G-CNN: {gc_m*100:.1f}%\n(+{gc_m*100 - hf_vals[0]:.1f} vs Mirror)',
                xy=(gc_x, gc_m*100 + 0.35), xytext=(x[0] + 0.18, 84.7),
                ha='center', fontsize=7.1, fontweight='bold', color='#0F766E',
                arrowprops=dict(arrowstyle='->', color=C['teal'], lw=1.0))
    for i in (1, 2):
        delta = ae_vals[i] - hf_vals[i]
        ax.annotate(f'+{delta:.1f} pp\nvs Mirror',
                    xy=(bar_x_ae[i], ae_vals[i] + 0.45),
                    xytext=(x[i] + 0.05, ae_vals[i] + 2.45),
                    ha='center', fontsize=7.3, fontweight='bold', color=C['indigo'],
                    arrowprops=dict(arrowstyle='->', color=C['indigo'], lw=1.0))

    ax.set_xticks(x)
    ax.set_xticklabels(arch_names, fontweight='bold')
    ax.set_ylim(66, 88.0)
    ax.set_ylabel('CIFAR-10 Test Accuracy (%, ↑ higher is better)')
    ax.set_title('A. Mirror-Kernel Tax vs. Soft & G-CNN (60e C10)')
    ax.grid(True, axis='y', linestyle='--')
    ax.legend(loc='lower right', fontsize=6.9, ncol=2, columnspacing=0.6)

    # --- Panel B: Dmap vs Dmapdiag across depth (CNN & ViT)
    ax = axes[1]
    st_chan = st[st['folder'].isin([f'results_e60_chan_s{s}' for s in (0, 1, 2)])].copy()
    st_chan['mapped'] = pd.to_numeric(st_chan['mapped'], errors='coerce')
    st_chan['mapped_diag'] = pd.to_numeric(st_chan['mapped_diag'], errors='coerce')

    depths = np.array([1, 2, 3, 4])
    for arch, stage_names, col, ls_off in [
        ('cnn', ['conv1', 'conv2', 'conv3', 'conv4'], C['sky'], 0),
        ('vit', ['block1', 'block2', 'block3', 'block4'], C['amber'], 0),
    ]:
        sub_none = st_chan[(st_chan['arch'] == arch) & (st_chan['arm'] == 'none') & (st_chan['transform'] == 'flip')]
        sub_ae = st_chan[(st_chan['arch'] == arch) & (st_chan['arm'] == 'augequi') & (st_chan['sym'] == 'flip') & (st_chan['transform'] == 'flip')]
        m_none = [sub_none[sub_none['stage'] == s]['mapped'].mean() for s in stage_names]
        d_none = [sub_none[sub_none['stage'] == s]['mapped_diag'].mean() for s in stage_names]
        m_ae   = [sub_ae[sub_ae['stage'] == s]['mapped'].mean() for s in stage_names]
        d_ae   = [sub_ae[sub_ae['stage'] == s]['mapped_diag'].mean() for s in stage_names]

        lbl = 'CNN' if arch == 'cnn' else 'ViT'
        ax.plot(depths, d_none, marker='o', color=col, lw=1.9, ls='--', label=f'{lbl} None: $D_{{\\mathrm{{diag}}}}$')
        ax.plot(depths, m_none, marker='s', color=col, lw=1.9, ls='-', label=f'{lbl} None: $D_{{\\mathrm{{map}}}}$')
        ax.fill_between(depths, m_none, d_none, color=col, alpha=0.14)
        if arch == 'cnn':
            ax.plot(depths, d_ae, marker='^', color=C['emerald'], lw=2.1, ls='-', label='CNN Ch-AE: $D_{\\mathrm{diag}}$')
            ax.plot(depths, m_ae, marker='v', color=C['emerald'], lw=1.5, ls=':', label='CNN Ch-AE: $D_{\\mathrm{map}}$')

    ax.annotate('Mirror-pair gap\n($D_{\\mathrm{map}} \\ll D_{\\mathrm{diag}}$):\noriented filter pairs!',
                xy=(1.08, 0.44), xytext=(1.42, 0.02),
                arrowprops=dict(arrowstyle='->', color=C['navy'], lw=1.1),
                fontsize=8.2, fontweight='bold', color=C['navy'],
                bbox=dict(boxstyle='round,pad=0.25', fc='#FFFFFF', ec='#CBD5E1', alpha=0.95))

    ax.set_xticks(depths)
    ax.set_xticklabels(['Stage 1\n(Early)', 'Stage 2', 'Stage 3', 'Stage 4\n(Final $\\Phi$)'], fontsize=8.8)
    ax.set_ylim(-0.04, 1.18)
    ax.set_ylabel('Unexplained Flip Variance (↓ lower = more equivariant)')
    ax.set_title('B. Early Mirror-Pairing Explains Hard-Flip Tax')
    ax.grid(True, linestyle='--')
    ax.legend(loc='upper center', fontsize=7.9, ncol=2, columnspacing=0.6)

    # --- Panel C: Attachment Point Ablation on Parallel Hybrid (60e C10 flip)
    ax = axes[2]
    cb_df = df[df['folder'].isin([f'results_e60_chanboth_s{s}' for s in (0, 1, 2)])]
    ch_df = df[df['folder'].isin([f'results_e60_chan_s{s}' for s in (0, 1, 2)])]

    cats_c = [
        ('None',                  C['slate'],   t1_norm[(t1_norm['arch']=='hybrid') & (t1_norm['arm']=='none')]),
        ('Flip\nAug',             C['sky'],     t1_norm[(t1_norm['arch']=='hybrid') & (t1_norm['sym']=='flip') & (t1_norm['arm']=='aug')]),
        (r'$\phi=\mathrm{fused}$' + '\n(Ch-AE)', C['indigo'], ch_df[(ch_df['arch']=='hybrid') & (ch_df['sym']=='flip') & (ch_df['arm']=='augequi')]),
        (r'$\phi=\mathrm{both}$' + '\n(Ch-AE)',  C['amber'],  cb_df[(cb_df['arch']=='hybrid') & (cb_df['sym']=='flip') & (cb_df['arm']=='augequi')]),
        ('Mirror\n(Hard)',        C['coral'],   hf_df[hf_df['arch']=='hybrid']),
    ]
    xc = np.arange(len(cats_c))
    mc = [mstd(g, 'acc')[0]*100 for _, _, g in cats_c]
    sc = [mstd(g, 'acc')[1]*100 for _, _, g in cats_c]
    ax.bar(xc, mc, width=0.62, yerr=sc, color=[col for _, col, _ in cats_c], capsize=3,
           edgecolor='#FFFFFF', lw=0.7, zorder=3)

    ax.text(2, mc[2] + sc[2] + 0.35, f'{mc[2]:.2f}%\nCNN $D_{{pc}}$=0.28',
            ha='center', va='bottom', fontsize=7.6, fontweight='bold', color=C['indigo'])
    ax.text(3, mc[3] + sc[3] + 0.35, f'{mc[3]:.2f}%\nCNN $D_{{pc}}$=0.009',
            ha='center', va='bottom', fontsize=7.6, fontweight='bold', color='#B45309')
    ax.annotate('−3.30 pp', xy=(3.0, mc[3] + sc[3] + 2.35), xytext=(2.65, 85.15),
                ha='center', fontsize=8.1, fontweight='bold', color=C['coral'],
                arrowprops=dict(arrowstyle='->', color=C['coral'], lw=1.2))

    ax.set_xticks(xc)
    ax.set_xticklabels([lab for lab, _, _ in cats_c], fontsize=8.0, fontweight='bold')
    ax.set_ylim(72.0, 86.8)
    ax.set_ylabel('Parallel Hybrid Test Accuracy (%, ↑ better)')
    ax.set_title('C. Attachment Point $\\phi$ Ablation (60e C10)')
    ax.grid(True, axis='y', linestyle='--')

    save_fig(fig, 'fig2_hard_vs_soft_and_mirror_pairs')


# ==============================================================================
# FIGURE 3: Causal Proof of CNN -> Hybrid Shift Transfer & Zfill Control
# ==============================================================================
def make_fig3():
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.35), gridspec_kw={'width_ratios': [1.0, 1.12, 1.08]})
    fig.subplots_adjust(wspace=0.30)

    # --- Panel A: PE Removal (hardshift) causal proof on C10 (50k), d5k, and C10+BCrop
    ax = axes[0]
    hs60 = df[df['folder'] == 'results_e60_hardshift']
    d5   = df[df['folder'] == 'results_d5k']
    hs5  = df[df['folder'] == 'results_d5k_hardshift']
    bc   = df[df['folder'] == 'results_e60_bcrop']
    hsbc = df[df['folder'] == 'results_e60_bcrop_hardshift']

    groups = ['50k\nViT', '50k\nHybrid', '5k\nViT', '5k\nHybrid', 'BCrop\nViT', 'BCrop\nHybrid']
    none_m, none_s, hs_m, hs_s = [], [], [], []
    pairs = [
        (t1_norm[(t1_norm['arch']=='vit') & (t1_norm['arm']=='none')], hs60[hs60['arch']=='vit']),
        (t1_norm[(t1_norm['arch']=='hybrid') & (t1_norm['arm']=='none')], hs60[hs60['arch']=='hybrid']),
        (d5[(d5['arch']=='vit') & (d5['arm']=='none')], hs5[hs5['arch']=='vit']),
        (d5[(d5['arch']=='hybrid') & (d5['arm']=='none')], hs5[hs5['arch']=='hybrid']),
        (bc[(bc['arch']=='vit') & (bc['arm']=='none')], hsbc[hsbc['arch']=='vit']),
        (bc[(bc['arch']=='hybrid') & (bc['arm']=='none')], hsbc[hsbc['arch']=='hybrid']),
    ]
    for a, b in pairs:
        m1, s1 = mstd(a, 'acc'); m2, s2 = mstd(b, 'acc')
        none_m.append(m1*100); none_s.append(s1*100)
        hs_m.append(m2*100);   hs_s.append(s2*100)

    x = np.array([0.0, 0.85, 1.95, 2.80, 3.90, 4.75])
    w = 0.32
    ax.bar(x - w/2, none_m, w, yerr=none_s, color=C['slate'], capsize=2.5, edgecolor='#FFF', label='With Learned PE')
    bar_cols = [C['coral'], C['emerald'], C['coral'], C['emerald'], C['coral'], C['emerald']]
    ax.bar(x + w/2, hs_m, w, yerr=hs_s, color=bar_cols, capsize=2.5, edgecolor='#FFF', label='No PE (Exact Shift, $D=0$)')

    ax.axvline(1.40, color='#CBD5E1', ls='--', lw=0.9)
    ax.axvline(3.35, color='#CBD5E1', ls='--', lw=0.9)

    for i in range(len(groups)):
        diff = hs_m[i] - none_m[i]
        col = C['coral'] if i % 2 == 0 else '#065F46'
        x_bar = x[i] + w/2
        top = max(none_m[i] + none_s[i], hs_m[i] + hs_s[i]) + 1.4
        if none_m[i] - hs_m[i] > 2.5:
            ax.annotate(f'{diff:+.2f}',
                        xy=(x_bar, hs_m[i] + hs_s[i] + 0.6),
                        xytext=(x_bar, top + 0.3),
                        ha='center', va='bottom', fontsize=7.5, fontweight='bold', color=col,
                        arrowprops=dict(arrowstyle='->', color=col, lw=0.95, shrinkA=1, shrinkB=1))
        else:
            ax.text(x_bar, top, f'{diff:+.2f}', ha='center', va='bottom',
                    fontsize=7.5, fontweight='bold', color=col)

    ax.set_xticks(x)
    ax.set_xticklabels(groups, fontsize=7.6, fontweight='bold')
    ax.set_ylim(40, 98.0)
    ax.set_ylabel('Test Accuracy (%, ↑ higher is better)')
    ax.set_title('A. Removing PE (Exact Shift, $D_{\\mathrm{shift}}=0$; Δpp)', fontsize=9.6)
    ax.grid(True, axis='y', linestyle='--')
    h = [mpatches.Patch(color=C['slate'], label='Standard (+PE)'),
         mpatches.Patch(color=C['coral'], label='ViT No-PE ($D=0$)'),
         mpatches.Patch(color=C['emerald'], label='Hybrid No-PE ($D=0$)')]
    ax.legend(handles=h, loc='upper left', fontsize=6.9, ncol=1)

    # --- Panel B: Shift Defect Log-Scale (trained shift4, composed shift8, untrained from flip)
    ax = axes[1]
    cats = ['None\n(shift4)', 'Shift Aug\n(shift4)', 'Shift Equi\n(shift4)', 'Shift AE\n(shift4)', 'Shift AE\n(shift8*)', 'Flip AE\n(shift4*)']
    def get_val(arch, sym, arm, loss, col):
        sub = t1_norm[(t1_norm['arch']==arch) & (t1_norm['arm']==arm) & (t1_norm['sym']==sym) & (t1_norm['loss']==loss)]
        return mstd(sub, col)

    specs = [
        ('', 'none', '', 'Dpc_shift4'),
        ('shift', 'aug', '', 'Dpc_shift4'),
        ('shift', 'equi', 'channel', 'Dpc_shift4'),
        ('shift', 'augequi', 'channel', 'Dpc_shift4'),
        ('shift', 'augequi', 'channel', 'Dpc_shift8'),
        ('flip', 'augequi', 'channel', 'Dpc_shift4'),
    ]
    vit_m, vit_s, hyb_m, hyb_s = [], [], [], []
    for sym, arm, loss, col in specs:
        m1, s1 = get_val('vit', sym, arm, loss, col)
        m2, s2 = get_val('hybrid', sym, arm, loss, col)
        vit_m.append(m1); vit_s.append(s1)
        hyb_m.append(m2); hyb_s.append(s2)

    x = np.arange(len(cats))
    w = 0.35
    ax.bar(x - w/2, vit_m, w, color=C['amber'], edgecolor='#FFF', label='TinyViT', zorder=3)
    ax.bar(x + w/2, hyb_m, w, color=C['emerald'], edgecolor='#FFF', label='Hybrid (CNN→ViT)', zorder=3)
    for i in range(len(cats)):
        ratio = vit_m[i] / max(hyb_m[i], 1e-6)
        ax.text(x[i] + w/2, hyb_m[i] * 1.25, f'{ratio:.1f}×\nlower', ha='center', va='bottom',
                fontsize=7.0, fontweight='bold', color='#065F46')

    ax.set_yscale('log')
    ax.set_ylim(1.5e-4, 2.6)
    ax.set_xticks(x)
    ax.set_xticklabels(cats, fontsize=7.6)
    ax.set_ylabel(r'Per-Channel Shift Defect $D_{\mathrm{pc}}$ (log, ↓ lower is better)')
    ax.set_title('B. Shift Defect & Cross-Symmetry (*untrained)', fontsize=9.8)
    ax.grid(True, axis='y', linestyle='--')
    ax.legend(loc='upper right', fontsize=7.8)

    # --- Panel C: Boundary Control — Circular Wrap vs Zero-Fill vs RandomCrop (bcrop)
    ax = axes[2]
    zf = df[df['folder'] == 'results_e60_zfill']
    bc = df[df['folder'] == 'results_e60_bcrop']

    regimes = ['Circular\nWrap', 'Zero-Fill\nShift', 'RandomCrop\n(bcrop)']
    # Plot ViT and Hybrid delta accuracy from none under shift_aug and shift_augequi
    vit_aug, vit_ae, hyb_aug, hyb_ae = [], [], [], []
    # Wrap
    vn = mstd(t1_norm[(t1_norm['arch']=='vit')&(t1_norm['arm']=='none')], 'acc')[0]*100
    hn = mstd(t1_norm[(t1_norm['arch']=='hybrid')&(t1_norm['arm']=='none')], 'acc')[0]*100
    vit_aug.append(mstd(t1_norm[(t1_norm['arch']=='vit')&(t1_norm['sym']=='shift')&(t1_norm['arm']=='aug')], 'acc')[0]*100 - vn)
    vit_ae.append(mstd(t1_norm[(t1_norm['arch']=='vit')&(t1_norm['sym']=='shift')&(t1_norm['arm']=='augequi')&(t1_norm['loss']=='channel')], 'acc')[0]*100 - vn)
    hyb_aug.append(mstd(t1_norm[(t1_norm['arch']=='hybrid')&(t1_norm['sym']=='shift')&(t1_norm['arm']=='aug')], 'acc')[0]*100 - hn)
    hyb_ae.append(mstd(t1_norm[(t1_norm['arch']=='hybrid')&(t1_norm['sym']=='shift')&(t1_norm['arm']=='augequi')&(t1_norm['loss']=='channel')], 'acc')[0]*100 - hn)
    # Zfill
    vit_aug.append(mstd(zf[(zf['arch']=='vit')&(zf['arm']=='aug')], 'acc')[0]*100 - vn)
    vit_ae.append(mstd(zf[(zf['arch']=='vit')&(zf['arm']=='augequi')], 'acc')[0]*100 - vn)
    hyb_aug.append(mstd(zf[(zf['arch']=='hybrid')&(zf['arm']=='aug')], 'acc')[0]*100 - hn)
    hyb_ae.append(mstd(zf[(zf['arch']=='hybrid')&(zf['arm']=='augequi')], 'acc')[0]*100 - hn)
    # Bcrop
    vbn = mstd(bc[(bc['arch']=='vit')&(bc['arm']=='none')], 'acc')[0]*100
    hbn = mstd(bc[(bc['arch']=='hybrid')&(bc['arm']=='none')], 'acc')[0]*100
    vit_aug.append(mstd(bc[(bc['arch']=='vit')&(bc['sym']=='shift')&(bc['arm']=='aug')], 'acc')[0]*100 - vbn)
    vit_ae.append(mstd(bc[(bc['arch']=='vit')&(bc['sym']=='shift')&(bc['arm']=='augequi')], 'acc')[0]*100 - vbn)
    hyb_aug.append(mstd(bc[(bc['arch']=='hybrid')&(bc['sym']=='shift')&(bc['arm']=='aug')], 'acc')[0]*100 - hbn)
    hyb_ae.append(mstd(bc[(bc['arch']=='hybrid')&(bc['sym']=='shift')&(bc['arm']=='augequi')], 'acc')[0]*100 - hbn)

    x = np.arange(3)
    w = 0.19
    ax.axhline(0, color=C['navy'], lw=0.9)
    ax.bar(x - 1.5*w, vit_aug, w*0.92, color='#FCD34D', edgecolor='#B45309', lw=0.8, label='ViT Shift-Aug')
    ax.bar(x - 0.5*w, vit_ae,  w*0.92, color=C['amber'], edgecolor='#FFF', label='ViT Shift-AE')
    ax.bar(x + 0.5*w, hyb_aug, w*0.92, color='#6EE7B7', edgecolor='#047857', lw=0.8, label='Hybrid Shift-Aug')
    ax.bar(x + 1.5*w, hyb_ae,  w*0.92, color=C['emerald'], edgecolor='#FFF', label='Hybrid Shift-AE')

    ax.annotate('Wrap-seam artifact\nresolved by zero-fill!',
                xy=(0 - 0.5*w, vit_ae[0]), xytext=(0.45, -4.6),
                arrowprops=dict(arrowstyle='->', color=C['coral'], lw=1.1),
                fontsize=7.3, fontweight='bold', color=C['coral'])
    ax.text(1 + 1.5*w, hyb_ae[1] + 0.18, '+1.04 pp\n$D_{pc}=0.001$', ha='center', va='bottom',
            fontsize=7.0, fontweight='bold', color='#065F46')

    ax.set_xticks(x)
    ax.set_xticklabels(regimes, fontsize=8.2, fontweight='bold')
    ax.set_ylim(-5.8, 3.0)
    ax.set_ylabel(r'$\Delta$ Accuracy vs. Matching None (pp, ↑ higher is better)')
    ax.set_title('C. Boundary Control: Wrap vs. Zero-Fill', fontsize=9.8)
    ax.grid(True, axis='y', linestyle='--')
    ax.legend(loc='lower right', fontsize=7.1, ncol=2)

    save_fig(fig, 'fig3_shift_transfer_and_zfill')


# ==============================================================================
# FIGURE 4: Modular Hybrid Schematic + Tier 2 Stage Buffering Waterfall
# ==============================================================================
def make_fig4():
    # 8.4 in wide -> 6.0/8.4 = 0.714x in JMLR, so >=9.8 pt here prints at >=7.0 pt!
    fig = plt.figure(figsize=(8.4, 8.2))
    gs = fig.add_gridspec(2, 1, height_ratios=[0.98, 1.18], hspace=0.40)

    # --- Panel A: Clean Vector Schematic of Parallel Bidirectional Cross-Attention Hybrid
    ax = fig.add_subplot(gs[0])
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 7.05)
    ax.axis('off')
    ax.set_facecolor('#FFFFFF')
    ax.set_title('A. Parallel Hybrid & One-Sided Modular Buffering', fontsize=11.5, fontweight='bold', pad=4)

    def box(x, y, w, h, text, fc, ec, tc='#0F172A', fs=10.5, sub_fs=9.8, bold=True, sub=None):
        p = FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.09,rounding_size=0.22',
                           facecolor=fc, edgecolor=ec, linewidth=1.4, zorder=3)
        ax.add_patch(p)
        if sub:
            ax.text(x + w/2, y + h*0.69, text, ha='center', va='center', fontsize=fs,
                    fontweight='bold' if bold else 'normal', color=tc, zorder=4)
            ax.text(x + w/2, y + h*0.29, sub, ha='center', va='center', fontsize=sub_fs,
                    color='#334155', zorder=4, linespacing=1.18)
        else:
            ax.text(x + w/2, y + h/2, text, ha='center', va='center', fontsize=fs,
                    fontweight='bold' if bold else 'normal', color=tc, zorder=4)

    def arr(x1, y1, x2, y2, col='#334155', lw=1.45, rad=0.0, ls='-'):
        a = FancyArrowPatch((x1, y1), (x2, y2), arrowstyle='-|>,head_length=5.5,head_width=3.2',
                            color=col, lw=lw, linestyle=ls,
                            connectionstyle=f'arc3,rad={rad}', zorder=4)
        ax.add_patch(a)

    # Pretrained zone & New bridge zone shading
    ax.add_patch(FancyBboxPatch((0.15, 3.55), 11.7, 2.15, boxstyle='round,pad=0.08,rounding_size=0.26',
                                facecolor='#F1F5F9', edgecolor='#CBD5E1', ls='--', lw=1.0, zorder=0))
    ax.text(0.28, 5.48, r'Pretrained Branches ($\eta_{\mathrm{pre}}=5\times 10^{-5}$)',
            fontsize=9.1, fontweight='bold', color='#475569', ha='left', zorder=5,
            bbox=dict(boxstyle='round,pad=0.08', fc='#F1F5F9', ec='none'))

    ax.add_patch(FancyBboxPatch((0.15, 0.10), 11.7, 3.10, boxstyle='round,pad=0.08,rounding_size=0.26',
                                facecolor='#ECFDF5', edgecolor='#6EE7B7', ls='--', lw=1.1, zorder=0))
    ax.text(1.12, 2.92, r'Equivariance Buffer ($\eta_{\mathrm{new}}=10\eta_{\mathrm{pre}}$)',
            fontsize=9.0, fontweight='bold', color='#065F46', ha='left', zorder=5,
            bbox=dict(boxstyle='round,pad=0.08', fc='#ECFDF5', ec='none'))

    box(3.8, 6.12, 4.4, 0.70, 'Input Pair  $(x,\\; g\\cdot x)$', '#EFF6FF', C['sky'], fs=10.6)
    box(0.42, 3.72, 5.18, 1.40, 'CNN Branch', '#FFFFFF', C['sky'], fs=10.6, sub_fs=9.8,
        sub='ResNet-50 L3 (14×14)\nstays anchored: $D_{\\mathrm{pc}}\\approx$ 0.65–0.76')
    box(6.40, 3.72, 5.18, 1.40, 'ViT Branch', '#FFFFFF', C['amber'], fs=10.6, sub_fs=9.8,
        sub='ViT-S/16 patches (14×14)\npartially adapts: $D_{\\mathrm{pc}}\\approx$ 0.21–0.41')

    box(0.55, 1.62, 4.80, 0.90, r'Cross-Attn  $\mathrm{C}\!\to\!\mathrm{V}$', '#FFFFFF', C['teal'], fs=10.4, sub_fs=9.8,
        sub='Q = CNN,  K/V = ViT')
    box(6.65, 1.62, 4.80, 0.90, r'Cross-Attn  $\mathrm{V}\!\to\!\mathrm{C}$', '#FFFFFF', C['teal'], fs=10.4, sub_fs=9.8,
        sub='Q = ViT,  K/V = CNN')

    box(0.95, 0.22, 5.85, 0.92, r'Fused Map  $\Phi_{\mathrm{fused}}$ (14×14)', '#D1FAE5', C['emerald'], fs=10.5, sub_fs=9.8,
        sub='2×Conv+GN $\\to$ $D_{\\mathrm{pc}} =$ 0.002–0.03')
    box(7.55, 0.22, 3.65, 0.92, r'$\mathcal{L}_{\mathrm{equi}}^{\mathrm{channel}}$' + '\n+ GAP Head', '#EEF2FF', C['indigo'], fs=10.3)

    arr(5.55, 6.02, 5.15, 5.23, C['sky'])
    arr(6.45, 6.02, 7.20, 5.23, C['amber'])
    arr(0.85, 3.62, 0.85, 2.63, C['sky'])
    arr(11.15, 3.62, 11.15, 2.63, C['amber'])
    arr(5.45, 3.62, 6.75, 2.63, C['slate'], lw=1.1, ls='--')
    arr(6.55, 3.62, 5.35, 2.63, C['slate'], lw=1.1, ls='--')
    arr(2.95, 1.52, 3.35, 1.25, C['teal'])
    arr(9.05, 1.52, 5.45, 1.25, C['teal'])
    arr(6.91, 0.68, 7.44, 0.68, C['indigo'], lw=1.7)

    # --- Panel B: 2x2 Tier 2 Stage Waterfall for Parallel Hybrid across all 4 datasets
    gs_r = gs[1].subgridspec(2, 2, hspace=0.54, wspace=0.18)
    st2 = st[(st['tier'] == 2) & (st['folder'].isin(['t2_eurosat', 't2_pcam', 't2_cifar100', 't2_pets'])) & (st['backbone'] == 'ours')].copy()
    st2['per_channel'] = pd.to_numeric(st2['per_channel'], errors='coerce')

    stages = ['cnn_branch', 'vit_branch', 'c2v', 'v2c', 'fused']
    st_labels = ['CNN\nBr.', 'ViT\nBr.', 'C→V', 'V→C', 'Fused\n($\\Phi$)']
    ds_specs = [
        ('eurosat',  1.0,  'EuroSAT (True $D_4$, $f=1.0$)'),
        ('pcam',     1.0,  'PCam (True $D_4$, $f=1.0$)'),
        ('cifar100', 0.01, 'CIFAR-100 (Missp. $D_4$, $f=0.01$)'),
        ('pets',     0.01, 'Pets (Missp. $D_4$, $f=0.01$)'),
    ]
    for idx, (ds, frac, title) in enumerate(ds_specs):
        ax = fig.add_subplot(gs_r[idx // 2, idx % 2])
        sub_ds = st2[(st2['dataset'] == ds) & (st2['frac'] == frac)]
        for arm in ['none', 'aug', 'equi', 'augequi']:
            sub_a = sub_ds[sub_ds['arm'] == arm]
            per_seed = sub_a.groupby(['seed', 'stage'])['per_channel'].mean().unstack()
            vals = [per_seed[s].mean() for s in stages]
            errs = [per_seed[s].std(ddof=1) for s in stages]
            err_lo = [min(e, 0.45 * v) for v, e in zip(vals, errs)]
            lw = 2.3 if arm in ('equi', 'augequi') else 1.6
            ls = '-' if arm in ('equi', 'augequi') else '--'
            ax.errorbar(range(5), vals, yerr=[err_lo, errs], marker='o', ms=5.4, lw=lw, ls=ls,
                        color=ARM_COLORS[arm], capsize=2.2, label=ARM_LABELS[arm])

        sub_ae = sub_ds[sub_ds['arm'] == 'augequi']
        c_val = sub_ae[sub_ae['stage'] == 'cnn_branch']['per_channel'].mean()
        f_val = sub_ae[sub_ae['stage'] == 'fused']['per_channel'].mean()
        if ds == 'eurosat':
            txt_x, txt_y = 2.05, 0.030
        elif ds == 'pcam':
            txt_x, txt_y = 1.95, 0.014
        else:
            txt_x, txt_y = 1.75, 0.008
        ax.annotate(f'{c_val/f_val:.0f}× drop\n({f_val:.4f})',
                    xy=(4, f_val), xytext=(txt_x, txt_y),
                    arrowprops=dict(arrowstyle='->', color=C['indigo'], lw=1.1),
                    fontsize=9.8, fontweight='bold', color=C['indigo'])

        ax.set_yscale('log')
        ax.set_ylim(7e-4, 1.45)
        ax.set_xticks(range(5))
        ax.set_xticklabels(st_labels, fontsize=9.8)
        ax.tick_params(axis='y', labelsize=9.8)
        if idx % 2 == 0:
            ax.set_ylabel(r'Stage $D_{\mathrm{pc}}^{D_4}$ (log)', fontsize=10.2)
        ax.set_title(title, fontsize=10.4, fontweight='bold', pad=5)
        ax.grid(True, axis='y', linestyle='--')
        if idx == 0:
            ax.legend(loc='lower left', fontsize=9.0, ncol=2, columnspacing=0.5, handlelength=1.3,
                      borderpad=0.22, labelspacing=0.22)

    fig.text(0.50, 0.525, 'B. Stage-by-Stage Equivariance Buffering Across All 4 Tier-2 Datasets',
             ha='center', fontsize=11.3, fontweight='bold')
    save_fig(fig, 'fig4_architecture_and_buffering_schematic')


# ==============================================================================
# FIGURE 5: Tier 2 Grand Matrix — True vs Misspecified Symmetry (720 Runs!)
# ==============================================================================
def make_fig5():
    fig, axes = plt.subplots(2, 2, figsize=(13.6, 8.2))
    fig.subplots_adjust(hspace=0.35, wspace=0.08, right=0.90)

    datasets = [
        ('eurosat',  'A. EuroSAT — True $D_4$ Symmetry (Overhead Satellite, 10 cls)'),
        ('pcam',     'B. PCam — True $D_4$ Symmetry (Histopathology, 2 cls)'),
        ('cifar100', 'C. CIFAR-100 — Misspecified $D_4$ (Natural Upright, 100 cls)'),
        ('pets',     'D. Oxford-IIIT Pets — Misspecified $D_4$ (Natural Upright, 37 cls)'),
    ]
    bbs = ['resnet50', 'vit_s16', 'coatnet0', 'maxvit_t', 'ours']
    fracs = [0.01, 0.1, 1.0]
    from matplotlib.colors import TwoSlopeNorm

    row_ims = {}
    for idx, (ds, title) in enumerate(datasets):
        row, col = idx // 2, idx % 2
        ax = axes[row, col]
        sub_ds = t2[t2['dataset'] == ds]
        mat = np.zeros((len(bbs), 6))
        raw_acc = np.zeros((len(bbs), 6))
        for i, bb in enumerate(bbs):
            for j, frac in enumerate(fracs):
                s = sub_ds[(sub_ds['backbone'] == bb) & (sub_ds['frac'] == frac)]
                a_aug = mstd(s[s['arm'] == 'aug'], 'acc')[0] * 100
                a_eq  = mstd(s[s['arm'] == 'equi'], 'acc')[0] * 100
                a_ae  = mstd(s[s['arm'] == 'augequi'], 'acc')[0] * 100
                mat[i, 2*j]     = a_eq - a_aug
                mat[i, 2*j + 1] = a_ae - a_aug
                raw_acc[i, 2*j]     = a_eq
                raw_acc[i, 2*j + 1] = a_ae

        vmax = 5.0 if row == 0 else 8.0
        vmin = -5.0 if row == 0 else -20.0
        norm = TwoSlopeNorm(vmin=vmin, vcenter=0.0, vmax=vmax)
        im = ax.imshow(mat, cmap='RdYlGn', norm=norm, aspect='auto')
        row_ims[row] = im

        ax.axvline(1.5, color='#1E293B', lw=1.6)
        ax.axvline(3.5, color='#1E293B', lw=1.6)
        ax.add_patch(mpatches.Rectangle((-0.5, 3.5), 6.0, 1.0, fill=False, edgecolor='#065F46', lw=2.3, zorder=5))

        for i in range(len(bbs)):
            for c_idx in range(6):
                val = mat[i, c_idx]
                acc_v = raw_acc[i, c_idx]
                txt_col = '#FFFFFF' if (val < vmin*0.55 or val > vmax*0.72) else '#0F172A'
                val_str = f'{val:+.1f}' if abs(val) >= 0.05 else '0.0'
                ax.text(c_idx, i - 0.14, val_str, ha='center', va='center',
                        fontsize=9.3, fontweight='bold', color=txt_col)
                ax.text(c_idx, i + 0.24, f'({acc_v:.1f}%)', ha='center', va='center',
                        fontsize=7.9, color=txt_col, alpha=0.90)

        ax.set_yticks(range(len(bbs)))
        if col == 0:
            ax.set_yticklabels([BB_LABELS[b] for b in bbs], fontsize=9.4, fontweight='bold')
        else:
            ax.set_yticklabels([])
            ax.tick_params(axis='y', length=0)
        ax.set_xticks(range(6))
        ax.set_xticklabels(['Equi\n(1%)', 'AE\n(1%)', 'Equi\n(10%)', 'AE\n(10%)', 'Equi\n(100%)', 'AE\n(100%)'],
                           fontsize=8.8)
        ax.set_title(title, fontsize=10.2, pad=8)

    # One clean shared colorbar per row on far right
    for row in (0, 1):
        pos = axes[row, 1].get_position()
        cax = fig.add_axes([0.915, pos.y0, 0.015, pos.height])
        cbar = fig.colorbar(row_ims[row], cax=cax)
        cbar.ax.tick_params(labelsize=8.5)
        cbar.set_label(r'$\Delta$ Acc vs. Aug (pp, ↑ higher is better)', fontsize=8.8)

    fig.suptitle('Tier 2 Symmetry Phase Diagram Across All 720 Pretrained Runs: $\\Delta$ Upright Accuracy vs. $D_4$ Augmentation (↑ green = beats Aug)\n(Cell values: $\\Delta$ pp over Aug; parentheses: absolute 3-seed mean accuracy; green box = Parallel Hybrid)',
                 fontsize=11.0, fontweight='bold', y=0.985)
    save_fig(fig, 'fig5_tier2_symmetry_phase_diagram')


# ==============================================================================
# FIGURE 6: Low-Data Modular Buffering & Full-Data Misspecified Trade-off
# ==============================================================================
def make_fig6():
    # 8.6 in wide -> 6.0/8.6 = 0.698x in JMLR, so >=10.0 pt here prints at >=7.0 pt!
    fig = plt.figure(figsize=(8.6, 7.1))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.05, 1.0], hspace=0.64, wspace=0.22)

    bbs = ['resnet50', 'vit_s16', 'coatnet0', 'maxvit_t', 'ours']

    for p_idx, (ds, label) in enumerate([('pets', 'A. Pets ($f=0.01$, $n=37$)'),
                                         ('cifar100', 'B. CIFAR-100 ($f=0.01$, $n=500$)')]):
        ax = fig.add_subplot(gs[0, p_idx])
        sub_ds = t2[(t2['dataset'] == ds) & (t2['frac'] == 0.01)]
        arms = ['none', 'aug', 'equi', 'augequi']
        xs = np.arange(4)
        for bb in bbs:
            s = sub_ds[sub_ds['backbone'] == bb]
            ys = [mstd(s[s['arm'] == a], 'acc')[0] * 100 for a in arms]
            es = [mstd(s[s['arm'] == a], 'acc')[1] * 100 for a in arms]
            is_ours = (bb == 'ours')
            ax.errorbar(xs, ys, yerr=es, marker='o' if is_ours else 's',
                        ms=7.8 if is_ours else 5.5,
                        lw=2.8 if is_ours else 1.7,
                        ls='-' if is_ours else ('--' if bb == 'resnet50' else '-'),
                        color=BB_COLORS[bb], capsize=3,
                        zorder=6 if is_ours else 3, label=BB_LABELS[bb])

        s_o = sub_ds[(sub_ds['backbone'] == 'ours') & (sub_ds['arm'] == 'augequi')]
        yo = mstd(s_o, 'acc')[0] * 100
        dpc_o = mstd(s_o, 'Dpc_d4')[0]
        ax.annotate(f'Parallel Hybrid: {yo:.1f}%\n($D_{{\\mathrm{{pc}}}}={dpc_o:.3f}$)',
                    xy=(3, yo), xytext=(1.35 if ds == 'pets' else 1.25, yo + (15.5 if ds == 'pets' else 16.0)),
                    arrowprops=dict(arrowstyle='->', color=C['emerald'], lw=1.3),
                    fontsize=9.8, fontweight='bold', color='#065F46',
                    bbox=dict(boxstyle='round,pad=0.22', fc='#ECFDF5', ec=C['emerald'], lw=0.9))
        if ds == 'pets':
            ax.annotate('ViT / CoAtNet /\nMaxViT drop\n(11–28%)',
                        xy=(3, 15.1), xytext=(0.15, 10.0),
                        arrowprops=dict(arrowstyle='->', color=C['coral'], lw=1.1),
                        fontsize=9.6, fontweight='bold', color=C['coral'])
        ax.set_xticks(xs)
        ax.set_xticklabels(['None', 'Aug', 'Equi\n(chan)', 'Aug+Equi\n(chan)'], fontsize=10.0)
        ax.tick_params(axis='y', labelsize=10.0)
        if p_idx == 0:
            ax.set_ylabel('Test Accuracy (%, ↑ better)', fontsize=10.5)
        ax.set_title(label, fontsize=11.2, fontweight='bold')
        ax.set_ylim(5, 76 if ds == 'pets' else 68)
        ax.grid(True, linestyle='--')

    bb_handles = [
        Line2D([0], [0], color=BB_COLORS[b], marker='o' if b == 'ours' else 's',
               lw=2.6 if b == 'ours' else 1.8, ls='--' if b == 'resnet50' else '-',
               ms=6.5 if b == 'ours' else 5.5, label=BB_LABELS[b])
        for b in bbs
    ]
    fig.legend(handles=bb_handles, loc='center', bbox_to_anchor=(0.50, 0.478),
               ncol=5, fontsize=9.6, columnspacing=0.85, handlelength=1.6)

    # --- Panel C: Misspecified Symmetry at Full Data (f=1.0, CIFAR-100)
    ax = fig.add_subplot(gs[1, :])
    sub_c100 = t2[(t2['dataset'] == 'cifar100') & (t2['frac'] == 1.0)]
    for bb in ['vit_s16', 'coatnet0', 'maxvit_t', 'ours']:
        s = sub_c100[sub_c100['backbone'] == bb]
        pts = {}
        for arm in ['none', 'aug', 'equi', 'augequi']:
            pts[arm] = (mstd(s[s['arm'] == arm], 'Dpc_d4')[0], mstd(s[s['arm'] == arm], 'acc')[0] * 100)
        ax.annotate('', xy=pts['equi'], xytext=pts['aug'],
                    arrowprops=dict(arrowstyle='->', color=BB_COLORS[bb], lw=2.0, alpha=0.88), zorder=3)
        for arm, mk, sz in [('none', 'x', 58), ('aug', 's', 62), ('equi', 'o', 84), ('augequi', '^', 64)]:
            ax.scatter(*pts[arm], color=BB_COLORS[bb], marker=mk, s=sz,
                       edgecolor='#FFFFFF' if mk != 'x' else None, lw=0.7, zorder=5)

    ax.annotate('Equi beats Aug by +2.7 to +3.3 pp\nwith ~2× lower $D_{\\mathrm{pc}}$\n(ResNet-50: +6.9 pp below axis)',
                xy=(0.150, 87.50), xytext=(0.028, 87.35), va='center',
                arrowprops=dict(arrowstyle='->', color='#065F46', lw=1.3),
                fontsize=9.8, fontweight='bold', color='#065F46',
                bbox=dict(boxstyle='round,pad=0.25', fc='#ECFDF5', ec=C['emerald'], lw=0.9))

    ax.set_xscale('log')
    ax.set_xlim(0.025, 0.95)
    ax.set_xticks([0.03, 0.05, 0.1, 0.2, 0.4, 0.8])
    ax.set_xticklabels(['0.03', '0.05', '0.1', '0.2', '0.4', '0.8'], fontsize=10.0)
    ax.tick_params(axis='y', labelsize=10.0)
    ax.xaxis.set_minor_formatter(plt.NullFormatter())
    ax.set_ylim(80.6, 89.2)
    ax.set_xlabel(r'Per-Channel $D_4$ Defect $D_{\mathrm{pc}}^{D_4}$ (log, ↓ better)', fontsize=10.5)
    ax.set_ylabel('Upright C100 Acc (%, ↑)', fontsize=10.5)
    ax.set_title('C. Misspecified $D_4$ ($f=1.0$): Clean-View Equi Beats Aug on Every Backbone', fontsize=11.2, fontweight='bold')
    ax.grid(True, linestyle='--')

    handles = [
        Line2D([0], [0], marker='x', color=C['navy'], lw=0, ms=7.0, label='None'),
        Line2D([0], [0], marker='s', color='w', markerfacecolor=C['navy'], ms=6.5, label='Aug'),
        Line2D([0], [0], marker='o', color='w', markerfacecolor=C['navy'], ms=7.2, label='Equi (chan)'),
        Line2D([0], [0], marker='^', color='w', markerfacecolor=C['navy'], ms=7.0, label='Aug+Equi'),
    ]
    ax.legend(handles=handles, loc='lower right', fontsize=9.6, ncol=4, columnspacing=0.75, handletextpad=0.3)

    save_fig(fig, 'fig6_tier2_buffering_and_collapse')


# ==============================================================================
# FIGURE 7: Discrete-to-Continuous Transfer (Angles, LEE, and Prop. 6 Check!)
# ==============================================================================
def make_fig7():
    fig, axes = plt.subplots(1, 3, figsize=(14.6, 4.4), gridspec_kw={'width_ratios': [1.08, 1.10, 1.02]})
    fig.subplots_adjust(wspace=0.28)

    # --- Panel A: Rotation Angle Profile (0, 15, 30, 45, 90, 180, 270) on PCam f=0.1 (ViT-S/16) & Pets f=1.0 (Ours)
    ax = axes[0]
    angles = [0, 15, 30, 45, 90, 180, 270]
    cols   = ['acc', 'acc_rot15', 'acc_rot30', 'acc_rot45', 'acc_rot90', 'acc_rot180', 'acc_rot270']
    x_idx  = np.arange(len(angles))

    # Plot PCam f=0.1 (mean over 4 non-ResNet backbones) -> super smooth & decisive!
    sub_pcam = t2[(t2['dataset'] == 'pcam') & (t2['frac'] == 0.1) & (t2['backbone'] != 'resnet50')]
    for arm in ['none', 'aug', 'equi', 'augequi']:
        s = sub_pcam[sub_pcam['arm'] == arm]
        ys = [s[c].mean() * 100 for c in cols]
        # std over 4 backbones x 3 seeds (SEM)
        es = [s[c].std(ddof=1) / np.sqrt(len(s)) * 100 for c in cols]
        lw = 2.3 if arm in ('equi', 'augequi') else 1.7
        ax.errorbar(x_idx, ys, yerr=es, marker='o', ms=5.5, lw=lw,
                    ls='-' if arm in ('equi', 'augequi') else '--',
                    color=ARM_COLORS[arm], capsize=2.5, label=ARM_LABELS[arm])

    ax.axvspan(0.6, 3.4, color='#FEF3C7', alpha=0.45, zorder=0)
    ax.text(2.0, 83.42, 'Unseen Continuous\nRotations (15°–45°)', ha='center', va='bottom',
            fontsize=7.2, fontweight='bold', color='#92400E')
    ax.set_xticks(x_idx)
    ax.set_xticklabels([f'{a}°' for a in angles], fontsize=8.2)
    ax.set_ylim(83.1, 90.3)
    ax.set_xlabel('Test Rotation Angle')
    ax.set_ylabel('PCam Test Accuracy (%, 4-BB Mean, ↑ better)')
    ax.set_title('A. Discrete $D_4$ Transfers to Unseen 15°–45°')
    ax.grid(True, linestyle='--')
    ax.legend(loc='lower right', fontsize=7.2)

    # --- Panel B: LEE_rot & untrained LEE_trans reduction across Tier 2 datasets (f=1.0, mean over non-ResNet)
    ax = axes[1]
    ds_list = ['eurosat', 'pcam', 'cifar100', 'pets']
    ds_names = ['EuroSAT', 'PCam', 'CIFAR-100', 'Pets']
    # Relative LEE ratio vs None (median/geom-mean across backbones so scales are directly comparable!)
    # Geometric mean of (LEE_arm / LEE_none) across all 5 backbones x 3 seeds at f=1.0
    ratios_rot = {a: [] for a in ['aug', 'equi', 'augequi']}
    ratios_tr  = {a: [] for a in ['aug', 'equi', 'augequi']}
    for ds in ds_list:
        s_ds = t2[(t2['dataset'] == ds) & (t2['frac'] == 1.0)]
        for a in ['aug', 'equi', 'augequi']:
            rr, rt = [], []
            for bb in ['resnet50', 'vit_s16', 'coatnet0', 'maxvit_t', 'ours']:
                for sd in [0, 1, 2]:
                    r0 = s_ds[(s_ds['backbone']==bb)&(s_ds['seed']==sd)&(s_ds['arm']=='none')].iloc[0]
                    ra = s_ds[(s_ds['backbone']==bb)&(s_ds['seed']==sd)&(s_ds['arm']==a)].iloc[0]
                    rr.append(ra['lee_rot'] / r0['lee_rot'])
                    rt.append(ra['lee_trans'] / r0['lee_trans'])
            ratios_rot[a].append(np.exp(np.mean(np.log(rr))))
            ratios_tr[a].append(np.exp(np.mean(np.log(rt))))

    x = np.arange(len(ds_list))
    w = 0.25
    ax.axhline(1.0, color=C['navy'], ls=':', lw=1.1, label='Baseline (None = 1.0×)')
    for k, a in enumerate(['aug', 'equi', 'augequi']):
        ax.bar(x + (k - 1)*w, ratios_rot[a], width=w*0.88, color=ARM_COLORS[a], edgecolor='#FFF',
               label=f'{ARM_LABELS[a]} ($\\mathrm{{LEE}}_{{\\mathrm{{rot}}}}$)', zorder=3)
        # Overlay diamond markers for untrained LEE_trans!
        ax.scatter(x + (k - 1)*w, ratios_tr[a], marker='D', s=28, color='#FFFFFF',
                   edgecolor=C['navy'], lw=1.1, zorder=5)

    # Dummy legend for diamond
    ax.scatter([], [], marker='D', s=28, color='#FFFFFF', edgecolor=C['navy'], lw=1.1,
               label=r'Untrained $\mathrm{LEE}_{\mathrm{trans}}$ (◆)')

    for i in range(len(ds_list)):
        if ratios_rot['aug'][i] > 1.02:
            ax.text(x[i] - w, ratios_rot['aug'][i] + 0.04, f"{ratios_rot['aug'][i]:.2f}×",
                    ha='center', va='bottom', fontsize=7.0, fontweight='bold', color=C['coral'])
        top_ae = max(ratios_rot['augequi'][i], ratios_tr['augequi'][i])
        ax.text(x[i] + w, top_ae + 0.055, f"{ratios_rot['augequi'][i]:.2f}×",
                ha='center', va='bottom', fontsize=7.1, fontweight='bold', color=C['indigo'])

    ax.set_xticks(x)
    ax.set_xticklabels(ds_names, fontsize=8.3, fontweight='bold')
    ax.set_ylim(0, 1.92)
    ax.set_ylabel('Relative Continuous LEE vs. None (↓ lower is better)')
    ax.set_title('B. Continuous $\\mathrm{LEE}_{\\mathrm{rot}}$ & Untrained $\\mathrm{LEE}_{\\mathrm{trans}}$ ($f=1.0$)')
    ax.grid(True, axis='y', linestyle='--')
    ax.legend(loc='upper left', fontsize=6.7, ncol=2, columnspacing=0.6)

    # --- Panel C: Pooled Defect vs Prediction Disagreement across 720 Tier-2 Grid Runs
    ax = axes[2]
    x_dp = pd.to_numeric(t2['Dpooled_d4'], errors='coerce')
    y_dis = 1.0 - pd.to_numeric(t2['agree_d4'], errors='coerce')
    valid = (x_dp > 0) & (y_dis > 0)
    rho, _ = spearmanr(x_dp[valid], y_dis[valid])
    rho_pc, _ = spearmanr(pd.to_numeric(t2['Dpc_d4'], errors='coerce')[valid], y_dis[valid])
    print(f"Tier-2 disagreement rank check (720 runs): Spearman rho(Dpool)={rho:.4f} vs rho(Dpc)={rho_pc:.4f}")
    for ds_k in ['eurosat', 'pcam', 'cifar100', 'pets']:
        md = valid & (t2['dataset'] == ds_k)
        r1, _ = spearmanr(x_dp[md], y_dis[md])
        r2, _ = spearmanr(pd.to_numeric(t2['Dpc_d4'], errors='coerce')[md], y_dis[md])
        print(f"  [{ds_k:8s}] rho(Dpool)={r1:.4f}, rho(Dpc)={r2:.4f}")

    for arm in ['none', 'aug', 'equi', 'augequi']:
        m = valid & (t2['arm'] == arm)
        ax.scatter(x_dp[m], y_dis[m], c=ARM_COLORS[arm], s=20, alpha=0.68,
                   edgecolor='none', label=ARM_LABELS[arm], zorder=3)

    ax.text(0.05, 0.94, f'720 Tier-2 grid runs\nSpearman $\\rho(D_{{\\mathrm{{pool}}}}) = {rho:.2f}$\nvs. $\\rho(D_{{\\mathrm{{pc}}}}) = {rho_pc:.2f}$\n(higher in all 4 datasets)',
            transform=ax.transAxes, ha='left', va='top', fontsize=8.0, fontweight='bold', color=C['navy'],
            bbox=dict(boxstyle='round,pad=0.3', fc='#FFFFFF', ec='#CBD5E1', alpha=0.95))

    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_xlabel(r'Per-Channel Pooled Defect $D_{\mathrm{pool}}^{\mathrm{pc},D_4}$ (log, ↓ lower is better)')
    ax.set_ylabel(r'Prediction Disagreement $1 - \mathrm{Agree}_{D_4}$ (log, ↓ better)')
    ax.set_title('C. Pooled Defect Tracks Disagreement Best')
    ax.grid(True, linestyle='--')
    ax.legend(loc='lower right', fontsize=7.8, markerscale=1.4)

    save_fig(fig, 'fig7_discrete_to_continuous_transfer')


# ==============================================================================
# FIGURE 8: Tier 1 Multi-Regime Generality & MaxViT Channel De-Concentration
# ==============================================================================
def make_fig8():
    fig, axes = plt.subplots(1, 2, figsize=(14.4, 4.4), gridspec_kw={'width_ratios': [1.32, 1.0]})
    fig.subplots_adjust(wspace=0.24)

    # --- Panel A: Tier 1 Flip Defect Reduction (Aug vs Channel AE) across 5 regimes x 3 archs
    ax = axes[0]
    regimes = [
        ('C10\n(60e)',      t1_norm),
        ('C10 +\nBCrop',    df[df['folder'] == 'results_e60_bcrop']),
        ('C100\n(no crop)', df[df['folder'] == 'results_e60_c100']),
        ('C100 +\nBCrop',   df[df['folder'] == 'results_e60_c100_bcrop']),
        ('C10 Low\n($5k$)', df[df['folder'] == 'results_d5k']),
    ]
    archs = ['cnn', 'vit', 'hybrid']
    arch_cols = {'cnn': C['sky'], 'vit': C['amber'], 'hybrid': C['emerald']}

    x = np.arange(len(regimes)) * 1.14
    w = 0.29
    for k, a in enumerate(archs):
        ratios = []
        acc_deltas = []
        for rname, rdf in regimes:
            s_aug = rdf[(rdf['arch'] == a) & (rdf['sym'] == 'flip') & (rdf['arm'] == 'aug')]
            s_ae  = rdf[(rdf['arch'] == a) & (rdf['sym'] == 'flip') & (rdf['arm'] == 'augequi') & (rdf['loss'] == 'channel')]
            d_aug = mstd(s_aug, 'Dpc_flip')[0]
            d_ae  = mstd(s_ae, 'Dpc_flip')[0]
            ratios.append(d_aug / max(d_ae, 1e-6))
            acc_deltas.append((mstd(s_ae, 'acc')[0] - mstd(s_aug, 'acc')[0]) * 100)

        bars = ax.bar(x + (k - 1)*w, ratios, width=w*0.84, color=arch_cols[a], edgecolor='#FFF',
                      label={'cnn': 'CNN', 'vit': 'ViT', 'hybrid': 'Hybrid'}[a], zorder=3)
        for i, (rat, da) in enumerate(zip(ratios, acc_deltas)):
            ax.text(x[i] + (k - 1)*w, rat * 1.13, f'{rat:.0f}×\n{da:+.1f}',
                    ha='center', va='bottom', fontsize=6.4, fontweight='bold', color='#1E293B')

    ax.set_yscale('log')
    ax.set_ylim(2, 650)
    ax.set_xticks(x)
    ax.set_xticklabels([r[0] for r in regimes], fontsize=8.5, fontweight='bold')
    ax.set_ylabel(r'Defect Reduction $D_{\mathrm{pc}}(\mathrm{Aug}) / D_{\mathrm{pc}}(\mathrm{Ch\text{-}AE})$ (log, ↑ higher is better)')
    ax.set_title('A. Tier-1 Defect Reduction Over Aug Across Regimes\n(labels: reduction factor & $\\Delta$acc in pp)')
    ax.grid(True, axis='y', linestyle='--')
    ax.legend(loc='upper left', fontsize=8.0, ncol=3)

    # --- Panel B: Pretrained Channel De-Concentration (MaxViT-T eff_channels across Tier 2)
    ax = axes[1]
    ds_list = ['eurosat', 'pcam', 'cifar100', 'pets']
    ds_names = ['EuroSAT', 'PCam', 'CIFAR-100', 'Pets']
    x = np.arange(len(ds_list))
    w = 0.19
    s_t2_f1 = t2[t2['frac'] == 1.0]
    for k, arm in enumerate(['none', 'aug', 'equi', 'augequi']):
        vals, errs_lo, errs_hi = [], [], []
        for ds in ds_list:
            sub = s_t2_f1[(s_t2_f1['dataset'] == ds) & (s_t2_f1['backbone'] == 'maxvit_t') & (s_t2_f1['arm'] == arm)]
            m, s = mstd(sub, 'eff_channels')
            vals.append(m)
            errs_lo.append(min(s, m))
            errs_hi.append(min(s, 1.0 - m))
        ax.bar(x + (k - 1.5)*w, vals, width=w*0.9, yerr=[errs_lo, errs_hi], color=ARM_COLORS[arm],
               capsize=2.5, edgecolor='#FFF', label=ARM_LABELS[arm], zorder=3)

    gains = []
    for i, ds in enumerate(ds_list):
        v0 = mstd(s_t2_f1[(s_t2_f1['dataset']==ds)&(s_t2_f1['backbone']=='maxvit_t')&(s_t2_f1['arm']=='none')], 'eff_channels')[0]
        v1, s1 = mstd(s_t2_f1[(s_t2_f1['dataset']==ds)&(s_t2_f1['backbone']=='maxvit_t')&(s_t2_f1['arm']=='augequi')], 'eff_channels')
        g = v1 / v0
        gains.append(g)
        top_y = min(v1 + s1, 1.0)
        ax.text(x[i] + 1.5*w, top_y + 0.025, f'{g:.0f}×', ha='center', va='bottom',
                fontsize=7.9, fontweight='bold', color=C['indigo'])

    ax.set_xticks(x)
    ax.set_xticklabels(ds_names, fontsize=8.5, fontweight='bold')
    ax.set_ylim(0, 1.15)
    ax.set_ylabel(r'Effective Channel Participation $\mathrm{EffCh}$ (↑ healthier)')
    ax.set_title(f'B. Channel-Norm De-Concentrates Pretrained MaxViT-T\n($f=1.0$; up to ${max(gains):.0f}\\times$ higher channel utilization)')
    ax.grid(True, axis='y', linestyle='--')
    ax.legend(loc='upper left', fontsize=7.6, ncol=2)

    save_fig(fig, 'fig8_tier1_generality_and_channel_health')


# ==============================================================================
# FIGURE 9: Causal Controls — Buffering Ablation, True-Symmetry Control, λ Sweep
# ==============================================================================
def make_fig9():
    # 8.6 in wide -> 6.0/8.6 = 0.698x in JMLR, so >=10.0 pt here prints at >=7.0 pt!
    fig = plt.figure(figsize=(8.6, 7.1))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.12, 1.0], hspace=0.40, wspace=0.25)

    # --- Panel A: Causal Attachment Test (t2_phi_both vs t2_le3_ours vs fused lam=1)
    ax = fig.add_subplot(gs[0, 0])
    pb = df[df['folder'] == 't2_phi_both']
    l3 = df[df['folder'] == 't2_le3_ours']
    st_all = st[st['folder'].isin(['t2_pets', 't2_cifar100', 't2_le3_ours', 't2_phi_both'])].copy()
    st_all['per_channel'] = pd.to_numeric(st_all['per_channel'], errors='coerce')

    def get_cnn_br(sub_df):
        flds = sub_df['folder'].unique().tolist()
        runs = sub_df['run'].tolist()
        ss = st_all[(st_all['folder'].isin(flds)) & (st_all['run'].isin(runs)) & (st_all['stage'] == 'cnn_branch')]
        return ss.groupby('run')['per_channel'].mean().mean()

    groups = [
        ('Pets\nEqui',     'pets',     'equi'),
        ('Pets\nAE',       'pets',     'augequi'),
        ('C100\nEqui',     'cifar100', 'equi'),
        ('C100\nAE',       'cifar100', 'augequi'),
    ]
    x = np.array([0.0, 1.18, 2.60, 3.78])
    w = 0.29
    cfgs = [
        (r'Fused ($\lambda_e=1$)',          C['emerald'], lambda ds, arm: t2[(t2['dataset']==ds)&(t2['frac']==0.01)&(t2['backbone']=='ours')&(t2['arm']==arm)]),
        (r'Fused ($\lambda_e=3$, matched)', C['sky'],     lambda ds, arm: l3[(l3['dataset']==ds)&(l3['arm']==arm)]),
        (r'Both ($1\!+\!1\!+\!1$)',       C['coral'],   lambda ds, arm: pb[(pb['dataset']==ds)&(pb['arm']==arm)]),
    ]
    txt_cols = ['#065F46', '#0369A1', '#991B1B']
    for k, (lab, col, fn) in enumerate(cfgs):
        means, stds, cnn_d = [], [], []
        for _, ds, arm in groups:
            sub = fn(ds, arm)
            m, s = mstd(sub, 'acc')
            means.append(m * 100); stds.append(s * 100)
            cnn_d.append(get_cnn_br(sub))
        xpos = x + (k - 1) * w
        ax.bar(xpos, means, width=w*0.86, yerr=stds, color=col, capsize=2.2,
               edgecolor='#FFFFFF', lw=0.6, label=lab, zorder=3)
        for i in range(len(groups)):
            lbl_txt = f'{cnn_d[i]:.2f}'.lstrip('0')
            y_base = means[i] + stds[i] + 1.4
            if k == 0 and i in (2, 3):
                y_base += 2.2
            ax.text(xpos[i], y_base, lbl_txt,
                    ha='center', va='bottom', fontsize=8.8, fontweight='bold', color=txt_cols[k])

    pets_none = mstd(t2[(t2['dataset']=='pets')&(t2['frac']==0.01)&(t2['backbone']=='ours')&(t2['arm']=='none')], 'acc')[0]*100
    c100_none = mstd(t2[(t2['dataset']=='cifar100')&(t2['frac']==0.01)&(t2['backbone']=='ours')&(t2['arm']=='none')], 'acc')[0]*100
    ax.plot([-0.46, 1.64], [pets_none, pets_none], color=C['slate'], ls='--', lw=1.4, zorder=4)
    ax.plot([2.14, 4.24], [c100_none, c100_none], color=C['slate'], ls='--', lw=1.4, zorder=4)
    ax.text(0.59, pets_none + 1.6, f'None ({pets_none:.1f}%)', ha='center', va='bottom', fontsize=9.5, fontweight='bold', color=C['slate'])
    ax.text(3.19, c100_none + 1.6, f'None ({c100_none:.1f}%)', ha='center', va='bottom', fontsize=9.5, fontweight='bold', color=C['slate'])
    ax.axvline(1.89, color='#CBD5E1', ls=':', lw=1.1)

    ax.set_xticks(x)
    ax.set_xticklabels([g[0] for g in groups], fontsize=9.8, fontweight='bold')
    ax.tick_params(axis='y', labelsize=9.8)
    ax.set_xlim(-0.56, 4.34)
    ax.set_ylim(0, 93)
    ax.set_ylabel('Parallel Hybrid Acc (%, ↑)', fontsize=10.2)
    ax.set_title('A. Attachment Test (Numbers: CNN $D_{\\mathrm{pc}}$)', fontsize=10.8, fontweight='bold')
    ax.grid(True, axis='y', linestyle='--')
    ax.legend(loc='upper center', fontsize=8.8, ncol=2, columnspacing=0.6, handlelength=1.3,
              borderpad=0.25, labelspacing=0.22)

    # --- Panel B: True Symmetry (hflip) vs Misspecified Symmetry (D4) Control (t2_flip, f=0.01)
    ax = fig.add_subplot(gs[0, 1])
    t2f = df[df['folder'] == 't2_flip']
    bbs_f = ['ours', 'coatnet0', 'vit_s16']
    bb_short = {'ours': 'Par.\nHyb.', 'coatnet0': 'CoAt-\nNet', 'vit_s16': 'ViT-S'}
    x_pos = np.array([0.0, 1.0, 2.0, 3.3, 4.3, 5.3])
    w = 0.27

    series_b = [
        ('None',              C['slate'],   lambda ds, bb: t2[(t2['dataset']==ds)&(t2['frac']==0.01)&(t2['backbone']==bb)&(t2['arm']=='none')]),
        ('True: hflip AE',    C['emerald'], lambda ds, bb: t2f[(t2f['dataset']==ds)&(t2f['backbone']==bb)&(t2f['arm']=='augequi')]),
        ('False: $D_4$ AE',   C['coral'],   lambda ds, bb: t2[(t2['dataset']==ds)&(t2['frac']==0.01)&(t2['backbone']==bb)&(t2['arm']=='augequi')]),
    ]
    fl_b = []
    for k, (lab, col, fn) in enumerate(series_b):
        means, stds = [], []
        for ds in ['pets', 'cifar100']:
            for bb in bbs_f:
                m, s = mstd(fn(ds, bb), 'acc')
                means.append(m * 100); stds.append(s * 100)
        if k == 1:
            fl_b = means
        ax.bar(x_pos + (k - 1)*w, means, width=w*0.88, yerr=stds, color=col, capsize=2.2,
               edgecolor='#FFFFFF', lw=0.6, label=lab, zorder=3)

    ax.axvline(2.65, color='#94A3B8', ls='--', lw=1.1)
    ax.text(1.0, 74.0, 'Pets ($n=37$)', ha='center', fontsize=9.8, fontweight='bold', color=C['navy'])
    ax.text(4.3, 74.0, 'C100 ($n=500$)', ha='center', fontsize=9.8, fontweight='bold', color=C['navy'])

    ax.text(x_pos[0], fl_b[0] + 4.2, '+0.1', ha='center', fontsize=9.6, fontweight='bold', color='#065F46')
    ax.text(x_pos[3] + 0.05, fl_b[3] + 2.6, '+1.6', ha='center', fontsize=9.6, fontweight='bold', color='#065F46')
    ax.annotate('Drops even\non true flip!',
                xy=(x_pos[1], fl_b[1] + 2.5), xytext=(x_pos[1] + 0.65, 53.0),
                ha='center', fontsize=9.4, fontweight='bold', color='#991B1B',
                arrowprops=dict(arrowstyle='->', color=C['coral'], lw=1.1),
                bbox=dict(boxstyle='round,pad=0.18', fc='#FEF2F2', ec='#FCA5A5', lw=0.8))

    ax.set_xticks(x_pos)
    ax.set_xticklabels([bb_short[b] for b in bbs_f] * 2, fontsize=9.4, fontweight='bold')
    ax.tick_params(axis='y', labelsize=9.8)
    ax.set_ylim(0, 96.0)
    ax.set_ylabel('Test Accuracy (%, ↑)', fontsize=10.2)
    ax.set_title('B. True (hflip) vs. False ($D_4$) ($f=0.01$)', fontsize=10.8, fontweight='bold')
    ax.grid(True, axis='y', linestyle='--')
    ax.legend(loc='upper center', fontsize=8.8, ncol=3, columnspacing=0.55, handlelength=1.2,
              handletextpad=0.35, borderpad=0.25)

    # --- Panel C1 & C2: Lambda Sensitivity Sweep (f=0.01, equi arm) side-by-side!
    ax_c1 = fig.add_subplot(gs[1, 0])
    ax_c2 = fig.add_subplot(gs[1, 1])

    lams = [0.0, 0.1, 0.3, 1.0, 3.0]
    x_l = np.arange(len(lams))
    l_labels = ['0', '0.1', '0.3', '1.0', '3.0*']

    def get_lam_df(ds, bb, lam):
        if lam == 0.0:
            return t2[(t2['dataset']==ds)&(t2['frac']==0.01)&(t2['backbone']==bb)&(t2['arm']=='none')]
        if lam == 0.1:
            return df[(df['folder']=='t2_le0.1')&(df['dataset']==ds)&(df['backbone']==bb)]
        if lam == 0.3:
            return df[(df['folder']=='t2_le0.3')&(df['dataset']==ds)&(df['backbone']==bb)]
        if lam == 1.0:
            return t2[(t2['dataset']==ds)&(t2['frac']==0.01)&(t2['backbone']==bb)&(t2['arm']=='equi')]
        return df[(df['folder']=='t2_le3_ours')&(df['dataset']==ds)&(df['backbone']==bb)&(df['arm']=='equi')]

    # C1: True D4 PCam (f=0.01)
    ax_c1.axhline(0, color=C['slate'], ls=':', lw=1.1)
    for bb in ['ours', 'coatnet0', 'vit_s16']:
        base = mstd(get_lam_df('pcam', bb, 0.0), 'acc')[0] * 100
        xs_v, ys_v, es_v = [], [], []
        for idx, lam in enumerate(lams[:4]):
            sub = get_lam_df('pcam', bb, lam)
            if len(sub) == 0: continue
            m, s = mstd(sub, 'acc')
            xs_v.append(idx); ys_v.append(m*100 - base); es_v.append(s*100)
        ax_c1.errorbar(xs_v, ys_v, yerr=es_v, marker='o' if bb=='ours' else 's',
                       ms=6.0, lw=2.3 if bb=='ours' else 1.8, color=BB_COLORS[bb],
                       capsize=2.4, label=BB_LABELS[bb])
    ax_c1.set_xticks(x_l[:4])
    ax_c1.set_xticklabels(l_labels[:4], fontsize=10.0, fontweight='bold')
    ax_c1.tick_params(axis='y', labelsize=9.8)
    ax_c1.set_xlim(-0.25, 3.25)
    ax_c1.set_ylim(-1.6, 4.4)
    ax_c1.set_xlabel(r'Equivariance Weight $\lambda_e$ (Equi)', fontsize=10.2)
    ax_c1.set_ylabel(r'$\Delta$Acc vs. None (pp, ↑)', fontsize=10.2)
    ax_c1.set_title(r'C1. $\lambda_e$ Sweep: True $D_4$ (PCam)', fontsize=10.8, fontweight='bold')
    ax_c1.grid(True, linestyle='--')
    ax_c1.legend(loc='upper right', fontsize=9.4, borderpad=0.25, labelspacing=0.22)

    # C2: Misspecified D4 Pets (solid) & CIFAR-100 (dashed)
    ax_c2.axhline(0, color=C['slate'], ls=':', lw=1.1)
    for ds, ls, mk_scale in [('pets', '-', 1.0), ('cifar100', '--', 0.88)]:
        for bb in ['ours', 'coatnet0', 'vit_s16']:
            base = mstd(get_lam_df(ds, bb, 0.0), 'acc')[0] * 100
            xs_v, ys_v = [], []
            for idx, lam in enumerate(lams):
                sub = get_lam_df(ds, bb, lam)
                if len(sub) == 0: continue
                xs_v.append(idx); ys_v.append(mstd(sub, 'acc')[0]*100 - base)
            ax_c2.plot(xs_v, ys_v, marker='o' if bb=='ours' else 's',
                       ms=5.8*mk_scale, lw=2.4 if (bb=='ours' and ds=='pets') else (1.9 if bb=='ours' else 1.6),
                       ls=ls, color=BB_COLORS[bb], alpha=0.95 if ds=='pets' else 0.74)

    ax_c2.annotate('Hybrid recovers at $\\lambda_e=0.1$\n(−6.2 pp Pets, −4.8 C100)',
                   xy=(1, -6.18), xytext=(1.15, 2.5),
                   fontsize=9.2, fontweight='bold', color='#065F46',
                   arrowprops=dict(arrowstyle='->', color=C['emerald'], lw=1.1),
                   bbox=dict(boxstyle='round,pad=0.18', fc='#ECFDF5', ec=C['emerald'], lw=0.8))
    ax_c2.text(4.10, -40.5, 'Solid=Pets, Dash=C100 (*Hybrid only)', ha='right', va='bottom',
               fontsize=9.2, color='#475569')

    ax_c2.set_xticks(x_l)
    ax_c2.set_xticklabels(l_labels, fontsize=10.0, fontweight='bold')
    ax_c2.tick_params(axis='y', labelsize=9.8)
    ax_c2.set_xlim(-0.22, 4.22)
    ax_c2.set_ylim(-42, 10.5)
    ax_c2.set_xlabel(r'Equivariance Weight $\lambda_e$ (Equi)', fontsize=10.2)
    ax_c2.set_ylabel(r'$\Delta$Acc vs. None (pp, ↑)', fontsize=10.2)
    ax_c2.set_title(r'C2. $\lambda_e$ Sweep: False $D_4$ (Pets, C100)', fontsize=10.8, fontweight='bold')
    ax_c2.grid(True, linestyle='--')

    save_fig(fig, 'fig9_causal_controls')


if __name__ == '__main__':
    # Clean up obsolete fig9_training_dynamics_and_overfitting files if present
    for d in (OUT_DIR, LATEX_FIG_DIR):
        for ext in ('pdf', 'png'):
            old_p = d / f'fig9_training_dynamics_and_overfitting.{ext}'
            if old_p.exists():
                old_p.unlink()
                print(f"Removed obsolete {old_p}")
    make_fig1()
    make_fig2()
    make_fig3()
    make_fig4()
    make_fig5()
    make_fig6()
    make_fig7()
    make_fig8()
    make_fig9()
    print("\nALL 9 FIGURES GENERATED SUCCESSFULLY!")
