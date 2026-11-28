"""
experiment.py -- small prototype: does a soft equivariance loss work, where,
and does it transfer to transformations it was never trained on?

Grid:  {cnn, vit, hybrid}  x  {flip, shift}  x  {none, equi, aug}
       (none = plain CE, equi = CE + equivariance loss, aug = augmentation only;
        also available through --arms: augequi = augmentation + equivariance loss,
        inv = prediction-consistency loss only, both = equi + inv)

    # sanity gates only (seconds, no data needed)
    python experiment.py --sanity-only

    # hard baselines (no-reg arm only): mirror-symmetric weights, no position embeddings, and
    # the standard one, a flip group-equivariant CNN (G-CNN, CNN only)
    python experiment.py --hard flip --arms none --epochs 60 --seed 0 1 2 --out results_e60_hardflip
    python experiment.py --archs cnn --hard gflip --arms none --epochs 60 --seed 0 1 2 --out results_e60_gcnn

    # smoke test
    python experiment.py --epochs 2 --archs cnn,vit --syms shift --arms none,equi

    # default prototype grid: 15 runs x 15 epochs
    python experiment.py

    # several seeds into one folder; resubmitting with --resume continues a stopped job
    python experiment.py --epochs 60 --seed 0 1 2 --resume --out results_e60

    # hard-shift anchor for the ViT / hybrid: no positional embedding
    python experiment.py --no-pe --out results_nope

    # hybrid with a residual around the cross-attention bridge
    python experiment.py --archs hybrid --bridge-residual --out results_res

    # hybrid with the loss attached at the branch outputs instead of the fused map
    python experiment.py --archs hybrid --arms equi,augequi --phi branches --out results_phi_branches

    # reviewer baselines: the usual crop(+flip) recipe in every arm; SER's contrastive loss
    python experiment.py --base-aug crop --arms none,aug,equi,augequi --equi-norm channel
    python experiment.py --arms equi,augequi --equi-norm ser --le 0.5

    # CIFAR-100
    python experiment.py --dataset cifar100 --arms none,aug,equi,augequi --equi-norm channel

Outputs: <out>/<run_id>.json and .pt per run, <out>/summary.csv and <out>/stages.csv
(per-layer defects; both rewritten after every run, so a crash keeps the finished
rows), tables on stdout.

Conventions (see equivariant.md):
  * No BatchNorm, circular padding everywhere, no augmentation unless arm == aug.
  * Downsampling convs are 4x4 stride 2, so flip / rot90 map the sampling grid
    onto itself (3x3 stride 2 does not).
  * Equi arms: one forward on cat([x, g.x]); CE on the clean half only.
  * Every run is evaluated on flip, shift4 (trainable) and vflip, rot90, shift8
    (never trained, never augmented), and with the Lie-derivative metric of Gruver et al.
    for continuous translation and rotation (lee_trans, lee_rot; never trained either).
  * All of that is on the test set. The training side is scored too, on clean training
    images: train_acc (all of them), gap = train_acc - acc (overfitting shows here), and
    agreement / per-channel defect on 2,000 of them (train_agree_*, train_Dpc_*). --rescore
    adds these to runs saved before they existed, from their checkpoints.

Where this deviates from equivariant.md, and why:
  * Defect is split into a PATTERN part (mean-removed map, / 2 * spatial variance)
    and a POOLED part (spatial mean, / 2 * its variance over samples). The spec's
    single number divides the whole error by the spatial variance, which explodes
    whenever a map is close to spatially constant (the hybrid's fused map is).
  * L_equi is divided by the student's own variance, not a stop-grad one, and
    lambda is ramped in. The spec's stop-grad normaliser collapsed Phi to a
    constant on the toy data (--detach-norm --ramp 0 reproduces that).
  * A run whose spatial variance falls below 10% of its no-reg counterpart is
    still flagged COLLAPSED, as in the spec.
"""

import argparse, copy, csv, json, math, random, time
from collections import OrderedDict, defaultdict
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

IMG = 32  # CIFAR side length


# ------------------------------------------------------------------ group actions
def act(g, t):
    """Apply group element g to a square map t of shape (B, C, H, H).

    Works for images (H=32) and feature grids of any size, so the same call is
    both the image action and the feature action rho_g. Shifts are given in
    pixels and must land on whole cells of the grid they are applied to."""
    kind = g[0]
    if kind == 'flip':
        return t.flip(-1)
    if kind == 'vflip':
        return t.flip(-2)
    if kind == 'rot90':
        return t.rot90(1, (-2, -1))
    if kind == 'shift':
        H, dy, dx = t.shape[-1], g[1], g[2]
        assert (dy * H) % IMG == 0 and (dx * H) % IMG == 0, \
            f"shift {(dy, dx)} px is not cell-aligned on a {H}x{H} grid"
        return t.roll((dy * H // IMG, dx * H // IMG), (-2, -1))
    raise ValueError(g)


# What every run is evaluated on. flip / shift4 can be trained; the rest never are.
EVAL = OrderedDict(
    flip=('flip',), shift4=('shift', 0, 4),            # trainable symmetries
    vflip=('vflip',), rot90=('rot90',),                # held out
    shift8=('shift', 0, 8),                            # held out: composition of two trained shifts
)
ONE_CELL_SHIFTS = [(dy, dx) for dy in (-4, 0, 4) for dx in (-4, 0, 4) if (dy, dx) != (0, 0)]


def sample_g(sym):
    """Group element for the pair loss."""
    if sym == 'flip':
        return ('flip',)
    return ('shift', *random.choice(ONE_CELL_SHIFTS))


def zero_shift(x, dy, dx):
    """Shift an image by (dy, dx) pixels, filling the uncovered border with 0 (the dataset's
    mean colour after normalisation) instead of wrapping it round: no seam in the image."""
    out = x.roll((dy, dx), (-2, -1))
    if dy > 0:
        out[..., :dy, :] = 0
    elif dy < 0:
        out[..., dy:, :] = 0
    if dx > 0:
        out[..., :, :dx] = 0
    elif dx < 0:
        out[..., :, dx:] = 0
    return out


def base_augment(x, kind):
    """The usual CIFAR recipe, applied to every arm before anything else (reviewer baseline):
    'crop' = random 32x32 crop of the image zero-padded by 4 px (0 = dataset mean after
    normalisation); 'standard' = that plus a random horizontal flip. Symmetry pairs are built
    from the cropped image, so the pair loss stays exact."""
    if kind == 'none':
        return x
    B, C, H, W = x.shape
    d = x.device
    xp = F.pad(x, (4, 4, 4, 4))
    oy, ox = torch.randint(0, 9, (B,), device=d), torch.randint(0, 9, (B,), device=d)
    ar = torch.arange(H, device=d)
    out = xp[torch.arange(B, device=d)[:, None, None, None], torch.arange(C, device=d)[None, :, None, None],
             (oy[:, None] + ar)[:, None, :, None], (ox[:, None] + ar)[:, None, None, :]]
    if kind == 'standard':
        m = torch.rand(B, device=d) < 0.5
        out = torch.where(m[:, None, None, None], out.flip(-1), out)
    return out


def augment(x, sym, fill='wrap'):
    """Augmentation: a random group element applied to the input. fill='zero' makes the
    shifts zero-filled instead of wrapped (the image then has no seam)."""
    if sym == 'flip':
        m = torch.rand(x.size(0), device=x.device) < 0.5
        return torch.where(m[:, None, None, None], x.flip(-1), x)
    dy, dx = random.choice(ONE_CELL_SHIFTS + [(0, 0)])
    return zero_shift(x, dy, dx) if fill == 'zero' else act(('shift', dy, dx), x)


# ------------------------------------------------------------------------- models
# Every model returns (logits, stages). `stages` is an ordered dict of square
# feature maps; the LAST entry is Phi, the map the equivariance loss attaches to.
def gn(c):
    return nn.GroupNorm(8, c)  # per-sample statistics: commutes with flip and roll


def conv(i, o, k, s=1):
    return nn.Conv2d(i, o, k, s, padding=1, padding_mode='circular')


class SmallCNN(nn.Module):
    """32 -> 32 -> 16 -> 8 -> 8. Exactly shift-equivariant for 4 px shifts."""

    def __init__(self, width=64, num_classes=10):
        super().__init__()
        w = width
        self.layers = nn.ModuleList([
            nn.Sequential(conv(3, w, 3),         gn(w),     nn.ReLU()),
            nn.Sequential(conv(w, w, 4, 2),      gn(w),     nn.ReLU()),
            nn.Sequential(conv(w, 2 * w, 4, 2),  gn(2 * w), nn.ReLU()),
            nn.Sequential(conv(2 * w, 2 * w, 3), gn(2 * w), nn.ReLU()),
        ])
        self.out_dim = 2 * w
        self.head = nn.Linear(self.out_dim, num_classes)

    def stages(self, x):
        out = OrderedDict()
        for i, layer in enumerate(self.layers):
            x = layer(x)
            out[f'conv{i + 1}'] = x
        return out

    def forward(self, x):
        st = self.stages(x)
        return self.head(next(reversed(st.values())).mean((-2, -1))), st


class Block(nn.Module):
    def __init__(self, dim, heads, mlp_ratio=2):
        super().__init__()
        self.n1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.n2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(nn.Linear(dim, mlp_ratio * dim), nn.GELU(),
                                 nn.Linear(mlp_ratio * dim, dim))

    def forward(self, t):
        h = self.n1(t)
        t = t + self.attn(h, h, h, need_weights=False)[0]
        return t + self.mlp(self.n2(t))


class TinyViT(nn.Module):
    """Patch 4 -> 8x8 tokens. No CLS token: the head reads the mean token, so
    feature equivariance implies logit invariance, same as in the CNN.
    use_pe=False removes the only thing that breaks patch-aligned shift equivariance."""

    def __init__(self, dim=96, depth=4, heads=4, patch=4, use_pe=True, num_classes=10):
        super().__init__()
        self.grid = IMG // patch
        self.embed = nn.Conv2d(3, dim, patch, patch)
        self.pe = nn.Parameter(torch.randn(1, self.grid ** 2, dim) * 0.02) if use_pe else None
        self.blocks = nn.ModuleList([Block(dim, heads) for _ in range(depth)])
        self.norm = nn.LayerNorm(dim)
        self.out_dim = dim
        self.head = nn.Linear(dim, num_classes)

    def _grid(self, t):
        return t.transpose(1, 2).reshape(t.size(0), -1, self.grid, self.grid)

    def stages(self, x):
        t = self.embed(x).flatten(2).transpose(1, 2)
        if self.pe is not None:
            t = t + self.pe
        out = OrderedDict()
        for i, blk in enumerate(self.blocks):
            t = blk(t)
            last = i == len(self.blocks) - 1
            out[f'block{i + 1}'] = self._grid(self.norm(t) if last else t)
        return out

    def forward(self, x):
        st = self.stages(x)
        return self.head(next(reversed(st.values())).mean((-2, -1))), st


class Hybrid(nn.Module):
    """CNN branch -> emb1, ViT branch -> emb2, two cross-attentions
    (Q=emb1,K/V=emb2 and Q=emb2,K/V=emb1), concat, small conv head.
    Branches are narrowed so the total parameter count is close to the others."""

    def __init__(self, cnn_width=40, vit_dim=64, vit_depth=3, attn_dim=48, fuse_dim=64,
                 heads=4, use_pe=True, residual=False, num_classes=10):
        super().__init__()
        self.residual = residual
        self.cnn = SmallCNN(cnn_width)  # branch heads are replaced below, so num_classes only reaches self.head
        self.vit = TinyViT(vit_dim, vit_depth, heads, use_pe=use_pe)
        self.cnn.head = nn.Identity()
        self.vit.head = nn.Identity()
        self.proj_c = nn.Conv2d(self.cnn.out_dim, attn_dim, 1)
        self.proj_v = nn.Conv2d(self.vit.out_dim, attn_dim, 1)
        self.c2v = nn.MultiheadAttention(attn_dim, heads, batch_first=True)  # Q=CNN, K/V=ViT
        self.v2c = nn.MultiheadAttention(attn_dim, heads, batch_first=True)  # Q=ViT, K/V=CNN
        self.fuse = nn.Sequential(
            conv(2 * attn_dim, fuse_dim, 3), gn(fuse_dim), nn.ReLU(),
            conv(fuse_dim, fuse_dim, 3),     gn(fuse_dim), nn.ReLU(),
        )
        self.head = nn.Linear(fuse_dim, num_classes)

    def stages(self, x):
        c = next(reversed(self.cnn.stages(x).values()))
        v = next(reversed(self.vit.stages(x).values()))
        out = OrderedDict(cnn_branch=c, vit_branch=v)
        B, _, H, W = c.shape
        ct = self.proj_c(c).flatten(2).transpose(1, 2)
        vt = self.proj_v(v).flatten(2).transpose(1, 2)
        grid = lambda t: t.transpose(1, 2).reshape(B, -1, H, W)
        a_c = self.c2v(ct, vt, vt, need_weights=False)[0]
        a_v = self.v2c(vt, ct, ct, need_weights=False)[0]
        if self.residual:  # keep each branch's own tokens next to what it attended to
            a_c, a_v = ct + a_c, vt + a_v
        out['c2v'], out['v2c'] = grid(a_c), grid(a_v)
        out['fused'] = self.fuse(torch.cat([out['c2v'], out['v2c']], 1))
        return out

    def forward(self, x):
        st = self.stages(x)
        return self.head(st['fused'].mean((-2, -1))), st


class MirrorKernel(nn.Module):
    """Parametrization: a convolution kernel equal to its own left-right mirror image."""
    def forward(self, w):
        return (w + w.flip(-1)) / 2


class MirrorGrid(nn.Module):
    """Parametrization: position embeddings equal at mirror-image positions of the grid."""
    def __init__(self, grid):
        super().__init__()
        self.grid = grid

    def forward(self, pe):                          # (1, grid*grid, D), tokens in row-major order
        g = pe.reshape(pe.size(0), self.grid, self.grid, pe.size(-1))
        return ((g + g.flip(2)) / 2).reshape(pe.shape)


def make_flip_equivariant(model):
    """Exact flip equivariance by construction: every kernel mirror-symmetric, every position
    embedding mirror-symmetric. Attention, LayerNorm, GroupNorm, MLPs and pooling are already
    compatible, so the whole network (all three models) becomes exactly flip-equivariant."""
    from torch.nn.utils import parametrize
    for mod in list(model.modules()):
        if isinstance(mod, nn.Conv2d):
            parametrize.register_parametrization(mod, 'weight', MirrorKernel())
        if isinstance(mod, TinyViT) and mod.pe is not None:
            parametrize.register_parametrization(mod, 'pe', MirrorGrid(mod.grid))
    return model


# ------------------------------------------------- group-equivariant CNN (--hard gflip)
# The standard hard baseline (Cohen & Welling, ICML 2016) for the group {identity, mirror}:
# every hidden map is a regular-representation map of shape (B, 2c, H, W), laid out as
# [identity half (c channels), mirror half (c channels)]. Mirroring the input mirrors every
# map AND swaps its two halves. Unlike --hard flip (every filter mirror-symmetric), filters
# are free: a left-facing edge detector sits in one half and its mirror image in the other.
def _circular(x):
    return F.pad(x, (1, 1, 1, 1), mode='circular')    # what conv() does: padding=1, circular


def _halves(x):
    c = x.size(1) // 2
    return x[:, :c], x[:, c:]


class FlipLiftConv(nn.Module):
    """First layer: plain input -> regular map. One filter bank, applied as is (identity half)
    and mirrored (mirror half)."""

    def __init__(self, i, o, k, s=1):
        super().__init__()
        ref = nn.Conv2d(i, o, k)                        # PyTorch's default init for this fan-in
        self.weight = nn.Parameter(ref.weight.data.clone())
        self.bias = nn.Parameter(ref.bias.data.clone())
        self.stride = s

    def forward(self, x):
        w = torch.cat([self.weight, self.weight.flip(-1)], 0)
        return F.conv2d(_circular(x), w, torch.cat([self.bias, self.bias]), self.stride)


class FlipGroupConv(nn.Module):
    """Regular map -> regular map. weight[:, :i] reads the identity half, weight[:, i:] the
    mirror half; the mirror half of the output uses the same filters mirrored, with the two
    input halves exchanged. That tying is what makes the layer equivariant."""

    def __init__(self, i, o, k, s=1):
        super().__init__()
        ref = nn.Conv2d(2 * i, o, k)                    # default init, fan-in of both input halves
        self.weight = nn.Parameter(ref.weight.data.clone())   # (o, 2i, k, k)
        self.bias = nn.Parameter(ref.bias.data.clone())
        self.stride, self.i = s, i

    def forward(self, x):
        a, m = self.weight[:, :self.i], self.weight[:, self.i:]
        w = torch.cat([torch.cat([a, m], 1), torch.cat([m.flip(-1), a.flip(-1)], 1)], 0)
        return F.conv2d(_circular(x), w, torch.cat([self.bias, self.bias]), self.stride)


class FlipGroupNorm(nn.Module):
    """GroupNorm for regular maps: statistics per group of fields, pooled over both halves and
    all positions; one scale and shift per field, shared by its two halves (so it commutes
    with mirror-and-swap the way gn() commutes with a mirror)."""

    def __init__(self, c, groups, eps=1e-5):
        super().__init__()
        assert c % groups == 0, f"{c} fields do not split into {groups} groups"
        self.c, self.groups, self.eps = c, groups, eps
        self.weight, self.bias = nn.Parameter(torch.ones(c)), nn.Parameter(torch.zeros(c))

    def forward(self, x):
        B, _, H, W = x.shape
        z = x.reshape(B, 2, self.groups, self.c // self.groups, H, W)
        mu = z.mean((1, 3, 4, 5), keepdim=True)
        var = z.var((1, 3, 4, 5), unbiased=False, keepdim=True)
        z = ((z - mu) / torch.sqrt(var + self.eps)).reshape(B, 2, self.c, H, W)
        z = z * self.weight.view(1, 1, -1, 1, 1) + self.bias.view(1, 1, -1, 1, 1)
        return z.reshape(B, 2 * self.c, H, W)


class FlipGCNN(nn.Module):
    """SmallCNN's layout (32 -> 32 -> 16 -> 8 -> 8, same kernels, strides and circular padding)
    as a flip G-CNN with f, f, 2f, 2f fields. f = 45 keeps the parameter count within 1.5% of
    SmallCNN's (the usual 1/sqrt|G| width rule: 343k vs 348k); 9 norm groups because 45 has no
    factor 8.

    Stages are the orientation-pooled maps (max over each field's two halves). They transform
    with the ordinary action (mirror only), so every metric applies unchanged, and they are
    exactly flip- and 4 px shift-equivariant; the head reads the pooled last map (Phi), so
    the logits are exactly flip-invariant. The unpooled maps are checked in the sanity gates."""

    def __init__(self, fields=45, groups=9, num_classes=10):
        super().__init__()
        f = fields
        self.layers = nn.ModuleList([
            nn.Sequential(FlipLiftConv(3, f, 3),          FlipGroupNorm(f, groups),     nn.ReLU()),
            nn.Sequential(FlipGroupConv(f, f, 4, 2),      FlipGroupNorm(f, groups),     nn.ReLU()),
            nn.Sequential(FlipGroupConv(f, 2 * f, 4, 2),  FlipGroupNorm(2 * f, groups), nn.ReLU()),
            nn.Sequential(FlipGroupConv(2 * f, 2 * f, 3), FlipGroupNorm(2 * f, groups), nn.ReLU()),
        ])
        self.out_dim = 2 * f
        self.head = nn.Linear(self.out_dim, num_classes)

    def stages(self, x):
        out = OrderedDict()
        for i, layer in enumerate(self.layers):
            x = layer(x)
            out[f'conv{i + 1}'] = torch.maximum(*_halves(x))
        return out

    def forward(self, x):
        st = self.stages(x)
        return self.head(next(reversed(st.values())).mean((-2, -1))), st


def build(arch, use_pe=True, residual=False, hard='none', num_classes=10):
    """hard='shift' drops the position embeddings (exact 4 px shift equivariance; the CNN has it
    already); hard='flip' constrains all weights to be mirror-symmetric (exact flip equivariance);
    hard='gflip' (CNN only) replaces the CNN by a flip G-CNN: exact flip and shift equivariance
    with unconstrained filters, the standard hard baseline."""
    if hard == 'gflip':
        if arch != 'cnn':
            raise ValueError(f"--hard gflip is a group-equivariant CNN; it has no {arch} version")
        return FlipGCNN(num_classes=num_classes)
    if hard == 'shift':
        use_pe = False
    if arch == 'cnn':
        model = SmallCNN(num_classes=num_classes)
    elif arch == 'vit':
        model = TinyViT(use_pe=use_pe, num_classes=num_classes)
    elif arch == 'hybrid':
        model = Hybrid(use_pe=use_pe, residual=residual, num_classes=num_classes)
    else:
        raise ValueError(arch)
    return make_flip_equivariant(model) if hard == 'flip' else model


def n_params(m):
    return sum(p.numel() for p in m.parameters())


# ------------------------------------------------------------------------ metrics
def phi_of(stages):
    return next(reversed(stages.values()))


def split(f):
    """Split a map into its per-(sample, channel) spatial mean and the residual pattern."""
    mu = f.mean((-2, -1), keepdim=True)
    return mu, f - mu


def spatial_var(f):
    """Variance over positions, per sample and channel, averaged."""
    return split(f)[1].pow(2).mean()


def total_var(f):
    """Per-channel variance over samples AND positions, averaged."""
    return f.var(dim=(0, 2, 3), unbiased=False).mean()


@torch.no_grad()
def batch_defect(model, x, g):
    """Pattern defect of Phi on one batch (used by the sanity gates)."""
    f, fg = phi_of(model(x)[1]), phi_of(model(act(g, x))[1])
    return (F.mse_loss(split(fg)[1], act(g, split(f)[1])) / (2 * spatial_var(f))).item()


@torch.no_grad()
def quick_acc(model, X, Y, bs=1000):
    model.eval()
    hits = sum((model(X[i:i + bs])[0].argmax(1) == Y[i:i + bs]).sum().item()
               for i in range(0, len(X), bs))
    return hits / len(X)


@torch.no_grad()
def pe_symmetry(model):
    """How symmetric the learned position embedding is under each transform, on the 8x8 grid:
    0 = PE unchanged by g (so it cannot break that symmetry), ~1 = unrelated. None if no PE."""
    vit = model.vit if isinstance(model, Hybrid) else model
    if not isinstance(vit, TinyViT) or vit.pe is None:
        return None, None
    grid = vit._grid(vit.pe)                       # (1, D, 8, 8)
    r = split(grid)[1]
    den = 2 * r.pow(2).mean() + 1e-12
    return ({k: (F.mse_loss(act(g, r), r) / den).item() for k, g in EVAL.items()},
            grid.pow(2).mean().sqrt().item())


@torch.no_grad()
def mapped_defect(model, X, transforms=('flip', 'shift4'), bs=500):
    """Is a layer equivariant up to a reshuffle of its channels?

    A filter in one channel and its mirror image in another swap places under a flip, so
    `defect_pc` counts a perfectly mirror-paired layer as defective. Here, for each stage
    and transform, pattern(Phi(g.x)) is predicted from rho_g pattern(Phi(x)) with one map
    shared by all positions, fitted on half of the test set and scored on the other half:

      defect_map      : any linear map between channels (mixing allowed)
      defect_map_diag : each channel may only be rescaled (no mixing)

    Both are the share of each channel's input-dependent variance left unexplained,
    averaged over channels: 0 = exact, ~1 = no linear relationship.
    map << diag  -> the layer is equivariant up to mixing its channels (e.g. mirror pairs).
    map ~ diag   -> no; the per-channel defect is a real lack of equivariance."""
    model.eval()
    flat = lambda t: t.permute(0, 2, 3, 1).reshape(-1, t.size(1)).double()
    starts = list(range(0, len(X), bs))
    gram, cross = {}, {}
    for i in starts[0::2]:                                    # fit half
        x = X[i:i + bs]
        st = model(x)[1]
        for k in transforms:
            sg = model(act(EVAL[k], x))[1]
            for s in st:
                a, y = flat(act(EVAL[k], split(st[s])[1])), flat(split(sg[s])[1])
                gram[k, s] = gram.get((k, s), 0) + a.T @ a
                cross[k, s] = cross.get((k, s), 0) + a.T @ y
    M, B = {}, {}
    for key, G in gram.items():
        lam = 1e-6 * torch.diagonal(G).mean() + 1e-12
        M[key] = torch.linalg.solve(G + lam * torch.eye(len(G), dtype=G.dtype, device=G.device), cross[key])
        B[key] = torch.diagonal(cross[key]) / (torch.diagonal(G) + lam)
    e_map, e_diag, sq, tot, n = {}, {}, {}, {}, 0
    for i in starts[1::2]:                                    # score half
        x = X[i:i + bs]
        st = model(x)[1]
        for k in transforms:
            sg = model(act(EVAL[k], x))[1]
            for s in st:
                r_g = split(sg[s])[1].double()
                a, y = flat(act(EVAL[k], split(st[s])[1])), flat(r_g)
                e_map[k, s] = e_map.get((k, s), 0) + (y - a @ M[k, s]).pow(2).sum(0)
                e_diag[k, s] = e_diag.get((k, s), 0) + (y - a * B[k, s]).pow(2).sum(0)
                sq[k, s] = sq.get((k, s), 0) + r_g.pow(2).sum((0, 2, 3))
                tot[k, s] = tot.get((k, s), 0) + r_g.sum(0)
        n += len(x)
    out = {'defect_map_by_stage': {k: {} for k in transforms},
           'defect_map_diag_by_stage': {k: {} for k in transforms}}
    for (k, s), e in e_map.items():
        hw = tot[k, s][0].numel()
        live = sq[k, s] / (n * hw) - (tot[k, s] / n).pow(2).mean((1, 2))   # shared pattern removed
        ok = live > 1e-4 * live.mean().clamp_min(1e-20)
        den = live[ok] * n * hw
        out['defect_map_by_stage'][k][s] = (e[ok] / den).mean().item()
        out['defect_map_diag_by_stage'][k][s] = (e_diag[k, s][ok] / den).mean().item()
    last = next(reversed(model(X[:2])[1]))
    out['defect_map'] = {k: out['defect_map_by_stage'][k][last] for k in transforms}
    out['defect_map_diag'] = {k: out['defect_map_diag_by_stage'][k][last] for k in transforms}
    return out


def warp(x, kind, t):
    """Continuous transform of an image batch: kind 'tx' / 'ty' = translation by t pixels,
    'rot' = rotation by t radians. Bilinear resampling, reflection padding (Gruver et al.)."""
    H = x.size(-1)
    th = torch.zeros(2, 3, device=x.device, dtype=x.dtype)
    th[0, 0] = th[1, 1] = 1.0
    if kind == 'tx':
        th[0, 2] = 2 * t / H
    elif kind == 'ty':
        th[1, 2] = 2 * t / H
    elif kind == 'rot':
        c, s = math.cos(t), math.sin(t)
        th[0, 0], th[0, 1], th[1, 0], th[1, 1] = c, -s, s, c
    else:
        raise ValueError(kind)
    grid = F.affine_grid(th.expand(len(x), 2, 3), list(x.shape), align_corners=False)
    return F.grid_sample(x, grid, mode='bilinear', padding_mode='reflection', align_corners=False)


@torch.no_grad()
def lie_derivative(model, X, n=2000, bs=500, eps_px=0.01, logits_of=lambda out: out[0]):
    """Local equivariance error of Gruver et al. (ICLR 2023), the established metric, on the
    predicted class probabilities:  LEE = E_x || d/dt softmax(f(T_t x)) at t=0 ||^2 / n_classes.

    lee_trans: translation in pixels, x and y averaged.  lee_rot: rotation in radians.
    Lower = more invariant; 0 = exactly invariant to the infinitesimal transform. The derivative
    is a central difference with a step that moves pixels by eps_px (0.01 px; within ~3% of the
    zero-step limit, and float32 agrees with float64 there), because forward-mode autodiff is
    not implemented for every attention kernel. These are continuous transforms none
    of the models is trained on (shift training uses whole-cell 4 px steps)."""
    model.eval()
    X = X[:n]
    H = X.size(-1)
    steps = {'tx': eps_px, 'ty': eps_px, 'rot': eps_px / (H / 2)}   # rot: eps_px at the edge midpoints
    acc = {k: 0.0 for k in steps}
    # TF32 (on by default for cuDNN convolutions on A100/H100) has ~1e-3 relative precision, as
    # large as the 0.01 px perturbation itself: switch it off while the difference is taken
    tf32 = torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32
    torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = False
    try:
        for i in range(0, len(X), bs):
            x = X[i:i + bs]
            for k, e in steps.items():
                p1 = F.softmax(logits_of(model(warp(x, k, e))).float(), 1)
                p0 = F.softmax(logits_of(model(warp(x, k, -e))).float(), 1)
                acc[k] += ((p1 - p0) / (2 * e)).pow(2).mean(1).sum().item()
    finally:
        torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32 = tf32
    lee = {k: v / len(X) for k, v in acc.items()}
    return {'lee_trans': (lee['tx'] + lee['ty']) / 2, 'lee_rot': lee['rot']}


@torch.no_grad()
def evaluate(model, X, Y, v_ref=None, bs=500, light=False):
    """Full battery on the test set (light=True: without the channel-mapping fits, the Lie
    derivative and the PE check; used on training images by train_side).

    The squared error between Phi(g.x) and rho_g Phi(x) splits exactly into two parts,
    because rho_g only moves positions around and so preserves spatial means:

      pattern: error of the mean-removed map, / (2 * spatial variance)
               -> equivariance of the spatial layout. This is `defect`.
      pooled : error of the spatial mean, / (2 * variance of the mean over samples)
               -> invariance of the pooled vector, which is all the classifier head sees.

    Both are ~0 when the property holds and ~1 at chance, in every architecture.
    `defect_total` is the undivided error over the total variance.

    `defect` pools all channels, so a few channels with very large variance decide it,
    and variance that is the same for every image counts as signal. `defect_pc` is the
    stricter version: each channel's error is divided by that channel's own
    input-dependent variance, then channels are averaged. `eff_channels` (share of
    channels that effectively carry the spatial variance) and `fixed_frac` (share of the
    spatial variance that is identical across images) say how far the two can differ."""
    model.eval()
    acc_z = agree_z = 0
    n = correct = 0
    chance = 0.0
    sv, mv = defaultdict(float), defaultdict(float)          # spatial var, var of pooled mean
    e_pat = {k: defaultdict(float) for k in EVAL}            # pattern error
    e_mu = {k: defaultdict(float) for k in EVAL}             # pooled-mean error
    acc_g, agree = defaultdict(int), defaultdict(int)
    v_c, p_sum = {}, {}                                      # per-channel spatial var; sum of patterns
    e_c = {k: {} for k in EVAL}                              # per-channel pattern error
    for i in range(0, len(X), bs):
        x, y = X[i:i + bs], Y[i:i + bs]
        b = len(x)
        logits, st = model(x)
        pred = logits.argmax(1)
        correct += (pred == y).sum().item()
        parts = {s: split(f) for s, f in st.items()}
        for s, (mu, r) in parts.items():
            sv[s] += r.pow(2).mean().item() * b
            mv[s] += mu.var(dim=0, unbiased=False).mean().item() * b
            v_c[s] = v_c.get(s, 0) + r.pow(2).mean((0, 2, 3)) * b
            p_sum[s] = p_sum.get(s, 0) + r.sum(0)
        r_phi = phi_of(parts)[1].flatten(2)
        perm = torch.randperm(r_phi.size(-1), device=r_phi.device)
        chance += F.mse_loss(r_phi[..., perm], r_phi).item() * b
        pz = model(zero_shift(x, 0, 4))[0].argmax(1)       # 4 px shift without wrap-around
        acc_z += (pz == y).sum().item()
        agree_z += (pz == pred).sum().item()
        for k, g in EVAL.items():
            lg, sg = model(act(g, x))
            pg = lg.argmax(1)
            acc_g[k] += (pg == y).sum().item()
            agree[k] += (pg == pred).sum().item()
            for s, (mu, r) in parts.items():
                mu_g, r_g = split(sg[s])
                err_c = (r_g - act(g, r)).pow(2).mean((0, 2, 3))
                e_c[k][s] = e_c[k].get(s, 0) + err_c * b
                e_pat[k][s] += err_c.mean().item() * b
                e_mu[k][s] += F.mse_loss(mu_g, mu).item() * b
        n += b
    last = next(reversed(sv))
    tiny = 1e-12
    pat = lambda k, s: e_pat[k][s] / (2 * sv[s] + tiny)
    pooled = lambda k, s: e_mu[k][s] / (2 * mv[s] + tiny)
    v = sv[last] / n

    def live_var(s):
        """Per-channel spatial variance that depends on the input: the pattern shared by
        every image (e.g. an imprint of the position embedding) is taken out."""
        return v_c[s] / n - (p_sum[s] / n).pow(2).mean((1, 2))

    def per_channel(k, s):
        d = live_var(s)
        ok = d > 1e-4 * d.mean().clamp_min(1e-20)            # skip dead channels
        return (e_c[k][s][ok] / n / (2 * d[ok])).mean().item()

    vc_last = v_c[last] / n
    pe_asym, pe_rms = (None, None) if light else pe_symmetry(model)
    extra = {} if light else dict(**mapped_defect(model, X, bs=bs), **lie_derivative(model, X, bs=bs))
    return dict(
        **extra,
        pe_asym=pe_asym,
        pe_rms=pe_rms,
        defect_pc={k: per_channel(k, last) for k in EVAL},
        defect_pc_by_stage={k: {s: per_channel(k, s) for s in sv} for k in EVAL},
        fixed_frac=1 - (live_var(last).sum() / vc_last.sum().clamp_min(tiny)).item(),
        eff_channels=(vc_last.sum() ** 2 / vc_last.pow(2).sum().clamp_min(tiny) / len(vc_last)).item(),
        acc=correct / n,
        acc_zero_shift=acc_z / n,
        agree_zero_shift=agree_z / n,
        acc_under={k: acc_g[k] / n for k in EVAL},
        agreement={k: agree[k] / n for k in EVAL},
        defect={k: pat(k, last) for k in EVAL},
        defect_pooled={k: pooled(k, last) for k in EVAL},
        defect_total={k: (e_pat[k][last] + e_mu[k][last]) / (2 * (sv[last] + mv[last]) + tiny) for k in EVAL},
        defect_by_stage={k: {s: pat(k, s) for s in sv} for k in EVAL},
        defect_pooled_by_stage={k: {s: pooled(k, s) for s in sv} for k in EVAL},
        chance_defect=chance / (2 * sv[last] + tiny),
        spatial_var=v,
        spatial_frac=sv[last] / (sv[last] + mv[last] + tiny),   # share of Phi's variance that is spatial
        var_ratio=None if v_ref is None else v / v_ref,
        collapsed=bool(v < max(1e-8, 0.10 * v_ref)) if v_ref is not None else False,
    )


@torch.no_grad()
def train_side(model, Xtr, Ytr, n=2000):
    """The training side, on the images the model was trained on (clean: no crop, no symmetry
    augmentation): accuracy on all of them, and agreement and per-channel defect on a fixed
    subset of n. Next to the test numbers they show overfitting: gap = train_acc - acc is
    the generalisation gap, and train_agreement vs agreement says whether the symmetry holds
    only on images seen in training or also on new ones."""
    idx = torch.randperm(len(Xtr), generator=torch.Generator().manual_seed(0))[:n].to(Xtr.device)
    b = evaluate(model, Xtr[idx], Ytr[idx], light=True)
    return dict(train_acc=quick_acc(model, Xtr, Ytr), n_train_eval=len(idx),
                train_agreement=b['agreement'], train_acc_under=b['acc_under'], train_defect_pc=b['defect_pc'])


# ------------------------------------------------------------------- sanity gates
def sanity(dev):
    """Phase 0. If any of these fail, the metric or the models are wrong and no
    training result means anything. Runs in float64: in float32 on GPU the rounding
    noise is visible wherever a map has very little spatial variance (hybrid fused map)."""
    torch.set_default_dtype(torch.float64)
    try:
        _sanity(dev)
    finally:
        torch.set_default_dtype(torch.float32)


def _sanity(dev):
    torch.manual_seed(0)
    x = torch.randn(64, 3, IMG, IMG, device=dev)
    shift, flip = ('shift', 0, 4), ('flip',)
    tol = 1e-6
    rows = []

    for arch in ('cnn', 'vit', 'hybrid'):
        m = build(arch).to(dev).eval()
        shape = tuple(phi_of(m(x)[1]).shape[-2:])
        assert shape == (8, 8), f"{arch}: Phi grid is {shape}, expected 8x8"

    cnn = build('cnn').to(dev).eval()
    d_s, d_f = batch_defect(cnn, x, shift), batch_defect(cnn, x, flip)
    rows.append(('untrained CNN', d_s, d_f))
    assert d_s < tol, f"CNN should be exactly shift-equivariant, defect={d_s:.2e}"
    assert d_f > 0.05, f"CNN should NOT be flip-equivariant, defect={d_f:.2e}"

    sym = copy.deepcopy(cnn)  # mirror-symmetric kernels -> flip equivariance must be exact
    for mod in sym.modules():
        if isinstance(mod, nn.Conv2d):
            mod.weight.data = (mod.weight.data + mod.weight.data.flip(-1)) / 2
    d_s, d_f = batch_defect(sym, x, shift), batch_defect(sym, x, flip)
    rows.append(('CNN, symmetrized kernels', d_s, d_f))
    assert d_f < tol, f"symmetric-kernel CNN should be flip-equivariant, defect={d_f:.2e}"

    for arch in ('vit', 'hybrid'):
        nope = build(arch, use_pe=False).to(dev).eval()
        d_s, d_f = batch_defect(nope, x, shift), batch_defect(nope, x, flip)
        rows.append((f'untrained {arch}, no PE', d_s, d_f))
        assert d_s < tol, f"{arch} without PE should be shift-equivariant, defect={d_s:.2e}"
        pe = build(arch, use_pe=True).to(dev).eval()
        d_s, d_f = batch_defect(pe, x, shift), batch_defect(pe, x, flip)
        rows.append((f'untrained {arch}, learned PE', d_s, d_f))
        assert d_s > tol, f"{arch} with PE should leak shift equivariance, defect={d_s:.2e}"

    for arch in ('cnn', 'vit', 'hybrid'):
        hf = build(arch, hard='flip').to(dev).eval()
        d_s, d_f = batch_defect(hf, x, shift), batch_defect(hf, x, flip)
        rows.append((f'untrained {arch}, hard flip', d_s, d_f))
        assert d_f < tol, f"{arch} with --hard flip should be flip-equivariant, defect={d_f:.2e}"
        with torch.no_grad():
            lf, l0 = hf(x.flip(-1))[0], hf(x)[0]
        assert (lf - l0).abs().max().item() < 1e-6, f"{arch} --hard flip logits not flip-invariant"
        hs = build(arch, hard='shift').to(dev).eval()
        d_s = batch_defect(hs, x, shift)
        rows.append((f'untrained {arch}, hard shift', d_s, batch_defect(hs, x, flip)))
        assert d_s < tol, f"{arch} with --hard shift should be shift-equivariant, defect={d_s:.2e}"

    # the flip G-CNN: Phi exactly flip- and shift-equivariant, logits flip-invariant, every
    # unpooled layer in the regular representation, and filters that are NOT mirror-symmetric
    # (otherwise it would only be --hard flip again)
    gc = build('cnn', hard='gflip').to(dev).eval()
    d_s, d_f = batch_defect(gc, x, shift), batch_defect(gc, x, flip)
    rows.append(('untrained CNN, G-CNN (gflip)', d_s, d_f))
    assert d_s < tol and d_f < tol, f"G-CNN should be exactly shift- and flip-equivariant ({d_s:.2e}, {d_f:.2e})"
    with torch.no_grad():
        assert (gc(x.flip(-1))[0] - gc(x)[0]).abs().max().item() < 1e-6, "G-CNN logits not flip-invariant"
        h, hm = x, x.flip(-1)
        for i, layer in enumerate(gc.layers):
            h, hm = layer(h), layer(hm)
            a, b = _halves(h)
            assert (hm - torch.cat([b, a], 1).flip(-1)).abs().max().item() < 1e-6, \
                f"G-CNN layer {i + 1}: a mirrored input must give the mirrored map with its halves swapped"
            assert (hm[:, :a.size(1)] - a.flip(-1)).abs().max().item() > 1e-3, \
                f"G-CNN layer {i + 1}: the identity half alone should not be mirror-symmetric"
    w = gc.layers[1][0].weight
    assert (w - w.flip(-1)).abs().max().item() > 1e-3, "G-CNN filters should not be mirror-symmetric"

    # the continuous warp used by the Lie-derivative metric: identity at t=0, a whole-pixel
    # translation is an exact roll away from the border, and the metric is 0 for a constant model
    for k in ('tx', 'ty', 'rot'):
        assert (warp(x, k, 0.0) - x).abs().max().item() < 1e-6, f"warp {k} at t=0 is not the identity"
    w1 = warp(x, 'tx', 1.0)
    assert (w1[..., 2:-2] - x.roll(-1, -1)[..., 2:-2]).abs().max().item() < 1e-6, "warp tx=1 px is not a 1 px shift"
    assert (warp(x, 'rot', math.pi / 2) - x.rot90(1, (-2, -1))).abs().max().item() < 1e-5, "warp rot pi/2 != rot90"

    class Const(nn.Module):
        def forward(self, z):
            return torch.ones(len(z), 10, device=z.device), {}
    assert lie_derivative(Const(), x)['lee_trans'] == 0.0

    print("sanity gates passed")
    print(f"  {'model':<30}{'D_shift4':>12}{'D_flip':>12}")
    for name, a, b in rows:
        print(f"  {name:<30}{a:>12.2e}{b:>12.2e}")
    print("  params: " + ", ".join(f"{a}={n_params(build(a)) / 1e3:.0f}k"
                                   for a in ('cnn', 'vit', 'hybrid'))
          + f", cnn --hard gflip={n_params(build('cnn', hard='gflip')) / 1e3:.0f}k")


def channel_equi_loss(f, f_g, g):
    """L_equi measured the way `defect_pc` is: every channel's error is divided by that
    channel's own input-dependent variance, and channels are averaged with equal weight.
    The pattern and the pooled mean are handled separately, as in --equi-norm split.

    This closes both loopholes seen with the other normalisers: amplifying a few
    channels no longer dilutes the error of the rest, and a pattern shared by every
    image (removed from the denominator) no longer counts as signal."""
    (mu, r), (mu_g, r_g) = split(f), split(f_g)
    err_p = (r_g - act(g, r).detach()).pow(2).mean((0, 2, 3))           # per channel
    var_p = (r_g - r_g.mean(0, keepdim=True)).pow(2).mean((0, 2, 3))    # batch-shared pattern removed
    err_m = (mu_g - mu.detach()).pow(2).mean((0, 2, 3))
    var_m = mu_g.var(0, unbiased=False).flatten()
    floor_p = 1e-3 * var_p.mean().detach() + 1e-8                       # near-dead channels add ~0
    floor_m = 1e-3 * var_m.mean().detach() + 1e-8
    return (err_p / (2 * var_p + floor_p)).mean() + (err_m / (2 * var_m + floor_m)).mean()


class TokenProjector(nn.Module):
    """SER's projection head: each token through a 2-layer MLP with GELU, to 512 dims.
    Training-only: discarded at evaluation, not counted in the model's parameters."""

    def __init__(self, c, hidden=512, out=512):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(c, hidden), nn.GELU(), nn.Linear(hidden, out))

    def forward(self, t):
        return self.net(t)


def ser_loss(f, f_g, g, proj, tau=0.3, per_image=16):
    """Baseline: the patch-wise contrastive equivariance loss of SER (Lee et al., ICLR 2026),
    applied at the same attachment point as ours so that only the form of the loss differs.

    Tokens of rho_g Phi(x) and Phi(g.x) are projected and L2-normalised; the token at the
    same position in the other view is the positive, tokens of OTHER images in the batch
    (both views) are the negatives, other tokens of the same image are left out; NT-Xent with
    temperature tau, symmetric over the two views, no stop-gradient (as in SER). To bound
    memory, per_image random positions are drawn per image (the same in both views):
    with a batch of 128 that is 2 x 2048 tokens per step."""
    B, C, H, W = f.shape
    a = act(g, f).flatten(2).transpose(1, 2)                        # (B, HW, C), aligned with f_g
    b = f_g.flatten(2).transpose(1, 2)
    k = min(per_image, H * W)
    pos = torch.rand(B, H * W, device=f.device).argsort(1)[:, :k, None].expand(-1, -1, C)
    a, b = torch.gather(a, 1, pos).reshape(B * k, C), torch.gather(b, 1, pos).reshape(B * k, C)
    z = F.normalize(proj(torch.cat([a, b])), dim=-1)
    n = B * k
    img = torch.arange(B, device=f.device).repeat_interleave(k).repeat(2)
    target = (torch.arange(2 * n, device=f.device) + n) % (2 * n)    # the same token in the other view
    excl = img[:, None] == img[None, :]                              # same image: self, other positions
    excl[torch.arange(2 * n, device=f.device), target] = False       # ... except the positive
    sim = (z @ z.T / tau).masked_fill(excl, float('-inf'))
    return F.cross_entropy(sim, target)


def attach_points(stages, phi):
    """Names of the feature maps the equivariance loss is attached to.
    Only the hybrid has a choice; the CNN and ViT always use their last map."""
    if 'fused' not in stages or phi == 'fused':
        return [next(reversed(stages))]
    return {'branches': ['cnn_branch', 'vit_branch'],
            'both': ['cnn_branch', 'vit_branch', 'fused']}[phi]


# ----------------------------------------------------------------------- training
def train(model, arm, sym, data, args):
    Xtr, Ytr, Xte, Yte = data
    N, bs = len(Xtr), args.bs
    steps = args.epochs * (N // bs)
    warm = max(1, min(500, steps // 10))
    proj = None
    if args.equi_norm == 'ser' and arm in ('equi', 'both', 'augequi'):  # one SER projector per attachment point
        with torch.no_grad():
            st0 = model(Xtr[:2])[1]
        proj = nn.ModuleDict({k: TokenProjector(st0[k].size(1))
                              for k in attach_points(st0, args.phi)}).to(Xtr.device)
    params = list(model.parameters()) + (list(proj.parameters()) if proj is not None else [])
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.wd)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda it: min(1.0, (it + 1) / warm) * 0.5 * (1 + math.cos(math.pi * it / steps)))

    ramp_steps = max(1, int(args.ramp * steps))
    it = 0
    for ep in range(args.epochs):
        model.train()
        t0 = time.time()
        tot = defaultdict(float)
        perm = torch.randperm(N, device=Xtr.device)
        for i in range(0, N - bs + 1, bs):
            idx = perm[i:i + bs]
            x, y = Xtr[idx], Ytr[idx]
            x = base_augment(x, args.base_aug)  # the usual recipe, before any symmetry handling
            l_equi = l_inv = torch.zeros((), device=x.device)

            if arm in ('none', 'aug'):
                if arm == 'aug':
                    x = augment(x, sym, args.shift_fill)
                logits, st = model(x)
                phi = phi_of(st)
            else:  # equi / inv / both / augequi: two views in one batch
                if arm == 'augequi':  # augmentation AND the pair loss: CE on a.x, pair (a.x, g.a.x)
                    x = augment(x, sym, args.shift_fill)
                g = sample_g(sym)
                logits2, st = model(torch.cat([x, act(g, x)]))
                logits, logits_g = logits2.chunk(2)
                phi, phi_g = phi_of(st).chunk(2)
                if arm in ('equi', 'both', 'augequi'):
                    # Relative error, ~1 at chance in every architecture. The variance in the
                    # denominator is the student's own and is NOT detached: with a detached
                    # denominator the gradient grows like 1/variance as features shrink, CE can
                    # no longer push back, and Phi collapses to a constant (--detach-norm shows it).
                    l_equi = 0.0
                    for key in attach_points(st, args.phi):  # each point gets the full lambda
                        f, f_g = st[key].chunk(2)
                        if args.equi_norm == 'split':
                            # Pattern and pooled mean each divided by their OWN variance, exactly
                            # like the two reported defects. With one shared denominator a model
                            # can lower the loss by inflating the variance of the pooled mean,
                            # i.e. by flattening the map, without fixing the spatial pattern.
                            (mu, r), (mu_g, r_g) = split(f), split(f_g)
                            l_equi = l_equi + (
                                F.mse_loss(r_g, act(g, r).detach()) / (2 * r_g.pow(2).mean() + 1e-8)
                                + F.mse_loss(mu_g, mu.detach())
                                / (2 * mu_g.var(dim=0, unbiased=False).mean() + 1e-8))
                        elif args.equi_norm == 'channel':
                            l_equi = l_equi + channel_equi_loss(f, f_g, g)
                        elif args.equi_norm == 'ser':
                            l_equi = l_equi + ser_loss(f, f_g, g, proj[key], tau=args.ser_tau)
                        else:
                            den = total_var(f).detach() if args.detach_norm else total_var(f_g)
                            l_equi = l_equi + F.mse_loss(f_g, act(g, f).detach()) / (2 * den + 1e-8)
                if arm in ('inv', 'both'):
                    l_inv = F.mse_loss(F.log_softmax(logits_g, 1),
                                       F.log_softmax(logits, 1).detach())

            ce = F.cross_entropy(logits, y)  # first view only (the untransformed one, except in aug arms)
            w = min(1.0, it / ramp_steps)  # ramp the regulariser in so CE shapes the features first
            it += 1
            loss = ce + w * (args.le * l_equi + args.li * l_inv)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()

            tot['ce'] += ce.item()
            tot['equi'] += l_equi.item()
            tot['inv'] += l_inv.item()
            tot['var'] += spatial_var(phi).item()
            tot['acc'] += (logits.argmax(1) == y).float().mean().item()
            tot['n'] += 1

        k = tot['n']
        print(f"  ep{ep + 1:02d}/{args.epochs} ce={tot['ce'] / k:.3f} equi={tot['equi'] / k:.4f} "
              f"inv={tot['inv'] / k:.4f} var={tot['var'] / k:.4f} tr={tot['acc'] / k:.3f} "
              f"te={quick_acc(model, Xte, Yte):.3f} ({time.time() - t0:.0f}s)", flush=True)


# --------------------------------------------------------------------------- data
def load_data(args, dev):
    if args.fake_data:  # learnable toy set, only for checking that the code runs
        gen = torch.Generator().manual_seed(0)
        templates = torch.randn(10, 3, 8, 8, generator=gen)

        def synth(n):  # class = which 8x8 template is pasted at a random position, plus noise
            Y = torch.randint(0, 10, (n,), generator=gen)
            X = torch.zeros(n, 3, IMG, IMG)
            X[:, :, :8, :8] = templates[Y]
            off = torch.randint(0, IMG, (n, 2), generator=gen)
            X = torch.stack([X[i].roll((off[i, 0].item(), off[i, 1].item()), (-2, -1)) for i in range(n)])
            return X + 0.5 * torch.randn(X.shape, generator=gen), Y

        (Xtr, Ytr), (Xte, Yte) = synth(4096), synth(1024)
    else:
        from torchvision import datasets
        if args.dataset == 'cifar100':
            ds_cls, m, s = datasets.CIFAR100, (0.5071, 0.4865, 0.4409), (0.2673, 0.2564, 0.2762)
        else:
            ds_cls, m, s = datasets.CIFAR10, (0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)
        mean, std = torch.tensor(m).view(1, 3, 1, 1), torch.tensor(s).view(1, 3, 1, 1)

        def prep(train):
            ds = ds_cls(args.data, train=train, download=True)
            X = torch.from_numpy(ds.data).permute(0, 3, 1, 2).float().div(255)
            return (X - mean) / std, torch.tensor(ds.targets)

        (Xtr, Ytr), (Xte, Yte) = prep(True), prep(False)
        if args.subset:  # the same class-balanced subset for every seed: first N/K images of each class
            K = num_classes(args)
            per = args.subset // K
            idx = torch.cat([torch.nonzero(Ytr == c).flatten()[:per] for c in range(K)]).sort().values
            Xtr, Ytr = Xtr[idx], Ytr[idx]
    # whole dataset lives on the device: no augmentation pipeline, no dataloader workers
    return tuple(t.to(dev) for t in (Xtr, Ytr, Xte, Yte))


def num_classes(args):
    return 100 if (args.dataset == 'cifar100' and not args.fake_data) else 10


# --------------------------------------------------------------------------- main
def parse_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument('--out', default='results')
    p.add_argument('--data', default='./data')
    p.add_argument('--archs', default='cnn,vit,hybrid')
    p.add_argument('--syms', default='flip,shift')
    p.add_argument('--arms', default='none,equi,aug', help='subset of none,equi,inv,both,aug,augequi')
    p.add_argument('--epochs', type=int, default=15)
    p.add_argument('--bs', type=int, default=128)
    p.add_argument('--lr', type=float, default=1e-3)
    p.add_argument('--wd', type=float, default=0.05)
    p.add_argument('--le', type=float, default=1.0, help='lambda_equi')
    p.add_argument('--li', type=float, default=1.0, help='lambda_inv (arms inv / both)')
    p.add_argument('--detach-norm', action='store_true',
                   help='normalise L_equi by a stop-grad variance (the spec\'s version; collapses)')
    p.add_argument('--equi-norm', default='total', choices=['total', 'split', 'channel', 'ser'],
                   help='L_equi normaliser: one total variance (original); pattern and pooled mean '
                        'each by their own variance (split); or that, per channel, with channels '
                        'weighted equally and the image-independent pattern removed (channel); '
                        'ser = baseline: SER\'s patch-wise contrastive loss (Lee et al. 2026) instead')
    p.add_argument('--ser-tau', type=float, default=0.3, help='SER temperature (paper: 0.3)')
    p.add_argument('--dataset', default='cifar10', choices=['cifar10', 'cifar100'])
    p.add_argument('--base-aug', default='none', choices=['none', 'crop', 'standard'],
                   help='usual training recipe applied to EVERY arm: crop = random crop with 4 px '
                        'padding; standard = crop + random horizontal flip (default none, as before)')
    p.add_argument('--phi', default='fused', choices=['fused', 'branches', 'both'],
                   help='hybrid only: where the equivariance loss attaches (fused map, the two '
                        'branch outputs, or all three)')
    p.add_argument('--ramp', type=float, default=0.3,
                   help='fraction of training over which lambda ramps 0 -> full (0 = no ramp)')
    p.add_argument('--seed', nargs='+', default=['0'],
                   help='one or more seeds, run one after another into the same --out folder: '
                        '--seed 0 1 2 (or 0,1,2). Run names end in _s<seed>, so nothing collides')
    p.add_argument('--no-pe', action='store_true', help='ViT branches without positional embedding')
    p.add_argument('--bridge-residual', action='store_true',
                   help='hybrid: add each branch\'s tokens to its cross-attention output')
    p.add_argument('--subset', type=int, default=0,
                   help='train on a class-balanced subset of N images (N/10 per class, same for every seed)')
    p.add_argument('--hard', default='none', choices=['none', 'flip', 'shift', 'gflip'],
                   help='exact equivariance by construction: flip = mirror-symmetric weights and '
                        'position embeddings; shift = no position embeddings; gflip = the CNN as '
                        'a flip group-equivariant CNN (G-CNN, unconstrained filters; --archs cnn)')
    p.add_argument('--shift-fill', default='wrap', choices=['wrap', 'zero'],
                   help='how augmentation shifts images: wrap round (default) or fill with zeros')
    p.add_argument('--fake-data', action='store_true', help='toy synthetic data instead of CIFAR-10')
    p.add_argument('--resume', action='store_true',
                   help='skip runs whose .json already exists in --out (after a crashed job)')
    p.add_argument('--rescore', action='store_true',
                   help='re-score every checkpoint in --out with the current metrics, rebuilding each '
                        'model from the flags saved in its own .json (no other flags needed); writes '
                        '*_rescored files, originals untouched')
    p.add_argument('--eval-only', action='store_true',
                   help='no training: reload each run\'s saved weights from --out and re-score them '
                        'with the current metrics (pass the same flags as the training command). '
                        'Writes *_rescored.json / summary_rescored.csv; originals are not touched')
    p.add_argument('--no-ckpt', action='store_true', help='do not save model weights')
    p.add_argument('--sanity-only', action='store_true')
    args = p.parse_args(argv)
    if args.hard == 'gflip' and any(a != 'cnn' for a in args.archs.split(',')):
        p.error("--hard gflip builds a G-CNN, which exists only for the CNN: add --archs cnn")
    args.seeds = parse_seeds(args.seed)
    args.seed = args.seeds[0]
    return args


def parse_seeds(tokens):
    """['0', '1', '2'] or ['0,1,2'] -> [0, 1, 2], duplicates dropped, order kept."""
    seeds = []
    for t in tokens if isinstance(tokens, (list, tuple)) else [tokens]:
        for x in str(t).split(','):
            if x.strip() and int(x) not in seeds:
                seeds.append(int(x))
    return seeds


def retry_io(fn, what, tries=5, wait=10):
    """Network filesystems (Lustre, NFS) sometimes fail a write for a moment.
    Retry a few times; if it still fails, warn and carry on rather than lose the whole grid."""
    for k in range(tries):
        try:
            return fn()
        except (OSError, RuntimeError) as e:  # torch.save reports I/O failures as RuntimeError
            print(f"  !! could not write {what} ({e}); attempt {k + 1}/{tries}", flush=True)
            time.sleep(wait)
    print(f"  !! giving up on {what}; the run continues", flush=True)


def get(r, key, c=None, spec='.6f'):
    """Formatted metric, or '' when the run was saved before that metric existed."""
    v = r.get(key)
    if c is not None:
        v = v.get(c) if isinstance(v, dict) else None
    return '' if v is None else format(v, spec)


def write_summary(path, summary):
    cols = list(EVAL)
    with open(path, 'w', newline='') as fp:
        w = csv.writer(fp)
        w.writerow(['run', 'params', 'acc', 'train_acc', 'gap', 'var_ratio', 'spatial_frac', 'collapsed',
                    'chance_defect']
                   + [f'D_{c}' for c in cols] + [f'Dpooled_{c}' for c in cols]
                   + [f'agree_{c}' for c in cols] + ['train_sec']
                   + [f'Dpc_{c}' for c in cols] + ['eff_channels', 'fixed_frac']
                   + [f'PEasym_{c}' for c in cols]
                   + ['pe_rms', 'Dmap_flip', 'Dmap_shift4', 'Dmapdiag_flip', 'Dmapdiag_shift4',
                      'acc_shift4z', 'agree_shift4z', 'lee_trans', 'lee_rot']
                   + [f'train_agree_{c}' for c in cols] + [f'train_Dpc_{c}' for c in cols])
        for r in summary:
            w.writerow([r['run_id'], r['params'], f"{r['acc']:.4f}", get(r, 'train_acc', spec='.4f'),
                        get(r, 'gap', spec='.4f'), f"{r['var_ratio']:.4f}",
                        f"{r['spatial_frac']:.4f}", int(r['collapsed']), f"{r['chance_defect']:.4f}"]
                       + [f"{r['defect'][c]:.6f}" for c in cols]
                       + [f"{r['defect_pooled'][c]:.6f}" for c in cols]
                       + [f"{r['agreement'][c]:.4f}" for c in cols] + [r['train_sec']]
                       + [get(r, 'defect_pc', c) for c in cols]
                       + [get(r, 'eff_channels', spec='.4f'), get(r, 'fixed_frac', spec='.4f')]
                       + [get(r, 'pe_asym', c, '.4f') for c in cols]
                       + [get(r, 'pe_rms', spec='.4f')]
                       + [get(r, 'defect_map', c) for c in ('flip', 'shift4')]
                       + [get(r, 'defect_map_diag', c) for c in ('flip', 'shift4')]
                       + [get(r, 'acc_zero_shift', spec='.4f'), get(r, 'agree_zero_shift', spec='.4f')]
                       + [get(r, 'lee_trans', spec='.4e'), get(r, 'lee_rot', spec='.4e')]
                       + [get(r, 'train_agreement', c, '.4f') for c in cols]
                       + [get(r, 'train_defect_pc', c) for c in cols])


def write_stages(path, summary):
    """One line per run and transform; each cell is stage=pattern/pooled/per-channel/
    channel-mapped/rescale-only defect (metrics a run was saved without are left out)."""
    with open(path, 'w', newline='') as fp:
        w = csv.writer(fp)
        w.writerow(['run', 'transform',
                    'stage=pattern/pooled/per_channel/mapped/mapped_diag defect ...'])
        for r in summary:
            for t in ('flip', 'shift4'):
                pc = r.get('defect_pc_by_stage', {}).get(t, {})
                mp = r.get('defect_map_by_stage', {}).get(t, {})
                md = r.get('defect_map_diag_by_stage', {}).get(t, {})
                w.writerow([r['run_id'], t] + [
                    f"{st}={d:.4f}/{r['defect_pooled_by_stage'][t][st]:.4f}"
                    + (f"/{pc[st]:.4f}" if st in pc else '')
                    + (f"/{mp[st]:.4f}/{md[st]:.4f}" if st in mp and st in md else '')
                    for st, d in r['defect_by_stage'][t].items()])


def run_prefix(arch, a):
    """arch plus the tags that apply to every arm of a training command."""
    return (arch + (f"_hard{a.hard}" if a.hard != 'none' else '')
            + (f"_sub{a.subset}" if a.subset else '')
            + ('_c100' if a.dataset == 'cifar100' else '')
            + (f"_b{a.base_aug}" if a.base_aug != 'none' else ''))


def rescore_folder(args, dev):
    """--rescore: every <run>.pt in --out that has its <run>.json is rebuilt from the flags in that
    json (flags added later take their defaults, which reproduce the old behaviour) and scored
    with the current metrics. The no-reg run of each model is scored first, as the collapse
    reference. Writes <run>_rescored.json, summary_rescored.csv, stages_rescored.csv."""
    out = Path(args.out)
    defaults = vars(parse_args([]))
    recs = []
    for f in sorted(out.glob('*.json')):
        if f.stem.endswith('_rescored'):
            continue
        try:
            r = json.loads(f.read_text())
        except (OSError, ValueError):
            print(f"  {f.name}: unreadable, skipped", flush=True)
            continue
        if 'run_id' in r and 'arch' in r:
            recs.append(r)
    recs.sort(key=lambda r: r['arm'] != 'none')
    print(f"{len(recs)} runs in {out}", flush=True)
    data, data_key, v_refs, summary = None, None, {}, []
    for r in recs:
        cfg = argparse.Namespace(**{**defaults, **r.get('config', {})})
        cfg.data, cfg.fake_data = args.data, args.fake_data or cfg.fake_data
        rid = r['run_id']
        pt = out / f"{rid}.pt"
        if not pt.exists():
            print(f"  {rid}: no checkpoint, skipped", flush=True)
            continue
        if (cfg.dataset, cfg.fake_data) != data_key:
            data, data_key = load_data(cfg, dev), (cfg.dataset, cfg.fake_data)
        model = build(r['arch'], use_pe=not cfg.no_pe, residual=cfg.bridge_residual,
                      hard=cfg.hard, num_classes=num_classes(cfg)).to(dev)
        try:
            model.load_state_dict(torch.load(pt, map_location=dev))
        except (OSError, RuntimeError) as e:
            print(f"  {rid}: checkpoint unusable ({type(e).__name__}), skipped", flush=True)
            continue
        ref = f"{run_prefix(r['arch'], cfg)}_none_s{r['seed']}"
        res = evaluate(model, data[2], data[3], v_ref=v_refs.get(ref))
        res.update(train_side(model, data[0], data[1]))
        res['gap'] = res['train_acc'] - res['acc']
        if r['arm'] == 'none':
            v_refs[rid] = res['spatial_var']
            res['var_ratio'] = 1.0
        elif res['var_ratio'] is None:
            res['var_ratio'] = float('nan')
        res.update(run_id=rid, arch=r['arch'], sym=r.get('sym'), arm=r['arm'], seed=r['seed'],
                   params=n_params(model), train_sec=r.get('train_sec'), config=r.get('config'))
        summary.append(res)
        print(f"  {rid}: acc={res['acc']:.4f}  train_acc={res['train_acc']:.4f}  gap={res['gap']:+.4f}  "
              f"lee_trans={res['lee_trans']:.3e}  lee_rot={res['lee_rot']:.3e}", flush=True)
        retry_io(lambda: (out / f"{rid}_rescored.json").write_text(json.dumps(res, indent=2)),
                 f"{rid}_rescored.json")
        retry_io(lambda: write_summary(out / 'summary_rescored.csv', summary), 'summary_rescored.csv')
        retry_io(lambda: write_stages(out / 'stages_rescored.csv', summary), 'stages_rescored.csv')


def main():
    args = parse_args()
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"device={dev}")
    sanity(dev)
    if args.sanity_only:
        return
    if args.rescore:
        rescore_folder(args, dev)
        return

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    data = load_data(args, dev)
    arms = args.arms.split(',')
    reg_arms = [a for a in arms if a != 'none']
    summary = []

    # seeds outermost: if the job is stopped, every finished seed is a complete grid
    for seed in args.seeds:
        args.seed = seed
        for arch in args.archs.split(','):
            # the no-reg run goes first: its feature variance is the collapse reference
            runs = [('none', None)] + [(a, s) for s in args.syms.split(',') for a in reg_arms]
            v_ref = None
            for arm, sym in runs:
                tag = f"_phi{args.phi}" if (arch == 'hybrid' and args.phi != 'fused' and arm != 'none') else ''
                if args.equi_norm != 'total' and arm in ('equi', 'both', 'augequi'):
                    tag += f"_n{args.equi_norm}"
                if args.le != 1.0 and arm in ('equi', 'both', 'augequi'):
                    tag += f"_le{args.le:g}"
                if arm in ('aug', 'augequi') and sym == 'shift' and args.shift_fill == 'zero':
                    tag += '_zfill'
                name = run_prefix(arch, args)
                run_id = (f"{name}_none_s{args.seed}" if arm == 'none'
                          else f"{name}_{sym}_{arm}{tag}_s{args.seed}")
                print(f"\n===== {run_id} =====", flush=True)
                done = out / f"{run_id}.json"
                if args.resume and not args.eval_only and done.exists():  # finished in an earlier, interrupted job
                    try:
                        res = json.loads(done.read_text())
                        summary.append(res)
                        if arm == 'none':
                            v_ref = res['spatial_var']
                        print("  already done, loaded from disk", flush=True)
                        continue
                    except (OSError, ValueError, KeyError):
                        print("  saved result unreadable, running it again", flush=True)
                random.seed(args.seed)
                torch.manual_seed(args.seed)  # same init for every arm of an architecture
                model = build(arch, use_pe=not args.no_pe, residual=args.bridge_residual,
                              hard=args.hard, num_classes=num_classes(args)).to(dev)
                t0 = time.time()
                old = {}
                if args.eval_only:  # no training: score the saved weights with the current metrics
                    try:
                        model.load_state_dict(torch.load(out / f"{run_id}.pt", map_location=dev))
                    except (OSError, RuntimeError) as e:
                        print(f"  no usable checkpoint ({type(e).__name__}), skipped", flush=True)
                        continue
                    try:
                        old = json.loads(done.read_text())
                    except (OSError, ValueError):
                        pass
                else:
                    train(model, arm, sym, data, args)
                res = evaluate(model, data[2], data[3], v_ref=v_ref)
                res.update(train_side(model, data[0], data[1]))
                res['gap'] = res['train_acc'] - res['acc']
                print(f"  acc={res['acc']:.4f}  train_acc={res['train_acc']:.4f}  gap={res['gap']:+.4f}", flush=True)
                if arm == 'none':
                    v_ref = res['spatial_var']
                    res['var_ratio'] = 1.0
                elif res['var_ratio'] is None:  # eval-only without the no-reg checkpoint
                    res['var_ratio'] = float('nan')
                res.update(run_id=run_id, arch=arch, sym=sym, arm=arm, seed=args.seed,
                           params=n_params(model),
                           train_sec=old.get('train_sec', round(time.time() - t0, 1)),
                           config=old.get('config', dict(vars(args))))
                summary.append(res)
                sfx = '_rescored' if args.eval_only else ''  # eval-only never overwrites the originals
                retry_io(lambda: (out / f"{run_id}{sfx}.json").write_text(json.dumps(res, indent=2)),
                         f"{run_id}{sfx}.json")
                if not args.no_ckpt and not args.eval_only:
                    retry_io(lambda: torch.save(model.state_dict(), out / f"{run_id}.pt"), f"{run_id}.pt")
                retry_io(lambda: write_summary(out / f'summary{sfx}.csv', summary), f'summary{sfx}.csv')
                retry_io(lambda: write_stages(out / f'stages{sfx}.csv', summary), f'stages{sfx}.csv')

                trained = {'flip': 'flip', 'shift': 'shift4'}.get(sym, 'shift4')
                prof = "  ".join(f"{s}={d:.3f}" for s, d in res['defect_by_stage'][trained].items())
                print(f"  layer profile, pattern D_{trained}: {prof}")
                if res['spatial_frac'] < 0.05:
                    print(f"  ** Phi is nearly constant over positions (spatial share of variance = "
                          f"{res['spatial_frac']:.1%}); the pattern defect says little here, read the pooled one")
                if res['collapsed']:
                    print("  ** COLLAPSED: spatial variance < 10% of the no-reg run; defects are not meaningful")

    # once more at the end, so a fully resumed folder also gets a complete summary
    sfx = '_rescored' if args.eval_only else ''
    retry_io(lambda: write_summary(out / f'summary{sfx}.csv', summary), f'summary{sfx}.csv')
    retry_io(lambda: write_stages(out / f'stages{sfx}.csv', summary), f'stages{sfx}.csv')
    cols = list(EVAL)

    def table(title, key):
        print(f"\n===== {title} =====")
        print(f"{'run':<24}{'params':>8}{'acc':>7}{'var/v0':>8}{'spat%':>7}" + "".join(f"{c:>9}" for c in cols))
        for r in summary:
            flag = '  COLLAPSED' if r['collapsed'] else ''
            print(f"{r['run_id']:<24}{r['params'] / 1e3:>7.0f}k{r['acc']:>7.3f}{r['var_ratio']:>8.2f}"
                  f"{100 * r['spatial_frac']:>7.1f}"
                  + "".join(f"{get(r, key, c, '.4f') or '-':>9}" for c in cols) + flag)

    table("PATTERN DEFECT of the final map (equivariance of the layout; 0 = exact, ~1 = chance)", 'defect')
    table("POOLED DEFECT of the final map (invariance of what the head sees; 0 = exact, ~1 = chance)",
          'defect_pooled')
    table("PER-CHANNEL DEFECT of the final map (each channel by its own input-dependent variance)",
          'defect_pc')
    print("\nRead it as: within an architecture, compare each row with its `none` row.\n"
          "flip / shift4 on a row trained on that symmetry = efficacy; every other column = transfer.\n"
          "var/v0 = spatial variance of Phi relative to the no-reg run; spat% = share of Phi's variance\n"
          "that is spatial. If spat% is tiny, Phi is close to a pooled vector: trust the pooled table.")


if __name__ == '__main__':
    main()