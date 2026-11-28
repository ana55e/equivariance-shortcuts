"""
experiment_tier_2.py -- Tier 2 (generality): does the soft equivariance loss help PRETRAINED
backbones fine-tuned with little labelled data, where the symmetry is real and where it is not?

Backbones (timm, ImageNet-1k weights for all five, 224 px input):
  resnet50  CNN                                                  resnet50.a1_in1k
  vit_s16   ViT                                                  vit_small_patch16_224.augreg_in1k
  ours      the two-branch hybrid of Tier 1, on pretrained branches: ResNet-50 up to layer3
            (14x14) and ViT-S/16 patch tokens (14x14); cross-attention CNN->ViT and ViT->CNN,
            concat, small conv head. The bridge and head are new (random init).
  coatnet0  established hybrid, SERIAL: conv stages, then attention stages
                                                                 coatnet_0_rw_224.sw_in1k
  maxvit_t  established hybrid, INTERLEAVED: MBConv + window/grid attention in every block
                                                                 maxvit_tiny_tf_224.in1k
  Extra backbones, only when named in --backbones (the aliasing test):
  resnetaa50    ResNet-50, smoothing (2x2 average pool) before it subsamples
                                                                 resnetaa50.a1h_in1k
  resnet50_a1h  plain ResNet-50, same a1h recipe: a second control resnet50.a1h_in1k

Datasets  eurosat, pcam, resisc45 : overhead / microscopy, rotations and flips are real symmetries
          cifar100, pets          : upright natural images, flips real, rotations not
Groups    flip = {e, h}   rot90 = {e, r, r2, r3}   d4 = all 8 (rotations by 90 deg and reflections)
Arms      none     plain fine-tuning
          aug      a random group element applied to each training image
          equi     + per-channel equivariance loss (Tier 1's --equi-norm channel) on the final map
          augequi  augmentation and the loss
Fractions class-balanced share of the training set (at least 1 image per class), drawn per seed
          and shared by every arm and backbone of that seed, so arms are compared pairwise.
Splits    test: the official test set (an 80/20 split per class for EuroSAT and RESISC45), never
          trained on. validation: none by default, so every run trains on the same images as
          the runs made before the option existed. --val-n 2000 holds 2,000 images (at most 10%
          of any class) out of the training set, once per dataset; the label fractions are then
          drawn from the rest, so such runs cannot be mixed with runs without it.
Training  a fixed number of steps for every fraction (no early stopping), so at 1% each image
          is seen hundreds of times. Overfitting is measured, not avoided:
            train_acc / gap   accuracy on the training images themselves, minus test accuracy
            curves.csv        training loss and accuracy every 10% of training
            with --val-n:
            val curve         validation accuracy at the same points (curves.csv)
            val_drop          best validation accuracy minus the final one (> 0: it fell later)
            acc_at_best       test accuracy of the weights that were best on validation
            train_agree_*     agreement on training images, next to agree_* on test images

Every run is scored on all 7 non-identity elements of D4, whatever it was trained on:
agreement, accuracy, per-channel defect Dpc and pooled defect of the final map (all stages for
`ours`), the Lie-derivative metric of Gruver et al. for continuous translation and rotation
(never trained), and accuracy under continuous rotation (15/30/45 deg). No run is equivariant
by construction: Tier 2 makes no hard-equivariance claim (the ResNet's stride-2 sampling grid
does not even map onto itself under a flip, so a small defect floor remains for it).

    # sanity gates: group table, the metric on toy models with known answers, backbone shapes
    python experiment_tier_2.py --sanity-only

    # once, on a node with internet: download weights and build the dataset caches
    python experiment_tier_2.py --prepare --datasets eurosat,pcam,cifar100,pets

    # the headline grid on one dataset, three seeds, into one folder
    python experiment_tier_2.py --datasets eurosat --backbones resnet50,vit_s16,ours,coatnet0,maxvit_t \\
        --fracs 0.01,0.1,1 --groups d4 --arms none,aug,equi,augequi --seed 0 1 2 --resume --out t2_eurosat

    # CPU smoke test without downloads
    python experiment_tier_2.py --fake-data --no-pretrained --steps 20 --eval-n 64 --lee-n 16 --out /tmp/t2

Outputs: <out>/<run_id>.json per run, <out>/summary.csv (rewritten after every run),
<out>/stages.csv (per-stage defects; useful for `ours`), <out>/curves.csv (learning curves).
--ckpt also saves weights.
"""

import argparse, contextlib, csv, io, json, math, random, sys, time
from collections import OrderedDict, defaultdict
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

RES = 224

TIMM = OrderedDict(
    resnet50='resnet50.a1_in1k',
    vit_s16='vit_small_patch16_224.augreg_in1k',
    coatnet0='coatnet_0_rw_224.sw_in1k',
    maxvit_t='maxvit_tiny_tf_224.in1k',
    # the aliasing test (is the ResNet's defect floor its stride-2 sampling?). resnetaa50 smooths
    # before it subsamples: the stem max-pool and every block's strided 3x3 conv become a stride-1
    # conv + 2x2 average pool, which also maps the grid onto itself under D4; the 7x7 stem conv
    # and the 1x1 shortcut convs keep stride 2. Two plain controls bracket the recipe:
    # resnet50 (a1, pretrained at 224 px like resnetaa50) and resnet50_a1h (same a1h recipe as
    # resnetaa50, but pretrained at 176 px). Same architecture and parameter count otherwise.
    resnetaa50='resnetaa50.a1h_in1k',
    resnet50_a1h='resnet50.a1h_in1k',
)
BACKBONES = ['resnet50', 'vit_s16', 'ours', 'coatnet0', 'maxvit_t']   # the default grid
EXTRA_BACKBONES = ['resnetaa50', 'resnet50_a1h']                     # only when named in --backbones


# ------------------------------------------------------------------ the group D4
# An element is (k, h): rotate by k * 90 deg, then mirror left-right if h. The same call acts on
# images (224x224) and on square feature grids of any size (7x7, 14x14): rho_g permutes positions.
D4 = OrderedDict(
    rot90=(1, False), rot180=(2, False), rot270=(3, False),
    hflip=(0, True), hflip_rot90=(1, True), vflip=(2, True), hflip_rot270=(3, True),
)
GROUPS = {'flip': ['hflip'], 'rot90': ['rot90', 'rot180', 'rot270'], 'd4': list(D4)}
SUBSETS = OrderedDict(flip=['hflip'], rot=['rot90', 'rot180', 'rot270'], d4=list(D4))  # for averages


def act(g, t):
    k, h = g
    if k:
        t = t.rot90(k, (-2, -1))
    return t.flip(-1) if h else t


def group_augment(x, group):
    """Each image gets its own random element of the group, identity included."""
    els = [None] + GROUPS[group]
    pick = torch.randint(len(els), (len(x),), device=x.device)
    out = x.clone()
    for i, name in enumerate(els[1:], 1):
        m = pick == i
        if m.any():
            out[m] = act(D4[name], x[m])
    return out


def warp(x, kind, t):
    """Continuous transform: 'tx' / 'ty' translate by t pixels, 'rot' rotates by t radians.
    Bilinear resampling, reflection padding (as in Gruver et al.)."""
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


# ------------------------------------------------------------------------- models
# Every model takes images in [0, 1] (each branch applies its own pretrained normalisation) and
# returns (logits, stages): an ordered dict of square feature maps, the LAST one is Phi.
class Normalize(nn.Module):
    def __init__(self, tag):
        super().__init__()
        from timm.models import get_pretrained_cfg
        cfg = get_pretrained_cfg(tag)
        self.register_buffer('mean', torch.tensor(cfg.mean).view(1, 3, 1, 1), persistent=False)
        self.register_buffer('std', torch.tensor(cfg.std).view(1, 3, 1, 1), persistent=False)

    def forward(self, x):
        return (x - self.mean) / self.std


def tokens_to_grid(t, prefix):
    t = t[:, prefix:]
    n = math.isqrt(t.size(1))
    return t.transpose(1, 2).reshape(t.size(0), -1, n, n)


def pooled_head(c, k):
    """Our head for every backbone: spatial mean (CLS token excluded), LayerNorm, linear.
    Both are per-sample, so an invariant pooled vector gives invariant logits."""
    return nn.Sequential(nn.LayerNorm(c), nn.Linear(c, k))


class TimmBackbone(nn.Module):
    def __init__(self, name, num_classes, pretrained):
        super().__init__()
        import timm
        tag = TIMM[name]
        self.norm_in = Normalize(tag)
        self.m = timm.create_model(tag, pretrained=pretrained, num_classes=0)
        if hasattr(self.m, 'head') and not isinstance(self.m.head, nn.Identity) and name != 'vit_s16':
            self.m.head = nn.Identity()            # pretrained head layers are not used (we pool ourselves)
        self.prefix = getattr(self.m, 'num_prefix_tokens', 0)
        self.head = pooled_head(self.m.num_features, num_classes)

    def new_modules(self):
        return [self.head]

    def stages(self, x):
        f = self.m.forward_features(self.norm_in(x))
        if f.dim() == 3:                           # ViT: (B, 1 + 196, D) -> (B, D, 14, 14)
            f = tokens_to_grid(f, self.prefix)
        return OrderedDict(final=f)

    def forward(self, x):
        st = self.stages(x)
        return self.head(st['final'].mean((-2, -1))), st


class OursHybrid(nn.Module):
    """The Tier 1 hybrid on pretrained branches. CNN branch: ResNet-50 up to layer3 (1024 x 14 x 14,
    stride 16); ViT branch: ViT-S/16 patch tokens (384 x 14 x 14). The two grids coincide, so the
    cross-attention sees aligned positions, as in Tier 1. One addition: a LayerNorm on the
    projected tokens, because the two pretrained branches have very different scales."""

    def __init__(self, num_classes, pretrained, attn_dim=384, heads=6, fuse_dim=512):
        super().__init__()
        import timm
        self.norm_c, self.norm_v = Normalize(TIMM['resnet50']), Normalize(TIMM['vit_s16'])
        self.cnn = timm.create_model(TIMM['resnet50'], pretrained=pretrained, features_only=True,
                                     out_indices=(3,))
        self.vit = timm.create_model(TIMM['vit_s16'], pretrained=pretrained, num_classes=0)
        c_dim, v_dim = self.cnn.feature_info.channels()[-1], self.vit.num_features
        self.proj_c, self.proj_v = nn.Conv2d(c_dim, attn_dim, 1), nn.Conv2d(v_dim, attn_dim, 1)
        self.ln_c, self.ln_v = nn.LayerNorm(attn_dim), nn.LayerNorm(attn_dim)
        self.c2v = nn.MultiheadAttention(attn_dim, heads, batch_first=True)   # Q = CNN, K/V = ViT
        self.v2c = nn.MultiheadAttention(attn_dim, heads, batch_first=True)   # Q = ViT, K/V = CNN
        self.fuse = nn.Sequential(
            nn.Conv2d(2 * attn_dim, fuse_dim, 3, padding=1), nn.GroupNorm(32, fuse_dim), nn.ReLU(),
            nn.Conv2d(fuse_dim, fuse_dim, 3, padding=1), nn.GroupNorm(32, fuse_dim), nn.ReLU())
        self.head = pooled_head(fuse_dim, num_classes)

    def new_modules(self):
        return [self.proj_c, self.proj_v, self.ln_c, self.ln_v, self.c2v, self.v2c, self.fuse, self.head]

    def stages(self, x):
        c = self.cnn(self.norm_c(x))[-1]
        v = tokens_to_grid(self.vit.forward_features(self.norm_v(x)), self.vit.num_prefix_tokens)
        B, _, H, W = c.shape
        ct = self.ln_c(self.proj_c(c).flatten(2).transpose(1, 2))
        vt = self.ln_v(self.proj_v(v).flatten(2).transpose(1, 2))
        grid = lambda t: t.transpose(1, 2).reshape(B, -1, H, W)
        out = OrderedDict(cnn_branch=c, vit_branch=v)
        out['c2v'] = grid(self.c2v(ct, vt, vt, need_weights=False)[0])
        out['v2c'] = grid(self.v2c(vt, ct, ct, need_weights=False)[0])
        out['fused'] = self.fuse(torch.cat([out['c2v'], out['v2c']], 1))
        return out

    def forward(self, x):
        st = self.stages(x)
        return self.head(st['fused'].mean((-2, -1))), st


def build(name, num_classes, pretrained):
    if name == 'ours':
        return OursHybrid(num_classes, pretrained)
    return TimmBackbone(name, num_classes, pretrained)


def n_params(m):
    return sum(p.numel() for p in m.parameters())


# ----------------------------------------------------------------------- losses
# Identical to experiment.py (Tier 1); only the group action differs.
def split(f):
    mu = f.mean((-2, -1), keepdim=True)
    return mu, f - mu


def channel_equi_loss(f, f_g, g):
    """Per-channel loss of Tier 1: each channel's error divided by its own input-dependent
    variance, channels weighted equally; pattern and pooled mean handled separately."""
    (mu, r), (mu_g, r_g) = split(f), split(f_g)
    err_p = (r_g - act(g, r).detach()).pow(2).mean((0, 2, 3))
    var_p = (r_g - r_g.mean(0, keepdim=True)).pow(2).mean((0, 2, 3))
    err_m = (mu_g - mu.detach()).pow(2).mean((0, 2, 3))
    var_m = mu_g.var(0, unbiased=False).flatten()
    floor_p = 1e-3 * var_p.mean().detach() + 1e-8
    floor_m = 1e-3 * var_m.mean().detach() + 1e-8
    return (err_p / (2 * var_p + floor_p)).mean() + (err_m / (2 * var_m + floor_m)).mean()


class TokenProjector(nn.Module):
    """SER's projection head: 2-layer MLP with GELU to 512 dims, per token (training only)."""

    def __init__(self, c, hidden=512, out=512):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(c, hidden), nn.GELU(), nn.Linear(hidden, out))

    def forward(self, t):
        return self.net(t)


def ser_loss(f, f_g, g, proj, tau=0.3, per_image=16):
    """Baseline (--loss ser): SER's patch-wise NT-Xent (Lee et al., ICLR 2026) at our attachment
    point. Positive = same position in the other view; negatives = tokens of other images."""
    B, C, H, W = f.shape
    a = act(g, f).flatten(2).transpose(1, 2)
    b = f_g.flatten(2).transpose(1, 2)
    k = min(per_image, H * W)
    pos = torch.rand(B, H * W, device=f.device).argsort(1)[:, :k, None].expand(-1, -1, C)
    a, b = torch.gather(a, 1, pos).reshape(B * k, C), torch.gather(b, 1, pos).reshape(B * k, C)
    z = F.normalize(proj(torch.cat([a, b])), dim=-1)
    n = B * k
    img = torch.arange(B, device=f.device).repeat_interleave(k).repeat(2)
    target = (torch.arange(2 * n, device=f.device) + n) % (2 * n)
    excl = img[:, None] == img[None, :]
    excl[torch.arange(2 * n, device=f.device), target] = False
    sim = (z @ z.T / tau).masked_fill(excl, float('-inf'))
    return F.cross_entropy(sim, target)


def attach_points(stages, phi):
    if 'fused' not in stages or phi == 'fused':
        return [next(reversed(stages))]
    return {'branches': ['cnn_branch', 'vit_branch'],
            'both': ['cnn_branch', 'vit_branch', 'fused']}[phi]


# ------------------------------------------------------------------------- data
# Each dataset is cached once as uint8 tensors at a base resolution (<= 224) and kept in CPU
# memory; resizing to 224, augmentation and normalisation happen on the GPU per batch, so there
# is no image-decoding pipeline and no DataLoader workers.
def _stack_pil(items, size=None):
    import numpy as np
    from PIL import Image
    out = []
    for img in items:
        img = img.convert('RGB')
        if size is not None:                         # shorter side to `size`, centre crop
            w, h = img.size
            s = size / min(w, h)
            img = img.resize((max(size, round(w * s)), max(size, round(h * s))), Image.BICUBIC)
            w, h = img.size
            l, t = (w - size) // 2, (h - size) // 2
            img = img.crop((l, t, l + size, t + size))
        out.append(torch.from_numpy(np.asarray(img).copy()).permute(2, 0, 1))
    return torch.stack(out)


def _stratified_split(Y, test_frac=0.2, seed=0):
    """Fixed 80/20 split per class for datasets without an official test set."""
    g = torch.Generator().manual_seed(seed)
    tr, te = [], []
    for c in Y.unique():
        ic = (Y == c).nonzero().flatten()
        ic = ic[torch.randperm(len(ic), generator=g)]
        k = round(test_frac * len(ic))
        te.append(ic[:k])
        tr.append(ic[k:])
    return torch.cat(tr).sort().values, torch.cat(te).sort().values


def _build_dataset(name, root):
    from torchvision import datasets
    from PIL import Image
    if name == 'cifar100':
        tr, te = datasets.CIFAR100(root, train=True, download=True), datasets.CIFAR100(root, train=False, download=True)
        return dict(Xtr=torch.from_numpy(tr.data).permute(0, 3, 1, 2).contiguous(), Ytr=torch.tensor(tr.targets),
                    Xte=torch.from_numpy(te.data).permute(0, 3, 1, 2).contiguous(), Yte=torch.tensor(te.targets),
                    classes=100)
    if name == 'pets':
        out = {}
        for split, key in (('trainval', 'tr'), ('test', 'te')):
            ds = datasets.OxfordIIITPet(root, split=split, target_types='category', download=True)
            out['X' + key] = _stack_pil((Image.open(p) for p in ds._images), size=RES)
            out['Y' + key] = torch.tensor(ds._labels)
        return dict(**out, classes=37)
    if name == 'pcam':
        import h5py
        out = {}
        for split, key in (('train', 'tr'), ('test', 'te')):
            datasets.PCAM(root, split=split, download=True)   # downloads (needs gdown) and checks files
            base = Path(root) / 'pcam'
            with h5py.File(base / f'camelyonpatch_level_2_split_{split}_x.h5', 'r') as fx, \
                    h5py.File(base / f'camelyonpatch_level_2_split_{split}_y.h5', 'r') as fy:
                out['X' + key] = torch.from_numpy(fx['x'][:]).permute(0, 3, 1, 2).contiguous()
                out['Y' + key] = torch.from_numpy(fy['y'][:].reshape(-1).astype('int64'))
        return dict(**out, classes=2)
    if name in ('eurosat', 'resisc45'):
        if name == 'eurosat':
            ds = datasets.EuroSAT(root, download=True)                  # 27,000 RGB images, 64x64
        else:                                                            # 31,500 images, 256x256
            folder = Path(root) / 'NWPU-RESISC45'
            if not folder.exists():
                raise SystemExit(f"RESISC45: put the 45 class folders under {folder} "
                                 "(NWPU-RESISC45, e.g. from the torchgeo/resisc45 copy on Hugging Face)")
            ds = datasets.ImageFolder(str(folder))
        X = _stack_pil((Image.open(p) for p, _ in ds.samples), size=None if name == 'eurosat' else RES)
        Y = torch.tensor([c for _, c in ds.samples])
        tr, te = _stratified_split(Y)
        return dict(Xtr=X[tr], Ytr=Y[tr], Xte=X[te], Yte=Y[te], classes=len(ds.classes))
    raise ValueError(name)


def fake_dataset(n_tr=512, n_te=256, size=32, classes=10):
    """Learnable toy set for smoke tests: a class-specific 8x8 colour template at a random place."""
    g = torch.Generator().manual_seed(0)
    temp = torch.randint(0, 256, (classes, 3, 8, 8), generator=g, dtype=torch.uint8)

    def make(n):
        Y = torch.randint(0, classes, (n,), generator=g)
        X = torch.randint(0, 64, (n, 3, size, size), generator=g, dtype=torch.uint8)
        for i in range(n):
            a, b = torch.randint(0, size - 8, (2,), generator=g).tolist()
            X[i, :, a:a + 8, b:b + 8] = temp[Y[i]]
        return X, Y

    (Xtr, Ytr), (Xte, Yte) = make(n_tr), make(n_te)
    return dict(Xtr=Xtr, Ytr=Ytr, Xte=Xte, Yte=Yte, classes=classes)


def load_dataset(name, args):
    if args.fake_data:
        return fake_dataset()
    cache = Path(args.cache) / f'{name}.pt'
    if cache.exists():
        return torch.load(cache)
    print(f"  building cache for {name} (once) ...", flush=True)
    d = _build_dataset(name, args.data)
    cache.parent.mkdir(parents=True, exist_ok=True)
    retry_io(lambda: torch.save(d, cache), str(cache))
    return d


def split_val(Y, val_n, cap=0.1, seed=4321):
    """Fixed validation split carved out of the training set: about val_n images, the same
    number per class but at most `cap` of any class. Drawn once per dataset, so it is the same
    for every seed, label fraction, backbone and arm, and never overlaps the training images
    (which are then drawn from the rest, the pool) or the test set. Returns (pool, val).
    val_n = 0: no split, the pool is the whole training set (the protocol before this existed)."""
    if val_n <= 0:
        return torch.arange(len(Y)), torch.empty(0, dtype=torch.long)
    g = torch.Generator().manual_seed(seed)
    classes = Y.unique()
    per = max(1, round(val_n / len(classes)))
    pool, val = [], []
    for c in classes:
        ic = (Y == c).nonzero().flatten()
        ic = ic[torch.randperm(len(ic), generator=g)]
        k = min(per, int(cap * len(ic)))
        val.append(ic[:k])
        pool.append(ic[k:])
    return torch.cat(pool).sort().values, torch.cat(val).sort().values


def class_balanced(Y, frac, seed):
    """Class-balanced share `frac` of the training set, at least one image per class."""
    if frac >= 1:
        return torch.arange(len(Y))
    g = torch.Generator().manual_seed(1000 + seed)
    idx = []
    for c in Y.unique():
        ic = (Y == c).nonzero().flatten()
        k = max(1, round(frac * len(ic)))
        idx.append(ic[torch.randperm(len(ic), generator=g)[:k]])
    return torch.cat(idx).sort().values


def to_input(xu8, dev, train=False, base_aug='rrc', rrc_min=0.5):
    """uint8 batch at base resolution -> float in [0, 1] at 224 x 224 on the device. In training,
    'rrc' = random resized crop (area share in [rrc_min, 1], aspect ratio in [3/4, 4/3]) done
    in the same resampling step. It contains no flips or rotations, so it never acts as group
    augmentation, and every symmetry pair is built from the cropped image (the pair is exact)."""
    x = xu8.to(dev, non_blocking=True).float().div_(255)
    B = len(x)
    if train and base_aug == 'rrc':
        a = torch.empty(B, device=dev).uniform_(rrc_min, 1.0)
        r = torch.empty(B, device=dev).uniform_(math.log(3 / 4), math.log(4 / 3)).exp()
        sx, sy = (a * r).sqrt().clamp(max=1.0), (a / r).sqrt().clamp(max=1.0)
        tx, ty = (torch.rand(B, device=dev) * 2 - 1) * (1 - sx), (torch.rand(B, device=dev) * 2 - 1) * (1 - sy)
        th = torch.zeros(B, 2, 3, device=dev)
        th[:, 0, 0], th[:, 0, 2], th[:, 1, 1], th[:, 1, 2] = sx, tx, sy, ty
        grid = F.affine_grid(th, [B, 3, RES, RES], align_corners=False)
        return F.grid_sample(x, grid, mode='bilinear', padding_mode='reflection', align_corners=False)
    if x.size(-1) != RES:
        x = F.interpolate(x, size=(RES, RES), mode='bilinear', align_corners=False,
                          antialias=x.size(-1) > RES)
    return x


def batches(N, bs, gen):
    """Endless stream of index batches: shuffled passes over the data, joined end to end
    (so a training set smaller than one batch works too)."""
    buf = torch.empty(0, dtype=torch.long)
    while True:
        while len(buf) < bs:
            buf = torch.cat([buf, torch.randperm(N, generator=gen)])
        yield buf[:bs]
        buf = buf[bs:]


# ----------------------------------------------------------------------- training
def autocast(dev, enabled):
    return torch.autocast('cuda', dtype=torch.bfloat16, enabled=enabled and dev.type == 'cuda')


def train(model, arm, group, Xtr, Ytr, args, dev, Xval=None, Yval=None):
    """Fixed number of steps (no early stopping). Every val_every steps (default: every 10% of
    training) it records a learning-curve point: the training loss and accuracy over the steps
    since the last point (on the cropped / augmented batches, in training mode) and, if there is
    a validation set, accuracy and loss on it. The weights with the best validation accuracy are
    kept in CPU memory so the test accuracy at that point can be reported too.
    Returns dict(curve, best_val, best_step, best_state)."""
    new = [p for m in model.new_modules() for p in m.parameters()]
    new_ids = {id(p) for p in new}
    old = [p for p in model.parameters() if id(p) not in new_ids]
    proj = None
    if arm in ('equi', 'augequi') and args.loss == 'ser':
        with torch.no_grad():
            st0 = model(to_input(Xtr[:2], dev))[1]
        proj = nn.ModuleDict({k: TokenProjector(st0[k].size(1))
                              for k in attach_points(st0, args.phi)}).to(dev)
        new += list(proj.parameters())
    opt = torch.optim.AdamW([dict(params=old, lr=args.lr), dict(params=new, lr=args.lr_new)],
                            weight_decay=args.wd)
    steps, warm = args.steps, max(1, int(0.05 * args.steps))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda it: min(1.0, (it + 1) / warm) * 0.5 * (1 + math.cos(math.pi * it / steps)))
    ramp = max(1, int(args.ramp * steps))
    gen = torch.Generator().manual_seed(args.seed)
    stream = batches(len(Xtr), args.bs, gen)
    tot, t0 = defaultdict(float), time.time()
    val_every = args.val_every or max(1, steps // 10)
    has_val = Xval is not None and len(Xval) > 0
    curve, win = [], defaultdict(float)
    best = dict(val=None, step=None, state=None)
    model.train()
    for it in range(steps):
        idx = next(stream)
        x = to_input(Xtr[idx], dev, train=True, base_aug=args.base_aug, rrc_min=args.rrc_min)
        y = Ytr[idx].to(dev, non_blocking=True)
        if arm in ('aug', 'augequi'):
            x = group_augment(x, group)
        l_equi = torch.zeros((), device=dev)
        if arm in ('equi', 'augequi'):
            g = D4[random.choice(GROUPS[group])]          # one element per step, as in Tier 1
            with autocast(dev, args.amp):
                logits2, st = model(torch.cat([x, act(g, x)]))
            logits = logits2[:len(x)]
            for key in attach_points(st, args.phi):
                f, f_g = st[key].float().chunk(2)
                l_equi = l_equi + (ser_loss(f, f_g, g, proj[key], tau=args.ser_tau) if args.loss == 'ser'
                                   else channel_equi_loss(f, f_g, g))
        else:
            with autocast(dev, args.amp):
                logits, st = model(x)
        ce = F.cross_entropy(logits.float(), y)           # first view only
        w = min(1.0, it / ramp)
        loss = ce + w * args.le * l_equi
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_([p for grp in opt.param_groups for p in grp['params']], 1.0)
        opt.step()
        sched.step()
        step_acc = (logits.argmax(1) == y).float().mean().item()
        for acc_ in (tot, win):
            acc_['ce'] += ce.item()
            acc_['equi'] += l_equi.item()
            acc_['acc'] += step_acc
            acc_['n'] += 1
        if (it + 1) % args.log_every == 0 or it + 1 == steps:
            k = tot['n']
            print(f"  step {it + 1}/{steps} ce={tot['ce'] / k:.3f} equi={tot['equi'] / k:.4f} "
                  f"tr_acc={tot['acc'] / k:.3f} ({time.time() - t0:.0f}s)", flush=True)
            tot = defaultdict(float)
        if (it + 1) % val_every == 0 or it + 1 == steps:
            k = win['n']
            pt = dict(step=it + 1, train_ce=win['ce'] / k, train_acc_run=win['acc'] / k,
                      equi=win['equi'] / k, val_acc=None, val_ce=None)
            if has_val:
                pt['val_acc'], pt['val_ce'] = plain_eval(model, Xval, Yval, args, dev)  # back in train mode after
                if best['val'] is None or pt['val_acc'] > best['val']:             # ties: keep the earlier one
                    best.update(val=pt['val_acc'], step=it + 1,
                                state={n_: t_.detach().to('cpu', copy=True) for n_, t_ in model.state_dict().items()})
                print(f"  step {it + 1}/{steps} val_acc={pt['val_acc']:.4f} val_ce={pt['val_ce']:.3f} "
                      f"(best {best['val']:.4f} at step {best['step']})", flush=True)
            curve.append(pt)
            win = defaultdict(float)
    return dict(curve=curve, best_val=best['val'], best_step=best['step'], best_state=best['state'])


# ------------------------------------------------------------------------ metrics
def _no_tf32():
    """TF32 (on by default for cuDNN convolutions) has ~1e-3 relative precision: too coarse for
    the finite difference of the Lie derivative. Returns a function that restores it."""
    old = torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32
    torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = False

    def restore():
        torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32 = old
    return restore


@torch.no_grad()
def lie_derivative(model, xs, bs, eps_px=0.01):
    """Gruver et al. (ICLR 2023): LEE = E_x || d/dt softmax(f(T_t x)) at t=0 ||^2 / n_classes,
    translation in pixels of the 224 px input (x and y averaged) and rotation in radians.
    Central difference with a step that moves pixels by eps_px, float32, no autocast, no TF32
    (checked against float64: within ~3% of the zero-step limit at 0.01 px)."""
    model.eval()
    steps = {'tx': eps_px, 'ty': eps_px, 'rot': eps_px / (RES / 2)}
    acc, n = {k: 0.0 for k in steps}, 0
    restore = _no_tf32()
    try:
        for x in xs(bs):
            for k, e in steps.items():
                # resample in float64: float32 grid coordinates at 224 px are off by ~3e-5
                p1 = F.softmax(model(warp(x.double(), k, e).float())[0].float(), 1)
                p0 = F.softmax(model(warp(x.double(), k, -e).float())[0].float(), 1)
                acc[k] += ((p1 - p0) / (2 * e)).pow(2).mean(1).sum().item()
            n += len(x)
    finally:
        restore()
    return {'lee_trans': (acc['tx'] + acc['ty']) / 2 / n, 'lee_rot': acc['rot'] / n}


@torch.no_grad()
def plain_eval(model, X, Y, args, dev):
    """Accuracy and mean cross-entropy on clean images (eval mode; the mode is restored after)."""
    was = model.training
    model.eval()
    hits, ce = 0, 0.0
    for i in range(0, len(X), args.eval_bs):
        y = Y[i:i + args.eval_bs].to(dev)
        with autocast(dev, args.amp):
            logits = model(to_input(X[i:i + args.eval_bs], dev))[0]
        hits += (logits.argmax(1) == y).sum().item()
        ce += F.cross_entropy(logits.float(), y, reduction='sum').item()
    model.train(was)
    return hits / len(X), ce / len(X)


@torch.no_grad()
def battery(model, Xs, Ys, args, dev, rotations=True):
    """On the images Xs (clean), for each of the 7 non-identity elements of D4: accuracy and
    agreement under g; per-channel defect of every stage (Tier 1's defect_pc: each channel's
    error over its own input-dependent variance, channels averaged) and the per-channel pooled
    defect (error of the spatial mean over its variance across images); eff_channels and
    fixed_frac of the final map; accuracy and cross-entropy on Xs themselves; and, with
    rotations, accuracy under continuous rotation by 15 / 30 / 45 deg."""
    model.eval()
    bs = args.eval_bs
    v_c, p_sum, m_sum, m_sq = {}, {}, {}, {}
    e_pat = {k: {} for k in D4}
    e_mu = {k: {} for k in D4}
    hits, agree = defaultdict(int), defaultdict(int)
    rot_hits = defaultdict(int)
    n = correct = 0
    ce = 0.0
    for i in range(0, len(Xs), bs):
        x, y = to_input(Xs[i:i + bs], dev), Ys[i:i + bs].to(dev)
        b = len(x)
        with autocast(dev, args.amp):
            logits, st = model(x)
        pred = logits.argmax(1)
        correct += (pred == y).sum().item()
        ce += F.cross_entropy(logits.float(), y, reduction='sum').item()
        parts = {s: split(f.float()) for s, f in st.items()}
        for s, (mu, r) in parts.items():
            v_c[s] = v_c.get(s, 0) + r.pow(2).mean((2, 3)).sum(0)
            p_sum[s] = p_sum.get(s, 0) + r.sum(0)
            m_sum[s] = m_sum.get(s, 0) + mu.flatten(1).sum(0)
            m_sq[s] = m_sq.get(s, 0) + mu.flatten(1).pow(2).sum(0)
        for k, g in D4.items():
            with autocast(dev, args.amp):
                lg, sg = model(act(g, x))
            pg = lg.argmax(1)
            hits[k] += (pg == y).sum().item()
            agree[k] += (pg == pred).sum().item()
            for s, (mu, r) in parts.items():
                mu_g, r_g = split(sg[s].float())
                e_pat[k][s] = e_pat[k].get(s, 0) + (r_g - act(g, r)).pow(2).mean((2, 3)).sum(0)
                e_mu[k][s] = e_mu[k].get(s, 0) + (mu_g - mu).flatten(1).pow(2).sum(0)
        if rotations:
            for deg in (15, 30, 45):
                with autocast(dev, args.amp):
                    rot_hits[deg] += (model(warp(x, 'rot', math.radians(deg)))[0].argmax(1) == y).sum().item()
        n += b

    def live_var(s):      # per-channel spatial variance that depends on the image
        return v_c[s] / n - (p_sum[s] / n).pow(2).mean((1, 2))

    def mean_var(s):      # per-channel variance of the spatial mean across images
        return m_sq[s] / n - (m_sum[s] / n).pow(2)

    def dpc(k, s):
        d = live_var(s)
        ok = d > 1e-4 * d.mean().clamp_min(1e-20)
        return (e_pat[k][s][ok] / n / (2 * d[ok])).mean().item()

    def dpool(k, s):
        d = mean_var(s)
        ok = d > 1e-4 * d.mean().clamp_min(1e-20)
        return (e_mu[k][s][ok] / n / (2 * d[ok])).mean().item()

    last = next(reversed(v_c))
    vc = v_c[last] / n
    res = dict(
        n=n, acc=correct / n, ce=ce / n,
        acc_under={k: hits[k] / n for k in D4},
        agreement={k: agree[k] / n for k in D4},
        defect_pc={k: dpc(k, last) for k in D4},
        defect_pooled_pc={k: dpool(k, last) for k in D4},
        defect_pc_by_stage={k: {s: dpc(k, s) for s in v_c} for k in D4},
        defect_pooled_pc_by_stage={k: {s: dpool(k, s) for s in v_c} for k in D4},
        eff_channels=(vc.sum() ** 2 / vc.pow(2).sum().clamp_min(1e-12) / len(vc)).item(),
        fixed_frac=1 - (live_var(last).sum() / vc.sum().clamp_min(1e-12)).item(),
    )
    if rotations:
        res['acc_rot'] = {d: rot_hits[d] / n for d in (15, 30, 45)}
    return res


@torch.no_grad()
def evaluate(model, Xte, Yte, args, dev):
    """Test side, all on held-out test images:
    1. accuracy and cross-entropy on the whole test set (`acc`, `test_ce`).
    2. the battery (see above) on a fixed subset of eval_n test images.
    3. Lie derivative on the first lee_n images of that subset (float32)."""
    model.eval()
    acc, ce = plain_eval(model, Xte, Yte, args, dev)
    order = torch.randperm(len(Xte), generator=torch.Generator().manual_seed(0))[:args.eval_n]
    Xs, Ys = Xte[order], Yte[order]
    b = battery(model, Xs, Ys, args, dev)
    res = dict(acc=acc, test_ce=ce, n_eval=b.pop('n'))
    b.pop('acc'), b.pop('ce')            # of the subset only; the whole test set is above
    res.update(b)

    def xs_iter(n):
        def it(bsz):
            for i in range(0, min(n, len(Xs)), bsz):
                yield to_input(Xs[i:min(i + bsz, n)], dev)
        return it

    res.update(lie_derivative(model, xs_iter(args.lee_n), bs=min(args.eval_bs, 100)))
    return res


@torch.no_grad()
def train_side(model, Xtr, Ytr, args, dev):
    """Training side: the same battery on the images the model was trained on, clean (no crop,
    no group augmentation), on a fixed subset of up to train_eval_n of them (all of them in the
    low-data runs). Next to the test side it shows overfitting: train_acc - acc is the
    generalisation gap, and train_agreement vs agreement says whether the symmetry holds only
    on images seen in training or also on new ones."""
    order = torch.randperm(len(Xtr), generator=torch.Generator().manual_seed(0))[:args.train_eval_n]
    b = battery(model, Xtr[order], Ytr[order], args, dev, rotations=False)
    return dict(train_acc=b['acc'], train_ce=b['ce'], n_train_eval=b['n'],
                train_agreement=b['agreement'], train_acc_under=b['acc_under'],
                train_defect_pc=b['defect_pc'], train_defect_pooled_pc=b['defect_pooled_pc'])


# ------------------------------------------------------------------- sanity gates
class _ToyEquivariant(nn.Module):
    """Exactly D4-equivariant by construction: 1x1 conv, ReLU, 32x32 average pooling to 7x7."""

    def __init__(self, k=10):
        super().__init__()
        self.c = nn.Conv2d(3, 16, 1)
        self.head = nn.Linear(16, k)

    def forward(self, x):
        f = F.avg_pool2d(F.relu(self.c(x)), 32)
        return self.head(f.mean((-2, -1))), OrderedDict(final=f)


class _ToyBroken(_ToyEquivariant):
    """Not equivariant: a random 5x5 kernel (no symmetry) before the pooling."""

    def __init__(self, k=10):
        super().__init__(k)
        self.c = nn.Conv2d(3, 16, 5, padding=2)


def sanity(dev, backbones=True):
    torch.manual_seed(0)
    x = torch.rand(4, 3, RES, RES)
    # 1. D4 is a group: 8 distinct elements, r^4 = e, h^2 = e, h r h = r^-1, closure
    imgs = [x] + [act(g, x) for g in D4.values()]
    for i in range(8):
        for j in range(i + 1, 8):
            assert not torch.equal(imgs[i], imgs[j]), "two D4 elements act identically"
    r, h = D4['rot90'], D4['hflip']
    assert torch.equal(act(r, act(r, act(r, act(r, x)))), x)
    assert torch.equal(act(h, act(h, x)), x)
    assert torch.equal(act(h, act(r, act(h, x))), act(D4['rot270'], x))
    for g1 in D4.values():
        for g2 in D4.values():
            y = act(g1, act(g2, x))
            assert any(torch.equal(y, im) for im in imgs), "D4 not closed"
    # the warp: identity at 0, a quarter turn equals rot90
    xd = x.double()
    assert (warp(xd, 'rot', 0.0) - xd).abs().max() < 1e-10 and (warp(xd, 'tx', 0.0) - xd).abs().max() < 1e-10
    assert (warp(xd, 'rot', math.pi / 2) - xd.rot90(1, (-2, -1))).abs().max() < 1e-10
    # 2. the metric on toy models with known answers, through the real evaluate()
    args = argparse.Namespace(eval_bs=32, eval_n=64, lee_n=16, amp=False)
    data = fake_dataset(n_tr=8, n_te=64)
    rows = []
    for name, cls in (('toy, exactly D4-equivariant', _ToyEquivariant), ('toy, 5x5 random kernel', _ToyBroken)):
        torch.manual_seed(0)
        res = evaluate(cls().to(dev), data['Xte'], data['Yte'], args, dev)
        rows.append((name, res))
    eq, br = rows[0][1], rows[1][1]
    for k in D4:
        assert eq['defect_pc'][k] < 1e-8 and eq['agreement'][k] == 1.0, f"exact model: {k} defect {eq['defect_pc'][k]}"
    assert max(br['defect_pc'].values()) > 1e-3, "broken model should show a defect"
    # 3. validation split: same every time, class-balanced, disjoint from every training draw
    Yt = torch.arange(10).repeat_interleave(50)
    (p1, v1), (p2, v2) = split_val(Yt, 40), split_val(Yt, 40)
    assert torch.equal(v1, v2) and torch.equal(p1, p2), "validation split is not deterministic"
    assert not set(p1.tolist()) & set(v1.tolist()) and len(p1) + len(v1) == len(Yt)
    assert torch.bincount(Yt[v1]).tolist() == [4] * 10, "validation split is not class-balanced"
    for frac in (0.1, 1.0):
        for sd in (0, 1):
            assert not set(p1[class_balanced(Yt[p1], frac, sd)].tolist()) & set(v1.tolist())
    p0, v0 = split_val(Yt, 0)
    assert torch.equal(p0, torch.arange(len(Yt))) and len(v0) == 0, "--val-n 0 must keep the whole training set"
    print("sanity gates passed")
    print(f"  {'model':<30}" + "".join(f"{k:>13}" for k in D4))
    for name, res in rows:
        print(f"  {name:<30}" + "".join(f"{res['defect_pc'][k]:>13.2e}" for k in D4))
    # 4. backbones build and give square maps (random weights, nothing downloaded)
    if backbones:
        xb = torch.rand(2, 3, RES, RES, device=dev)
        for bb in BACKBONES + EXTRA_BACKBONES:
            m = build(bb, 10, pretrained=False).to(dev).eval()
            with torch.no_grad():
                logits, st = m(xb)
            shapes = {s: tuple(f.shape[1:]) for s, f in st.items()}
            assert all(f.shape[-1] == f.shape[-2] for f in st.values()) and logits.shape == (2, 10)
            print(f"  {bb:<9} {n_params(m) / 1e6:5.1f}M params  stages {shapes}")


# --------------------------------------------------------------------------- I/O
def retry_io(fn, what, tries=5, wait=10):
    for k in range(tries):
        try:
            return fn()
        except (OSError, RuntimeError) as e:
            print(f"  !! could not write {what} ({e}); attempt {k + 1}/{tries}", flush=True)
            time.sleep(wait)
    print(f"  !! giving up on {what}; the run continues", flush=True)


def _mean(d, keys):
    vals = [d[k] for k in keys if d.get(k) is not None]
    return sum(vals) / len(vals) if vals else float('nan')


def fmt(v, spec):
    """Formatted value, or '' when missing (runs saved before a metric existed)."""
    return '' if v is None else format(v, spec)


def avg(r, key, keys, spec):
    d = r.get(key)
    return '' if not d else format(_mean(d, keys), spec)


def _out(path):
    """An open file for a path, or the stream itself (used to check that a run can be written)."""
    return contextlib.nullcontext(path) if hasattr(path, 'write') else open(path, 'w', newline='')


def write_summary(path, summary):
    els = list(D4)
    with _out(path) as fp:
        w = csv.writer(fp)
        w.writerow(['run', 'dataset', 'backbone', 'frac', 'n_train', 'group', 'arm', 'loss', 'phi', 'seed',
                    'params', 'acc', 'train_acc', 'gap', 'val_acc', 'val_best', 'val_best_step', 'val_drop',
                    'acc_at_best', 'n_val', 'test_ce', 'train_ce']
                   + [f'agree_{s}' for s in SUBSETS] + [f'Dpc_{s}' for s in SUBSETS]
                   + [f'Dpooled_{s}' for s in SUBSETS]
                   + [f'train_agree_{s}' for s in SUBSETS] + [f'train_Dpc_{s}' for s in SUBSETS]
                   + ['lee_trans', 'lee_rot', 'acc_rot15', 'acc_rot30', 'acc_rot45',
                      'eff_channels', 'fixed_frac', 'train_sec']
                   + [f'agree_{k}' for k in els] + [f'acc_{k}' for k in els]
                   + [f'Dpc_{k}' for k in els] + [f'Dpooled_{k}' for k in els])
        for r in summary:
            drop = (r['val_best'] - r['val_acc']) if r.get('val_best') is not None and \
                r.get('val_acc') is not None else None
            w.writerow([r['run_id'], r['dataset'], r['backbone'], r['frac'], r['n_train'], r['group'], r['arm'],
                        r['loss'], r['phi'], r['seed'], r['params'], f"{r['acc']:.4f}",
                        fmt(r.get('train_acc'), '.4f'), fmt(r.get('gap'), '.4f'), fmt(r.get('val_acc'), '.4f'),
                        fmt(r.get('val_best'), '.4f'), fmt(r.get('val_best_step'), 'd'), fmt(drop, '.4f'),
                        fmt(r.get('acc_at_best'), '.4f'), fmt(r.get('n_val'), 'd'),
                        fmt(r.get('test_ce'), '.4f'), fmt(r.get('train_ce'), '.4f')]
                       + [f"{_mean(r['agreement'], ks):.4f}" for ks in SUBSETS.values()]
                       + [f"{_mean(r['defect_pc'], ks):.6f}" for ks in SUBSETS.values()]
                       + [f"{_mean(r['defect_pooled_pc'], ks):.6f}" for ks in SUBSETS.values()]
                       + [avg(r, 'train_agreement', ks, '.4f') for ks in SUBSETS.values()]
                       + [avg(r, 'train_defect_pc', ks, '.6f') for ks in SUBSETS.values()]
                       + [f"{r['lee_trans']:.6e}", f"{r['lee_rot']:.6e}"]
                       + [f"{r['acc_rot'][str(d)] if str(d) in r['acc_rot'] else r['acc_rot'][d]:.4f}"
                          for d in (15, 30, 45)]
                       + [f"{r['eff_channels']:.4f}", f"{r['fixed_frac']:.4f}", r['train_sec']]
                       + [f"{r['agreement'][k]:.4f}" for k in els] + [f"{r['acc_under'][k]:.4f}" for k in els]
                       + [f"{r['defect_pc'][k]:.6f}" for k in els]
                       + [f"{r['defect_pooled_pc'][k]:.6f}" for k in els])


def write_curves(path, summary):
    """Learning curves, one line per run and checkpoint (every 10% of training by default):
    train_ce / train_acc_run = mean over the steps since the previous line, on the cropped and
    augmented batches in training mode; val_acc / val_ce on the validation split (clean)."""
    with _out(path) as fp:
        w = csv.writer(fp)
        w.writerow(['run', 'step', 'train_ce', 'train_acc_run', 'equi', 'val_acc', 'val_ce'])
        for r in summary:
            for p in r.get('curve') or []:
                w.writerow([r['run_id'], p['step'], fmt(p['train_ce'], '.4f'), fmt(p['train_acc_run'], '.4f'),
                            fmt(p['equi'], '.5f'), fmt(p['val_acc'], '.4f'), fmt(p['val_ce'], '.4f')])


def write_stages(path, summary):
    """One line per run and group element: stage=per-channel pattern defect/pooled defect."""
    with _out(path) as fp:
        w = csv.writer(fp)
        w.writerow(['run', 'element', 'stage=Dpc/Dpooled ...'])
        for r in summary:
            for k in D4:
                w.writerow([r['run_id'], k] + [
                    f"{s}={d:.4f}/{r['defect_pooled_pc_by_stage'][k][s]:.4f}"
                    for s, d in r['defect_pc_by_stage'][k].items()])


# --------------------------------------------------------------------------- main
def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--out', default='results_t2')
    p.add_argument('--data', default='./data', help='where torchvision downloads the datasets')
    p.add_argument('--cache', default='./data/t2_cache', help='uint8 tensor caches, built once per dataset')
    p.add_argument('--datasets', default='eurosat', help='comma list of eurosat,pcam,resisc45,cifar100,pets')
    p.add_argument('--backbones', default=','.join(BACKBONES),
                   help=f"comma list of {','.join(BACKBONES)} (the default grid) and, for the "
                        f"aliasing test, {','.join(EXTRA_BACKBONES)}")
    p.add_argument('--fracs', default='0.01,0.1,1', help='class-balanced label fractions')
    p.add_argument('--groups', default='d4', help='comma list of flip,rot90,d4')
    p.add_argument('--arms', default='none,aug,equi,augequi')
    p.add_argument('--loss', default='channel', choices=['channel', 'ser'],
                   help='channel = our per-channel loss; ser = SER baseline (Lee et al. 2026)')
    p.add_argument('--phi', default='fused', choices=['fused', 'branches', 'both'],
                   help='ours only: where the loss attaches (as in Tier 1)')
    p.add_argument('--le', type=float, default=1.0, help='lambda of the equivariance loss')
    p.add_argument('--ser-tau', type=float, default=0.3)
    p.add_argument('--ramp', type=float, default=0.3, help='share of training over which lambda ramps in')
    p.add_argument('--steps', type=int, default=2000, help='optimiser steps per run, same for every fraction')
    p.add_argument('--bs', type=int, default=64, help='images per step (pair arms forward 2x this)')
    p.add_argument('--lr', type=float, default=5e-5, help='pretrained weights')
    p.add_argument('--lr-new', type=float, default=5e-4, help='new modules: head, our bridge, SER projector')
    p.add_argument('--wd', type=float, default=0.05)
    p.add_argument('--base-aug', default='rrc', choices=['rrc', 'none'],
                   help='symmetry-free base recipe for every arm: random resized crop (default) or none')
    p.add_argument('--rrc-min', type=float, default=0.5, help='smallest crop area share')
    p.add_argument('--seed', nargs='+', default=['0'],
                   help='one or more seeds, run one after another into the same --out folder: '
                        '--seed 0 1 2 (or 0,1,2). Run names end in _s<seed>, so nothing collides')
    p.add_argument('--val-n', type=int, default=0,
                   help='validation images to hold out of the training set (class-balanced, at most 10%% '
                        'of any class, the same for every run of a dataset), e.g. 2000. Default 0: no '
                        'split, so runs train on exactly the same images as the runs made before it existed')
    p.add_argument('--val-every', type=int, default=0,
                   help='steps between learning-curve points (default: every 10%% of training)')
    p.add_argument('--train-eval-n', type=int, default=2000,
                   help='training images scored after training, for train_acc, gap and train agreement')
    p.add_argument('--eval-n', type=int, default=5000, help='test images for the equivariance battery')
    p.add_argument('--lee-n', type=int, default=1000, help='test images for the Lie derivative')
    p.add_argument('--eval-bs', type=int, default=200)
    p.add_argument('--log-every', type=int, default=200)
    p.add_argument('--no-amp', dest='amp', action='store_false', help='disable bf16 autocast')
    p.add_argument('--no-pretrained', action='store_true', help='random init (smoke tests only)')
    p.add_argument('--fake-data', action='store_true', help='toy data, no downloads (smoke tests only)')
    p.add_argument('--ckpt', action='store_true', help='also save weights (~100 MB per run)')
    p.add_argument('--resume', action='store_true', help='skip runs whose .json already exists')
    p.add_argument('--prepare', action='store_true',
                   help='download the weights of --backbones and build the caches of --datasets, then exit')
    p.add_argument('--sanity-only', action='store_true')
    args = p.parse_args()
    args.seeds = parse_seeds(args.seed)
    args.seed = args.seeds[0]
    return args


def parse_seeds(tokens):
    """['0', '1', '2'] or ['0,1,2'] -> [0, 1, 2], duplicates dropped, order kept."""
    seeds = []
    for t in tokens:
        for x in str(t).split(','):
            if x.strip() and int(x) not in seeds:
                seeds.append(int(x))
    return seeds


def check_folder(out, args):
    """Runs in one folder must share the validation split, because it decides which images are
    trained on: runs with and without it cannot be compared. Stops before anything is trained."""
    for f in sorted(out.glob('*.json')):
        try:
            old = json.loads(f.read_text()).get('config', {}).get('val_n', 0)
        except (OSError, ValueError):
            continue
        if old != args.val_n:
            what = lambda v: 'no validation split' if not v else f'a {v}-image validation split'
            sys.exit(f"{out} already holds runs made with {what(old)} (--val-n {old}), and this job uses "
                     f"{what(args.val_n)} (--val-n {args.val_n}).\nThe split changes which images are "
                     f"trained on, so the two cannot share a folder. Use a new --out folder, or add "
                     f"--val-n {old} to continue this one.")


def runs_on_disk(out):
    """Runs already finished in this folder, by earlier jobs (possibly with other flags), so that
    summary.csv, stages.csv and curves.csv keep listing them. A file that cannot be read or
    written out is left out of the csv files (it stays on disk), never a reason to stop."""
    found = {}
    for f in sorted(out.glob('*.json')):
        try:
            r = json.loads(f.read_text())
            if 'run_id' not in r or 'backbone' not in r:
                continue
            for w in (write_summary, write_stages, write_curves):
                w(io.StringIO(), [r])
            found[r['run_id']] = r
        except Exception as e:      # noqa: BLE001 -- any problem with an old file only skips it
            print(f"  (not listing {f.name} in summary.csv: {type(e).__name__})", flush=True)
    return found


def run_id(ds, bb, frac, group, arm, args):
    base = f"{ds}_{bb}_f{frac:g}"
    if args.base_aug != 'rrc':
        base += f"_b{args.base_aug}"
    if arm == 'none':
        return f"{base}_none_s{args.seed}"
    tag = ''
    if arm in ('equi', 'augequi'):
        if bb == 'ours' and args.phi != 'fused':
            tag += f"_phi{args.phi}"
        if args.loss != 'channel':
            tag += f"_n{args.loss}"
        if args.le != 1.0:
            tag += f"_le{args.le:g}"
    return f"{base}_{group}_{arm}{tag}_s{args.seed}"


def main():
    args = parse_args()
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"device={dev}")
    if args.sanity_only:
        sanity(dev)
        return
    sanity(dev, backbones=False)

    datasets_ = args.datasets.split(',')
    backbones = args.backbones.split(',')
    unknown = [b for b in backbones if b not in BACKBONES + EXTRA_BACKBONES]
    if unknown:   # before any download or training, so a typo costs nothing
        sys.exit(f"unknown backbone(s) {', '.join(unknown)}; choose from {', '.join(BACKBONES + EXTRA_BACKBONES)}")
    if args.prepare:
        for bb in backbones:
            build(bb, 10, pretrained=True)
            print(f"  weights ready: {bb}", flush=True)
        for ds in datasets_:
            d = load_dataset(ds, args)
            print(f"  {ds}: train {tuple(d['Xtr'].shape)}  test {tuple(d['Xte'].shape)}  "
                  f"classes {d['classes']}", flush=True)
        return

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    check_folder(out, args)
    earlier = runs_on_disk(out)
    summary = []

    def everything():   # this job's runs, then the folder's other finished runs
        mine = {r['run_id'] for r in summary}
        return summary + [r for rid, r in earlier.items() if rid not in mine]

    arms = args.arms.split(',')
    for ds in datasets_:
        data = load_dataset(ds, args)
        K = data['classes']
        # validation split: once per dataset, before any label fraction is drawn
        pool, val = split_val(data['Ytr'], args.val_n)
        Xval, Yval = data['Xtr'][val], data['Ytr'][val]
        print(f"  {ds}: {len(pool)} training images to draw from, {len(val)} held out for validation, "
              f"{len(data['Yte'])} test", flush=True)
        # seeds inside the dataset (loaded once), outside everything else: a stopped job
        # leaves complete seeds behind
        for seed in args.seeds:
            args.seed = seed
            for frac in [float(f) for f in args.fracs.split(',')]:
                sub = pool[class_balanced(data['Ytr'][pool], frac, args.seed)]   # = old draw if no split
                Xtr, Ytr = data['Xtr'][sub], data['Ytr'][sub]
                for bb in backbones:
                    runs = ([('none', None)] if 'none' in arms else []) + \
                           [(a, g) for g in args.groups.split(',') for a in arms if a != 'none']
                    for arm, group in runs:
                        rid = run_id(ds, bb, frac, group, arm, args)
                        print(f"\n===== {rid}  (n_train={len(sub)}) =====", flush=True)
                        done = out / f"{rid}.json"
                        if args.resume and done.exists():
                            try:
                                summary.append(json.loads(done.read_text()))
                                print("  already done, loaded from disk", flush=True)
                                continue
                            except (OSError, ValueError):
                                print("  saved result unreadable, running it again", flush=True)
                        random.seed(args.seed)
                        torch.manual_seed(args.seed)   # same new-module init for every arm of a backbone
                        model = build(bb, K, pretrained=not args.no_pretrained).to(dev)
                        t0 = time.time()
                        info = train(model, arm, group, Xtr, Ytr, args, dev, Xval, Yval)
                        t_train = round(time.time() - t0, 1)
                        res = evaluate(model, data['Xte'], data['Yte'], args, dev)   # test side, final weights
                        res.update(train_side(model, Xtr, Ytr, args, dev))           # training side, same weights
                        res['gap'] = res['train_acc'] - res['acc']
                        if args.ckpt:
                            retry_io(lambda: torch.save(model.state_dict(), out / f"{rid}.pt"), f"{rid}.pt")
                        # test accuracy of the weights that were best on validation, as a check that
                        # the conclusions do not depend on when training stops
                        acc_best = None
                        if info['best_state'] is not None:
                            acc_best = res['acc']
                            if info['best_step'] != args.steps:
                                model.load_state_dict(info['best_state'])
                                acc_best = plain_eval(model, data['Xte'], data['Yte'], args, dev)[0]
                        res.update(run_id=rid, dataset=ds, backbone=bb, frac=frac, n_train=len(sub),
                                   group=group or '', arm=arm,
                                   loss=args.loss if arm in ('equi', 'augequi') else '',
                                   phi=args.phi if (bb == 'ours' and arm in ('equi', 'augequi')) else '',
                                   seed=args.seed, params=n_params(model), train_sec=t_train,
                                   n_val=len(val), val_acc=info['curve'][-1]['val_acc'],
                                   val_best=info['best_val'], val_best_step=info['best_step'],
                                   acc_at_best=acc_best, curve=info['curve'],
                                   eval_sec=round(time.time() - t0 - t_train, 1), config=dict(vars(args)))
                        del info
                        summary.append(res)
                        val_txt = (f"  val {res['val_acc']:.3f} (best {res['val_best']:.3f} at step "
                                   f"{res['val_best_step']}, test there {res['acc_at_best']:.3f})"
                                   if res['val_best'] is not None else '')
                        print(f"  acc={res['acc']:.4f}  train_acc={res['train_acc']:.4f}  gap={res['gap']:+.4f}"
                              + val_txt, flush=True)
                        print(f"  agree flip/rot/d4="
                              + "/".join(f"{_mean(res['agreement'], ks):.3f}" for ks in SUBSETS.values())
                              + " (on training images "
                              + "/".join(f"{_mean(res['train_agreement'], ks):.3f}" for ks in SUBSETS.values())
                              + ")"
                              + "  Dpc flip/rot/d4="
                              + "/".join(f"{_mean(res['defect_pc'], ks):.3f}" for ks in SUBSETS.values())
                              + f"  LEE trans/rot={res['lee_trans']:.2e}/{res['lee_rot']:.2e}"
                              + f"  ({t_train:.0f}s train, {res['eval_sec']:.0f}s eval)", flush=True)
                        if res['fixed_frac'] > 0.9:
                            print(f"  ** {res['fixed_frac']:.0%} of the final map's spatial variance is the same for "
                                  "every image: Dpc divides by the small image-dependent rest and is not "
                                  "meaningful here; read Dpooled and agreement", flush=True)
                        retry_io(lambda: done.write_text(json.dumps(res, indent=2)), done.name)
                        retry_io(lambda: write_summary(out / 'summary.csv', everything()), 'summary.csv')
                        retry_io(lambda: write_stages(out / 'stages.csv', everything()), 'stages.csv')
                        retry_io(lambda: write_curves(out / 'curves.csv', everything()), 'curves.csv')
                        del model
                        if dev.type == 'cuda':
                            torch.cuda.empty_cache()
    retry_io(lambda: write_summary(out / 'summary.csv', everything()), 'summary.csv')
    retry_io(lambda: write_stages(out / 'stages.csv', everything()), 'stages.csv')
    retry_io(lambda: write_curves(out / 'curves.csv', everything()), 'curves.csv')


if __name__ == '__main__':
    main()