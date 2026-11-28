"""
collect_results.py -- gather every result folder into four files you can send in one go.

    python collect_results.py                      # every folder here that holds results
    python collect_results.py 'results_*' 't2_*'   # only these folders (quotes keep the shell out of it)
    python collect_results.py --out-dir collected  # write the four files somewhere else

Reads, in each folder:   summary.csv  summary_rescored.csv  stages.csv  stages_rescored.csv
Writes:                  full_summary.csv  full_summary_rescored.csv  full_stages.csv  full_stages_rescored.csv
(a file is written only if at least one folder has its input).

Columns added in front of every row:
  folder     the folder the row came from (results_e60_s0, t2_eurosat, ...)
  tier       1 = experiment.py (CIFAR, from scratch), 2 = experiment_tier_2.py (pretrained)
  run        the run name, as in the folder
  run_base   the run name without the seed (_s0), so seeds of one setting share it
  seed
  dataset, arch / backbone, sym / group, arm, loss, phi, frac, n_train
             what the run is. Tier 1 reads these from the run name (loss = the equi-norm:
             total, split, channel or ser; phi = where the hybrid's loss sits); Tier 2 has
             them as columns already. Empty where they do not apply (loss for none / aug)
Columns added at the end:
  cfg_<flag>  summary files only: the command-line flags of the job that made the run, read
              from <run>.json (epochs, equi_norm, le, base_aug, steps, lr, ...); empty if the
              json is missing. A no-reg run shows its job's loss flags too, which it did not use.
              Stage rows link to their summary row by folder + run.

Summary files: one row per run; the columns of all folders are merged by name, so folders made
by older versions of the scripts (fewer columns) or by the other tier leave those cells empty.

Stages files: rewritten as one row per run, transform and stage, with one column per metric
(the raw files pack all stages of a run into one line, with a different number of cells per
line). Metric columns: pattern, pooled, per_channel, mapped, mapped_diag (Tier 1) and
per_channel, pooled_pc (Tier 2; its pooled defect is per channel, so it is not the same
number as Tier 1's pooled).

Nothing in the result folders is changed. Only the standard library is used.
"""

import argparse, csv, glob, json, os, sys, time
from pathlib import Path

INPUTS = {'summary': 'summary.csv', 'summary_rescored': 'summary_rescored.csv',
          'stages': 'stages.csv', 'stages_rescored': 'stages_rescored.csv'}

T1_ARMS = ('none', 'equi', 'aug', 'augequi', 'inv', 'both')
T1_SYMS = ('flip', 'shift')
T1_NORMS = ('total', 'split', 'channel', 'ser')
T1_PHIS = ('fused', 'branches', 'both')
T1_STAGE_METRICS = ['pattern', 'pooled', 'per_channel', 'mapped', 'mapped_diag']
T2_STAGE_METRICS = ['per_channel', 'pooled_pc']
T2_NAME_MAP = {'Dpc': 'per_channel', 'Dpooled': 'pooled_pc'}
T2_DESCRIPTORS = ['dataset', 'backbone', 'frac', 'n_train', 'group', 'arm', 'loss', 'phi']

# flags that describe the whole job, the file system, or are already in the run name
SKIP_CFG = {'out', 'data', 'cache', 'resume', 'rescore', 'eval_only', 'no_ckpt', 'ckpt', 'sanity_only',
            'prepare', 'seeds', 'seed', 'log_every', 'archs', 'arms', 'syms', 'backbones', 'datasets',
            'fracs', 'groups'}


def read_rows(path, tries=5, wait=5):
    """All rows of a csv file, header first. Retries transient file-system errors (Lustre)."""
    for k in range(tries):
        try:
            with open(path, newline='') as fp:
                return list(csv.reader(fp))
        except OSError as e:
            if k + 1 == tries:
                print(f"  !! could not read {path}: {e}", flush=True)
                return []
            time.sleep(wait)


def split_seed(run):
    base, sep, s = run.rpartition('_s')
    return (base, s) if sep and s.isdigit() else (run, '')


def parse_t1(run_base):
    """Tier 1 run names: {arch}[_hard..][_sub..][_c100][_b..]_{sym}_{arm}[_phi..][_n{norm}][_le..][_zfill]
    (the no-reg run: {arch}[tags]_none). A tag is written only when it differs from the default."""
    t = run_base.split('_')
    arm = next((x for x in t if x in T1_ARMS), '')
    with_loss = arm in ('equi', 'augequi', 'both')
    norm = next((x[1:] for x in t if x[:1] == 'n' and x[1:] in T1_NORMS), 'total')
    phi = next((x[3:] for x in t if x.startswith('phi') and x[3:] in T1_PHIS), 'fused')
    return {'arch': t[0], 'dataset': 'cifar100' if 'c100' in t else 'cifar10',
            'sym': next((x for x in t if x in T1_SYMS), ''), 'arm': arm,
            'loss': norm if with_loss else '',
            'phi': phi if (with_loss and t[0] == 'hybrid') else ''}


def tier_of(kind, header):
    if kind.startswith('summary'):
        return 2 if 'backbone' in header else 1
    return 2 if len(header) > 1 and header[1] == 'element' else 1


def load_config(folder, run, cache):
    """Flags of the job that made `run`, from <run>.json (the original, not the _rescored copy)."""
    key = (folder, run)
    if key not in cache:
        cfg = {}
        p = Path(folder) / f"{run}.json"
        for k in range(3):
            try:
                cfg = json.loads(p.read_text()).get('config', {}) if p.exists() else {}
                break
            except (OSError, ValueError):
                time.sleep(2)
        cache[key] = {f"cfg_{k}": ('' if v is None else v) for k, v in cfg.items() if k not in SKIP_CFG}
    return cache[key]


def stage_names(header, tier):
    """Metric names of the 'stage=a/b/c ...' cells, from the third header cell."""
    names = []
    if len(header) > 2 and '=' in header[2]:
        names = header[2].split('=', 1)[1].split()[0].split('/')
    if tier == 2:
        names = [T2_NAME_MAP.get(n, n) for n in names] or T2_STAGE_METRICS
    return names or T1_STAGE_METRICS


class Table:
    """Rows as dicts, columns merged by name in the order they are first seen."""

    def __init__(self, front):
        self.cols, self.seen, self.rows = [], set(), []
        self.add_cols(front)

    def add_cols(self, cols):
        for c in cols:
            if c not in self.seen:
                self.seen.add(c)
                self.cols.append(c)

    def add(self, row):
        self.add_cols(row)
        self.rows.append(row)

    def write(self, path, last_prefix='cfg_'):
        cols = [c for c in self.cols if not c.startswith(last_prefix)] + \
               [c for c in self.cols if c.startswith(last_prefix)]
        with open(path, 'w', newline='') as fp:
            w = csv.DictWriter(fp, fieldnames=cols, restval='')
            w.writeheader()
            w.writerows(self.rows)


def folder_tier(folder):
    for kind in ('summary', 'stages', 'summary_rescored', 'stages_rescored'):
        p = os.path.join(folder, INPUTS[kind])
        if os.path.exists(p):
            rows = read_rows(p)
            if rows:
                return tier_of(kind, rows[0])
    return 9


def find_folders(patterns, root):
    found = []
    for pat in patterns:
        hits = sorted(glob.glob(os.path.join(root, pat)))
        if not hits and pat != '*':
            print(f"  (no folder matches {pat})")
        for h in hits:
            if os.path.isdir(h) and any(os.path.exists(os.path.join(h, f)) for f in INPUTS.values()):
                rel = os.path.relpath(h, root)
                if rel not in found:
                    found.append(rel)
    return found


def main():
    p = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    p.add_argument('patterns', nargs='*', default=['*'],
                   help="folders or patterns, e.g. 'results_*' 't2_*' (default: every folder here)")
    p.add_argument('--root', default='.', help='where the result folders are (default: here)')
    p.add_argument('--out-dir', default='.', help='where the four files go (default: here)')
    p.add_argument('--no-config', action='store_true', help='skip reading the per-run json files')
    args = p.parse_args()

    root = args.root
    folders = find_folders(args.patterns, root)
    if not folders:
        sys.exit("No result folders found (none holds summary.csv or stages.csv).")
    # Tier 1 folders first, then Tier 2, each in name order: the merged columns stay grouped
    folders.sort(key=lambda f: (folder_tier(os.path.join(root, f)), f))
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    cfg_cache = {}
    report = []

    for kind, fname in INPUTS.items():
        is_summary = kind.startswith('summary')
        front = ['folder', 'tier', 'run', 'run_base', 'seed', 'dataset', 'arch', 'backbone', 'sym', 'group',
                 'arm', 'loss', 'phi', 'frac', 'n_train']
        if not is_summary:
            front += ['transform', 'stage'] + T1_STAGE_METRICS + ['pooled_pc']
        table = Table(front)
        per_folder = {}
        for folder in folders:
            path = os.path.join(root, folder, fname)
            if not os.path.exists(path):
                continue
            rows = read_rows(path)
            if not rows:
                continue
            header, body = rows[0], [r for r in rows[1:] if r]
            tier = tier_of(kind, header)
            short = 0
            # Tier 2 stages carry no descriptors: take them from the matching summary of the folder
            desc = {}
            if not is_summary and tier == 2:
                srows = read_rows(os.path.join(root, folder, fname.replace('stages', 'summary')))
                if srows:
                    sh = srows[0]
                    for r in srows[1:]:
                        if r:
                            d = dict(zip(sh, r))
                            desc[d.get('run', '')] = {k: d.get(k, '') for k in T2_DESCRIPTORS}
            names = None if is_summary else stage_names(header, tier)
            n = 0
            for r in body:
                run = r[0]
                base, seed = split_seed(run)
                lead = {'folder': folder, 'tier': tier, 'run': run, 'run_base': base, 'seed': seed}
                cfg = {} if (args.no_config or not is_summary) else \
                    load_config(os.path.join(root, folder), run, cfg_cache)
                if tier == 1:
                    lead.update(parse_t1(base))
                if is_summary:
                    if len(r) < len(header):
                        short += 1
                    row = dict(lead)
                    row.update({h: v for h, v in zip(header, r) if h != 'run'})
                    row.update(cfg)
                    table.add(row)
                    n += 1
                else:
                    transform = r[1] if len(r) > 1 else ''
                    lead.update(desc.get(run, {}))
                    for cell in r[2:]:
                        if '=' not in cell:
                            continue
                        stage, vals = cell.split('=', 1)
                        vals = vals.split('/')
                        nm = list(names)
                        if tier == 1 and len(vals) == 4:      # run saved without per-channel defects
                            nm = ['pattern', 'pooled', 'mapped', 'mapped_diag']
                        elif tier == 1 and len(vals) > len(nm):  # header older than its rows
                            nm = list(T1_STAGE_METRICS)
                        nm += [f"v{i + 1}" for i in range(len(nm), len(vals))]
                        row = dict(lead, transform=transform, stage=stage)
                        row.update(zip(nm, vals))
                        table.add(row)
                        n += 1
            per_folder[folder] = (tier, n, short)
        if not table.rows:
            report.append((kind, None, per_folder))
            continue
        dest = out / f"full_{kind}.csv"
        table.write(dest)
        report.append((kind, dest, per_folder))

    print(f"{len(folders)} result folders: {', '.join(folders)}\n")
    for kind, dest, per_folder in report:
        if dest is None:
            print(f"full_{kind}.csv: not written (no folder has {INPUTS[kind]})")
            continue
        total = sum(n for _, n, _ in per_folder.values())
        unit = 'runs' if kind.startswith('summary') else 'stage rows'
        print(f"{dest}: {total} {unit} from {len(per_folder)} folders")
        for f, (tier, n, short) in per_folder.items():
            warn = f"  ** {short} rows shorter than the header (file cut off while writing?)" if short else ''
            print(f"    tier {tier}  {n:>6}  {f}{warn}")
    no_json = sum(1 for v in cfg_cache.values() if not v)
    if no_json and not args.no_config:
        print(f"\n{no_json} runs had no readable .json, so their cfg_ columns are empty")


if __name__ == '__main__':
    main()