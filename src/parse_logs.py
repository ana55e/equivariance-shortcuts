"""
parse_logs.py -- the training side of runs that are already finished, read from their job
logs. No GPU, no rerun.

Both scripts print training accuracy while they train:
  experiment.py         every epoch:      "ep12/60 ce=... tr=0.873 te=0.741"   (train AND test accuracy)
  experiment_tier_2.py  every 200 steps:  "step 1800/2000 ce=... tr_acc=0.998"
This reads those lines back for every run and writes:

  full_logs.csv        one row per run: training accuracy at the end, test accuracy, the gap
  full_log_curves.csv  one row per run and logged step: the training curve (Tier 1 also has
                       the test accuracy after every epoch)

    python parse_logs.py logs/                  # every log file in a folder and its subfolders
    python parse_logs.py slurm-*.out job2.log   # or the files themselves

Columns of full_logs.csv:
  log, tier, run, run_base, seed, n_train (Tier 2)
  progress        steps (Tier 2) or epochs (Tier 1) reached / planned
  complete        1 if the run finished training and was scored in this log
  train_acc_log   training accuracy in the last logged window
  acc             test accuracy (4 decimals from the result line; Tier 1 logs of older versions
                  only have te= from the last epoch, 3 decimals)
  gap_log         train_acc_log - acc
  train_acc       exact training accuracy, only in logs of the current versions of the scripts
  te_best, te_best_epoch, te_drop   Tier 1: best test accuracy over the epochs, when, and how
                  much lower the final one is. Diagnostic only: never pick epochs by it.

How train_acc_log differs from a clean training accuracy: it is measured on the training
batches as they were trained on (random crop; the group transforms in the aug arms), in
training mode, averaged over the last window (one epoch in Tier 1, 200 steps in Tier 2)
while the weights were still changing. It usually reads a little LOW, so the real gap is
usually a little larger than gap_log.

A run that appears in several logs (a job resubmitted with --resume) is taken from the log
where it finished; runs that were only loaded from disk ("already done") are skipped.
Only the standard library is used.
"""

import argparse, csv, glob, os, re, sys

RUN = re.compile(r'^===== (\S+_s\d+)(?:\s+\(n_train=(\d+)\))? =====\s*$')
STEP = re.compile(r'^\s+step (\d+)/(\d+)\s+(.*)$')
EPOCH = re.compile(r'^\s+ep(\d+)/(\d+)\s+(.*)$')
RESULT = re.compile(r'^\s+acc=[\d.]+')
KV = re.compile(r'(\w+)=([-+]?(?:\d+\.?\d*(?:[eE][-+]?\d+)?|nan|inf))')
LOG_SUFFIXES = {'.out', '.log', '.txt', '.err', ''}


def kv(text):
    out = {}
    for k, v in KV.findall(text):
        try:
            out.setdefault(k, float(v))
        except ValueError:
            pass
    return out


def split_seed(run):
    base, sep, s = run.rpartition('_s')
    return (base, s) if sep and s.isdigit() else (run, '')


def parse_file(path):
    runs, cur = [], None
    try:
        fp = open(path, errors='replace')
    except OSError as e:
        print(f"  !! could not read {path}: {e}")
        return runs
    with fp:
        for no, line in enumerate(fp):
            m = RUN.match(line)
            if m:
                if cur:
                    runs.append(cur)
                cur = dict(log=path, line=no, run=m.group(1), n_train=m.group(2),
                           tier=2 if m.group(2) else 1, steps=[], vals=[], epochs=[],
                           acc=None, train_acc=None, resumed=False)
                continue
            if cur is None:
                continue
            if 'already done, loaded from disk' in line:
                cur['resumed'] = True
                continue
            m = STEP.match(line)
            if m:
                d = kv(m.group(3))
                d['step'], d['total'] = int(m.group(1)), int(m.group(2))
                if 'tr_acc' in d:
                    cur['steps'].append(d)
                elif 'val_acc' in d:
                    cur['vals'].append(d)
                continue
            m = EPOCH.match(line)
            if m and cur['tier'] == 1:
                d = kv(m.group(3))
                d['epoch'], d['total'] = int(m.group(1)), int(m.group(2))
                if 'tr' in d:
                    cur['epochs'].append(d)
                continue
            if RESULT.match(line):
                d = kv(line)
                cur['acc'] = d.get('acc')
                cur['train_acc'] = d.get('train_acc')
    if cur:
        runs.append(cur)
    return runs


def summarise(r):
    base, seed = split_seed(r['run'])
    row = dict(log=r['log'], tier=r['tier'], run=r['run'], run_base=base, seed=seed,
               n_train=r['n_train'] or '', train_acc=r['train_acc'])
    if r['tier'] == 2:
        last = r['steps'][-1]
        row.update(progress=f"{last['step']}/{last['total']}", complete=int(r['acc'] is not None),
                   train_acc_log=last['tr_acc'], acc=r['acc'])
    else:
        last = r['epochs'][-1]
        te = [e.get('te') for e in r['epochs']]
        acc = r['acc'] if r['acc'] is not None else last.get('te')
        done = last['epoch'] == last['total']
        row.update(progress=f"{last['epoch']}/{last['total']}", complete=int(done),
                   train_acc_log=last.get('tr'), acc=acc if done else None)
        if any(t is not None for t in te):
            best = max(range(len(te)), key=lambda i: (te[i] if te[i] is not None else -1))
            row.update(te_best=te[best], te_best_epoch=r['epochs'][best]['epoch'],
                       te_drop=(te[best] - te[-1]) if te[-1] is not None else None)
    if row.get('acc') is not None and row.get('train_acc_log') is not None:
        row['gap_log'] = row['train_acc_log'] - row['acc']
    return row


def curve_rows(r):
    if r['tier'] == 2:
        vals = {v['step']: v for v in r['vals']}
        for s in r['steps']:
            v = vals.get(s['step'], {})
            yield dict(log=r['log'], tier=2, run=r['run'], step=s['step'], ce=s.get('ce'), equi=s.get('equi'),
                       tr_acc=s.get('tr_acc'), val_acc=v.get('val_acc'), val_ce=v.get('val_ce'))
    else:
        for e in r['epochs']:
            yield dict(log=r['log'], tier=1, run=r['run'], epoch=e['epoch'], ce=e.get('ce'),
                       equi=e.get('equi'), inv=e.get('inv'), tr_acc=e.get('tr'), te_acc=e.get('te'))


def find_logs(args):
    files = []
    for a in args:
        hits = glob.glob(a) or [a]
        for h in hits:
            if os.path.isdir(h):
                for d, _, names in os.walk(h):
                    for n in sorted(names):
                        if os.path.splitext(n)[1] in LOG_SUFFIXES:
                            files.append(os.path.join(d, n))
            elif os.path.isfile(h):
                files.append(h)
            else:
                print(f"  (nothing at {h})")
    seen, out = set(), []
    for f in files:
        if f not in seen:
            seen.add(f)
            out.append(f)
    return out


def fmt(v):
    if v is None:
        return ''
    return f"{v:.4f}" if isinstance(v, float) else v


def write(path, rows, cols):
    cols = [c for c in cols if any(r.get(c) not in (None, '') for r in rows)] or cols
    with open(path, 'w', newline='') as fp:
        w = csv.DictWriter(fp, fieldnames=cols, extrasaction='ignore', restval='')
        w.writeheader()
        for r in rows:
            w.writerow({k: fmt(v) for k, v in r.items()})


def main():
    p = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    p.add_argument('paths', nargs='+', help='log files, folders of logs, or patterns')
    p.add_argument('--out-dir', default='.', help='where full_logs.csv and full_log_curves.csv go')
    args = p.parse_args()

    files = find_logs(args.paths)
    found = []
    for f in sorted(files, key=lambda f: (os.path.getmtime(f), f)):   # older logs first
        found += [r for r in parse_file(f) if not r['resumed'] and (r['steps'] or r['epochs'])]
    if not found:
        sys.exit(f"No training runs found in {len(files)} files. Point it at the job output files "
                 "(the ones with lines like '===== <run> =====' and 'tr_acc=' or 'tr=').")
    # one entry per run: a finished one beats an unfinished one, then the most recent log
    best = {}
    for i, r in enumerate(found):
        done = r['acc'] is not None if r['tier'] == 2 else r['epochs'][-1]['epoch'] == r['epochs'][-1]['total']
        key = (done, i)
        if r['run'] not in best or key > best[r['run']][0]:
            best[r['run']] = (key, r)
    runs = [r for _, r in sorted(best.values(), key=lambda kr: (kr[1]['tier'], kr[1]['run']))]

    os.makedirs(args.out_dir, exist_ok=True)
    rows = [summarise(r) for r in runs]
    write(os.path.join(args.out_dir, 'full_logs.csv'), rows,
          ['log', 'tier', 'run', 'run_base', 'seed', 'n_train', 'progress', 'complete', 'train_acc_log',
           'acc', 'gap_log', 'train_acc', 'te_best', 'te_best_epoch', 'te_drop'])
    curves = [c for r in runs for c in curve_rows(r)]
    write(os.path.join(args.out_dir, 'full_log_curves.csv'), curves,
          ['log', 'tier', 'run', 'step', 'epoch', 'ce', 'equi', 'inv', 'tr_acc', 'te_acc', 'val_acc', 'val_ce'])

    n_done = sum(r['complete'] for r in rows)
    print(f"{len(files)} files read, {len(found)} training runs in them, {len(runs)} distinct runs "
          f"({n_done} finished, {len(runs) - n_done} cut off)")
    for t in (1, 2):
        g = [r['gap_log'] for r in rows if r['tier'] == t and r['complete'] and r.get('gap_log') is not None]
        if g:
            g.sort()
            print(f"  tier {t}: {len(g)} finished runs, gap_log median {g[len(g) // 2]:+.3f}, "
                  f"range {g[0]:+.3f} to {g[-1]:+.3f}")
    print(f"wrote {os.path.join(args.out_dir, 'full_logs.csv')} and {os.path.join(args.out_dir, 'full_log_curves.csv')}")


if __name__ == '__main__':
    main()