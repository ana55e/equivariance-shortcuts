import csv, statistics, sys
from collections import defaultdict

cols = ['acc', 'D_flip', 'D_shift4', 'D_vflip', 'D_rot90', 'D_shift8', 'Dpooled_flip', 'Dpooled_shift4']
vals = defaultdict(lambda: defaultdict(list))
for folder in sys.argv[1:]:
    with open(f"{folder}/summary.csv") as fp:
        for row in csv.DictReader(fp):
            name = row['run'].rsplit('_s', 1)[0]          # drop the seed suffix
            for c in cols:
                vals[name][c].append(float(row[c]))

print(f"{'run':<20}" + "".join(f"{c:>18}" for c in cols))
for name, d in vals.items():
    cells = []
    for c in cols:
        v = d[c]
        sd = statistics.stdev(v) if len(v) > 1 else 0.0
        cells.append(f"{statistics.mean(v):.3f} ± {sd:.3f}")
    print(f"{name:<20}" + "".join(f"{x:>18}" for x in cells))
