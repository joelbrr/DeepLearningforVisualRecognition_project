"""Iteration 8 analysis: where E007 and E012 look (Grad-CAM) and the border check (E013).

    python -m src.eval.iteration8_analysis

Prints mask energy against object area (overall, by object size, per class), the tool
check with random weights, how similar the maps of different models are, and how much
accuracy each model loses when the pasted objects lose their border (masks shrunk by 4 px).
"""
import numpy as np
import pandas as pd

from src.data.rival10 import CLASSES
from src.eval import log

RUNS = log.ROOT / 'results' / 'runs'
MODELS = {'E007': 'E007-rn50-ft-noaug', 'E012': 'E012-rn50-ft-bgrand'}
SEEDS = [0, 1, 2]


def gradcam(run):
    table = pd.read_csv(RUNS / run / 'gradcam.csv.gz')
    maps = np.load(RUNS / run / 'gradcam.npz')
    return table, maps


def ci(diff):
    """Mean and normal 95% interval of per-image differences, in points."""
    d = 100 * np.asarray(diff)
    d = d[~np.isnan(d)]
    half = 1.96 * d.std(ddof=1) / np.sqrt(len(d))
    return f'{d.mean():+.1f} [{d.mean() - half:+.1f}, {d.mean() + half:+.1f}]'


def spearman(a, b):
    """Mean rank correlation between paired 7 x 7 maps (maps that are all zero are skipped)."""
    a, b = a.reshape(len(a), -1).astype(float), b.reshape(len(b), -1).astype(float)
    keep = (a.std(1) > 0) & (b.std(1) > 0)
    ra, rb = a[keep].argsort(1).argsort(1), b[keep].argsort(1).argsort(1)
    ra, rb = ra - ra.mean(1, keepdims=True), rb - rb.mean(1, keepdims=True)
    return float(((ra * rb).sum(1) / np.sqrt((ra ** 2).sum(1) * (rb ** 2).sum(1))).mean())


def main():
    g = {name: [gradcam(f'{c}-s{s}') for s in SEEDS] for name, c in MODELS.items()}
    rnd_table, rnd_maps = gradcam('gradcam-random-init')

    print('== 1. Mask energy vs object area (%), mean ± std over seeds')
    for v in ['original', 'mixed_rand']:
        area = 100 * rnd_table[rnd_table.variant == v].object_area.mean()
        print(f'-- {v} (object area {area:.1f}%)')
        for name, runs in g.items():
            e = [100 * t[t.variant == v].mask_energy.mean() for t, _ in runs]
            print(f'   {name}: {np.mean(e):.1f} ± {np.std(e, ddof=1):.2f}  (seeds {", ".join(f"{x:.1f}" for x in e)})')
        r = rnd_table[rnd_table.variant == v]
        print(f'   random weights: {100 * r.mask_energy.mean():.1f} (empty maps {r.mask_energy.isna().sum()} of {len(r)})')

    print('\n== 2. E012 - E007, per seed (same images; mean and 95% interval)')
    for v in ['original', 'mixed_rand']:
        cells = []
        for s in SEEDS:
            a, b = g['E007'][s][0], g['E012'][s][0]
            cells.append(ci(b[b.variant == v].mask_energy.values - a[a.variant == v].mask_energy.values))
        print(f'{v:11s}', ' | '.join(cells))

    print('\n== 3. By object size (terciles of object area), original images, mean of seeds')
    base = rnd_table[rnd_table.variant == 'original']
    q = np.quantile(base.object_area, [1 / 3, 2 / 3])
    size = lambda a: np.where(a < q[0], 'small', np.where(a < q[1], 'medium', 'large'))
    print(f'cut points: {100 * q[0]:.0f}% and {100 * q[1]:.0f}% of the image')
    rows = {}
    for name, runs in g.items():
        parts = [t[t.variant == 'original'].assign(size=lambda d: size(d.object_area)) for t, _ in runs]
        rows[name] = pd.concat(parts).groupby('size').mask_energy.mean() * 100
    rows['random'] = base.assign(size=size(base.object_area)).groupby('size').mask_energy.mean() * 100
    rows['object area'] = base.assign(size=size(base.object_area)).groupby('size').object_area.mean() * 100
    print(pd.DataFrame(rows).loc[['small', 'medium', 'large']].round(1).to_string())

    print('\n== 4. Per class, original images, mean of seeds')
    rows = {}
    for name, runs in g.items():
        rows[name] = pd.concat([t[t.variant == 'original'] for t, _ in runs]).groupby('label').mask_energy.mean() * 100
    rows['object area'] = base.groupby('label').object_area.mean() * 100
    t = pd.DataFrame(rows)
    t['E012 - E007'] = t.E012 - t.E007
    t.index = CLASSES
    print(t.round(1).sort_values('E012 - E007', ascending=False).to_string())

    print('\n== 5. How similar are the maps? (mean rank correlation of 7 x 7 maps, original images)')
    m = {name: [mp['original'] for _, mp in runs] for name, runs in g.items()}
    print(f'E007 seed 0 vs seed 1 (same training):  {spearman(m["E007"][0], m["E007"][1]):.2f}')
    print(f'E012 seed 0 vs seed 1 (same training):  {spearman(m["E012"][0], m["E012"][1]):.2f}')
    print(f'E007 vs E012 (seed 0):                   {spearman(m["E007"][0], m["E012"][0]):.2f}')
    print(f'E007 vs random weights:                  {spearman(m["E007"][0], rnd_maps["original"]):.2f}')
    print(f'E012 vs random weights:                  {spearman(m["E012"][0], rnd_maps["original"]):.2f}')

    print('\n== 6. E007 on Mixed-Rand: energy when right vs wrong (mean of seeds)')
    for name, runs in g.items():
        t = pd.concat([t[t.variant == 'mixed_rand'] for t, _ in runs])
        right = t.pred == t.label
        print(f'{name}: right {100 * t[right].mask_energy.mean():.1f}% ({right.mean():.1%} of images), '
              f'wrong {100 * t[~right].mask_energy.mean():.1f}%')

    print('\n== 7. Border check: accuracy with normal vs shrunk masks (mean ± std over seeds)')
    for name, c in MODELS.items():
        e = c.replace('E007', 'E013').replace('E012', 'E013')
        normal = [pd.read_csv(RUNS / f'{c}-s{s}' / 'predictions.csv.gz') for s in SEEDS]
        shrunk = [pd.read_csv(RUNS / f'{e}-s{s}-erode4' / 'predictions.csv.gz') for s in SEEDS]
        print(f'-- {name}')
        for v in ['mixed_same', 'mixed_rand', 'mixed_next']:
            a = [100 * (p[p.variant == v].pred == p[p.variant == v].label).mean() for p in normal]
            b = [100 * (p[p.variant == v].pred == p[p.variant == v].label).mean() for p in shrunk]
            d = np.subtract(b, a)
            print(f'   {v:10s} normal {np.mean(a):5.2f}  shrunk {np.mean(b):5.2f}  change {np.mean(d):+.2f} ± {np.std(d, ddof=1):.2f}')
        gap = lambda p: (100 * (p[p.variant == 'mixed_same'].pred == p[p.variant == 'mixed_same'].label).mean()
                         - 100 * (p[p.variant == 'mixed_rand'].pred == p[p.variant == 'mixed_rand'].label).mean())
        ga, gb = [gap(p) for p in normal], [gap(p) for p in shrunk]
        print(f'   BG-Gap     normal {np.mean(ga):5.2f}  shrunk {np.mean(gb):5.2f}  (seeds {", ".join(f"{x:.2f}" for x in gb)})')


if __name__ == '__main__':
    main()
