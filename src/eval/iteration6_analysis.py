"""Iteration 6 analysis: no augmentation, flip only, milder crops, standard crops (3 seeds each).

    python -m src.eval.iteration6_analysis

Prints accuracy per variant, Mixed-Rand error types, per-class BG-Gap, BG-Gap by object
size and the learning curves of E007, E010, E011 and E008. Mean of 3 seeds unless stated.
"""
import numpy as np
import pandas as pd

from src.data.rival10 import CLASSES, RAW_ROOT, load_mask
from src.data.variants import VARIANTS
from src.eval import log

RUNS = log.ROOT / 'results' / 'runs'
CONDITIONS = {'none': 'E007-rn50-ft-noaug', 'flip': 'E010-rn50-ft-flip',
              'crop25': 'E011-rn50-ft-flipcrop25', 'crop8': 'E008-rn50-ft-flipcrop'}
SEEDS = [0, 1, 2]


def load(condition, seed):
    return pd.read_csv(RUNS / f'{condition}-s{seed}' / 'predictions.csv.gz').assign(ok=lambda d: d.pred == d.label)


def pm(values):
    return f'{np.mean(values):.2f} ± {np.std(values, ddof=1):.2f}'


def gap(p):
    acc = 100 * p.groupby('variant').ok.mean()
    return acc.mixed_same - acc.mixed_rand


def main():
    preds = {name: [load(c, s) for s in SEEDS] for name, c in CONDITIONS.items()}

    print('== 1. Accuracy per variant, mean ± std')
    rows = {}
    for name, ps in preds.items():
        acc = [100 * p.groupby('variant').ok.mean() for p in ps]
        rows[name] = {v: pm([a[v] for a in acc]) for v in VARIANTS}
        rows[name]['bg_gap'] = pm([a.mixed_same - a.mixed_rand for a in acc])
    print(pd.DataFrame(rows).to_string())

    print('\n== 2. Mixed-Rand with a background from another class (mean)')
    for name, ps in preds.items():
        out = []
        for p in ps:
            m = p[(p.variant == 'mixed_rand') & (p.bg_label != p.label)]
            out.append((100 * m.ok.mean(), 100 * (m.pred == m.bg_label).mean(),
                        100 * (~m.ok & (m.pred != m.bg_label)).mean()))
        o = np.mean(out, axis=0)
        print(f'{name:7s} correct {o[0]:.1f}, names the background class {o[1]:.1f}, other mistake {o[2]:.1f}')

    print('\n== 3. BG-Gap per class (mean)')
    def by_class(p):
        ok = p[p.variant.isin(['mixed_same', 'mixed_rand'])].groupby(['label', 'variant']).ok.mean().unstack() * 100
        return ok.mixed_same - ok.mixed_rand
    t = pd.DataFrame({name: pd.concat([by_class(p) for p in ps], axis=1).mean(axis=1) for name, ps in preds.items()})
    t.index = CLASSES
    print(t.round(1).sort_values('crop8', ascending=False).to_string())

    print('\n== 4. By object size (same groups as Iteration 4), mean')
    ids = preds['none'][0].query("variant == 'original'").fg_id.unique()
    area = pd.Series({i: load_mask(RAW_ROOT / 'test' / 'entire_object_masks' / f'{i}.JPEG').mean() for i in ids})
    q = np.quantile(area, [1 / 3, 2 / 3])
    group = pd.cut(area, [-1, q[0], q[1], 2], labels=['small', 'medium', 'large'])
    for name, ps in preds.items():
        cells = {}
        for g in ['small', 'medium', 'large']:
            sel = [p[p.fg_id.map(group) == g] for p in ps]
            only_fg = [100 * d[d.variant == 'only_fg'].ok.mean() for d in sel]
            cells[g] = f'gap {np.mean([gap(d) for d in sel]):5.1f}  Only-FG {np.mean(only_fg):5.1f}'
        print(f'{name:7s}', ' | '.join(f'{g}: {c}' for g, c in cells.items()))

    print('\n== 5. Learning curves, seed 0 (test BG-Gap at each evaluated epoch)')
    for name, c in CONDITIONS.items():
        e = pd.read_csv(RUNS / f'{c}-s0' / 'epochs.csv')
        print(f'{name:7s} gap', ' '.join(f'{x:.1f}' for x in e.test_bg_gap.dropna()))
        print(f'{"":7s} train', ' '.join(f'{x:.0f}' for x in e.train_acc))

    print('\n== 6. End of training (epoch 15), mean of 3 seeds')
    for name, c in CONDITIONS.items():
        e = [pd.read_csv(RUNS / f'{c}-s{s}' / 'epochs.csv').iloc[-1] for s in SEEDS]
        print(f'{name:7s} train acc {np.mean([x.train_acc for x in e]):.2f}, train loss {np.mean([x.train_loss for x in e]):.4f}, '
              f'val acc {np.mean([x.val_acc for x in e]):.2f}')


if __name__ == '__main__':
    main()
