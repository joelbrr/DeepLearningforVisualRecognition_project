"""Iteration 7 analysis: random backgrounds during training (E012) vs the baseline (E007), 3 seeds each.

    python -m src.eval.iteration7_analysis

Prints accuracy per variant, Mixed-Rand and Mixed-Next mistakes, what the model answers
on background-only images, accuracy per class, BG-Gap by object size, and learning curves.
"""
import numpy as np
import pandas as pd

from src.data.rival10 import CLASSES, RAW_ROOT, load_mask
from src.data.variants import VARIANTS
from src.eval import log

RUNS = log.ROOT / 'results' / 'runs'
CONDITIONS = {'E007': 'E007-rn50-ft-noaug', 'E012': 'E012-rn50-ft-bgrand'}
SEEDS = [0, 1, 2]
PCOLS = [f'p{k}' for k in range(len(CLASSES))]


def load(condition, seed):
    return pd.read_csv(RUNS / f'{condition}-s{seed}' / 'predictions.csv.gz').assign(ok=lambda d: d.pred == d.label)


def pm(values):
    return f'{np.mean(values):6.2f} ± {np.std(values, ddof=1):.2f}'


def acc(p, variant):
    return 100 * p[p.variant == variant].ok.mean()


def main():
    preds = {name: [load(c, s) for s in SEEDS] for name, c in CONDITIONS.items()}

    print('== 1. Accuracy per variant, mean ± std (and per seed)')
    for v in VARIANTS + ['bg_gap']:
        cells = []
        for ps in preds.values():
            vals = [acc(p, 'mixed_same') - acc(p, 'mixed_rand') if v == 'bg_gap' else acc(p, v) for p in ps]
            cells.append(f'{pm(vals)} ({", ".join(f"{x:.1f}" for x in vals)})')
        print(f'{v:11s} E007 {cells[0]:32s} E012 {cells[1]}')

    print('\n== 2. Mistakes when the background is from another class (mean)')
    for name, ps in preds.items():
        rand, nxt = [], []
        for p in ps:
            m = p[(p.variant == 'mixed_rand') & (p.bg_label != p.label)]
            rand.append((100 * (m.pred == m.bg_label).mean(), 100 * (~m.ok & (m.pred != m.bg_label)).mean()))
            n = p[(p.variant == 'mixed_next') & ~p.ok]
            nxt.append(100 * (n.pred == n.bg_label).mean())
        r = np.mean(rand, axis=0)
        print(f'{name}: Mixed-Rand names bg class {r[0]:.1f}%, other mistake {r[1]:.1f}% | '
              f'Mixed-Next mistakes naming bg class {np.mean(nxt):.1f}% (chance 11.1%)')

    print('\n== 3. Background-only images: confidence and spread of answers (mean)')
    for name, ps in preds.items():
        for v in ['original', 'only_bg_t', 'only_bg_b', 'no_fg']:
            conf = np.mean([p[p.variant == v][PCOLS].max(axis=1).mean() for p in ps])
            top = np.mean([p[p.variant == v].pred.value_counts(normalize=True).iloc[0] for p in ps])
            print(f'{name} {v:10s} mean top probability {conf:.2f}, most frequent answer {100 * top:.0f}% of images')

    print('\n== 4. Per class (mean): Original accuracy and BG-Gap')
    def per_class(p):
        a = p.groupby(['label', 'variant']).ok.mean().unstack() * 100
        return pd.DataFrame({'original': a.original, 'only_bg_b': a.only_bg_b, 'bg_gap': a.mixed_same - a.mixed_rand})
    t = {name: sum(per_class(p) for p in ps) / len(ps) for name, ps in preds.items()}
    table = pd.concat(t, axis=1)
    table.index = CLASSES
    print(table.round(1).to_string())

    print('\n== 5. By object size (same groups as Iteration 4), mean')
    ids = preds['E007'][0].query("variant == 'original'").fg_id.unique()
    area = pd.Series({i: load_mask(RAW_ROOT / 'test' / 'entire_object_masks' / f'{i}.JPEG').mean() for i in ids})
    q = np.quantile(area, [1 / 3, 2 / 3])
    group = pd.cut(area, [-1, q[0], q[1], 2], labels=['small', 'medium', 'large'])
    for name, ps in preds.items():
        cells = []
        for g in ['small', 'medium', 'large']:
            sel = [p[p.fg_id.map(group) == g] for p in ps]
            gap = np.mean([acc(d, 'mixed_same') - acc(d, 'mixed_rand') for d in sel])
            cells.append(f'{g}: gap {gap:5.1f}, original {np.mean([acc(d, "original") for d in sel]):5.1f}, '
                         f'Only-FG {np.mean([acc(d, "only_fg") for d in sel]):5.1f}')
        print(f'{name}', ' | '.join(cells))

    print('\n== 6. Learning curves, seed 0')
    for name, c in CONDITIONS.items():
        e = pd.read_csv(RUNS / f'{c}-s0' / 'epochs.csv')
        print(f'{name} BG-Gap   ', ' '.join(f'{x:4.1f}' for x in e.test_bg_gap))
        print(f'{name} Only-BG-B', ' '.join(f'{x:4.1f}' for x in e.test_acc_only_bg_b))
        print(f'{name} original ', ' '.join(f'{x:4.1f}' for x in e.test_acc_original))
        print(f'{name} train    ', ' '.join(f'{x:4.1f}' for x in e.train_acc))
        print(f'{name} val      ', ' '.join(f'{x:4.1f}' for x in e.val_acc))

    print('\n== 7. End of training (epoch 15), mean of 3 seeds')
    for name, c in CONDITIONS.items():
        e = [pd.read_csv(RUNS / f'{c}-s{s}' / 'epochs.csv').iloc[-1] for s in SEEDS]
        print(f'{name} train acc {np.mean([x.train_acc for x in e]):.2f}, val acc {np.mean([x.val_acc for x in e]):.2f}')


if __name__ == '__main__':
    main()
