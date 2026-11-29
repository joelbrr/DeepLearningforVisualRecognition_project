"""Iteration 10 analysis: random backgrounds on part of the training loads (D-023).
E007 (0%), E016 (25%), E017 (50%) and E012 (100%), 3 seeds each, on the test variants.

    python -m src.eval.iteration10_analysis

Prints test metrics, paired differences with E007 and E012, accuracy by object size,
Grad-CAM, answers without an object, per-class results and the BG-Gap during training.
"""
import json

import numpy as np
import pandas as pd

from src.data.rival10 import CLASSES, RAW_ROOT, load_mask
from src.eval import log
from src.eval.iteration8_analysis import ci
from src.eval.iteration9_analysis import image_gap, predictions, variant

RUNS = log.ROOT / 'results' / 'runs'
MODELS = {'E007 (0%)': 'E007-rn50-ft-noaug', 'E016 (25%)': 'E016-rn50-ft-bgrand25',
          'E017 (50%)': 'E017-rn50-ft-bgrand50', 'E012 (100%)': 'E012-rn50-ft-bgrand'}
SEEDS = [0, 1, 2]
METRICS = ['acc_original', 'acc_only_fg', 'acc_no_fg', 'acc_only_bg_b', 'acc_only_bg_t',
           'acc_mixed_same', 'acc_mixed_rand', 'acc_mixed_next', 'bg_gap', 'mn_bg_pred_rate', 'mask_energy']


def main():
    runs = pd.read_csv(log.ROOT / 'results' / 'experiments.csv')
    preds = {name: [predictions(f'{c}-s{s}') for s in SEEDS] for name, c in MODELS.items()}
    names = list(MODELS)

    print('== 1. Test metrics, mean ± std over 3 seeds')
    rows = {}
    for name, c in MODELS.items():
        r = runs[(runs.condition == c) & (runs.dataset == 'rival10') & (runs.test_erode == 0)]
        assert sorted(r.seed) == SEEDS, (c, r.seed.tolist())
        rows[name] = [f'{r[m].mean():.1f} ± {r[m].std():.1f}' for m in METRICS]
    print(pd.DataFrame(rows, index=METRICS).to_string())

    print('\n== 2. Paired differences, same seed, same images (mean and 95% interval, points)')
    for name, ref in [(n, r) for n in ['E016 (25%)', 'E017 (50%)'] for r in ['E007 (0%)', 'E012 (100%)']] + \
                     [('E017 (50%)', 'E016 (25%)')]:
        print(f'-- {name} - {ref}')
        for v in ['original', 'only_fg', 'only_bg_b', 'only_bg_t', 'mixed_rand']:
            cells = [ci(variant(preds[name][s], v).correct.values - variant(preds[ref][s], v).correct.values)
                     if v != 'only_bg_t' else
                     ci((preds[name][s].query('variant == "only_bg_t"').set_index('fg_id').correct
                         - preds[ref][s].query('variant == "only_bg_t"').set_index('fg_id').correct).values)
                     for s in SEEDS]
            print(f'   {v:11s}', ' | '.join(cells))
        cells = [ci(image_gap(preds[name][s]) - image_gap(preds[ref][s])) for s in SEEDS]
        print(f'   {"BG-Gap":11s}', ' | '.join(cells))
        pooled = np.mean([image_gap(preds[name][s]) - image_gap(preds[ref][s]) for s in SEEDS], axis=0)
        print(f'   BG-Gap, average of the 3 seeds per image: {ci(pooled)}')

    print('\n== 3. Original images by object size (thirds of the test images, as Iteration 7), mean of seeds')
    ids = variant(preds['E007 (0%)'][0], 'original').fg_id
    area = pd.Series({i: load_mask(RAW_ROOT / 'test' / 'entire_object_masks' / f'{i}.JPEG').mean() for i in ids})
    q = np.quantile(area, [1 / 3, 2 / 3])
    size = pd.cut(area, [-1, q[0], q[1], 2], labels=['small', 'medium', 'large'])
    t = {}
    for name in names:
        acc = pd.concat([variant(p, 'original').set_index('fg_id').correct for p in preds[name]], axis=1).mean(axis=1)
        t[name] = 100 * acc.groupby(size.reindex(acc.index)).mean()
    for v in ['only_fg', 'mixed_rand']:
        for name in names:
            acc = pd.concat([variant(p, v).set_index('fg_id').correct for p in preds[name]], axis=1).mean(axis=1)
            t[f'{name} {v}'] = 100 * acc.groupby(size.reindex(acc.index)).mean()
    print(pd.DataFrame(t).T.round(1).to_string())
    print('   small objects, difference with E007 per seed:')
    small = size[size == 'small'].index
    for name in names[1:]:
        cells = []
        for s in SEEDS:
            a = variant(preds['E007 (0%)'][s], 'original').set_index('fg_id').correct
            b = variant(preds[name][s], 'original').set_index('fg_id').correct
            cells.append(ci((b - a).loc[small].values))
        print(f'   {name:12s}', ' | '.join(cells))

    print('\n== 4. Grad-CAM share on the object (correct class, layer4), mean ± std of seeds')
    for v in ['original', 'mixed_rand']:
        cells = []
        for name, c in MODELS.items():
            e = [json.loads((RUNS / f'{c}-s{s}' / 'gradcam.json').read_text())['summary'][v]['mask_energy']
                 for s in SEEDS]
            cells.append(f'{name} {np.mean(e):.1f} ± {np.std(e, ddof=1):.1f}')
        print(f'   {v:10s}: ' + ' | '.join(cells))

    print('\n== 5. Without an object and with another-class backgrounds')
    for name in names:
        ship = np.mean([100 * (variant(p, 'only_bg_b').pred == CLASSES.index('ship')).mean() for p in preds[name]])
        follow, errors = [], []
        for p in preds[name]:
            r = p[(p.variant == 'mixed_rand') & (p.bg_label != p.label)]
            f = r.pred == r.bg_label
            follow.append(100 * f.mean())
            errors.append(100 * f.sum() / max((r.pred != r.label).sum(), 1))
        print(f'   {name:12s} Only-BG-B answered "ship": {ship:.1f}% | Mixed-Rand names the background class: '
              f'{np.mean(follow):.1f}% of images ({np.mean(errors):.0f}% of errors)')

    print('\n== 6. Per class, mean of seeds')
    pc = pd.read_csv(log.ROOT / 'results' / 'per_class.csv')
    for metric, label in [('bg_gap', 'BG-Gap'), ('acc_only_bg_b', 'Only-BG-B'), ('acc_original', 'Original')]:
        t = pd.DataFrame({name: pc[pc.run_id.isin([f'{c}-s{s}' for s in SEEDS])].groupby('class')[metric].mean()
                          for name, c in MODELS.items()}).loc[CLASSES]
        print(f'-- {label}')
        print(t.round(1).to_string())

    print('\n== 7. Test BG-Gap during training (epochs tested in all seeds, mean of seeds)')
    curves = {}
    for name, c in MODELS.items():
        e = pd.concat([pd.read_csv(RUNS / f'{c}-s{s}' / 'epochs.csv') for s in SEEDS])
        by_epoch = e.dropna(subset=['test_bg_gap']).groupby('epoch')
        keep = by_epoch.test_bg_gap.count() == len(SEEDS)
        curves[f'{name} BG-Gap'] = by_epoch.test_bg_gap.mean()[keep]
        curves[f'{name} original'] = by_epoch.test_acc_original.mean()[keep]
    print(pd.DataFrame(curves).dropna().round(1).T.to_string())


if __name__ == '__main__':
    main()
