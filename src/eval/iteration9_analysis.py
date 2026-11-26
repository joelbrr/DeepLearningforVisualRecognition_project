"""Iteration 9 analysis: masks in the architecture (E014) or the objective (E015), against
E007 (no masks) and E012 (masks in the data).

    python -m src.eval.iteration9_analysis

Prints test metrics per model, paired differences against E007 on the same images, how
often two models give the same answer, per-class results, Grad-CAM and silhouette quality.
Models whose runs are not there yet (e.g. E015) are skipped.
"""
import json

import numpy as np
import pandas as pd

from src.data.rival10 import CLASSES
from src.eval import log
from src.eval.iteration8_analysis import ci, spearman

RUNS = log.ROOT / 'results' / 'runs'
ALL_MODELS = {'E007': 'E007-rn50-ft-noaug', 'E012': 'E012-rn50-ft-bgrand',
              'E014': 'E014-rn50-ft-seg', 'E015': 'E015-rn50-ft-rrr'}
SEEDS = [0, 1, 2]
METRICS = ['acc_original', 'acc_only_fg', 'acc_no_fg', 'acc_only_bg_b', 'acc_only_bg_t',
           'acc_mixed_same', 'acc_mixed_rand', 'acc_mixed_next', 'bg_gap', 'mn_bg_pred_rate', 'mask_energy']
MODELS = {k: v for k, v in ALL_MODELS.items() if (RUNS / f'{v}-s0' / 'metrics.json').exists()}


def predictions(run):
    p = pd.read_csv(RUNS / run / 'predictions.csv.gz')
    p['correct'] = (p.pred == p.label).astype(float)
    return p


def variant(p, v):
    return p[p.variant == v].reset_index(drop=True)


def image_gap(p):
    """Per-image BG-Gap: right on Mixed-Same minus right on Mixed-Rand (same object)."""
    same, rand = variant(p, 'mixed_same'), variant(p, 'mixed_rand')
    assert (same.fg_id == rand.fg_id).all()
    return same.correct.values - rand.correct.values


def main():
    runs = pd.read_csv(log.ROOT / 'results' / 'experiments.csv')
    preds = {name: [predictions(f'{c}-s{s}') for s in SEEDS] for name, c in MODELS.items()}
    others = [m for m in MODELS if m != 'E007']

    print('== 1. Test metrics, mean ± std over 3 seeds')
    rows = {}
    for name, c in MODELS.items():
        r = runs[(runs.condition == c) & (runs.dataset == 'rival10') & (runs.test_erode == 0)]
        assert sorted(r.seed) == SEEDS, (c, r.seed.tolist())
        rows[name] = [f'{r[m].mean():.1f} ± {r[m].std():.1f}' for m in METRICS]
    print(pd.DataFrame(rows, index=METRICS).to_string())

    print('\n== 2. Difference with E007, same seed, same images (mean and 95% interval, points)')
    for name in others:
        print(f'-- {name} - E007')
        for v in ['original', 'only_bg_b', 'mixed_rand']:
            cells = [ci(variant(preds[name][s], v).correct.values - variant(preds['E007'][s], v).correct.values)
                     for s in SEEDS]
            print(f'   {v:11s}', ' | '.join(cells))
        cells = [ci(image_gap(preds[name][s]) - image_gap(preds['E007'][s])) for s in SEEDS]
        print(f'   {"BG-Gap":11s}', ' | '.join(cells))
        pooled = np.mean([image_gap(preds[name][s]) - image_gap(preds['E007'][s]) for s in SEEDS], axis=0)
        print(f'   BG-Gap, average of the 3 seeds per image: {ci(pooled)}')

    print('\n== 3. How often do two models give the same answer? (% of images)')
    pairs = [('E007', 0, 'E007', 1, 'seed change'), ('E007', 0, 'E007', 2, 'seed change')]
    pairs += [(name, s, 'E007', s, 'same seed') for name in others for s in SEEDS]
    for v in ['original', 'only_bg_b', 'mixed_rand']:
        print(f'-- {v}')
        for a, sa, b, sb, note in pairs:
            pa, pb = variant(preds[a][sa], v), variant(preds[b][sb], v)
            same = 100 * (pa.pred == pb.pred).mean()
            wrong_a, wrong_b = pa.correct == 0, pb.correct == 0
            shared = 100 * (wrong_a & wrong_b).sum() / max(wrong_b.sum(), 1)
            print(f'   {a}-s{sa} vs {b}-s{sb} ({note}): same answer {same:.1f}%, '
                  f'{b}-s{sb} errors also made by {a}-s{sa}: {shared:.0f}%')

    print('\n== 4. Per class, mean of seeds')
    for metric, label in [('bg_gap', 'BG-Gap'), ('acc_only_bg_b', 'Only-BG-B'), ('acc_original', 'Original')]:
        pc = pd.read_csv(log.ROOT / 'results' / 'per_class.csv')
        t = {}
        for name, c in MODELS.items():
            ids = [f'{c}-s{s}' for s in SEEDS]
            t[name] = pc[pc.run_id.isin(ids)].groupby('class')[metric].mean()
        t = pd.DataFrame(t).loc[CLASSES]
        for name in others:
            t[f'{name} - E007'] = t[name] - t.E007
        print(f'-- {label}')
        print(t.round(1).to_string())

    print('\n== 5. Grad-CAM (correct class, layer4)')
    maps = {name: [np.load(RUNS / f'{c}-s{s}' / 'gradcam.npz') for s in SEEDS] for name, c in MODELS.items()}
    for v in ['original', 'mixed_rand']:
        cells = []
        for name, c in MODELS.items():
            e = [json.loads((RUNS / f'{c}-s{s}' / 'gradcam.json').read_text())['summary'][v]['mask_energy']
                 for s in SEEDS]
            cells.append(f'{name} {np.mean(e):.1f} ± {np.std(e, ddof=1):.1f}')
        print(f'mask energy, {v:10s}: ' + ' | '.join(cells))
    print('map similarity (mean rank correlation of 7 x 7 maps, original images):')
    print(f'   E007 seed 0 vs seed 1:  {spearman(maps["E007"][0]["original"], maps["E007"][1]["original"]):.2f}')
    for name in others:
        print(f'   {name} seed 0 vs seed 1:  {spearman(maps[name][0]["original"], maps[name][1]["original"]):.2f}')
        sims = [spearman(maps[name][s]['original'], maps['E007'][s]['original']) for s in SEEDS]
        print(f'   {name} vs E007 (same seed): ' + ', '.join(f'{x:.2f}' for x in sims))

    if 'E014' in MODELS:
        print('\n== 6. Silhouette quality of the second output (validation images)')
        for s in SEEDS:
            q = json.loads((RUNS / f'{MODELS["E014"]}-s{s}' / 'silhouette.json').read_text())
            print(f'   seed {s}: error {q["mae"]:.3f} (always guessing the average share: {q["mae_average_guess"]:.3f})')

    print('\n== 7. Test BG-Gap during training (epochs where all models were tested, mean of seeds)')
    curves = {}
    for name, c in MODELS.items():
        e = pd.concat([pd.read_csv(RUNS / f'{c}-s{s}' / 'epochs.csv') for s in SEEDS])
        by_epoch = e.dropna(subset=['test_bg_gap']).groupby('epoch').test_bg_gap
        curves[name] = by_epoch.mean()[by_epoch.count() == len(SEEDS)]
    print(pd.DataFrame(curves).dropna().round(1).T.to_string())


if __name__ == '__main__':
    main()
