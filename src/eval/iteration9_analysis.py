"""Iteration 9 analysis: masks in the architecture (E014) or the objective (E015), against
E007 (no masks) and E012 (masks in the data).

    python -m src.eval.iteration9_analysis           # main results
    python -m src.eval.iteration9_analysis search    # weight search on validation variants
    python -m src.eval.iteration9_analysis closer    # checks chosen after seeing E015

Prints test metrics per model, paired differences against E007 on the same images, how
often two models give the same answer, per-class results, Grad-CAM and silhouette quality.
Models whose runs are not there yet are skipped.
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


def weight_search():
    """Weight search on the validation variants (D-021), seed 0: the second output against the
    penalty. `python -m src.eval.iteration9_analysis search`"""
    runs = {f'{m} w{w}': f'{ALL_MODELS[m]}-w{w}-s0' for m in ['E014', 'E015'] for w in ['0.1', '1', '10']}
    wide = {}
    for name, run in runs.items():
        p = predictions(run)
        w = p.pivot_table(index='fg_id', columns='variant', values='correct')
        rand = p[p.variant == 'mixed_rand'].set_index('fg_id')
        other = rand.bg_label != rand.label  # backgrounds of another class
        w['rand_other'] = other.astype(float)
        w['rand_follow'] = ((rand.pred == rand.bg_label) & other).astype(float)
        wide[name] = w
    index = next(iter(wide.values())).index
    assert all(w.index.equals(index) for w in wide.values())

    print('== Accuracy (%) and background-following on Mixed-Rand (validation variants, seed 0)')
    for name, w in wide.items():
        o = w.rand_other == 1
        print(f'{name:9s} original {100 * w.original.mean():5.1f}  only_fg {100 * w.only_fg.mean():5.1f}  '
              f'only_bg_b {100 * w.only_bg_b.mean():5.1f}  same {100 * w.mixed_same.mean():5.1f}  '
              f'rand {100 * w.mixed_rand.mean():5.1f}  BG-Gap {100 * (w.mixed_same - w.mixed_rand).mean():4.1f} | '
              f'predicts the background class: {100 * w.rand_follow[o].mean():.1f}% of images '
              f'({100 * w.rand_follow[o].sum() / (1 - w.mixed_rand[o]).sum():.0f}% of errors)')

    print('\n== BG-Gap only on objects the model recognises alone (right on Only-FG and on Original)')
    for name, w in wide.items():
        keep = (w.only_fg == 1) & (w.original == 1)
        print(f'{name:9s} {keep.sum()} images: BG-Gap {100 * (w.mixed_same - w.mixed_rand)[keep].mean():.1f}')

    a, b = wide['E014 w0.1'], wide['E015 w0.1']
    print('\n== E015 w0.1 - E014 w0.1 (same start and batches; mean and 95% interval, points)')
    for v in ['original', 'only_fg', 'no_fg', 'only_bg_b', 'mixed_same', 'mixed_rand']:
        print(f'   {v:11s} {ci(b[v] - a[v])}')
    gap_a, gap_b = a.mixed_same - a.mixed_rand, b.mixed_same - b.mixed_rand
    keep = (a.only_fg == 1) & (a.original == 1) & (b.only_fg == 1) & (b.original == 1)
    print(f'   BG-Gap      {ci(gap_b - gap_a)}; on the {keep.sum()} objects both recognise alone: {ci((gap_b - gap_a)[keep])}')


def closer():
    """Checks chosen after seeing the E015 test result (2026-11-28), on the test variants.
    `python -m src.eval.iteration9_analysis closer`"""
    from PIL import Image
    import torch
    import torch.nn.functional as F
    from src.data.build_rival10_variants import bbox
    from src.data.rival10 import RAW_ROOT, VARIANTS_ROOT, load_mask
    from src.data.variants import VariantDataset

    preds = {name: [predictions(f'{c}-s{s}') for s in SEEDS] for name, c in MODELS.items()}
    wide = {name: [p.pivot_table(index='fg_id', columns='variant', values='correct') for p in ps]
            for name, ps in preds.items()}
    ids = wide['E007'][0].index
    masks = {i: load_mask(RAW_ROOT / 'test' / 'entire_object_masks' / f'{i}.JPEG') for i in ids}

    print('== 1. Answers with no object (% of images per predicted class, mean of seeds)')
    for v in ['only_bg_b', 'only_bg_t']:
        t = pd.DataFrame({name: pd.concat([p[p.variant == v].pred.value_counts(normalize=True) for p in ps],
                                          axis=1).mean(axis=1) * 100 for name, ps in preds.items()})
        t = t.reindex(range(len(CLASSES))).fillna(0)
        t.index = CLASSES
        print(f'-- {v}')
        print(t.round(1).to_string())

    print('\n== 2. Background-only accuracy by size of the black box (thirds of the test images), mean of seeds')
    box = pd.Series({i: (lambda b: (b[2] - b[0] + 1) * (b[3] - b[1] + 1) / m.size)(bbox(m)) for i, m in masks.items()})
    size = pd.qcut(box, 3, labels=['small box', 'medium box', 'large box'])
    print('   box share of the image:', box.groupby(size).mean().round(2).to_dict())
    for v in ['only_bg_b', 'only_bg_t']:
        t = {name: 100 * pd.concat([w[v] for w in ws], axis=1).mean(axis=1).groupby(size).mean()
             for name, ws in wide.items()}
        print(f'-- {v}')
        print(pd.DataFrame(t).T.round(1).to_string())

    print('\n== 3. BG-Gap only on objects both models recognise alone (right on Only-FG and Original)')
    for name in [m for m in MODELS if m not in ('E007', 'E012')]:
        for s in SEEDS:
            a, b = wide['E007'][s], wide[name][s]
            keep = (a.only_fg == 1) & (a.original == 1) & (b.only_fg == 1) & (b.original == 1)
            ga, gb = (a.mixed_same - a.mixed_rand)[keep], (b.mixed_same - b.mixed_rand)[keep]
            print(f'   {name} - E007, seed {s}, {keep.sum()} images: E007 {100 * ga.mean():.1f}, '
                  f'{name} {100 * gb.mean():.1f}, difference {ci((gb - ga).values)}')

    print('\n== 4. Mixed-Rand with a background of another class: answers that name the background class')
    for name, ps in preds.items():
        follow, errors = [], []
        for p in ps:
            r = p[(p.variant == 'mixed_rand') & (p.bg_label != p.label)]
            f = r.pred == r.bg_label
            follow.append(100 * f.mean())
            errors.append(100 * f.sum() / (r.pred != r.label).sum())
        print(f'   {name}: {np.mean(follow):.1f}% of images, {np.mean(errors):.0f}% of its errors')

    print('\n== 5. Grad-CAM: does the map follow the image, or is it the same blob every time? (original, seed 0)')
    for name, c in MODELS.items():
        z = np.load(RUNS / f'{c}-s0' / 'gradcam.npz')['original'].astype(np.float32)
        g = pd.read_csv(RUNS / f'{c}-s0' / 'gradcam.csv.gz')
        g = g[g.variant == 'original'].reset_index(drop=True)
        mean = (z / np.maximum(z.sum(axis=(1, 2)), 1e-12)[:, None, None]).mean(0)
        big = F.interpolate(torch.tensor(mean)[None, None], size=(224, 224), mode='bilinear',
                            align_corners=False)[0, 0].numpy()
        fixed = np.mean([(big * masks[i]).sum() / big.sum() for i in g.fg_id])
        print(f'   {name}: mask energy of its own maps {100 * g.mask_energy.mean():.1f}%, of its average map '
              f'used for every image {100 * fixed:.1f}%; similarity of each map to the average map '
              f'{spearman(z, np.repeat(mean[None], len(z), 0)):.2f}')
    centre = {}
    for i, m in masks.items():
        ys, xs = np.nonzero(m)
        centre[i] = (np.hypot(ys.mean() - m.shape[0] / 2, xs.mean() - m.shape[1] / 2)
                     / np.hypot(m.shape[0] / 2, m.shape[1] / 2) if len(xs) else 0)
    centre = pd.Series(centre)
    where = pd.qcut(centre, [0, 1 / 3, 2 / 3, 0.9, 1], labels=['central third', 'middle third', 'outer 67-90%',
                                                                'furthest 10%'])
    t = {}
    for name, c in MODELS.items():
        e = pd.concat([pd.read_csv(RUNS / f'{c}-s{s}' / 'gradcam.csv.gz').query('variant == "original"')
                       .set_index('fg_id').mask_energy for s in SEEDS], axis=1).mean(axis=1)
        t[name] = 100 * e.groupby(where.reindex(e.index)).mean()
    print('   mask energy by distance of the object from the image centre (mean of seeds):')
    print(pd.DataFrame(t).T.round(1).to_string())

    print('\n== 6. BG-Gap by how much the background colour changes from Mixed-Same to Mixed-Rand')
    colour = {}
    for v in ['mixed_same', 'mixed_rand']:
        rows = {}
        for path, _, fg, _ in VariantDataset(v, VARIANTS_ROOT).samples:
            outside = ~masks[fg]
            if outside.any():
                rows[fg] = np.asarray(Image.open(path).convert('RGB'), dtype=np.float32)[outside].mean(0)
        colour[v] = pd.DataFrame(rows).T
    d = np.sqrt(((colour['mixed_same'] - colour['mixed_rand'].loc[colour['mixed_same'].index]) ** 2).sum(axis=1))
    change = pd.qcut(d, 3, labels=['small change', 'medium change', 'large change'])
    print('   mean RGB distance of the background (0-441):', d.groupby(change).mean().round(0).to_dict())
    gaps = {name: pd.concat([w.mixed_same - w.mixed_rand for w in ws], axis=1).mean(axis=1).reindex(d.index)
            for name, ws in wide.items()}
    print((100 * pd.DataFrame(gaps).groupby(change).mean()).round(1).T.to_string())
    for name in [m for m in MODELS if m not in ('E007', 'E012')]:
        print(f'   {name} - E007: ' + ' | '.join(f'{c} {ci((gaps[name] - gaps["E007"])[change == c].values)}'
                                         for c in change.cat.categories))


if __name__ == '__main__':
    import sys
    {'search': weight_search, 'closer': closer}.get(sys.argv[1] if sys.argv[1:] else '', main)()
