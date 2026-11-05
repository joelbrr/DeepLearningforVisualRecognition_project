"""Iteration 4 analysis: E008 (crop + flip) vs E007 (no augmentation), 3 seeds each.

    python -m src.eval.iteration4_analysis

Prints accuracy per variant, Mixed-Rand error types, per-class BG-Gap, BG-Gap by object
size, confidence, what random crops of training images contain, and learning curves.
Exploratory: written after seeing the E008 results (docs/EXPERIMENTS.md, Iteration 4).
"""
import numpy as np
import pandas as pd
import torch
from torchvision import transforms

from src.data.rival10 import CLASSES, RAW_ROOT, load_mask
from src.eval import log

RUNS = f'{log.ROOT}/results/runs/'
A, B = 'E007-rn50-ft-noaug', 'E008-rn50-ft-flipcrop'
SEEDS = [0, 1, 2]
load = lambda c, s: pd.read_csv(f'{RUNS}{c}-s{s}/predictions.csv.gz')
P = {c: [load(c, s) for s in SEEDS] for c in (A, B)}

def ms(vals):
    return f'{np.mean(vals):6.2f} ± {np.std(vals, ddof=1):.2f}'

print('== 1. Accuracy per variant (mean ± std over 3 seeds)')
for v in ['original', 'only_fg', 'no_fg', 'only_bg_b', 'only_bg_t', 'mixed_same', 'mixed_rand', 'mixed_next']:
    acc = {c: [100 * (p[p.variant == v].pred == p[p.variant == v].label).mean() for p in P[c]] for c in P}
    print(f'{v:11s} E007 {ms(acc[A])}   E008 {ms(acc[B])}   diff {np.mean(acc[B]) - np.mean(acc[A]):+.2f}')

print('\n== 2. Mixed-Rand, only images whose background is from ANOTHER class')
for c in P:
    out = []
    for p in P[c]:
        m = p[(p.variant == 'mixed_rand') & (p.bg_label != p.label)]
        out.append((100 * (m.pred == m.label).mean(), 100 * (m.pred == m.bg_label).mean(),
                    100 * ((m.pred != m.label) & (m.pred != m.bg_label)).mean(), len(m)))
    o = np.array(out)
    print(f'{c}: correct {ms(o[:, 0])}, predicts bg class {ms(o[:, 1])}, other wrong {ms(o[:, 2])}  (n={int(o[0, 3])})')
for c in P:
    out = []
    for p in P[c]:
        m = p[(p.variant == 'mixed_rand') & (p.bg_label == p.label)]
        out.append(100 * (m.pred == m.label).mean())
    print(f'{c}: Mixed-Rand with same-class bg: correct {ms(out)}')

print('\n== 3. Per-class BG-Gap (mean over seeds)')
def gap_by_class(p):
    ms_ = p[p.variant == 'mixed_same'].assign(ok=lambda d: d.pred == d.label).groupby('label').ok.mean()
    mr_ = p[p.variant == 'mixed_rand'].assign(ok=lambda d: d.pred == d.label).groupby('label').ok.mean()
    return 100 * (ms_ - mr_)
g = {c: pd.concat([gap_by_class(p) for p in P[c]], axis=1).mean(axis=1) for c in P}
t = pd.DataFrame({'E007': g[A], 'E008': g[B]}); t['diff'] = t.E008 - t.E007
t.index = CLASSES
print(t.round(1).sort_values('diff', ascending=False).to_string())

print('\n== 4. By object size (test mask area, terciles)')
ids = P[A][0].query("variant == 'original'").fg_id.unique()
area = {i: load_mask(RAW_ROOT / 'test' / 'entire_object_masks' / f'{i}.JPEG').mean() for i in ids}
q = np.quantile(list(area.values()), [1 / 3, 2 / 3])
print(f'tercile cut points: {q[0]:.2f}, {q[1]:.2f} of the image')
size = lambda a: 'small' if a < q[0] else ('medium' if a < q[1] else 'large')
for c in P:
    rows = []
    for p in P[c]:
        p = p.assign(size=p.fg_id.map(lambda i: size(area[i])), ok=lambda d: d.pred == d.label)
        acc = p.groupby(['size', 'variant']).ok.mean().unstack() * 100
        rows.append(pd.DataFrame({'only_fg': acc.only_fg, 'mixed_same': acc.mixed_same,
                                  'mixed_rand': acc.mixed_rand, 'bg_gap': acc.mixed_same - acc.mixed_rand}))
    print(c); print((sum(rows) / len(rows)).loc[['small', 'medium', 'large']].round(1).to_string())

print('\n== 5. Confidence (mean top probability)')
pcols = [f'p{k}' for k in range(10)]
for c in P:
    for v in ['original', 'mixed_same', 'mixed_rand']:
        conf = [p[p.variant == v][pcols].max(axis=1).mean() for p in P[c]]
        print(f'{c} {v:10s} {ms(conf)}')

print('\n== 6. What a random crop shows (simulated on 3,000 training masks, 10 crops each)')
split = pd.read_csv(log.ROOT / 'results' / 'rival10_split.csv').query("split == 'train'").sample(3000, random_state=0)
rrc = transforms.RandomResizedCrop(224)
torch.manual_seed(0)
obj_in_crop, obj_kept, full_area = [], [], []
for i in split.image_id:
    m = load_mask(RAW_ROOT / 'train' / 'entire_object_masks' / f'{i}.JPEG')
    full_area.append(m.mean())
    for _ in range(10):
        top, left, h, w = rrc.get_params(torch.empty(3, *m.shape), rrc.scale, rrc.ratio)
        crop = m[top:top + h, left:left + w]
        obj_in_crop.append(crop.mean())
        obj_kept.append(crop.sum() / max(m.sum(), 1))
obj_in_crop, obj_kept = np.array(obj_in_crop), np.array(obj_kept)
print(f'object share of full image: mean {np.mean(full_area):.2f}')
print(f'object share of the crop:   mean {obj_in_crop.mean():.2f}')
for th in [0.0, 0.05, 0.10]:
    print(f'crops where object covers <= {th:.0%} of the crop: {100 * (obj_in_crop <= th).mean():.1f}%')
print(f'crops keeping < 25% of the object: {100 * (obj_kept < 0.25).mean():.1f}%')

print('\n== 7. Learning curve, seed 0 (test BG-Gap per evaluated epoch)')
for c in (A, B):
    e = pd.read_csv(f'{RUNS}{c}-s0/epochs.csv').dropna(subset=['test_bg_gap'])
    print(c, ' '.join(f'{x:.1f}' for x in e.test_bg_gap))
    print('   train acc', ' '.join(f'{x:.0f}' for x in e.train_acc), '| val acc', ' '.join(f'{x:.1f}' for x in e.val_acc))
