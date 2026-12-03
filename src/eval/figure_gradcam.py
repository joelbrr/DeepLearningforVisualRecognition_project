"""Figure: Grad-CAM maps of E007 (baseline) and E012 (random backgrounds) on original test images.

    python -m src.eval.figure_gradcam             # E007 and E012 (Iteration 8)
    python -m src.eval.figure_gradcam --e015      # adds E015 (gradient penalty), two extra rows
    python -m src.eval.figure_gradcam --report    # rows 2-3, E007/E012, at printed size (figures/local/report/)

Uses the seed-0 maps saved by src.eval.gradcam. Only images that E007 and E012 classify
correctly. Each row is drawn at random (seed 0) from a fixed rule, so the examples are
not hand-picked:
    1. both on the object:  both models put >= 80% of the map on the object (object area 20-50%)
    2. E007 on background:  among the 5% of images with the largest E012 - E007 difference
                            (object area >= 15%, so the object is clearly visible)
    3. typical:             difference within 1 point of the median difference
With --e015 (rows 1-3 stay the same images):
    4. object off centre:   all three models right; object area 10-40%; among the 10% of
                            images whose object centre is furthest from the image centre
    5. average map:         each model's map averaged over all test images (no photo), with
                            how similar each single map is to that average (D-020, E015 checks)
The figure contains RIVAL10 photos, so it is written to figures/local/, which git ignores
(research-only licence).
"""
import argparse

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from matplotlib import pyplot as plt
from PIL import Image

from src.data.rival10 import CLASSES, RAW_ROOT, VARIANTS_ROOT, load_mask
from src.eval import log
from src.eval.iteration8_analysis import spearman

RUNS = log.ROOT / 'results' / 'runs'
MODELS = {'E007 (baseline)': 'E007-rn50-ft-noaug-s0', 'E012 (random backgrounds)': 'E012-rn50-ft-bgrand-s0'}
E015 = {'E015 (gradient penalty)': 'E015-rn50-ft-rrr-s0'}
OUT = log.ROOT / 'figures' / 'local'


def load(run):
    table = pd.read_csv(RUNS / run / 'gradcam.csv.gz')
    keep = (table.variant == 'original').to_numpy()
    return table[keep].reset_index(drop=True), np.load(RUNS / run / 'gradcam.npz')['original'].astype(np.float32)


def upsample(small):
    big = F.interpolate(torch.tensor(small, dtype=torch.float32)[None, None], size=(224, 224),
                        mode='bilinear', align_corners=False)[0, 0].numpy()
    return big / big.max() if big.max() > 0 else big


def off_centre(fg_ids):
    """Distance of each object's centre from the image centre, as a share of the half-diagonal."""
    out = []
    for fg in fg_ids:
        m = load_mask(RAW_ROOT / 'test' / 'entire_object_masks' / f'{fg}.JPEG')
        ys, xs = np.nonzero(m)
        h, w = m.shape
        out.append(np.hypot(ys.mean() - h / 2, xs.mean() - w / 2) / np.hypot(h / 2, w / 2) if len(xs) else 0)
    return pd.Series(out)


def report_figure(loaded, picks, rules):
    """Compact version for the report, drawn at its printed size (include it without scaling):
    rows 2 and 3 of the rule list, E007 and E012 only, 8-point text."""
    rows = {'Large difference\n(top 5%)': picks['E007 looks more at the background'],
            'Typical image': picks['Typical image']}
    models = {'Baseline (E007)': loaded['E007 (baseline)'], 'Random backgrounds (E012)': loaded['E012 (random backgrounds)']}
    t7 = loaded['E007 (baseline)'][0]
    titles = ['Photo (object outlined)'] + list(models)
    fig, axes = plt.subplots(len(rows), 3, figsize=(4.6, 3.25))
    for r, (name, i) in enumerate(rows.items()):
        fg_id, label = t7.fg_id[i], t7.label[i]
        img = np.array(Image.open(VARIANTS_ROOT / 'original' / 'val' / f'{label:02d}_{CLASSES[label]}' / f'{fg_id}.JPEG'))
        mask = load_mask(RAW_ROOT / 'test' / 'entire_object_masks' / f'{fg_id}.JPEG')
        for c, ax in enumerate(axes[r]):
            ax.imshow(img)
            if c > 0:
                table, maps = list(models.values())[c - 1]
                ax.imshow(upsample(maps[i]), cmap='jet', alpha=0.45, vmin=0, vmax=1)
                ax.text(0.03, 0.04, f'{100 * table.mask_energy[i]:.0f}% on object', transform=ax.transAxes,
                        fontsize=7, va='bottom', bbox=dict(boxstyle='round,pad=0.2', fc='white', ec='none', alpha=0.85))
            ax.contour(mask, levels=[0.5], colors='white', linewidths=0.8)
            ax.set_xticks([]); ax.set_yticks([])
            if r == 0:
                ax.set_title(titles[c], fontsize=8)
        axes[r, 0].set_ylabel(f'{name}\n{CLASSES[label]}', fontsize=8)
    fig.tight_layout(pad=0.3, w_pad=0.3, h_pad=0.4)
    out = OUT / 'report'
    out.mkdir(parents=True, exist_ok=True)
    for ext in ['pdf', 'png']:
        fig.savefig(out / f'gradcam.{ext}', dpi=300, bbox_inches='tight', pad_inches=0.02)
    print(f'written to {(out / "gradcam.pdf").relative_to(log.ROOT)} (+ .png)')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--e015', action='store_true', help='add E015 and rows 4-5')
    ap.add_argument('--report', action='store_true', help='compact E007/E012 version at printed size')
    args = ap.parse_args()
    models = {**MODELS, **E015} if args.e015 else MODELS
    loaded = {name: load(run) for name, run in models.items()}
    (t7, _), (t12, _) = loaded['E007 (baseline)'], loaded['E012 (random backgrounds)']
    for table, _ in loaded.values():
        assert (table.fg_id == t7.fg_id).all()
    ok = (t7.pred == t7.label) & (t12.pred == t12.label)
    diff = t12.mask_energy - t7.mask_energy
    rules = {
        'Both look at the object': ok & (t7.mask_energy >= 0.8) & (t12.mask_energy >= 0.8) & t7.object_area.between(0.2, 0.5),
        'E007 looks more at the background': ok & (diff >= diff[ok].quantile(0.95)) & (t7.object_area >= 0.15),
        'Typical image': ok & ((diff - diff[ok].median()).abs() <= 0.01) & (t7.object_area >= 0.15),
    }
    if args.e015:
        all_ok = ok & np.logical_and.reduce([t.pred == t.label for t, _ in loaded.values()])
        cand = all_ok & t7.object_area.between(0.1, 0.4)
        dist = pd.Series(np.nan, index=t7.index)
        dist[cand] = off_centre(t7.fg_id[cand]).to_numpy()
        rules['Object off centre'] = cand & (dist >= dist[cand].quantile(0.9))
    rng = np.random.default_rng(0)
    picks = {name: int(rng.choice(np.flatnonzero(rule))) for name, rule in rules.items()}
    for name, i in picks.items():
        print(f'{name}: {rules[name].sum()} candidates; picked {t7.fg_id[i]} ({CLASSES[t7.label[i]]})')
    if args.report:
        return report_figure(loaded, picks, rules)

    n_rows = len(picks) + (1 if args.e015 else 0)
    fig, axes = plt.subplots(n_rows, len(models) + 1, figsize=(3 * (len(models) + 1), 3.1 * n_rows))
    for row, (name, i) in enumerate(picks.items()):
        fg_id, label = t7.fg_id[i], t7.label[i]
        img = np.array(Image.open(VARIANTS_ROOT / 'original' / 'val' / f'{label:02d}_{CLASSES[label]}' / f'{fg_id}.JPEG'))
        mask = load_mask(RAW_ROOT / 'test' / 'entire_object_masks' / f'{fg_id}.JPEG')
        panels = [('Photo (object outlined)', None, None, True)] + [
            (model, maps[i], table.mask_energy[i], table.pred[i] == table.label[i])
            for model, (table, maps) in loaded.items()]
        for col, (title, small, energy, right) in enumerate(panels):
            ax = axes[row, col]
            ax.imshow(img)
            if small is not None:
                ax.imshow(upsample(small), cmap='jet', alpha=0.45, vmin=0, vmax=1)
                title = f'{title}\n{100 * energy:.0f}% of the map on the object' + ('' if right else ' (wrong answer)')
            ax.contour(mask, levels=[0.5], colors='white', linewidths=1.2)
            ax.set_title(title, fontsize=9)
            ax.set_xticks([]); ax.set_yticks([])
        axes[row, 0].set_ylabel(f'{name}\n{CLASSES[label]}, object {100 * t7.object_area[i]:.0f}% of image', fontsize=9)
    if args.e015:
        row = axes[-1]
        row[0].axis('off')
        row[0].text(0.5, 0.5, f'Average map over all\n{len(t7):,} test images\n\nsimilarity = how much each\n'
                    'single map looks like\nthis average (rank correlation)', ha='center', va='center', fontsize=9)
        for ax, (model, (table, maps)) in zip(row[1:], loaded.items()):
            norm = maps / np.maximum(maps.sum(axis=(1, 2)), 1e-12)[:, None, None]
            mean = norm.mean(0)
            sim = spearman(maps, np.repeat(mean[None], len(maps), 0))
            ax.imshow(np.full((224, 224, 3), 0.85))
            ax.imshow(upsample(mean), cmap='jet', alpha=0.45, vmin=0, vmax=1)
            ax.set_title(f'{model}\nsimilarity {sim:.2f}', fontsize=9)
            ax.set_xticks([]); ax.set_yticks([])
    fig.tight_layout()
    OUT.mkdir(parents=True, exist_ok=True)
    name = 'gradcam_examples_e015' if args.e015 else 'gradcam_examples'
    for ext in ['png', 'pdf']:
        fig.savefig(OUT / f'{name}.{ext}', dpi=200, bbox_inches='tight')
    print(f'written to {(OUT / f"{name}.png").relative_to(log.ROOT)} (+ .pdf)')


if __name__ == '__main__':
    main()
