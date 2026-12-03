"""Figure: the silhouette drawn by the second output (E014, D-022) next to the real one.

    python -m src.eval.figure_silhouette [run_id]
    python -m src.eval.figure_silhouette --report    # 2 rows, 3 columns, at printed size (figures/local/report/)

Uses results/runs/<run_id>/silhouette.npz, written by src.train.train (validation images).
The second output draws on the 7 x 7 grid of the last block: for each cell, the share of
the cell covered by the object. The "real" 7 x 7 silhouette is the object mask averaged
over the same cells, which is what the second output was trained to draw.

Rows are not hand-picked. Among images whose object covers 15-70% of the image (so the
silhouette is visible), we take the image closest to the 10th, 50th, 90th and 99th
percentile of the error (mean absolute difference over the 49 cells).
The figure contains RIVAL10 photos, so it is written to figures/local/, which git ignores
(research-only licence).
"""
import sys

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from matplotlib import pyplot as plt
from PIL import Image

from src.data.rival10 import CLASSES, RAW_ROOT, load_mask
from src.eval import log

RUNS = log.ROOT / 'results' / 'runs'
OUT = log.ROOT / 'figures' / 'local'
ROWS = {'Good (10th percentile)': 10, 'Typical (median)': 50, 'Poor (90th percentile)': 90,
        'Among the worst (99th percentile)': 99}


def real_silhouette(mask):
    """Object share of each of the 7 x 7 cells, as in training (SegmentationLoss)."""
    return F.adaptive_avg_pool2d(torch.tensor(mask, dtype=torch.float32)[None, None], 7)[0, 0].numpy()


def report_figure(table, masks, real, drawn, picks):
    """Compact version for the report, drawn at its printed size (include it without scaling):
    the typical (median) and poor (90th percentile) rows; photo, real and drawn silhouette."""
    rows = {'Typical\n(median error)': picks['Typical (median)'], 'Poor\n(90th percentile)': picks['Poor (90th percentile)']}
    fig, axes = plt.subplots(len(rows), 3, figsize=(4.0, 2.9))
    for r, (name, i) in enumerate(rows.items()):
        img = np.array(Image.open(RAW_ROOT / 'train' / 'ordinary' / f'{table.image_id[i]}.JPEG').convert('RGB'))
        ax = axes[r]
        ax[0].imshow(img)
        ax[0].contour(masks[i], levels=[0.5], colors='yellow', linewidths=0.8)
        ax[0].set_ylabel(f'{name}\n{CLASSES[table.label[i]]}, error {table.error[i]:.2f}', fontsize=8)
        ax[1].imshow(real[i], cmap='gray', vmin=0, vmax=1)
        ax[2].imshow(drawn[i], cmap='gray', vmin=0, vmax=1)
        for a in ax:
            a.set_xticks([]); a.set_yticks([])
        for a in ax[1:]:  # grid lines between the 7 x 7 cells
            a.set_xticks(np.arange(-0.5, 7, 1), minor=True)
            a.set_yticks(np.arange(-0.5, 7, 1), minor=True)
            a.grid(which='minor', color='tab:blue', linewidth=0.3)
            a.tick_params(which='minor', length=0)
    for a, title in zip(axes[0], ['Photo (outlined)', 'True 7×7', 'Predicted (E014)']):
        a.set_title(title, fontsize=8)
    fig.tight_layout(pad=0.3, w_pad=0.3, h_pad=0.4)
    out = OUT / 'report'
    out.mkdir(parents=True, exist_ok=True)
    for ext in ['pdf', 'png']:
        fig.savefig(out / f'silhouettes.{ext}', dpi=300, bbox_inches='tight', pad_inches=0.02)
    print(f'written to {(out / "silhouettes.pdf").relative_to(log.ROOT)} (+ .png)')


def main(run, report=False):
    saved = np.load(RUNS / run / 'silhouette.npz')
    drawn = saved['pred'].astype(np.float32)
    split = pd.read_csv(log.ROOT / 'results' / 'rival10_split.csv').set_index('image_id')
    table = pd.DataFrame({'image_id': saved['image_id']})
    table['label'] = split.loc[table.image_id, 'label'].to_numpy()
    masks = [load_mask(RAW_ROOT / 'train' / 'entire_object_masks' / f'{i}.JPEG') for i in table.image_id]
    real = np.stack([real_silhouette(m) for m in masks])
    table['area'] = [m.mean() for m in masks]
    table['error'] = np.abs(drawn - real).reshape(len(table), -1).mean(1)
    print(f'{len(table)} validation images, mean error {table.error.mean():.3f} '
          f'(silhouette.json: {pd.read_json(RUNS / run / "silhouette.json", typ="series")["mae"]:.3f})')
    size = pd.cut(table.area, [0, 0.15, 0.4, 0.7, 1], labels=['<15%', '15-40%', '40-70%', '>70%'])
    print('mean error by object size:', table.groupby(size, observed=True).error.mean().round(3).to_dict())
    print('mean error by class:', table.groupby('label').error.mean().rename(dict(enumerate(CLASSES))).round(3).to_dict())

    candidates = table[table.area.between(0.15, 0.7)]
    picks = {name: (candidates.error - candidates.error.quantile(q / 100)).abs().idxmin() for name, q in ROWS.items()}
    if report:
        return report_figure(table, masks, real, drawn, picks)

    fig, axes = plt.subplots(len(picks), 4, figsize=(11, 2.9 * len(picks)))
    for row, (name, i) in enumerate(picks.items()):
        image_id, label = table.image_id[i], table.label[i]
        print(f'{name}: {image_id} ({CLASSES[label]}), error {table.error[i]:.3f}, object area {table.area[i]:.0%}')
        img = np.array(Image.open(RAW_ROOT / 'train' / 'ordinary' / f'{image_id}.JPEG').convert('RGB'))
        ax = axes[row]
        ax[0].imshow(img)
        ax[0].contour(masks[i], levels=[0.5], colors='yellow', linewidths=1.5)
        ax[0].set_ylabel(f'{name}\n{CLASSES[label]}, error {table.error[i]:.2f}', fontsize=9)
        ax[1].imshow(real[i], cmap='gray', vmin=0, vmax=1)
        ax[2].imshow(drawn[i], cmap='gray', vmin=0, vmax=1)
        ax[3].imshow(img)
        ax[3].imshow(drawn[i], cmap='magma', vmin=0, vmax=1, alpha=0.55, extent=(0, img.shape[1], img.shape[0], 0))
        for a in ax:
            a.set_xticks([])
            a.set_yticks([])
        for a in ax[1:3]:  # grid lines between the 7 x 7 cells
            a.set_xticks(np.arange(-0.5, 7, 1), minor=True)
            a.set_yticks(np.arange(-0.5, 7, 1), minor=True)
            a.grid(which='minor', color='tab:blue', linewidth=0.4)
            a.tick_params(which='minor', length=0)
    titles = ['Photo (yellow: real outline)', 'Real silhouette, 7 x 7\n(share of each cell that is object)',
              'Drawn by the second output', 'Drawing over the photo']
    for a, title in zip(axes[0], titles):
        a.set_title(title, fontsize=9)
    fig.suptitle(f'{run}: silhouette drawn on the 7 x 7 grid vs real (validation images; black 0, white 1)', fontsize=10)
    fig.tight_layout()
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f'silhouette_{run}.png'
    fig.savefig(path, dpi=150)
    print(f'saved {path}')


if __name__ == '__main__':
    args = [a for a in sys.argv[1:] if a != '--report']
    main(args[0] if args else 'E014-rn50-ft-seg-s0-rerun', report='--report' in sys.argv)
