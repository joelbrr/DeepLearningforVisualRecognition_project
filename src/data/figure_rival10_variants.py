"""Figure: RIVAL10 test images in all 8 variants, plus the object mask (like the IN-9 grid
made by src.data.audit).

    python -m src.data.figure_rival10_variants [class ...]

One row per class (default: deer, bird, truck). The image of each row is drawn at random
(seed 0) among test images whose object covers 20-50% of the image, so every variant is
easy to see. Writes a grid with all rows and a one-row version (first class).
The figures contain RIVAL10 photos, so they are written to figures/local/, which git
ignores (research-only licence).
"""
import sys

import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from PIL import Image

from src.data.rival10 import CLASSES, RAW_ROOT, VARIANTS_ROOT, load_mask
from src.eval import log

OUT = log.ROOT / 'figures' / 'local'
VARIANTS = ['original', 'only_fg', 'no_fg', 'only_bg_b', 'only_bg_t', 'mixed_same', 'mixed_rand', 'mixed_next']
TITLES = {'original': 'Original', 'only_fg': 'Only-FG', 'no_fg': 'No-FG', 'only_bg_b': 'Only-BG-B',
          'only_bg_t': 'Only-BG-T', 'mixed_same': 'Mixed-Same', 'mixed_rand': 'Mixed-Rand',
          'mixed_next': 'Mixed-Next', 'mask': 'Object mask'}


def variant_path(variant, label, fg_id, bg_id):
    name = f'fg_{fg_id}_bg_{bg_id}' if variant.startswith('mixed') else fg_id
    return VARIANTS_ROOT / variant / 'val' / f'{label:02d}_{CLASSES[label]}' / f'{name}.JPEG'


def plot(rows, manifest, path, report=False):
    """report=True draws the grid at its printed size (6.5 inches, the report's text width),
    so it can be included without scaling."""
    cols = VARIANTS + ['mask']
    size = (6.5, 0.93 * len(rows) + 0.15) if report else (1.6 * len(cols), 1.85 * len(rows))
    big, small = (7.5, 5.5) if report else (9, 7)
    fig, axes = plt.subplots(len(rows), len(cols), figsize=size, facecolor='white', squeeze=False)
    for r, fg_id in enumerate(rows):
        m = manifest[manifest.fg_id == fg_id].set_index('variant')
        for c, col in enumerate(cols):
            ax = axes[r, c]
            if col == 'mask':
                ax.imshow(load_mask(RAW_ROOT / 'test' / 'entire_object_masks' / f'{fg_id}.JPEG'), cmap='gray')
            else:
                row = m.loc[col]
                ax.imshow(Image.open(variant_path(col, int(row.label), fg_id, row.bg_id)))
                if col in ('mixed_rand', 'mixed_next'):
                    ax.set_xlabel(f"{'bg' if report else 'background'}: {CLASSES[int(row.bg_label)]}", fontsize=small, labelpad=1.5)
            ax.set_xticks([])
            ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(False)
            if r == 0:
                ax.set_title(TITLES[col], fontsize=big, pad=3)
            if c == 0:
                ax.set_ylabel(CLASSES[int(m.label.iloc[0])], fontsize=big)
    if report:
        fig.tight_layout(pad=0.2, w_pad=0.15, h_pad=0.3)
        for ext in ['pdf', 'png']:
            fig.savefig(path.with_suffix(f'.{ext}'), dpi=300, bbox_inches='tight', pad_inches=0.02)
    else:
        fig.tight_layout()
        fig.savefig(path, dpi=200)
    plt.close(fig)
    print(f'saved {path}')


def main(classes):
    manifest = pd.read_csv(VARIANTS_ROOT / 'manifest.csv')
    with_bg_t = set(manifest[manifest.variant == 'only_bg_t'].fg_id)
    originals = manifest[(manifest.variant == 'original') & manifest.fg_id.isin(with_bg_t)]
    rng = np.random.default_rng(0)
    rows = []
    for name in classes:
        ids = sorted(originals[originals.label == CLASSES.index(name)].fg_id)
        area = {i: load_mask(RAW_ROOT / 'test' / 'entire_object_masks' / f'{i}.JPEG').mean() for i in ids}
        candidates = [i for i in ids if 0.2 <= area[i] <= 0.5]
        pick = candidates[rng.integers(len(candidates))]
        print(f'{name}: {len(candidates)} candidates; picked {pick} (object area {area[pick]:.0%})')
        rows.append(pick)
    OUT.mkdir(parents=True, exist_ok=True)
    plot(rows, manifest, OUT / 'rival10_variants_grid.png')
    plot(rows[:1], manifest, OUT / 'rival10_variants_example.png')
    (OUT / 'report').mkdir(exist_ok=True)
    plot(rows, manifest, OUT / 'report' / 'variants.pdf', report=True)
    print(f'saved {OUT / "report" / "variants.pdf"} (+ .png), at printed size')


if __name__ == '__main__':
    main(sys.argv[1:] or ['deer', 'bird', 'truck'])
