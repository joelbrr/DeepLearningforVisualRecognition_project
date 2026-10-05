"""Audit the IN-9 test release: sizes, pairing, foreground area, example grid.

    python -m src.data.audit

Writes results/data_audit/{summary.json, fg_area_per_class.csv},
figures/{in9_variants_grid.png, fg_area_per_class.png}, and
src/data/in9_test_ids.csv (every official test image ID, used by
build_in9.py to keep test images out of our rebuilt training set).
"""
import json
import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

from src.data.in9 import CLASSES, DEFAULT_ROOT, VARIANTS, IN9Variant, load_mask

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'results' / 'data_audit'
FIGS = ROOT / 'figures'

# Reference palette (dataviz skill): one series -> slot 1, recessive ink.
SERIES, INK, INK_2, GRID, SURFACE = '#2a78d6', '#0b0b0b', '#52514e', '#e4e3df', '#fcfcfb'
LABELS = {'original': 'Original', 'only_fg': 'Only-FG', 'no_fg': 'No-FG',
          'only_bg_b': 'Only-BG-B', 'only_bg_t': 'Only-BG-T', 'mixed_same': 'Mixed-Same',
          'mixed_rand': 'Mixed-Rand', 'mixed_next': 'Mixed-Next'}


def check_structure(root):
    datasets = {v: IN9Variant(v, root) for v in VARIANTS}
    counts = {v: len(ds) for v, ds in datasets.items()}
    per_class = {v: np.bincount([s[1] for s in ds.samples]).tolist() for v, ds in datasets.items()}
    fg_ids = {v: [(s[1], s[2]) for s in ds.samples] for v, ds in datasets.items()}
    paired = [v for v in VARIANTS if fg_ids[v] == fg_ids['original']]
    shared_bg_t = len(set(fg_ids['only_bg_t']) & set(fg_ids['original']))
    return datasets, {
        'images_per_variant': counts,
        'images_per_class': per_class,
        'variants_paired_with_original_by_fg_id': paired,
        'only_bg_t_ids_shared_with_original': shared_bg_t,
    }


def fg_area(datasets, root):
    rows = [{'class': CLASSES[label], 'fg_fraction': load_mask(fg_id, label, root).mean()}
            for _, label, fg_id, _ in datasets['original'].samples]
    df = pd.DataFrame(rows)
    stats = (df.groupby('class')['fg_fraction']
             .describe(percentiles=[.1, .5, .9])[['mean', '10%', '50%', '90%']]
             .rename(columns={'10%': 'p10', '50%': 'median', '90%': 'p90'})
             .mul(100).round(1).sort_values('median'))
    return df, stats


def plot_fg_area(df, stats, path):
    order = list(stats.index)
    fig, ax = plt.subplots(figsize=(6.4, 3.6), facecolor=SURFACE)
    ax.set_facecolor(SURFACE)
    data = [100 * df.loc[df['class'] == c, 'fg_fraction'].to_numpy() for c in order]
    ax.boxplot(data, orientation='horizontal', widths=0.55, showfliers=False, patch_artist=True,
               boxprops=dict(facecolor=SERIES, edgecolor=SERIES, alpha=0.35, linewidth=1),
               medianprops=dict(color=SERIES, linewidth=2),
               whiskerprops=dict(color=INK_2, linewidth=1), capprops=dict(color=INK_2, linewidth=1))
    for i, c in enumerate(order, start=1):
        ax.text(101, i, f'{stats.loc[c, "median"]:.0f}%', va='center', ha='left', fontsize=8, color=INK_2)
    ax.set_yticks(range(1, len(order) + 1), order, fontsize=9, color=INK)
    ax.set_xlim(0, 100)
    ax.set_xlabel('Foreground area (% of image pixels, GrabCut mask)', fontsize=9, color=INK_2)
    ax.set_title('Foreground size per class, IN-9 test set (sorted by median)',
                 fontsize=10, color=INK, loc='left')
    ax.grid(axis='x', color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(colors=INK_2, length=0, labelsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=200, facecolor=SURFACE)
    plt.close(fig)


def plot_variant_grid(datasets, root, path, classes=('insect', 'fish', 'dog'), seed=0):
    """One foreground per row, shown in all 8 variants + its mask."""
    rng = np.random.default_rng(seed)
    bg_t_ids = {(s[1], s[2]) for s in datasets['only_bg_t'].samples}
    index = {v: {(s[1], s[2]): s[0] for s in ds.samples} for v, ds in datasets.items()}
    picks = []
    for name in classes:
        label = CLASSES.index(name)
        candidates = sorted(k for k in bg_t_ids if k[0] == label and k in index['original'])
        picks.append(candidates[rng.integers(len(candidates))])

    cols = VARIANTS + ['fg_mask']
    fig, axes = plt.subplots(len(picks), len(cols), figsize=(1.6 * len(cols), 1.75 * len(picks)),
                             facecolor='white')
    for r, (label, fg_id) in enumerate(picks):
        for c, col in enumerate(cols):
            ax = axes[r, c]
            if col == 'fg_mask':
                ax.imshow(load_mask(fg_id, label, root), cmap='gray')
            else:
                ax.imshow(Image.open(index[col][(label, fg_id)]))
            ax.set_xticks([]), ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(False)
            if r == 0:
                ax.set_title(LABELS.get(col, 'FG mask'), fontsize=9, color=INK)
            if c == 0:
                ax.set_ylabel(CLASSES[label], fontsize=9, color=INK)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def write_test_ids(datasets, path):
    """Every ImageNet image ID used anywhere in the official test set.

    Original/Only-FG/No-FG/Mixed-* foregrounds share the `original` IDs; all
    backgrounds (Only-BG-*, and the Mixed-Next backgrounds we can identify) come
    from the `only_bg_t` IDs (F-04, F-05).
    """
    ids = {}
    for variant, role in [('original', 'in_original'), ('only_bg_t', 'in_only_bg')]:
        for _, label, fg_id, _ in datasets[variant].samples:
            row = ids.setdefault(fg_id, {'image_id': fg_id, 'label': label,
                                         'in_original': False, 'in_only_bg': False})
            row[role] = True
    df = pd.DataFrame(sorted(ids.values(), key=lambda r: r['image_id']))
    df.to_csv(path, index=False)
    return df


def main():
    root = Path(os.environ.get('IN9_ROOT', DEFAULT_ROOT))
    OUT.mkdir(parents=True, exist_ok=True)
    FIGS.mkdir(parents=True, exist_ok=True)

    datasets, summary = check_structure(root)
    test_ids = write_test_ids(datasets, Path(__file__).with_name('in9_test_ids.csv'))
    summary['unique_test_image_ids'] = len(test_ids)
    df, stats = fg_area(datasets, root)
    summary['fg_area_overall_pct'] = {'mean': round(100 * df.fg_fraction.mean(), 1),
                                      'median': round(100 * df.fg_fraction.median(), 1)}
    stats.to_csv(OUT / 'fg_area_per_class.csv')
    (OUT / 'summary.json').write_text(json.dumps(summary, indent=2))
    plot_fg_area(df, stats, FIGS / 'fg_area_per_class.png')
    plot_variant_grid(datasets, root, FIGS / 'in9_variants_grid.png')

    print(json.dumps(summary, indent=2))
    print('\nForeground area per class (% of pixels):')
    print(stats.to_string())


if __name__ == '__main__':
    main()
