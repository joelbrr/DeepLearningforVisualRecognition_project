"""Leakage sensitivity check (D-011): metrics on seen vs unseen test images.

    python -m src.eval.leakage E001-rn50-in1k-v1 E002-rn18-in1k-v1 E003-rn50-in1k-v2

"Seen" = the image is in ILSVRC-2012 train, so ImageNet-pretrained weights trained
on it (results/in9_rebuild/test_overlap.csv, written by src/data/build_in9.py).
Foreground variants are split by foreground ID; Only-BG-* by background ID.
Mixed-* backgrounds may also be seen, but for Mixed-Same/Rand their identity is
unknown (F-04), so they are not used for the split.

Recomputed from stored predictions; writes results/leakage_check.csv.

Caveat (2026-10-04): test_overlap.csv matches by file name, and IN-9 names turned out
to be the authors' own numbering (F-06), so its 'seen' set is meaningless. Point
OVERLAP_CSV at a content-based match list before trusting this check.
"""
import sys

import numpy as np
import pandas as pd

from src.data.in9 import VARIANTS
from src.eval import log

OVERLAP_CSV = log.ROOT / 'results' / 'in9_rebuild' / 'test_overlap.csv'
OUT_CSV = log.ROOT / 'results' / 'leakage_check.csv'
BG_VARIANTS = {'only_bg_b', 'only_bg_t'}


def seen_ids():
    o = pd.read_csv(OVERLAP_CSV)
    seen = o[o['in_ilsvrc_train']]
    return set(seen[seen['in_original']]['image_id']), set(seen[seen['in_only_bg']]['image_id'])


def compare(values, seen_mask, rng, n_boot=2000):
    """All / unseen-only / seen-only means, and seen - unseen with an unpaired bootstrap 95% CI."""
    s, u = values[seen_mask], values[~seen_mask]
    boots = (rng.choice(s, (n_boot, len(s))).mean(1) - rng.choice(u, (n_boot, len(u))).mean(1))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {'n_seen': len(s), 'n_unseen': len(u),
            'all': 100 * values.mean(), 'unseen_only': 100 * u.mean(), 'seen_only': 100 * s.mean(),
            'all_minus_unseen': 100 * (values.mean() - u.mean()),
            'seen_minus_unseen': 100 * (s.mean() - u.mean()), 'ci_low': 100 * lo, 'ci_high': 100 * hi}


def check(run_id, seen_fg, seen_bg, rng):
    p = pd.read_csv(log.ROOT / 'results' / 'runs' / run_id / 'predictions.csv.gz')
    p['correct'] = (p['pred'] == p['label']).astype(float)
    rows = []
    for v in VARIANTS:
        g = p[p['variant'] == v]
        seen = g['fg_id'].isin(seen_bg if v in BG_VARIANTS else seen_fg).to_numpy()
        rows.append({'run_id': run_id, 'metric': f'acc_{v}', **compare(g['correct'].to_numpy(), seen, rng)})
    same = p[p['variant'] == 'mixed_same'].set_index('fg_id')['correct']
    rand = p[p['variant'] == 'mixed_rand'].set_index('fg_id')['correct']
    per_fg_gap = (same - rand).sort_index()
    rows.append({'run_id': run_id, 'metric': 'bg_gap',
                 **compare(per_fg_gap.to_numpy(), per_fg_gap.index.isin(seen_fg), rng)})
    return rows


def main(run_ids):
    seen_fg, seen_bg = seen_ids()
    rng = np.random.default_rng(0)
    table = pd.DataFrame([r for run_id in run_ids for r in check(run_id, seen_fg, seen_bg, rng)]).round(2)
    table.to_csv(OUT_CSV, index=False)
    with pd.option_context('display.width', 200):
        print(table.drop(columns=['n_unseen']).to_string(index=False))


if __name__ == '__main__':
    main(sys.argv[1:])
