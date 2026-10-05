"""Leakage sensitivity check (D-011): metrics on seen vs unseen test images.

    python -m src.eval.leakage --dataset rival10 E004-rn50-in1k-v1-rival10 E005-... E006-...

"Seen" = the photo is an ILSVRC-2012 *training* image, so ImageNet-pretrained weights
trained on it. Only RIVAL10 has a trustworthy list: its file names are real ImageNet
names, and 197 test images come from ImageNet *val* (never trained on). The list is
the `imagenet_split` column of results/rival10_test_variants_manifest.csv. Foreground
variants are split by the object's image; Only-BG-* by the background's image (the
same image). Mixed-* backgrounds may be seen or unseen independently; not used.

IN-9 has no such list: its names are the authors' own numbering (F-06). An earlier
version of this check used IN-9 name collisions and was invalid (Iteration 0b).

Recomputed from stored predictions; writes results/leakage_check_<dataset>.csv.
"""
import argparse

import numpy as np
import pandas as pd

from src.data.variants import VARIANTS
from src.eval import log

MANIFESTS = {'rival10': log.ROOT / 'results' / 'rival10_test_variants_manifest.csv'}


def seen_ids(dataset):
    if dataset not in MANIFESTS:
        raise SystemExit(f'No trustworthy seen/unseen list for {dataset} (see F-06).')
    m = pd.read_csv(MANIFESTS[dataset])
    images = m[m['variant'] == 'original']
    return set(images.loc[images['imagenet_split'] == 'train', 'fg_id'])


def compare(values, seen_mask, rng, n_boot=2000):
    """All / unseen-only / seen-only means, and seen - unseen with an unpaired bootstrap 95% CI."""
    s, u = values[seen_mask], values[~seen_mask]
    boots = (rng.choice(s, (n_boot, len(s))).mean(1) - rng.choice(u, (n_boot, len(u))).mean(1))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {'n_seen': len(s), 'n_unseen': len(u),
            'all': 100 * values.mean(), 'unseen_only': 100 * u.mean(), 'seen_only': 100 * s.mean(),
            'all_minus_unseen': 100 * (values.mean() - u.mean()),
            'seen_minus_unseen': 100 * (s.mean() - u.mean()), 'ci_low': 100 * lo, 'ci_high': 100 * hi}


def check(run_id, seen, rng):
    p = pd.read_csv(log.ROOT / 'results' / 'runs' / run_id / 'predictions.csv.gz')
    p['correct'] = (p['pred'] == p['label']).astype(float)
    rows = []
    for v in VARIANTS:
        g = p[p['variant'] == v]
        if len(g):
            mask = g['fg_id'].isin(seen).to_numpy()
            rows.append({'run_id': run_id, 'metric': f'acc_{v}', **compare(g['correct'].to_numpy(), mask, rng)})
    same = p[p['variant'] == 'mixed_same'].set_index('fg_id')['correct']
    rand = p[p['variant'] == 'mixed_rand'].set_index('fg_id')['correct']
    per_fg_gap = (same - rand).sort_index()
    rows.append({'run_id': run_id, 'metric': 'bg_gap',
                 **compare(per_fg_gap.to_numpy(), per_fg_gap.index.isin(seen), rng)})
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--dataset', default='rival10')
    ap.add_argument('run_ids', nargs='+')
    args = ap.parse_args()
    seen = seen_ids(args.dataset)
    rng = np.random.default_rng(0)
    table = pd.DataFrame([r for run_id in args.run_ids for r in check(run_id, seen, rng)]).round(2)
    table.to_csv(log.ROOT / 'results' / f'leakage_check_{args.dataset}.csv', index=False)
    with pd.option_context('display.width', 200):
        print(table.drop(columns=['n_unseen']).to_string(index=False))


if __name__ == '__main__':
    main()
