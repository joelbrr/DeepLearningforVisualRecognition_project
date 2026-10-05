"""Select the images of our rebuilt IN-9 training set (D-003 step 3, rules in D-012).

Runs on Kaggle, next to the ImageNet Object Localization Challenge data:

    python -m src.data.build_in9 \
        --imagenet-root /kaggle/input/competitions/imagenet-object-localization-challenge \
        --out /kaggle/working/in9_rebuild

Inputs: ILSVRC-2012 train images, LOC_synset_mapping.txt, LOC_train_solution.csv
(boxes), src/data/in_to_in9.json (official), src/data/in9_test_ids.csv (from
src/data/audit.py).

Outputs in --out:
    selection.csv     one row per selected image: split (train/val), IN-9 label,
                      boxes, image size, largest background strip, bg_ok flag
    test_overlap.csv  every official test ID: does a file with that *name* exist in
                      ILSVRC-2012 train? (name collisions only: IN-9 names are the
                      authors' own numbering, F-06)
    summary.json      counts per class at every step, wnid-mix comparison with
                      the official test set, overlap totals
"""
import argparse
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

HERE = Path(__file__).resolve().parent
NUM_CLASSES = 9


def norm_id(image_id):
    """Official IN-9 IDs are zero-padded (n02105505_07246); ILSVRC file names are not."""
    wnid, number = image_id.split('_')
    return f'{wnid}_{int(number)}'


def wnid_to_in9(imagenet_root):
    """wnid -> IN-9 label (0..8) for the 370 mapped ImageNet classes."""
    with open(HERE / 'in_to_in9.json') as f:
        in_to_in9 = json.load(f)
    with open(Path(imagenet_root) / 'LOC_synset_mapping.txt') as f:
        synsets = [line.split()[0] for line in f]  # line order = ImageNet class index
    return {w: in_to_in9[str(i)] for i, w in enumerate(synsets) if in_to_in9[str(i)] >= 0}


def parse_boxes(prediction_string, wnid):
    """'wnid x0 y0 x1 y1 wnid x0 ...' -> [(x0, y0, x1, y1)] for the image's own wnid."""
    tokens = prediction_string.split()
    return [tuple(int(v) for v in tokens[i + 1:i + 5])
            for i in range(0, len(tokens), 5) if tokens[i] == wnid]


def load_candidates(imagenet_root, w2l):
    """ILSVRC-2012 train images of the 370 IN-9 wnids that have at least one box."""
    loc = pd.read_csv(Path(imagenet_root) / 'LOC_train_solution.csv')
    loc['wnid'] = loc['ImageId'].str.split('_').str[0]
    loc = loc[loc['wnid'].isin(w2l)].copy()
    loc['label'] = loc['wnid'].map(w2l)
    loc['boxes'] = [parse_boxes(s, w) for s, w in zip(loc['PredictionString'], loc['wnid'])]
    loc = loc[loc['boxes'].map(len) > 0]
    return loc.rename(columns={'ImageId': 'image_id'})[['image_id', 'wnid', 'label', 'boxes']]


def largest_strip(boxes, width, height):
    """Largest margin between the union of boxes and an image border, as a fraction
    of that image side. Only-BG-T tiles the background from such a strip, so a
    near-zero value means the image cannot serve as a background source."""
    x0 = min(b[0] for b in boxes); y0 = min(b[1] for b in boxes)
    x1 = max(b[2] for b in boxes); y1 = max(b[3] for b in boxes)
    return max(x0 / width, (width - 1 - x1) / width, y0 / height, (height - 1 - y1) / height)


def sample_class(cands, test_share, n, rng):
    """Draw n images, matching the official test set's mix of ImageNet wnids.

    Targets per wnid follow the test share (largest-remainder rounding); a wnid
    with too few candidates leaves a deficit that is filled at random from the
    remaining candidates of the same IN-9 class.
    """
    cands = cands.sample(frac=1, random_state=rng)
    raw = test_share * n
    target = np.floor(raw).astype(int)
    target.loc[(raw - target).sort_values(ascending=False).index[:n - target.sum()]] += 1
    picked = []
    for wnid, group in cands.groupby('wnid', sort=False):
        picked.append(group.head(int(target.get(wnid, 0))))
    picked = pd.concat(picked)
    rest = cands.drop(picked.index)
    assert len(rest) >= n - len(picked), 'not enough candidates in this class'
    picked = pd.concat([picked, rest.head(n - len(picked))])
    return picked.sample(frac=1, random_state=rng)


def total_variation(a, b):
    """Total variation distance between two discrete distributions (0 = identical, 1 = disjoint)."""
    keys = a.index.union(b.index)
    return 0.5 * (a.reindex(keys, fill_value=0) - b.reindex(keys, fill_value=0)).abs().sum()


def read_sizes(paths, workers):
    """Image (width, height) from the JPEG headers, in parallel (I/O bound on Kaggle's mount)."""
    def size(p):
        with Image.open(p) as im:
            return im.size
    out, t0 = [], time.time()
    with ThreadPoolExecutor(workers) as pool:
        for k, s in enumerate(pool.map(size, paths), 1):
            out.append(s)
            if k % 5000 == 0 or k == len(paths):
                print(f'  read {k}/{len(paths)} image sizes ({time.time() - t0:.0f}s)', flush=True)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--imagenet-root', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--test-ids', default=str(HERE / 'in9_test_ids.csv'))
    ap.add_argument('--n-train', type=int, default=5045, help='per class (as in IN-9)')
    ap.add_argument('--n-val', type=int, default=450, help='per class (as the official test)')
    ap.add_argument('--strip-min', type=float, default=0.05,
                    help='minimum background strip for an image to serve as a background (F-13)')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--workers', type=int, default=32)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    train_dir = Path(args.imagenet_root) / 'ILSVRC' / 'Data' / 'CLS-LOC' / 'train'

    print('1/5 candidates: IN-9 wnids with an ILSVRC box', flush=True)
    w2l = wnid_to_in9(args.imagenet_root)
    assert len(w2l) == 370, len(w2l)
    cands = load_candidates(args.imagenet_root, w2l)
    summary = {'args': vars(args), 'per_class': {k: {} for k in range(NUM_CLASSES)}}
    for k, n in cands.groupby('label').size().items():
        summary['per_class'][k]['boxed_candidates'] = int(n)

    print('2/5 exact overlap between the official test set and ILSVRC-2012 train', flush=True)
    test = pd.read_csv(args.test_ids)
    test['norm_id'] = test['image_id'].map(norm_id)
    on_disk = {}
    for k, wnid in enumerate(sorted(set(test['image_id'].str.split('_').str[0])), 1):
        for f in os.listdir(train_dir / wnid):
            on_disk[norm_id(f[:-5])] = f
        if k % 50 == 0:
            print(f'  listed {k} class folders', flush=True)
    boxed_norm = set(cands['image_id'].map(norm_id))
    test['ilsvrc_file'] = test['norm_id'].map(on_disk)
    test['in_ilsvrc_train'] = test['ilsvrc_file'].notna()
    test['has_ilsvrc_box'] = test['norm_id'].isin(boxed_norm)
    test.to_csv(out / 'test_overlap.csv', index=False)
    summary['test_overlap'] = {
        'test_ids': len(test),
        'in_ilsvrc_train': int(test['in_ilsvrc_train'].sum()),
        'in_ilsvrc_train_original': int(test.loc[test.in_original, 'in_ilsvrc_train'].sum()),
        'in_ilsvrc_train_only_bg': int(test.loc[test.in_only_bg, 'in_ilsvrc_train'].sum()),
        'has_ilsvrc_box': int(test['has_ilsvrc_box'].sum()),
    }
    print('  ', summary['test_overlap'], flush=True)

    print('3/5 exclude every official test image', flush=True)
    test_norm = set(test['norm_id'])
    cands = cands[~cands['image_id'].map(norm_id).isin(test_norm)]
    for k, n in cands.groupby('label').size().items():
        summary['per_class'][k]['after_excluding_test'] = int(n)

    print('4/5 sample per class, matching the test set wnid mix', flush=True)
    test_wnid = test[test.in_original].assign(wnid=lambda d: d['image_id'].str.split('_').str[0])
    n_total = args.n_train + args.n_val
    picked = []
    for k in range(NUM_CLASSES):
        share = test_wnid[test_wnid.label == k]['wnid'].value_counts(normalize=True)
        cls = sample_class(cands[cands.label == k], share, n_total, rng)
        cls['split'] = ['train'] * args.n_train + ['val'] * args.n_val
        picked.append(cls)
        pool_share = cands[cands.label == k]['wnid'].value_counts(normalize=True)
        sel_share = cls['wnid'].value_counts(normalize=True)
        summary['per_class'][k].update({
            'selected_train': args.n_train, 'selected_val': args.n_val,
            'wnids_in_test': int(len(share)), 'wnids_selected': int(cls['wnid'].nunique()),
            'tv_distance_pool_vs_test': round(total_variation(pool_share, share), 3),
            'tv_distance_selection_vs_test': round(total_variation(sel_share, share), 3),
        })
    sel = pd.concat(picked, ignore_index=True)
    assert not sel['image_id'].map(norm_id).isin(test_norm).any(), 'test image in the selection'
    assert sel['image_id'].is_unique

    print('5/5 image sizes and background strips', flush=True)
    paths = [train_dir / w / f'{i}.JPEG' for w, i in zip(sel['wnid'], sel['image_id'])]
    sel['width'], sel['height'] = zip(*read_sizes(paths, args.workers))
    sel['n_boxes'] = sel['boxes'].map(len)
    sel['bg_strip'] = [largest_strip(b, w, h) for b, w, h in zip(sel['boxes'], sel['width'], sel['height'])]
    sel['bg_ok'] = sel['bg_strip'] >= args.strip_min
    sel['boxes'] = sel['boxes'].map(lambda bs: ' '.join(','.join(map(str, b)) for b in bs))
    for k, g in sel.groupby('label'):
        summary['per_class'][k]['bg_ok_fraction'] = round(float(g['bg_ok'].mean()), 3)
    sel[['image_id', 'wnid', 'label', 'split', 'width', 'height', 'n_boxes', 'boxes', 'bg_strip', 'bg_ok']] \
        .to_csv(out / 'selection.csv', index=False)

    summary['totals'] = {'train': int((sel.split == 'train').sum()), 'val': int((sel.split == 'val').sum()),
                         'bg_ok_fraction': round(float(sel['bg_ok'].mean()), 3)}
    (out / 'summary.json').write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary['totals'], indent=2))
    print(pd.DataFrame(summary['per_class']).T.to_string())


if __name__ == '__main__':
    main()
