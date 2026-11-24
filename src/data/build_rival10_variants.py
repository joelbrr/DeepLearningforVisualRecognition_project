"""Build IN-9-style test variants for RIVAL10 from its object masks (rules in D-015).

    python -m src.data.build_rival10_variants [--split test|val] [--out <dir>] [--seed 0]

For every image of the split:
    original     the image
    only_fg      object kept, everything else black
    no_fg        object silhouette black, background kept
    only_bg_b    object's bounding box black
    only_bg_t    background only: the largest strip outside the object's box, tiled
                 (only for images with a strip >= --strip-min of the image side)
    mixed_same   its object pasted on the only_bg_t background of another image of the same class
    mixed_rand   ... of an image whose class is drawn uniformly from all classes
    mixed_next   ... of an image of class (y + 1) mod 10
Images with an empty mask (3 test, 8 train) are dropped. Backgrounds always come
from the same split. Output follows IN-9's layout, so the
same evaluation code reads it:
    <out>/<variant>/val/<NN>_<class>/<id>.JPEG  or  .../fg_<id>_bg_<id>.JPEG
Also writes <out>/manifest.csv and results/rival10_<split>_variants_manifest.csv
(IDs and choices only, no images: the RIVAL10 licence forbids redistribution).

--split val builds the same variants from our validation images (the 'val' rows of
results/rival10_split.csv, which live in RIVAL10's train folder), only for choosing
settings without looking at the test set (D-021).

--erode N (diagnostic, D-020) shrinks the pasted object's mask by N pixels, which
removes the thin border of original background around it. It writes only the Mixed
variants, with the same object/background pairs, and leaves the repository manifest alone.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageFilter

from src.data.rival10 import (CLASSES, NUM_CLASSES, RAW_ROOT, VAL_VARIANTS_ROOT, VARIANTS_ROOT,
                              list_images, load_mask)

REPO = Path(__file__).resolve().parents[2]


def bbox(mask):
    ys, xs = np.where(mask)
    return xs.min(), ys.min(), xs.max(), ys.max()


def largest_strip(mask):
    """('left'|'right'|'top'|'bottom', thickness in px, fraction of that image side)."""
    h, w = mask.shape
    x0, y0, x1, y1 = bbox(mask)
    margins = {'left': (x0, x0 / w), 'right': (w - 1 - x1, (w - 1 - x1) / w),
               'top': (y0, y0 / h), 'bottom': (h - 1 - y1, (h - 1 - y1) / h)}
    side = max(margins, key=lambda k: margins[k][0])
    return side, *margins[side]


def tiled_background(img, mask):
    """IN-9's Only-BG-T: tile the image with its largest strip outside the object's box."""
    h, w = mask.shape
    x0, y0, x1, y1 = bbox(mask)
    side, px, _ = largest_strip(mask)
    strip = {'left': img[:, :x0], 'right': img[:, x1 + 1:],
             'top': img[:y0], 'bottom': img[y1 + 1:]}[side]
    if side in ('left', 'right'):
        return np.tile(strip, (1, -(-w // px), 1))[:, :w]
    return np.tile(strip, (-(-h // px), 1, 1))[:h]


def erode(mask, px):
    """Shrink a boolean mask by `px` pixels in every direction."""
    return np.array(Image.fromarray(mask.astype(np.uint8) * 255).filter(ImageFilter.MinFilter(2 * px + 1))) > 127


def save(arr, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr.astype(np.uint8)).save(path, quality=95)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--split', choices=['test', 'val'], default='test')
    ap.add_argument('--raw-root', default=str(RAW_ROOT))
    ap.add_argument('--out', help='default: RIVAL10_VARIANTS, or RIVAL10_VAL_VARIANTS for --split val')
    ap.add_argument('--strip-min', type=float, default=0.05)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--erode', type=int, default=0, help='shrink pasted object masks by this many pixels (Mixed only)')
    args = ap.parse_args()
    out = Path(args.out or (VAL_VARIANTS_ROOT if args.split == 'val' else VARIANTS_ROOT))
    rng = np.random.default_rng(args.seed)
    class_dirs = [f'{k:02d}_{c}' for k, c in enumerate(CLASSES)]

    if args.split == 'val':
        split = pd.read_csv(REPO / 'results' / 'rival10_split.csv')
        imgs = list_images('train', args.raw_root)
        imgs = imgs[imgs.image_id.isin(split.image_id[split.split == 'val'])].reset_index(drop=True)
    else:
        imgs = list_images(args.split, args.raw_root)
    nonempty = [load_mask(p).any() for p in imgs['mask_path']]
    print(f'{len(imgs)} {args.split} images; dropping {len(imgs) - sum(nonempty)} with an empty mask', flush=True)
    imgs = imgs[nonempty].reset_index(drop=True)
    strips = [largest_strip(load_mask(p)) for p in imgs['mask_path']]
    imgs['strip_side'] = [s[0] for s in strips]
    imgs['strip_frac'] = [s[2] for s in strips]
    imgs['bg_ok'] = imgs['strip_frac'] >= args.strip_min
    pools = {k: imgs.index[(imgs.label == k) & imgs.bg_ok].to_numpy() for k in range(NUM_CLASSES)}
    print('background pool per class:', {CLASSES[k]: len(v) for k, v in pools.items()}, flush=True)

    def pick(k, exclude):
        pool = pools[k][pools[k] != exclude]
        return int(rng.choice(pool))

    # Draw every background first (fixed order), so the choices do not depend on I/O
    choices = []
    for i, r in imgs.iterrows():
        choices.append({'mixed_same': pick(r.label, i),
                        'mixed_rand': pick(int(rng.integers(NUM_CLASSES)), i),
                        'mixed_next': pick((r.label + 1) % NUM_CLASSES, i)})

    cache = {}

    def load(i):
        if i not in cache:
            r = imgs.loc[i]
            img = np.array(Image.open(r.image_path).convert('RGB'))
            mask = load_mask(r.mask_path)
            cache[i] = (img, mask, tiled_background(img, mask) if r.bg_ok else None)
        return cache[i]

    rows = []
    for i, r in imgs.iterrows():
        img, mask, bg_t = load(i)
        d = class_dirs[r.label]
        m3 = mask[..., None]
        x0, y0, x1, y1 = bbox(mask)
        box = img.copy(); box[y0:y1 + 1, x0:x1 + 1] = 0
        simple = {'original': img, 'only_fg': img * m3, 'no_fg': img * ~m3, 'only_bg_b': box}
        if bg_t is not None:
            simple['only_bg_t'] = bg_t
        for v, arr in ({} if args.erode else simple).items():
            save(arr, out / v / 'val' / d / f'{r.image_id}.JPEG')
            rows.append({'variant': v, 'label': r.label, 'fg_id': r.image_id, 'bg_id': r.image_id,
                         'bg_label': r.label, 'imagenet_split': r.imagenet_split})
        paste = erode(mask, args.erode)[..., None] if args.erode else m3
        for v, j in choices[i].items():
            bg = load(j)[2]
            bid = imgs.loc[j, 'image_id']
            save(np.where(paste, img, bg), out / v / 'val' / d / f'fg_{r.image_id}_bg_{bid}.JPEG')
            rows.append({'variant': v, 'label': r.label, 'fg_id': r.image_id, 'bg_id': bid,
                         'bg_label': int(imgs.loc[j, 'label']), 'imagenet_split': r.imagenet_split})
        if len(cache) > 2000:
            cache.clear()
        if (i + 1) % 500 == 0 or i + 1 == len(imgs):
            print(f'  {i + 1}/{len(imgs)} images', flush=True)

    manifest = pd.DataFrame(rows)
    manifest.to_csv(out / 'manifest.csv', index=False)
    if not args.erode:
        manifest.to_csv(REPO / 'results' / f'rival10_{args.split}_variants_manifest.csv', index=False)
    (out / 'build.json').write_text(json.dumps({'split': args.split, 'seed': args.seed, 'erode': args.erode}))
    imgs.drop(columns=['image_path', 'mask_path']).to_csv(out / 'images.csv', index=False)
    print(manifest.groupby('variant').size().to_string())


if __name__ == '__main__':
    main()
