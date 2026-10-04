"""How were the 224x224 IN-9 test images made from the ImageNet originals? (D-003 steps 2 + 6)

Runs on Kaggle, on the 98 test foregrounds whose original is in ILSVRC-2012 train
(results/in9_rebuild/test_overlap.csv):

    python -m src.data.match_preprocessing \
        --imagenet-root /kaggle/input/competitions/imagenet-object-localization-challenge \
        --in9-root /kaggle/input/datasets/joeelbr/in9-backgrounds-challenge/bg_challenge \
        --out /kaggle/working/preprocessing

Stage 1 (geometry). For each image, compare the official 224x224 image with:
  - 'resize': the original resized straight to 224x224 (aspect ratio distorted);
  - 'uniform': the original resized keeping its aspect ratio so that the shorter
    side is s (s searched from 224 up), then the 224x224 window that best matches
    (template matching). Records s and whether that window is the centre crop.
Similarity is normalised cross-correlation (1 = identical up to brightness/contrast).

Stage 2 (masks). For the images that also have an ILSVRC box, map the box into
the 224 frame with the geometry found in stage 1 and run GrabCut (a) on the
224x224 image and (b) on the full-resolution original (mask mapped afterwards),
then compare both with the official mask (IoU).

Writes geometry.csv, mask_iou.csv, summary.json in --out.
"""
import argparse
import json
import os
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
SIDE = 224


def ncc(a, b):
    """Normalised cross-correlation of two equally sized images."""
    a = a.astype(np.float32).ravel(); b = b.astype(np.float32).ravel()
    a -= a.mean(); b -= b.mean()
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-8))


def best_window(img, template):
    """Best-matching template-sized window in img: (score, x, y)."""
    res = cv2.matchTemplate(img.astype(np.float32), template.astype(np.float32), cv2.TM_CCOEFF_NORMED)
    _, score, _, (x, y) = cv2.minMaxLoc(res)
    return float(score), x, y


def resize_short(img, s):
    h, w = img.shape[:2]
    k = s / min(h, w)
    size = (max(SIDE, round(w * k)), max(SIDE, round(h * k)))
    return cv2.resize(img, size, interpolation=cv2.INTER_AREA), size


def match_geometry(orig, test):
    """Compare the 'resize' hypothesis with the best 'uniform' (scale + window) one."""
    h, w = orig.shape[:2]
    out = {'width': w, 'height': h,
           'ncc_resize': ncc(cv2.resize(orig, (SIDE, SIDE), interpolation=cv2.INTER_AREA), test)}
    best = (-1, None, None, None, None)
    coarse = range(SIDE, 2 * SIDE + 1, 8)
    for s in coarse:
        img, size = resize_short(orig, s)
        score, x, y = best_window(img, test)
        if score > best[0]:
            best = (score, s, x, y, size)
    for s in range(max(SIDE, best[1] - 8), best[1] + 9):  # refine around the coarse optimum
        img, size = resize_short(orig, s)
        score, x, y = best_window(img, test)
        if score > best[0]:
            best = (score, s, x, y, size)
    score, s, x, y, (rw, rh) = best
    cx, cy = (rw - SIDE) / 2, (rh - SIDE) / 2
    out.update(ncc_uniform=score, short_side=s, offset_x=x, offset_y=y,
               centre_dx=x - cx, centre_dy=y - cy,
               centred=abs(x - cx) <= 1.5 and abs(y - cy) <= 1.5)
    # For (near-)square originals both hypotheses give the same image: count those as a tie
    if abs(out['ncc_resize'] - score) < 0.005:
        out['winner'] = 'tie'
    else:
        out['winner'] = 'resize' if out['ncc_resize'] > score else 'uniform'
    return out


def to_224(boxes, g):
    """Map original-resolution boxes into the 224 frame using the matched geometry."""
    if g['winner'] == 'resize':
        sx, sy, ox, oy = SIDE / g['width'], SIDE / g['height'], 0, 0
    else:
        k = g['short_side'] / min(g['width'], g['height'])
        sx = sy = k
        ox, oy = g['offset_x'], g['offset_y']
    return [(max(0, round(x0 * sx - ox)), max(0, round(y0 * sy - oy)),
             min(SIDE - 1, round(x1 * sx - ox)), min(SIDE - 1, round(y1 * sy - oy)))
            for x0, y0, x1, y1 in boxes]


def warp_mask_to_224(mask, g):
    m = mask.astype(np.uint8)
    if g['winner'] == 'resize':
        return cv2.resize(m, (SIDE, SIDE), interpolation=cv2.INTER_NEAREST).astype(bool)
    k = g['short_side'] / min(g['width'], g['height'])
    m = cv2.resize(m, (max(SIDE, round(g['width'] * k)), max(SIDE, round(g['height'] * k))),
                   interpolation=cv2.INTER_NEAREST)
    x, y = g['offset_x'], g['offset_y']
    return m[y:y + SIDE, x:x + SIDE].astype(bool)


def grabcut(img, boxes, iters=5):
    """GrabCut initialised from boxes: inside any box = probable FG, outside = BG."""
    init = np.full(img.shape[:2], cv2.GC_BGD, np.uint8)
    for x0, y0, x1, y1 in boxes:
        init[y0:y1 + 1, x0:x1 + 1] = cv2.GC_PR_FGD
    if (init == cv2.GC_BGD).sum() == 0:  # box covers everything: GrabCut has no background model
        return None
    bgd, fgd = np.zeros((1, 65)), np.zeros((1, 65))
    cv2.grabCut(img, init, None, bgd, fgd, iters, cv2.GC_INIT_WITH_MASK)
    return (init == cv2.GC_FGD) | (init == cv2.GC_PR_FGD)


def iou(a, b):
    return float((a & b).sum() / max((a | b).sum(), 1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--imagenet-root', required=True)
    ap.add_argument('--in9-root', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--overlap', default=str(ROOT / 'results' / 'in9_rebuild' / 'test_overlap.csv'))
    args = ap.parse_args()
    cv2.setNumThreads(1)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    train_dir = Path(args.imagenet_root) / 'ILSVRC' / 'Data' / 'CLS-LOC' / 'train'
    in9 = Path(args.in9_root)
    class_dirs = sorted(os.listdir(in9 / 'original' / 'val'))

    overlap = pd.read_csv(args.overlap)
    seen = overlap[overlap['in_original'] & overlap['in_ilsvrc_train']].reset_index(drop=True)
    loc = pd.read_csv(Path(args.imagenet_root) / 'LOC_train_solution.csv').set_index('ImageId')
    print(f'{len(seen)} test foregrounds with an ILSVRC original', flush=True)

    rows, t0 = [], time.time()
    for k, r in seen.iterrows():
        wnid = r['image_id'].split('_')[0]
        orig = cv2.imread(str(train_dir / wnid / r['ilsvrc_file']))
        test = cv2.imread(str(in9 / 'original' / 'val' / class_dirs[r['label']] / f"{r['image_id']}.JPEG"))
        rows.append({'image_id': r['image_id'], 'label': r['label'], **match_geometry(orig, test)})
        if (k + 1) % 20 == 0 or k + 1 == len(seen):
            print(f'  stage 1: {k + 1}/{len(seen)} ({time.time() - t0:.0f}s)', flush=True)
    geo = pd.DataFrame(rows)
    geo.to_csv(out / 'geometry.csv', index=False)

    mask_rows = []
    for _, g in geo.iterrows():
        file_id = seen.loc[seen.image_id == g['image_id'], 'ilsvrc_file'].iloc[0][:-5]
        if file_id not in loc.index:
            continue
        tokens = loc.loc[file_id, 'PredictionString'].split()
        wnid = file_id.split('_')[0]
        boxes = [tuple(int(v) for v in tokens[i + 1:i + 5]) for i in range(0, len(tokens), 5) if tokens[i] == wnid]
        if not boxes:
            continue
        official = np.load(in9 / 'fg_mask' / 'val' / class_dirs[g['label']] / f"{g['image_id']}.npy")
        test = cv2.imread(str(in9 / 'original' / 'val' / class_dirs[g['label']] / f"{g['image_id']}.JPEG"))
        orig = cv2.imread(str(train_dir / wnid / f'{file_id}.JPEG'))
        row = {'image_id': g['image_id'], 'n_boxes': len(boxes)}
        t = time.time(); m224 = grabcut(test, to_224(boxes, g)); row['sec_224'] = time.time() - t
        t = time.time(); mfull = grabcut(orig, boxes); row['sec_full'] = time.time() - t
        row['iou_224'] = None if m224 is None else iou(m224, official)
        row['iou_full'] = None if mfull is None else iou(warp_mask_to_224(mfull, g), official)
        box_mask = np.zeros((SIDE, SIDE), bool)
        for x0, y0, x1, y1 in to_224(boxes, g):
            box_mask[y0:y1 + 1, x0:x1 + 1] = True
        row['iou_box_only'] = iou(box_mask, official)  # baseline: the box itself as the mask
        row['official_outside_box'] = float((official & ~box_mask).sum() / max(official.sum(), 1))
        mask_rows.append(row)
    masks = pd.DataFrame(mask_rows)
    masks.to_csv(out / 'mask_iou.csv', index=False)

    good = geo[np.maximum(geo['ncc_resize'], geo['ncc_uniform']) >= 0.95]
    uni = good[good['winner'] == 'uniform']
    summary = {
        'n_images': len(geo),
        'n_matched_ncc_ge_0.95': len(good),
        'winner_counts': {k: int(v) for k, v in good['winner'].value_counts().items()},
        'uniform_centred_fraction': round(float(uni['centred'].mean()), 3) if len(uni) else None,
        'uniform_short_side_counts': {int(k): int(v) for k, v in uni['short_side'].value_counts().head(10).items()},
        'ncc_median': {'resize': round(float(geo['ncc_resize'].median()), 4),
                       'uniform': round(float(geo['ncc_uniform'].median()), 4)},
        'masks': {
            'n_images': len(masks),
            'iou_224_median': round(float(masks['iou_224'].median()), 3) if len(masks) else None,
            'iou_full_median': round(float(masks['iou_full'].median()), 3) if len(masks) else None,
            'iou_224_mean': round(float(masks['iou_224'].mean()), 3) if len(masks) else None,
            'iou_full_mean': round(float(masks['iou_full'].mean()), 3) if len(masks) else None,
            'iou_box_only_median': round(float(masks['iou_box_only'].median()), 3) if len(masks) else None,
            'official_outside_box_median': round(float(masks['official_outside_box'].median()), 3) if len(masks) else None,
            'sec_full_mean': round(float(masks['sec_full'].mean()), 3) if len(masks) else None,
            'gc_failures_224': int(masks['iou_224'].isna().sum()) if len(masks) else None,
            'gc_failures_full': int(masks['iou_full'].isna().sum()) if len(masks) else None,
        },
    }
    (out / 'summary.json').write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
