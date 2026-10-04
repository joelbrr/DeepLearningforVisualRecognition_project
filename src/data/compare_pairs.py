"""Are IN-9 test images and the ILSVRC files with the same ID the same photo? (D-003 step 2)

The template search in match_preprocessing.py found no match for any simple
preprocessing (2026-10-04). Two explanations remain:
  H1  same photo, cropped in a way that search did not cover;
  H2  different photo: the same ID names different images in full ImageNet and ILSVRC.
SIFT matching separates them: the same photo yields many geometrically consistent
matches under any crop/scale; different photos yield almost none. For matches, the
fitted affine transform also recovers the crop used to make the 224x224 image.

    python -m src.data.compare_pairs \
        --imagenet-root /kaggle/input/competitions/imagenet-object-localization-challenge \
        --in9-root /kaggle/input/datasets/joeelbr/in9-backgrounds-challenge/bg_challenge \
        --out /kaggle/working/pairs

Writes pairs.csv, pairs_montage.jpg (test image | ILSVRC file with its box in green
and, if matched, the recovered crop in red) and summary.json in --out.
"""
import argparse
import json
import os
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
SIDE = 224
MIN_INLIERS = 15  # SIFT + RANSAC: different photos rarely reach this


def match(test, orig, sift, matcher):
    """Affine transform original -> test from SIFT matches; inlier count says 'same photo?'."""
    up = cv2.resize(test, (2 * SIDE, 2 * SIDE), interpolation=cv2.INTER_CUBIC)  # more keypoints
    kt, dt = sift.detectAndCompute(cv2.cvtColor(up, cv2.COLOR_BGR2GRAY), None)
    ko, do = sift.detectAndCompute(cv2.cvtColor(orig, cv2.COLOR_BGR2GRAY), None)
    out = {'kp_test': len(kt), 'kp_orig': len(ko), 'good_matches': 0, 'inliers': 0}
    if dt is None or do is None or len(kt) < 3 or len(ko) < 3:
        return out, None
    pairs = matcher.knnMatch(do, dt, k=2)
    good = [m for m, n in (p for p in pairs if len(p) == 2) if m.distance < 0.75 * n.distance]
    out['good_matches'] = len(good)
    if len(good) < 3:
        return out, None
    src = np.float32([ko[m.queryIdx].pt for m in good])
    dst = np.float32([kt[m.trainIdx].pt for m in good]) / 2  # back to 224 coordinates
    A, inl = cv2.estimateAffine2D(src, dst, method=cv2.RANSAC, ransacReprojThreshold=2.0)
    if A is None:
        return out, None
    out['inliers'] = int(inl.sum())
    return out, A


def crop_from_affine(A, w, h):
    """Region of the original that maps onto the 224x224 frame, and the scales used."""
    Ainv = cv2.invertAffineTransform(A)
    corners = np.float32([[0, 0], [SIDE, 0], [0, SIDE], [SIDE, SIDE]])
    pts = corners @ Ainv[:, :2].T + Ainv[:, 2]
    x0, y0 = pts.min(0); x1, y1 = pts.max(0)
    sx, sy = np.hypot(A[0, 0], A[1, 0]), np.hypot(A[0, 1], A[1, 1])
    return {'scale_x': sx, 'scale_y': sy, 'anisotropy': sx / sy,
            'rotation_deg': float(np.degrees(np.arctan2(A[1, 0], A[0, 0]))),
            'crop_x0': x0 / w, 'crop_y0': y0 / h, 'crop_x1': x1 / w, 'crop_y1': y1 / h,
            'crop_aspect': (x1 - x0) / max(y1 - y0, 1e-6)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--imagenet-root', required=True)
    ap.add_argument('--in9-root', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--overlap', default=str(ROOT / 'results' / 'in9_rebuild' / 'test_overlap.csv'))
    ap.add_argument('--montage-pairs', type=int, default=16)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    train_dir = Path(args.imagenet_root) / 'ILSVRC' / 'Data' / 'CLS-LOC' / 'train'
    in9 = Path(args.in9_root)
    class_dirs = sorted(os.listdir(in9 / 'original' / 'val'))
    overlap = pd.read_csv(args.overlap)
    seen = overlap[overlap['in_original'] & overlap['in_ilsvrc_train']].reset_index(drop=True)
    loc = pd.read_csv(Path(args.imagenet_root) / 'LOC_train_solution.csv').set_index('ImageId')

    sift, matcher = cv2.SIFT_create(), cv2.BFMatcher(cv2.NORM_L2)
    rows, panels = [], []
    for k, r in seen.iterrows():
        wnid = r['image_id'].split('_')[0]
        orig = cv2.imread(str(train_dir / wnid / r['ilsvrc_file']))
        test = cv2.imread(str(in9 / 'original' / 'val' / class_dirs[r['label']] / f"{r['image_id']}.JPEG"))
        h, w = orig.shape[:2]
        res, A = match(test, orig, sift, matcher)
        row = {'image_id': r['image_id'], 'ilsvrc_file': r['ilsvrc_file'], 'width': w, 'height': h, **res}
        row['same_photo'] = row['inliers'] >= MIN_INLIERS
        if row['same_photo']:
            row.update(crop_from_affine(A, w, h))
        rows.append(row)
        panels.append((row, test, orig, A))
        if (k + 1) % 20 == 0 or k + 1 == len(seen):
            print(f'  {k + 1}/{len(seen)} pairs', flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(out / 'pairs.csv', index=False)

    # Montage: the pairs with most and fewest inliers, so both outcomes are visible
    order = sorted(panels, key=lambda p: -p[0]['inliers'])
    half = args.montage_pairs // 2
    chosen = order[:half] + order[-half:] if len(order) > args.montage_pairs else order
    tiles = []
    for row, test, orig, A in chosen:
        o = orig.copy()
        file_id = row['ilsvrc_file'][:-5]
        if file_id in loc.index:
            t = loc.loc[file_id, 'PredictionString'].split()
            for i in range(0, len(t), 5):
                x0, y0, x1, y1 = map(int, t[i + 1:i + 5])
                cv2.rectangle(o, (x0, y0), (x1, y1), (0, 200, 0), 3)
        if row['same_photo']:
            Ainv = cv2.invertAffineTransform(A)
            c = np.float32([[0, 0], [SIDE, 0], [SIDE, SIDE], [0, SIDE]]) @ Ainv[:, :2].T + Ainv[:, 2]
            cv2.polylines(o, [c.astype(np.int32)], True, (0, 0, 255), 3)
        o = cv2.resize(o, (round(o.shape[1] * SIDE / o.shape[0]), SIDE))
        tile = np.hstack([test, np.full((SIDE, 6, 3), 255, np.uint8), o])
        tile = cv2.copyMakeBorder(tile, 22, 4, 4, 4, cv2.BORDER_CONSTANT, value=(255, 255, 255))
        cv2.putText(tile, f"{row['image_id']}  inliers={row['inliers']}", (6, 16),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1, cv2.LINE_AA)
        tiles.append(tile)
    width = max(t.shape[1] for t in tiles)
    tiles = [cv2.copyMakeBorder(t, 0, 0, 0, width - t.shape[1], cv2.BORDER_CONSTANT, value=(255, 255, 255)) for t in tiles]
    rows_img = [np.hstack(tiles[i:i + 2]) if i + 1 < len(tiles) else
                np.hstack([tiles[i], np.full_like(tiles[i], 255)]) for i in range(0, len(tiles), 2)]
    cv2.imwrite(str(out / 'pairs_montage.jpg'), np.vstack(rows_img), [cv2.IMWRITE_JPEG_QUALITY, 85])

    same = df[df['same_photo']]
    summary = {
        'n_pairs': len(df),
        'same_photo': int(len(same)),
        'inliers_median': float(df['inliers'].median()),
        'inliers_quantiles_10_50_90': [float(q) for q in df['inliers'].quantile([.1, .5, .9])],
    }
    if len(same):
        summary['matched'] = {
            'anisotropy_median': round(float(same['anisotropy'].median()), 3),
            'rotation_deg_median_abs': round(float(same['rotation_deg'].abs().median()), 2),
            'crop_covers_full_width_fraction': round(float(((same.crop_x0 < 0.02) & (same.crop_x1 > 0.98)).mean()), 3),
            'crop_covers_full_height_fraction': round(float(((same.crop_y0 < 0.02) & (same.crop_y1 > 0.98)).mean()), 3),
            'crop_aspect_median': round(float(same['crop_aspect'].median()), 3),
            'crop_x0_y0_x1_y1_median': [round(float(same[c].median()), 3) for c in ['crop_x0', 'crop_y0', 'crop_x1', 'crop_y1']],
        }
    (out / 'summary.json').write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
