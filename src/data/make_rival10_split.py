"""Split RIVAL10's training images into train and validation (D-004).

    python -m src.data.make_rival10_split

10% of each class goes to validation, chosen with a fixed seed. Images with an
empty mask are left out (D-015). Writes results/rival10_split.csv (image_id,
label, split), which the training code reads.
"""
from pathlib import Path

import numpy as np

from src.data.rival10 import list_images, load_mask

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / 'results' / 'rival10_split.csv'
VAL_FRACTION = 0.10
SEED = 0


def main():
    imgs = list_images('train')
    imgs = imgs[[load_mask(p).any() for p in imgs['mask_path']]].reset_index(drop=True)
    rng = np.random.default_rng(SEED)
    imgs['split'] = 'train'
    for _, group in imgs.groupby('label'):
        n_val = round(VAL_FRACTION * len(group))
        imgs.loc[rng.choice(group.index, n_val, replace=False), 'split'] = 'val'
    imgs[['image_id', 'label', 'imagenet_split', 'split']].to_csv(OUT, index=False)
    print(imgs.groupby(['label', 'split']).size().unstack().to_string())
    print(f'wrote {OUT.relative_to(REPO)}: {(imgs.split == "train").sum()} train, {(imgs.split == "val").sum()} val')


if __name__ == '__main__':
    main()
