"""ImageNet-9 (IN-9) test variants from the Backgrounds Challenge release.

Layout on disk (official release, test split only):
    <root>/<variant>/val/<NN>_<class name>/<file>.JPEG
    <root>/fg_mask/val/<NN>_<class name>/<fg_id>.npy      (bool, 224x224)

All images are already 224x224, so evaluation applies no resize/crop (same as
the official in9_eval.py, which only applies ToTensor + normalisation).

Facts verified on the release (see docs/DECISIONS.md, data audit):
  * Every variant has 450 images per class, 4050 in total.
  * original / only_fg / no_fg / mixed_* share the same 4050 foregrounds, so
    comparisons between them are paired by `fg_id`.
  * In all three mixed_* folders the filename's `bg_<wnid>` field is the
    Mixed-Next background (class (y+1) mod 9). It is only correct for
    mixed_next, so IN9Variant drops it (bg_id = None) for every variant.
"""
import json
import os
from pathlib import Path

import numpy as np
import torch

from src.data.variants import (IMAGENET_MEAN, IMAGENET_STD, VARIANTS,  # noqa: F401 (re-exported)
                               VariantDataset, eval_transform)

CLASSES = ['dog', 'bird', 'wheeled vehicle', 'reptile', 'carnivore',
           'insect', 'musical instrument', 'primate', 'fish']
NUM_CLASSES = len(CLASSES)

DEFAULT_ROOT = Path(os.environ.get(
    'IN9_ROOT',
    Path(__file__).resolve().parents[2] / 'backgrounds_challenge_data' / 'bg_challenge'))


def load_in_to_in9():
    """LongTensor[1000]: ImageNet class index -> IN-9 class, or -1 if unmapped."""
    with open(Path(__file__).with_name('in_to_in9.json')) as f:
        mapping = json.load(f)
    return torch.tensor([mapping[str(i)] for i in range(1000)], dtype=torch.long)


class IN9Variant(VariantDataset):
    """One IN-9 test variant as (image, label, index)."""

    def __init__(self, variant, root=DEFAULT_ROOT, transform=None):
        super().__init__(variant, root, transform)
        assert len(self.class_dirs) == NUM_CLASSES, self.class_dirs
        self.samples = [(path, label, fg_id, None) for path, label, fg_id, _ in self.samples]


def load_mask(fg_id, label, root=DEFAULT_ROOT):
    """Boolean foreground mask (224x224) for a test foreground."""
    class_dir = sorted(os.listdir(Path(root) / 'fg_mask' / 'val'))[label]
    return np.load(Path(root) / 'fg_mask' / 'val' / class_dir / f'{fg_id}.npy')
