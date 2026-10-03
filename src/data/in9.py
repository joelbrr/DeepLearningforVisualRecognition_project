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
    mixed_next; never parse a background class from mixed_same/mixed_rand names.
"""
import json
import os
import re
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

CLASSES = ['dog', 'bird', 'wheeled vehicle', 'reptile', 'carnivore',
           'insect', 'musical instrument', 'primate', 'fish']
NUM_CLASSES = len(CLASSES)

# Order used in every table: signal goes from "full image" to "background only"
# to "foreground on a swapped background".
VARIANTS = ['original', 'only_fg', 'no_fg', 'only_bg_b', 'only_bg_t',
            'mixed_same', 'mixed_rand', 'mixed_next']

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

DEFAULT_ROOT = Path(os.environ.get(
    'IN9_ROOT',
    Path(__file__).resolve().parents[2] / 'backgrounds_challenge_data' / 'bg_challenge'))

_MIXED_NAME = re.compile(r'fg_(n\d+_\d+)_bg_(n\d+_\d+)')


def eval_transform():
    return transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


def load_in_to_in9():
    """LongTensor[1000]: ImageNet class index -> IN-9 class, or -1 if unmapped."""
    with open(Path(__file__).with_name('in_to_in9.json')) as f:
        mapping = json.load(f)
    return torch.tensor([mapping[str(i)] for i in range(1000)], dtype=torch.long)


def fg_id_from_filename(variant, filename):
    """Identifier of the foreground image, shared across paired variants."""
    stem = Path(filename).stem
    if variant.startswith('mixed_'):
        return _MIXED_NAME.match(stem).group(1)
    return stem


class IN9Variant(Dataset):
    """One IN-9 test variant as (image, label, index)."""

    def __init__(self, variant, root=DEFAULT_ROOT, transform=None):
        self.variant = variant
        self.dir = Path(root) / variant / 'val'
        self.transform = transform or eval_transform()
        self.class_dirs = sorted(os.listdir(self.dir))
        assert len(self.class_dirs) == NUM_CLASSES, self.class_dirs
        self.samples = []  # (path, label, fg_id)
        for label, class_dir in enumerate(self.class_dirs):
            for fname in sorted(os.listdir(self.dir / class_dir)):
                self.samples.append((self.dir / class_dir / fname, label,
                                     fg_id_from_filename(variant, fname)))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        path, label, _ = self.samples[i]
        img = Image.open(path).convert('RGB')
        return self.transform(img), label, i


def load_mask(fg_id, label, root=DEFAULT_ROOT):
    """Boolean foreground mask (224x224) for a test foreground."""
    class_dir = sorted(os.listdir(Path(root) / 'fg_mask' / 'val'))[label]
    return np.load(Path(root) / 'fg_mask' / 'val' / class_dir / f'{fg_id}.npy')
