"""Background-challenge test variants, shared by IN-9 and RIVAL10.

Folder layout (IN-9's, which our RIVAL10 builder reproduces):
    <root>/<variant>/val/<NN>_<class name>/<file>.JPEG
File names are '<image id>.JPEG' or, for Mixed-*, 'fg_<fg id>_bg_<bg id>.JPEG'.
"""
import os
import re
from pathlib import Path

from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

# Order used in every table: signal goes from "full image" to "background only"
# to "foreground on a swapped background".
VARIANTS = ['original', 'only_fg', 'no_fg', 'only_bg_b', 'only_bg_t',
            'mixed_same', 'mixed_rand', 'mixed_next']

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

_MIXED_NAME = re.compile(r'fg_(.+?)_bg_(.+)')


NATIVE_SIZE = 224  # every IN-9 and RIVAL10 test image is 224x224


def eval_transform(size=None):
    """Test transform. `size` enlarges the whole image to size x size (no crop), so the
    object and the background grow together; None keeps the native 224 x 224."""
    resize = [transforms.Resize((size, size))] if size and size != NATIVE_SIZE else []
    return transforms.Compose(resize + [
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


def parse_name(variant, filename):
    """(foreground id, background id) of a variant file; bg id is None if not encoded."""
    stem = Path(filename).stem
    if variant.startswith('mixed_'):
        fg, bg = _MIXED_NAME.match(stem).groups()
        return fg, bg
    return stem, None


class VariantDataset(Dataset):
    """One test variant as (image, label, index); samples hold (path, label, fg_id, bg_id)."""

    def __init__(self, variant, root, transform=None):
        self.variant = variant
        self.dir = Path(root) / variant / 'val'
        self.transform = transform or eval_transform()
        self.class_dirs = sorted(os.listdir(self.dir))
        self.samples = []
        for label, class_dir in enumerate(self.class_dirs):
            for fname in sorted(os.listdir(self.dir / class_dir)):
                self.samples.append((self.dir / class_dir / fname, label, *parse_name(variant, fname)))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        path, label = self.samples[i][:2]
        img = Image.open(path).convert('RGB')
        return self.transform(img), label, i
