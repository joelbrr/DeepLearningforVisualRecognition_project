"""RIVAL10 (Moayeri et al., CVPR 2022): 10 classes of natural ImageNet photos with object masks.

Raw layout (the official zip, unpacked; research-only licence, never committed):
    <RIVAL10_ROOT>/{train,test}/ordinary/<id>.JPEG               image, 224x224
    <RIVAL10_ROOT>/{train,test}/entire_object_masks/<id>.JPEG    object mask, same name
where <id> is '<wnid>_<ImageNet file name>', e.g. 'n02099601_n02099601_1234' (ImageNet
train) or 'n01531178_ILSVRC2012_val_00003816' (ImageNet val, never seen by
ImageNet-pretrained models). A few masks have no image; only pairs are used.

Facts verified 2026-10-04 (docs/DECISIONS.md, D-014): 21,098 train / 5,286 test usable
images; test = 5,108 ImageNet-train + 198 ImageNet-val images.
"""
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image

CLASSES = ['truck', 'car', 'plane', 'ship', 'cat', 'dog', 'equine', 'deer', 'frog', 'bird']
NUM_CLASSES = len(CLASSES)

# Two ImageNet synsets per class (RIVAL10's label_mappings.json, checked against the
# ImageNet index table in imagenet_class_index.json).
WNID_TO_CLASS = {
    'n03796401': 0, 'n04467665': 0,   # moving van, trailer truck
    'n02814533': 1, 'n03100240': 1,   # beach wagon, convertible
    'n02690373': 2, 'n04552348': 2,   # airliner, warplane
    'n03095699': 3, 'n03673027': 3,   # container ship, liner
    'n02123394': 4, 'n02124075': 4,   # Persian cat, Egyptian cat
    'n02099601': 5, 'n02099712': 5,   # golden retriever, Labrador retriever
    'n02389026': 6, 'n02391049': 6,   # sorrel, zebra
    'n02422699': 7, 'n02423022': 7,   # impala, gazelle
    'n01644373': 8, 'n01644900': 8,   # tree frog, tailed frog
    'n01531178': 9, 'n01532829': 9,   # goldfinch, house finch
}

RAW_ROOT = Path(os.environ.get('RIVAL10_ROOT', 'C:/Users/joelb/data/RIVAL10'))
VARIANTS_ROOT = Path(os.environ.get('RIVAL10_VARIANTS', 'C:/Users/joelb/data/rival10_variants'))
# The same variants built from our validation images, only for choosing settings (D-021)
VAL_VARIANTS_ROOT = Path(os.environ.get('RIVAL10_VAL_VARIANTS', 'C:/Users/joelb/data/rival10_val_variants'))


def label_of(image_id):
    return WNID_TO_CLASS[image_id.split('_')[0]]


def list_images(split, root=RAW_ROOT):
    """One row per usable image of a split: id, label, ImageNet source split, paths."""
    d = Path(root) / split
    masks = set(os.listdir(d / 'entire_object_masks'))
    names = sorted(f for f in os.listdir(d / 'ordinary')
                   if f.endswith('.JPEG') and not f.endswith('_merged_mask.JPEG') and f in masks)
    return pd.DataFrame({
        'image_id': [n[:-5] for n in names],
        'label': [label_of(n) for n in names],
        'imagenet_split': ['val' if '_ILSVRC2012_val_' in n else 'train' for n in names],
        'image_path': [str(d / 'ordinary' / n) for n in names],
        'mask_path': [str(d / 'entire_object_masks' / n) for n in names],
    })


def load_mask(mask_path):
    """Boolean object mask from RIVAL10's JPEG mask (binarised at mid-grey)."""
    return np.array(Image.open(mask_path).convert('L')) > 127


def load_in_to_rival10():
    """LongTensor[1000]: ImageNet class index -> RIVAL10 class, or -1 if unmapped."""
    with open(Path(__file__).with_name('imagenet_class_index.json')) as f:
        index = json.load(f)
    mapping = torch.full((1000,), -1, dtype=torch.long)
    for i in range(1000):
        wnid = index[str(i)][0]
        if wnid in WNID_TO_CLASS:
            mapping[i] = WNID_TO_CLASS[wnid]
    return mapping
