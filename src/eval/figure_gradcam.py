"""Figure: Grad-CAM maps of E007 (baseline) and E012 (random backgrounds) on original test images.

    python -m src.eval.figure_gradcam

Uses the seed-0 maps saved by src.eval.gradcam. Only images that both models classify
correctly. Each row is drawn at random (seed 0) from a fixed rule, so the examples are
not hand-picked:
    1. both on the object:  both models put >= 80% of the map on the object (object area 20-50%)
    2. E007 on background:  among the 5% of images with the largest E012 - E007 difference
                            (object area >= 15%, so the object is clearly visible)
    3. typical:             difference within 1 point of the median difference
The figure contains RIVAL10 photos, so it is written to figures/local/, which git ignores
(research-only licence).
"""
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from matplotlib import pyplot as plt
from PIL import Image

from src.data.rival10 import CLASSES, RAW_ROOT, VARIANTS_ROOT, load_mask
from src.eval import log

RUNS = log.ROOT / 'results' / 'runs'
MODELS = {'E007 (baseline)': 'E007-rn50-ft-noaug-s0', 'E012 (random backgrounds)': 'E012-rn50-ft-bgrand-s0'}
OUT = log.ROOT / 'figures' / 'local'


def load(run):
    table = pd.read_csv(RUNS / run / 'gradcam.csv.gz')
    keep = (table.variant == 'original').to_numpy()
    return table[keep].reset_index(drop=True), np.load(RUNS / run / 'gradcam.npz')['original']


def upsample(small):
    big = F.interpolate(torch.tensor(small, dtype=torch.float32)[None, None], size=(224, 224),
                        mode='bilinear', align_corners=False)[0, 0].numpy()
    return big / big.max() if big.max() > 0 else big


def main():
    (t7, m7), (t12, m12) = [load(run) for run in MODELS.values()]
    assert (t7.fg_id == t12.fg_id).all()
    ok = (t7.pred == t7.label) & (t12.pred == t12.label)
    diff = t12.mask_energy - t7.mask_energy
    rules = {
        'Both look at the object': ok & (t7.mask_energy >= 0.8) & (t12.mask_energy >= 0.8) & t7.object_area.between(0.2, 0.5),
        'E007 looks more at the background': ok & (diff >= diff[ok].quantile(0.95)) & (t7.object_area >= 0.15),
        'Typical image': ok & ((diff - diff[ok].median()).abs() <= 0.01) & (t7.object_area >= 0.15),
    }
    rng = np.random.default_rng(0)
    picks = {name: int(rng.choice(np.flatnonzero(rule))) for name, rule in rules.items()}
    for name, i in picks.items():
        print(f'{name}: {rules[name].sum()} candidates; picked {t7.fg_id[i]} ({CLASSES[t7.label[i]]})')

    fig, axes = plt.subplots(len(picks), 3, figsize=(9, 3.1 * len(picks)))
    for row, (name, i) in enumerate(picks.items()):
        fg_id, label = t7.fg_id[i], t7.label[i]
        img = np.array(Image.open(VARIANTS_ROOT / 'original' / 'val' / f'{label:02d}_{CLASSES[label]}' / f'{fg_id}.JPEG'))
        mask = load_mask(RAW_ROOT / 'test' / 'entire_object_masks' / f'{fg_id}.JPEG')
        panels = [('Photo (object outlined)', None, None)] + [
            (model, maps[i], table.mask_energy[i]) for model, (table, maps) in zip(MODELS, [(t7, m7), (t12, m12)])]
        for col, (title, small, energy) in enumerate(panels):
            ax = axes[row, col]
            ax.imshow(img)
            if small is not None:
                ax.imshow(upsample(small.astype(np.float32)), cmap='jet', alpha=0.45, vmin=0, vmax=1)
                title = f'{title}\n{100 * energy:.0f}% of the map on the object'
            ax.contour(mask, levels=[0.5], colors='white', linewidths=1.2)
            ax.set_title(title, fontsize=9)
            ax.set_xticks([]); ax.set_yticks([])
        axes[row, 0].set_ylabel(f'{name}\n{CLASSES[label]}, object {100 * t7.object_area[i]:.0f}% of image', fontsize=9)
    fig.tight_layout()
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ['png', 'pdf']:
        fig.savefig(OUT / f'gradcam_examples.{ext}', dpi=200, bbox_inches='tight')
    print(f'written to {(OUT / "gradcam_examples.png").relative_to(log.ROOT)} (+ .pdf)')


if __name__ == '__main__':
    main()
