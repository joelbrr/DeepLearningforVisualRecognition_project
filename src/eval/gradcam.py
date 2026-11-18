"""Grad-CAM maps of a RIVAL10 model and how much of each map falls on the object (D-020).

    python -m src.eval.gradcam --run-id E012-rn50-ft-bgrand-s0 --checkpoint path/to/final.pt
    python -m src.eval.gradcam --run-id gradcam-random-init --random-init    # tool check (A3)

For every test image of the chosen variants (default: original, mixed_rand):
- Grad-CAM for the correct class at the last convolutional block (a 7 x 7 map);
- the map is upsampled to 224 x 224 and compared with the object mask of that test image
  (Mixed images keep the object where it was, so its own mask still fits):
      mask energy = sum(map inside the object) / sum(map)
  A map that ignores the object would give about the object's area.
The masks are only used to measure; the model never sees them.

Writes results/runs/<run_id>/gradcam.csv.gz (one row per image), gradcam.npz (the 7 x 7
maps, for figures) and gradcam.json (means). `python -m src.eval.record <run_id>` copies
the mean mask energy on original images into the mask_energy column.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, Subset

from src.data.rival10 import CLASSES, RAW_ROOT, VARIANTS_ROOT, load_mask
from src.data.variants import VariantDataset
from src.eval import log
from src.models.build import build_model


class WithMask(Dataset):
    """A test variant as (image, label, object mask, index)."""

    def __init__(self, variant, data_root, raw_root):
        self.ds = VariantDataset(variant, data_root)
        self.masks = Path(raw_root) / 'test' / 'entire_object_masks'

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, i):
        x, label, _ = self.ds[i]
        fg_id = self.ds.samples[i][2]
        return x, label, torch.from_numpy(load_mask(self.masks / f'{fg_id}.JPEG')), i


class GradCAM:
    """Grad-CAM (Selvaraju et al., 2017) at one layer: ReLU(sum_k w_k A_k), w_k = mean gradient of A_k."""

    def __init__(self, model, layer):
        self.model = model
        layer.register_forward_hook(self._keep)

    def _keep(self, module, inputs, output):
        output.retain_grad()
        self.acts = output

    def __call__(self, x, target):
        self.model.zero_grad(set_to_none=True)
        logits = self.model(x)
        # In eval mode the images of a batch do not interact, so one backward pass gives
        # every image's own gradient.
        logits.gather(1, target[:, None]).sum().backward()
        weights = self.acts.grad.mean(dim=(2, 3), keepdim=True)
        cam = torch.relu((weights * self.acts).sum(1))
        return cam.detach(), logits.argmax(1).detach()


def run_variant(cam, variant, data_root, raw_root, device, batch_size, workers, subsample):
    ds = WithMask(variant, data_root, raw_root)
    if subsample > 1:
        ds = Subset(ds, range(0, len(ds), subsample))
    rows, maps = [], []
    for x, label, mask, idx in DataLoader(ds, batch_size=batch_size, num_workers=workers):
        x, label, mask = x.to(device), label.to(device), mask.to(device).float()
        small, pred = cam(x, label)
        big = F.interpolate(small[:, None], size=mask.shape[-2:], mode='bilinear', align_corners=False)[:, 0]
        total = big.sum(dim=(1, 2))
        energy = (big * mask).sum(dim=(1, 2)) / total
        energy[total == 0] = float('nan')
        base = ds.dataset.ds if isinstance(ds, Subset) else ds.ds
        for k in range(len(idx)):
            rows.append({'variant': variant, 'fg_id': base.samples[idx[k]][2], 'label': int(label[k]),
                         'pred': int(pred[k]), 'object_area': float(mask[k].mean()),
                         'mask_energy': float(energy[k])})
        maps.append(small.half().cpu().numpy())
    return pd.DataFrame(rows), np.concatenate(maps)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--run-id', required=True, help='folder in results/runs to write into')
    ap.add_argument('--checkpoint', help='final.pt saved by our trainer')
    ap.add_argument('--random-init', action='store_true', help='untrained ResNet-50 with random weights (seed 0)')
    ap.add_argument('--arch', default='resnet50')
    ap.add_argument('--raw-root', default=str(RAW_ROOT))
    ap.add_argument('--data-root', default=str(VARIANTS_ROOT))
    ap.add_argument('--variants', nargs='+', default=['original', 'mixed_rand'])
    ap.add_argument('--subsample', type=int, default=1, help='every k-th image (debugging only)')
    ap.add_argument('--batch-size', type=int, default=64)
    ap.add_argument('--workers', type=int, default=4)
    args = ap.parse_args()
    assert args.random_init != bool(args.checkpoint), 'give either --checkpoint or --random-init'

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    torch.manual_seed(0)
    model = build_model(args.arch, None, len(CLASSES), args.checkpoint).to(device).eval()
    cam = GradCAM(model, model.layer4)

    tables, maps = [], {}
    for variant in args.variants:
        table, maps[variant] = run_variant(cam, variant, args.data_root, args.raw_root, device,
                                           args.batch_size, args.workers, args.subsample)
        tables.append(table)
        print(f'{variant:>11}: mask energy {100 * table.mask_energy.mean():.1f}%, '
              f'object area {100 * table.object_area.mean():.1f}%, '
              f'empty maps {table.mask_energy.isna().sum()}', flush=True)
    table = pd.concat(tables, ignore_index=True)
    summary = {v: {'mask_energy': 100 * t.mask_energy.mean(), 'object_area': 100 * t.object_area.mean(),
                   'empty_maps': int(t.mask_energy.isna().sum()), 'n': len(t)}
               for v, t in table.groupby('variant')}
    if args.subsample > 1:
        print('subsampled run: nothing written')
        return
    out = log.ROOT / 'results' / 'runs' / args.run_id
    out.mkdir(parents=True, exist_ok=True)
    table.to_csv(out / 'gradcam.csv.gz', index=False)
    np.savez_compressed(out / 'gradcam.npz', **maps)
    (out / 'gradcam.json').write_text(json.dumps({'checkpoint': args.checkpoint, 'random_init': args.random_init,
                                                  'layer': 'layer4', 'target': 'correct class',
                                                  'summary': summary}, indent=2))
    print(f'written to {out.relative_to(log.ROOT)}')


if __name__ == '__main__':
    main()
