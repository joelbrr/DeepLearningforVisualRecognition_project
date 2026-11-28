"""Fine-tune a classifier on RIVAL10 and evaluate it on the test variants (D-016).

    python -m src.train.train --run-id E007-rn50-ft-noaug-s0 --seed 0

- Trains on the 'train' rows of results/rival10_split.csv and reports accuracy on the
  'val' rows after every epoch (D-004).
- After every --test-every epochs it also evaluates the RIVAL10 test variants and
  writes the metrics to results/runs/<run_id>/epochs.csv. This is only to study how
  background reliance develops during training; it is never used to pick a model.
- The model after the last epoch is the result (D-016). Its predictions and metrics
  are saved like any other run; add --record to put them in results/experiments.csv
  (on Kaggle, record later on the laptop with `python -m src.eval.record <run_id>`).
- --mask-loss uses the training masks in the loss (D-022), with weight --mask-weight:
    seg   a second output draws the object's silhouette from the last block (7 x 7)
    rrr   penalty on input gradients over background pixels (Ross et al., 2017)
  The saved model is a plain ResNet, so evaluation is unchanged. Mask losses also clip
  the gradient norm (--clip-grad, default 10 for them): without it the extra term made
  training diverge in our tests.
- --eval-dataset rival10-val evaluates the variants of our validation images instead
  of the test variants, for choosing settings without the test set (D-021).
- --background random pastes training objects on random backgrounds (D-019). With
  --background-prob p < 1, each load gets a random background only with probability p,
  otherwise the real photo (D-023).
"""
import argparse
import json
import random
import time
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from src.data.build_rival10_variants import largest_strip, tiled_background
from src.data.rival10 import CLASSES, RAW_ROOT, load_mask
from src.data.variants import IMAGENET_MEAN, IMAGENET_STD, NATIVE_SIZE
from src.eval import log
from src.eval.evaluate import evaluate_variants, git_commit, save_run, test_erode
from src.eval.metrics import summarize
from src.models.build import build_model

SPLIT_CSV = log.ROOT / 'results' / 'rival10_split.csv'


def make_transform(aug):
    """Training transform. 'none' is the baseline (D-016); others are later experiments."""
    normalise = [transforms.ToTensor(), transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)]
    if aug == 'none':
        return transforms.Compose(normalise)
    if aug == 'flip':  # flip only (Iteration 6)
        return transforms.Compose([transforms.RandomHorizontalFlip()] + normalise)
    if aug == 'flip_crop':  # standard ImageNet augmentation (I1): crops of 8-100% of the area
        return transforms.Compose([transforms.RandomResizedCrop(224), transforms.RandomHorizontalFlip()] + normalise)
    if aug == 'flip_crop25':  # milder crops: 25-100% of the area (Iteration 6)
        return transforms.Compose([transforms.RandomResizedCrop(224, scale=(0.25, 1.0)),
                                   transforms.RandomHorizontalFlip()] + normalise)
    raise ValueError(f'unknown augmentation: {aug}')


class RIVAL10Images(Dataset):
    """RIVAL10 images listed in a split table, as (image, label)."""

    def __init__(self, rows, root, transform):
        self.paths = [Path(root) / 'train' / 'ordinary' / f'{i}.JPEG' for i in rows['image_id']]
        self.labels = rows['label'].tolist()
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        return self.transform(Image.open(self.paths[i]).convert('RGB')), self.labels[i]


class RandomBackgroundImages(RIVAL10Images):
    """Background randomisation (D-019): every object is pasted on the background of a
    random training image, drawn anew each time. Backgrounds are built as in the test
    variants (tiled strip, only from images whose strip is at least 5% of the image side).
    With prob < 1 (D-023), each load gets a random background only with that probability;
    otherwise the real photo is used."""

    def __init__(self, rows, root, transform, prob=1.0):
        super().__init__(rows, root, transform)
        self.prob = prob
        self.masks = [Path(root) / 'train' / 'entire_object_masks' / p.name for p in self.paths]
        self.pool = [i for i, m in enumerate(self.masks) if largest_strip(load_mask(m))[2] >= 0.05]

    def load(self, i):
        return np.array(Image.open(self.paths[i]).convert('RGB')), load_mask(self.masks[i])

    def __getitem__(self, i):
        # With prob 1 nothing extra is drawn, so E012 runs stay exactly as before
        if self.prob < 1 and torch.rand(1).item() >= self.prob:
            return super().__getitem__(i)
        img, mask = self.load(i)
        j = i
        while j == i:
            j = self.pool[torch.randint(len(self.pool), (1,)).item()]
        background = tiled_background(*self.load(j))
        return self.transform(Image.fromarray(np.where(mask[..., None], img, background))), self.labels[i]


class RIVAL10ImagesWithMask(RIVAL10Images):
    """RIVAL10 images with their object mask, as (image, label, mask); for --mask-loss."""

    def __init__(self, rows, root, transform):
        super().__init__(rows, root, transform)
        self.masks = [Path(root) / 'train' / 'entire_object_masks' / p.name for p in self.paths]

    def __getitem__(self, i):
        x, label = super().__getitem__(i)
        return x, label, torch.from_numpy(load_mask(self.masks[i])).float()


class SegmentationLoss:
    """Second output (D-022): a small head on the last block predicts, for each of its 7 x 7
    cells, the share of the cell covered by the object. The classifier is unchanged."""

    def __init__(self, model, weight):
        device = next(model.parameters()).device
        model.seg_head = nn.Sequential(nn.Conv2d(2048, 256, 3, padding=1), nn.BatchNorm2d(256), nn.ReLU(inplace=True),
                                       nn.Conv2d(256, 1, 1)).to(device)
        model.layer4.register_forward_hook(lambda module, inputs, output: setattr(self, 'features', output))
        self.model, self.weight = model, weight

    def __call__(self, x, logits, mask):
        pred = self.model.seg_head(self.features)[:, 0]
        target = F.adaptive_avg_pool2d(mask[:, None], pred.shape[-2:])[:, 0]
        return self.weight * F.binary_cross_entropy_with_logits(pred.float(), target)


class BackgroundGradientLoss:
    """Penalty (D-022; Ross et al., 2017, "Right for the Right Reasons"): squared input
    gradients of the summed log-probabilities, on background pixels only.

    It runs its own forward pass in full 32-bit precision on the first `n` images of the
    batch. On the GPU's 16-bit numbers this second-order computation overflowed, so most
    updates were skipped (E015 search, 2026-11-25); 32 bits on the whole batch was too slow.
    The classification loss still uses the whole batch in mixed precision."""

    def __init__(self, model, weight, n=16):
        self.model, self.weight, self.n = model, weight, n

    def __call__(self, x, logits, mask):
        x = x[:self.n].detach().float().requires_grad_(True)
        with torch.autocast(device_type=x.device.type, enabled=False):
            log_probs = F.log_softmax(self.model(x), dim=1).sum()
            grad, = torch.autograd.grad(log_probs, x, create_graph=True)
        background = (grad * (1 - mask[:self.n, None])) ** 2
        return self.weight * background.sum(dim=(1, 2, 3)).mean()


@torch.no_grad()
def silhouette_quality(model, seg, loader, device):
    """How well the second output draws the silhouette (D-022): mean absolute error of the
    7 x 7 object shares, next to the error of always guessing the average share.
    Also returns the 7 x 7 drawings themselves (one per image, in loader order)."""
    model.eval()
    errors, targets, preds = [], [], []
    for x, _, mask in loader:
        model(x.to(device))
        pred = torch.sigmoid(model.seg_head(seg.features)[:, 0].float()).cpu()
        target = F.adaptive_avg_pool2d(mask[:, None], pred.shape[-2:])[:, 0]
        errors.append((pred - target).abs().flatten(1).mean(1))
        targets.append(target)
        preds.append(pred)
    targets = torch.cat(targets)
    quality = {'mae': float(torch.cat(errors).mean()), 'mae_average_guess': float((targets - targets.mean()).abs().mean())}
    return quality, torch.cat(preds).numpy()


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def run_epoch(model, loader, device, optimizer=None, scaler=None, mask_loss=None, clip_grad=0, amp=True):
    """One pass over `loader`; trains if an optimizer is given.
    Returns (mean loss, accuracy %, updates skipped because of inf/NaN gradients).
    With `mask_loss`, the training loader also gives masks and the loss adds the mask term."""
    training = optimizer is not None
    model.train(training)
    loss_fn = nn.CrossEntropyLoss()
    total, correct, loss_sum, skipped = 0, 0, 0.0, 0
    with torch.set_grad_enabled(training):
        for batch in loader:
            x, y = batch[0].to(device, non_blocking=True), batch[1].to(device, non_blocking=True)
            use_mask = training and mask_loss is not None
            with torch.autocast(device_type=device, enabled=amp and device == 'cuda'):
                logits = model(x)
                loss = loss_fn(logits, y)
                if use_mask:
                    loss = loss + mask_loss(x, logits, batch[2].to(device, non_blocking=True))
            if training:
                optimizer.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                if clip_grad:
                    scaler.unscale_(optimizer)
                    nn.utils.clip_grad_norm_(model.parameters(), clip_grad)
                scale = scaler.get_scale()
                scaler.step(optimizer)
                scaler.update()
                skipped += scaler.get_scale() < scale  # the scaler only lowers its scale after a skipped update
            total += len(y)
            correct += (logits.argmax(1) == y).sum().item()
            loss_sum += loss.item() * len(y)
    return loss_sum / total, 100 * correct / total, skipped


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--run-id', required=True)
    ap.add_argument('--condition', help='name shared by the seeds of one setup; defaults to run-id')
    ap.add_argument('--description', default='')
    ap.add_argument('--phase', default='0')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--aug', default='none')
    ap.add_argument('--background', choices=['original', 'random'], default='original',
                    help="'random' pastes every training object on a random background (D-019)")
    ap.add_argument('--background-prob', type=float, default=1.0,
                    help='with --background random: probability that a load gets a random background (D-023)')
    ap.add_argument('--mask-loss', choices=['none', 'seg', 'rrr'], default='none',
                    help="use the training masks in the loss (D-022): 'seg' second output, 'rrr' gradient penalty")
    ap.add_argument('--mask-weight', type=float, default=1.0, help='weight of the mask term')
    ap.add_argument('--clip-grad', type=float, help='clip the gradient norm; default 10 with --mask-loss, else off')
    ap.add_argument('--eval-dataset', choices=['rival10', 'rival10-val'], default='rival10',
                    help="'rival10-val': evaluate the variants of our validation images, not the test (D-021)")
    ap.add_argument('--no-amp', action='store_true', help='train in full 32-bit precision (slower)')
    ap.add_argument('--arch', default='resnet50')
    ap.add_argument('--weights', default='IMAGENET1K_V1')
    ap.add_argument('--epochs', type=int, default=15)
    ap.add_argument('--lr', type=float, default=0.01)
    ap.add_argument('--batch-size', type=int, default=64)
    ap.add_argument('--weight-decay', type=float, default=1e-4)
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--raw-root', default=str(RAW_ROOT))
    ap.add_argument('--variants-root', help="variants to evaluate; default: the --eval-dataset's")
    ap.add_argument('--test-every', type=int, default=1, help='evaluate test variants every N epochs (0: only at the end)')
    ap.add_argument('--subset', type=float, default=1.0, help='fraction of training images (debugging only)')
    ap.add_argument('--test-subsample', type=int, default=1, help='every k-th test image (debugging only)')
    ap.add_argument('--record', action='store_true', help='also add the run to results/experiments.csv')
    args = ap.parse_args()
    if args.clip_grad is None:
        args.clip_grad = 10.0 if args.mask_loss != 'none' else 0.0
    assert args.mask_loss == 'none' or (args.aug == 'none' and args.background == 'original'), \
        'mask losses are tested on their own: no augmentation, original backgrounds'
    assert 0 < args.background_prob <= 1 and (args.background == 'random' or args.background_prob == 1), \
        '--background-prob must be in (0, 1] and needs --background random'

    seed_everything(args.seed)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    out = log.ROOT / 'results' / 'runs' / args.run_id
    out.mkdir(parents=True, exist_ok=True)

    split = pd.read_csv(SPLIT_CSV)
    train_rows = split[split['split'] == 'train']
    if args.subset < 1:
        train_rows = train_rows.sample(frac=args.subset, random_state=args.seed)
    val_rows = split[split['split'] == 'val']
    g = torch.Generator().manual_seed(args.seed)
    transform = make_transform(args.aug)
    if args.background == 'random':
        train_images = RandomBackgroundImages(train_rows, args.raw_root, transform, args.background_prob)
    else:
        train_images = (RIVAL10ImagesWithMask if args.mask_loss != 'none' else RIVAL10Images)(
            train_rows, args.raw_root, transform)
    train_loader = DataLoader(train_images, batch_size=args.batch_size, shuffle=True, generator=g,
                              num_workers=args.workers, pin_memory=device == 'cuda', drop_last=True)
    val_loader = DataLoader(RIVAL10Images(val_rows, args.raw_root, make_transform('none')),
                            batch_size=2 * args.batch_size, num_workers=args.workers)
    print(f'{len(train_rows)} train / {len(val_rows)} val images, device {device}', flush=True)

    model = build_model(args.arch, args.weights, num_classes=len(CLASSES)).to(device)
    mask_loss = (SegmentationLoss(model, args.mask_weight) if args.mask_loss == 'seg'
                 else BackgroundGradientLoss(model, args.mask_weight) if args.mask_loss == 'rrr' else None)
    optimizer = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=0.9, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    amp = device == 'cuda' and not args.no_amp
    scaler = torch.amp.GradScaler(enabled=amp)

    epochs, preds = [], None
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        train_loss, train_acc, skipped = run_epoch(model, train_loader, device, optimizer, scaler, mask_loss,
                                                   args.clip_grad, amp)
        val_loss, val_acc, _ = run_epoch(model, val_loader, device, amp=amp)
        if epoch == 1 and skipped > len(train_loader) / 2:
            raise RuntimeError(f'{skipped} of {len(train_loader)} updates were skipped (inf/NaN gradients): '
                               'the model is not learning. Try --no-amp.')
        scheduler.step()
        row = {'epoch': epoch, 'lr': scheduler.get_last_lr()[0], 'train_loss': train_loss, 'train_acc': train_acc,
               'val_loss': val_loss, 'val_acc': val_acc, 'skipped_updates': skipped}
        if device == 'cuda':
            row['gpu_memory_gb'] = torch.cuda.max_memory_allocated() / 1e9
        last = epoch == args.epochs
        if last or (args.test_every and epoch % args.test_every == 0):
            model.eval()
            preds = evaluate_variants(model, args.eval_dataset, device, args.variants_root,
                                      subsample=args.test_subsample, batch_size=2 * args.batch_size,
                                      workers=args.workers, verbose=False)
            prefix = 'test_' if args.eval_dataset == 'rival10' else 'valvar_'
            row.update({f'{prefix}{k}': v for k, v in summarize(preds, CLASSES).items()})
        row['seconds'] = time.time() - t0
        epochs.append(row)
        pd.DataFrame(epochs).round(4).to_csv(out / 'epochs.csv', index=False)
        gap = row.get('test_bg_gap', row.get('valvar_bg_gap'))
        test_info = f", {args.eval_dataset} BG-Gap {gap:.1f}" if gap is not None else ''
        skip_info = f', {skipped} updates skipped' if skipped else ''
        print(f'epoch {epoch:2d}: train {train_acc:.1f}%, val {val_acc:.1f}%{test_info}{skip_info} ({row["seconds"]:.0f}s)', flush=True)

    if args.mask_loss == 'seg':
        val_masks = DataLoader(RIVAL10ImagesWithMask(val_rows, args.raw_root, make_transform('none')),
                               batch_size=2 * args.batch_size, num_workers=args.workers)
        quality, drawings = silhouette_quality(model, mask_loss, val_masks, device)
        (out / 'silhouette.json').write_text(json.dumps(quality, indent=2))
        # The drawings only (no photos), for figures (src.eval.figure_silhouette)
        np.savez_compressed(out / 'silhouette.npz', pred=drawings.astype(np.float16),
                            image_id=val_rows['image_id'].to_numpy().astype(str))
        print(f"silhouette on validation: error {quality['mae']:.3f} (average guess {quality['mae_average_guess']:.3f})")
    # The classifier alone (a plain ResNet), so every evaluation tool can load it
    classifier = {k: v for k, v in model.state_dict().items() if not k.startswith('seg_head.')}
    torch.save({'model': classifier, 'args': vars(args)}, out / 'final.pt')
    meta = {
        'run_id': args.run_id, 'dataset': args.eval_dataset, 'date': date.today().isoformat(), 'phase': args.phase,
        'condition': args.condition or args.run_id, 'description': args.description,
        'arch': args.arch, 'init_weights': args.weights, 'head': f'{len(CLASSES)}-way',
        'train_data': f'RIVAL10 train split ({len(train_rows)} images)', 'train_aug': args.aug,
        'intervention': ('random_background' + (f' (p={args.background_prob:g})' if args.background_prob < 1 else '')
                         if args.background == 'random'
                         else f'mask_{args.mask_loss} (weight {args.mask_weight:g}, clip {args.clip_grad:g})'
                         if args.mask_loss != 'none' else ''),
        'seed': args.seed, 'epochs': args.epochs,
        'checkpoint': str((out / 'final.pt').relative_to(log.ROOT)), 'test_size': NATIVE_SIZE,
        'test_erode': test_erode(args.eval_dataset, args.variants_root), 'git_commit': git_commit(),
    }
    if args.subset < 1 or args.test_subsample > 1:
        print('debug run (subset or subsampled test): saved, not recorded')
        args.record = False
    save_run(meta, preds, record=args.record)


if __name__ == '__main__':
    main()
