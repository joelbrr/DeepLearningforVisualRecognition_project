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
"""
import argparse
import random
import time
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from src.data.build_rival10_variants import largest_strip, tiled_background
from src.data.rival10 import CLASSES, RAW_ROOT, VARIANTS_ROOT, load_mask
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
    variants (tiled strip, only from images whose strip is at least 5% of the image side)."""

    def __init__(self, rows, root, transform):
        super().__init__(rows, root, transform)
        self.masks = [Path(root) / 'train' / 'entire_object_masks' / p.name for p in self.paths]
        self.pool = [i for i, m in enumerate(self.masks) if largest_strip(load_mask(m))[2] >= 0.05]

    def load(self, i):
        return np.array(Image.open(self.paths[i]).convert('RGB')), load_mask(self.masks[i])

    def __getitem__(self, i):
        img, mask = self.load(i)
        j = i
        while j == i:
            j = self.pool[torch.randint(len(self.pool), (1,)).item()]
        background = tiled_background(*self.load(j))
        return self.transform(Image.fromarray(np.where(mask[..., None], img, background))), self.labels[i]


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def run_epoch(model, loader, device, optimizer=None, scaler=None):
    """One pass over `loader`; trains if an optimizer is given. Returns (mean loss, accuracy %)."""
    training = optimizer is not None
    model.train(training)
    loss_fn = nn.CrossEntropyLoss()
    total, correct, loss_sum = 0, 0, 0.0
    with torch.set_grad_enabled(training):
        for x, y in loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with torch.autocast(device_type=device, enabled=device == 'cuda'):
                logits = model(x)
                loss = loss_fn(logits, y)
            if training:
                optimizer.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            total += len(y)
            correct += (logits.argmax(1) == y).sum().item()
            loss_sum += loss.item() * len(y)
    return loss_sum / total, 100 * correct / total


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
    ap.add_argument('--arch', default='resnet50')
    ap.add_argument('--weights', default='IMAGENET1K_V1')
    ap.add_argument('--epochs', type=int, default=15)
    ap.add_argument('--lr', type=float, default=0.01)
    ap.add_argument('--batch-size', type=int, default=64)
    ap.add_argument('--weight-decay', type=float, default=1e-4)
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--raw-root', default=str(RAW_ROOT))
    ap.add_argument('--variants-root', default=str(VARIANTS_ROOT))
    ap.add_argument('--test-every', type=int, default=1, help='evaluate test variants every N epochs (0: only at the end)')
    ap.add_argument('--subset', type=float, default=1.0, help='fraction of training images (debugging only)')
    ap.add_argument('--test-subsample', type=int, default=1, help='every k-th test image (debugging only)')
    ap.add_argument('--record', action='store_true', help='also add the run to results/experiments.csv')
    args = ap.parse_args()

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
    train_images = RandomBackgroundImages if args.background == 'random' else RIVAL10Images
    train_loader = DataLoader(train_images(train_rows, args.raw_root, make_transform(args.aug)),
                              batch_size=args.batch_size, shuffle=True, generator=g,
                              num_workers=args.workers, pin_memory=device == 'cuda', drop_last=True)
    val_loader = DataLoader(RIVAL10Images(val_rows, args.raw_root, make_transform('none')),
                            batch_size=2 * args.batch_size, num_workers=args.workers)
    print(f'{len(train_rows)} train / {len(val_rows)} val images, device {device}', flush=True)

    model = build_model(args.arch, args.weights, num_classes=len(CLASSES)).to(device)
    optimizer = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=0.9, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    scaler = torch.amp.GradScaler(enabled=device == 'cuda')

    epochs, preds = [], None
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        train_loss, train_acc = run_epoch(model, train_loader, device, optimizer, scaler)
        val_loss, val_acc = run_epoch(model, val_loader, device)
        scheduler.step()
        row = {'epoch': epoch, 'lr': scheduler.get_last_lr()[0], 'train_loss': train_loss, 'train_acc': train_acc,
               'val_loss': val_loss, 'val_acc': val_acc}
        last = epoch == args.epochs
        if last or (args.test_every and epoch % args.test_every == 0):
            model.eval()
            preds = evaluate_variants(model, 'rival10', device, args.variants_root,
                                      subsample=args.test_subsample, batch_size=2 * args.batch_size,
                                      workers=args.workers, verbose=False)
            row.update({f'test_{k}': v for k, v in summarize(preds, CLASSES).items()})
        row['seconds'] = time.time() - t0
        epochs.append(row)
        pd.DataFrame(epochs).round(4).to_csv(out / 'epochs.csv', index=False)
        test_info = f", test BG-Gap {row['test_bg_gap']:.1f}" if 'test_bg_gap' in row else ''
        print(f'epoch {epoch:2d}: train {train_acc:.1f}%, val {val_acc:.1f}%{test_info} ({row["seconds"]:.0f}s)', flush=True)

    torch.save({'model': model.state_dict(), 'args': vars(args)}, out / 'final.pt')
    meta = {
        'run_id': args.run_id, 'dataset': 'rival10', 'date': date.today().isoformat(), 'phase': args.phase,
        'condition': args.condition or args.run_id, 'description': args.description,
        'arch': args.arch, 'init_weights': args.weights, 'head': f'{len(CLASSES)}-way',
        'train_data': f'RIVAL10 train split ({len(train_rows)} images)', 'train_aug': args.aug,
        'intervention': 'random_background' if args.background == 'random' else '', 'seed': args.seed, 'epochs': args.epochs,
        'checkpoint': str((out / 'final.pt').relative_to(log.ROOT)), 'test_size': NATIVE_SIZE,
        'test_erode': test_erode('rival10', args.variants_root), 'git_commit': git_commit(),
    }
    if args.subset < 1 or args.test_subsample > 1:
        print('debug run (subset or subsampled test): saved, not recorded')
        args.record = False
    save_run(meta, preds, record=args.record)


if __name__ == '__main__':
    main()
