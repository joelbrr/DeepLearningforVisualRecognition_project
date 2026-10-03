"""Evaluate a classifier on every IN-9 test variant and record the run.

Writes results/runs/<run_id>/{predictions.csv.gz, metrics.json}, upserts the
run into results/experiments.csv + results/per_class.csv, and refreshes the
results table in docs/EXPERIMENTS.md.

Examples
    # ImageNet-pretrained ResNet-50, no IN-9 training (1000 -> 9 mapping)
    python -m src.eval.evaluate --run-id E000-rn50-in1k-v1 --weights IMAGENET1K_V1 \
        --phase 0 --description "torchvision ResNet-50 V1, no fine-tuning"

    # A fine-tuned 9-class checkpoint
    python -m src.eval.evaluate --run-id ... --num-classes 9 --checkpoint path/to/best.pt

    # Quick smoke test on every 20th image (not recorded)
    python -m src.eval.evaluate --run-id smoke --weights IMAGENET1K_V1 --subsample 20
"""
import argparse
import json
import os
import subprocess
import time
from datetime import date

import pandas as pd
import torch
from torch.utils.data import DataLoader, Subset

from src.data.in9 import DEFAULT_ROOT, NUM_CLASSES, VARIANTS, IN9Variant, load_in_to_in9
from src.eval import log
from src.eval.metrics import per_class, summarize
from src.models.build import build_model


def git_commit():
    try:
        sha = subprocess.check_output(['git', 'rev-parse', '--short', 'HEAD'],
                                      cwd=log.ROOT, text=True).strip()
        dirty = subprocess.check_output(['git', 'status', '--porcelain', 'src'],
                                        cwd=log.ROOT, text=True).strip()
        return sha + ('-dirty' if dirty else '')
    except (OSError, subprocess.CalledProcessError):
        return 'unknown'


@torch.no_grad()
def predict(model, dataset, in_to_in9, device, batch_size, workers):
    """Per-image IN-9 predictions and 9-way class probabilities.

    For a 1000-class model, the IN-9 prediction is the IN-9 class of the
    ImageNet argmax (-1 if unmapped), exactly as in the official in9_eval.py.
    The 9-way probabilities sum the softmax over each IN-9 class's ImageNet
    members, so they do not sum to 1 (mass on unmapped classes is dropped).
    """
    base = dataset.dataset if isinstance(dataset, Subset) else dataset
    loader = DataLoader(dataset, batch_size=batch_size, num_workers=workers)
    rows = []
    for x, y, idx in loader:
        logits = model(x.to(device)).float().cpu()
        probs = logits.softmax(1)
        if logits.shape[1] == 1000:
            pred = in_to_in9[logits.argmax(1)]
            mapped = in_to_in9 >= 0
            probs9 = torch.zeros(len(x), NUM_CLASSES).index_add_(
                1, in_to_in9[mapped], probs[:, mapped])
        else:
            pred, probs9 = logits.argmax(1), probs
        for i, label, p, pr in zip(idx.tolist(), y.tolist(), pred.tolist(), probs9.tolist()):
            rows.append({'variant': base.variant, 'fg_id': base.samples[i][2],
                         'label': label, 'pred': p,
                         **{f'p{k}': round(v, 4) for k, v in enumerate(pr)}})
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--run-id', required=True)
    ap.add_argument('--condition', help='groups seeds of the same setup; defaults to run-id')
    ap.add_argument('--phase', default='')
    ap.add_argument('--description', default='')
    ap.add_argument('--arch', default='resnet50')
    ap.add_argument('--weights', default=None, help='torchvision weights, e.g. IMAGENET1K_V1')
    ap.add_argument('--num-classes', type=int, default=1000)
    ap.add_argument('--checkpoint', default=None)
    ap.add_argument('--train-data', default='')
    ap.add_argument('--train-aug', default='')
    ap.add_argument('--intervention', default='')
    ap.add_argument('--seed', type=int, default=None)
    ap.add_argument('--epochs', type=int, default=None)
    ap.add_argument('--data-root', default=str(DEFAULT_ROOT))
    ap.add_argument('--variants', nargs='+', default=VARIANTS)
    ap.add_argument('--subsample', type=int, default=1,
                    help='evaluate every k-th image (keeps FG pairing); k>1 is never recorded')
    ap.add_argument('--batch-size', type=int, default=64)
    ap.add_argument('--workers', type=int, default=min(4, os.cpu_count() or 1))
    args = ap.parse_args()

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = build_model(args.arch, args.weights, args.num_classes, args.checkpoint).to(device).eval()
    in_to_in9 = load_in_to_in9()

    preds = []
    for variant in args.variants:
        ds = IN9Variant(variant, args.data_root)
        if args.subsample > 1:
            ds = Subset(ds, range(0, len(ds), args.subsample))
        t0 = time.time()
        p = predict(model, ds, in_to_in9, device, args.batch_size, args.workers)
        acc = 100 * (p.pred == p.label).mean()
        print(f'{variant:>11}: acc {acc:5.1f}%  ({len(p)} imgs, {len(p) / (time.time() - t0):.0f} img/s)')
        preds.append(p)
    preds = pd.concat(preds, ignore_index=True)

    summary = summarize(preds)
    classes = per_class(preds)
    print(json.dumps({k: round(v, 2) for k, v in summary.items()}, indent=2))
    print(classes.round(1).to_string(index=False))
    if args.subsample > 1:
        print('subsampled run: not recorded')
        return

    out = log.ROOT / 'results' / 'runs' / args.run_id
    out.mkdir(parents=True, exist_ok=True)
    preds.to_csv(out / 'predictions.csv.gz', index=False)
    meta = {
        'run_id': args.run_id, 'date': date.today().isoformat(), 'phase': args.phase,
        'condition': args.condition or args.run_id, 'description': args.description,
        'arch': args.arch, 'init_weights': args.weights or 'random',
        'head': 'in1k->in9 map' if args.num_classes == 1000 else f'{args.num_classes}-way',
        'train_data': args.train_data, 'train_aug': args.train_aug,
        'intervention': args.intervention, 'seed': args.seed, 'epochs': args.epochs,
        'checkpoint': args.checkpoint, 'git_commit': git_commit(),
    }
    (out / 'metrics.json').write_text(json.dumps(
        {'meta': meta, 'summary': summary, 'per_class': classes.to_dict('records')}, indent=2))
    log.record_run(meta, summary, classes)
    print(f'recorded -> {log.RESULTS_CSV.relative_to(log.ROOT)}')


if __name__ == '__main__':
    main()
