"""Evaluate a classifier on every test variant of IN-9 or RIVAL10 and record the run.

Writes results/runs/<run_id>/{predictions.csv.gz, metrics.json}, upserts the
run into results/experiments.csv + results/per_class.csv, and refreshes the
results table in docs/EXPERIMENTS.md.

Examples
    # ImageNet-pretrained ResNet-50, no IN-9 training (1000 -> 9 mapping)
    python -m src.eval.evaluate --run-id E000-rn50-in1k-v1 --weights IMAGENET1K_V1 \
        --phase 0 --description "torchvision ResNet-50 V1, no fine-tuning"

    # A fine-tuned 9-class checkpoint
    python -m src.eval.evaluate --run-id ... --num-classes 9 --checkpoint path/to/best.pt

    # Pretrained ResNet-50 on our RIVAL10 test variants (1000 -> 10 mapping)
    python -m src.eval.evaluate --dataset rival10 --run-id E004-rn50-in1k-v1-rival10 --weights IMAGENET1K_V1

    # Quick smoke test on every 20th image (not recorded)
    python -m src.eval.evaluate --run-id smoke --weights IMAGENET1K_V1 --subsample 20
"""
import argparse
import json
import os
import subprocess
import time
from datetime import date
from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import DataLoader, Subset

from src.data import in9, rival10
from src.data.variants import NATIVE_SIZE, VARIANTS, VariantDataset, eval_transform
from src.eval import log
from src.eval.metrics import per_class, summarize
from src.models.build import build_model


# Per dataset: class names, default variants root, test-set reader, 1000-class mapping,
# and how to get a background's class from its id (None if the names cannot be trusted).
DATASETS = {
    'in9': dict(classes=in9.CLASSES, root=in9.DEFAULT_ROOT, reader=in9.IN9Variant,
                in1k_map=in9.load_in_to_in9, bg_label=None),
    'rival10': dict(classes=rival10.CLASSES, root=rival10.VARIANTS_ROOT, reader=VariantDataset,
                    in1k_map=rival10.load_in_to_rival10, bg_label=rival10.label_of),
    # Same variants built from our validation images: only for choosing settings (D-021)
    'rival10-val': dict(classes=rival10.CLASSES, root=rival10.VAL_VARIANTS_ROOT, reader=VariantDataset,
                        in1k_map=rival10.load_in_to_rival10, bg_label=rival10.label_of),
}


def test_erode(dataset, data_root=None):
    """Pixels the pasted object masks were shrunk by when the variants were built (D-020)."""
    build = Path(data_root or DATASETS[dataset]['root']) / 'build.json'
    return json.loads(build.read_text()).get('erode', 0) if build.exists() else 0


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
def predict(model, dataset, in1k_map, num_classes, device, batch_size, workers, bg_label=None):
    """Per-image predictions and K-way class probabilities.

    For a 1000-class model, the prediction is the dataset class of the ImageNet
    argmax (-1 if unmapped), exactly as in the official in9_eval.py. The K-way
    probabilities sum the softmax over each class's ImageNet members, so they do
    not sum to 1 (mass on unmapped classes is dropped).
    """
    base = dataset.dataset if isinstance(dataset, Subset) else dataset
    loader = DataLoader(dataset, batch_size=batch_size, num_workers=workers)
    rows = []
    for x, y, idx in loader:
        logits = model(x.to(device)).float().cpu()
        probs = logits.softmax(1)
        if logits.shape[1] == 1000:
            pred = in1k_map[logits.argmax(1)]
            mapped = in1k_map >= 0
            probs_k = torch.zeros(len(x), num_classes).index_add_(1, in1k_map[mapped], probs[:, mapped])
        else:
            pred, probs_k = logits.argmax(1), probs
        for i, label, p, pr in zip(idx.tolist(), y.tolist(), pred.tolist(), probs_k.tolist()):
            _, _, fg_id, bg_id = base.samples[i]
            row = {'variant': base.variant, 'fg_id': fg_id, 'label': label, 'pred': p}
            if bg_label is not None and bg_id is not None:
                row.update(bg_id=bg_id, bg_label=bg_label(bg_id))
            row.update({f'p{k}': round(v, 4) for k, v in enumerate(pr)})
            rows.append(row)
    return pd.DataFrame(rows)


def evaluate_variants(model, dataset, device, data_root=None, variants=VARIANTS, subsample=1,
                      batch_size=64, workers=4, verbose=True, test_size=None):
    """Predictions of `model` on every test variant of `dataset` ('in9' or 'rival10').

    `test_size` enlarges the test images (Iteration 5); None keeps them at 224 x 224.
    """
    cfg = DATASETS[dataset]
    classes, in1k_map = cfg['classes'], cfg['in1k_map']()
    preds = []
    for variant in variants:
        ds = cfg['reader'](variant, data_root or cfg['root'], eval_transform(test_size))
        assert len(ds.class_dirs) == len(classes), ds.class_dirs
        if subsample > 1:
            ds = Subset(ds, range(0, len(ds), subsample))
        t0 = time.time()
        p = predict(model, ds, in1k_map, len(classes), device, batch_size, workers, cfg['bg_label'])
        if verbose:
            acc = 100 * (p.pred == p.label).mean()
            print(f'{variant:>11}: acc {acc:5.1f}%  ({len(p)} imgs, {len(p) / (time.time() - t0):.0f} img/s)',
                  flush=True)
        preds.append(p)
    return pd.concat(preds, ignore_index=True)


def report(preds, classes):
    summary, class_table = summarize(preds, classes), per_class(preds, classes)
    print(json.dumps({k: round(v, 2) for k, v in summary.items()}, indent=2))
    print(class_table.round(1).to_string(index=False))
    return summary, class_table


def save_run(meta, preds, record=True):
    """Write results/runs/<run_id>/{predictions.csv.gz, metrics.json}; optionally add it to the CSV.

    On Kaggle we save without recording; `python -m src.eval.record <run_id>` adds the run
    to results/experiments.csv later, on the laptop, from metrics.json.
    """
    summary, class_table = report(preds, DATASETS[meta['dataset']]['classes'])
    out = log.ROOT / 'results' / 'runs' / meta['run_id']
    out.mkdir(parents=True, exist_ok=True)
    preds.to_csv(out / 'predictions.csv.gz', index=False)
    (out / 'metrics.json').write_text(json.dumps(
        {'meta': meta, 'summary': summary, 'per_class': class_table.to_dict('records')}, indent=2))
    if record:
        log.record_run(meta, summary, class_table)
        print(f'recorded -> {log.RESULTS_CSV.relative_to(log.ROOT)}')
    return summary


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--run-id', required=True)
    ap.add_argument('--dataset', choices=sorted(DATASETS), default='in9')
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
    ap.add_argument('--data-root', default=None, help='variants root; defaults to the dataset\'s')
    ap.add_argument('--variants', nargs='+', default=VARIANTS)
    ap.add_argument('--test-size', type=int, default=None,
                    help=f'enlarge test images to this many pixels per side (default: native {NATIVE_SIZE})')
    ap.add_argument('--subsample', type=int, default=1,
                    help='evaluate every k-th image (keeps FG pairing); k>1 is never recorded')
    ap.add_argument('--batch-size', type=int, default=64)
    ap.add_argument('--workers', type=int, default=min(4, os.cpu_count() or 1))
    args = ap.parse_args()

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = build_model(args.arch, args.weights, args.num_classes, args.checkpoint).to(device).eval()
    preds = evaluate_variants(model, args.dataset, device, args.data_root, args.variants,
                              args.subsample, args.batch_size, args.workers, test_size=args.test_size)
    if args.subsample > 1:
        report(preds, DATASETS[args.dataset]['classes'])
        print('subsampled run: not recorded')
        return
    meta = {
        'run_id': args.run_id, 'dataset': args.dataset, 'date': date.today().isoformat(), 'phase': args.phase,
        'condition': args.condition or args.run_id, 'description': args.description,
        'arch': args.arch, 'init_weights': args.weights or 'random',
        'head': f'in1k->{args.dataset} map' if args.num_classes == 1000 else f'{args.num_classes}-way',
        'train_data': args.train_data, 'train_aug': args.train_aug,
        'intervention': args.intervention, 'seed': args.seed, 'epochs': args.epochs,
        'checkpoint': args.checkpoint, 'test_size': args.test_size or NATIVE_SIZE,
        'test_erode': test_erode(args.dataset, args.data_root), 'git_commit': git_commit(),
    }
    save_run(meta, preds, record=True)


if __name__ == '__main__':
    main()
