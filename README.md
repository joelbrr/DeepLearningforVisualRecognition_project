# How much of a classifier's accuracy comes from the background?

Course project for *Deep Learning for Visual Recognition* (Aarhus University). We measure
how much ImageNet-style classifiers rely on image backgrounds, using the ImageNet-9
variants of Xiao et al. (2021), *Noise or Signal: The Role of Image Backgrounds in
Object Recognition*, and test which interventions reduce that reliance.

- Project brief: [`CLAUDE/CONTEXT.md`](CLAUDE/CONTEXT.md)
- Experiment log and results: [`docs/EXPERIMENTS.md`](docs/EXPERIMENTS.md) · raw numbers in [`results/experiments.csv`](results/experiments.csv)
- Decisions and their reasons: [`docs/DECISIONS.md`](docs/DECISIONS.md)

## Setup

```bash
pip install -r requirements.txt
# Test data (280 MB): official release of the Backgrounds Challenge
curl -LO https://github.com/MadryLab/backgrounds_challenge/releases/download/data/backgrounds_challenge_data.tar.gz
mkdir -p backgrounds_challenge_data && tar -xzf backgrounds_challenge_data.tar.gz -C backgrounds_challenge_data
# or point IN9_ROOT at an existing copy of bg_challenge/
```

## Usage

```bash
# Audit the test data (sizes, pairing, foreground area) -> results/data_audit, figures/
python -m src.data.audit

# (Superseded by D-014, kept for the record) select rebuilt IN-9 train/val images on Kaggle (D-012)
python -m src.data.build_in9 \
    --imagenet-root /kaggle/input/competitions/imagenet-object-localization-challenge \
    --out /kaggle/working/in9_rebuild

# RIVAL10 (download it yourself: https://mmoayeri.github.io/RIVAL10/ — research-only licence, never commit it).
# Build the IN-9-style test variants from its object masks (D-015); set RIVAL10_ROOT / RIVAL10_VARIANTS if needed
python -m src.data.build_rival10_variants

# Evaluate a model on all 8 IN-9 variants and record it in results/experiments.csv
python -m src.eval.evaluate --run-id E001-rn50-in1k-v1 --arch resnet50 --weights IMAGENET1K_V1 \
    --phase 0 --description "Pretrained ResNet-50 V1, no fine-tuning"
python -m src.eval.evaluate --dataset rival10 --run-id E004-rn50-in1k-v1-rival10 --weights IMAGENET1K_V1

# Train/validation split of RIVAL10 (already in results/rival10_split.csv)
python -m src.data.make_rival10_split

# Fine-tune ResNet-50 on RIVAL10 (on Kaggle), then record the run on the laptop
python -m src.train.train --run-id E007-rn50-ft-noaug-s0 --condition E007-rn50-ft-noaug --seed 0
python -m src.eval.record E007-rn50-ft-noaug-s0
```

## Layout

```
src/data/     test variants (shared), IN-9 and RIVAL10 loaders, RIVAL10 variant builder, data audit
src/models/   backbones and heads
src/train/    fine-tuning on RIVAL10
src/eval/     metrics (BG-Gap, Only-BG, Mixed-Next confusion, per-class) and run logging
docs/         DECISIONS.md, EXPERIMENTS.md
results/      experiments.csv, per_class.csv, per-run predictions
figures/      figures for the report
```
