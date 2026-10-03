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

# Select our rebuilt IN-9 train/val images (runs on Kaggle, needs the ImageNet LOC data; D-012)
python -m src.data.build_in9 \
    --imagenet-root /kaggle/input/competitions/imagenet-object-localization-challenge \
    --out /kaggle/working/in9_rebuild

# Evaluate a model on all 8 IN-9 variants and record it in results/experiments.csv
python -m src.eval.evaluate --run-id E001-rn50-in1k-v1 --arch resnet50 --weights IMAGENET1K_V1 \
    --phase 0 --description "Pretrained ResNet-50 V1, no fine-tuning"
```

## Layout

```
src/data/     IN-9 loading, class mapping, data audit
src/models/   backbones and heads
src/eval/     metrics (BG-Gap, Only-BG, Mixed-Next confusion, per-class) and run logging
docs/         DECISIONS.md, EXPERIMENTS.md
results/      experiments.csv, per_class.csv, per-run predictions
figures/      figures for the report
```
