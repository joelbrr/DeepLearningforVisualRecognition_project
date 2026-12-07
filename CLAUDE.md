# Project: background shortcuts in image classification (IN-9)

Course project, Deep Learning for Visual Recognition (Aarhus). Report due 4 December.

## Read first
- `CLAUDE/CONTEXT.md` (local only, not in the repository) — research question, course constraints, metrics, iteration protocol, backlog.
- `docs/DECISIONS.md` — every non-experimental choice + the facts (F-xx) behind it.
- `docs/EXPERIMENTS.md` — iteration log; its results table is generated from `results/experiments.csv`.

## Working rules
- The user wants to understand every decision: explain the why, offer alternatives, and
  record each choice in `docs/DECISIONS.md` (options, decision, why, consequences).
  Mark choices the group has not confirmed as `Proposed`.
- Every evaluated model goes through `python -m src.eval.evaluate` so it lands in
  `results/experiments.csv`; never hand-edit result tables.
- Write HYPOTHESIS and PREDICTION in `docs/EXPERIMENTS.md` before running an iteration.
- The official test set is for reporting only; select checkpoints/hyperparameters on
  validation (D-004).
- Change one thing per run; 3 seeds before claiming a difference; always report per-class.
- Chat with the user in Spanish; project docs and code in English (the report is in English).
- Keep replies and docs **short and in plain words**: short sentences, no fancy phrasing (user feedback, 2026-10-05).

## Environment
- No local GPU. Local venv (outside OneDrive): `C:\Users\joelb\venvs\dlvr\Scripts\python`.
  Training runs on Kaggle.
- Test data: `backgrounds_challenge_data/bg_challenge` (override with `IN9_ROOT`).
- Datasets (D-014): **RIVAL10** for all training/interventions, raw data in `C:/Users/joelb/data/RIVAL10`
  (`RIVAL10_ROOT`), our test variants in `C:/Users/joelb/data/rival10_variants` (`RIVAL10_VARIANTS`).
  Research-only licence: never commit RIVAL10 images. IN-9 test set only for pretrained models.
- Evaluate with `python -m src.eval.evaluate --dataset {in9,rival10} ...`; numbers are only comparable
  within a dataset.
- Kaggle ImageNet root: `/kaggle/input/competitions/imagenet-object-localization-challenge`.
  Never use recursive `glob` on `/kaggle/input` (walks 1M+ files, hangs). Code reaches Kaggle via git clone (D-013).
