# Project: background shortcuts in image classification (IN-9)

Course project, Deep Learning for Visual Recognition (Aarhus). Report due 4 December.

## Read first
- `CLAUDE/CONTEXT.md` — research question, course constraints, metrics, iteration protocol, backlog.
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

## Environment
- No local GPU. Local venv (outside OneDrive): `C:\Users\joelb\venvs\dlvr\Scripts\python`.
  Training runs on Kaggle.
- Test data: `backgrounds_challenge_data/bg_challenge` (override with `IN9_ROOT`).
- Official training data is offline (F-02); plan to rebuild it is D-003.
- Kaggle ImageNet root: `/kaggle/input/competitions/imagenet-object-localization-challenge`.
  Never use recursive `glob` on `/kaggle/input` (walks 1M+ files, hangs). Code reaches Kaggle via git clone (D-013).
