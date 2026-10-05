# Decisions

What we decided, and why. Results of experiments are in [EXPERIMENTS.md](EXPERIMENTS.md).
IDs never change (code and the experiment log refer to them). Replaced decisions stay at the bottom as history.

## Current setup in short

- **Data:** RIVAL10 for all training and interventions. The IN-9 test set only for checking *pretrained* models (D-014).
- **Model:** ResNet-50, starting from torchvision `IMAGENET1K_V1` weights (D-005, D-006).
- **Measuring:** our own evaluation code (D-002) on test variants (D-015). We choose models on validation data and report on test data (D-004). 3 seeds per setup (D-008).
- **Compute:** laptop CPU for evaluation, Kaggle GPU for training (D-010, D-013).

## Index

| ID | Decision | Status |
|---|---|---|
| D-001 | All numbers go in a CSV; reasoning in two Markdown files | Active |
| D-002 | We wrote our own evaluation code and checked it against the paper | Active |
| D-004 | Choose models on validation data, report on test data | Active (RIVAL10 split still to make) |
| D-005 | Start from V1 weights, not V2 | Active |
| D-006 | ResNet-50 for everything | Active |
| D-007 | How we read the predictions of a 1000-class model | Active |
| D-008 | Uncertainty: bootstrap CI + 3 seeds | Active |
| D-009 | Mixed-Next: how often the model predicts the background's class | Active |
| D-010 | Laptop for evaluation, Kaggle for training | Active |
| D-011 | Leakage check (did pretraining see our test images?) | Active (on RIVAL10) |
| D-013 | Kaggle gets our code with `git clone` + a read-only token | Active |
| D-014 | Dataset: RIVAL10 for training, IN-9 test only for pretrained models | Active |
| D-015 | How we build the RIVAL10 test variants | Active |
| D-003 | Rebuild the IN-9 training set ourselves | Replaced by D-014 |
| D-012 | Rules for picking images for the rebuilt IN-9 | Replaced by D-014 |

---

## Active decisions

### D-001 — How we log results (2026-10-02)
- `results/experiments.csv` holds every number, one row per run. Only code writes it (`src/eval/evaluate.py`).
- `EXPERIMENTS.md`: one entry per iteration. Hypothesis and prediction are written **before** running. Its results table is generated from the CSV.
- `DECISIONS.md` (this file): choices that are not experiments.
- Each run also saves every per-image prediction, so new metrics can be computed later without re-running.

**Why:** Henrik grades the reasoning step by step, and a table copied by hand drifts from the real numbers.

### D-002 — Our own evaluation code (2026-10-02)
The official scripts need a GPU, print one number per call and do not save per-image predictions.
We wrote `src/eval/evaluate.py`, which follows the official rules (no resize, ImageNet normalisation, D-007).

**Check:** on IN-9 it gives 95.5 / 86.2 / 78.9 / BG-Gap 7.4. The paper's README says 95.6 / 86.2 / 78.9 / 7.3 (E001). Same numbers, so the code is correct.

### D-004 — Validation vs test (2026-10-02, updated 2026-10-04)
We pick checkpoints, hyperparameters and λ values on **validation** data only. The test set is only for the final numbers.
We may log test results every epoch to study learning curves (D3), but we never choose anything with them.
RIVAL10 has no validation split, so we will take one from its training set (to decide when we write the training code).

### D-005 — Start from V1 weights, not V2 (2026-10-02)
Torchvision's V2 ResNet-50 was trained with heavy augmentation (TrivialAugment, Mixup, CutMix…). That is what we want to *test* in Phase 2, so starting from V2 would mix the treatment into the baseline.
E003 confirms it matters: V2 already has a smaller BG-Gap than V1 (−1.9 pp, CI [−3.1, −0.7]).
V1 is also the model the paper used.

### D-006 — ResNet-50 for everything (2026-10-03)
- The paper uses ResNet-50, and we reproduced its numbers with it (E001).
- ResNet-18 depends more on the background (+3.3 pp BG-Gap, E002), so results would not carry over.
- Compute is fine: ~30 runs of ~45 min fit in Kaggle's free GPU hours (3 accounts).

The Lab 2 worksheet said ResNet-18, so we should tell the TA about the change.
Fallback if Kaggle is too slow: ResNet-18 for *everything*, never a mix.

### D-007 — Reading a 1000-class model (2026-10-02)
A pretrained model predicts one of 1000 ImageNet classes. We map that class to our classes (IN-9: 370 ImageNet classes; RIVAL10: 20). If it maps to none (for example "seashore"), we count it as wrong. This is the official rule.

We also keep a second reading: "which of our classes gets the most probability?". On IN-9 the difference is huge for background-only images (Only-BG-T: 15.9% official vs 48.3% with the second reading), so we report both for pretrained models.
Fine-tuned models have a 10-way head, so the problem disappears.

### D-008 — Uncertainty (2026-10-02)
- **Test-set noise:** a 95% bootstrap CI on the BG-Gap. It is "paired": Mixed-Same and Mixed-Rand contain the same objects, so each object keeps its pair when resampling.
- **Training noise:** 3 seeds per setup, reported as mean ± std.
- We only claim a difference if it is bigger than the seed-to-seed spread.

### D-009 — Mixed-Next metric (2026-10-02)
On Mixed-Next the background always comes from the next class. We count which share of the wrong answers is that background class. If errors were random it would be 1/(K−1): 12.5% on IN-9, 11.1% on RIVAL10. A higher share means the model is reading the background.

### D-010 — Where things run (2026-10-02)
- Laptop (no GPU): evaluation of pretrained models, data checks, small GradCAM runs.
- Kaggle (GPU): all training.
- The Python environment is outside OneDrive (`C:/Users/joelb/venvs/dlvr`), and so is RIVAL10 (`C:/Users/joelb/data`). OneDrive syncing thousands of small files is slow and can break them.

### D-011 — Leakage check (2026-10-03, updated 2026-10-05)
**Question:** did the ImageNet-pretrained model already see our test images during pretraining?
- **IN-9: we cannot tell.** Its file names are the authors' own numbering, not ImageNet names (F-06).
- **RIVAL10: we can.** Its file names are real ImageNet names. 197 test images come from ImageNet's *validation* set, which pretraining never saw. We compare results on those 197 with the rest (`python -m src.eval.leakage`).

We also make our main claims as *differences* between setups that start from the same weights, since an effect shared by all setups cancels out.

### D-013 — Code on Kaggle (2026-10-03)
The repo is private. Kaggle notebooks clone it with a GitHub token that can only *read* this repo (stored as the Kaggle secret `GITHUB_TOKEN`). So Kaggle always runs the same code as our laptops, and each run records its git commit.
Lesson: never use a recursive `glob` on `/kaggle/input` — it walks over a million ImageNet files and hangs.

### D-014 — Dataset: RIVAL10 (2026-10-04, group decision)
**Problem:** IN-9's training data is offline (F-02), training masks never existed (F-03), and rebuilding it kept hitting new problems (F-06).
**Decision:** use **RIVAL10** (Moayeri et al., CVPR 2022) for all training and interventions:
- 10 classes, 21,098 training / 5,286 test images, natural ImageNet photos;
- a hand-drawn object mask for **every** image, so all mask-based experiments (I5–I8, D1) work;
- clear background correlations (ships and water, zebras and grass, planes and runways);
- small, so training takes minutes per epoch.

Keep the **IN-9 test set** for pretrained models only (E001–E003). We cannot test RIVAL10-trained models on IN-9: the classes are different.

**What we lose:**
1. We build the test variants ourselves, so our choices affect the numbers (D-015).
2. Numbers from the two datasets cannot be compared directly, only trends (for example "ResNet-18 depends more on the background than ResNet-50").

**Backlog check:** every planned experiment still works. D4 even gets better, because we know the class of every background. Group DRO (I9) still needs mixed images to form groups, as before.

**Other datasets we considered (and why not):**
- Waterbirds: fake images (bird pasted on a scene), 2 classes.
- Oxford Pets: the background hardly predicts the breed.
- ForNet (ForAug paper): 744 GB, and different masks and backgrounds from our test.
- NICO++ / MetaShift: no masks.

**Licence:** RIVAL10 is research-only. Never put its images in git; each of us downloads it.

### D-015 — How we build the RIVAL10 test variants (2026-10-05)
RIVAL10 has no ready-made test variants, so `src/data/build_rival10_variants.py` makes them from the masks. We copy IN-9's rules wherever we know them:

| Variant | How we make it |
|---|---|
| Only-FG | object kept, rest black |
| No-FG | object painted black |
| Only-BG-B | object's bounding box painted black |
| Only-BG-T | the largest strip of background beside the object's box, repeated to fill the image (only if the strip is ≥ 5% of the image side, as in IN-9, F-13) |
| Mixed-Same / Rand / Next | object pasted on the Only-BG-T background of another test image: same class / random class (any of the 10) / next class |

- Images with an empty mask are skipped (3 in test, 8 in train).
- Result: 5,283 images per variant (4,727 for Only-BG-T).
- Checks: in Mixed-Rand the background matches the object's class 9.6% of the time (expected 10%), and Mixed-Next always uses the next class.
- Visual check: OK, with the same flaws as IN-9 (repeated tiles are visible, and the mask edge keeps a thin line of the original background).
- Images are stored outside git (licence). The list of which background went with which object is in `results/rival10_test_variants_manifest.csv`.
- Later robustness check: fill the hole by inpainting instead of tiling.

---

## Facts we checked

| ID | Fact |
|---|---|
| F-01 | The IN-9 download is the **test set only**: 8 variants × 4,050 images (450 per class), 224×224, plus masks. |
| F-02 | IN-9's **training data is offline**: every Dropbox link is disabled (GitHub issues #9, #11, #12; no mirror found). |
| F-03 | IN-9 **training masks were never published** (issue #7). |
| F-04 | In all three IN-9 `mixed_*` folders, the file name shows the Mixed-Next background, even in Mixed-Same and Mixed-Rand. So for IN-9 we only know the background class in Mixed-Next. |
| F-05 | IN-9's Original, Only-FG, No-FG and Mixed-* use the **same 4,050 objects**, so their comparisons are paired. |
| F-06 | **IN-9 file names are not ImageNet names.** 155 test names (2.4%) also exist in ImageNet's training set, but SIFT shows they are different photos: pure chance. IN-9 numbers are spread evenly between 0 and 49,999, and 2.4% is exactly the chance rate. So we cannot tell whether pretraining saw IN-9's test photos. (We first got this wrong twice; see EXPERIMENTS, Iteration 0b.) |
| F-07 | "Pretrained ResNet-50" numbers depend on which weights are used (issue #5). We always record the exact weight name. |
| F-08 | IN-9 maps 370 ImageNet classes to its 9 classes, very unevenly (dog 116 … fish 16). |
| F-09 | In IN-9, **object size differs a lot by class**: the object covers a median 21% of the image for insect and 50% for dog. The classes we expected to depend most on the background are also the ones with the smallest objects. |
| F-10 | IN-9 visual check: the masks let some original background into Mixed-* images; "backgrounds" can contain other objects (for example people next to instruments); tiled backgrounds look repetitive. |
| F-11 | Kaggle's ImageNet copy has bounding boxes for training images. |
| F-12 | ImageNet has enough boxed images for every IN-9 class (fish, the smallest, has 8,004). |
| F-13 | In IN-9, only images with a background strip ≥ 5.4% of the image side were used as backgrounds. Objects were not filtered. |

**For the report:** the BG-Gap is probably an *underestimate*, because the mask edge keeps a little of the original background in Mixed-Rand (F-10). The per-class BG-Gap on IN-9 is mixed up with object size (F-09).

---

## Replaced decisions (history)

### D-003 — Rebuild the IN-9 training set ourselves (2026-10-02) → replaced by D-014
**Plan:** take the ImageNet training images of IN-9's classes that have a bounding box, leave out the test images, and make masks with GrabCut (the authors' method).
**What happened:**
- Image selection worked (D-012).
- GrabCut was fast enough (0.24 s per image at 224 px) and matched the official masks well (median IoU 0.90 on 72 images).
- But we could not match the test images to their ImageNet originals: the names were not real ImageNet names (F-06). Without that, we could not work out how the test images were cropped, nor be sure no test photo ended up in our training set.

The group switched to RIVAL10 (D-014).

### D-012 — Rules for picking images for the rebuilt IN-9 (2026-10-03) → replaced by D-014
- 5,045 train + 450 validation images per class, from ImageNet images with a box.
- The mix of sub-classes (for example dog breeds) matched to the test set.
- Test images excluded by name.

The script ran on Kaggle (`src/data/build_in9.py`, output in `results/in9_rebuild/`). Excluding test images by name turned out not to be enough (F-06).
