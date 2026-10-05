# Decision log

Why the project is set up the way it is. Each decision says what we chose, what else
we considered, and why — so the report's Method section can be written from here, and
so any of us can challenge a choice later with the reasoning in front of us.

- **Status**: `Accepted` (in force) · `Proposed` (recommended, needs group sign-off) ·
  `Open` (no recommendation yet) · `Superseded by D-xxx`.
- Decisions cite the **facts** (F-xx) that motivated them. Facts are things we checked,
  with the evidence; they also feed the report's Dataset section.
- Experiments and their results live in [`EXPERIMENTS.md`](EXPERIMENTS.md).
- Never delete an entry; supersede it, so the history of our reasoning stays visible.

## Index

| ID | Decision | Status |
|---|---|---|
| [D-001](#d-001--documentation-system) | CSV as the single source of numbers; experiments and decisions in two Markdown logs | Accepted |
| [D-002](#d-002--our-own-evaluation-code-reproducing-the-official-protocol) | Our own evaluation code, reproducing the official protocol | Accepted (validated by E001) |
| [D-003](#d-003--training-data-rebuild-in-9-train-from-imagenet) | Rebuild the IN-9 training set (with masks) from ImageNet | Superseded by D-014 |
| [D-004](#d-004--validation-split-the-test-set-is-for-reporting-only) | Our own validation split; the test set is for reporting only | Principle kept; split to redo for RIVAL10 |
| [D-005](#d-005--initialisation-torchvision-imagenet1k_v1-not-v2) | Initialise from torchvision `IMAGENET1K_V1`, not V2 | **Proposed** (supported by E001/E003) |
| [D-006](#d-006--backbone-resnet-50-vs-resnet-18) | Backbone: ResNet-50 for everything (not ResNet-18) | Accepted (2026-10-03) |
| [D-007](#d-007--1000-class-models-official-mapping-unmapped--wrong) | 1000-class models: official mapping, unmapped = wrong | Accepted |
| [D-008](#d-008--uncertainty-paired-bootstrap-ci--seed-spread) | Uncertainty: paired bootstrap CI + seed spread | Accepted |
| [D-009](#d-009--mixed-next-confusion-metric) | Mixed-Next confusion metric definition | Accepted |
| [D-010](#d-010--compute-local-cpu-for-evaluation-kaggle-gpu-for-training) | Local CPU for evaluation, Kaggle GPU for training | Accepted |
| [D-011](#d-011--leakage-control-pretrained-weights-have-seen-the-test-images) | Leakage control — IN-9 question left open; on RIVAL10, 198 never-seen ImageNet-val test images give a genuine check | Moved to RIVAL10 |
| [D-012](#d-012--selection-rules-for-the-rebuilt-in-9) | Selection rules for the rebuilt IN-9 (source, exclusion, sizes, wnid mix, background pool) | Superseded by D-014 |
| [D-013](#d-013--how-our-code-reaches-kaggle) | Code reaches Kaggle by cloning the private repo with a read-only token | **Proposed** |
| [D-014](#d-014--dataset-strategy-after-the-in-9-rebuild-became-costly) | Dataset strategy: **RIVAL10 for all training and interventions; IN-9 test set for diagnosing pretrained models** | Accepted 2026-10-04 |

---

## Facts established (2026-10-02)

| ID | Fact | Evidence |
|---|---|---|
| F-01 | Our local data is the **test set only**: 8 variants + `fg_mask`, each 4,050 images (450 per class, balanced), all 224×224 JPEG. Masks are boolean 224×224 `.npy`. | `python -m src.data.audit` → `results/data_audit/summary.json` |
| F-02 | **The official training data is offline.** All 9 Dropbox links in the official README (IN-9L, Original, Mixed-*, Only-*, No-FG) and the IN-9L ResNet-50 checkpoint return `link_disabled`. GitHub issues [#9](https://github.com/MadryLab/backgrounds_challenge/issues/9), [#11](https://github.com/MadryLab/backgrounds_challenge/issues/11), [#12](https://github.com/MadryLab/backgrounds_challenge/issues/12) report the same since 2023–24; nobody in those threads found a copy, and we found no mirror on Hugging Face or Kaggle. | Checked with `curl` on 2026-10-02 |
| F-03 | **Training masks never existed publicly**; the authors suggest running `cv2.grabCut` inside each ImageNet bounding box. | [Issue #7](https://github.com/MadryLab/backgrounds_challenge/issues/7), reply by K. Xiao |
| F-04 | In **all three** `mixed_*` folders the filename's `bg_<wnid>` field is the **Mixed-Next** background (class y+1 mod 9) — 4,050/4,050 in each folder — although the pixels differ (different md5). So the background class can only be read from `mixed_next` names. | Our check; [issue #8](https://github.com/MadryLab/backgrounds_challenge/issues/8) |
| F-05 | `original`, `only_fg`, `no_fg` and the three `mixed_*` share the **same 4,050 foregrounds** → BG-Gap is a *paired* comparison. `only_bg_t`/`only_bg_b` share only 1,516 IDs with `original`, so background-only images partly come from other photos. | `summary.json` |
| F-06 | **Revised twice — open question (2026-10-04).** (1) From the filenames we first inferred that the IN-9 test images are ILSVRC-2012 training images. (2) Name matching on Kaggle then found 155 of 6,584 test IDs (2.4%) in ILSVRC-2012 train, which we read as "only 2.4% leakage". (3) **Those were name collisions, not the same photos:** SIFT matching of the 98 "seen" foregrounds against the ILSVRC files of the same name finds **0 genuine matches** (median 3 inliers; the 2 above threshold are absurd fits with 83° rotation and 0.63 anisotropy), whereas the same photo gives hundreds. IN-9 numbers are always 5 digits, **uniform over 0–49,999** (≈20% per 10k bin), and the collision rate (2.35%) equals chance (~1,300 ILSVRC files per wnid over numbers up to ~50,000 ≈ 2.6%), concentrated where ILSVRC numbering is dense (8.3% below 10k, 0.1% above 40k). **IN-9 filenames are the authors' own numbering and say nothing about ImageNet membership.** Whether the test photos are in ILSVRC-2012 train is therefore *unknown* and can only be settled by content (near-duplicate search). Lesson, learnt twice: verify identity by content, not by name. | `results/pairs/` (`src/data/compare_pairs.py`), `results/preprocessing/`, Kaggle 2026-10-04 |
| F-07 | Published numbers for "pretrained ResNet-50" depend on **which weights**: a user got Mixed-Same 91.0 / Mixed-Rand 84.3 instead of the README's 86.2 / 78.9; the authors attribute it to updated timm weights. | [Issue #5](https://github.com/MadryLab/backgrounds_challenge/issues/5) |
| F-08 | The 1000→9 mapping covers 370 ImageNet classes, very unevenly (dog 116, bird 52, … primate 20, fish 16); the other 630 map to −1. | `src/data/in_to_in9.json` (official) |
| F-09 | **Foreground size differs strongly by class**: median mask area insect 21%, bird 23%, fish 27% … dog 50%, primate 50%. The classes CONTEXT.md expects to rely most on background are also the ones with the *smallest objects*. | `results/data_audit/fg_area_per_class.csv`, `figures/fg_area_per_class.png` |
| F-10 | Qualitative (see `figures/in9_variants_grid.png`): (a) GrabCut masks are imperfect and carry pixels of the *original* background into Mixed-* images; (b) "backgrounds" contain other objects — e.g. people in musical-instrument scenes; (c) Only-BG-T tiling creates repetitive, unnatural textures. | Visual inspection |
| F-11 | The [Kaggle ImageNet Object Localization Challenge](https://www.kaggle.com/competitions/imagenet-object-localization-challenge/data) data includes the ILSVRC training images and `LOC_train_solution.csv` with **bounding boxes for training images**, using the same IDs as IN-9 (e.g. `n02017213_7894`). | Kaggle data description |
| F-12 | Boxed ILSVRC-2012 training images per IN-9 class (`LOC_train_solution.csv`): dog 65,494 · bird 27,942 · wheeled vehicle 23,144 · reptile 17,819 · carnivore 19,459 · insect 16,269 · musical instrument 12,838 · primate 10,690 · **fish 8,004**. Every class exceeds the 5,495 per class IN-9 used (5,045 train + 450 test). So the paper's per-class size was not set by box availability in ILSVRC-2012; perhaps by filtering (e.g. boxes too large to leave a background strip for Only-BG-T), or by a different source. | Kaggle notebook output, 2026-10-03 |
| F-13 | **The authors filtered the *background* pool, not the foreground pool.** The 1,516 test images used both as foreground and as background all have a free strip ≥ 5.4% of the image side outside their mask's bounding rectangle; among the other 2,534 foregrounds, 18.7% have < 5% (so no Only-BG-T background could be cut from them). All 2,562 identifiable Mixed-Next backgrounds come from the Only-BG-T pool. Total distinct test image IDs: 6,584 (4,050 foregrounds ∪ 4,050 backgrounds). | Local check on `fg_mask`, 2026-10-03; `src/data/in9_test_ids.csv` |

Implications we must carry into the report:
- From F-06 (revised twice): we do not yet know whether the test photos are in ILSVRC-2012 train, nor
  whether some are inside our rebuilt training selection under another name. Both need a content-based check.
- From F-09: a per-class BG-Gap ranking (D2) cannot be read as "context consistency"
  without controlling for object size. Plot per-class BG-Gap against median FG area.
- From F-10a: Mixed-Rand still contains some original-background pixels around the
  object, so the BG-Gap is probably a **lower bound** on background reliance.

---

## D-001 — Documentation system
**Date** 2026-10-02 · **Status** Accepted

**Context.** Henrik grades the iterative reasoning ("the log *is* the report"), and
reconstructing it in December produces a flatter story. We also want every number in
the report to be traceable.

**Decision.**
- `results/experiments.csv` is the **only** source of numbers: one row per run, written
  by `src/eval/evaluate.py`, never by hand. `results/per_class.csv` holds the per-class
  breakdown; `results/runs/<run_id>/predictions.csv.gz` stores every per-image prediction.
- `docs/EXPERIMENTS.md`: narrative log, one entry per iteration with the CONTEXT.md §6
  template. Its results table is **regenerated from the CSV** automatically.
- `docs/DECISIONS.md` (this file): non-experimental choices and the facts behind them.

**Why.** A hand-copied table drifts from the CSV within a week. Storing per-image
predictions means any new metric (another CI, a new per-class cut) can be computed later
without re-running a model. Hypotheses and predictions are written *before* running,
which is the only way the log can show genuine predictions rather than post-hoc stories.

---

## D-002 — Our own evaluation code, reproducing the official protocol
**Date** 2026-10-02 · **Status** Accepted — validated 2026-10-03 by E001

**Context.** The official `in9_eval.py` / `challenge_eval.py` need CUDA plus the
`robustness` library, print one accuracy per call, and do not save per-image predictions.

**Options.** (a) Use the official scripts as they are. (b) Write our own and validate it
against the published numbers.

**Decision.** (b): `src/eval/evaluate.py` evaluates all 8 variants in one call, with the
official protocol: no resize/crop (images are already 224×224), ImageNet mean/std
normalisation, and for 1000-class models the IN-9 class of the ImageNet argmax (D-007).

**Why.** We need per-image predictions for the paired CI (D-008), Mixed-Next confusion
(D-009) and per-class metrics, and evaluation must run on a CPU laptop as well as on
Kaggle. **Validation:** Iteration 0 / E001 must reproduce the README's ResNet-50 row;
if it does not, this decision is reopened.
**Outcome (E001):** Original 95.5 / Mixed-Same 86.2 / Mixed-Rand 78.9 / BG-Gap 7.4
vs README 95.6 / 86.2 / 78.9 / 7.3 — reproduced within 0.15 pp.

**Not covered yet.** The adversarial-background "challenge accuracy" (`challenge_eval.py`
tries backgrounds for every foreground) is far too slow on CPU; we will add it on GPU for
final models only.

---

## D-003 — Training data: rebuild IN-9 train from ImageNet
**Date** 2026-10-02 · **Status** Superseded by D-014 (2026-10-04)

> **Superseded by D-014 (2026-10-04).** The group moved the training experiments to RIVAL10; the IN-9
> training rebuild is abandoned. Kept for the record: it explains why we switched.


**Context.** F-02: no training data. F-03: training masks never existed anyway. Phases
3–5 of our plan (background randomisation, segmentation head, saliency penalty) all need
training masks.

**Options considered.**

| Option | Pros | Cons |
|---|---|---|
| a. Wait / ask the authors | No work | Issues open for 2+ years with no reply; blocks Phase 0 |
| b. Split the 4,050 test images into train/test | Immediate | Destroys the benchmark we want to report on; tiny |
| c. "IN-9L-style": all ImageNet train images of the 370 classes, no masks | Simple; enough for Phases 0–2 | Blocks every mask-based intervention (Phases 3–5); different image set later would break "change one thing" |
| d. Switch to Waterbirds | Ready-made, has group labels | Loses the 8-variant evaluation, which is the core of our question |
| **e. Rebuild IN-9 train following the paper's recipe, with masks** | Same distribution as the official test set; masks for every training image; we know each training image's background class | ~1–2 days of one-off data work |
| f. *(suggested by the group, 2026-10-03)* [Oxford-IIIT Pets](https://www.robots.ox.ac.uk/~vgg/data/pets/): 37 cat/dog breeds, ~7.4k images, a pixel trimap for every image | Real annotated masks; small and fast | Breeds barely correlate with background (all pets in similar home scenes), so there is little shortcut to measure or fix; no IN-9 variants, losing the replication anchor (E001) and the paper's benchmark; ~100 training images per class. As a *controlled-correlation* arm it adds little over Waterbirds, already our stretch option |
| g. *(suggested by the group, 2026-10-03)* ForNet from [ForAug](https://arxiv.org/abs/2503.09399) (Nauen et al., 2025): Grounded-SAM foregrounds + LaMa-inpainted backgrounds for all of ImageNet | Masks of higher quality than GrabCut; covers our 370 classes | Released as **744 GB of patch files** applied to ImageNet (beyond Kaggle's disk); regenerating only our ~49k images needs Grounded SAM + LaMa on GPU (~5.3k img/h on an H100, so tens of T4 hours). Its masks (SAM) and backgrounds (inpainted) differ from how the official test was made (GrabCut, tiled strips, F-10), a train/test mismatch that would confound every background intervention |

**Decision (proposed).** Option e, on Kaggle, from the ImageNet LOC data (F-11):
1. Keep ImageNet training images of the 370 mapped classes that have a bounding box.
2. **Exclude every image ID used in the official test set** (all variants, incl. the
   `only_bg_*` IDs) — the test images may be in ImageNet train (F-06); keep the check either way.
3. Balance the classes (the paper used 5,045 per class).
4. Foreground masks: `cv2.grabCut` initialised with the bounding box (the authors' method, F-03).
5. Generate background-swapped training images **on the fly** in the data loader
   (foreground + mask pasted on another image's background) instead of storing every
   variant. This is what makes I5/I6 cheap and lets us choose the background's class
   ourselves (needed for I9 and for a validation Mixed-Next).

**Why.** It is the only option that keeps the official test set untouched *and* makes the
mask-based half of the project possible.
Options f and g (2026-10-03) were rejected for the reasons in the table. ForAug is nonetheless the closest
recent related work: its recombination is our I5 at scale, with position/scale changes added. Read it
for the report's related work and as prior evidence for our hypothesis. It is bounded, one-off work, and it builds
exactly the background/foreground control the project is about.

**Consequences / risks.**
- Our training set will not be byte-identical to the authors' (different GrabCut runs).
  The **test set stays official**, so all evaluation numbers remain directly comparable;
  trained-model numbers are comparable to the paper's only approximately. State this in
  the report.
- GrabCut cost: measured, see the effort estimate below.
- **Validation of our pipeline before using it:** the 4,050 test images have official
  masks. Run our GrabCut on them (using their ImageNet boxes, mapped to the 224×224
  crop) and report the mean IoU against the official masks. A high IoU lets us claim our
  training masks come from the same process; a low one is itself worth a sentence in the
  report.
- Kaggle requires accepting the competition rules to attach the data. ImageNet is for
  non-commercial research — fine for a course project.
- Mitigation if it stalls: option c for Phases 0–2 while masks are being built.

**Effort estimate (2026-10-03).** GrabCut timed on 72 official test images (8 per class),
one CPU core, box = official mask's bounding box + 5%: **0.24 s/image at 224 px,
1.17 s/image at 448 px** (≈ typical ImageNet size), 0 failures. Images to process:
~49k (45,405 train + ~4k validation). *(Originally ~54k incl. ~8k for D-011 Control A, dropped after the F-06 revision.)*

| Step | Work (h) | Notes |
|---|---|---|
| 1. Kaggle access: accept competition rules, phone verification, attach data, explore files | 0.5–1 | |
| 2. Work out how the 224×224 IN-9 images were made from the ImageNet originals (resize vs crop), by matching test images to their originals | 1–2 | Our train must match the test distribution |
| 3. Selection: 370 classes → IN-9, images with a box, exclude all test IDs (assert), balance, train/val split | 2–3 | Tells us whether every class reaches 5,045 images |
| 4. GrabCut + Only-BG-T tiling, tried on 100 images with a visual check | 3–4 | Tiling as described in the paper |
| 5. Full run | unattended | ~1 h at 224 px, ~4.5 h at full resolution, on one 4-core Kaggle session (core count to verify); split over 3 accounts if needed |
| 6. Validation: IoU vs official test masks with the real ImageNet boxes, counts, visual grid | 1–2 | |
| 7. Package as a private Kaggle Dataset + training data loader | 1–2 | |
| **Total** | **~9–14 h of work + 1–5 h of compute** | ≈ 2–3 days for one person; 1–2 days split among three (steps 2, 3, 4 can run in parallel) |

What could make it longer: step 2 may have no exact answer (fall back to a standard
resize + centre crop and say so); a class with fewer than 5,495 boxed images (smaller
balanced set); friction getting Kaggle access.

**Update after the F-06 check (2026-10-03).** IN-9 was most likely built from full ImageNet, while we
build from ILSVRC-2012 (same 370 classes, same kind of photos, different pool): state this in the report.
Only 2.4% of test images have their original in ILSVRC-2012 (98 foregrounds, exact list in `test_overlap.csv`), which is still enough for step 2
(compare pixels to infer resize vs crop). Only 72 test images have an ILSVRC box, so the step-6 IoU
validation with real boxes will be small; report it with its CI.

**Step 2 log (2026-10-04).** (i) Template matching of the 98 name-matched test images against simple
preprocessings (direct resize; aspect-preserving resize + best window, short side 224–448) matched none
(median NCC 0.05 / 0.37; `results/preprocessing/`). (ii) SIFT showed why: they are different photos (F-06).
Step 2 therefore needs the real originals, found by content — the same search as the leakage question.

**Preliminary mask quality.** Same 72 images: IoU against the official masks has a median
of **0.90** (mean 0.77 at 224 px, 0.82 at 448 px), but 10% of images fall below
0.31 / 0.55. This is optimistic, because our box came from the official mask (real
ImageNet boxes are looser). The heavy tail matches F-10a: GrabCut fails on some images,
in our pipeline and in the official one.

---

## D-004 — Validation split; the test set is for reporting only
**Date** 2026-10-02 · **Status** Principle accepted; the concrete split is redone for RIVAL10 (D-014)

> **Update (2026-10-04).** RIVAL10 ships only train and test, so validation will be carved out of RIVAL10's
> train split (to be decided when we build the loader). The rule stands: select on validation, report on test.

**Revision (2026-10-03).** Instead of holding out ~10% of the 5,045 training images per class, the
validation set is drawn *in addition*: 450 per class, the same size as the official test (D-012). The
training set then has exactly IN-9's size (45,405), and validation and test have the same shape.

**Decision.** Hold out ~10% of our rebuilt training set (stratified by class) as
validation, and build validation Mixed-Same / Mixed-Rand / Mixed-Next from it with our
masks. All model selection (checkpoint, λ, augmentation strength, early stopping) uses
validation only. The official test set is evaluated every epoch for the learning-dynamics
analysis (D3 in CONTEXT.md), but **never used to choose anything**.

**Why.** Selecting on the test set would make the reported BG-Gaps optimistic, and the
Lab 2 worksheet already committed us to "test set only for the final comparison".
Logging test metrics per epoch without selecting on them keeps D3 possible without leakage.

---

## D-005 — Initialisation: torchvision `IMAGENET1K_V1`, not V2
**Date** 2026-10-02 · **Status** **Proposed** — evidence added 2026-10-03

**Context.** Torchvision ships two ResNet-50 weight sets. V1 is the classic one (76.1%
ImageNet top-1). V2 (80.9%) was trained with TrivialAugment, Mixup, CutMix, random
erasing, label smoothing, EMA and a much longer schedule.

**Decision.** Fine-tune from V1 and always record the exact weight name (F-07).

**Why.** V2's recipe *is* the treatment of our Phase 2 (generic augmentation). Starting
from V2 would build part of the intervention into every condition, including the
baseline. V1 is also the checkpoint the paper and README used.

**Evidence (2026-10-03).** E001 confirms V1 is the README checkpoint (numbers reproduced
within 0.15 pp). E003 shows V2 already has a significantly smaller BG-Gap than V1
(−1.9 pp, paired CI [−3.1, −0.7]) and a higher Only-BG-T: the training recipe changes
background reliance by itself, so starting from V2 would contaminate every condition.

---

## D-006 — Backbone: ResNet-50 vs ResNet-18
**Date** 2026-10-02 · **Status** Accepted 2026-10-03 — **ResNet-50** (was Open)

**Context.** The Lab 2 worksheet chose ResNet-18; CONTEXT.md chose ResNet-50. Whatever
we pick must stay fixed for the whole project (rule 1: change one thing per run). It was
left Open on 2026-10-02 only because two group documents disagreed and we did not want to
override one silently.

**Decision.** ResNet-50 for every reported result. Debugging uses a 10% data subset with
ResNet-50, never a smaller backbone.

**Why.**
1. Our question builds on Xiao et al., and the baseline we replicate is theirs: every
   reference number (paper tables, README) is ResNet-50, and E001 already reproduces it.
   With another backbone, Phase 0 would replicate nothing.
2. E002 shows that backbones differ significantly in background reliance, so ResNet-18
   results would not transfer to the paper's numbers.
3. The only argument for ResNet-18 was compute, and the budget fits (table below).

**Consequences.** Tell the TA we changed from the Lab 2 worksheet, and why. The expensive
part becomes the from-scratch control (D-011, Control B). Fallback, only if Kaggle timing
makes ResNet-50 unaffordable: switch *everything* to ResNet-18 — never mix the two.

| | ResNet-50 | ResNet-18 |
|---|---|---|
| Comparable with the paper / README tables | Yes, directly | Only through our own E002 |
| Cost per fine-tuning run | ~3× | 1× |
| Runs affordable (3 seeds × ~10 conditions ≈ 30 runs) | Est. ~45 min/run on a T4 → ~23 GPU-h; Kaggle gives ~30 GPU-h/week **per account**, and we are 3 | Comfortably |

The ~45 min/run is an estimate; measure the real time per epoch in the first Kaggle run.

**Evidence (2026-10-03, E002).** Pretrained ResNet-18 has a BG-Gap 3.3 pp larger than
ResNet-50 (paired CI [+1.9, +4.9]), with the same per-class pattern. The two are not
interchangeable.

---

## D-007 — 1000-class models: official mapping, unmapped = wrong
**Date** 2026-10-02 · **Status** Accepted

**Decision.** For a 1000-class model the IN-9 prediction is the IN-9 class of the
ImageNet argmax; if that ImageNet class is outside IN-9 (630 of 1000, F-08) the
prediction counts as wrong. We also store the 9-way aggregated probabilities per image.

**Why.** It is the official protocol, so E001 can be compared with the README. The
alternative ("argmax restricted to the 370 mapped classes") is more lenient and can be
computed later from the stored probabilities without re-running anything.

**Sensitivity (2026-10-03, `python -m src.eval.readout`).** The readout matters a lot for
background-only variants: E001's Only-BG-T is 15.9% officially but 48.3% with the argmax
of aggregated IN-9 probabilities, because 74% of its background-only predictions are
ImageNet scene classes outside IN-9. We keep the official readout for headline numbers and
report the aggregated one as a sensitivity check. The issue disappears for our fine-tuned
9-way models, which have no out-of-IN-9 classes to escape to.

---

## D-008 — Uncertainty: paired bootstrap CI + seed spread
**Date** 2026-10-02 · **Status** Accepted

**Decision.** Two kinds of noise, reported separately:
- *Test-set sampling noise*: 95% paired-bootstrap CI on the BG-Gap (2,000 resamples of
  the 4,050 foregrounds, each keeping its Mixed-Same/Mixed-Rand pair; F-05).
- *Training noise*: 3 seeds per trained condition, reported as mean ± std.
A difference between conditions is only claimed if it exceeds the seed-to-seed spread
(CONTEXT.md rule 3).

**Why.** The pairing makes the CI much tighter than treating the two accuracies as
independent, and is the honest unit of resampling. The bootstrap says nothing about
training randomness, hence seeds.

---

## D-009 — Mixed-Next confusion metric
**Date** 2026-10-02 · **Status** Accepted

**Decision.** On Mixed-Next the background always comes from class y+1 (mod 9) (F-04).
We report the **share of errors** (excluding unmapped predictions) that go to that
class, against a 12.5% baseline (errors spread evenly over the 8 wrong classes), plus
the raw rate of predicting the background's class.

**Why.** An accuracy drop only says "the background hurts". Errors landing on the
*background's* class say the model is reading the background — direct evidence of the
shortcut. Only Mixed-Next allows it, because only there do we know the background class.

---

## D-010 — Compute: local CPU for evaluation, Kaggle GPU for training
**Date** 2026-10-02 · **Status** Accepted

**Decision.** The local machine has no GPU: it runs evaluation of pretrained models, the
data audit and small GradCAM batches (ResNet-50 ≈ 20 img/s on CPU, ~27 min for all
8 variants). All training runs on Kaggle (CONTEXT.md §9).

The Python environment lives **outside OneDrive** (`C:\Users\joelb\venvs\dlvr`), because
syncing thousands of small files slows everything down and can corrupt files mid-write.
**Recommended:** move `backgrounds_challenge_data/` out of OneDrive too (set `IN9_ROOT`
to its new location) before the rebuilt training data (several GB) arrives.

---

## D-011 — Leakage control: pretrained weights have seen the test images
**Date** 2026-10-03 · **Status** Accepted, **revised the same day**

**Revision (2026-10-03).** The premise turned out mostly false: only ~4% of the test images are in
ILSVRC-2012 train (F-06, revised). Changes to the plan below:
- Fine-tuning-level exclusion: **kept** (cheap and still correct).
- Control A (new unseen test set from ImageNet val): **dropped**. The official test set is already ~96%
  unseen. Replaced by a free sensitivity check: D-003 step 3 gives the exact list of test images present in
  ILSVRC-2012 train; we report headline metrics with and without them, and the seen-vs-unseen difference
  (wide CI, ~170 seen images).
- Control B (from scratch): **no longer needed for leakage**. It stays in the backlog only for its original
  reason (CONTEXT.md D6: separate reliance inherited from pretraining from reliance created by
  fine-tuning), as an optional experiment.

**Reopened (2026-10-04, later).** The 155 "seen" images behind the outcome below were name collisions
(F-06), so Iteration 0b compared a *random* subset with the rest and says nothing about leakage. Control A's
question (which test photos did pretraining see?) is open again; a content-based near-duplicate search is the
way to answer it.

~~**Outcome (2026-10-04, Iteration 0b).** Removing the 155 seen test images changes every metric of
E001–E003 by ≤ 0.25 pp (BG-Gap ≤ 0.24 pp). Pretraining leakage is negligible for our claims; no further
leakage control is planned. We report this check in the appendix and re-run `python -m src.eval.leakage`
on the final models.~~ *(invalid, see above)*

The original reasoning is kept below for the record.

**Context.** F-06 (under verification): *if* the IN-9 test images are in ILSVRC-2012 train, every
ImageNet-pretrained backbone has trained on them, with their original backgrounds. This
affects the original paper and every result on this benchmark equally. Still, a reader of
our report can fairly ask whether our conclusions depend on it.

**Two levels of leakage.**

| Level | What | Avoidable? | How we handle it |
|---|---|---|---|
| Fine-tuning | Test images inside our training set | Yes | D-003 excludes every test ID (all variants, incl. `only_bg_*`); the build script asserts train ∩ test = ∅ |
| Pretraining | Pretrained weights have seen the test images | Not with ImageNet weights | Comparative claims + the two controls below |

**Decision.**
1. Headline claims are **comparative**: the change in a metric relative to a baseline that
   starts from the same weights. A bias shared by all conditions largely cancels in that
   difference. Absolute numbers are reported with the caveat.
2. **Control A — unseen images.** Build a second IN-9-style test set from ImageNet
   *validation* images, which no pretrained model trained on (boxes in
   `LOC_val_solution.csv`): 450 per class like the official set (the smallest class, fish,
   has 16 × 50 = 800 validation images). To compare like with like, also re-process the
   official test images with *our* pipeline, then evaluate the same models on seen vs
   unseen images (unpaired CIs: the images differ).
3. **Control B — from scratch.** Train the same backbone from random initialisation on
   our rebuilt IN-9, for the baseline and the key intervention only, and check that the
   intervention's effect has the same sign as with pretrained weights.

**Predictions** (to compare against when the controls run):
- Leakage negligible: BG-Gap and Only-BG-T agree on seen vs unseen images within their CIs.
- Pretraining memorised *objects*: Original / Only-FG higher on seen images, BG-Gap about
  the same (object memory helps Mixed-Same and Mixed-Rand equally, so it cancels).
- Pretraining memorised *backgrounds*: Only-BG-T higher on seen images; the BG-Gap may
  shift either way, since the Mixed backgrounds also come from seen photos.

**Why.** It turns a disclaimer into a measurement. Control A reuses the D-003 pipeline,
so it costs little extra. Spotting a confound in the benchmark and designing the control
for it is exactly the iterative loop the course assesses.

**Cost.** Control A: +3–4 h of work and ~8k extra GrabCut images (+0.5–2 h compute) on
top of D-003. Control B is the expensive one: ResNet-50 from scratch needs far more
epochs than fine-tuning (the paper used 200 on IN-9L). Estimate it on Kaggle after the
first fine-tuning runs and cap it explicitly (e.g. baseline + one intervention, a fixed
epoch budget), documenting the cap.

---

## D-012 — Selection rules for the rebuilt IN-9
**Date** 2026-10-03 · **Status** Superseded by D-014 (2026-10-04); implemented in `src/data/build_in9.py` and run on Kaggle 2026-10-03

> **Superseded by D-014 (2026-10-04).** The group moved the training experiments to RIVAL10; the IN-9
> training rebuild is abandoned. Kept for the record: it explains why we switched.


**Context.** D-003 step 3. The authors' exact selection procedure is not published, so every rule
below either copies what we can observe in the official test set or is the simplest neutral choice.

**Rules.**
1. **Source.** ILSVRC-2012 training images (Kaggle LOC data) of the 370 IN-9 wnids with at least one
   box of their own wnid (F-11, F-12).
2. **Exclusion.** Drop all 6,584 official test IDs, foregrounds and backgrounds alike (F-13),
   matching IDs without zero padding (F-06). The script asserts that none survives.
3. **Sizes.** Per class 5,045 train (as IN-9) + 450 validation (as the official test) — D-004.
4. **Fine-class mix.** Within each IN-9 class, sample so that the mix of ImageNet wnids matches the
   official test foregrounds (stratified, deficits filled at random). *Why:* IN-9 probably comes from
   full ImageNet (F-06), whose mix of e.g. dog breeds may differ from ILSVRC-2012's box pool; a
   different mix would be a train/test shift that has nothing to do with backgrounds. We report the
   total-variation distance to the test mix before and after matching.
5. **No geometric filter on foregrounds**, as in the official set (F-13).
6. **Background pool.** Images whose largest strip outside the union of their boxes is ≥ 5% of the
   image side are flagged `bg_ok` and are the only ones used as backgrounds (for Only-BG-T and for
   background swaps during training). 5% is close to the smallest strip in the official background
   pool (5.4%, measured on mask rectangles, which are tighter than boxes); the authors' exact rule is
   not published.
7. **Reproducibility.** Seed 0; every count, the overlap and the mix distances go to `summary.json`.

**Also produced:** `test_overlap.csv`, test IDs whose *name* exists in ILSVRC-2012 train. **Correction
(2026-10-04):** these are name collisions, not the same photos (F-06); the column `in_ilsvrc_train` means
"same file name", nothing more.

**Rule 2 is not enough (2026-10-04).** Excluding test images *by name* does not protect the training set: if
the test photos are ILSVRC images under other names, some may be among our 45,405 training images. Before
any training we must run a **content-based near-duplicate check** between the test set and our selection,
and drop whatever it finds.

**Result of the Kaggle run (2026-10-03, seed 0).**

| Class | Boxed candidates | After excluding test | Train / val | TV to test wnid mix: pool → selection | `bg_ok` |
|---|---|---|---|---|---|
| dog | 65,494 | 65,483 | 5,045 / 450 | 0.260 → 0.003 | 91.7% |
| bird | 27,942 | 27,933 | 5,045 / 450 | 0.162 → 0.001 | 98.5% |
| wheeled vehicle | 23,144 | 23,136 | 5,045 / 450 | 0.171 → 0.001 | 93.9% |
| reptile | 17,819 | 17,811 | 5,045 / 450 | 0.153 → 0.001 | 94.6% |
| carnivore | 19,459 | 19,454 | 5,045 / 450 | 0.144 → 0.001 | 94.7% |
| insect | 16,269 | 16,259 | 5,045 / 450 | 0.139 → 0.001 | 97.3% |
| musical instrument | 12,838 | 12,830 | 5,045 / 450 | 0.185 → 0.001 | 86.6% |
| primate | 10,690 | 10,682 | 5,045 / 450 | 0.091 → 0.001 | 92.5% |
| fish | 8,004 | 7,999 | 5,045 / 450 | 0.123 → 0.018 | 97.0% |

- Exactly the 72 boxed test images were excluded (11+9+8+8+5+10+8+8+5).
- Matching the wnid mix mattered: the unmatched box pool is 0.09–0.26 away from the test mix.
  Fish keeps a small residual (0.018) because some fish wnids have too few candidates.
- 86.6–98.5% of the selected images can serve as backgrounds; the pool is large in every class.
- Outputs to keep in the repo (they define our training set): `selection.csv`, `test_overlap.csv`,
  `summary.json` → `results/in9_rebuild/`.

---

## D-013 — How our code reaches Kaggle
**Date** 2026-10-03 · **Status** **Proposed**

**Context.** All training and the dataset build run on Kaggle, but the repo is private. Pasting code
into notebook cells is error-prone: it is how a recursive `glob` over the whole ImageNet mount (which
hangs for 30+ min) slipped into a cell on 2026-10-03.

| Option | Pros | Cons |
|---|---|---|
| Paste cells by hand | No setup | Code drifts from the repo; no commit recorded; easy to break |
| Upload the code as a Kaggle Dataset | No token | Re-upload after every change; drifts |
| Make the repo public | `git clone` just works | Course work visible to everyone before the deadline |
| **Clone the private repo with a read-only token stored as a Kaggle Secret** | Same code locally and on Kaggle; every run records its commit (`git_commit` in the CSV) | One-time setup (~5 min) per person |

**Decision (proposed).** Last option: a GitHub *fine-grained* token restricted to this repository with
read-only *Contents* permission, stored as the Kaggle Secret `GITHUB_TOKEN`. Notebooks clone the repo,
remove the token from the clone's remote URL, and run modules with `python -m ...`. Code changes go
through git (commit + push) before a Kaggle run.

**Lesson recorded:** never use recursive `glob` on `/kaggle/input`; the ImageNet root is
`/kaggle/input/competitions/imagenet-object-localization-challenge`.

---

## D-014 — Dataset strategy after the IN-9 rebuild became costly
**Date** 2026-10-04 · **Status** **Accepted 2026-10-04 — option D (RIVAL10)**, group decision (tell the TA, since the Lab 2
worksheet named IN-9)

**Context.** Rebuilding IN-9's training set keeps uncovering problems (F-02, F-03, F-06 revised twice).
Part of the cost came from chasing an *exact* replication of the authors' pipeline (matching their
preprocessing, quantifying pretraining leakage); those parts are optional. What is *not* optional before
training on a rebuilt IN-9: a content-based check that no test photo is in our training selection (D-012),
and GrabCut masks + background strips for the mask-based interventions.

| | A. Keep IN-9, cut to the essentials | B. Switch to Waterbirds | C. Hybrid |
|---|---|---|---|
| What | Content check test vs selection; GrabCut + strips; standard preprocessing, documented (no reverse-engineering) | All experiments on Waterbirds (Sagawa et al., 2020) | IN-9 for *diagnosis* of pretrained models (done: E001–E003, Iteration 1); Waterbirds for *all interventions* |
| Data work left | Two scripts + Kaggle runs (≈1 week before the first fine-tuned model) | Download (HF `grodino/waterbirds`, 0.49 GB); CUB masks for mask-based interventions | As B |
| Images | Natural, 9 classes, 8 official test variants | Synthetic composites (CUB bird on Places scene), 2 classes, 2 background types | Both |
| Masks | GrabCut (ours) | CUB segmentations (public; alignment to be verified) | CUB |
| Replication anchor | E001 (done) | Published ERM / Group DRO worst-group numbers | Both |
| Speed per run | ~45 min (est.) | Minutes (4,795 training images) | Minutes |
| Effect sizes | BG-Gap 7–14 pp; interventions may move it by a few pp (risk: within seed noise) | Large by design (95% train correlation; worst-group gaps of tens of pp) | Large |
| Group DRO (I9) | Needs our own group labels | Native (bird × place groups) | Native |
| Main risk | More surprises in the rebuild; small effects | Background reliance partly *by construction*; less natural | Two datasets in one story |

Discarded alternatives (2026-10-03/04): Oxford-IIIT Pets and ForNet (D-003, options f, g); NICO++ /
MetaShift (natural contexts but no masks or foreground/background variants, so no mask-based interventions).

**Recommendation (Claude, 2026-10-04): C.** It ends the data forensics without discarding what IN-9 already
gave us. The report reads naturally: *natural images show that the problem exists and how it is structured*
(IN-9: capacity, readout, object size) → *a controlled lab tests which interventions fix it* (Waterbirds,
where correlation strength can even become a knob). Interventions and their comparison all live on one
dataset, so "change one thing" holds. Cost: the main comparison runs on synthetic composites — a limitation
to state. If the group prefers A, the cheapest next step is a ~10-minute content probe on Kaggle: if the
test photos are not ILSVRC images, A also simplifies a lot.

**Update (2026-10-04, later): option D — RIVAL10** (suggested by the group). Moayeri, Pope, Balaji, Feizi,
*A Comprehensive Study of Image Classification Model Sensitivity to Foregrounds, Backgrounds, and Visual
Attributes*, CVPR 2022 ([site](https://mmoayeri.github.io/RIVAL10/), [code](https://github.com/mmoayeri/RIVAL10)).

| | D. RIVAL10 as the lab, IN-9 kept for diagnosis |
|---|---|
| Data | 10 CIFAR-10-like classes, each = 2 ImageNet synsets (e.g. ship = ocean liner + container vessel); **21,178 train / 5,306 test** (official split); one 504 MB zip (download verified 2026-10-04) |
| Images | Natural ImageNet photos with natural class–background correlations (planes/sky, ships/water, zebras/savanna, frogs/leaves) |
| Masks | **Human-annotated `entire-object` mask for every train and test image**, plus 18 attribute masks — no GrabCut, no box mapping |
| What it unlocks | Every mask-based intervention (I5–I8) and GradCAM mask energy (D1) directly; IN-9-style test variants (Only-FG, No-FG, Only-BG, Mixed-*) built once from the masks and evaluated with our existing pipeline; the paper's FG-vs-BG noise sensitivity as an extra metric |
| Replication anchor | The paper's foreground/background sensitivity results for ResNet-50 (and E001–E003 on IN-9 for the motivation) |
| Speed | ~21k training images → minutes per epoch |
| Leakage | **Known and mostly present:** file names here are real ImageNet IDs. Test = 5,108 ILSVRC-2012 *train* images (seen by every ImageNet-pretrained backbone) + **198 ILSVRC-2012 *val* images (never seen)**, 17–26 per class; train = 20,387 + 791. The 198 give a *genuine* seen/unseen check (what Iteration 0b tried and could not do on IN-9). Plus comparative claims and, if budget allows, a from-scratch control (cheap at this size) |
| Costs / risks | One design choice to document: how to fill the hole left by the object when building Mixed-* backgrounds (tiling as in IN-9, or OpenCV inpainting). Mask quality to be checked visually. Research-only licence: no redistribution, so the data never goes into git and each of us downloads it ourselves |

**Revised recommendation (Claude, 2026-10-04): D.** It is what we wanted from IN-9 (natural images, foreground /
background separation, masks for the interventions) without the data forensics, and it keeps the hybrid's
structure: IN-9 diagnoses pretrained models in natural images (done), RIVAL10 hosts every intervention and its
comparison. Waterbirds stays as the stretch "controlled correlation strength" arm.

**Verified after downloading (2026-10-04).** Zip 482 MB, extracted to `C:/Users/joelb/data/RIVAL10` (outside
OneDrive and the repo; research-only licence, never committed). Layout: `{train,test}/ordinary/` (image + attribute
labels, merged attribute mask, attribute-mask dict) and `{train,test}/entire_object_masks/` (one mask per image,
same file name). 80 train / 20 test masks have no image, so the usable set is **21,098 train / 5,286 test**, every
image with an object mask; classes balanced (~2,120 / ~530 each; truck slightly fewer). Images and masks are
224x224. Object area: median 34% of the image (p10 10-12%, p90 66-67%), close to IN-9's 36%. Visual check of 20
test images (2 per class): masks are hand-drawn polygons, centred on the right object even when it is small (5-6%)
or occluded, slightly generous at the boundary (a thin halo of background, as with IN-9's GrabCut masks, F-10a).
Class-background correlations are visible (ships with cranes and water, deer and zebras on grass, planes on tarmac).

**Decision (2026-10-04, group).** Option D. RIVAL10 hosts the fine-tuned baseline and every intervention;
the official IN-9 test set stays for evaluating *pretrained* models (E001–E003, Iteration 1), which needs no
training data.

**What changes in the backlog (CONTEXT.md §7).** Nothing becomes impossible; some things change form.

| Item | On RIVAL10 |
|---|---|
| D1 mask energy, D7 saliency sanity check | Feasible, with human masks instead of GrabCut |
| D2 per-class BG-Gap (+ object-size control) | Feasible on the Mixed-Same / Mixed-Rand variants we build; object area from the masks |
| D3 learning dynamics | Feasible: our test variants are evaluated every epoch |
| D4 Mixed-Next confusion | Feasible and *better*: we choose every background's class, so "follows the background" is measurable on Mixed-Rand too |
| D5 linear probe on Only-BG images | Feasible (Only-BG built from the masks, train and test) |
| D6 frozen vs fine-tuned, pretrained vs scratch | Feasible; from scratch is cheap at 21k images |
| I1–I4 generic augmentation | Feasible, no masks needed |
| I5–I8 mask-based interventions | Feasible: masks exist for every training image |
| I9 Group DRO | Needs groups, which natural images do not have (every image is "aligned"); only meaningful with composited training images (object × background class). Same limitation as on IN-9 |
| Adversarial-background challenge | Rebuildable on RIVAL10 (every foreground × every background), but no published leaderboard to compare with |

**What we give up.** (1) Test variants made by someone else: on RIVAL10 we build Only-FG, No-FG, Only-BG and
Mixed-* ourselves, so our choices (how to fill the hole the object leaves) shape the numbers; we document them
and can check sensitivity to them. (2) Number-to-number comparison of *trained* models with Xiao et al.'s tables
(it was never possible without their training data). The replication we have is E001 on IN-9.

