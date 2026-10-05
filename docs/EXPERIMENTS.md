# Experiment log

Every number in the report must come from this file (and the CSV behind it).

- **Numbers**: [`results/experiments.csv`](../results/experiments.csv) (one row per run) and
  [`results/per_class.csv`](../results/per_class.csv). Written automatically by
  `python -m src.eval.evaluate`; never edit them by hand.
- **Reasoning**: the iteration entries below, written with the CONTEXT.md §6 template
  *before* running (hypothesis + prediction), then completed with the result.
- **Decisions** that are not experiments (dataset, model, protocol) live in
  [`DECISIONS.md`](DECISIONS.md) and are referenced here by ID (e.g. D-003).

Metric definitions (all in %, on the official IN-9 test set, 4,050 images per variant):

| Metric | Definition |
|---|---|
| Variant accuracy | Top-1 accuracy on that variant. For 1000-class models: IN-9 class of the ImageNet argmax; unmapped classes count as wrong (official protocol). |
| **BG-Gap** | acc(Mixed-Same) − acc(Mixed-Rand). Same 4,050 foregrounds in both, so it is paired. Single runs show a paired-bootstrap 95% CI (test-set noise only); multi-seed conditions show mean ± std over seeds. |
| M-Next → BG class | On Mixed-Next, the share of errors (inside IN-9) that predict the **background's** class (y+1 mod 9). Errors spread evenly would give 12.5%. |
| Chance | 11.1% (9 balanced classes). |

## Results table (auto-generated)

<!-- RESULTS:START -->
| Condition | n | Original | Only-FG | No-FG | Only-BG-B | Only-BG-T | M-Same | M-Rand | M-Next | **BG-Gap** | M-Next → BG class<br>(% of errors) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `E001-rn50-in1k-v1` | 1 | 95.5 | 86.6 | 46.2 | 11.6 | 15.9 | 86.2 | 78.9 | 77.3 | **7.4 [6.2, 8.5]** | 24.5 |
| `E002-rn18-in1k-v1` | 1 | 94.3 | 82.0 | 37.6 | 8.8 | 15.4 | 82.4 | 71.7 | 69.9 | **10.7 [9.4, 12.1]** | 21.9 |
| `E003-rn50-in1k-v2` | 1 | 96.7 | 91.3 | 51.8 | 17.7 | 21.7 | 90.5 | 85.0 | 84.2 | **5.5 [4.5, 6.4]** | 23.5 |

| Run | Date | Condition | Seed | Description |
|---|---|---|---|---|
| `E001-rn50-in1k-v1` | 2026-10-02 | `E001-rn50-in1k-v1` |  | Pretrained ResNet-50 (torchvision V1 = weights used by Xiao et al.), 1000->9 mapping, no fine-tuning |
| `E002-rn18-in1k-v1` | 2026-10-02 | `E002-rn18-in1k-v1` |  | Pretrained ResNet-18 (torchvision V1), 1000->9 mapping, no fine-tuning |
| `E003-rn50-in1k-v2` | 2026-10-03 | `E003-rn50-in1k-v2` |  | Pretrained ResNet-50 (torchvision V2, heavy-augmentation recipe), 1000->9 mapping, no fine-tuning |
<!-- RESULTS:END -->

---

## Iterations

<!-- Template (CONTEXT.md §6). Copy for every iteration and fill HYPOTHESIS and
PREDICTION before running anything.

## Iteration N — <short name>   (runs: <run_id>, ...)

OBSERVATION    What we measured that we don't fully understand.
HYPOTHESIS     A mechanistic explanation. Written BEFORE running anything.
PREDICTION     What each possible outcome would look like, numerically.
INTERVENTION   The single thing we change.
CONTROLS       What is held fixed. Which confounds this rules out, which it doesn't.
RESULT         What happened. Mean ± spread over seeds.
INTERPRETATION Which hypothesis survived. What question this opens next.
-->

## Iteration 0 — Validate the instrument on pretrained models   (runs: E001, E002, E003)

*Phase 0. Hypotheses and predictions written on 2026-10-02 while the runs were in
progress, before any full-test-set number was seen (only a 2% smoke test).*

**OBSERVATION.** We cannot train yet: the official IN-9 training data is offline
(F-02, D-003). But the test set is complete, and evaluating ImageNet-pretrained
models needs no training. Before trusting our own evaluation code (D-002) for every
later result, it must reproduce the published numbers.

**HYPOTHESIS.**
- *E001 (instrument check).* Our code implements the official protocol exactly, and
  torchvision's ResNet-50 `IMAGENET1K_V1` is the checkpoint the README evaluated.
- *E002 (capacity).* Xiao et al. report that more accurate models have smaller
  BG-Gaps (VGG16-BN 10.2 > ResNet-50 7.3 > ResNet-152 5.8). ResNet-18 is less accurate
  on ImageNet than ResNet-50 (69.8 vs 76.1 top-1), so it should rely more on background.
- *E003 (training recipe).* Torchvision's V2 ResNet-50 was trained with exactly the kind
  of generic augmentation our project is about (TrivialAugment, Mixup, CutMix, random
  erasing) plus many other changes (longer schedule, label smoothing, EMA, …). Two
  competing explanations predict different things:
  - *H-acc:* "better ImageNet accuracy → smaller BG-Gap" (paper's trend, issue #5) →
    V2 has a clearly smaller BG-Gap than V1.
  - *H-aug (our central hypothesis):* generic augmentation moves FG and BG together and
    doesn't decorrelate them → BG-Gap stays ≈ V1, even if Original accuracy rises.

**PREDICTION.**
- E001: README values within ±0.5 pp: Original 95.6, Mixed-Same 86.2, Mixed-Rand 78.9,
  BG-Gap 7.3. A deviation of several pp means different weights (cf. issue #5) or a bug.
- E002: lower accuracy on every variant than E001 and a BG-Gap > 7.3 (we guess 9–11).
- E003: we expect H-acc to win: Original ≥ E001, BG-Gap < 7.3 (guess 4–6), lower Only-BG-T.
- All: Only-BG-T well above chance (11.1%) but far below Original; on Mixed-Next the
  background class receives far more than 12.5% of the errors.

**INTERVENTION.** None (evaluation only). E001 → E002 changes depth; E001 → E003 changes
the ImageNet training recipe.

**CONTROLS.** Same test set, same preprocessing (none besides normalisation), same
1000→9 mapping (D-007). *Caveat:* E003 changes many things at once, so even if
H-acc wins it does **not** tell us which ingredient (augmentation, schedule,
accuracy) reduced the gap. It is a motivating observation for Phase 2, not a test of it.
All three models trained on the exact test images (F-06). *(Correction 2026-10-03: a Kaggle check
showed only ~4% of the test images are in ILSVRC-2012 train; see the revised F-06.)*

**RESULT.** (2026-10-03) One training run per model, so CIs cover test-set noise only.
Between-model differences are paired over the same 4,050 foregrounds
(`python -m src.eval.compare`, stored in `results/comparisons.csv`).

| | E001 RN-50 V1 | E002 RN-18 V1 | E003 RN-50 V2 |
|---|---|---|---|
| Original | 95.5 | 94.3 | 96.7 |
| Only-FG | 86.6 | 82.0 | 91.3 |
| Only-BG-T | 15.9 | 15.4 | 21.7 |
| **BG-Gap** [95% CI] | **7.4** [6.2, 8.5] | **10.7** [9.4, 12.1] | **5.5** [4.5, 6.4] |
| Δ BG-Gap vs E001 [paired 95% CI] | — | +3.3 [+1.9, +4.9] | −1.9 [−3.1, −0.7] |
| M-Next: share of errors on the BG class | 24.5 | 21.9 | 23.5 |

Against the predictions:
- **E001 ✓.** All README numbers reproduced within 0.15 pp (95.5 / 86.2 / 78.9 / 7.4
  vs 95.6 / 86.2 / 78.9 / 7.3). The instrument is validated (D-002 → Accepted) and
  torchvision V1 is the README checkpoint (D-005).
- **E002 ✓.** Lower on every variant; BG-Gap 10.7 (we guessed 9–11), +3.3 pp vs ResNet-50.
- **E003: partly ✓.** BG-Gap 5.5 (guessed 4–6) and higher Original, as H-acc predicted.
  **✗ Only-BG-T went *up*** (15.9 → 21.7), not down as we predicted.
- **Mixed-Next ✓, but weaker than "far more"**: the background's class gets 22–25% of
  the errors in all three models, about 2× the 12.5% uniform baseline.

Secondary analyses (post hoc, *not* predicted in advance):
- **(a) The official readout hides background information** (`python -m src.eval.readout`,
  D-007). On Only-BG-T, 74% of E001's predictions are ImageNet classes outside IN-9,
  scored as wrong. Taking the argmax of the 9 aggregated IN-9 probabilities instead,
  Only-BG-T jumps **15.9 → 48.3%** (E002 45.2, E003 45.0). Every class is above chance
  (recall 30–68%; wheeled vehicle 68%, dog 61%, musical instrument 58%, fish 56%), so it
  is not just the dog prior (dog receives 22.5% of predictions). BG-Gap barely moves (7.4 → 8.6).
- **(b) Per-class BG-Gap tracks object size.** Largest gaps: insect 13.1, fish 12.4,
  wheeled vehicle 11.6; smallest: dog 1.1 (E001). Across the 9 classes, Spearman
  ρ(BG-Gap, median FG area) = **−0.81** (E001), −0.58 (E002). Wheeled vehicle is the
  outlier: large objects, large gap (roads?).

**INTERPRETATION.**
1. *Instrument validated.* Phase 0's first half is done: we can trust our pipeline for
   fine-tuned models.
2. *Capacity matters.* ResNet-18 relies significantly more on background than ResNet-50,
   so it is not an interchangeable proxy. Input for D-006: whichever backbone we choose
   must stay fixed for the whole project.
3. *V2 vs V1 favours H-acc at face value, but it does not refute H-aug.* V2 changes about
   ten things at once and is a single training run, and the gap shrank by only a quarter.
   More interesting: **V2 gets *more* class information out of background-only images
   (Only-BG-T ↑) yet is *less* swayed by a conflicting background when the object is
   present (BG-Gap ↓).** "How informative the background is to the model" (Only-BG) and
   "how much the model relies on it when the object is visible" (BG-Gap) are different
   quantities and can move in opposite directions. Our §5 metrics are not redundant.
   This suggests a mechanism to test in Phase 2: generic augmentation may shrink the
   BG-Gap by **strengthening the foreground evidence** (Only-FG 86.6 → 91.3), not by
   weakening background use. If so, Only-FG should rise and Only-BG should *not* fall.
4. *Readout matters (a).* A 1000-class head can "escape" to scene classes (valley,
   seashore, …); a 9-way head cannot. **Prediction for fine-tuning (Phase 0b):** a 9-way
   ResNet-50 fine-tuned on IN-9 will show Only-BG-T around 40–50% and a *larger* BG-Gap
   than E001 (README reports 14.2 for a ResNet-50 trained on IN-9L).
5. *Object size (b)* is a confound for the per-class ranking (F-09) → Iteration 1.

**Next questions.** Iteration 1 (below) can run now from stored predictions. Fine-tuning
(Phase 0b) is blocked on the training data (D-003).

---

## Iteration 0b — Does pretraining leakage distort our metrics?   (runs: E001–E003, analysis only)

> **INVALID (2026-10-04, later the same day).** The 155 "seen" test images were name collisions, not
> photos in ILSVRC-2012 (F-06, revised twice): SIFT finds 0 genuine matches among them. This iteration
> therefore compared a *random* 2.4% subset with the rest. Kept for the record because it is instructive: a
> random split still produced two "significant" differences (BG-Gap, E002 and E003) — exactly the
> multiple-comparisons false positives point 3 below warned about. The leakage question is open again (D-011).

*Hypotheses and predictions written 2026-10-04, before looking at any seen/unseen number.*

**OBSERVATION.** 155 of the 6,584 test images (2.4%) are in ILSVRC-2012 train, so our pretrained
backbones trained on them: 98 foregrounds and 101 backgrounds (F-06, exact list in
`results/in9_rebuild/test_overlap.csv`). We bounded the effect at ≤ 2.4 pp per accuracy; now we measure it.

**HYPOTHESIS.**
- *H-obj:* pretraining memorised the seen *objects* → Original / Only-FG / Mixed-* accuracy is higher on
  seen foregrounds, while the BG-Gap barely changes (object memory helps Mixed-Same and Mixed-Rand alike).
- *H-bg:* pretraining memorised the seen *backgrounds* → Only-BG-T accuracy is higher on seen backgrounds.
- *H-none:* no detectable memorisation; seen and unseen agree within their CIs.

**PREDICTION.**
- What matters for our claims: every metric computed on unseen images only differs from the all-images
  value by **< 0.5 pp**, whichever hypothesis holds (the seen share is 2.4%).
- Seen vs unseen: we expect H-obj to show up mildly on Original (seen ≈ 98–100% vs ≈ 95%), but with only
  98 seen images the CI is about ±5 pp, so we may not be able to tell H-obj from H-none.

**INTERVENTION.** None. Split each variant's stored predictions into seen / unseen images (by foreground
ID; by background ID for Only-BG-*).

**CONTROLS.** Same models, same images. *Not controlled:* seen and unseen images may differ in other ways
(e.g. class mix, difficulty), so a seen–unseen gap is not purely memorisation; Mixed-* backgrounds may
themselves be seen, but their identity is unknown for Mixed-Same/Rand (F-04).

**RESULT.** (2026-10-04, `python -m src.eval.leakage`, full table in `results/leakage_check.csv`)

| | E001 RN-50 V1 | E002 RN-18 V1 | E003 RN-50 V2 |
|---|---|---|---|
| Largest change of any metric when seen images are removed (all − unseen) | 0.22 pp | 0.25 pp | 0.19 pp |
| BG-Gap: all → unseen only | 7.38 → 7.31 | 10.72 → 10.48 | 5.48 → 5.31 |
| Original: seen − unseen [95% CI] | +1.5 [−2.2, +4.6] | +0.6 [−4.0, +4.7] | −0.8 [−5.1, +2.6] |
| BG-Gap: seen − unseen [95% CI] | +2.9 [−5.3, +11.1] | +9.9 [+0.1, +20.0] | +6.9 [+0.5, +13.5] |
| BG-Gap of unseen, reweighted to the seen class mix | 7.5 | 10.4 | 5.2 |

- **Main prediction ✓.** Removing the seen images moves every metric by ≤ 0.25 pp (predicted < 0.5).
- **H-obj ✗.** Seen images are *not* easier: Original is within ±1.5 pp with CIs spanning 0, and several
  variants (Only-FG, Mixed-Rand, Mixed-Next) are lower on seen images.
- **Unexpected:** seen foregrounds have a *larger* BG-Gap in all three models (CIs exclude 0 for E002 and
  E003, barely). Not explained by class mix (seen images are spread evenly, 9–17 per class, and
  reweighting changes nothing).

**INTERPRETATION.**
1. *Pretraining leakage is negligible for every claim we make* (≤ 0.25 pp). This closes the concern
   behind D-011: one sentence and this table in the report's appendix are enough.
2. *No evidence that memorisation makes seen images easier* (H-obj rejected at this sample size).
3. *The larger BG-Gap on seen images is weak evidence.* n = 98, 27 comparisons (≈ 1.4 false positives
   expected at 5%), and the three models share the same 98 images, so their agreement is not independent
   replication. One untested explanation: a memorised photo is recognised partly through its own scene, so
   swapping the scene hurts it more. It does not affect our conclusions, so we do **not** pursue it.


---

## Iteration 1 — Is per-class background reliance about object size or about context?   (planned)

*Hypotheses written 2026-10-03, before running anything.*

**OBSERVATION.** Across classes, BG-Gap correlates strongly with object size (ρ = −0.81,
Iteration 0b). But class identity confounds both: insects are small *and* live in
consistent habitats. With 9 classes we cannot separate the two between classes.

**HYPOTHESIS.**
- *H-size:* the gap is driven by how much of the image is background (pixel share). A
  small object pasted on a conflicting background is outvoted by more pixels.
- *H-context:* the gap is driven by class-specific context consistency; size is
  incidental.

**PREDICTION.** Split each class at its median foreground area (official masks; in Mixed-*
images the foreground keeps its original position and size) and compute the BG-Gap of
each half, pooled over classes with a paired-bootstrap CI.
- H-size: BG-Gap(small half) − BG-Gap(large half) clearly > 0 (several pp, CI excludes 0),
  in most classes.
- H-context: difference ≈ 0 (CI includes 0).
- Both partly true: positive but much smaller than the between-class spread.

**INTERVENTION.** None: analysis of the stored E001–E003 predictions plus the official masks.

**CONTROLS.** Class identity fixed by splitting *within* class; the same foregrounds in
Mixed-Same and Mixed-Rand. *Not ruled out:* small-object images may simply be harder
(distant shots, clutter). Check: if Only-FG accuracy is also much lower for the small
half, "harder images" is an alternative explanation.

**RESULT.** *(not run yet)*

**INTERPRETATION.** *(not run yet)*
