# Experiments

- **Numbers** come from `results/experiments.csv` (written by `python -m src.eval.evaluate`, never by hand). The table below is generated from it.
- **Each iteration:** what we saw → our explanation → our prediction (written *before* running) → what happened → what it means.
- Decisions (D-xxx) and checked facts (F-xx) are in [DECISIONS.md](DECISIONS.md).

## Metrics

- **Variant accuracy:** % of correct answers on each test variant (Original, Only-FG, Mixed-Rand…).
- **BG-Gap** = accuracy on Mixed-Same − accuracy on Mixed-Rand. The object is the same in both; only the background changes. Higher = the model relies more on the background. `[a, b]` = 95% confidence interval.
- **M-Next → BG class:** of the wrong answers on Mixed-Next, the share that names the *background's* class. Random errors would give 12.5% (IN-9) or 11.1% (RIVAL10).
- **Chance:** 11.1% on IN-9 (9 classes), 10% on RIVAL10 (10 classes).

## Results table (auto-generated)

<!-- RESULTS:START -->

**IN-9 — official test set (Xiao et al.)**

| Condition | n | Original | Only-FG | No-FG | Only-BG-B | Only-BG-T | M-Same | M-Rand | M-Next | **BG-Gap** | M-Next → BG class<br>(% of errors) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `E001-rn50-in1k-v1` | 1 | 95.5 | 86.6 | 46.2 | 11.6 | 15.9 | 86.2 | 78.9 | 77.3 | **7.4 [6.2, 8.5]** | 24.5 |
| `E002-rn18-in1k-v1` | 1 | 94.3 | 82.0 | 37.6 | 8.8 | 15.4 | 82.4 | 71.7 | 69.9 | **10.7 [9.4, 12.1]** | 21.9 |
| `E003-rn50-in1k-v2` | 1 | 96.7 | 91.3 | 51.8 | 17.7 | 21.7 | 90.5 | 85.0 | 84.2 | **5.5 [4.5, 6.4]** | 23.5 |

**RIVAL10 — our test variants (D-015)**

| Condition | n | Original | Only-FG | No-FG | Only-BG-B | Only-BG-T | M-Same | M-Rand | M-Next | **BG-Gap** | M-Next → BG class<br>(% of errors) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `E004-rn50-in1k-v1-rival10` | 1 | 86.8 | 71.5 | 5.4 | 1.6 | 2.1 | 78.3 | 71.3 | 71.4 | **7.0 [5.9, 8.1]** | 95.5 |
| `E005-rn18-in1k-v1-rival10` | 1 | 80.3 | 60.4 | 2.8 | 1.2 | 1.5 | 70.1 | 60.7 | 61.3 | **9.4 [8.2, 10.6]** | 63.2 |

| Run | Dataset | Date | Condition | Seed | Description |
|---|---|---|---|---|---|
| `E001-rn50-in1k-v1` | in9 | 2026-10-02 | `E001-rn50-in1k-v1` |  | Pretrained ResNet-50 (torchvision V1 = weights used by Xiao et al.), 1000->9 mapping, no fine-tuning |
| `E002-rn18-in1k-v1` | in9 | 2026-10-02 | `E002-rn18-in1k-v1` |  | Pretrained ResNet-18 (torchvision V1), 1000->9 mapping, no fine-tuning |
| `E003-rn50-in1k-v2` | in9 | 2026-10-03 | `E003-rn50-in1k-v2` |  | Pretrained ResNet-50 (torchvision V2, heavy-augmentation recipe), 1000->9 mapping, no fine-tuning |
| `E004-rn50-in1k-v1-rival10` | rival10 | 2026-10-05 | `E004-rn50-in1k-v1-rival10` |  | Pretrained ResNet-50 V1 on RIVAL10 test variants, 1000->10 mapping, no fine-tuning |
| `E005-rn18-in1k-v1-rival10` | rival10 | 2026-10-05 | `E005-rn18-in1k-v1-rival10` |  | Pretrained ResNet-18 V1 on RIVAL10 test variants, 1000->10 mapping, no fine-tuning |
<!-- RESULTS:END -->

---

## Iterations

<!-- Template (CONTEXT.md §6). Fill OBSERVATION, HYPOTHESIS and PREDICTION before running.
## Iteration N — <short name>   (runs: ...)
Observation / Hypothesis / Prediction / Change / Controls / Result / What it means
-->

### Iteration 0 — Does our code reproduce the paper? (IN-9, pretrained models: E001–E003)

*Predictions written 2026-10-02, before seeing the full results.*

**Observation.** We have no IN-9 training data, but we can test pretrained models. First, our code must reproduce the paper's numbers.

**Hypotheses and predictions.**
- E001 (ResNet-50 V1): same numbers as the paper's README, within 0.5 pp.
- E002 (ResNet-18): a weaker model relies more on the background → BG-Gap above 7.3 (guess 9–11).
- E003 (ResNet-50 V2, trained with heavy augmentation). Two possible outcomes:
  - (a) a better model relies less on the background → smaller BG-Gap (guess 4–6) and lower Only-BG-T;
  - (b) our project's hypothesis: generic augmentation does not help → same BG-Gap as V1.

  We expected (a).
- All models: Only-BG-T above chance, and the background's class gets more than 12.5% of the Mixed-Next errors.

**Controls.** Same test set and code for all three. V2 changes many things at once (augmentation, longer training, …), so it cannot tell us *which* change matters.

**Result.** One run per model, so the CI only covers test-set noise.

| | E001 RN-50 V1 | E002 RN-18 | E003 RN-50 V2 |
|---|---|---|---|
| Original | 95.5 | 94.3 | 96.7 |
| Only-FG | 86.6 | 82.0 | 91.3 |
| Only-BG-T | 15.9 | 15.4 | 21.7 |
| **BG-Gap** | **7.4** [6.2, 8.5] | **10.7** [9.4, 12.1] | **5.5** [4.5, 6.4] |
| BG-Gap difference vs E001 | — | +3.3 [+1.9, +4.9] | −1.9 [−3.1, −0.7] |
| M-Next → BG class | 24.5% | 21.9% | 23.5% |

- E001 ✓: matches the paper within 0.15 pp.
- E002 ✓: BG-Gap 10.7.
- E003: ✓ smaller BG-Gap (5.5), but ✗ Only-BG-T went **up**, not down.
- Mixed-Next ✓: about twice the random share.

Extra findings (not predicted):
- (a) The official reading hides background information. With the second reading (D-007), Only-BG-T goes from 15.9% to 48.3%.
- (b) Classes with small objects have bigger BG-Gaps (ρ = −0.81 across the 9 classes). Wheeled vehicle is the exception: big objects and a big gap, maybe because of roads.

**What it means.**
1. Our code is correct.
2. Model size matters, so we keep one model for the whole project (D-006).
3. V2 gets *more* out of the background when it is alone, but is *less* fooled by a wrong background when the object is there. So "how much the background tells the model" and "how much the model relies on it" are different things. Idea for Phase 2: maybe augmentation helps by making the object easier to recognise (Only-FG 86.6 → 91.3), not by ignoring the background.
4. Object size might explain the per-class differences → Iteration 1.

### Iteration 0b — Leakage check on IN-9 (INVALID)

We split the IN-9 test images into "seen during pretraining" and "not seen" using their file names, and found almost no effect (≤ 0.25 pp).
Later we found that IN-9 names are not ImageNet names (F-06), so this split was **random**.

**Lesson:** even a random split produced two "significant" differences (BG-Gap for E002 and E003). With many comparisons, some will look significant by chance. Data: `results/leakage_check.csv`.

### Iteration 1 — Object size or typical background? (IN-9, stored predictions; planned)

*Predictions written 2026-10-03.*

**Observation.** Small-object classes have bigger BG-Gaps. But insects are both small *and* live in typical places, so we cannot tell which one matters.

**Hypotheses.**
- *Size:* more background pixels give the background more influence.
- *Context:* what matters is how typical the class's background is; size does not.

**Prediction.** Split each class into small-object and large-object halves.
- If size matters, the small half has a clearly bigger BG-Gap (CI excludes 0).
- If context matters, there is no difference.

**Controls.** Each class is compared with itself. Risk: small objects may simply be harder to see. To check, compare Only-FG accuracy between the halves.

**Result.** Not run yet.

### Iteration 2 — Do the IN-9 patterns hold on RIVAL10? (pretrained models: E004–E006)

*Predictions written 2026-10-05 before running. Wording simplified the same day; the predictions did not change.*

**Observation.** On IN-9, pretrained models rely on the background: ResNet-18 more than ResNet-50, and V2 less (but V2 gets more out of background-only images). We now move to RIVAL10 (D-014). We need a starting point there, and to know whether these patterns belong to the models or to IN-9.

**Hypotheses.**
- *Transfer:* the same patterns appear → they are properties of the models.
- *Dataset:* different patterns → they came from IN-9.

**Predictions** (official reading, D-007).
- Original ≥ 95%. BG-Gap clearly positive (guess 5–15 for E004). The background's class gets more than 11.1% of the Mixed-Next errors.
- If *transfer*: BG-Gap order ResNet-18 > ResNet-50 V1 > ResNet-50 V2, and Only-BG-T higher for V2 than V1.
- Many more "unmapped" answers than on IN-9 (only 20 ImageNet classes count here, against 370 on IN-9), so background-only variants will look very low. The second reading will show how much they really tell.
- Per class: the biggest gaps for ship, plane and frog; the smallest for cat and dog.
- 5,086 test images were seen in pretraining and 197 were not. If the models memorised photos, Original is a few pp higher on the seen ones, and the BG-Gap is about the same. The CI is about ±4 pp, so only a big effect will show.

**Controls.** Same weights and code as E001–E003. We compare numbers only within RIVAL10.

**Result.** Pending.
