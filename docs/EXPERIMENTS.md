# Experiments

This file describes each experiment: the question, what we expected, what happened and what it means. Expectations are always written **before** running the experiment. The reasons behind the setup are in [DECISIONS.md](DECISIONS.md), which also explains the terms used here.

**The project.** Image classifiers sometimes recognise an object from its background instead of the object itself. We measure how much this happens and which training changes reduce it.

## How we measure

- **Accuracy per variant:** the percentage of correct answers on each type of edited test image (original, object only, background only, object on another background…).
- **BG-Gap:** accuracy on Mixed-Same minus accuracy on Mixed-Rand. The object is the same in both, so a larger BG-Gap means the model relies more on the background. Numbers in brackets are 95% confidence intervals.
- **M-Next → BG class:** on Mixed-Next images, the share of wrong answers that name the background's class. Random mistakes would give 12.5% on IN-9 and 11.1% on RIVAL10.
- **Chance level:** 11.1% on IN-9 (9 classes), 10% on RIVAL10 (10 classes).

## Results table

Generated automatically from `results/experiments.csv`. Numbers can only be compared within the same dataset.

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
| `E006-rn50-in1k-v2-rival10` | 1 | 91.5 | 87.4 | 8.5 | 5.3 | 4.3 | 85.2 | 78.9 | 79.2 | **6.3 [5.4, 7.3]** | 88.9 |
| `E007-rn50-ft-noaug` | 3 | 99.0 ± 0.0 | 93.9 ± 1.2 | 53.5 ± 1.6 | 41.8 ± 2.3 | 41.4 ± 1.2 | 97.3 ± 0.2 | 93.2 ± 0.1 | 93.4 ± 0.7 | **4.2 ± 0.1** | 58.9 ± 1.7 |
| `E008-rn50-ft-flipcrop` | 3 | 98.6 ± 0.1 | 92.4 ± 1.1 | 50.6 ± 2.9 | 41.3 ± 1.9 | 42.1 ± 1.3 | 96.8 ± 0.2 | 89.7 ± 0.3 | 90.7 ± 0.7 | **7.1 ± 0.3** | 55.4 ± 1.2 |
| `E009-rn50-ft-noaug-s0-test256` | 1 | 98.8 | 95.1 | 51.4 | 44.6 | 43.1 | 97.4 | 92.5 | 93.8 | **4.9 [4.2, 5.5]** | 59.4 |
| `E009-rn50-ft-noaug-s0-test288` | 1 | 98.8 | 95.0 | 52.7 | 44.9 | 42.8 | 97.1 | 91.4 | 92.5 | **5.7 [5.0, 6.4]** | 60.9 |
| `E009-rn50-ft-noaug-s0-test320` | 1 | 98.6 | 95.2 | 52.9 | 44.4 | 43.5 | 96.8 | 90.2 | 91.4 | **6.6 [5.9, 7.4]** | 60.8 |
| `E009-rn50-ft-flipcrop-s0-test256` | 1 | 98.8 | 92.9 | 49.0 | 43.5 | 44.0 | 97.4 | 90.3 | 91.3 | **7.1 [6.2, 7.8]** | 58.2 |
| `E009-rn50-ft-flipcrop-s0-test288` | 1 | 99.0 | 93.7 | 50.6 | 44.2 | 45.1 | 97.6 | 90.2 | 90.9 | **7.4 [6.6, 8.2]** | 62.3 |
| `E009-rn50-ft-flipcrop-s0-test320` | 1 | 99.0 | 94.6 | 51.3 | 44.4 | 46.5 | 97.8 | 89.4 | 90.4 | **8.5 [7.6, 9.3]** | 63.5 |
| `E010-rn50-ft-flip` | 3 | 99.1 ± 0.1 | 94.0 ± 0.9 | 51.6 ± 3.7 | 39.3 ± 1.3 | 41.1 ± 1.8 | 97.4 ± 0.3 | 92.6 ± 0.9 | 93.3 ± 0.6 | **4.8 ± 0.6** | 56.6 ± 4.9 |
| `E011-rn50-ft-flipcrop25` | 3 | 98.8 ± 0.1 | 92.3 ± 0.8 | 50.8 ± 2.0 | 39.5 ± 0.2 | 40.2 ± 0.9 | 96.8 ± 0.4 | 91.0 ± 0.8 | 91.7 ± 0.7 | **5.9 ± 0.6** | 55.2 ± 1.8 |
| `E012-rn50-ft-bgrand` | 3 | 97.5 ± 0.2 | 98.4 ± 0.1 | 33.3 ± 0.4 | 12.4 ± 0.3 | 15.0 ± 1.5 | 98.4 ± 0.0 | 98.3 ± 0.2 | 98.3 ± 0.0 | **0.1 ± 0.1** | 37.1 ± 3.7 |
| `E013-rn50-ft-noaug-erode4` | 3 | – | – | – | – | – | 96.4 ± 0.2 | 90.9 ± 0.2 | 91.5 ± 0.8 | **5.5 ± 0.2** | 53.5 ± 1.7 |
| `E013-rn50-ft-bgrand-erode4` | 3 | – | – | – | – | – | 97.0 ± 0.1 | 96.8 ± 0.3 | 96.6 ± 0.1 | **0.2 ± 0.2** | 28.5 ± 1.3 |
| `E014-rn50-ft-seg` | 3 | 99.2 ± 0.0 | 94.9 ± 0.5 | 53.8 ± 3.8 | 41.4 ± 4.1 | 41.1 ± 0.5 | 97.4 ± 0.3 | 93.3 ± 0.3 | 93.8 ± 0.5 | **4.0 ± 0.3** | 59.3 ± 3.7 |
| `E015-rn50-ft-rrr` | 3 | 96.6 ± 0.1 | 88.1 ± 0.5 | 33.4 ± 1.2 | 20.2 ± 1.2 | 32.6 ± 0.2 | 94.0 ± 0.0 | 89.2 ± 0.5 | 89.4 ± 0.1 | **4.9 ± 0.5** | 40.9 ± 2.4 |
| `E016-rn50-ft-bgrand25` | 3 | 98.6 ± 0.0 | 98.1 ± 0.2 | 40.5 ± 0.6 | 24.8 ± 7.0 | 27.1 ± 1.7 | 98.4 ± 0.1 | 98.2 ± 0.1 | 98.0 ± 0.2 | **0.2 ± 0.1** | 38.3 ± 1.0 |
| `E017-rn50-ft-bgrand50` | 3 | 98.6 ± 0.1 | 98.4 ± 0.1 | 38.4 ± 3.8 | 21.2 ± 2.0 | 23.3 ± 1.4 | 98.6 ± 0.1 | 98.4 ± 0.1 | 98.3 ± 0.2 | **0.2 ± 0.0** | 34.8 ± 5.2 |

**RIVAL10 — variants of our validation images (only for choosing settings, D-021)**

| Condition | n | Original | Only-FG | No-FG | Only-BG-B | Only-BG-T | M-Same | M-Rand | M-Next | **BG-Gap** | M-Next → BG class<br>(% of errors) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `E014-rn50-ft-seg-w0.1-s0` | 1 | 99.4 | 95.1 | 50.1 | 44.1 | 40.0 | 97.4 | 92.5 | 93.8 | **5.0 [4.0, 6.1]** | 46.1 |
| `E014-rn50-ft-seg-w1-s0` | 1 | 99.4 | 94.3 | 53.0 | 41.7 | 37.5 | 97.5 | 93.1 | 94.4 | **4.5 [3.5, 5.4]** | 53.4 |
| `E014-rn50-ft-seg-w10-s0` | 1 | 98.9 | 94.4 | 48.3 | 36.1 | 36.1 | 96.8 | 91.5 | 93.3 | **5.3 [4.2, 6.5]** | 43.0 |
| `E015-rn50-ft-rrr-w0.1-s0` | 1 | 96.5 | 89.0 | 31.5 | 19.0 | 33.4 | 93.8 | 88.0 | 89.3 | **5.8 [4.5, 7.1]** | 35.4 |
| `E015-rn50-ft-rrr-w1-s0` | 1 | 95.3 | 85.3 | 31.2 | 15.7 | 32.0 | 92.0 | 84.8 | 86.1 | **7.2 [5.6, 8.6]** | 35.4 |
| `E015-rn50-ft-rrr-w10-s0` | 1 | 93.7 | 80.0 | 32.0 | 15.9 | 31.6 | 89.0 | 80.8 | 82.5 | **8.3 [6.7, 9.9]** | 36.8 |

| Run | Dataset | Date | Condition | Seed | Description |
|---|---|---|---|---|---|
| `E001-rn50-in1k-v1` | in9 | 2026-10-02 | `E001-rn50-in1k-v1` |  | Pretrained ResNet-50 (torchvision V1 = weights used by Xiao et al.), 1000->9 mapping, no fine-tuning |
| `E002-rn18-in1k-v1` | in9 | 2026-10-02 | `E002-rn18-in1k-v1` |  | Pretrained ResNet-18 (torchvision V1), 1000->9 mapping, no fine-tuning |
| `E003-rn50-in1k-v2` | in9 | 2026-10-03 | `E003-rn50-in1k-v2` |  | Pretrained ResNet-50 (torchvision V2, heavy-augmentation recipe), 1000->9 mapping, no fine-tuning |
| `E004-rn50-in1k-v1-rival10` | rival10 | 2026-10-05 | `E004-rn50-in1k-v1-rival10` |  | Pretrained ResNet-50 V1 on RIVAL10 test variants, 1000->10 mapping, no fine-tuning |
| `E005-rn18-in1k-v1-rival10` | rival10 | 2026-10-05 | `E005-rn18-in1k-v1-rival10` |  | Pretrained ResNet-18 V1 on RIVAL10 test variants, 1000->10 mapping, no fine-tuning |
| `E006-rn50-in1k-v2-rival10` | rival10 | 2026-10-14 | `E006-rn50-in1k-v2-rival10` |  | Pretrained ResNet-50 V2 on RIVAL10 test variants, 1000->10 mapping, no fine-tuning |
| `E007-rn50-ft-noaug-s0` | rival10 | 2026-10-24 | `E007-rn50-ft-noaug` | 0 | ResNet-50 V1 fine-tuned on RIVAL10, no augmentation (baseline, D-016) |
| `E007-rn50-ft-noaug-s1` | rival10 | 2026-10-24 | `E007-rn50-ft-noaug` | 1 | ResNet-50 V1 fine-tuned on RIVAL10, no augmentation (baseline, D-016) |
| `E007-rn50-ft-noaug-s2` | rival10 | 2026-10-24 | `E007-rn50-ft-noaug` | 2 | ResNet-50 V1 fine-tuned on RIVAL10, no augmentation (baseline, D-016) |
| `E008-rn50-ft-flipcrop-s0` | rival10 | 2026-10-30 | `E008-rn50-ft-flipcrop` | 0 | ResNet-50 V1 fine-tuned on RIVAL10, random crop + flip (D-017) |
| `E008-rn50-ft-flipcrop-s1` | rival10 | 2026-10-30 | `E008-rn50-ft-flipcrop` | 1 | ResNet-50 V1 fine-tuned on RIVAL10, random crop + flip (D-017) |
| `E008-rn50-ft-flipcrop-s2` | rival10 | 2026-10-30 | `E008-rn50-ft-flipcrop` | 2 | ResNet-50 V1 fine-tuned on RIVAL10, random crop + flip (D-017) |
| `E009-rn50-ft-noaug-s0-test256` | rival10 | 2026-11-05 | `E009-rn50-ft-noaug-s0-test256` | 0 | Seed-0 model (none) tested on images enlarged to 256px (D-018) |
| `E009-rn50-ft-noaug-s0-test288` | rival10 | 2026-11-05 | `E009-rn50-ft-noaug-s0-test288` | 0 | Seed-0 model (none) tested on images enlarged to 288px (D-018) |
| `E009-rn50-ft-noaug-s0-test320` | rival10 | 2026-11-05 | `E009-rn50-ft-noaug-s0-test320` | 0 | Seed-0 model (none) tested on images enlarged to 320px (D-018) |
| `E009-rn50-ft-flipcrop-s0-test256` | rival10 | 2026-11-05 | `E009-rn50-ft-flipcrop-s0-test256` | 0 | Seed-0 model (flip_crop) tested on images enlarged to 256px (D-018) |
| `E009-rn50-ft-flipcrop-s0-test288` | rival10 | 2026-11-05 | `E009-rn50-ft-flipcrop-s0-test288` | 0 | Seed-0 model (flip_crop) tested on images enlarged to 288px (D-018) |
| `E009-rn50-ft-flipcrop-s0-test320` | rival10 | 2026-11-05 | `E009-rn50-ft-flipcrop-s0-test320` | 0 | Seed-0 model (flip_crop) tested on images enlarged to 320px (D-018) |
| `E010-rn50-ft-flip-s0` | rival10 | 2026-11-05 | `E010-rn50-ft-flip` | 0 | ResNet-50 V1 fine-tuned on RIVAL10, flip only (Iteration 6) |
| `E010-rn50-ft-flip-s1` | rival10 | 2026-11-05 | `E010-rn50-ft-flip` | 1 | ResNet-50 V1 fine-tuned on RIVAL10, flip only (Iteration 6) |
| `E010-rn50-ft-flip-s2` | rival10 | 2026-11-05 | `E010-rn50-ft-flip` | 2 | ResNet-50 V1 fine-tuned on RIVAL10, flip only (Iteration 6) |
| `E011-rn50-ft-flipcrop25-s0` | rival10 | 2026-11-05 | `E011-rn50-ft-flipcrop25` | 0 | ResNet-50 V1 fine-tuned on RIVAL10, flip + crops of 25-100% of the area (Iteration 6) |
| `E011-rn50-ft-flipcrop25-s1` | rival10 | 2026-11-05 | `E011-rn50-ft-flipcrop25` | 1 | ResNet-50 V1 fine-tuned on RIVAL10, flip + crops of 25-100% of the area (Iteration 6) |
| `E011-rn50-ft-flipcrop25-s2` | rival10 | 2026-11-05 | `E011-rn50-ft-flipcrop25` | 2 | ResNet-50 V1 fine-tuned on RIVAL10, flip + crops of 25-100% of the area (Iteration 6) |
| `E012-rn50-ft-bgrand-s0` | rival10 | 2026-11-09 | `E012-rn50-ft-bgrand` | 0 | ResNet-50 V1 fine-tuned on RIVAL10, random backgrounds on all training images (D-019) |
| `E012-rn50-ft-bgrand-s1` | rival10 | 2026-11-09 | `E012-rn50-ft-bgrand` | 1 | ResNet-50 V1 fine-tuned on RIVAL10, random backgrounds on all training images (D-019) |
| `E012-rn50-ft-bgrand-s2` | rival10 | 2026-11-09 | `E012-rn50-ft-bgrand` | 2 | ResNet-50 V1 fine-tuned on RIVAL10, random backgrounds on all training images (D-019) |
| `E013-rn50-ft-noaug-s0-erode4` | rival10 | 2026-11-18 | `E013-rn50-ft-noaug-erode4` | 0 | E007-rn50-ft-noaug-s0 on Mixed images with object masks shrunk by 4 px (D-020) |
| `E013-rn50-ft-noaug-s1-erode4` | rival10 | 2026-11-18 | `E013-rn50-ft-noaug-erode4` | 1 | E007-rn50-ft-noaug-s1 on Mixed images with object masks shrunk by 4 px (D-020) |
| `E013-rn50-ft-noaug-s2-erode4` | rival10 | 2026-11-18 | `E013-rn50-ft-noaug-erode4` | 2 | E007-rn50-ft-noaug-s2 on Mixed images with object masks shrunk by 4 px (D-020) |
| `E013-rn50-ft-bgrand-s0-erode4` | rival10 | 2026-11-18 | `E013-rn50-ft-bgrand-erode4` | 0 | E012-rn50-ft-bgrand-s0 on Mixed images with object masks shrunk by 4 px (D-020) |
| `E013-rn50-ft-bgrand-s1-erode4` | rival10 | 2026-11-18 | `E013-rn50-ft-bgrand-erode4` | 1 | E012-rn50-ft-bgrand-s1 on Mixed images with object masks shrunk by 4 px (D-020) |
| `E013-rn50-ft-bgrand-s2-erode4` | rival10 | 2026-11-18 | `E013-rn50-ft-bgrand-erode4` | 2 | E012-rn50-ft-bgrand-s2 on Mixed images with object masks shrunk by 4 px (D-020) |
| `E014-rn50-ft-seg-w0.1-s0` | rival10-val | 2026-11-24 | `E014-rn50-ft-seg-w0.1-s0` | 0 | Weight search: seg, weight 0.1 (D-022), validation variants only |
| `E014-rn50-ft-seg-w1-s0` | rival10-val | 2026-11-24 | `E014-rn50-ft-seg-w1-s0` | 0 | Weight search: seg, weight 1 (D-022), validation variants only |
| `E014-rn50-ft-seg-w10-s0` | rival10-val | 2026-11-24 | `E014-rn50-ft-seg-w10-s0` | 0 | Weight search: seg, weight 10 (D-022), validation variants only |
| `E014-rn50-ft-seg-s0` | rival10 | 2026-11-25 | `E014-rn50-ft-seg` | 0 | ResNet-50 V1 fine-tuned on RIVAL10 with a second output that draws the silhouette (weight 0.1, D-022) |
| `E014-rn50-ft-seg-s1` | rival10 | 2026-11-25 | `E014-rn50-ft-seg` | 1 | ResNet-50 V1 fine-tuned on RIVAL10 with a second output that draws the silhouette (weight 0.1, D-022) |
| `E014-rn50-ft-seg-s2` | rival10 | 2026-11-25 | `E014-rn50-ft-seg` | 2 | ResNet-50 V1 fine-tuned on RIVAL10 with a second output that draws the silhouette (weight 0.1, D-022) |
| `E015-rn50-ft-rrr-w0.1-s0` | rival10-val | 2026-11-26 | `E015-rn50-ft-rrr-w0.1-s0` | 0 | Weight search: rrr, weight 0.1 (D-022), validation variants only |
| `E015-rn50-ft-rrr-w1-s0` | rival10-val | 2026-11-26 | `E015-rn50-ft-rrr-w1-s0` | 0 | Weight search: rrr, weight 1 (D-022), validation variants only |
| `E015-rn50-ft-rrr-w10-s0` | rival10-val | 2026-11-27 | `E015-rn50-ft-rrr-w10-s0` | 0 | Weight search: rrr, weight 10 (D-022), validation variants only |
| `E015-rn50-ft-rrr-s0` | rival10 | 2026-11-27 | `E015-rn50-ft-rrr` | 0 | ResNet-50 V1 fine-tuned on RIVAL10 with a penalty on background input gradients (weight 0.1, D-022) |
| `E015-rn50-ft-rrr-s1` | rival10 | 2026-11-27 | `E015-rn50-ft-rrr` | 1 | ResNet-50 V1 fine-tuned on RIVAL10 with a penalty on background input gradients (weight 0.1, D-022) |
| `E015-rn50-ft-rrr-s2` | rival10 | 2026-11-27 | `E015-rn50-ft-rrr` | 2 | ResNet-50 V1 fine-tuned on RIVAL10 with a penalty on background input gradients (weight 0.1, D-022) |
| `E016-rn50-ft-bgrand25-s0` | rival10 | 2026-11-28 | `E016-rn50-ft-bgrand25` | 0 | ResNet-50 V1 fine-tuned on RIVAL10, random backgrounds with probability 0.25 per training load (D-023) |
| `E016-rn50-ft-bgrand25-s1` | rival10 | 2026-11-28 | `E016-rn50-ft-bgrand25` | 1 | ResNet-50 V1 fine-tuned on RIVAL10, random backgrounds with probability 0.25 per training load (D-023) |
| `E016-rn50-ft-bgrand25-s2` | rival10 | 2026-11-28 | `E016-rn50-ft-bgrand25` | 2 | ResNet-50 V1 fine-tuned on RIVAL10, random backgrounds with probability 0.25 per training load (D-023) |
| `E017-rn50-ft-bgrand50-s0` | rival10 | 2026-11-28 | `E017-rn50-ft-bgrand50` | 0 | ResNet-50 V1 fine-tuned on RIVAL10, random backgrounds with probability 0.5 per training load (D-023) |
| `E017-rn50-ft-bgrand50-s1` | rival10 | 2026-11-28 | `E017-rn50-ft-bgrand50` | 1 | ResNet-50 V1 fine-tuned on RIVAL10, random backgrounds with probability 0.5 per training load (D-023) |
| `E017-rn50-ft-bgrand50-s2` | rival10 | 2026-11-28 | `E017-rn50-ft-bgrand50` | 2 | ResNet-50 V1 fine-tuned on RIVAL10, random backgrounds with probability 0.5 per training load (D-023) |
<!-- RESULTS:END -->

---

## Experiments

### Iteration 0 — Does our code reproduce the original paper? (IN-9, models pretrained by others: E001–E003)

**Question.** Before trusting our evaluation code, we check that it gives the numbers published by Xiao et al. We also compare three pretrained models.

**Expected** (written before running):
- ResNet-50 V1: the same numbers as the paper.
- ResNet-18, a smaller model: relies more on the background (BG-Gap above 7.3).
- ResNet-50 V2, trained with strong augmentation: relies less on the background (BG-Gap below 7.3) and does worse on background-only images.

**Result.**

| | ResNet-50 V1 | ResNet-18 | ResNet-50 V2 |
|---|---|---|---|
| Original images | 95.5 | 94.3 | 96.7 |
| Background only (Only-BG-T) | 15.9 | 15.4 | 21.7 |
| **BG-Gap** | **7.4** [6.2, 8.5] | **10.7** [9.4, 12.1] | **5.5** [4.5, 6.4] |

- Our results show similar overall patterns to those reported by Xiao et al. (2021), although they do not match the published values exactly. For ResNet-50 V1, the differences are 0.7 percentage points for original-image accuracy, 1.9 points for Only-BG-T, and 1.4 points for BG-Gap..
- ResNet-18 relies more on the background, as expected.
- V2 relies less on the background, as expected. However, it did *better* on background-only images, not worse.
- On Mixed-Next, about 23% of the mistakes named the background's class, twice the random level.

**Also found** (not expected):
- The paper's way of reading the answers hides information. With a second reading (D-007), accuracy on background-only images rises from 15.9% to 48.3%.
- Classes with small objects (insect, bird, fish) have larger BG-Gaps.

**Conclusion.**
- Our evaluation reproduces the main trends reported by Xiao et al. (2021), providing a reasonable starting point for our subsequent experiments. However, the numerical differences indicate that the reproduction is not exact.
- Model size matters, so we use one model throughout (D-006).
- V2 gets more information from the background alone, yet is less fooled by a wrong background. A possible reason, to test later: strong augmentation makes the model better at recognising the object itself.

### Iteration 0b — Leakage check on IN-9 (result not valid)

**Question.** Did pretraining already see some IN-9 test images, and does that change the results?

**What happened.** We split the test images by file name into "seen" and "not seen" and found almost no difference. Later we learned that IN-9 file names do not correspond to ImageNet files (F-06), so the split was in fact random. The result is not valid.

**Lesson.** Even this random split produced two differences that looked "significant". When many comparisons are made, some will look significant by chance.

### Iteration 1 — Object size or typical background? (IN-9; planned)

**Question.** Small-object classes have larger BG-Gaps. Is that because of the small object, or because those classes have very typical backgrounds (insects on leaves)?

**Expected** (written before running): we split each class into images with small objects and images with large objects.
- If size matters, the small-object half has a clearly larger BG-Gap.
- If only the typical background matters, the two halves are similar.

**Result.** Not run yet.

### Iteration 2 — Do the same patterns appear on RIVAL10? (models pretrained by others: E004–E006)

**Question.** We now train on RIVAL10 (D-014). Before training, we test the same three pretrained models on it. Do the patterns seen on IN-9 appear again? If they do, they are a property of the models and not of the IN-9 data.

**Expected** (written before running, 2026-10-05):
- Accuracy on original images of at least 95%.
- A clearly positive BG-Gap (about 5 to 15 for ResNet-50 V1).
- The background's class gets more than 11.1% of the Mixed-Next mistakes.
- If the patterns repeat: BG-Gap of ResNet-18 > ResNet-50 V1 > ResNet-50 V2, and V2 better than V1 on background-only images.
- Very low accuracy on background-only images with the paper's reading, because here only 20 of the 1,000 ImageNet classes count as an answer. The second reading will show more.
- Largest BG-Gaps for ship, plane and frog; smallest for cat and dog.
- The 197 test images the models never saw: if they memorised photos, accuracy is a few points lower on these, with a similar BG-Gap.

**Result** (2026-10-14).

| | ResNet-50 V1 | ResNet-18 | ResNet-50 V2 |
|---|---|---|---|
| Original images (paper's reading / second reading) | 86.8 / 99.3 | 80.3 / 98.5 | 91.5 / 99.7 |
| Background only, Only-BG-T (paper's / second reading) | 2.1 / 41.6 | 1.5 / 40.8 | 4.3 / 51.9 |
| **BG-Gap** | **7.0** [5.9, 8.1] | **9.4** [8.2, 10.6] | **6.3** [5.4, 7.3] |
| BG-Gap difference vs ResNet-50 V1 | — | +2.4 [+1.1, +3.7] | −0.7 [−1.9, +0.6] |
| Mixed-Next mistakes naming the background's class | 95% | 63% | 89% |

Compared with what we expected:
- ✗ Accuracy on original images is below 95% with the paper's reading. Many answers are a *different* ImageNet class of the same kind (for example, another cat breed), which does not count. With the second reading it is about 99%.
- ✓ The BG-Gap is clearly positive (7.0 for ResNet-50 V1).
- ✓ When the model is wrong on Mixed-Next, it almost always names the background's class (95% for ResNet-50 V1; random would be 11%).
  - *Checked later (2026-12-03):* with the paper's reading this share rests on very few errors, because most wrong answers are ImageNet classes outside our 10 and are not counted: 22, 38 and 36 errors for ResNet-50 V1, ResNet-18 and V2. With the second reading: 57% of 374, 54% of 459 and 72% of 248 errors. These are more reliable, and comparable to the fine-tuned E007 (59%).
- Partly ✓ for the order between models:
  - ResNet-18 relies more on the background than ResNet-50 (a real difference).
  - V2 is *not* clearly below V1: the interval includes 0.
  - V2 is better than V1 on background-only images, as on IN-9.
- ✓ Very low accuracy on background-only images with the paper's reading (2–4%), but 41–52% with the second reading.
- ✓ Largest BG-Gaps: plane 17.4, deer 12.8, frog 11.5, ship 11.5. Smallest: dog −3.2, car 1.9, cat 2.1. Deer was not predicted.
- ✓ Images the models had already seen: 5–8 points more accurate with the paper's reading (significant). But with the second reading the difference is under 1 point (not significant). The BG-Gap is similar, except for V2, where the unseen images show a larger gap (difference −6.1 [−12.4, −0.2]).

**Conclusion.**
- Two patterns from IN-9 appear again, so they belong to the models, not to IN-9:
  - smaller models rely more on the background;
  - V2 gets more information from backgrounds alone.
- "V2 relies less on the background than V1" does *not* repeat on RIVAL10, so we will not build on it.
- Clear sign of the shortcut: when the background misleads the model, the model names the background's class.
- Pretraining did memorise the exact ImageNet labels of photos it had seen, but this barely changes which of our 10 classes it picks. For our fine-tuned 10-class models, this should matter little.
- Starting point for the next step: the pretrained ResNet-50 V1 has a BG-Gap of 7.0 on RIVAL10.

### Iteration 3 — Does fine-tuning on RIVAL10 increase background reliance? (E007, 3 seeds)

**Question.** We fine-tune ResNet-50 V1 on RIVAL10 without augmentation (D-016). Does this make the model rely more on the background than the pretrained model (BG-Gap 7.0)? This model is the baseline for all later experiments.

**Expected** (written before running, 2026-10-14):
- Accuracy on original test images of at least 97%.
- A higher BG-Gap than the pretrained model: about 9 to 15. On IN-9, the paper reports 7.3 for the pretrained model and 14.2 for a model trained on IN-9 data.
- Background-only accuracy (Only-BG-T) of about 40–60%. The 10-class model can no longer answer "seashore".
- A difference between seeds of about 1 point in BG-Gap.
- During training, the BG-Gap rises early and stays high or drops later. The model learns the background before the object details.

**Result** (2026-10-28, 3 seeds, mean ± std).

| | Pretrained, paper's reading (E004) | Pretrained, second reading (E004) | Fine-tuned (E007) |
|---|---|---|---|
| Original images | 86.8 | 99.3 | **99.0** ± 0.05 |
| Background only (Only-BG-T) | 2.1 | 41.6 | **41.4** ± 1.2 |
| **BG-Gap** | 7.0 | 4.4 | **4.2** ± 0.13 |
| Mixed-Next mistakes naming the background's class | 95% | — | 59% |

- The second reading picks the best of our 10 classes, like the fine-tuned model does. So it is the fair comparison.
- Fine-tuned minus pretrained (second reading), per seed: −0.2, −0.4 and −0.1 points. All intervals include 0.

Compared with what we expected:
- ✓ Accuracy on original images: 99.0%.
- ✗ The BG-Gap did **not** rise. It stays at the pretrained level (4.2 vs 4.4). The drop from 7.0 is only caused by the paper's reading, which counts "wrong ImageNet class" answers as errors.
- ✓ Background-only accuracy: 41%, the same as the pretrained model with the second reading.
- ✓ The seeds agree even more than expected: the BG-Gap varies by only ±0.13.
- ✓ During training the BG-Gap is highest in the first 1–3 epochs (5.2–7.9) and then drops to about 4.2. Training accuracy reaches 100% by epoch 6.
- Per class (mean of 3 seeds): deer 10.2, plane 5.9, ship 5.9, frog 5.0 … car −0.1. The same order as the pretrained model.

**Conclusion.**
- Fine-tuning for 15 epochs does not change how much the model relies on the background. The ResNet-50 brings that reliance from ImageNet pretraining.
- This differs from the IN-9 paper (7.3 → 14.2). They trained from scratch for 200 epochs; we only adapt a pretrained model. A from-scratch control (D6 in the plan) would test this explanation.
- **This model is the baseline:** BG-Gap 4.2 ± 0.13. Because the seeds agree so closely, a change of about 0.5 points in later experiments will be detectable.

### Iteration 4 — Does standard augmentation reduce background reliance? (E008, 3 seeds)

**Question.** We repeat the baseline (E007) with one change: random crops and horizontal flips on the training images (D-017). This is the first test of the project's main idea. Augmentation that changes the object and the background *together* should not teach the model to ignore the background.

**Expected** (written before running, 2026-10-28):
- Accuracy on original images stays about 99% (there is no room to improve).
- **Main prediction:** the BG-Gap does not change. It stays within ±0.5 of the baseline's 4.2 (about 3× the seed variation).
- Two other outcomes are possible, and both would be interesting:
  - **BG-Gap goes down and object-only accuracy (Only-FG, 93.9 in the baseline) goes up:** augmentation helps by making the object easier to recognise (the idea from Iteration 0).
  - **BG-Gap and background-only accuracy (Only-BG-T, 41.4) go up:** small crops sometimes contain only background, but they keep the class label, so the model learns "this background = this class".
- Training accuracy rises more slowly than in the baseline (the task is harder), but validation accuracy ends about the same.

**Controls.** Everything else as E007: same model, settings, 15 epochs, seeds 0–2, same test images.

**Result** (2026-10-31, 3 seeds, mean ± std). The Kaggle run was done twice (the first copy was lost) and gave exactly the same numbers.

| | No augmentation (E007) | Crop + flip (E008) | Difference |
|---|---|---|---|
| Original images | 99.0 ± 0.05 | 98.6 ± 0.07 | −0.4 |
| Object only (Only-FG) | 93.9 ± 1.2 | 92.4 ± 1.1 | −1.5 |
| Background only (Only-BG-T) | 41.4 ± 1.2 | 42.1 ± 1.3 | +0.7 |
| Mixed-Same | 97.3 ± 0.2 | 96.8 ± 0.2 | −0.5 |
| Mixed-Rand | 93.2 ± 0.1 | 89.7 ± 0.3 | **−3.4** |
| **BG-Gap** | 4.2 ± 0.13 | **7.1 ± 0.34** | **+2.9** |

- Paired difference E008 − E007, per seed: +2.9 [+2.2, +3.8], +3.3 [+2.5, +4.2], +2.4 [+1.7, +3.2]. No interval includes 0.

Compared with what we expected:
- ✓ Accuracy on original images: 98.6%.
- ✗ **Main prediction wrong:** the BG-Gap did not stay at 4.2. It **rose** to 7.1, so this augmentation makes background reliance *worse*.
- ✗ The rise does not come from background-only accuracy (Only-BG-T barely moves, +0.7). It comes from Mixed-Rand: the model is misled more often when the background belongs to another class.
- ✓ Training accuracy rises more slowly (98% at the end instead of 100%). Validation ends about the same (98.9 vs 99.1).

**Looking closer** (analyses chosen after seeing the result; script: `src/eval/iteration4_analysis.py`):
- **Mixed-Rand mistakes** (background from another class): the model names the background's class more often (2.8% → 4.4%), and makes other mistakes more often too (4.5% → 6.7%).
- **Small objects carry the effect.** We split the test images into three equal groups by object size:

  | Object size (share of image) | BG-Gap E007 | BG-Gap E008 | Only-FG E007 | Only-FG E008 |
  |---|---|---|---|---|
  | small (< 24%) | 10.1 | 15.6 | 86.8 | 82.5 |
  | medium (24–45%) | 2.2 | 4.8 | 96.8 | 95.9 |
  | large (> 45%) | 0.2 | 0.8 | 98.2 | 98.7 |

- **Per class:** the largest rises are ship (+6.7), deer (+6.2) and frog (+6.0), classes with a typical background (water, grass). Car and dog do not change.
- **What the random crops contain** (simulated on 3,000 training images): crops with almost no object are rare (6% show ≤ 10% object). On average, the object fills 52% of a crop but only 38% of the full image. So the crop mostly makes objects look **bigger** during training.
- **During training** (seed 0): the BG-Gap is about 7 from the first epoch and stays there. In E007 it dropped to 4.2.

**Conclusion.**
- Standard crop + flip augmentation increases the BG-Gap by about 3 points. This supports the project's idea that augmentation that moves the object and the background together does not reduce background reliance. Here it even increases it.
- Our first explanation (crops with only background) is unlikely, because such crops are rare and background-only accuracy did not change.
- **New explanation (tested in Iteration 5: it explains the weaker object recognition, but not the BG-Gap rise):** the crops zoom in, so in training the objects look bigger than in the test images. Small test objects then look "too small", the model recognises them less well (Only-FG small: 86.8 → 82.5), and the background decides more often. This is the known train/test size mismatch from Touvron et al. (2019, "FixRes").
- E008 changed two things at once (crop and flip). The flip is very unlikely to cause this, but we have not tested it alone.


### Iteration 5 — Is the E008 rise caused by object size? (E009, seed 0)

**Question.** Iteration 4 suggested that crop augmentation makes objects look bigger in training than in the test images (object share 52% vs 38%). If that mismatch causes the higher BG-Gap, enlarging the test images should bring E008's BG-Gap back down. No training is needed: we evaluate the same models with the test images enlarged (D-018).

**Setup.**
- Models: E007 and E008, seed 0. E007 seed 0 is retrained with the same code and seed, because its weights were not kept. Its numbers at 224 must match the original E007-s0.
- Test sizes: 256, 288 and 320 pixels per side. The whole image is enlarged (no crop), so the object and the background grow together. 224 is the normal size (already measured).
- Everything else as before: same test images, same metrics.

**Expected** (written before running, 2026-11-05):
- If the size explanation is right:
  - E008's BG-Gap goes down at 256–288. Its lowest value is 5.5 or less (E008-s0 at 224: 7.2).
  - E008's object-only accuracy (Only-FG) on small objects goes up.
  - E007's BG-Gap does not go down (it stays at 4.0 or more). E007 was trained on objects at their normal size, so enlarging them does not help it.
  - So the difference between E008 and E007 shrinks from about 3 points to 1.5 or less.
- The explanation is wrong if E008's BG-Gap stays about 7 at all sizes, or if both models go down by the same amount (then larger images simply help any model, and the size mismatch is not special to E008).

**Limits.** One seed per model. Changes between sizes are judged with the paired bootstrap (same model, same images). These enlarged results are only used to understand E008. The main results stay at 224.

**Result** (2026-11-05, seed 0; script: `src/eval/iteration5_analysis.py`).
- The retrained E007 seed 0 gives exactly the same predictions as the original, image by image. So training on Kaggle is fully repeatable.

| Test size (pixels) | 224 | 256 | 288 | 320 |
|---|---|---|---|---|
| E007 — Object only (Only-FG) | 95.1 | 95.1 | 95.0 | 95.2 |
| E008 — Object only (Only-FG) | 91.2 | 92.9 | 93.7 | 94.6 |
| E008 — Only-FG, small objects | 79.7 | 82.7 | 84.4 | 86.2 |
| E007 — **BG-Gap** | 4.2 | 4.9 | 5.7 | 6.6 |
| E008 — **BG-Gap** | 7.2 | 7.1 | 7.4 | 8.5 |
| E008 − E007 (paired 95% CI) | +2.9 [+2.2, +3.8] | +2.2 [+1.5, +3.0] | +1.7 [+0.9, +2.4] | +1.8 [+1.0, +2.6] |

Compared with what we expected:
- ✓ E008's object-only accuracy goes up with larger images, as expected (91.2 → 94.6; small objects 79.7 → 86.2). E007's does not change. So the size mismatch is real: E008 recognises objects better when they look bigger, as in its training.
- ✗ **Main prediction wrong:** E008's BG-Gap does not go down. It stays at 7.1–7.4 up to 288 and rises at 320. Change from 224: −0.1 [−0.7, +0.5] at 256, +0.2 [−0.5, +0.9] at 288.
- ✗ E007's BG-Gap goes **up** with larger images (4.2 → 6.6), mostly because Mixed-Rand drops (93.3 → 90.2). We did not expect this and cannot explain it yet.
- The difference between the two models shrinks a little (2.9 → 1.7–2.2), but partly because E007 rises, not because E008 falls. It stays clearly above 0 at every size.

**Conclusion.**
- The size explanation is **rejected** for the BG-Gap. Size explains why E008 recognises objects a little worse, but not why backgrounds mislead it more.
- Key observation: at 320 pixels, E008 recognises objects alone about as well as E007 at 224 (Only-FG 94.6 vs 95.1), yet its BG-Gap is twice as large (8.5 vs 4.2). So E008's extra background reliance does **not** come from weaker object recognition. When object and background disagree, E008 gives more weight to the background.
- Remaining explanations, not tested yet:
  - **Partial objects:** about 12% of the crops keep less than a quarter of the object. In those crops the background is the best clue, so the model may learn to trust it more.
  - **No memorisation:** E007 reached 100% training accuracy, and its BG-Gap fell from about 5–6 to 4.2 while it did. E008 never reaches 100% (98%), and its BG-Gap stays at the early level.
  - **The flip:** very unlikely, but untested.
- A clean next test: train with the flip only, and with milder crops, to see whether the BG-Gap grows with the strength of cropping.

### Iteration 6 — Which part of the augmentation raises the BG-Gap? (E010, E011, 3 seeds each)

**Question.** E008 (flip + crops of 8–100% of the image) raised the BG-Gap from 4.2 to 7.1, and Iteration 5 showed that object size is not the reason. We split the augmentation into its parts, changing one thing at a time:
- **E010 = flip only.** Compared with E007 (no augmentation), it tests the flip.
- **E011 = flip + milder crops (25–100% of the area).** Compared with E008, it tests the strength of the crop.

Both run in one Kaggle session, but they are separate experiments.

**What the milder crop changes** (simulated on 1,000 training images, 10 crops each):

| Crop | Object share of the crop | Crops keeping < 25% of the object |
|---|---|---|
| 8–100% (E008) | 52% | 11.9% |
| 25–100% (E011) | 51% | 1.6% |

The zoom stays almost the same; what changes is how often the object is mostly cut away. So E011 tests the "partial objects" explanation from Iteration 5.

**Expected** (written before running, 2026-11-05):
- **E010 (flip only):** the BG-Gap stays within ±0.5 of E007's 4.2. Training accuracy reaches about 100%, as in E007.
- **E011 (milder crops):**
  - If partial objects cause the rise, the BG-Gap falls back close to E007: **5.0 or less**.
  - If it stays near E008's 7.1 (6.5 or more), partial objects are not the cause either.
  - A value in between means that they explain part of the rise.
- E011 will probably also reach a higher training accuracy than E008 (98%). So a lower BG-Gap would fit both "partial objects" and "no memorisation". We report the final training accuracy to discuss this, but this experiment cannot separate the two.
- Accuracy on original images: about 99% for both.

**Controls.** Everything else as E007/E008: same model, settings, 15 epochs, seeds 0–2, same test images (224 pixels). Seed 0 is tested after every epoch for the learning curve.

**Result** (2026-11-09, 3 seeds, mean ± std; script: `src/eval/iteration6_analysis.py`).

| | No augmentation (E007) | Flip only (E010) | Flip + crop 25–100% (E011) | Flip + crop 8–100% (E008) |
|---|---|---|---|---|
| Original images | 99.0 | 99.1 | 98.8 | 98.6 |
| Object only (Only-FG) | 93.9 | 94.0 | 92.3 | 92.4 |
| Background only (Only-BG-T) | 41.4 | 41.1 | 40.2 | 42.1 |
| Mixed-Same | 97.3 | 97.4 | 96.9 | 96.8 |
| Mixed-Rand | 93.2 | 92.7 | 91.0 | 89.7 |
| **BG-Gap** | **4.2 ± 0.13** | **4.8 ± 0.65** | **5.9 ± 0.58** | **7.1 ± 0.34** |
| BG-Gap of each seed | 4.2, 4.0, 4.3 | 4.2, 5.4, 4.7 | 6.3, 5.2, 6.1 | 7.2, 7.4, 6.7 |
| Training accuracy at the end | 100% | 100% | 99.7% | 98.0% |

Paired BG-Gap differences, one per seed (95% CI of each in `results/comparisons.csv`):
- Flip − none: −0.1, +1.4, +0.5. Only the second interval excludes 0.
- Crop 25 − none: +2.1, +1.2, +1.8. All intervals exclude 0.
- Crop 25 − crop 8: −0.9, −2.2, −0.6. The third interval just includes 0.
- Crop 25 − flip: +2.2, −0.2, +1.3. The seeds do not agree.
- Crop 8 − flip: +3.0, +1.9, +2.0. All intervals exclude 0.

Compared with what we expected:
- ~ **Flip only:** the mean (4.8) is just outside the expected range (4.2 ± 0.5). The difference from E007 is about the size of the variation between seeds, so we cannot say the flip has an effect (D-008). Most of seed 1's rise comes from one class: ship (18.3, against 7.9 without augmentation).
- ✓ **Milder crops:** the BG-Gap (5.9) falls between our two limits (5.0 and 6.5), which is the "explains part of the rise" outcome. Such crops fell by 87% (11.9% → 1.6%), but the rise over flip only fell by about half (2.3 → 1.1 points).
- ✓ Training accuracy is higher with milder crops (99.7% vs 98.0%).
- ✓ Accuracy on original images is about 99%.

**Looking closer** (analyses chosen after seeing the result):
- **The stronger the augmentation, the higher the BG-Gap:** 4.2 → 4.8 → 5.9 → 7.1. Only the end points of this trend are firm. None vs crop 25, none vs crop 8, flip vs crop 8 and crop 25 vs crop 8 do not overlap between seeds. None vs flip and flip vs crop 25 do.
- **Object recognition and the BG-Gap change separately.** Both crops lower Only-FG by the same amount (92.3 and 92.4; small objects 82.5 in both), but their BG-Gap differs (5.9 vs 7.1). This agrees with Iteration 5.
- **No setup reads backgrounds better on their own.** Only-BG-T stays at 40–42%. The whole change is in Mixed-Rand, when object and background disagree.
- **Mixed-Rand mistakes** (background from another class), naming the background's class: 2.8% (none), 3.2% (flip), 4.0% (crop 25), 4.4% (crop 8). Other mistakes: 4.5%, 4.7%, 5.7%, 6.7%.
- **Small objects carry the effect** (BG-Gap on small objects): 10.1, 10.6, 13.1, 15.6. Large objects stay below 1 in all four.
- **Per class** (BG-Gap: none / flip / crop 25 / crop 8):

  | deer | ship | frog | plane | bird | equine | cat | truck | dog | car |
  |---|---|---|---|---|---|---|---|---|---|
  | 10.2 / 9.6 / 12.5 / 16.4 | 5.9 / 12.3 / 9.9 / 12.6 | 5.0 / 5.5 / 7.6 / 11.0 | 5.9 / 6.9 / 8.2 / 8.9 | 4.8 / 3.2 / 6.3 / 6.5 | 2.9 / 2.3 / 3.6 / 4.8 | 2.6 / 2.8 / 4.3 / 4.4 | 2.5 / 2.8 / 3.9 / 4.1 | 2.1 / 1.8 / 2.4 / 1.9 | −0.1 / 0.5 / −0.1 / 0.0 |

- **During training** (seed 0): every setup starts high (5–9). Without crops it falls to about 4 once training accuracy reaches 100%. With crops it stays higher (about 6 and 7).

**Conclusion.**
- It is the **crop** that raises the BG-Gap, and more with stronger crops. The flip alone has no clear effect.
- Generic augmentation does not reduce background reliance in any of the three setups, as the project's idea says.
- Removing the extreme crops takes away about half of the crop's effect. Partial objects are one possible reason. The rest is not explained.
- "Not fully fitting the training data" also fits: the training loss follows the same order as the BG-Gap. This experiment cannot separate the two explanations, as we said before running it.
- **Correction to Iteration 3:** we said a change of 0.5 would be detectable, because E007's seeds agree so closely (± 0.13). With augmentation, seeds vary by 0.3–0.65. In practice, a difference needs to be about 1 point or more.

### Iteration 7 — Do random backgrounds during training reduce background reliance? (E012, 3 seeds)

**Question.** This is the project's main test. Generic augmentation did not reduce the BG-Gap (Iterations 4 and 6). Now the background changes and the object does not (D-019). If the background stops giving clues during training, does the model stop relying on it? We compare with the baseline, E007. The only change is the random backgrounds.

**Expected** (written before running, 2026-11-09; E007 values in brackets):
- **Main prediction:** the BG-Gap falls to **2.0 or less** (4.2). Mixed-Rand rises to 95% or more (93.2).
- Background-only accuracy falls, because backgrounds teach nothing about the class:
  - Only-BG-T (tiled background): 25% or less (41.4). Chance is 10%.
  - Only-BG-B (natural background with the object's box blacked out): 30% or less (41.8).
- On Mixed-Next, the share of mistakes naming the background's class falls to 30% or less (59%).
- Original images: 97% or more (99.0). Validation, which uses natural photos: 97% or more (99.0).
- Object only (Only-FG): within 2 points of the baseline (93.9). The model has never seen black backgrounds, so it may not improve.
- Per class: the largest falls are in classes with a typical background: deer, ship and frog.

**How we will read the result.**
- BG-Gap falls **and** Only-BG-B falls: the model really learned to ignore the background.
- BG-Gap falls but Only-BG-B stays near 40%: the model may only have got used to pasted images. Only-BG-B has nothing pasted on it, so it is the key check.
- Original images fall below 97%: the cost is too high, and we try 50% of the images.

**Controls.** Everything else as E007: same model, settings, 15 epochs, seeds 0–2, same test images (224 pixels). Seed 0 is tested after every epoch for the learning curve.

**Result** (2026-11-18, 3 seeds, mean ± std; script: `src/eval/iteration7_analysis.py`).

| | Baseline (E007) | Random backgrounds (E012) | Difference |
|---|---|---|---|
| Original images | 99.0 ± 0.05 | 97.5 ± 0.16 | −1.5 |
| Object only (Only-FG) | 93.9 ± 1.2 | 98.4 ± 0.06 | +4.5 |
| No-FG (object blacked out) | 53.5 ± 1.6 | 33.3 ± 0.4 | −20.2 |
| Only-BG-B (box blacked out) | 41.8 ± 2.3 | 12.4 ± 0.3 | −29.4 |
| Only-BG-T (tiled background) | 41.4 ± 1.2 | 15.0 ± 1.5 | −26.4 |
| Mixed-Same | 97.3 ± 0.2 | 98.4 ± 0.04 | +1.1 |
| Mixed-Rand | 93.2 ± 0.1 | 98.3 ± 0.2 | +5.2 |
| **BG-Gap** | **4.2 ± 0.13** | **0.1 ± 0.13** | **−4.1** |
| Validation (natural photos) | 99.0 | 97.6 | −1.4 |

- BG-Gap per seed: 0.0, 0.3, 0.1. Paired difference E012 − E007: −4.2 [−4.9, −3.6], −3.8 [−4.5, −3.1], −4.2 [−4.9, −3.5].

Compared with what we expected:
- ✓ **Main prediction:** the BG-Gap falls to 0.1 (expected 2.0 or less). Mixed-Rand rises to 98.3%.
- ✓ **Key check:** Only-BG-B, which has nothing pasted on it, falls to 12.4% (expected 30% or less). Only-BG-T falls to 15.0%. Chance is 10%.
- ✗ Mixed-Next mistakes naming the background's class: 37% (expected 30% or less). But there are only about 90 mistakes per seed (E007: 320–390). Counted in images, mistakes that name the background's class fall from about 200 to about 34 per seed.
- ✓ Original images 97.5% and validation 97.6%: just above our 97% limit.
- ✗ Object only (Only-FG) rose much more than expected: 93.9 → 98.4 (we expected no change).
- ✓ The BG-Gap is close to 0 in every class (−0.2 to 0.5). The largest falls are in deer (10.2 → −0.1), plane and ship (5.9 → about 0) and frog (5.0 → 0.1).

**Looking closer** (analyses chosen after seeing the result):
- **Without an object, the model mostly answers "ship"** (68–85% of Only-BG-B images, depending on the seed). It seems to be its default answer when there is no object. So ship's high Only-BG-B accuracy (83.5%) is this default answer, not background reading.
- **No-FG stays at 33%,** above chance. No-FG keeps the object's outline (in black), so the model may recognise the shape. Only-BG-B hides the shape and is near chance. (Likely explanation, not tested.)
- **The cost is in small objects on natural photos.** Original accuracy for small objects: 98.5 → 95.4; for large objects: 99.0 → 98.6. In real photos, the background helps with small objects, and E012 no longer uses that help.
- **E012 is better on pasted images than on natural photos** (Mixed-Same 98.4 vs Original 97.5). E007 is the other way round (97.3 vs 99.0). So E012 is partly "used to" pasted images. This does not change the BG-Gap, because both of its variants are pasted images, and Only-BG-B confirms the result without pasting.
- **Object recognition improves most for small objects:** Only-FG 86.8 → 97.2.
- **During training** (seed 0): the BG-Gap is about 0 and Only-BG-B about 12% from the first epoch. Original accuracy rises slowly (95.5 → 97.4).

**Conclusion.**
- Random backgrounds remove the measured background reliance almost completely (BG-Gap 4.2 → 0.1). This holds in all seeds, all classes and all object sizes.
- This supports the project's main idea. Generic augmentation did not reduce the BG-Gap (it rose to as much as 7.1). An intervention that changes the background but not the object removes it.
- The model did not just get used to pasted images: on natural backgrounds with nothing pasted (Only-BG-B), it is near chance.
- **The cost:** 1.5 points on original photos, mostly for small objects. Relying on the background is not only a shortcut. In natural photos it is sometimes useful information.
- **Limits:**
  - The intervention needs object masks at training time.
  - Pasted objects keep a thin border of their original background (F-10). The BG-Gap cannot show whether the model uses that border. Testing with slightly shrunk masks would check it.

### Iteration 8 — Where do the models look? (Grad-CAM, E013 border check; 3 seeds)

**Question.** Do the heat maps agree with the BG-Gap? We expect models that rely more on the background to put less of their Grad-CAM map on the object (D-020). We also check whether E012 used the thin border of original background that stays around pasted objects.

**Setup.**
- Grad-CAM for the correct class, on the original test images and on Mixed-Rand, for E007, E010, E011, E008 and E012 (3 seeds each).
- Mask energy = share of the map on the object; compared with the object's area.
- Tool check: the same with a ResNet-50 with random weights. A first small test (106 images) gave 33% energy for 36% area, before any trained model was looked at.
- Border check (E013): Mixed images rebuilt with masks shrunk by 4 pixels, with the same object/background pairs.

**Expected** (written before running, 2026-11-18):
- Every trained model puts clearly more of its map on the object than the object's area (at least 10 points more for E007 on original images).
- **Main prediction:** E012 puts more of its map on the object than E007, by at least 3 points on original images, in all 3 seeds.
- The order follows the BG-Gap the other way round: E012 > E007 ≈ E010 > E011 > E008. E008 is at least 2 points below E007.
- On Mixed-Rand the same order appears, with a larger difference between E012 and E007 than on original images.
- The differences are largest for small objects.
- Tool check: the random network's energy stays within 5 points of the object's area, and its maps do not look like those of the trained models.
- **Border check:**
  - Shrinking the masks also removes a little of the object, so all models lose some accuracy on Mixed images. For E007 we expect a loss of 2 points or less, and about the same BG-Gap (within 1 point).
  - If E012 did not use the border, its loss is at most 1 point larger than E007's and its BG-Gap stays at 1 or less.
  - If E012 loses at least 2 points more than E007, it was partly using the border.

**Result** (2026-11-24, 3 seeds; script: `src/eval/iteration8_analysis.py`).
- Kaggle found the weights of E007 (retrained) and E012 only. E008, E010 and E011 are still missing, so the comparison between augmentations is not done yet.
- The retrained E007 models give exactly the same predictions as the original ones (all 41,708 images, all 3 seeds).

**Where the models look** (share of the Grad-CAM map on the object; the object covers 37.4% of the image on average):

| | E007 (baseline) | E012 (random backgrounds) | Random weights |
|---|---|---|---|
| Original images | 56.4 ± 0.3 | **65.6 ± 0.1** | 31.9 |
| Mixed-Rand | 61.5 ± 0.2 | 63.7 ± 0.3 | 32.3 |
| Original, small objects (area 14%) | 31.6 | 41.8 | 11.0 |
| Original, medium objects (area 35%) | 58.2 | 68.8 | 29.2 |
| Original, large objects (area 63%) | 79.5 | 86.1 | 59.1 |

- E012 − E007 on original images, per seed: +9.3 [+9.2, +9.5], +8.7 [+8.6, +8.9], +9.4 [+9.2, +9.6].
- Per class, the largest gains are in frog (+14.2), ship (+11.7), bird (+11.7) and deer (+9.8); the smallest in dog (+6.6) and car (+6.5).
- Similarity of the maps (rank correlation, 1 = same): two seeds of the same model 0.90–0.93; E007 vs E012 0.87; trained vs random weights 0.24.

**Border check** (Mixed images with masks shrunk by 4 pixels; change in accuracy, mean of 3 seeds):

| | E007 | E012 |
|---|---|---|
| Mixed-Same | −1.0 | −1.4 |
| Mixed-Rand | −2.3 | −1.5 |
| BG-Gap, normal → shrunk masks | 4.2 → **5.5** | 0.1 → 0.2 |

- With shrunk masks, E012 − E007 in BG-Gap, per seed: −5.2 [−6.0, −4.4], −5.3 [−6.2, −4.5], −5.4 [−6.2, −4.6].

Compared with what we expected:
- ✓ E007 puts much more of its map on the object than the object's area (56.4% vs 37.4%).
- ✓ **Main prediction:** E012 puts 9 points more of its map on the object than E007, in all 3 seeds (expected at least 3).
- — The order of all five models could not be tested, because three were missing.
- ✗ On Mixed-Rand the difference is **smaller** (+2.2), not larger. Reason: Grad-CAM shows where the evidence **for the correct class** comes from. In Mixed-Rand the background belongs to another class, so it gives no evidence for the correct class, for either model. Only original images, where the real background does support the class, show the difference.
- ~ By size: the gain is similar for small and medium objects (+10.2, +10.6), and smaller for large objects (+6.6), which already fill most of the image.
- ~ Tool check: with random weights, 31.9% of the map is on the object, a little below its area (37.4%; we expected within 5 points). It clearly does not prefer the object, and its maps do not look like those of the trained models (0.24 vs 0.90–0.93). The tool passes.
- ✗ Border check for E007: its BG-Gap **rises** from 4.2 to 5.5 (we expected within 1 point). Without the border, E007 loses more on Mixed-Rand (−2.3) than on Mixed-Same (−1.0).
- ✓ Border check for E012: it loses about the same on both (−1.4 and −1.5), and its BG-Gap stays at 0.2. That loss comes from the object pixels removed, not from the background.

**Looking closer** (chosen after seeing the result): on Mixed-Rand, when E007 is wrong, only 42% of its map for the correct class is on the object (63% when it is right).

**Conclusion.**
- **Grad-CAM agrees with the BG-Gap.** E012 takes its evidence more from the object (66% vs 56%), most of all in classes with a typical background. This is a second, independent view of the Iteration 7 result.
- The maps of the two models are still broadly similar (0.87). E012 does not look somewhere else; it moves part of its attention from the background to the object.
- **E012 does not use the leftover border.**
- **E007 does use it**, so the normal BG-Gap underestimates the baseline's reliance on the background. Without the border it is 5.5 instead of 4.2, and E012's improvement is even larger (about −5.3 instead of −4.1).
- **Limit:** Grad-CAM for the correct class cannot show what misleads a model. Maps for the predicted (wrong) class would show that.

### Iteration 9 — Masks in the architecture or in the objective? (E014 second output, E015 gradient penalty; 3 seeds each)

**Question.** E012 used the masks to change the training **data** and removed the BG-Gap. Do the masks also work when used in the **architecture** (a second output that draws the object's silhouette) or in the **objective** (a penalty when the decision depends on background pixels)? Both train on the normal photos, so the model cannot just get used to pasted images (D-022).

**Plan.**
1. Build the variants of our validation images (D-021).
2. Weight search, seed 0, evaluated **only on validation variants**: weights 0.1, 1 and 10 for both E014 and E015, with gradient clipping (D-022). For reference, E007 and E012 (seed 0) are also evaluated on the validation variants.
3. Choose one weight per method with the D-021 rule.
4. Train the chosen weights with 3 seeds and evaluate on the test variants, plus Grad-CAM (D-020).

**Expected on the test set** (written before running, 2026-11-24; E007 / E012 in brackets):
- **Second output (E014):** little effect. Knowing where the object is does not force the classifier to ignore the background.
  - BG-Gap 3.0 or more (4.2 / 0.1).
  - Only-BG-B 35% or more (41.8 / 12.4).
  - Original images 98.5% or more (99.0 / 97.5).
  - The model does learn the silhouette: on validation, its 7×7 predictions match the masks clearly better than chance.
- **Gradient penalty (E015):** a real but partial effect, at a smaller cost than E012.
  - BG-Gap between 0.5 and 3.0.
  - Only-BG-B below 35%.
  - Original images 98.0% or more.
  - Grad-CAM: at least 3 points more of the map on the object than E007 (56.4%).
- If the second output also lowers the BG-Gap below 3.0, our idea "knowing is not ignoring" is wrong.

**Weight search** (2026-11-25, seed 0, validation variants only; D-021).

Second output (E014), all three weights trained normally:

| Weight | 0.1 | 1 | 10 |
|---|---|---|---|
| Validation photos (accuracy) | 99.4 | 99.4 | 98.9 |
| **Validation BG-Gap** [95% CI] | **5.0** [4.0, 6.1] | **4.5** [3.5, 5.4] | **5.3** [4.2, 6.5] |
| Only-BG-B | 44.1 | 41.7 | 36.1 |
| Silhouette error (average guess: 0.39) | 0.09 | 0.07 | 0.06 |

- The paired differences between weights are all within ±0.9 points, and every interval includes 0. The weight does not change the BG-Gap.
- The second output does learn the silhouette: its error is 4–6 times smaller than always guessing the average share.
- With the largest weight, background-only accuracy (Only-BG-B) falls (44 → 36), but the BG-Gap does not.
- **Choice with the D-021 rule:** all three keep at least 97% accuracy. The lowest BG-Gap is weight 1 (4.5), but weights 0.1 and 10 are within 1 point of it, so the rule picks the smallest: **weight 0.1**.
- We have no E007 reference on the validation variants: Kaggle did not find its weights. The comparison with E007 will be on the test set (3 seeds).

Gradient penalty (E015): **the first search failed because of our code.** The model never changed during the 15 epochs: the loss stayed constant, training accuracy stayed at 13.7%, and the three weights gave exactly the same predictions. Cause: an extra ×1024 factor overflowed the GPU's 16-bit numbers, so every update was skipped. Laptop tests did not show it, because the laptop computes in 32 bits. Fix: factor removed, `--no-amp` option for full 32-bit training, and an alarm that stops a run when most updates in the first epoch are skipped. These runs were not recorded. The search is repeated.

Second try (2026-11-25): without the ×1024 factor, 166 of 296 updates in the first epoch were still skipped, so the alarm stopped the run. The automatic retry in full 32 bits started, but it would take about 18 hours for the three weights, more than a Kaggle session allows. The penalty now runs in 32 bits on 16 images per batch (D-022).

Third try (2026-11-27): the fix works. No update was skipped in any epoch. One epoch takes 5.6 minutes (E014: 1.4) and 6.0 GB of GPU memory.

| Weight | 0.1 | 1 | 10 | *E014, weight 0.1* |
|---|---|---|---|---|
| Validation photos (accuracy) | 96.5 | 95.3 | 93.7 | *99.4* |
| Only-FG | 89.0 | 85.3 | 80.0 | *95.1* |
| Only-BG-B | 19.0 | 15.7 | 15.9 | *44.1* |
| **Validation BG-Gap** [95% CI] | **5.8** [4.5, 7.1] | **7.2** [5.6, 8.6] | **8.3** [6.7, 9.9] | *5.0 [4.0, 6.1]* |

E014 is shown for reference: on the test set it behaves like E007 (see below), and we have no E007 run on the validation variants.

- The penalty changes the model a lot, but not as we expected:
  - It can no longer guess the class from the background alone: Only-BG-B 44 → 19, No-FG 50 → 31.
  - But a background of another class misleads it at least as much as before. The BG-Gap does not go down (5.8 vs 5.0), and it grows with the weight.
  - It recognises objects worse: −2.8 points on photos, −6.1 on Only-FG.
- **No weight passes the D-021 rule** (at least 97% on validation photos), and the rule did not say what to do then. Weight 0.1 is the best on every measure: most accurate, lowest BG-Gap, smallest weight. Decided (D-021, 2026-11-27): take weight 0.1 to the test set and report that it misses the accuracy bar.

**Looking closer** (chosen after seeing the result; E015 − E014, both weight 0.1, seed 0: same start, same batches; script: `python -m src.eval.iteration9_analysis search`):
- Paired differences: photos −2.8 [−3.6, −2.1], Only-FG −6.1 [−7.3, −4.9], No-FG −18.6 [−21.0, −16.2], Only-BG-B −25.2 [−27.4, −22.9], BG-Gap +0.8 [−0.5, +2.1].
- Is the BG-Gap higher only because E015 recognises objects worse? We kept the 1,834 objects that both models get right on Only-FG and on the photo. There, the BG-Gap is still higher: 3.7 vs 2.5, difference +1.2 [+0.1, +2.3].
- On Mixed-Rand, E015 predicts the background's class on 3.4% of images (E014: 3.0%). Most of its extra errors are other mistakes: only 26% of its errors follow the background (E014: 37%).

Compared with what we expected (validation, one seed; the test runs are still to come):
- ✗ BG-Gap between 0.5 and 3.0: 5.8.
- ✓ Only-BG-B below 35%: 19.0.
- ✗ Original images 98.0% or more: 96.5.
- ? Grad-CAM: needs the test runs.

Possible reasons (not tested):
1. **The penalty is local.** It asks that *small* changes to background pixels do not change the output, around each training photo. Replacing the whole background is a big change, outside what the penalty checks. Not reacting to small changes is not the same as ignoring the background.
2. **The masks are coarse.** The penalty only covers pixels outside the mask, and RIVAL10 masks include a band of background around the object. The model can still use that band. No-FG and Only-BG-B black out the band too, which may be why they drop so much. (This does not explain the BG-Gap: in Mixed images the band travels with the object.)
3. A side effect: the penalty's extra pass (16 images, training mode) also updates the BatchNorm statistics. We think this is minor, but it is a difference from E007.

**Result: second output (E014)** (2026-11-26, weight 0.1, 3 seeds; script: `src/eval/iteration9_analysis.py`).

| | E007 (no masks) | **E014 (second output)** | E012 (random backgrounds) |
|---|---|---|---|
| Original images | 99.0 ± 0.0 | 99.2 ± 0.0 | 97.5 ± 0.2 |
| Only-BG-B | 41.8 ± 2.3 | 41.4 ± 4.1 | 12.4 ± 0.3 |
| Mixed-Rand | 93.2 ± 0.1 | 93.3 ± 0.3 | 98.3 ± 0.2 |
| **BG-Gap** | 4.2 ± 0.1 | **4.0 ± 0.3** | 0.1 ± 0.1 |
| Grad-CAM share on the object (area 37.4%) | 56.4 ± 0.3 | 56.0 ± 0.1 | 65.6 ± 0.1 |
| Silhouette error, validation (average guess: 0.39) | – | 0.086 (all seeds) | – |

- E014 − E007 in BG-Gap, same seed, same images: +0.1 [−0.5, +0.7], −0.1 [−0.7, +0.5], −0.4 [−1.0, +0.2]. Average of the 3 seeds per image: **−0.2 [−0.5, +0.2]**.
- E014 − E007 on original images: +0.1, +0.3, +0.2. All seeds go slightly up, but below our 1-point bar.
- Test BG-Gap during training (mean of seeds): E014 follows E007 at every tested epoch (epoch 3: 5.0 vs 5.5; epoch 15: 4.0 vs 4.2).

Compared with what we expected:
- ✓ BG-Gap 3.0 or more: 4.0.
- ✓ Only-BG-B 35% or more: 41.4.
- ✓ Original images 98.5% or more: 99.2.
- ✓ The silhouette is learned: error 0.086, 4.5 times smaller than always guessing the average.
- So our idea "knowing is not ignoring" survives the test.

**Looking closer** (chosen after seeing the result):
- With the same seed, E014 and E007 start from the same weights and see the same batches in the same order. Only the second output (and clipping) differ.
- They give the same answer on 99.2% of original images, 94–95% of Mixed-Rand and 65–73% of Only-BG-B images. Two seeds of E007 agree less: 99.0%, 93.8% and 49–52%.
- Grad-CAM maps: E014 vs E007 0.93–0.94; two E007 seeds 0.93.
- So **the second output changes the model less than changing the seed does.**
- Per class, the BG-Gap changes are small and go both ways. One exception: ship (5.9 → 9.4; all three E014 seeds are above the highest E007 seed). It is one class out of ten, so it may be chance. Per-class Only-BG-B varies too much between seeds to read (deer in E007: 79, 51, 35).

**What the silhouettes look like** (2026-11-27; script: `src/eval/figure_silhouette.py`; the figure has RIVAL10 photos, so it stays in `figures/local/`).
- The first runs did not save the drawings, so we trained seed 0 again with the same settings (`E014-rn50-ft-seg-s0-rerun`). It gives exactly the same predictions on all 41,708 test images and the same silhouette error, so the figure shows the model analysed above. The rerun is not recorded as a new run.
- Images are chosen by a fixed rule: the image closest to the 10th, 50th, 90th and 99th percentile of the error, among objects covering 15–70% of the image.
- Good and typical cases (error 0.04 and 0.08): the drawing has the right shape and position, only blurred at the edges (the grid has just 7 × 7 cells of 32 × 32 pixels).
- Poor case (0.14): a herd of deer; the drawing fills the gaps between the animals.
- Among the worst (0.27): a zebra's head inside a car; the drawing spreads over the car door. Unusual scenes are where it fails.
- The error grows with object size (0.065 for objects under 15% of the image, 0.115 above 70%). This is partly the measure: small objects leave many cells that are easy to get right (all background).

**Conclusion (E014).**
- The network learns where the object is, but it uses the background just as much as E007. **Knowing where the object is does not make the classifier ignore the background.**
- Why: the second output only asks that the features *contain* the object's location. The classifier still averages all 49 cells of the 7×7 map, background cells included. Nothing in the loss says which cells the decision may use.
- A likely extra reason (not tested): the features already knew where the object is before. E007's Grad-CAM is already mostly on the object (56% vs 37% area). So the extra task is easy and barely changes the network.
- For phase B: using the masks as an extra target is not enough. The masks must change what the decision depends on: through the data (E012) or through the loss (E015). This makes E015 the key comparison.

**Result: gradient penalty (E015)** (2026-11-28, weight 0.1, 3 seeds; script: `src/eval/iteration9_analysis.py`, and `... closer` for the checks below).

| | E007 (no masks) | E014 (second output) | **E015 (penalty)** | E012 (random backgrounds) |
|---|---|---|---|---|
| Original images | 99.0 ± 0.0 | 99.2 ± 0.0 | **96.6 ± 0.1** | 97.5 ± 0.2 |
| Only-FG | 93.9 ± 1.2 | 94.9 ± 0.5 | **88.1 ± 0.5** | 98.4 ± 0.1 |
| Only-BG-B (box blacked out) | 41.8 ± 2.3 | 41.4 ± 4.1 | **20.2 ± 1.2** | 12.4 ± 0.3 |
| Only-BG-T (tiled background) | 41.4 ± 1.2 | 41.1 ± 0.5 | **32.6 ± 0.2** | 15.0 ± 1.5 |
| Mixed-Rand | 93.2 ± 0.1 | 93.3 ± 0.3 | **89.2 ± 0.5** | 98.3 ± 0.2 |
| **BG-Gap** | 4.2 ± 0.1 | 4.0 ± 0.3 | **4.9 ± 0.5** | 0.1 ± 0.1 |
| Grad-CAM share on the object (area 37.4%) | 56.4 ± 0.3 | 56.0 ± 0.1 | **56.8 ± 0.2** | 65.6 ± 0.1 |

- E015 − E007 in BG-Gap, same seed, same images: +0.9 [0.0, +1.7], +1.2 [+0.3, +2.0], +0.0 [−0.8, +0.8]. Average of the 3 seeds per image: **+0.7 [0.0, +1.3]**.
- E015 − E007 on original images: −2.4, −2.4, −2.3 (all intervals below 0). E015 also misses the 97% bar on the test set.
- The test agrees with the validation search (there: BG-Gap +0.8 against E014).
- **Not exactly repeatable.** Seed 0 should have repeated the search run with weight 0.1, but it differs from epoch 1 on (final validation 96.7 vs 96.6). The E014 rerun was identical. Possible causes: the penalty's second-order step is not exactly repeatable on the GPU, or the session got a different GPU (306 vs 338 s per epoch). Not checked. The 3 seeds agree closely, so the conclusions do not change.

Compared with what we expected:
- ✗ BG-Gap between 0.5 and 3.0: 4.9. It goes slightly up, not down.
- ✓ Only-BG-B below 35%: 20.2. But this overstates the effect (see below).
- ✗ Original images 98.0% or more: 96.6.
- ✗ Grad-CAM at least 3 points above E007: +0.4.

**Looking closer** (chosen after seeing the result):
- **Weaker object recognition does not explain it.** On objects that both E007 and E015 recognise alone (right on Only-FG and Original), E015's BG-Gap is still higher: +0.7, +1.0, −0.1 points.
- **It follows backgrounds of another class as often as E007.** On Mixed-Rand it names the background's class on 3.3% of images (E007 2.8%, E012 0.2%). Only the share of its errors falls (29% vs 39%), because it makes more errors of other kinds.
- **Only-BG-B overstates the effect.**
  - With the object's box blacked out, E015 answers "ship" on 42% of images (E007 10%, E012 76%). Like E012, it seems to answer "ship" by default when there is no object.
  - On tiled backgrounds (Only-BG-T, no black box), its answers look like E007's, and it still gets the class right 32.6% of the time (E007 41.4, E012 15.0). So E015 can still read the background.
  - The Only-BG-B drop is similar for small and large boxes (64 → 34 and 19 → 9), so it is not just a dark image.
  - For E012 both tests agreed. For E015 they do not: background-only accuracy depends on how the object is removed.
- **Per class, the BG-Gap rises where the background is large and even:** deer 10.2 → 12.6 and bird 4.8 → 7.1 (all three seeds above every E007 seed), plane 5.9 → 8.7 and ship 5.9 → 10.3 (most seeds). It falls for truck 2.5 → 1.1 and equine 2.9 → 1.4 (all seeds). On tiled backgrounds, E015 recognises deer (forest) and plane (sky) as well as E007.
- **Grad-CAM: the maps barely depend on the image.**
  - E015 draws almost the same blob on every image: each map is very similar to its average map (0.89; E007 0.75).
  - Putting that average map on every image already gives 52.9% on the object, against 56.6% with its own maps (E007: 49.7 vs 56.3).
  - This is why two E015 seeds have nearly the same maps (0.98).
  - On Mixed-Rand, less of the map falls on the object than for E007 (58.3 vs 61.5).
  - It helps a little when the object is in the centre and hurts when it is far from it (share on the object: central third 62.5 vs 61.0 for E007; furthest 10% 38.2 vs 41.1). The plane in `figures/local/gradcam_examples_e015.png` (44% → 26%) is an extreme case of this.
- During training, E015's test BG-Gap stays near 5 (epoch 3: 5.2, epoch 15: 4.9), while E007's falls from 5.5 to 4.2.

**Why the penalty does not lower the BG-Gap (our explanation, partly tested).**
- The penalty adds up the *squared* gradient of every background pixel. Suppose the model uses something spread over the whole background, like its overall colour (blue sky, green forest). Then each pixel matters only a little. For the average of N pixels, each gradient is 1/N, and the penalty is N × (1/N)² = 1/N, almost nothing. But Mixed-Rand changes all background pixels at once, so that use shows up in full.
- So the penalty mainly removes *local* background clues (edges, small details), not *spread-out* ones (colour, overall texture).
- What fits: the BG-Gap rises in classes with large even backgrounds (sky, water, forest), and tiled backgrounds, which keep colour and texture, are still read.
- Direct check: if E015 uses background colour, its extra BG-Gap should be largest when the colour changes most between Mixed-Same and Mixed-Rand. E015 − E007 by colour change (thirds): small +0.3 [−0.8, +1.5], medium +0.6 [−0.6, +1.7], large +1.1 [−0.1, +2.3]. The trend goes the expected way, but every interval includes 0, so **not confirmed**. (E007's BG-Gap does not depend on the colour change: 4.0, 4.7, 3.9.)

**Conclusion (E015).**
- The gradient penalty does not reduce background reliance as the BG-Gap measures it (4.2 → 4.9). It costs 2.4 points on photos and 5.8 on Only-FG.
- It does change the model: it guesses less often from a background with a black hole, and its Grad-CAM becomes a fixed blob. But a background of another class misleads it at least as much as before.
- **Not reacting to small changes in background pixels is not the same as ignoring the background.**
- Limits: one weight (0.1, chosen on validation and below the 97% bar); coarse masks; the extra pass also updates BatchNorm (see the search).

**Conclusion of Iteration 9: where must the masks act?**

| | Data (E012) | Architecture (E014) | Objective (E015) |
|---|---|---|---|
| BG-Gap (E007: 4.2) | 0.1 | 4.0 | 4.9 |
| Original images vs E007 | −1.5 | +0.2 | −2.4 |

- Only changing the data removed the BG-Gap.
- E014 and E015 train on the same photos as E007, where the background still predicts the class. The extra loss terms did not stop the model from using that link. E012 is the only method that breaks the link in the data itself.
- Iteration 10 (D-023) asks how much of the data must be changed.

### Iteration 10 — How much random background is needed? (E016: 25%, E017: 50%; 3 seeds each)

**Question.** E012 put a random background on 100% of training images. It removed the BG-Gap, but cost 1.5 points on photos. What happens with 25% or 50%? How do protection and cost change with the share *p*? (D-023)

**Expected** (written before running, 2026-11-27; E007 (0%) / E012 (100%) in brackets):
- **Main bet: "a little is enough."** Once the background sometimes misleads, the model stops trusting it when it sees the object.
  - BG-Gap: **1.5 or less at 25%**, 1.0 or less at 50% (4.2 / 0.1).
- **Only-BG-B falls less than the BG-Gap:** still 20% or more at 25% (41.8 / 12.4). With no object, the model may still use the background as a fallback.
- **Cost:** original images 98.5% or more at 25% (99.0 / 97.5). The cost grows with p.
- Also measured, from the same idea: small objects (smallest third) lose less than in E012 (98.5 → 95.4); Grad-CAM share on the object lies between E007 and E012 (56.4 / 65.6).

**How we will read the result.**
- BG-Gap of 2.5 or more at 25%: our bet is wrong. The effect is closer to "proportional": a straight line from 4.2 to 0.1 gives about 3.2 at 25% and 2.1 at 50%.
- Low BG-Gap but high Only-BG-B: the model ignores the background when it sees the object, but can still read it. This links to extra C.
- If 25% gives almost all the protection at almost no cost, it is a better recipe than 100%. Then we may try 10% (marked as chosen after seeing results).

**Controls.** As E012: same model, settings, 15 epochs, seeds 0–2, no augmentation, same test images. Only p changes. With the same seed, E007, E012, E016 and E017 start from the same weights and see the same images in the same order. Test variants every 3 epochs; Grad-CAM at the end.

**Result** (2026-11-29, 3 seeds, mean ± std; script: `src/eval/iteration10_analysis.py`; figure: `figures/tradeoff.png`).

| Share of training loads with a random background | 0% (E007) | **25% (E016)** | **50% (E017)** | 100% (E012) |
|---|---|---|---|---|
| Original images | 99.0 ± 0.0 | **98.6 ± 0.0** | **98.6 ± 0.1** | 97.5 ± 0.2 |
| Small objects (smallest third), original | 98.5 | 98.0 | 97.7 | 95.4 |
| Only-FG | 93.9 ± 1.2 | 98.1 ± 0.2 | 98.4 ± 0.1 | 98.4 ± 0.1 |
| Only-BG-B (box blacked out) | 41.8 ± 2.3 | 24.8 ± 7.0 | 21.2 ± 2.0 | 12.4 ± 0.3 |
| Only-BG-T (tiled background) | 41.4 ± 1.2 | 27.1 ± 1.7 | 23.3 ± 1.4 | 15.0 ± 1.5 |
| Mixed-Rand | 93.2 ± 0.1 | 98.2 ± 0.1 | 98.4 ± 0.1 | 98.3 ± 0.2 |
| **BG-Gap** | 4.2 ± 0.1 | **0.2 ± 0.1** | **0.2 ± 0.0** | 0.1 ± 0.1 |
| Grad-CAM share on the object | 56.4 ± 0.3 | 61.5 ± 0.3 | 62.8 ± 0.2 | 65.6 ± 0.1 |

- BG-Gap, paired, average of the 3 seeds per image: E016 − E007 −4.0 [−4.5, −3.5]; E016 − E012 +0.1 [−0.1, +0.3]; E017 − E016 0.0 [−0.2, +0.2].
- Original images: E016 − E007 −0.4, −0.3, −0.3 (all intervals below 0); E016 − E012 +1.2, +1.3, +1.0.
- Small objects: E016 − E007 −0.5, −0.4, −0.8; E012 − E007 about −3.1 in every seed.

Compared with what we expected:
- ✓ **Main bet, "a little is enough":** BG-Gap 0.2 at 25% (expected 1.5 or less) and 0.2 at 50% (1.0 or less). At 25% it is already as low as E012.
- ✓ Only-BG-B 20% or more at 25%: 24.8. But it varies a lot between seeds (see below).
- ✓ Original images 98.5% or more at 25%: 98.6, just above.
- ~ The cost grows with p: only from 50% to 100% (98.6, 98.6, 97.5). For small objects it grows at each step: 98.0, 97.7, 95.4.
- ✓ Small objects lose less than in E012: −0.5 vs −3.1.
- ✓ Grad-CAM between E007 and E012, and higher with p: 61.5, 62.8.

**Looking closer** (chosen after seeing the result):
- **The BG-Gap is gone at 25%, but the background can still be read.**
  - Only-BG-T (no black box) falls step by step with p: 41.4 → 27.1 → 23.3 → 15.0. The BG-Gap does not: 4.2 → 0.2 → 0.2 → 0.1.
  - So from 25% on, a background of another class no longer misleads the model when the object is there. Without an object, the model can still guess from the background, and this fades only slowly as p grows.
  - The model seems to *ignore* the background when it sees the object, not to *forget* it. Extra C would test this inside the network (not done).
- **Only-BG-B is noisy because of the "ship" default** (as in E015). E016 seeds: Only-BG-B 32.1, 24.1, 18.2, with "ship" answers on 31%, 43% and 63% of the images. The more a seed answers "ship", the lower its Only-BG-B. Only-BG-T is stable: 29.0, 26.7, 25.6.
- On Mixed-Rand, the model names the background's class on 0.3% of images at 25% and 50% (E007 2.8%, E012 0.2%).
- Every class has a BG-Gap near 0 at 25% (−0.2 to 0.7; deer 10.2 → 0.1).
- Recognising the object alone improves as much as with E012: Only-FG 98.1 at 25% (E007 93.9, E012 98.4). For small objects: 86.8 → 96.8.
- During training, at 25% the BG-Gap needs a few epochs to reach 0 (epoch 3: 0.9; epoch 15: 0.2). At 50% and 100% it is near 0 from epoch 3.

**Conclusion.**
- Random backgrounds on **25%** of training loads remove the BG-Gap as completely as on 100% (0.2 vs 0.1, no measurable difference). The cost on photos is about a quarter: −0.4 vs −1.5 points (small objects −0.5 vs −3.1).
- The background does not have to be useless as a clue, only unreliable. When it matches the class in about 78% of loads, the model already stops letting it override the object.
- The real background is still useful in natural photos. Keeping 75% real photos keeps most of that help.
- **Limits:**
  - 25% is the smallest share tested; the turning point may be lower.
  - p was not chosen on validation. "25% is enough" is read from the test set, so we can say it holds here, not that 25% is the best value (D-023).
