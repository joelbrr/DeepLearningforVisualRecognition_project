# Project Context — Background Shortcuts in Image Classification

> Course: Deep Learning for Visual Recognition, Aarhus University
> Supervisor: Henrik Pedersen
> Group of 3
>
> **How to use this file:** paste it as context at the start of a coding session, or
> keep it as `CONTEXT.md` at the repo root. It contains everything needed to start
> building: the research question, the dataset, the paper we replicate, the metrics,
> the experiment protocol, and the backlog. Update the "Status" and "Experiment log"
> sections as we go.

---

## 1. The research question

**How much of a classifier's accuracy comes from the background rather than the object,
and which interventions actually reduce that dependence?**

A model can report high test accuracy while relying on background correlations — grass
predicts dog, water predicts fish. Standard test accuracy cannot detect this, because
the test set carries the same correlations as the training set. The measurement
instrument and the flaw share a blind spot.

The sharp sub-hypothesis that makes this a research project rather than a replication:

> Augmentations that transform foreground and background **together** (crops, flips,
> colour jitter, RandAugment) will improve average accuracy but leave background
> reliance largely intact, because they generate more views of the same correlated
> pairs without ever decorrelating them. Only interventions that act **differentially**
> on foreground and background should move the needle.

Both outcomes are publishable within the course: if the hypothesis holds, we have a
clean negative result about standard augmentation; if it fails, explaining why is more
interesting.

---

## 2. Course constraints (these shape every decision)

From Henrik's project slides:

- **Project shape = one task × one or two investigation dimensions.**
  - Our task: **classification**. (His slides flag classification as the safest
    starting point; generation and advanced detection are higher-risk.)
  - Our dimensions: **background shortcuts** + **augmentation** (and arguably
    **interpretability**).
- **"Focus on the deep learning investigation, not surrounding application
  engineering."** No demo app, no pipeline plumbing, no UI. If we are writing code
  that is not training or evaluation, we have drifted.
- **Results do not have to improve.** A well-explained negative result is valid.
- **Novel architecture design is optional.** We are not expected to invent anything.
- **Cite only papers we have actually read.** He says this explicitly.
- Report: **6–8 pages, arXiv template, due 4 December**. (This file first listed a 5-minute group video too; on 2026-12-03 the group thought it is not required. Check the course page.)
- Also to hand in: the university's GAI declaration form and a contribution statement (1–3 sentences per person, the real split of work).
- Required: quantitative **and** qualitative analysis.

### What he actually wants methodologically

This is the most important part of the brief. He wants us to demonstrate an
**iterative debugging loop**, repeatedly:

1. Something is not working as intended, or we want to improve it.
2. Figure out what is causing it.
3. Find candidate ways of solving it.
4. Design a proper experiment that tests whether the candidate actually solves it.

Each experiment must have a stated reason: *why* are we doing this, *what* do we expect
to find, and *why* do we expect it. A menu of techniques tried in sequence is explicitly
not what he is assessing.

**Consequence for the report structure:** organise it as iterations
("we observed X → hypothesised Y → tested Z → found W → which raised the next
question"), not as a generic methods/results split.

---

## 3. The baseline we replicate first

**Xiao, K., Engstrom, L., Ilyas, A., Madry, A. (2021).
*Noise or Signal: The Role of Image Backgrounds in Object Recognition.* ICLR.**

- Paper: https://arxiv.org/abs/2006.09994
- Blog version (readable, good for the report intro): https://gradientscience.org/background/
- Code, data and eval script: https://github.com/MadryLab/backgrounds_challenge

### Headline findings to reproduce

- A standard pretrained **ResNet-50 drops to ~22% accuracy** when backgrounds are
  chosen adversarially, where a model that always predicts "dog" would get **11%**
  (9 classes).
- **Backgrounds alone support fairly successful classification** — a model trained and
  evaluated on background-only images performs well above chance.
- Models still often classify correctly when the **foreground is removed**.

### What "replication" means for us

Phase 0 deliverable, target **week 4–6**: a fine-tuned ResNet-50 on IN-9 with a
reproduced **BG-Gap** number and an Only-BG accuracy number. Once we have this, the
project cannot fail — everything after is upside.

---

## 4. The dataset — ImageNet-9 (IN-9)

> **Dataset decision (2026-10-04, D-014 in docs/DECISIONS.md).** IN-9's training data is offline and could not be
> rebuilt reliably, so **all training and interventions use RIVAL10** (Moayeri et al., CVPR 2022: 10 classes,
> 21,098 train / 5,286 test natural ImageNet images, a hand-drawn object mask for every image). The official IN-9
> **test** set (below) stays for evaluating *pretrained* models. The rest of this section describes IN-9 as originally
> planned.

Built by the same authors, specifically so the question can be asked at all. Without
foreground and background separated, there is no way to measure the effect.

### Composition

- **9 coarse classes**, formed by collapsing ImageNet classes sharing a WordNet ancestor:
  `dog, bird, vehicle, reptile, carnivore, insect, instrument, primate, fish`
- **45,405 training images / 4,050 test images**, class-balanced
- Chance accuracy ≈ **11%**
- Foreground/background separated using **ImageNet bounding boxes + GrabCut (OpenCV)**
- `IN-9L` is the larger training-set variant; check which one the repo's scripts expect

### The eight variants

| Variant | Foreground | Background | What it isolates |
|---|---|---|---|
| `Original` | intact | intact | the normal setting |
| `Only-FG` | intact | removed (black) | can the model recognise the object alone? |
| `No-FG` | silhouetted out | intact | can it answer from the scene with the object gone? |
| `Only-BG-B` | removed, box blacked | intact | background only, rectangular hole |
| `Only-BG-T` | removed, tiled over | intact | background only, no hole artefact |
| `Mixed-Same` | intact | replaced, **same class** | FG present, BG still class-consistent |
| `Mixed-Rand` | intact | replaced, **random class** | FG present, BG uninformative |
| `Mixed-Next` | intact | replaced, **next class** | FG present, BG actively misleading |

The `Only-BG-T` vs `Only-BG-B` pair exists because the black box in `-B` is itself a
cue; `-T` removes that artefact.

### Important properties to remember

- **The masks are included.** This is what makes the auxiliary-segmentation and
  saliency-penalty experiments possible without any annotation work.
- The repo ships `challenge_eval.py`, which takes a checkpoint and evaluates it.
- **Leakage caveat:** IN-9 is a subset of ImageNet, so an ImageNet-pretrained backbone
  has already seen these exact images *with their original backgrounds*. The original
  paper works with pretrained models anyway, but we must acknowledge this and should
  run one from-scratch control.
  *(Update 2026-10-04: still unknown. IN-9 filenames are the authors' own numbering, so name matching
  says nothing; a content-based search is needed. See docs/DECISIONS.md F-06.)*

---

## 5. Metrics — define these once, use them everywhere

Average accuracy on `Original` will barely move across every condition we test. If that
is our headline number we will conclude "nothing works" and have a boring report. The
project lives in the metrics below.

| Metric | Definition | What it tells us |
|---|---|---|
| **BG-Gap** | `acc(Mixed-Same) − acc(Mixed-Rand)` | Primary metric. Object identical in both; only background class-consistency changes. Cleanest isolation of the background effect. |
| **Only-BG accuracy** | `acc(Only-BG-T)` | Most interpretable. How well can the model do with **no object at all**? Compare against 11% chance. |
| **Only-FG accuracy** | `acc(Only-FG)` | How much is lost when the background is removed entirely. |
| **Mixed-Next confusion** | On `Mixed-Next`, how often does it predict the **background's** class? | Direct causal evidence of the shortcut — much stronger than an accuracy drop. |
| **Mask energy** | Fraction of GradCAM activation falling **inside** the foreground mask | Turns saliency from a picture into a number. Track across all conditions. |
| **Per-class BG-Gap** | BG-Gap broken down by class | Expect `fish`, `insect`, `bird` to lean hardest on context. Generates hypotheses cheaply. |

Always report per-class alongside the mean. Averages hide the interesting structure.

---

## 6. The iteration protocol

### Template for every experiment

```
## Iteration N — <short name>

OBSERVATION    What we measured that we don't fully understand.
HYPOTHESIS     A mechanistic explanation. Written BEFORE running anything.
PREDICTION     What each possible outcome would look like, numerically.
INTERVENTION   The single thing we change.
CONTROLS       What is held fixed. Which confounds this rules out, which it doesn't.
RESULT         What happened. Mean ± spread over seeds.
INTERPRETATION Which hypothesis survived. What question this opens next.
```

### Rules

1. **Change one thing per run.** If we change the architecture and the loss in the same
   run, we cannot attribute the result. Separate iterations.
2. **Both outcomes must be informative.** If "no effect" would be boring, the question
   is wrong — reformulate before spending compute.
3. **Three seeds minimum** before claiming any difference. Never claim a difference
   smaller than the seed-to-seed spread.
4. **Never report only average accuracy.** See §5.
5. **Log as we go.** Fill in the template at the time, not in December. The log *is*
   the report. Groups that reconstruct their reasoning at the end always produce
   something flatter than what actually happened.
6. **Keep an iteration fast.** Fixed subset + fixed seed so a debug run finishes in
   well under an hour. Full dataset only for final numbers.

### The planned arc

```
Phase 0  Reproduce the baseline BG-Gap            → de-risking checkpoint
   ↓
Phase 1  Diagnose: where does the reliance live?  → §7 diagnostics
   ↓
Phase 2  Cheap fix we predict will FAIL           → generic augmentation
   ↓
Phase 3  Targeted fix requiring masks             → background randomisation
   ↓
Phase 4  Does it generalise or just memorise?     → test on held-out variants
   ↓
Phase 5  Same effect without masks at train time? → aux head / saliency penalty
```

---

## 7. Experiment backlog

### Diagnostics (cheap, run early, they generate the hypotheses)

| # | Experiment | Hypothesis / what we expect |
|---|---|---|
| D1 | GradCAM mask energy per condition | Baseline model places a large fraction of activation outside the object. |
| D2 | Per-class BG-Gap breakdown | Classes with the most consistent context (`fish`, `insect`) rely most. |
| D3 | **Learning dynamics** — track Only-BG acc and BG-Gap **every epoch** | The shortcut is learned *first*, object features later. If so, early stopping on val accuracy may select the *most* shortcut-reliant checkpoint. Very cheap — extra eval inside a run we're doing anyway. |
| D4 | Mixed-Next confusion structure | On swapped backgrounds the model predicts the *background's* class, not a random one. |
| D5 | **Linear probe at depth** — predict the *background* class from frozen features at several layers, using Only-BG images | Tells us *where* in the network background information lives, hence where to intervene. |
| D6 | Frozen vs fine-tuned encoder; pretrained vs from-scratch | Separates reliance inherited from ImageNet pretraining from reliance created by fine-tuning. Also addresses the leakage caveat in §4. |
| D7 | Saliency sanity check (randomise model weights, re-run GradCAM) | Validates our own instrument before we build arguments on it. See Adebayo et al. |

### Interventions

| # | Experiment | Needs masks? | Hypothesis |
|---|---|---|---|
| I1 | Standard aug (crop + flip) | No | Average accuracy ↑, BG-Gap ≈ unchanged. |
| I2 | Strong generic aug (RandAugment / TrivialAugment) | No | Same as I1 — it moves FG and BG together. |
| I3 | CutMix / Mixup | No | Partially differential (patches cut across the boundary). Uncertain — genuinely interesting. |
| I4 | Random-resized-crop **scale sweep** | No | Tight crops zoom into the object (↓ reliance); loose crops can land on background only (↑ reliance). Non-monotonic? |
| I5 | **Background randomisation** (train on Mixed-Rand) | Yes | BG-Gap ↓ substantially. But: does it generalise, or just memorise the Mixed-Rand distribution? Test on Mixed-Next. |
| I6 | Background blur / suppression | Yes | Weaker version of I5. |
| I7 | **Auxiliary segmentation head** (shared backbone, `L = L_cls + λ·L_seg`) | Yes (train only) | Forcing an explicit FG/BG split reduces reliance. **Opposite prediction for a reconstruction head**, which rewards *retaining* background. |
| I8 | **Saliency / gradient penalty** (Ross et al.) — `L = L_cls + λ‖∇ₓf ⊙ (1−mask)‖²` | Yes (train only) | Same prior as I7 injected into the objective instead of the architecture. Closes the loop: we diagnose with saliency, then regularise it. |
| I9 | Group DRO — minimise worst (object-class × background-class) group loss | Group labels | Optimises the thing that's failing directly rather than hoping the average drags it along. |

### Key framing for the report

The same prior ("the object should matter more than the scene") can be injected in
three places: **in the data** (I5, I6), **in the architecture** (I7), **in the
objective** (I8, I9). Comparing where it has to live to actually bite is more
interesting than picking one.

### Known confounds to control for

- **Regularisation confound.** Background randomisation changes background reliance
  *and* acts as a general regulariser. Control: compare at matched average accuracy, or
  include a strong-but-background-agnostic augmentation of comparable strength.
- **λ sensitivity (I7, I8).** Too small → the aux objective is ignored; too large →
  classification degrades. Budget runs for a sweep. Fallback: uncertainty weighting
  (Kendall, Gal & Cipolla, CVPR 2018) learns task weights automatically.
- **Mask availability.** I5–I8 use masks a real deployment would not have. The gap
  between mask-free (I1–I4) and mask-requiring interventions is itself a result worth
  reporting, not just a limitation.

---

## 8. Reference papers

### Core (read these)

1. **Xiao, Engstrom, Ilyas, Madry (2021).** *Noise or Signal: The Role of Image
   Backgrounds in Object Recognition.* ICLR. https://arxiv.org/abs/2006.09994
   — our baseline, dataset and method.
2. **Geirhos et al. (2020).** *Shortcut Learning in Deep Neural Networks.*
   Nature Machine Intelligence. — conceptual framing and vocabulary.
3. **Geirhos et al. (2019).** *ImageNet-trained CNNs are biased towards texture;
   increasing shape bias improves accuracy and robustness.* ICLR.
   — closest precedent for our structure: identify a shortcut, then use a targeted
   augmentation (style transfer) as the intervention. Read for the experimental
   template, not just the finding.

### Supporting

4. **Adebayo et al. (2018).** *Sanity Checks for Saliency Maps.* NeurIPS.
   — essential before building any argument on GradCAM. Some widely used methods
   produce similar maps even with randomised weights.
5. **Ross, Hughes, Doshi-Velez (2017).** *Right for the Right Reasons: Training
   Differentiable Models by Constraining their Explanations.* IJCAI.
   https://arxiv.org/abs/1703.03717 — the input-gradient penalty (I8).
6. **Sagawa, Koh, Hashimoto, Liang (2020).** *Distributionally Robust Neural Networks
   for Group Shifts.* ICLR. — Group DRO, worst-group accuracy, Waterbirds.
7. **Selvaraju et al. (2017).** *Grad-CAM.* ICCV. — the diagnostic method itself.
8. **Kendall, Gal, Cipolla (2018).** *Multi-Task Learning Using Uncertainty to Weigh
   Losses.* CVPR. — λ fallback for I7.

### Recent related work (found by the group, 2026-10-03 — to read)

10. **Nauen, Moser, Raue, Frolov, Dengel (2025).** *ForAug: Mitigating Biases in Image Classification via
    Controlled Image Compositions.* arXiv:2503.09399. — segments ImageNet foregrounds, inpaints
    backgrounds, recombines them during training; reports reduced background reliance vs conventional
    augmentation. Closest recent precedent for I5 and for our sub-hypothesis.

### For the motivation section

9. **Beery, Van Horn, Perona (2018).** *Recognition in Terra Incognita.* ECCV.
   — the camera-trap paper where models fail on cows photographed on a beach. One
   sentence in the intro and the reader immediately understands why this matters.

---

## 9. Practical setup

### Losses

- **Classification: plain cross-entropy, unchanged.** IN-9 is class-balanced, so no
  reweighting or focal loss. Keeping the main objective fixed is deliberate — if we
  changed it too, we could not attribute results to the intervention.
- **Segmentation head (I7):** per-pixel BCE, or BCE + Dice if foreground occupies a
  small pixel fraction. Combine as `L = L_cls + λ·L_seg`.
- **Saliency penalty (I8):** `L = L_cls + λ·‖∇ₓf ⊙ (1 − mask)‖²`.

### Compute

- ResNet-50, 224×224, ~45k images: well under an hour per run on a single T4/P100.
- Kaggle Notebooks (~30 GPU-h/week, guaranteed) is usually more reliable than Colab's
  free tier.
- Keep a 10% subset that runs end-to-end in ~5 minutes for debugging.

### Suggested repo layout

```
configs/        one YAML per experiment condition
src/
  data/         IN-9 loading, variant selection, mask handling
  models/       backbone + heads
  train/        training loop (condition-agnostic)
  eval/         all metrics from §5, one function each
  explain/      GradCAM + mask energy
experiments/    one folder per iteration, with the §6 template filled in
logs/           per-epoch metrics (we need these for D3)
```

### Reproducibility checklist

- [ ] Seed everything; 3 seeds per reported condition
- [ ] Log per-epoch metrics, not just final (needed for D3)
- [ ] Same schedule/optimiser across compared conditions
- [ ] Record which IN-9 variant (`IN-9` vs `IN-9L`) each run used
- [ ] Save checkpoints so `challenge_eval.py` can be re-run later

---

## 10. Status

**Current phase:** Phase 0 — in progress (updated 2026-10-04). Dataset switched to RIVAL10 (D-014).

**Blocker found:** the official training data (IN-9, IN-9L and all variants) is offline —
every Dropbox link is disabled, and training masks never existed. See
`docs/DECISIONS.md` F-02/F-03 and the proposed fix D-003 (rebuild IN-9 train from ImageNet
on Kaggle, with GrabCut masks).

**Next actions**

*Done*
- [x] IN-9 test set downloaded and audited; evaluation code for the §5 metrics (`src/eval/`)
- [x] Reproduce the README's pretrained ResNet-50 row on IN-9 (Iteration 0, E001: BG-Gap 7.4 vs 7.3); E002 (RN-18), E003 (RN-50 V2)
- [x] D-006: ResNet-50 for everything
- [x] IN-9 training rebuild attempted and abandoned (offline data, IN-9 names are not ImageNet IDs) → D-014: RIVAL10

*IN-9 (pretrained models only)*
- [ ] Iteration 1: within-class object-size analysis (planned in docs/EXPERIMENTS.md, stored predictions only)

*RIVAL10 (all training and interventions)*
- [ ] Each group member downloads RIVAL10 themselves (research-only licence; never in git)
- [x] Loader + test variants built from the masks (`src/data/build_rival10_variants.py`, rules in D-015)
- [x] Iteration 2: pretrained models on RIVAL10 (E004–E006) done 2026-10-14; see docs/EXPERIMENTS.md
- [x] Decided: validation = 10% of RIVAL10 train, stratified, fixed seed (D-004); baseline without augmentation (D-016)
- [ ] Upload rival10.zip to Kaggle as a private dataset (user)
- [x] Training script `src/train/train.py` (tested on CPU with a tiny subset)
- [x] Baseline E007 (ResNet-50, no augmentation, 3 seeds): BG-Gap 4.2 ± 0.13, same as pretrained (Iteration 3)
- [x] Phase 2: E008 = baseline + crop & flip (D-017, Iteration 4) — done 2026-10-31: BG-Gap rises 4.2 → 7.1 (all 3 seeds), mostly on small objects; suspected cause: crops make objects look bigger in training than at test (not tested yet)
- [x] Iteration 5 (E009, 2026-11-05): enlarged test images. Size mismatch explains weaker object recognition in E008, not its higher BG-Gap (rejected). Next: flip only / milder crops
- [x] Iteration 6 (E010, E011, 2026-11-09): BG-Gap none 4.2, flip 4.8, crop 25-100% 5.9, crop 8-100% 7.1. The crop raises it, the flip has no clear effect; milder crops remove about half of the rise (cause not separated: partial objects or fitting)
- [x] Phase 3: E012 = random backgrounds on all training images (D-019, Iteration 7) — done 2026-11-18: BG-Gap 4.2 → 0.1 (all seeds, all classes), Only-BG-B 41.8 → 12.4; cost −1.5 on original photos (small objects)
- [x] Iteration 8 (Grad-CAM, E013, 2026-11-24): map share on the object E007 56.4% → E012 65.6% (area 37.4%); E012 does not use the border, E007 does (BG-Gap 4.2 → 5.5 with shrunk masks). Pending: Grad-CAM of E008/E010/E011 (weights not found on Kaggle)
- [x] Iteration 9, E014 (second output, 2026-11-26): silhouette learned (error 0.086 vs 0.39) but BG-Gap 4.2 → 4.0 (paired −0.2 [−0.5, +0.2]), Only-BG-B 41.4, Grad-CAM 56.0: no effect. Knowing is not ignoring
- [x] Iteration 9, E015 (gradient penalty, weight 0.1, 3 seeds) done 2026-11-28: BG-Gap 4.2 → 4.9 (paired +0.7 [0.0, +1.3]), original −2.4, Only-BG-B 41.8 → 20.2 but mostly a "ship" default (Only-BG-T still 32.6), Grad-CAM a fixed blob. Explanation (squared-gradient penalty ignores spread-out clues like colour) only partly supported. Seed 0 not bit-identical to the search run. Phase B conclusion: only changing the data (E012) removes the BG-Gap
- [x] Extra D (Iteration 10, D-023) done 2026-11-29: random backgrounds on 25% (E016) / 50% (E017) of loads. BG-Gap 0.2 / 0.2 (as E012's 0.1) at original 98.6 / 98.6 (E012 97.5; small objects −0.5 vs −3.1). Only-BG-T falls gradually (41 → 27 → 23 → 15): ignores rather than forgets. Figure `figures/tradeoff.png` (`src/eval/figure_tradeoff.py`)
- **Experiments closed 2026-11-29; now the report.** Not done (future work in the report): extra C (probe: forget vs ignore), 10% share, Grad-CAM of E008/E010/E011.
- [x] Report written in Overleaf (Rasmus 4.1–4.2, Ian 4.3–4.4, Joel 4.5–4.6), checked against the log 2026-12-02. Figures at printed size: `--report` options (variants, Grad-CAM E007 vs E012, silhouettes in `figures/local/report/`; `figures/tradeoff.pdf`). Table 1 compares with both the README row (same torchvision weights: 95.6 / BG-Gap 7.3) and the paper's own ResNet-50 (96.2 / 6.0)
- [x] AI declaration (university form) and contribution statement drafted 2026-12-03; the README has a short "Use of AI" section that matches the declaration
- [x] Seen/unseen check with the 197 ImageNet-val test images (D-011): small effect on our classes (<1 pp)

**Open decisions** (tracked in `docs/DECISIONS.md`)
- ~~Seeds per condition and how we report spread~~ → D-008 (3 seeds + paired 95% CI over per-image differences, normal approximation)
- ~~`IN-9` or `IN-9L` as standard training set~~ → neither: RIVAL10 (D-014)
- Whether to add Waterbirds as a controlled correlation-strength arm (stretch goal)
- Image resolution for the standard run (224 unless there's a reason)

---

## 11. Experiment log

> Append one entry per iteration using the §6 template. Do not batch this up at the end.

Moved to [`docs/EXPERIMENTS.md`](../docs/EXPERIMENTS.md) (narrative + auto-generated
results table from `results/experiments.csv`). Decisions: [`docs/DECISIONS.md`](../docs/DECISIONS.md).
