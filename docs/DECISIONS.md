# Decisions

This file lists the choices made in the project and the reason for each one. Results are in [EXPERIMENTS.md](EXPERIMENTS.md).

**The project.** Image classifiers sometimes recognise an object from its background instead of the object itself (for example, "water, so it is a fish"). We measure how much this happens and test which training changes reduce it. To measure it, we show the model edited test images, such as the object pasted onto a background from another class.

## Words used here

- **IN-9:** a test set from Xiao et al. (2021) with 9 classes, where every image also comes in edited versions.
- **RIVAL10:** a dataset from Moayeri et al. (2022) with 10 classes and an outline (mask) of the object in every image.
- **Variant:** an edited copy of a test image, for example "object only", "background only" or "object on another background".
- **Mixed-Same / Mixed-Rand / Mixed-Next:** the object pasted onto a background from the same class / a random class / the next class in the list.
- **BG-Gap:** accuracy on Mixed-Same minus accuracy on Mixed-Rand. The object is identical in both, so the difference shows how much the background helps the model.
- **Pretrained model:** a model already trained by others on ImageNet (1.2 million photos, 1,000 classes). **Fine-tuning:** training it further on our own data.

---

## Decisions in use

### D-001 — How we record results
**Decision:** our code saves every number automatically in `results/experiments.csv`. This file and EXPERIMENTS.md explain the reasoning.
**Why:** numbers copied by hand can contain mistakes, and the course grades the reasoning behind each experiment.

### D-002 — Our own evaluation code
**Decision:** we evaluate models with our own code (`src/eval/evaluate.py`), not the original authors' scripts.
**Why:** their scripts need a GPU and do not save the prediction for each image. Our code gives the same numbers as the original paper (experiment E001).

### D-004 — Validation data and test data
**Decision:** settings and models are chosen using validation data. Test data is used only to report final results. For RIVAL10, which has no validation set, we keep 10% of the training images aside: the same share from every class, chosen with a fixed random seed, and the list is saved in the repository.
**Why:** choosing with the test data would make the results look better than they really are.

### D-005 — Starting weights
**Decision:** we start from torchvision's "V1" ResNet-50 weights.
**Why:** the other version ("V2") was trained with strong data augmentation, which is one of the things we want to test. Starting from V2 would add that effect to every experiment. V1 is also the version the original paper used.

### D-006 — Model: ResNet-50
**Decision:** ResNet-50 for all experiments.
**Why:** the original paper used it, so our numbers can be compared with theirs. ResNet-18 relies more on the background (experiment E002), so results from the two models cannot be mixed.

### D-007 — Reading the answer of a pretrained model
**Decision:** a pretrained model chooses among 1,000 ImageNet classes. We convert its answer to one of our classes. If the answer belongs to none of them (for example "seashore"), it counts as wrong, which is the original paper's rule. We also report a second reading: which of our classes received the highest probability.
**Why:** the first rule allows comparison with the paper. The second shows information the first one hides (experiment E001).

### D-008 — How sure we are about a difference
**Decision:** every result gets a 95% confidence interval. Every training setup is run 3 times with different random seeds. A difference counts only if it is larger than the variation between those runs.
**Why:** small differences can appear by chance.

### D-009 — Does the model "follow" the background?
**Decision:** on Mixed-Next images, we count how many of the wrong answers name the background's class. If mistakes were random, this share would be 1 divided by (number of classes − 1).
**Why:** it shows directly that the model is reading the background.

### D-010 — Where we run things
**Decision:** evaluation runs on the laptop (no GPU) and training on Kaggle (free GPU). The data and the Python environment are kept outside OneDrive.
**Why:** the laptop has no GPU, and OneDrive slows down and can damage folders with many small files.

### D-011 — Did pretraining already see our test images?
**Decision:** on RIVAL10 we compare 197 test images that the pretrained model never saw with the rest. On IN-9 this cannot be checked (F-06).
**Why:** if the model had memorised the test images, its results would look better than they are.

### D-013 — How our code gets to Kaggle
**Decision:** Kaggle notebooks download our private GitHub repository using a read-only access token.
**Why:** Kaggle then runs exactly the same code as our laptops.

### D-014 — Dataset: RIVAL10
**Decision:** all training uses RIVAL10. The IN-9 test set is used only to evaluate models pretrained by others.
**Why:** IN-9's training data is no longer available (F-02), and we could not rebuild it reliably (F-06). RIVAL10 has natural photos, 10 classes and an object mask for every image, which all our planned experiments need.
**Notes:**
- Numbers from the two datasets cannot be compared directly; only trends can.
- RIVAL10 may be used for research only, so its images are never added to git.
- Other datasets considered: Waterbirds (artificial images, 2 classes), Oxford Pets (the background hardly relates to the class), ForNet (744 GB) and NICO++ (no masks).

### D-015 — How we build the RIVAL10 test variants
**Decision:** we create the edited test images ourselves from the masks (`src/data/build_rival10_variants.py`), following IN-9's rules:
- **Only-FG:** object kept, rest black.
- **No-FG:** object blacked out.
- **Only-BG-B:** the box around the object blacked out.
- **Only-BG-T:** a strip of background next to the object, repeated to fill the image. Only made when the strip is at least 5% of the image width or height, as in IN-9.
- **Mixed-Same / Rand / Next:** the object pasted onto the Only-BG-T background of another test image.

**Why:** RIVAL10 does not include these images, and following IN-9's rules keeps both datasets consistent.
**Result:** 5,283 images per variant (4,727 for Only-BG-T). The checks passed. The pairing of objects and backgrounds is saved in `results/rival10_test_variants_manifest.csv`.

### D-016 — First training setup (the baseline)
**Decision:** fine-tune the whole ResNet-50 (V1 weights) on RIVAL10, **without data augmentation**:
- SGD, learning rate 0.01, 15 epochs;
- 3 random seeds;
- we keep the model from the last epoch.

**Why:** each later experiment adds one change to this baseline (for example, one type of augmentation), so the effect of that change can be measured on its own. Keeping the last epoch avoids picking a "best" epoch in a way that could favour one setup.

### D-017 — How augmentation is applied
**Decision:**
- Augmentation is applied **only to training images**, which are always the original RIVAL10 photos.
- Validation and test images, including all test variants (Mixed-Same, Mixed-Rand, No-FG…), are never augmented. They are identical for every model.
- The first augmentation (experiment E008) is the standard ImageNet recipe:
  - **random crop:** a piece covering 8–100% of the image area, with a slightly changed width/height ratio, resized back to 224×224;
  - **horizontal flip** with probability 0.5.

  Nothing else (no colour changes). Stronger augmentations come later, one per experiment.

**Why:** augmenting the test images would change what we measure. Keeping the test identical means any change in BG-Gap comes from the training alone.

### D-018 — Enlarged test images, only as a check (Proposed)
**Decision:**
- All main results use the test images as they are (224 × 224).
- Only to test an explanation (Iteration 5), we also evaluate some models with the whole test image enlarged (`--test-size`). The same enlargement is applied to every image and every variant, and fixed before seeing results.
- These runs are recorded with their size in the `test_size` column. They are never used to choose a model or to report a "better" score.

**Why:** changing test images is fine when it is the same fixed rule for every model and is reported openly (as in Touvron et al., 2019). It is not fine when it is chosen after seeing which version gives the best score, because that is like tuning on the test set (D-004).

### D-019 — Random backgrounds during training
**Decision:**
- Every training image (100%) has its object cut out with its mask and pasted on the background of another random training image. A new background is drawn each time. The label stays the object's.
- Backgrounds come only from the 18,981 training images, and are built as in the test variants: a strip next to the object, repeated to fill the image. Only images with a strip of at least 5% can give a background (16,978 images, 89%).
- No other augmentation (no crop, no flip), so the only change from E007 is the background.
- Validation and test images are not changed (D-017). The model never receives a mask when it predicts.

**Why:** if the background is random, it no longer helps to guess the class, so only the object is useful. We use 100% because it is the clearest test and what the original IN-9 paper did. The other option was 50% of the images, which we will try only if accuracy on original photos drops.
**Limit:** the test Mixed images are made in the same way, and pasted objects keep a thin border of their old background (F-10). The model could improve just by getting used to pasted images. We check this with test images that have nothing pasted on them (Iteration 7).

### D-020 — Where the model looks: Grad-CAM and mask energy
**Decision:**
- We use **Grad-CAM** (Selvaraju et al., 2017) at the last block of the ResNet (a 7 × 7 map), for the **correct class**. We chose it over plain saliency maps, which are much noisier.
- From each map we compute the **mask energy**: the share of the map that falls on the object, using the test image's mask. The masks are only used to measure; the models never see them.
- We compare it with the object's area. A map that ignores the object would give about its area.
- **Tool check:** we repeat it with a network with random weights. Its maps should not prefer the object (Adebayo et al., 2018).
- **Border check:** we also test with Mixed images whose object masks are shrunk by 4 pixels. This removes the thin border of original background around pasted objects (F-10). Same object/background pairs; only Mixed images; used only as a check (D-018).
- Models: E007, E008, E010, E011 and E012, with 3 seeds each. E007's weights were not kept, so it is retrained with the same code and seeds (Iteration 5 showed this gives the same model).

**Why:** the BG-Gap measures behaviour. Grad-CAM shows where in the image the decision comes from, which gives a second, independent view. Using the mask turns the pictures into a number we can compare across models.
**Limit:** a 7 × 7 map is coarse (cells of 32 pixels), so it cannot follow the outline of small objects. We therefore compare models with each other and by object size, not against a perfect score.

### D-021 — Choosing settings with validation variants
**Decision:**
- Some interventions have a weight that must be chosen. We choose it **without the test set** (D-004).
- We build the same edited images (Mixed-Same, Mixed-Rand, Only-BG…) from our 2,109 validation images, with the same rules (`--split val`). These are never used for training.
- **Rule, fixed before any run:**
  - try 3 weights with seed 0;
  - keep only the weights with at least 97% accuracy on the normal validation photos;
  - among them, choose the lowest validation BG-Gap;
  - if two are within 1 point, choose the smaller weight.
- Only the chosen weight is trained with 3 seeds and evaluated on the test set.

**Why:** choosing the weight by its test result would make it look better than it is.

**If no weight passes the 97% bar (decided 2026-11-27: option a).** This happened with the penalty (E015: 96.5, 95.3 and 93.7%). The rule did not cover it.
- Options:
  - (a) take the most accurate weight to the test set and report that it misses the bar;
  - (b) try smaller weights until one passes (about 3 more hours on Kaggle; smaller weights move the model back towards E007);
  - (c) stop and report E015 from validation only (one seed, no Grad-CAM).
- Decision: (a). Weight 0.1 is the most accurate, has the lowest BG-Gap and is the smallest, so the choice is clear. The test runs give 3 seeds and Grad-CAM, like the other methods.

### D-022 — Two more ways to use the masks: a second output and a gradient penalty
**Decision:** two new interventions, each compared with E007. Same training photos (real backgrounds, nothing pasted), no augmentation. Masks are used only during training; the saved model is a normal ResNet-50.
- **Second output ("seg"):** a small extra head on the last block of the ResNet (where the classifier also reads):
  - two layers: 3×3 convolution 2048→256, then 1×1 convolution 256→1 (about 4.7 million extra weights; the ResNet has 23.5 million);
  - it predicts, for each of the 7×7 cells, how much of the cell is object; it learns from the training mask, shrunk to 7×7;
  - loss = classification + weight × silhouette error.
- **Gradient penalty ("rrr"):** Ross et al. (2017), "Right for the Right Reasons":
  - loss = classification + weight × (how much the output changes when background pixels change)²;
  - this uses input gradients, not Grad-CAM, so the model is not trained on the same tool we use to measure it (D-020).
- **Weights to try: 0.1, 1 and 10 for both methods,** chosen with D-021.
  - At the start, with weight 1, the extra term is 0.70 (silhouette) or 0.26 (penalty), against 2.37 for classification.
  - Our first plan was to start the extra term at 0.1×, 1× and 10× the classification loss (weights 0.3/3/30 and 1/10/100). Short tests on the laptop, before any real run, showed that the largest weights stop the model from learning the classes. So we moved both methods to 0.1, 1 and 10.
- **Gradient clipping at 10** for both methods. Without it, the penalty made training diverge in a few steps (update size from about 9 to over 90,000), and a large silhouette weight did too. E007 and E012 had no clipping, so this is part of these two methods.

**Why:** E012 uses the masks in the **data**. These use them in the **architecture** and in the **objective**. Comparing the three shows where the mask has to act to remove background reliance, and at what cost.
**Cost:** the penalty needs a second backward pass, so it trains about 3 times slower.
**Change before the final penalty runs (2026-11-25):** on the GPU, the penalty overflowed the 16-bit numbers used for speed, and more than half of the updates were skipped (a code alarm now stops such runs). Full 32-bit training on the whole batch would take about 6 hours per run. So the penalty is now computed in 32 bits on 16 of the 64 images of each batch; the classification loss still uses all 64. On the laptop, the penalty on 16 images has the same size as on all 64 (0.24 vs 0.26), so the weights to try stay 0.1, 1 and 10.

### D-023 — Random backgrounds on part of the training images (extra D)
**Decision (2026-11-27):**
- Same as D-019, but each time a training image is loaded, it gets a random background only with probability *p* (`--background-prob`). Otherwise it is the real photo. The draw is new each time, so every image is seen sometimes with its own background and sometimes with another.
- Two values: **p = 25% (E016) and 50% (E017)**, 3 seeds each. E007 (0%) and E012 (100%) are the two ends.
- Everything else as E012: no augmentation, same backgrounds, same test variants (every 3 epochs), Grad-CAM at the end.
- No search on validation: we do not choose a "best" p, we describe the whole curve. If the report recommends a value, it must say it was seen on the test set.
- A 10% run only if 25% already gives almost all the effect. It would be marked as chosen after seeing results.

**Options:**
- Draw each time (chosen) or a fixed 25% of images that always get a random background. With a draw each time, the only change from E012 is how often. A fixed subset adds a second change: some images are never seen with their real background.
- Which values: 25% and 50% split the gap between 0% and 100% with only 6 runs.

**Why:**
- E012 removes the BG-Gap but costs 1.5 points on photos, mostly on small objects. A middle value may keep most of the protection at a smaller cost.
- It also sets how often the background tells the truth during training. A random background is of the right class about 1 time in 10. So the background matches the class in about 78% of loads at p = 25%, 55% at 50% and 10% at 100%. We see how background reliance depends on that (the idea of Waterbirds, inside RIVAL10).

---

## Facts we checked

| ID | Fact |
|---|---|
| F-01 | The IN-9 download contains only the test set: 4,050 images (450 per class), each in 8 variants. |
| F-02 | IN-9's training data is no longer available: all download links are dead. |
| F-03 | The masks for IN-9's training images were never published. |
| F-04 | In IN-9, the background class can be read from the file name only for Mixed-Next images. |
| F-05 | IN-9's variants use the same 4,050 objects, so results can be compared image by image. |
| F-06 | IN-9 file names are not ImageNet file names. Some names match by chance, but they are different photos. So we cannot know whether pretrained models saw IN-9's test photos. |
| F-07 | Results of "pretrained ResNet-50" depend on the exact weights used, so we always record them. |
| F-08 | IN-9 groups 370 ImageNet classes into its 9 classes, very unevenly (dog: 116, fish: 16). |
| F-09 | In IN-9, objects in some classes are much smaller than in others (insects cover about 21% of the image, dogs about 50%). |
| F-10 | In IN-9's edited images, the mask edges keep a little of the original background, and repeated background tiles are visible. |
| F-11 | Kaggle's copy of ImageNet includes object boxes for training images. |
| F-12 | ImageNet has enough images with object boxes for every IN-9 class. |
| F-13 | In IN-9, only images with enough free background (a strip of at least about 5% of the image) were used as backgrounds. |

**Note for the report:** the BG-Gap probably underestimates how much models rely on the background, because mask edges keep a little of the original background (F-10). Measured on RIVAL10 (Iteration 8): with masks shrunk by 4 pixels, the baseline E007 goes from 4.2 to 5.5.

---

## Earlier decisions no longer used

- **D-003 — Rebuild IN-9's training set ourselves** (replaced by D-014). We tried to collect the same kind of ImageNet images and create masks. It failed because we could not match IN-9's test images to the original ImageNet files (F-06).
- **D-012 — Rules for choosing those images** (replaced by D-014). The selection script (`src/data/build_in9.py`) worked, but it is no longer needed.
