"""Background-reliance metrics (defined in docs/EXPERIMENTS.md, "How we measure"), from per-image predictions.

`preds` is a DataFrame with one row per (variant, image) and columns
    variant, fg_id, label, pred  [, bg_label]
where pred == -1 means a 1000-class model predicted an ImageNet class outside
the dataset's classes. Like the official IN-9 evaluation, that counts as wrong.
`bg_label` (class of the image a background came from) is present when the
dataset records it (our RIVAL10 variants); IN-9 only lets us infer it for Mixed-Next.

All numbers are returned in percent.
"""
import numpy as np
import pandas as pd

from src.data.variants import VARIANTS


def _correct(preds):
    return (preds['pred'] == preds['label']).astype(float)


def accuracy_by_variant(preds):
    acc = preds.assign(correct=_correct(preds)).groupby('variant')['correct'].mean()
    return {v: 100 * acc[v] for v in VARIANTS if v in acc}


def bg_gap(preds, n_boot=2000, seed=0):
    """acc(Mixed-Same) - acc(Mixed-Rand), with a paired bootstrap 95% CI.

    Both variants contain the same foregrounds, so we resample foregrounds and
    keep each one's pair of outcomes together. This only captures test-set
    sampling noise; seed-to-seed training noise must be measured separately.
    """
    same = preds[preds.variant == 'mixed_same'].assign(c=_correct).set_index('fg_id')['c']
    rand = preds[preds.variant == 'mixed_rand'].assign(c=_correct).set_index('fg_id')['c']
    paired = pd.concat([same, rand], axis=1, keys=['same', 'rand'], join='inner')
    assert len(paired) == len(same) == len(rand), 'mixed_same/mixed_rand are not paired'
    diff = (paired['same'] - paired['rand']).to_numpy()
    rng = np.random.default_rng(seed)
    boots = diff[rng.integers(0, len(diff), size=(n_boot, len(diff)))].mean(axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return 100 * diff.mean(), 100 * lo, 100 * hi


def _per_fg_gap(preds):
    c = preds.assign(c=_correct)
    same = c[c.variant == 'mixed_same'].set_index('fg_id')['c']
    rand = c[c.variant == 'mixed_rand'].set_index('fg_id')['c']
    return (same - rand).sort_index()


def bg_gap_difference(preds_a, preds_b, n_boot=2000, seed=0):
    """BG-Gap(a) - BG-Gap(b) for two models on the same test set, paired 95% CI.

    Resamples foregrounds jointly for both models, so it accounts for the fact
    that they were tested on identical images. Test-set noise only: with one
    training run per model it says nothing about seed-to-seed variation.
    """
    a, b = _per_fg_gap(preds_a), _per_fg_gap(preds_b)
    assert a.index.equals(b.index), 'runs were not evaluated on the same foregrounds'
    diff = (a - b).to_numpy()
    rng = np.random.default_rng(seed)
    boots = diff[rng.integers(0, len(diff), size=(n_boot, len(diff)))].mean(axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return 100 * diff.mean(), 100 * lo, 100 * hi


def _bg_class(rows, num_classes):
    """Background class of Mixed-Next rows: recorded if available, else (y + 1) mod K."""
    if 'bg_label' in rows and rows['bg_label'].notna().all():
        return rows['bg_label'].astype(int)
    return (rows['label'] + 1) % num_classes


def mixed_next_confusion(preds, num_classes):
    """How often the model follows the background on Mixed-Next.

    The Mixed-Next background always comes from class (y + 1) mod K.
    bg_pred_rate:       % of all images predicted as the background's class.
    bg_share_of_errors: % of the errors that land on the background's class,
                        counting only errors inside the dataset (pred != -1). If
                        errors were spread evenly over the K - 1 wrong classes this
                        would be 100 / (K - 1)% (12.5% for IN-9, 11.1% for RIVAL10).
    """
    mn = preds[preds.variant == 'mixed_next']
    bg_class = _bg_class(mn, num_classes)
    follows_bg = mn['pred'] == bg_class
    errors = (mn['pred'] != mn['label']) & (mn['pred'] != -1)
    return {
        'mn_bg_pred_rate': 100 * follows_bg.mean(),
        'mn_bg_share_of_errors': 100 * follows_bg.sum() / max(errors.sum(), 1),
    }


def per_class(preds, classes):
    """One row per class: accuracy on every variant, BG-Gap, Mixed-Next follow rate."""
    p = preds.assign(correct=_correct(preds))
    table = (p.groupby(['label', 'variant'])['correct'].mean().unstack('variant') * 100)
    table = table[[v for v in VARIANTS if v in table.columns]].add_prefix('acc_')
    if {'acc_mixed_same', 'acc_mixed_rand'} <= set(table.columns):
        table['bg_gap'] = table['acc_mixed_same'] - table['acc_mixed_rand']
    mn = p[p.variant == 'mixed_next']
    if len(mn):
        follows = mn['pred'] == _bg_class(mn, len(classes))
        table['mn_bg_pred_rate'] = follows.groupby(mn['label']).mean() * 100
    table.insert(0, 'class', [classes[i] for i in table.index])
    return table.reset_index(drop=True)


def summarize(preds, classes):
    """Flat dict of headline metrics, one entry per CSV column."""
    out = {f'acc_{v}': a for v, a in accuracy_by_variant(preds).items()}
    variants = set(preds.variant)
    if {'mixed_same', 'mixed_rand'} <= variants:
        gap, lo, hi = bg_gap(preds)
        out.update(bg_gap=gap, bg_gap_ci_low=lo, bg_gap_ci_high=hi)
    if 'mixed_next' in variants:
        out.update(mixed_next_confusion(preds, len(classes)))
    out['unmapped_pred_rate'] = 100 * (preds['pred'] == -1).mean()
    return out
