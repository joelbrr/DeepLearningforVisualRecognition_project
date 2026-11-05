"""Iteration 5 analysis: E007 and E008 (seed 0) tested at 224, 256, 288 and 320 pixels.

    python -m src.eval.iteration5_analysis

Prints, for each model and test size, accuracy on the main variants and the BG-Gap,
overall and for small / medium / large objects (same size groups as Iteration 4).
"""
import numpy as np
import pandas as pd

from src.data.rival10 import RAW_ROOT, load_mask
from src.eval import log

RUNS = log.ROOT / 'results' / 'runs'
MODELS = {'E007 (no aug)': ('E007-rn50-ft-noaug-s0', 'E009-rn50-ft-noaug-s0-test{}'),
          'E008 (crop+flip)': ('E008-rn50-ft-flipcrop-s0', 'E009-rn50-ft-flipcrop-s0-test{}')}
SIZES = [224, 256, 288, 320]


def load(model, size):
    base, enlarged = MODELS[model]
    run = base if size == 224 else enlarged.format(size)
    return pd.read_csv(RUNS / run / 'predictions.csv.gz').assign(ok=lambda d: d.pred == d.label)


def table(p):
    acc = 100 * p.groupby('variant').ok.mean()
    return {'original': acc.original, 'only_fg': acc.only_fg, 'only_bg_t': acc.only_bg_t,
            'mixed_same': acc.mixed_same, 'mixed_rand': acc.mixed_rand,
            'bg_gap': acc.mixed_same - acc.mixed_rand}


def main():
    first = load(next(iter(MODELS)), 224)
    ids = first.query("variant == 'original'").fg_id.unique()
    area = pd.Series({i: load_mask(RAW_ROOT / 'test' / 'entire_object_masks' / f'{i}.JPEG').mean() for i in ids})
    q = np.quantile(area, [1 / 3, 2 / 3])
    size_group = pd.cut(area, [-1, q[0], q[1], 2], labels=['small', 'medium', 'large'])

    for model in MODELS:
        print(f'\n== {model}')
        rows, by_size = {}, {}
        for size in SIZES:
            p = load(model, size)
            rows[size] = table(p)
            p = p.assign(group=p.fg_id.map(size_group))
            by_size[size] = {g: table(d) for g, d in p.groupby('group', observed=True)}
        print(pd.DataFrame(rows).T.round(1).to_string())
        for g in ['small', 'medium', 'large']:
            t = pd.DataFrame({s: by_size[s][g] for s in SIZES}).T[['only_fg', 'mixed_same', 'mixed_rand', 'bg_gap']]
            print(f'-- {g} objects'); print(t.round(1).to_string())


if __name__ == '__main__':
    main()
