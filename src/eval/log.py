"""Results bookkeeping.

results/experiments.csv is the single source of truth: one row per evaluated
run. results/per_class.csv holds the per-class breakdown of the same runs.
docs/EXPERIMENTS.md gets a results table regenerated from the CSV between two
markers, so the narrative log and the numbers can never drift apart.
"""
from pathlib import Path

import pandas as pd

from src.data.in9 import VARIANTS

ROOT = Path(__file__).resolve().parents[2]
RESULTS_CSV = ROOT / 'results' / 'experiments.csv'
PER_CLASS_CSV = ROOT / 'results' / 'per_class.csv'
EXPERIMENTS_MD = ROOT / 'docs' / 'EXPERIMENTS.md'
MD_START, MD_END = '<!-- RESULTS:START -->', '<!-- RESULTS:END -->'

META_COLUMNS = [
    'run_id', 'date', 'phase', 'condition', 'description',
    'arch', 'init_weights', 'head', 'train_data', 'train_aug', 'intervention',
    'seed', 'epochs', 'checkpoint', 'git_commit',
]
METRIC_COLUMNS = [f'acc_{v}' for v in VARIANTS] + [
    'bg_gap', 'bg_gap_ci_low', 'bg_gap_ci_high',
    'mn_bg_pred_rate', 'mn_bg_share_of_errors', 'unmapped_pred_rate',
    'mask_energy', 'challenge_acc',  # filled in once GradCAM / challenge eval exist
]
COLUMNS = META_COLUMNS + METRIC_COLUMNS

VARIANT_LABELS = {
    'original': 'Original', 'only_fg': 'Only-FG', 'no_fg': 'No-FG',
    'only_bg_b': 'Only-BG-B', 'only_bg_t': 'Only-BG-T', 'mixed_same': 'M-Same',
    'mixed_rand': 'M-Rand', 'mixed_next': 'M-Next',
}


def _upsert(path, rows):
    """Replace any existing rows with the same run_id, then append."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        old = pd.read_csv(path)
        rows = pd.concat([old[~old['run_id'].isin(rows['run_id'])], rows])
    rows.to_csv(path, index=False)


def record_run(meta, summary, per_class_table):
    unknown = (set(meta) | set(summary)) - set(COLUMNS)
    assert not unknown, f'not in the results schema: {unknown}'
    row = {c: None for c in COLUMNS}
    row.update(meta)
    row.update({k: round(v, 2) for k, v in summary.items()})
    _upsert(RESULTS_CSV, pd.DataFrame([row], columns=COLUMNS))

    pc = per_class_table.round(2)
    pc.insert(0, 'run_id', meta['run_id'])
    _upsert(PER_CLASS_CSV, pc)
    render_markdown()


def _fmt(values, digits=1):
    v = values.dropna()
    if len(v) == 0:
        return '–'
    if len(v) == 1:
        return f'{v.iloc[0]:.{digits}f}'
    return f'{v.mean():.{digits}f} ± {v.std(ddof=1):.{digits}f}'


def render_markdown():
    """Rewrite the results table in docs/EXPERIMENTS.md from the CSV.

    Runs sharing a `condition` (e.g. the same setup with different seeds) are
    aggregated as mean ± std. A single run shows its paired-bootstrap 95% CI
    on the BG-Gap instead.
    """
    df = pd.read_csv(RESULTS_CSV)
    header = (['Condition', 'n'] + [VARIANT_LABELS[v] for v in VARIANTS]
              + ['**BG-Gap**', 'M-Next → BG class<br>(% of errors)'])
    lines = ['| ' + ' | '.join(header) + ' |', '|' + '---|' * len(header)]
    for condition, g in df.groupby('condition', sort=False):
        gap = _fmt(g['bg_gap'])
        if len(g) == 1 and pd.notna(g['bg_gap_ci_low'].iloc[0]):
            gap += f' [{g["bg_gap_ci_low"].iloc[0]:.1f}, {g["bg_gap_ci_high"].iloc[0]:.1f}]'
        cells = ([f'`{condition}`', str(len(g))]
                 + [_fmt(g[f'acc_{v}']) for v in VARIANTS]
                 + [f'**{gap}**', _fmt(g['mn_bg_share_of_errors'])])
        lines.append('| ' + ' | '.join(cells) + ' |')

    runs = ['', '| Run | Date | Condition | Seed | Description |', '|---|---|---|---|---|']
    for _, r in df.iterrows():
        seed = '' if pd.isna(r['seed']) else int(r['seed'])
        runs.append(f'| `{r.run_id}` | {r.date} | `{r.condition}` | {seed} | {r.description} |')

    table = '\n'.join(lines + runs)
    text = EXPERIMENTS_MD.read_text(encoding='utf-8')
    start, end = text.index(MD_START) + len(MD_START), text.index(MD_END)
    EXPERIMENTS_MD.write_text(text[:start] + '\n' + table + '\n' + text[end:], encoding='utf-8')
