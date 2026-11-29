"""Figure: protection against cost. BG-Gap against accuracy on original test images, one
point per model (mean of 3 seeds, bars = std; small dots = single seeds).

    python -m src.eval.figure_tradeoff

Reads results/experiments.csv (RIVAL10 test variants). Models not run yet are skipped,
so E016/E017 (Iteration 10) appear once they are recorded. The random-background models
(0%, 25%, 50%, 100% of training loads) are joined by a line in order of that share.
No photos in the figure, so it is written to figures/.
"""
import pandas as pd
from matplotlib import pyplot as plt

from src.eval import log

OUT = log.ROOT / 'figures'
GREY, BLUE, ORANGE, AQUA = '#52514e', '#2a78d6', '#eb6834', '#1baf7a'
INK, MUTED, GRID = '#0b0b0b', '#52514e', '#e4e3df'
# condition: (label, colour, share of training loads with a random background or None)
MODELS = {
    'E007-rn50-ft-noaug': ('E007 baseline', GREY, 0),
    'E016-rn50-ft-bgrand25': ('E016 random bg 25%', BLUE, 25),
    'E017-rn50-ft-bgrand50': ('E017 random bg 50%', BLUE, 50),
    'E012-rn50-ft-bgrand': ('E012 random bg 100%', BLUE, 100),
    'E014-rn50-ft-seg': ('E014 second output', ORANGE, None),
    'E015-rn50-ft-rrr': ('E015 gradient penalty', AQUA, None),
}
LABELS = {
    'E007-rn50-ft-noaug': (-0.1, 0.3, 'right', False),
    'E014-rn50-ft-seg': (0.12, -0.3, 'left', False),
    'E012-rn50-ft-bgrand': (0, -0.4, 'center', False),
    'E016-rn50-ft-bgrand25': (-0.25, 1.3, 'right', True),
    'E017-rn50-ft-bgrand50': (-0.25, 0.8, 'right', True),
}
GROUPS = [('No masks', GREY), ('Masks in the data (random backgrounds)', BLUE),
          ('Masks in the architecture', ORANGE), ('Masks in the objective', AQUA)]


def main():
    runs = pd.read_csv(log.ROOT / 'results' / 'experiments.csv')
    runs = runs[(runs.dataset == 'rival10') & (runs.test_erode == 0) & runs.condition.isin(MODELS)]
    stats = runs.groupby('condition')[['acc_original', 'bg_gap']].agg(['mean', 'std'])
    for c in stats.index:
        n = (runs.condition == c).sum()
        print(f'{MODELS[c][0]:24s} n={n}  original {stats.loc[c, ("acc_original", "mean")]:.1f}  '
              f'BG-Gap {stats.loc[c, ("bg_gap", "mean")]:.1f}')

    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    line = [c for c in MODELS if MODELS[c][2] is not None and c in stats.index]
    if len(line) > 2:  # only once a middle share exists; two points would look like data
        ax.plot([stats.loc[c, ('acc_original', 'mean')] for c in line], [stats.loc[c, ('bg_gap', 'mean')] for c in line],
                color=BLUE, lw=1.5, alpha=0.5, zorder=1)
    for c in stats.index:
        label, colour, _ = MODELS[c]
        seeds = runs[runs.condition == c]
        x, y = stats.loc[c, ('acc_original', 'mean')], stats.loc[c, ('bg_gap', 'mean')]
        ax.scatter(seeds.acc_original, seeds.bg_gap, s=10, color=colour, alpha=0.35, lw=0, zorder=2)
        ax.errorbar(x, y, xerr=stats.loc[c, ('acc_original', 'std')], yerr=stats.loc[c, ('bg_gap', 'std')],
                    fmt='none', ecolor=colour, elinewidth=1, capsize=0, zorder=3)
        ax.scatter(x, y, s=60, color=colour, edgecolor='white', linewidth=1.5, zorder=4)
        # label offset (dx, dy) and alignment; E016 and E017 nearly overlap, so they get leader lines
        dx, dy, ha, leader = LABELS.get(c, (0.12, 0, 'left', False))
        ax.annotate(label, (x, y), xytext=(x + dx, y + dy), ha=ha, va='center', fontsize=8.5, color=INK,
                    arrowprops=dict(arrowstyle='-', color=MUTED, lw=0.6, shrinkA=2, shrinkB=5) if leader else None)

    ax.axhline(0, color=MUTED, lw=0.8, zorder=0)
    ax.set_xlabel('Accuracy on original test images (%)', color=INK)
    ax.set_ylabel('BG-Gap (points)\nMixed-Same − Mixed-Rand', color=INK)
    ax.grid(color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for side in ['top', 'right']:
        ax.spines[side].set_visible(False)
    for side in ['left', 'bottom']:
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=8.5)
    ax.set_xlim(96.0, 100.0)
    ax.set_ylim(-0.6, 6.0)
    ax.annotate('better', xy=(99.85, -0.35), xytext=(99.25, 0.55), fontsize=8, color=MUTED, ha='center',
                arrowprops=dict(arrowstyle='->', color=MUTED, lw=0.8))
    handles = [plt.Line2D([], [], marker='o', ls='', color=c, markersize=7, markeredgecolor='white')
               for _, c in GROUPS]
    ax.legend(handles, [g for g, _ in GROUPS], loc='upper center', bbox_to_anchor=(0.45, -0.16), ncol=2, fontsize=8, frameon=False)
    ax.set_title('Protection against cost (RIVAL10 test, mean ± std over 3 seeds)', fontsize=10, color=INK, loc='left')
    fig.tight_layout()
    for ext in ['png', 'pdf']:
        fig.savefig(OUT / f'tradeoff.{ext}', dpi=200, bbox_inches='tight')
    print(f'written to {(OUT / "tradeoff.png").relative_to(log.ROOT)} (+ .pdf)')


if __name__ == '__main__':
    main()
