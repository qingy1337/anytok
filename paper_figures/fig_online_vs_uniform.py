"""Figure: Online-RL against Uniform sampling at equal updates, on 640 Unigram tokenizers.

Data: the public score bundle cminst/anytok-eval-results (eval_bundle.py). Both models
have 40,000 updates: Uniform is the pool run continued to 40,000; AutoZeTT is Uniform's
first 20,000 updates plus 20,000 of online tokenizer generation with a learned policy.

Panels
  (a) one dot per tokenizer, colored by origin: transferred BPB under each model; below the
      line Online-RL is lower
  (b) Online-RL minus Uniform BPB by tokenizer origin: the dot is the mean, the line is the
      10th--90th percentile, and the last column is the share improved

For the caption (kept out of the plot on purpose): equal updates is not equal text;
AutoZeTT is lower on 332 of the 640; 0.039 of the 0.053 is transfer gap and 0.014 is its
lower own-tokenizer BPB; the 200 tokenizers from the policy carry 97% of the mean change;
9 of the 100 "proposed in training" were never trained on by the final model.
The version with these details drawn is drafts/detailed/fig_online_vs_uniform.py.
"""
import numpy as np
from matplotlib.lines import Line2D

import eval_bundle as E
import style as S
from style import plt

ORIGINS = [('original-pool', 'Pool'), ('fresh-uniform-generator', 'New, initial generator'),
           ('seen-online-training', 'Proposed in training'), ('fresh-final-policy', 'New, final policy')]
ORIGIN_COLORS = {
    'original-pool': '#9AA1A6',
    'fresh-uniform-generator': '#2F8FD0',
    'seen-online-training': '#E78042',
    'fresh-final-policy': '#237A57',
}
MINUS = '−'


def signed(value):
    return f'{"+" if value > 0 else MINUS}{abs(value):.3f}'


def load():
    d = E.main_panel('unigram')
    change = d['bpb']['online'] - d['bpb']['uniform40']
    assert abs(change.mean() - -0.0533) < 5e-5 and int((change < 0).sum()) == 332      # the bundle's report page
    expected = {'original-pool': (340, 0.0069), 'fresh-uniform-generator': (100, -0.0330),
                'seen-online-training': (100, -0.1575), 'fresh-final-policy': (100, -0.1738)}
    rows = [('all', 'All 640', np.ones(len(change), dtype=bool))]
    for key, label in ORIGINS:
        mask = d['group'] == key
        count, value = expected[key]
        assert int(mask.sum()) == count and abs(change[mask].mean() - value) < 5e-5, key
        rows.append((key, f'{label} ({count})', mask))
    summary = []
    for key, label, mask in rows:
        values = change[mask]
        summary.append(dict(key=key, label=label, count=len(values), mean=float(values.mean()),
                            p10=float(np.quantile(values, 0.10)), p90=float(np.quantile(values, 0.90)),
                            improved=float((values < 0).mean())))
    return d, summary


def main():
    S.apply_plain()
    d, summary = load()
    fig, (left, right) = plt.subplots(1, 2, figsize=(S.FULL, S.t(2.5, 2.55)),
                                     gridspec_kw=dict(width_ratios=S.t([1.0, 1.2], [1.02, 1.28])))

    x, y = d['bpb']['uniform40'], d['bpb']['online']
    low, high = 1.02, 1.31
    assert x.min() > low and y.min() > low and x.max() < high and y.max() < high
    # The lower triangle has a direct meaning here: Online-RL assigns lower BPB.
    left.fill_between([low, high], [low, high], [low, low], color='#F3F7F4', linewidth=0, zorder=0)
    left.plot([low, high], [low, high], color=S.REF, lw=0.9, ls=(0, (4, 2)), zorder=1)
    legend_handles = []
    for key, label in ORIGINS:
        mask = d['group'] == key
        color = ORIGIN_COLORS[key]
        left.scatter(x[mask], y[mask], s=8, color=color, alpha=0.66, linewidth=0, zorder=2)
        legend_handles.append(Line2D([], [], ls='none', marker='o', ms=4.5, color=color,
                                     label=f'{label} ({int(mask.sum())})'))
    left.set_xlim(low, high)
    left.set_ylim(low, high)
    if S.THEME == 'repo':                # equal scales: distance from the diagonal means the same on both axes
        left.set_box_aspect(1)
    left.set_xticks([1.05, 1.10, 1.15, 1.20, 1.25, 1.30])
    left.set_yticks([1.05, 1.10, 1.15, 1.20, 1.25, 1.30])
    left.set_xlabel(S.t('BPB with Uniform', 'Uniform (40k steps) raw BPB'))
    left.set_ylabel(S.t('BPB with AutoZeTT', 'Online-RL raw BPB'))
    if S.THEME == 'repo':               # the repository's style: name the reference line and say which side is better
        left.text(1.24, 1.25, 'y = x', rotation=45, rotation_mode='anchor', transform_rotates_text=True, ha='center',
                  va='bottom', fontsize=7.5, color=S.INK2)
        left.text(1.30, 1.135, 'below the line:\nOnline-RL is better', ha='right', va='center', fontsize=7.5,
                  color=S.METHODS['online']['color'], fontweight='medium')
    left.legend(handles=legend_handles, loc='upper left', bbox_to_anchor=(0.015, 0.985), fontsize=7.3,
                labelspacing=0.25, handletextpad=0.35, borderaxespad=0)
    S.heading(left, 'a', S.t('Each tokenizer', 'Raw BPB for each tokenizer'))

    places = np.arange(len(summary))[::-1]
    right.axvline(0, color=S.INK, lw=0.8, zorder=1)
    printed = []
    for place, row in zip(places, summary):
        value = row['mean']
        color = S.INK if row['key'] == 'all' else ORIGIN_COLORS[row['key']]
        right.hlines(place, row['p10'], row['p90'], color=color, lw=2.2, alpha=0.58, zorder=2)
        right.scatter(value, place, s=32 if row['key'] == 'all' else 27, marker='D' if row['key'] == 'all' else 'o',
                      color=color, edgecolor='white', linewidth=0.55, zorder=3)
        printed.append(signed(value))
        right.text(value - 0.006, place, signed(value), ha='right', va='center', fontsize=S.t(7.5, 8),
                   fontweight=S.t('normal', 'semibold'), color=color)
        right.text(0.064, place, f"{row['improved']:.0%}", ha='right', va='center', fontsize=8,
                   fontweight='semibold' if row['improved'] >= 0.98 else 'medium', color=color)
    assert printed == ['−0.053', '+0.007', '−0.033', '−0.157', '−0.174'], printed
    right.set_yticks(places, [row['label'] for row in summary])
    right.tick_params(axis='y', length=0)
    right.set_ylim(-0.35, 4.75)
    right.set_xlim(-0.225, 0.07)
    right.set_xticks([-0.2, -0.1, 0.0], [f'{MINUS}0.2', f'{MINUS}0.1', '0'])
    right.xaxis.grid(True)
    right.text(0.01, 0.985, '10th–90th pct. · dot = mean', transform=right.transAxes,
               ha='left', va='top', fontsize=7.2, color=S.INK2)
    right.text(0.98, 0.985, 'Improved', transform=right.transAxes, ha='right', va='top', fontsize=7.2,
               color=S.INK2, fontweight='medium')
    right.set_xlabel(S.t('BPB relative to Uniform', 'Online-RL minus Uniform (40k) raw BPB\nnegative is better'))
    S.heading(right, 'b', S.t('Difference, by origin of the tokenizer', 'Change by tokenizer origin'))
    S.table('fig_online_vs_uniform',
            ['group', 'count', 'mean_online_rl_minus_uniform_bpb', 'p10', 'p90', 'share_improved'],
            [(row['label'], row['count'], f"{row['mean']:.4f}", f"{row['p10']:.4f}", f"{row['p90']:.4f}",
              f"{row['improved']:.4f}") for row in summary])
    S.table('fig_online_vs_uniform_points', ['tokenizer', 'origin', 'uniform_40k_raw_bpb', 'online_rl_raw_bpb'],
            [(i, g, f'{a:.5f}', f'{b:.5f}') for i, g, a, b in zip(d['id'], d['group'], x, y)])
    print(S.save(fig, 'fig_online_vs_uniform'))


if __name__ == '__main__':
    main()
