"""Figure: Online-RL against Uniform sampling at equal updates, on 640 Unigram tokenizers.

Data: the public score bundle cminst/anytok-eval-results (eval_bundle.py). Both models
have 40,000 updates: Uniform is the pool run continued to 40,000; AutoZeTT is Uniform's
first 20,000 updates plus 20,000 of online tokenizer generation with a learned policy.

Panels
  (a) paired raw BPB for each tokenizer, with pool and generated tokenizers marked separately
  (b) mean Online-RL minus Uniform BPB for the full panel and each tokenizer origin

For the caption (kept out of the plot on purpose): equal updates is not equal text;
AutoZeTT is lower on 332 of the 640; 0.039 of the 0.053 is transfer gap and 0.014 is its
lower own-tokenizer BPB; the 200 tokenizers from the policy carry 97% of the mean change;
9 of the 100 "proposed in training" were never trained on by the final model.
The version with these details drawn is drafts/detailed/fig_online_vs_uniform.py.
"""
import numpy as np

import eval_bundle as E
import style as S
from style import plt

ORIGINS = [
    ('original-pool', 'Pool', 'Pool'),
    ('fresh-uniform-generator', 'New, initial generator', 'Initial generator'),
    ('seen-online-training', 'Proposed in training', 'Proposed in training'),
    ('fresh-final-policy', 'New, final policy', 'Final policy'),
]
MINUS = '−'


def signed(value):
    return f'{"+" if value > 0 else MINUS}{abs(value):.3f}'


def load():
    d = E.main_panel('unigram')
    change = d['bpb']['online'] - d['bpb']['uniform40']
    assert abs(change.mean() - -0.0533) < 5e-5 and int((change < 0).sum()) == 332      # the bundle's report page
    expected = {'original-pool': (340, 0.0069), 'fresh-uniform-generator': (100, -0.0330),
                'seen-online-training': (100, -0.1575), 'fresh-final-policy': (100, -0.1738)}
    rows = [('All 640', np.ones(len(change), dtype=bool))]
    for key, plain_label, repo_label in ORIGINS:
        mask = d['group'] == key
        count, value = expected[key]
        assert int(mask.sum()) == count and abs(change[mask].mean() - value) < 5e-5, key
        rows.append((f'{S.t(plain_label, repo_label)} ({count})', mask))
    summary = []
    for label, mask in rows:
        values = change[mask]
        summary.append(dict(label=label, count=len(values), mean=float(values.mean()),
                            p10=float(np.quantile(values, 0.10)), p90=float(np.quantile(values, 0.90)),
                            improved=float((values < 0).mean())))
    return d, summary


def main():
    S.apply_plain()
    d, summary = load()
    fig, (left, right) = plt.subplots(1, 2, figsize=(S.FULL, S.t(2.5, 2.55)),
                                     gridspec_kw=dict(width_ratios=[1.0, 1.15]))
    fig.get_layout_engine().set(wspace=0.08)
    online = S.fill('online')

    x, y = d['bpb']['uniform40'], d['bpb']['online']
    low, high = 1.02, 1.31
    assert x.min() > low and y.min() > low and x.max() < high and y.max() < high
    pool = d['group'] == 'original-pool'
    left.plot([low, high], [low, high], color=S.REF, lw=0.9, ls='--', zorder=1)
    left.scatter(x[pool], y[pool], s=7, color=S.fill('uniform'),
                 alpha=0.60, linewidth=0, label=f'Pool ({pool.sum()})')
    left.scatter(x[~pool], y[~pool], s=7, color=online, alpha=0.60, linewidth=0, zorder=3,
                 label=f'Generated ({(~pool).sum()})')
    left.set_xlim(low, high)
    left.set_ylim(low, high)
    left.set_box_aspect(1)
    left.set_xticks([1.05, 1.10, 1.15, 1.20, 1.25, 1.30])
    left.set_yticks([1.05, 1.10, 1.15, 1.20, 1.25, 1.30])
    left.set_xlabel('Uniform (40k) raw BPB')
    left.set_ylabel(f"{S.NAME['online']} raw BPB")
    left.legend(loc='upper left', markerscale=1.5, fontsize=7.5, handletextpad=0.3)
    S.heading(left, 'a', '640 Unigram tokenizers')

    places = np.arange(len(summary))[::-1]
    values = [row['mean'] for row in summary]
    colors = [online if value < 0 else '#C34F61' for value in values]
    bars = right.barh(places, values, height=0.43, color=colors, linewidth=0, zorder=2)
    right.axvline(0, color=S.REF, lw=0.8, zorder=3)
    printed = [signed(value) for value in values]
    assert printed == ['−0.053', '+0.007', '−0.033', '−0.157', '−0.174'], printed
    right.bar_label(bars, labels=printed, padding=3, fontsize=8, color=S.INK)
    right.set_yticks(places, [row['label'] for row in summary])
    right.tick_params(axis='y', length=0)
    right.set_ylim(-0.55, 4.55)
    right.set_xlim(-0.225, 0.05)
    right.set_xticks([-0.2, -0.1, 0.0], [f'{MINUS}0.2', f'{MINUS}0.1', '0'])
    right.xaxis.grid(True)
    right.set_xlabel(f"{S.NAME['online']} − Uniform (BPB)")
    S.heading(right, 'b', 'Mean change by tokenizer origin')
    S.table('fig_online_vs_uniform',
            ['group', 'count', 'mean_online_rl_minus_uniform_bpb', 'p10', 'p90', 'share_improved'],
            [(row['label'], row['count'], f"{row['mean']:.4f}", f"{row['p10']:.4f}", f"{row['p90']:.4f}",
              f"{row['improved']:.4f}") for row in summary])
    S.table('fig_online_vs_uniform_points', ['tokenizer', 'origin', 'uniform_40k_raw_bpb', 'online_rl_raw_bpb'],
            [(i, g, f'{a:.5f}', f'{b:.5f}') for i, g, a, b in zip(d['id'], d['group'], x, y)])
    print(S.save(fig, 'fig_online_vs_uniform'))


if __name__ == '__main__':
    main()
