"""Show how often the two REINFORCE selectors repeat their most-picked tokenizer.

Data
  Raw-BPB RL: the run's per-update log (the cleaned table built from events.jsonl; its pick
    counts are checked against the committed policy.json).
  Regret RL: its per-update log for updates 1 to 20,000
    (reports/regret-rl-20k-continuation/data/updates.csv.gz).

Each point is the share of the last 500 picks taken by the most-picked tokenizer
in that window. The Uniform reference averages 2,000 simulated windows.
"""
import csv
import gzip
import json

import numpy as np

import style as S
from style import plt

RAW_EVENTS = S.ROOT / 'modal_results/archive/2026-11-scratch/7b43dee0-log-analysis/source/raw-bpb-rl-20k/events.jsonl'
RAW_EVENTS_SHA256 = '3c5e607f2b4a4635ae327ced77b918602ae92939fdb039281a228354faa9f169'
RAW_POLICY = S.ROOT / 'reports/rawbpb-pool-ranking-20000/policy.json'
GAP_LOG = S.ROOT / 'reports/regret-rl-20k-continuation/data/updates.csv.gz'
WINDOW = 500


def favourite_share(picks, window=WINDOW):
    """For each update t >= window: the most-picked tokenizer of the last `window` picks and its share."""
    counts = np.zeros(1000, dtype=int)
    steps, share, favourite = [], [], []
    for t, pick in enumerate(picks, 1):
        counts[pick] += 1
        if t > window:
            counts[picks[t - window - 1]] -= 1
        if t >= window:
            top = int(counts.argmax())
            steps.append(t)
            share.append(counts[top] / window)
            favourite.append(top)
    return np.array(steps), np.array(share), np.array(favourite)


def load():
    # The public events file contains a restarted 1,000-step segment.  The run's
    # final history is the last record for each step; this choice reproduces the
    # committed final policy counts exactly.  Reading the source directly removes
    # the old dependency on an unpublished local NPZ conversion.
    import hashlib

    blob = RAW_EVENTS.read_bytes()
    assert hashlib.sha256(blob).hexdigest() == RAW_EVENTS_SHA256
    by_step = {}
    for line in blob.splitlines():
        event = json.loads(line)
        if event.get('stage') == 'train' and 1 <= int(event.get('step', 0)) <= 20000:
            by_step[int(event['step'])] = int(event['tokenizer_pool_index'])
    assert sorted(by_step) == list(range(1, 20001))
    raw = np.array([by_step[step] for step in range(1, 20001)])
    assert (np.bincount(raw, minlength=1000) == np.array(json.loads(RAW_POLICY.read_text())['counts'])).all()
    with gzip.open(GAP_LOG, 'rt', newline='') as stream:
        rows = list(csv.DictReader(stream))
    assert [int(row['step']) for row in rows] == list(range(1, 20001))
    gap = np.array([int(row['tokenizer_pool_index']) for row in rows])
    curves = {'raw_bpb': favourite_share(raw), 'gap': favourite_share(gap)}
    # the windows the draft's bar chart reports: (tokenizer, picks out of the last 500)
    for (key, at), (tokenizer, picks) in {('raw_bpb', 8000): (103, 252), ('raw_bpb', 14000): (170, 481),
                                          ('raw_bpb', 20000): (824, 396), ('gap', 6500): (771, 478),
                                          ('gap', 8500): (771, 499), ('gap', 18000): (443, 499)}.items():
        steps, share, favourite = curves[key]
        i = at - WINDOW
        assert steps[i] == at and favourite[i] == tokenizer and round(share[i] * WINDOW) == picks, (key, at)
    return curves


def main():
    S.apply_plain()
    curves = load()
    fig, ax = plt.subplots(figsize=(S.COL, 2.5))
    # Leave a narrow row above the axes for the legend.
    fig.get_layout_engine().set(w_pad=0.12, h_pad=0.04, rect=(0, 0.025, 1, 0.805))

    rng = np.random.default_rng(20261208)                      # what uniform picking gives: about 0.8%
    expected = np.mean([np.bincount(row, minlength=1000).max() for row in rng.integers(0, 1000, size=(2000, WINDOW))]) / WINDOW
    uniform = S.METHODS['uniform']
    ax.axhline(100 * expected, color=uniform['color'], ls='--', lw=1.1, label=S.NAME['uniform'])
    for key in ('raw_bpb', 'gap'):
        steps, share, _ = curves[key]
        ax.plot(steps, 100 * share, color=S.METHODS[key]['color'], lw=1.2, label=S.NAME[key])
    ax.set_xlim(0, 20000)
    ax.set_ylim(-3, 103)
    ax.set_yticks([0, 25, 50, 75, 100], ['0%', '25%', '50%', '75%', '100%'])
    S.k_ticks(ax, [0, 5000, 10000, 15000, 20000])
    ax.yaxis.grid(True)
    ax.tick_params(labelsize=7, length=2)
    ax.set_xlabel('Training step', fontsize=7.5, labelpad=5)
    ax.set_ylabel('Most-picked share (last 500)', fontsize=7.5, labelpad=6)
    fig.legend(loc='outside upper center', bbox_to_anchor=(0.5, 0.96), ncol=3, fontsize=6.8, columnspacing=1.5,
               handlelength=1.5, handletextpad=0.45, borderaxespad=0.7)
    S.table('fig_selector_collapse', ['step', 'method', 'top_share_of_last_500_picks'],
            [(int(step), S.NAME[key], f'{share:.3f}') for key in ('raw_bpb', 'gap') for step, share in zip(*curves[key][:2])]
            + [('all', 'Uniform (expected, 2,000 simulated windows)', f'{expected:.5f}')])
    print(S.save(fig, 'fig_selector_collapse'))


if __name__ == '__main__':
    main()
