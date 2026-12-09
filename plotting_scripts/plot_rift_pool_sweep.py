"""Plot and export the verified held-out sweep on the original 1,000-tokenizer pool."""

import argparse
import csv
from dataclasses import dataclass
import gzip
from hashlib import file_digest, sha256 as hash_bytes
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
from matplotlib import font_manager
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.lines import Line2D
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
NAMES = {'uniform': 'Uniform', 'regret': 'Regret RL', 'predictor': 'Hardness predictor', 'raw-bpb': 'Raw-BPB RL'}
COLORS = {'uniform': '#2F8FD0', 'regret': '#8657BC', 'predictor': '#36967B', 'raw-bpb': '#E78042'}
ALGORITHMS = {'bpe': 'BPE', 'wordpiece': 'WordPiece', 'unigram': 'Unigram'}
PRETOKENIZERS = {'regex': 'regex', 'line256': 'line256', 'no-regex': 'no regex'}
INK, MUTED = '#263038', '#555B65'
RIFT, EAGLE = 'Rift · L40S', 'Eagle2 · RTX PRO 6000'
PLOT_STYLE = {'font.family': 'Manrope', 'font.size': 9, 'text.color': INK,
              'axes.labelcolor': INK, 'axes.edgecolor': '#B5BCC2',
              'xtick.color': MUTED, 'ytick.color': MUTED, 'axes.spines.top': False,
              'axes.spines.right': False, 'pdf.fonttype': 42, 'figure.facecolor': 'white',
              'savefig.facecolor': 'white'}


@dataclass
class Checkpoint:
    rows: list
    gap: np.ndarray
    absolute: np.ndarray
    canonical: float
    eagle2_canonical: float | None
    eagle2_start: int
    scoring_platform: str | None = None


def read(path):
    return json.loads(path.read_text())


def sha256(path):
    with path.open('rb') as stream:
        return file_digest(stream, 'sha256').hexdigest()


def load(source, imported=None, regret_continuation=None):
    plan = read(source / 'plan.json')
    complete = read(source / 'complete.json')
    audit = read(source / 'panel-audit.json')
    if (complete['completed'], complete['checkpoints'], audit['documents'],
            audit['scored_tokens'], audit['scored_bytes']) != (107000, 107, 156, 4992, 14429):
        raise ValueError('Expected the completed frozen 4,992-token sweep')
    receipts = {r['checkpoint']: r for r in complete['receipts']}
    if set(receipts) != set(plan['checkpoints']) or complete['panel'] != audit:
        raise ValueError('Checkpoint coverage disagrees with the sweep receipt')
    series = {name: {} for name in NAMES if name != 'raw-bpb'}
    tokenizer_config = None
    for label, receipt in receipts.items():
        checkpoint, settings = load_checkpoint(source, label, receipt, audit['plan_sha256'])
        if tokenizer_config is not None and tokenizer_config != settings:
            raise ValueError(f'Tokenizer settings changed in {label}')
        tokenizer_config = settings
        method, step = label.rsplit('-', 1)
        series[method][int(step)] = checkpoint
    if sorted(len(s) for s in series.values()) != [18, 40, 49]:
        raise ValueError('Unexpected training trajectory coverage')
    if imported is not None and (imported / 'complete.json').is_file():
        series['raw-bpb'] = load_extension(imported, plan, audit, tokenizer_config, 'raw-bpb',
                                           [*range(0, 20001, 500), 16409], 'Tillicum · H200')
    if regret_continuation is not None and (regret_continuation / 'complete.json').is_file():
        extra = load_extension(regret_continuation, plan, audit, tokenizer_config, 'regret',
                               range(9000, 20001, 500), 'Modal · H200')
        if series['regret'].keys() & extra.keys():
            raise ValueError('Regret RL continuation overlaps original scores')
        series['regret'].update(extra)
    return series, tokenizer_config


def load_extension(source, original, audit, tokenizer_config, method, steps, platform):
    proof = read(source / 'complete.json')
    plan = read(source / 'plan.json')
    plan_sha = hash_bytes(json.dumps(plan, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    if (plan_sha != proof['plan_sha256'] or proof['scoring_platform'] != platform
            or (proof['reference_plan_sha256'], proof['panel_sha256'],
         proof['continuation_sha256'], proof['pool_index_sha256']) !=
            (audit['plan_sha256'], audit['panel_sha256'], original['checks']['continuation_sha256'],
             original['pool_index_sha256'])
            or proof.get('native_prefixes_sha256', audit['native_prefixes_sha256']) != audit['native_prefixes_sha256']
            or {k: v for k, v in plan.items() if k not in ('checkpoints', 'checkpoint_hashes')}
            != {k: v for k, v in original.items() if k not in ('checkpoints', 'checkpoint_hashes')}):
        raise ValueError(f'{method} import uses a different scoring panel or protocol')
    expected = {f'{method}-{step:06d}' for step in steps}
    count = len(expected)
    if ({r['checkpoint'] for r in proof['receipts']} != expected or set(plan['checkpoints']) != expected
            or (proof['completed'], proof['checkpoints'], len(proof['receipts'])) != (count * 1000, count, count)):
        raise ValueError(f'Unexpected {method} checkpoint coverage')
    checkpoints = {}
    for receipt in proof['receipts']:
        label = receipt['checkpoint']
        checkpoint, settings = load_checkpoint(source, label, receipt, proof['plan_sha256'], proof['scoring_platform'])
        if tokenizer_config != settings:
            raise ValueError(f'Tokenizer settings changed in {label}')
        checkpoints[int(label.rsplit('-', 1)[1])] = checkpoint
    return checkpoints


def load_checkpoint(source, label, receipt, plan_sha, platform=None):
    folder = source / 'scores' / label
    for name, field in [('ranking.csv', 'ranking_sha256'), ('canonical.json', 'canonical_sha256'),
                        ('complete.json', 'completion_sha256')]:
        if sha256(folder / name) != receipt[field]:
            raise ValueError(f'Checksum mismatch for {label}/{name}')
    done = read(folder / 'complete.json')
    if (done['checkpoint'], done['plan_sha256'], done['completed'], done['documents'],
            done['scored_tokens'], done['scored_bytes']) != (label, plan_sha, 1000, 156, 4992, 14429):
        raise ValueError(f'Unexpected checkpoint result {label}')
    with (folder / 'ranking.csv').open(newline='') as stream:
        rows = sorted(csv.DictReader(stream), key=lambda r: int(r['tokenizer']))
    if [int(r['tokenizer']) for r in rows] != list(range(1000)) or any(r['checkpoint'] != label for r in rows):
        raise ValueError(f'Tokenizer coverage changed in {label}')
    settings = [dict(algorithm=r['algorithm'], pretokenizer=r['pretokenizer'], vocab=int(r['vocab'])) for r in rows]
    base = read(folder / 'canonical.json')
    losses = np.asarray(base['nats'])
    if ((base['checkpoint'], base['plan_sha256']) != (label, plan_sha)
            or losses.shape != (156,) or not np.isfinite(losses).all()):
        raise ValueError(f'Wrong canonical passage scores for {label}')
    canonical = float(base['bpb'])
    eagle_path = folder / 'canonical-eagle2.json'
    eagle_canonical = float(read(eagle_path)['bpb']) if eagle_path.is_file() else None
    eagle_start = done['rift_pairs'] if eagle_canonical is not None else (
        0 if (folder / 'eagle2-provenance.json').is_file() else 1000)
    for index, row in enumerate(rows):
        expected_platform = platform or (RIFT if index < eagle_start else EAGLE)
        row.setdefault('scoring_platform', expected_platform)
        row.setdefault('canonical_file', 'canonical.json')
        alt = eagle_canonical is not None and index >= eagle_start
        expected_file = 'canonical-eagle2.json' if alt else 'canonical.json'
        expected_bpb = eagle_canonical if alt else canonical
        if (row['scoring_platform'], row['canonical_file'], float(row['canonical_bpb'])) != (
                expected_platform, expected_file, expected_bpb):
            raise ValueError(f'Mismatched baseline for {label}/{index:04d}')
    gap, absolute, controls = (np.array([float(r[k]) for r in rows])
                               for k in ('gap_bpb', 'transferred_bpb', 'canonical_bpb'))
    if not np.isfinite(gap).all() or not np.allclose(absolute - controls, gap, rtol=0, atol=1e-12):
        raise ValueError(f'Gap does not match the paired baseline in {label}')
    ranked = sorted(rows, key=lambda r: (-float(r['gap_bpb']), int(r['tokenizer'])))
    if [int(r['rank']) for r in ranked] != list(range(1, 1001)):
        raise ValueError(f'Invalid tokenizer ranks for {label}')
    return Checkpoint(rows, gap, absolute, canonical, eagle_canonical, eagle_start, platform), settings


def style():
    font_manager.fontManager.addfont(ROOT / 'monitoring/web/Manrope.ttf')
    plt.rcParams.update(PLOT_STYLE)


def line(ax, x, y, method, **kwargs):
    ax.plot(np.asarray(x) / 1000, y, color=COLORS[method], lw=1.65, **kwargs)


def decorate(ax, title, y, x='Training step (thousands)'):
    ax.set_title(title, loc='left', fontsize=11, fontweight='bold', pad=9)
    ax.set(xlabel=x, ylabel=y)
    ax.grid(axis='y', color='#DAE0E3', alpha=.65, linewidth=.65)
    ax.set_axisbelow(True)
    ax.tick_params(length=3, labelsize=8)


def method_legend(fig, methods=NAMES):
    handles = [Line2D([], [], color=COLORS[m], lw=2, label=NAMES[m]) for m in methods]
    fig.legend(handles=handles, loc='outside upper center', ncol=3, frameon=False, fontsize=9)


def save(fig, output, name):
    for ext in ('png', 'pdf'):
        target = output / f'rift_pool_{name}.{ext}'
        temp = output / f'.rift_pool_{name}.{ext}'
        fig.savefig(temp, dpi=160)
        temp.replace(target)
    plt.close(fig)


def overview(series, output):
    fig, axes = plt.subplots(2, 2, figsize=(9.6, 5.8), layout='constrained')
    method_legend(fig, series)
    measures = [('A   Canonical input', None), ('B   Median tokenizer', .5),
                ('C   Hardest 10% cutoff', .9), ('D   Hardest 1% cutoff', .99)]
    for ax, (title, q) in zip(axes.flat, measures):
        for method, checkpoints in series.items():
            steps = sorted(checkpoints)
            values = [checkpoints[s] for s in steps]
            line(ax, steps, [c.canonical if q is None else np.quantile(c.gap, q) for c in values],
                 method, marker='o', ms=2.2)
            if q is None:
                mixed = [(s / 1000, c.eagle2_canonical) for s, c in zip(steps, values)
                         if c.eagle2_canonical is not None]
                if mixed:
                    ax.scatter(*zip(*mixed), marker='x', s=15, color=COLORS[method], alpha=.7, zorder=5)
        decorate(ax, title, 'Canonical BPB' if q is None else 'Transfer gap (BPB)')
        ax.set_xlim(0, 20.5)
        if q is None:
            ax.text(.98, .94, '×  Second GPU baseline', va='top', ha='right',
                    transform=ax.transAxes, fontsize=8, color=MUTED)
    save(fig, output, 'overview')


def paired(series, method):
    uniform, other = series['uniform'], series[method]
    return [(step, uniform[step], other[step]) for step in sorted(uniform.keys() & other.keys())]


def advantages(series, output):
    fig, axes = plt.subplots(2, 2, figsize=(9.6, 6.2), layout='constrained')
    methods = [m for m in series if m != 'uniform']
    method_legend(fig, methods)
    best, share, hard, scatter = axes.flat
    for method in methods:
        pairs = paired(series, method)
        steps = [s for s, _, _ in pairs]
        gains = np.stack([a.gap - b.gap for _, a, b in pairs])
        line(best, steps, np.sort(gains, axis=1)[:, -10], method)
        line(best, steps, gains.max(axis=1), method, linestyle='--', alpha=.65)
        line(share, steps, (gains > 0).mean(axis=1) * 100, method)
        hardest = np.stack([gain[np.argsort(-a.gap, kind='stable')[:100]]
                            for gain, (_, a, _) in zip(gains, pairs)])
        line(hard, steps, np.median(hardest, axis=1), method)
        low, high = np.quantile(hardest, [.1, .9], axis=1)
        hard.fill_between(np.array(steps) / 1000, low, high, color=COLORS[method], alpha=.13, linewidth=0)
    for ax in (best, hard):
        ax.axhline(0, color=MUTED, linewidth=.7)
    best.text(.03, .96, 'Solid  10th-largest gain\nDashed  largest gain', transform=best.transAxes,
              va='top', fontsize=8, color=MUTED, bbox={'facecolor': 'white', 'edgecolor': 'none', 'alpha': .85})
    share.axhline(50, color=MUTED, linewidth=.7, linestyle=':')
    share.set_ylim(0, 100)
    decorate(best, 'A   How big are the strongest gains?', 'Gain over Uniform (BPB)')
    decorate(share, 'B   How widespread are gains?', 'Tokenizers with smaller gap (%)')
    decorate(hard, 'C   Uniform’s hardest 100 at each step', 'Gain over Uniform (BPB)')
    hard.text(.03, .96, 'Median and middle 80%', transform=hard.transAxes, va='top', fontsize=8, color=MUTED)
    _, u, p = paired(series, 'predictor')[-1]
    diff = u.gap - p.gap
    is_hard = np.zeros(1000, dtype=bool)
    is_hard[np.argsort(-u.gap, kind='stable')[:100]] = True
    scatter.scatter(u.gap[~is_hard], diff[~is_hard], s=8, c='#8797A1', alpha=.35, linewidths=0, rasterized=True)
    scatter.scatter(u.gap[is_hard], diff[is_hard], s=14, c=COLORS['predictor'], alpha=.8,
                    linewidths=0, label='Hardest 100 under Uniform')
    scatter.axhline(0, color=MUTED, linewidth=.7)
    scatter.axvline(u.gap[is_hard].min(), color=MUTED, linewidth=.7, linestyle=':')
    scatter.legend(loc='upper left', frameon=False, fontsize=8)
    decorate(scatter, 'D   Predictor at 20k · one dot per tokenizer', 'Gain over Uniform (BPB)', 'Uniform gap (BPB)')
    save(fig, output, 'advantages')


def settings_plot(series, settings, output):
    groups = [(a, p) for a in ALGORITHMS for p in PRETOKENIZERS]
    masks = [np.array([(r['algorithm'], r['pretokenizer']) == group for r in settings]) for group in groups]
    specs = [(s, [m for m in NAMES if s in series.get(m, {})]) for s in (8000, 20000)]
    matrices = [np.array([[np.quantile(series[m][step].gap[mask], .9) for m in names] for mask in masks])
                for step, names in specs]
    low = min(m.min() for m in matrices)
    high = max(m.max() for m in matrices)
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.65), layout='constrained', sharey=True,
                             gridspec_kw={'width_ratios': [len(methods) for _, methods in specs]})
    labels = [f'{ALGORITHMS[a]} / {PRETOKENIZERS[p]}  ·  {mask.sum()}' for (a, p), mask in zip(groups, masks)]
    for ax, values, (step, methods) in zip(axes, matrices, specs):
        image = ax.imshow(values, cmap='YlGnBu', aspect='auto', vmin=low, vmax=high)
        ax.set_xticks(range(len(methods)), ['Predictor' if m == 'predictor' else NAMES[m] for m in methods])
        ax.set_yticks(range(len(groups)), labels)
        ax.set_title(f'{step // 1000}k checkpoint', loc='left', fontweight='bold', pad=10)
        for y, row in enumerate(values):
            for x, value in enumerate(row):
                ax.text(x, y, f'{value:+.3f}', color='white' if value > low + .62 * (high - low) else INK,
                        ha='center', va='center', fontsize=9)
        ax.tick_params(length=0)
        for spine in ax.spines.values():
            spine.set_visible(False)
    fig.colorbar(image, ax=axes, shrink=.88, pad=.035, label='90th percentile transfer gap (BPB)')
    save(fig, output, 'settings')


def gains_heatmap(series, output):
    pairs = paired(series, 'predictor')
    _, u, p = pairs[-1]
    gain = u.gap - p.gap
    largest = np.argsort(-gain, kind='stable')[:20]
    grid = np.stack([(a.gap - b.gap)[largest] for _, a, b in pairs], axis=1)
    cmap = LinearSegmentedColormap.from_list('transfer-gain', ['#B76250', '#F6F7F3', '#217653'])
    bound = max(abs(grid.min()), abs(grid.max()))
    fig, ax = plt.subplots(figsize=(9.6, 5.7), layout='constrained')
    image = ax.imshow(grid, aspect='auto', cmap=cmap, interpolation='nearest',
                      norm=TwoSlopeNorm(vcenter=0, vmin=-bound, vmax=bound))
    ax.set_yticks(range(len(largest)), [f'#{i:04d}  ·  {gain[i]:+.3f}' for i in largest], fontsize=8)
    columns = [i for i, (step, _, _) in enumerate(pairs) if step in {500, 4000, 8000, 12000, 16000, 20000}]
    ax.set_xticks(columns, [f'{pairs[i][0] / 1000:g}k' for i in columns])
    ax.set(xlabel='Matched training step', ylabel='Tokenizer ID and gain at 20k')
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    fig.colorbar(image, ax=ax, shrink=.82, pad=.025, label='Predictor gain over Uniform (BPB)')
    save(fig, output, 'gain_history')


def export(series, settings, output):
    payload = {'settings': settings, 'checkpoints': sum(map(len, series.values())), 'methods': {
        method: [{'step': step, 'gap': cp.gap.round(8).tolist(), 'absolute': cp.absolute.round(8).tolist(),
                  'eagle2_start': cp.eagle2_start, 'scoring_platform': cp.scoring_platform}
                 for step, cp in sorted(checkpoints.items())]
        for method, checkpoints in series.items()}}
    temp = output / '.rift_pool_explorer.json'
    temp.write_text(json.dumps(payload, separators=(',', ':'), allow_nan=False))
    temp.replace(output / 'rift_pool_explorer.json')
    with gzip.open(output / '.rift_pool_scores.csv.gz', 'wt', newline='') as stream:
        fields = ['rank', 'checkpoint', 'tokenizer', 'algorithm', 'pretokenizer', 'vocab', 'canonical_bpb',
                  'transferred_bpb', 'gap_bpb', 'scoring_platform', 'canonical_file']
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for checkpoints in series.values():
            for cp in checkpoints.values():
                writer.writerows(cp.rows)
    (output / '.rift_pool_scores.csv.gz').replace(output / 'rift_pool_scores.csv.gz')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, default=ROOT / 'modal_results/rift_pool_sweep/plot-input')
    parser.add_argument('--raw-bpb-import', type=Path, default=ROOT / 'modal_results/rift_pool_sweep/raw-bpb-import')
    parser.add_argument('--regret-continuation', type=Path, default=ROOT / 'modal_results/rift_pool_sweep/regret-continuation')
    parser.add_argument('--output', type=Path, default=ROOT / 'plots')
    args = parser.parse_args()
    series, settings = load(args.input, args.raw_bpb_import, args.regret_continuation)
    args.output.mkdir(parents=True, exist_ok=True)
    style()
    overview(series, args.output)
    advantages(series, args.output)
    settings_plot(series, settings, args.output)
    gains_heatmap(series, args.output)
    export(series, settings, args.output)
    print(f'Exported {sum(len(x) for x in series.values())} checkpoints and {len(settings)} tokenizers per checkpoint.')


if __name__ == '__main__':
    main()
