"""Build the self-contained Online-20k versus Uniform-20k HTML report."""

from __future__ import annotations

import base64
import csv
import hashlib
import html
import json
from pathlib import Path
import shutil
import statistics
import subprocess
import sys
import textwrap
import zlib


ROOT = Path(__file__).resolve().parents[1]
ANALYSIS = ROOT / "modal_results/online20_comparison/analysis"
FINAL_POLICY = ROOT / "modal_results/online20_final_policy/analysis/summary.json"
SCORE_FITTING = ROOT / "modal_results/unigramified_prior_rescue_online20/analysis/summary.json"
PRIOR_ZERO = ROOT / "modal_results/prior_zero_ablation_online20/analysis/summary.json"
FAST_UNIGRAM_FIVE_WAY = ROOT / "modal_results/fast_unigram_five_way/eval-complete.json"
ZETT_EXTENSION = ROOT / "modal_results/zett_online20_eval/analysis/summary.json"
ZETT40_EXTENSION = ROOT / "modal_results/zett40_online20_eval/analysis/summary.json"
OUTPUT = ROOT / "reports/online20-vs-uniform20"
FONT = ROOT / "monitoring/web/Manrope.ttf"
FONT_LICENSE = ROOT / "monitoring/web/Manrope-OFL.txt"

GROUP_ORDER = (
    "broad-source-mix",
    "mixed-source-mix",
    "skewed-source-mix",
    "single-source-mix",
)
MAIN_GROUP_ORDER = GROUP_ORDER
GROUP_NAMES = {
    "broad-source-mix": "Broad mix (<25% largest source)",
    "mixed-source-mix": "Mixed (25–50% largest source)",
    "skewed-source-mix": "Skewed (50–90% largest source)",
    "single-source-mix": "Nearly single-source (≥90%)",
}
PROVENANCE_NAMES = {
    "original-pool": "Original pool",
    "seen-online-training": "Seen during online training",
    "fresh-final-policy": "Fresh from final policy",
    "fresh-uniform-generator": "Fresh from initial generator",
}


def read(path: Path):
    return json.loads(path.read_text())


def json_for_html(value) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")


def signed(value: float, digits: int = 4) -> str:
    return f"{value:+.{digits}f}"


def dataset(columns, rows):
    return {"columns": list(columns), "rows": [list(row) for row in rows]}


def source_mix_group(row: dict) -> tuple[str, float]:
    weights = [float(value) for value in row["training_mix"].values() if float(value) > 0]
    total = sum(weights)
    largest = max(weights) / total
    if largest < 0.25:
        return "broad-source-mix", largest
    if largest < 0.50:
        return "mixed-source-mix", largest
    if largest < 0.90:
        return "skewed-source-mix", largest
    return "single-source-mix", largest


def intrinsic_unigram_rows(rows: list[dict]) -> list[dict]:
    result = []
    for source in rows:
        if source.get("algorithm") != "unigram":
            continue
        row = dict(source)
        row["provenance"] = source["group"]
        row["group"], row["max_source_share"] = source_mix_group(source)
        result.append(row)
    return result


def summarize_unigram_groups(rows: list[dict]) -> list[dict]:
    result = []
    for group in MAIN_GROUP_ORDER:
        selected = [row for row in rows if row["group"] == group]
        if not selected:
            continue
        result.append({
            "group": group,
            "count": len(selected),
            "mean_zett_bpb": statistics.mean(row["zett_bpb"] for row in selected),
            "mean_zett40_bpb": statistics.mean(row["zett40_bpb"] for row in selected),
            "mean_uniform_bpb": statistics.mean(row["uniform_bpb"] for row in selected),
            "mean_online_bpb": statistics.mean(row["online20_bpb"] for row in selected),
            "mean_change": statistics.mean(row["end_to_end_bpb_change"] for row in selected),
            "median_change": statistics.median(row["end_to_end_bpb_change"] for row in selected),
            "improved_fraction": statistics.mean(row["end_to_end_bpb_change"] < 0 for row in selected),
            "mean_transfer_change": statistics.mean(row["transfer_penalty_change"] for row in selected),
            "transfer_improved_fraction": statistics.mean(row["transfer_penalty_change"] < 0 for row in selected),
            "lm": -statistics.mean(row["lm_only_reduction"] for row in selected),
            "hn": -statistics.mean(row["hypernetwork_only_reduction"] for row in selected),
            "interaction": -statistics.mean(row["interaction_reduction"] for row in selected),
            "mean_uniform_minus_zett": statistics.mean(
                row["uniform_minus_zett_bpb"] for row in selected
            ),
            "median_uniform_minus_zett": statistics.median(
                row["uniform_minus_zett_bpb"] for row in selected
            ),
            "uniform_improved_over_zett_fraction": statistics.mean(
                row["uniform_minus_zett_bpb"] < 0 for row in selected
            ),
            "mean_uniform_minus_zett_gap": statistics.mean(
                row["uniform_minus_zett_gap_bpb"] for row in selected
            ),
        })
    return result


def main_summary_code(groups: list[dict]) -> str:
    data = [
        [row["group"], row["count"], row["mean_zett_bpb"], row["mean_zett40_bpb"],
         row["mean_uniform_bpb"], row["mean_online_bpb"]]
        for row in groups
    ]
    return python_header("Plot the main end-to-end result across all Unigram evaluation regimes.") + f"\nDATA = {data!r}\n" + textwrap.dedent(
        f'''\
        NAMES = {GROUP_NAMES!r}
        labels = [f"{{NAMES[row[0]]}}\\n(n={{row[1]}})" for row in DATA]
        x = np.arange(len(DATA)); width = .19
        values = [value for row in DATA for value in row[2:]]
        ymin = np.floor((min(values) - .012) * 100) / 100
        ymax = np.ceil((max(values) + .006) * 100) / 100
        fig, ax = plt.subplots(figsize=(9.2, 4.9), layout="constrained")
        ax.bar(x-1.5*width, [row[2] for row in DATA], width, color="#89949B", label="ZeTT sampler 20k")
        ax.bar(x-.5*width, [row[3] for row in DATA], width, color="#8657BC", label="ZeTT sampler 40k")
        ax.bar(x+.5*width, [row[4] for row in DATA], width, color="#2F8FD0", label="Broad Uniform 20k")
        ax.bar(x+1.5*width, [row[5] for row in DATA], width, color="#36967B", label="Online generation 20k")
        ax.set(xticks=x, xticklabels=labels, ylim=(ymin, ymax),
               ylabel="Mean raw transferred BPB · clipped scale · lower is better")
        ax.grid(axis="y", color=GRID, linewidth=.7)
        ax.legend(ncol=4)
        fig.savefig(OUTPUT)
        '''
    )


def endpoint_families(rows: list[dict], algorithms: set[str], *, provenance: str | None = None) -> list[dict]:
    grouped = {}
    for row in rows:
        row_provenance = row.get("provenance", row.get("group"))
        if row["algorithm"] not in algorithms or (provenance and row_provenance != provenance):
            continue
        grouped.setdefault((row["algorithm"], row["pretokenizer"]), []).append(row)
    result = []
    for (algorithm, pretokenizer), selected in sorted(grouped.items()):
        result.append({
            "algorithm": algorithm,
            "pretokenizer": pretokenizer,
            "count": len(selected),
            "uz_actual": statistics.mean(r["uniform_minus_zett_bpb"] for r in selected),
            "uz_transfer": statistics.mean(r["uniform_minus_zett_gap_bpb"] for r in selected),
            "uo_actual": statistics.mean(r["end_to_end_bpb_change"] for r in selected),
            "uo_transfer": statistics.mean(r["transfer_penalty_change"] for r in selected),
        })
    return result


def vocab_size_families(rows: list[dict]) -> list[dict]:
    order = ("32–<48k", "48–<64k", "64–<96k", "96–128k")
    grouped = {label: [] for label in order}
    for row in rows:
        size = row["vocab_size"]
        label = ("32–<48k" if size < 48_000 else
                 "48–<64k" if size < 64_000 else
                 "64–<96k" if size < 96_000 else "96–128k")
        grouped[label].append(row)
    result = []
    for label in order:
        selected = grouped[label]
        result.append({
            "algorithm": "unigram",
            "pretokenizer": label,
            "count": len(selected),
            "uz_actual": statistics.mean(r["uniform_minus_zett_bpb"] for r in selected),
            "uz_transfer": statistics.mean(r["uniform_minus_zett_gap_bpb"] for r in selected),
            "uo_actual": statistics.mean(r["end_to_end_bpb_change"] for r in selected),
            "uo_transfer": statistics.mean(r["transfer_penalty_change"] for r in selected),
        })
    return result


def raw_property_groups(rows: list[dict], key, order: tuple[str, ...]) -> list[dict]:
    grouped = {label: [] for label in order}
    for row in rows:
        grouped[key(row)].append(row)
    result = []
    for label in order:
        selected = grouped[label]
        if not selected:
            continue
        result.append({
            "label": label,
            "count": len(selected),
            "zett": statistics.mean(r["zett_bpb"] for r in selected),
            "zett40": statistics.mean(r["zett40_bpb"] for r in selected),
            "uniform": statistics.mean(r["uniform_bpb"] for r in selected),
            "online": statistics.mean(r["online20_bpb"] for r in selected),
            "uniform_minus_zett": statistics.mean(r["uniform_minus_zett_bpb"] for r in selected),
            "online_minus_uniform": statistics.mean(r["end_to_end_bpb_change"] for r in selected),
        })
    return result


def vocab_scaling_groups(rows: list[dict]) -> list[dict]:
    edges = (32_000, 44_000, 56_000, 68_000, 80_000, 92_000, 104_000, 116_000, 128_001)
    result = []
    for lower, upper in zip(edges, edges[1:]):
        selected = [r for r in rows if lower <= r["vocab_size"] < upper]
        result.append({
            "label": f"{lower // 1000}–{(upper - 1) // 1000}k",
            "midpoint": (lower + min(upper, 128_000)) / 2,
            "lower": lower,
            "upper": min(upper - 1, 128_000),
            "count": len(selected),
            "zett": statistics.mean(r["zett_bpb"] for r in selected),
            "zett40": statistics.mean(r["zett40_bpb"] for r in selected),
            "uniform": statistics.mean(r["uniform_bpb"] for r in selected),
            "online": statistics.mean(r["online20_bpb"] for r in selected),
            "uniform_minus_zett": statistics.mean(r["uniform_minus_zett_bpb"] for r in selected),
            "online_minus_uniform": statistics.mean(r["end_to_end_bpb_change"] for r in selected),
        })
    return result


def extend_fast_panel(report: dict, zett: dict, zett40: dict) -> dict:
    result = json.loads(json.dumps(report))
    if zett.get("model") != "zett" or len(zett.get("tokenizers", [])) != 12:
        raise ValueError("The ZeTT fast matched-Unigram endpoint is incomplete")
    result["model_order"].append("zett")
    result["model_names"]["zett"] = "ZeTT sampler"
    result["models"].append(zett)
    result["model_tokenizer_pairs"] += 12
    if zett40.get("model") != "zett40" or len(zett40.get("tokenizers", [])) != 12:
        raise ValueError("The ZeTT-40k fast matched-Unigram endpoint is incomplete")
    result["model_order"].append("zett40")
    result["model_names"]["zett40"] = "ZeTT sampler 40k"
    result["models"].append(zett40)
    result["model_tokenizer_pairs"] += 12
    return result


def attach_zett40_endpoint(dashboard: dict, extension: dict) -> dict:
    """Join the intact ZeTT-40k endpoint onto the frozen 1,312-tokenizer panel."""
    result = json.loads(json.dumps(dashboard))
    endpoint = {row["id"]: row for row in extension.get("main", [])}
    expected = {row["id"] for row in result["rows"]}
    if set(endpoint) != expected or len(endpoint) != 1312:
        raise ValueError("The ZeTT-40k main panel does not exactly match the report panel")
    for row in result["rows"]:
        candidate = endpoint[row["id"]]
        if (row.get("tokenizer_sha256") is not None
                and candidate["tokenizer_sha256"] != row["tokenizer_sha256"]):
            raise ValueError(f"ZeTT-40k tokenizer hash mismatch: {row['id']}")
        row["zett40_bpb"] = candidate["system"]["bpb"]
        row["zett40_gap_bpb"] = candidate["system"]["gap_bpb"]
    return result


def python_header(title: str) -> str:
    font = base64.b64encode(zlib.compress(FONT.read_bytes(), level=9)).decode()
    font_payload = "\n".join(
        f"    {part!r}" for part in textwrap.wrap(font, 100)
    )
    license_text = (
        FONT_LICENSE.read_text()
        if FONT_LICENSE.is_file()
        else "Manrope is licensed under the SIL Open Font License 1.1."
    )
    license_comment = "\n".join(
        f"# {line}" if line else "#" for line in license_text.splitlines()
    )
    preamble = textwrap.dedent(
        f'''\
        """{title}

        Run: python figure.py [output.pdf]
        Requires: matplotlib, numpy
        All plotted data and the Manrope font are embedded below.
        """
        from base64 import b64decode
        from pathlib import Path
        import sys
        from tempfile import TemporaryDirectory
        from zlib import decompress

        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib import font_manager
        import numpy as np

        OUTPUT = sys.argv[1] if len(sys.argv) > 1 else "figure.pdf"
        COLORS = {{
            "broad-source-mix": "#2F8FD0",
            "mixed-source-mix": "#36967B",
            "skewed-source-mix": "#E78042",
            "single-source-mix": "#8657BC",
        }}
        INK = "#333333"
        MUTED = "#73808E"
        GRID = "#DCE1E5"
        ZERO = "#73808E"
        '''
    )
    font_block = f"{license_comment}\nMANROPE_TTF = (\n{font_payload}\n)\n"
    setup = textwrap.dedent(
        '''\
        _FONT_DIRECTORY = TemporaryDirectory(prefix="anytok-manrope-")
        _FONT_PATH = Path(_FONT_DIRECTORY.name) / "Manrope.ttf"
        _FONT_PATH.write_bytes(decompress(b64decode(MANROPE_TTF)))
        font_manager.fontManager.addfont(str(_FONT_PATH))

        plt.rcdefaults()
        plt.rcParams.update({
            "font.family": "Manrope",
            "font.size": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": INK,
            "axes.labelcolor": INK,
            "axes.titlecolor": INK,
            "text.color": INK,
            "xtick.color": INK,
            "ytick.color": INK,
            "legend.labelcolor": INK,
            "legend.frameon": False,
            "axes.unicode_minus": False,
            "figure.facecolor": "white",
            "savefig.facecolor": "white",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        })
        '''
    )
    return preamble + "\n" + font_block + "\n" + setup


def distribution_code(rows: list[dict]) -> str:
    data = [[row["group"], row["id"], row["uniform_minus_zett_bpb"],
             row["end_to_end_bpb_change"]] for row in rows]
    return python_header("Plot the complete distribution of signed BPB changes.") + f"\nDATA = {data!r}\n" + textwrap.dedent(
        f'''\
        ORDER = {MAIN_GROUP_ORDER!r}
        NAMES = {GROUP_NAMES!r}
        fig, ax = plt.subplots(figsize=(9.2, 4.8), layout="constrained")
        for group in ORDER:
            selected = [row for row in DATA if row[0] == group]
            for column, style, transition in ((2, "--", "ZeTT → Uniform"), (3, "-", "Uniform → Online")):
                values = np.sort([row[column] for row in selected])
                percentile = np.linspace(0, 100, len(values))
                label = f"{{NAMES[group]}} · {{transition}} (n={{len(values)}})"
                ax.plot(percentile, values, color=COLORS[group], linestyle=style,
                        linewidth=1.8 if style == "--" else 2.2, label=label)
        ax.axhline(0, color=ZERO, linewidth=1)
        ax.set(xlabel="Tokenizer percentile within concentration band", ylabel="Later checkpoint minus earlier checkpoint BPB")
        ax.grid(axis="y", color=GRID, linewidth=.7)
        ax.legend(ncol=2)
        fig.savefig(OUTPUT)
        '''
    )


def scatter_code(rows: list[dict]) -> str:
    data = [[row["group"], row["id"], row["zett_bpb"], row["uniform_bpb"],
             row["online20_bpb"]] for row in rows]
    return python_header("Plot the two end-to-end training transitions for every tokenizer.") + f"\nDATA = {data!r}\n" + textwrap.dedent(
        f'''\
        ORDER = {MAIN_GROUP_ORDER!r}
        NAMES = {GROUP_NAMES!r}
        fig, axes = plt.subplots(1, 2, figsize=(12.6, 6.1), layout="constrained")
        values = [x for row in DATA for x in row[2:]]
        lo, hi = min(values), max(values)
        for ax, xcol, ycol, xlabel, ylabel in (
            (axes[0], 2, 3, "ZeTT-sampler 20k BPB", "Uniform-20k BPB"),
            (axes[1], 3, 4, "Uniform-20k BPB", "Online-20k BPB"),
        ):
            ax.plot([lo, hi], [lo, hi], color=MUTED, linewidth=1)
            for group in ORDER:
                selected = [row for row in DATA if row[0] == group]
                ax.scatter([row[xcol] for row in selected], [row[ycol] for row in selected],
                           s=14, alpha=.65, color=COLORS[group], label=NAMES[group])
            ax.set(xlabel=xlabel, ylabel=ylabel, xlim=(lo, hi), ylim=(lo, hi))
            ax.set_aspect("equal", adjustable="box")
        axes[1].legend(fontsize=7)
        fig.savefig(OUTPUT)
        '''
    )


def family_code(rows: list[dict]) -> str:
    data = [[row["algorithm"], row["pretokenizer"], row["count"],
             row["uz_actual"], row["uz_transfer"], row["uo_actual"], row["uo_transfer"]]
            for row in rows]
    return python_header("Plot signed changes for tokenizer property groups.") + f"\nDATA = {data!r}\n" + textwrap.dedent(
        '''\
        labels = [f"{algorithm.upper()} · {pretokenizer} (n={count})" for algorithm, pretokenizer, count, *_ in DATA]
        y = np.arange(len(DATA)); width = .19
        fig, ax = plt.subplots(figsize=(9.2, 5.4), layout="constrained")
        ax.barh(y - 1.5*width, [row[3] for row in DATA], width, color="#89949B", label="Uniform − ZeTT · BPB")
        ax.barh(y - .5*width, [row[4] for row in DATA], width, color="#C34F61", label="Uniform − ZeTT · gap")
        ax.barh(y + .5*width, [row[5] for row in DATA], width, color="#2F8FD0", label="Online − Uniform · BPB")
        ax.barh(y + 1.5*width, [row[6] for row in DATA], width, color="#E78042", label="Online − Uniform · gap")
        ax.axvline(0, color=ZERO, linewidth=1)
        ax.set(yticks=y, yticklabels=labels, xlabel="Later checkpoint minus earlier checkpoint BPB")
        ax.invert_yaxis(); ax.grid(axis="x", color=GRID, linewidth=.7); ax.legend()
        fig.savefig(OUTPUT)
        '''
    )


def raw_grouped_code(title: str, rows: list[dict], *, rotate: int = 0) -> str:
    data = [[r["label"], r["count"], r["zett"], r["zett40"], r["uniform"], r["online"]]
            for r in rows]
    return python_header(title) + f"\nDATA = {data!r}\n" + textwrap.dedent(
        f'''\
        labels = [f"{{row[0]}} (n={{row[1]}})" for row in DATA]
        x = np.arange(len(DATA)); width = .19
        values = [value for row in DATA for value in row[2:]]
        ymin = np.floor((min(values) - .012) * 100) / 100
        ymax = np.ceil((max(values) + .006) * 100) / 100
        fig, ax = plt.subplots(figsize=(9.2, 4.9), layout="constrained")
        ax.bar(x-1.5*width, [row[2] for row in DATA], width, color="#89949B", label="ZeTT sampler 20k")
        ax.bar(x-.5*width, [row[3] for row in DATA], width, color="#8657BC", label="ZeTT sampler 40k")
        ax.bar(x+.5*width, [row[4] for row in DATA], width, color="#2F8FD0", label="Broad Uniform 20k")
        ax.bar(x+1.5*width, [row[5] for row in DATA], width, color="#36967B", label="Online generation 20k")
        ax.set(xticks=x, xticklabels=labels, ylim=(ymin, ymax),
               ylabel="Mean raw transferred BPB · clipped scale · lower is better")
        ax.tick_params(axis="x", rotation={rotate})
        ax.grid(axis="y", color=GRID, linewidth=.7)
        ax.legend(ncol=4)
        fig.savefig(OUTPUT)
        '''
    )


def vocab_scaling_code(rows: list[dict]) -> str:
    data = [[r["label"], r["midpoint"], r["count"], r["zett"], r["zett40"], r["uniform"], r["online"]]
            for r in rows]
    return python_header("Plot raw BPB scaling with tokenizer vocabulary size.") + f"\nDATA = {data!r}\n" + textwrap.dedent(
        '''\
        labels = [f"{row[0]}\\n(n={row[2]})" for row in DATA]
        x = np.arange(len(DATA)); width = .19
        values = [value for row in DATA for value in row[3:]]
        ymin = np.floor((min(values) - .012) * 100) / 100
        ymax = np.ceil((max(values) + .006) * 100) / 100
        fig, ax = plt.subplots(figsize=(9.2, 4.9), layout="constrained")
        ax.bar(x-1.5*width, [row[3] for row in DATA], width, color="#89949B", label="ZeTT sampler 20k")
        ax.bar(x-.5*width, [row[4] for row in DATA], width, color="#8657BC", label="ZeTT sampler 40k")
        ax.bar(x+.5*width, [row[5] for row in DATA], width, color="#2F8FD0", label="Broad Uniform 20k")
        ax.bar(x+1.5*width, [row[6] for row in DATA], width, color="#36967B", label="Online generation 20k")
        ax.set(xticks=x, xticklabels=labels, xlabel="Tokenizer vocabulary size",
               ylabel="Mean raw transferred BPB · clipped scale · lower is better",
               ylim=(ymin, ymax))
        ax.tick_params(axis="x", rotation=24)
        ax.grid(axis="y", color=GRID, linewidth=.7)
        ax.legend(ncol=4)
        fig.savefig(OUTPUT)
        '''
    )


def decomposition_code(groups: list[dict]) -> str:
    data = [[row["group"], row["lm"], row["hn"], row["interaction"]]
            for row in groups]
    return python_header("Decompose the signed end-to-end BPB change into LM, hypernetwork and interaction terms.") + f"\nDATA = {data!r}\n" + textwrap.dedent(
        f'''\
        NAMES = {GROUP_NAMES!r}
        labels = [NAMES[row[0]] for row in DATA]
        x = np.arange(len(DATA)); width = .25
        fig, ax = plt.subplots(figsize=(9.2, 4.8), layout="constrained")
        ax.bar(x-width, [row[1] for row in DATA], width, color="#2F8FD0", label="LM only")
        ax.bar(x, [row[2] for row in DATA], width, color="#E78042", label="Hypernetwork only")
        ax.bar(x+width, [row[3] for row in DATA], width, color="#8657BC", label="Interaction")
        ax.axhline(0, color=ZERO, linewidth=1)
        ax.set(xticks=x, xticklabels=labels, ylabel="Contribution to Online − Uniform BPB")
        ax.tick_params(axis="x", rotation=18); ax.grid(axis="y", color=GRID, linewidth=.7); ax.legend()
        fig.savefig(OUTPUT)
        '''
    )


def score_code(rows: list[dict]) -> str:
    data = [[r["algorithm"], r["scores"], r["zett"], r["zett40"], r["uniform"], r["online"]]
            for r in rows]
    return python_header("Plot the BPE and WordPiece token-score diagnostic.") + f"\nDATA = {data!r}\n" + textwrap.dedent(
        '''\
        labels = [f"{algorithm}\\n{scores}" for algorithm, scores, *_ in DATA]
        x = np.arange(len(DATA)); width = .19
        fig, ax = plt.subplots(figsize=(8.2, 4.6), layout="constrained")
        ax.bar(x-1.5*width, [r[2] for r in DATA], width, color="#89949B", label="ZeTT sampler 20k")
        ax.bar(x-.5*width, [r[3] for r in DATA], width, color="#8657BC", label="ZeTT sampler 40k")
        ax.bar(x+.5*width, [r[4] for r in DATA], width, color="#2F8FD0", label="Uniform 20k")
        ax.bar(x+1.5*width, [r[5] for r in DATA], width, color="#36967B", label="Online 20k")
        ax.set(xticks=x, xticklabels=labels, ylabel="Raw transferred BPB · lower is better")
        ax.grid(axis="y", color=GRID, linewidth=.7); ax.legend()
        fig.savefig(OUTPUT)
        '''
    )


def five_way_rows(report: dict) -> list[dict]:
    models = {model["model"]: {row["id"]: row for row in model["tokenizers"]}
              for model in report["models"]}
    first = models[report["model_order"][0]]
    rows = []
    for identifier in sorted(first):
        reference = first[identifier]
        row = {
            "id": identifier,
            "paired_bpe_id": reference["paired_bpe_id"],
            "vocab_size": reference["vocab_size"],
        }
        for label in report["model_order"]:
            candidate = models[label][identifier]
            if (candidate["paired_bpe_id"], candidate["vocab_size"], candidate["tokenizer_sha256"]) != (
                    reference["paired_bpe_id"], reference["vocab_size"], reference["tokenizer_sha256"]):
                raise ValueError(f"Five-way tokenizer mismatch: {label}/{identifier}")
            row[label] = candidate["bpb"]
        rows.append(row)
    if len(rows) != 12:
        raise ValueError("The five-way fast-Unigram panel is incomplete")
    return rows


def five_way_code(report: dict) -> str:
    rows = five_way_rows(report)
    order = report["model_order"]
    data = [[row["paired_bpe_id"], *[row[label] for label in order]] for row in rows]
    names = [report["model_names"][label] for label in order]
    color_map = {"zett": "#89949B", "zett40": "#8657BC", "uniform": "#2F8FD0",
                 "raw_bpb": "#C34F61", "regret": "#E78042", "hardness": "#D5A62C",
                 "online20": "#36967B"}
    colors = [color_map[label] for label in order]
    return python_header("Plot raw BPB for seven students on the fast matched Unigrams.") + f"\nDATA = {data!r}\nORDER = {order!r}\nNAMES = {names!r}\nCOLORS = {colors!r}\n" + textwrap.dedent(
        '''\
        plt.rcParams.update({"font.family":"Manrope", "font.size":8.0, "axes.labelsize":8.4,
            "axes.titlesize":8.9, "xtick.labelsize":7.2, "ytick.labelsize":7.2,
            "legend.fontsize":6.9, "axes.edgecolor":INK, "text.color":INK})
        def display(identifier):
            if identifier == "base64": return "Base · 64k"
            value = identifier.removeprefix("ood48-")
            return value.replace("code50", "Code 50%").replace("papers25", "Papers 25%").replace("math50", "Math 50%").replace("qa25", "QA 25%").replace("books25", "Books 25%").replace("medical40", "Medical 40%").replace("legal40", "Legal 40%").replace("spanish35", "Spanish 35%").replace("chinese35", "Chinese 35%").replace("japanese35", "Japanese 35%").replace("base", "Base") + " · 48k"
        labels = [display(row[0]).replace(" · ", " ") for row in DATA]
        x = np.arange(len(DATA)); width = .13; baseline = 1.0
        offsets = [width*(j-(len(NAMES)-1)/2) for j in range(len(NAMES))]
        fig, ax = plt.subplots(figsize=(5.95, 2.72), constrained_layout=False)
        fig.subplots_adjust(left=.105, right=.995, bottom=.285, top=.80)
        for j, (name, color, offset) in enumerate(zip(NAMES, COLORS, offsets)):
            raw = [row[j+1] for row in DATA]
            ax.bar(x+offset, [value-baseline for value in raw], bottom=baseline,
                   width=width, color=color, edgecolor="#F6F7F9", linewidth=.38,
                   label=name, zorder=2)
        ax.set(xticks=x, xticklabels=labels, xlim=(-.58,len(DATA)-.42), ylim=(1.0,1.12),
               yticks=[1.00,1.03,1.06,1.09,1.12], ylabel="Raw BPB  (↓)")
        plt.setp(ax.get_xticklabels(), rotation=31, ha="right", rotation_mode="anchor")
        ax.grid(axis="y", color=GRID, linewidth=.38, alpha=.58, zorder=0)
        ax.grid(axis="x", visible=False)
        for spine in ("top","right"): ax.spines[spine].set_visible(False)
        for spine in ("left","bottom"):
            ax.spines[spine].set_color(INK); ax.spines[spine].set_linewidth(.70)
        ax.tick_params(axis="x", length=0, pad=3, labelsize=6.6)
        ax.tick_params(axis="y", length=2.5, width=.65, pad=2)
        fig.legend(loc="upper center", bbox_to_anchor=(.55,.965), ncol=5, frameon=False,
                   handlelength=.9, handletextpad=.36, columnspacing=.82, borderaxespad=0)
        fig.savefig(OUTPUT)
        '''
    )


def table_code(columns, rows, name: str) -> str:
    return textwrap.dedent(
        f'''\
        """Write the report table to {name}.csv using only the Python standard library."""
        import csv

        COLUMNS = {list(columns)!r}
        ROWS = {list(map(list, rows))!r}
        with open("{name}.csv", "w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(COLUMNS)
            writer.writerows(ROWS)
        '''
    )


def build_resources(summary: dict, dashboard: dict, score_rows: list[dict], five_way: dict) -> dict:
    rows = intrinsic_unigram_rows(dashboard["rows"])
    groups = summarize_unigram_groups(rows)
    families = endpoint_families(rows, {"unigram"})
    vocab_families = vocab_size_families(rows)
    pretok_raw = raw_property_groups(
        rows, lambda r: r["pretokenizer"], ("regex", "no-regex", "line256")
    )
    domain_raw = raw_property_groups(
        rows, lambda r: r["dominant_domain"],
        ("web", "wikipedia", "code", "papers", "math", "qa", "books", "medical", "legal"),
    )
    vocab_scaling = vocab_scaling_groups(rows)
    nonunigram_families = endpoint_families(
        dashboard["rows"], {"bpe", "wordpiece"}, provenance="original-pool"
    )

    group_columns = ("Source-mixture concentration", "Tokenizers", "Uniform − ZeTT BPB", "Online − Uniform BPB",
                     "Online − Uniform transfer penalty", "% improved Online − Uniform")
    group_rows = [
        (GROUP_NAMES[g["group"]], g["count"], g["mean_uniform_minus_zett"],
         g["mean_change"], g["mean_transfer_change"], 100*g["improved_fraction"])
        for g in groups
    ]
    main_summary_columns = (
        "Evaluation regime", "Tokenizers", "ZeTT sampler 20k BPB", "ZeTT sampler 40k BPB", "Broad Uniform BPB",
        "Online generation BPB", "Uniform − ZeTT BPB", "Online − Uniform BPB",
    )
    main_summary_rows = [
        (GROUP_NAMES[g["group"]], g["count"], g["mean_zett_bpb"], g["mean_zett40_bpb"],
         g["mean_uniform_bpb"], g["mean_online_bpb"],
         g["mean_uniform_minus_zett"], g["mean_change"])
        for g in groups
    ]
    scatter_columns = ("Tokenizer", "Source-mixture concentration", "Provenance", "Algorithm", "Pretokenizer", "Vocabulary",
                       "ZeTT-20k BPB", "ZeTT-40k BPB", "Uniform BPB", "Online-20k BPB", "Uniform − ZeTT BPB",
                       "Online − Uniform BPB", "ZeTT transfer gap", "Uniform transfer gap",
                       "Online transfer gap", "Largest source share")
    scatter_rows = [
        (r["id"], GROUP_NAMES[r["group"]], PROVENANCE_NAMES[r["provenance"]],
         r["algorithm"], r["pretokenizer"], r["vocab_size"],
         r["zett_bpb"], r["zett40_bpb"], r["uniform_bpb"], r["online20_bpb"], r["uniform_minus_zett_bpb"],
         r["end_to_end_bpb_change"], r["zett_gap_bpb"], r["uniform_gap_bpb"],
         r["online20_gap_bpb"], r["max_source_share"])
        for r in rows
    ]
    family_columns = ("Algorithm", "Pretokenizer", "Tokenizers", "Uniform − ZeTT BPB",
                      "Uniform − ZeTT gap", "Online − Uniform BPB", "Online − Uniform gap")
    family_rows = [(r["algorithm"], r["pretokenizer"], r["count"], r["uz_actual"],
                    r["uz_transfer"], r["uo_actual"], r["uo_transfer"]) for r in families]
    vocab_family_rows = [(r["algorithm"], r["pretokenizer"], r["count"], r["uz_actual"],
                          r["uz_transfer"], r["uo_actual"], r["uo_transfer"])
                         for r in vocab_families]
    raw_property_columns = ("Property value", "Tokenizers", "ZeTT sampler 20k BPB", "ZeTT sampler 40k BPB",
                            "Broad Uniform BPB", "Online generation BPB",
                            "Uniform − ZeTT", "Online − Uniform")
    raw_property_rows = lambda records: [
        (r["label"], r["count"], r["zett"], r["zett40"], r["uniform"], r["online"],
         r["uniform_minus_zett"], r["online_minus_uniform"]) for r in records
    ]
    vocab_scaling_columns = ("Vocabulary range", "Midpoint", "Tokenizers",
                             "ZeTT sampler 20k BPB", "ZeTT sampler 40k BPB", "Broad Uniform BPB",
                             "Online generation BPB", "Uniform − ZeTT", "Online − Uniform")
    vocab_scaling_rows = [
        (r["label"], r["midpoint"], r["count"], r["zett"], r["zett40"], r["uniform"], r["online"],
         r["uniform_minus_zett"], r["online_minus_uniform"]) for r in vocab_scaling
    ]
    nonunigram_family_rows = [(r["algorithm"], r["pretokenizer"], r["count"], r["uz_actual"],
                               r["uz_transfer"], r["uo_actual"], r["uo_transfer"])
                              for r in nonunigram_families]
    decomp_columns = ("Source-mixture concentration", "LM contribution", "Hypernetwork contribution", "Interaction", "Total Δ BPB")
    decomp_rows = [(GROUP_NAMES[r["group"]], r["lm"], r["hn"], r["interaction"],
                    r["mean_change"]) for r in groups]
    score_columns = ("Algorithm", "Token scores", "Tokenizers", "ZeTT-20k BPB", "ZeTT-40k BPB", "Uniform BPB",
                     "Online BPB", "ZeTT-20k gap", "ZeTT-40k gap", "Uniform gap", "Online gap")
    score_table_rows = [(r["algorithm"], r["scores"], r["count"], r["zett"], r["zett40"], r["uniform"],
                         r["online"], r["zett_gap"], r["zett40_gap"], r["uniform_gap"], r["online_gap"])
                        for r in score_rows]
    five_rows = five_way_rows(five_way)
    five_columns = ("Tokenizer", "Source mixture", "Vocabulary",
                    *[five_way["model_names"][label] + " BPB"
                      for label in five_way["model_order"]])
    five_table_rows = [
        (r["id"], r["paired_bpe_id"], r["vocab_size"],
         *[r[label] for label in five_way["model_order"]])
        for r in five_rows
    ]
    top_columns = ("Tokenizer", "Source-mixture concentration", "Provenance", "Algorithm",
                   "Pretokenizer", "Vocabulary", "Δ BPB", "Δ transfer penalty")
    ordered = sorted(rows, key=lambda row: row["end_to_end_bpb_change"])
    top_improvements = [(r["id"], GROUP_NAMES[r["group"]], PROVENANCE_NAMES[r["provenance"]],
                         r["algorithm"], r["pretokenizer"], r["vocab_size"],
                         r["end_to_end_bpb_change"], r["transfer_penalty_change"])
                        for r in ordered[:25]]
    smallest_improvements = [(r["id"], GROUP_NAMES[r["group"]], PROVENANCE_NAMES[r["provenance"]],
                              r["algorithm"], r["pretokenizer"], r["vocab_size"],
                              r["end_to_end_bpb_change"],
                              r["transfer_penalty_change"])
                             for r in reversed(ordered[-25:])]

    return {
        "main_summary": {
            "title": "Main result by source-mixture concentration",
            "kind": "figure",
            "code": main_summary_code(groups),
            "datasets": {"Regime means": dataset(main_summary_columns, main_summary_rows)},
        },
        "distribution": {"title": "Breadth of change across all 640 Unigram tokenizers", "kind": "figure",
                         "code": distribution_code(rows),
                         "datasets": {"Property summary": dataset(group_columns, group_rows),
                                      "Every tokenizer": dataset(scatter_columns, scatter_rows)}},
        "scatter": {"title": "Uniform-20k versus Online-20k BPB", "kind": "figure",
                    "code": scatter_code(rows),
                    "datasets": {"Every tokenizer": dataset(scatter_columns, scatter_rows)}},
        "families": {"title": "All Unigrams by splitting rule", "kind": "figure",
                     "code": family_code(families),
                     "datasets": {"Family means": dataset(family_columns, family_rows)}},
        "vocab": {"title": "All Unigrams by vocabulary size", "kind": "figure",
                  "code": family_code(vocab_families),
                  "datasets": {"Vocabulary-size means": dataset(
                      family_columns, vocab_family_rows)}},
        "pretok_raw": {"title": "Raw BPB by splitting rule", "kind": "figure",
                       "code": raw_grouped_code(
                           "Plot raw BPB by tokenizer splitting rule.", pretok_raw),
                       "datasets": {"Splitting-rule means": dataset(
                           raw_property_columns, raw_property_rows(pretok_raw))}},
        "domain_raw": {"title": "Raw BPB by dominant training domain", "kind": "figure",
                       "code": raw_grouped_code(
                           "Plot raw BPB by dominant tokenizer-training domain.", domain_raw,
                           rotate=25),
                       "datasets": {"Dominant-domain means": dataset(
                           raw_property_columns, raw_property_rows(domain_raw))}},
        "vocab_scaling": {"title": "Raw BPB scaling with vocabulary size", "kind": "figure",
                          "code": vocab_scaling_code(vocab_scaling),
                          "datasets": {"Vocabulary scaling": dataset(
                              vocab_scaling_columns, vocab_scaling_rows)}},
        "nonunigram": {"title": "Separate BPE and WordPiece diagnostic", "kind": "figure",
                        "code": family_code(nonunigram_families),
                        "datasets": {"BPE/WordPiece family means": dataset(
                            family_columns, nonunigram_family_rows)}},
        "decomposition": {"title": "LM and hypernetwork decomposition", "kind": "figure",
                          "code": decomposition_code(groups),
                          "datasets": {"Concentration decomposition": dataset(decomp_columns, decomp_rows)}},
        "scores": {"title": "BPE and WordPiece token-score diagnostic", "kind": "figure",
                   "code": score_code(score_rows),
                   "datasets": {"Score diagnostic": dataset(score_columns, score_table_rows)}},
        "fiveway": {"title": "Seven students on fast matched Unigrams", "kind": "figure",
                    "code": five_way_code(five_way),
                    "datasets": {"Raw BPB for all 84 conditions": dataset(
                        five_columns, five_table_rows)}},
        "best": {"title": "Largest Unigram improvements", "kind": "table",
                 "code": table_code(top_columns, top_improvements, "largest-improvements"),
                 "datasets": {"Largest improvements": dataset(top_columns, top_improvements)}},
        "worst": {"title": "Smallest Unigram improvements", "kind": "table",
                  "code": table_code(top_columns, smallest_improvements, "smallest-improvements"),
                  "datasets": {"Smallest improvements": dataset(top_columns, smallest_improvements)}},
    }


def score_diagnostic(score_fitting: dict, zett_extension: dict,
                     zett40_extension: dict) -> list[dict]:
    result = []
    names = {"pool-bpe": "BPE", "pool-wordpiece": "WordPiece"}
    main = {row["id"]: row["system"] for row in zett_extension["main"]}
    main40 = {row["id"]: row["system"] for row in zett40_extension["main"]}
    fitted_rows = zett_extension["fitted"]["tokenizers"]
    fitted_rows40 = {row["id"]: row for row in zett40_extension["fitted"]["tokenizers"]}
    zett_canonical = zett_extension["canonical_bpb"]
    zett40_canonical = zett40_extension["canonical_bpb"]
    for key in ("pool-bpe", "pool-wordpiece"):
        selected = [row for row in fitted_rows if row["family"] == key]
        if len(selected) != 20:
            raise ValueError(f"The ZeTT fitted-score panel is incomplete for {key}")
        total_weight = sum(row["sampling_weight"] for row in selected)
        weighted = lambda pairs: sum(row["sampling_weight"] * value for row, value in pairs) / total_weight
        zett_zero = weighted((row, main[row["id"]]["bpb"]) for row in selected)
        zett_fitted = weighted((row, row["system"]["bpb"]) for row in selected)
        zett40_zero = weighted((row, main40[row["id"]]["bpb"]) for row in selected)
        zett40_fitted = weighted((row, fitted_rows40[row["id"]]["system"]["bpb"])
                                 for row in selected)
        group = score_fitting["groups"][key]["substring-log-frequency"]
        for scores, zett_value, zett40_value, field in (
            ("all zero", zett_zero, zett40_zero, "weighted_zero_bpb"),
            ("fitted", zett_fitted, zett40_fitted, "weighted_fitted_bpb"),
        ):
            result.append({
                "algorithm": names[key], "scores": scores, "count": 20,
                "zett": zett_value, "zett40": zett40_value, "uniform": group["uniform"][field],
                "online": group["online20"][field],
                "zett_gap": zett_value - zett_canonical,
                "zett40_gap": zett40_value - zett40_canonical,
                "uniform_gap": group["uniform"][field] - score_fitting["canonical_bpb"]["uniform"],
                "online_gap": group["online20"][field] - score_fitting["canonical_bpb"]["online20"],
            })
    return result


def visible_table(columns, rows, limit=None, *, signed_values=True) -> str:
    rows = rows if limit is None else rows[:limit]
    head = "".join(f"<th scope=\"col\">{html.escape(str(value))}</th>" for value in columns)
    body = []
    for row in rows:
        cells = []
        for value in row:
            if isinstance(value, float):
                rendered = signed(value) if signed_values and value != 0 else f"{value:.4f}"
                cls = ("better" if value < 0 else "worse" if value > 0 else "") if signed_values else ""
            else:
                rendered = html.escape(str(value))
                cls = ""
            cells.append(f"<td class=\"{cls}\">{rendered}</td>")
        body.append("<tr>" + "".join(cells) + "</tr>")
    return f"<div class=\"table-scroll\"><table><thead><tr>{head}</tr></thead><tbody>{''.join(body)}</tbody></table></div>"


CSS = r'''
@font-face{font-family:Manrope;src:url(data:font/ttf;base64,__FONT__) format("truetype");font-weight:200 800;font-display:swap}
:root{font-family:Manrope,-apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif;color:#37352f;background:#fff;--ink:#37352f;--muted:#787774;--line:#e9e9e7;--card:#fff;--blue:#2f8fd0;--purple:#8657bc;--orange:#e78042;--green:#36967b;--red:#c34f61;--soft:#f7f6f3}*{box-sizing:border-box}body{margin:0;background:#fff}.page{max-width:1120px;margin:0 auto;padding:42px 30px 72px}.topline{display:flex;justify-content:space-between;gap:20px;padding-bottom:18px;border-bottom:1px solid var(--line);color:var(--muted);font-size:10px;font-weight:700;letter-spacing:.08em}.hero{padding:68px 0 42px}.kicker{color:#448361;font-size:11px;font-weight:700;letter-spacing:.08em;text-transform:uppercase}h1{max-width:820px;margin:12px 0 18px;font-size:48px;line-height:1.08;letter-spacing:-.05em}h2{margin:0;font-size:27px;line-height:1.2;letter-spacing:-.035em}h3{margin:0;font-size:17px;letter-spacing:-.02em}p{margin:0}.lede{max-width:820px;color:#5f5e5b;font-size:17px;line-height:1.75}.sign-note{display:inline-flex;margin-top:22px;padding:8px 11px;border-radius:4px;background:#edf3ec;color:#2f6846;font-size:11px;font-weight:650}.hero-actions{display:flex;flex-wrap:wrap;gap:9px;margin-top:22px}.hero-actions button,.inspect,.drawer-heading button,.tabs button,.actions button{font:inherit}.hero-actions button,.inspect{border:1px solid var(--line);border-radius:4px;background:#fff;color:#337ea9;font-size:10px;font-weight:650;padding:8px 11px;cursor:pointer}.hero-actions button:hover,.inspect:hover{background:var(--soft)}.summary{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:1px;overflow:hidden;border:1px solid var(--line);border-radius:5px;background:var(--line)}.summary>div{padding:20px;background:#fff}.summary dt{color:var(--muted);font-size:9px;font-weight:700;letter-spacing:.07em}.summary dd{margin:8px 0 0;font-size:25px;font-weight:650;letter-spacing:-.04em;font-variant-numeric:tabular-nums}.summary small{display:block;margin-top:7px;color:var(--muted);font-size:9px;line-height:1.5}.section{margin-top:72px}.diagnostic{margin-top:88px;padding-top:54px;border-top:2px solid var(--line)}.section-heading{display:grid;gap:10px;max-width:860px}.section-heading p,.discussion{color:#5f5e5b;font-size:13px;line-height:1.75}.result{margin-top:26px;padding:24px;border:1px solid var(--line);border-radius:5px;background:#fff}.result-heading{display:flex;justify-content:space-between;align-items:flex-start;gap:18px;margin-bottom:18px}.result-heading p{margin-top:6px;color:var(--muted);font-size:10px;line-height:1.55}.chart{position:relative;width:100%;min-height:320px}.chart svg{display:block;width:100%;height:auto;font-family:Manrope,sans-serif}.chart-tooltip{position:absolute;z-index:3;max-width:330px;padding:10px 12px;border:1px solid var(--line);border-radius:4px;background:#fff;box-shadow:0 5px 18px #00000012;color:#5f5e5b;font-size:10px;line-height:1.55;pointer-events:none}.chart-tooltip strong{display:block;color:var(--ink);font-size:12px}.legend{display:flex;flex-wrap:wrap;gap:7px 13px;margin:12px 0 0;color:var(--muted);font-size:9px}.legend button{display:inline-flex;align-items:center;gap:6px;border:0;background:none;color:inherit;font:inherit;cursor:pointer}.legend button.off{opacity:.28}.swatch{width:9px;height:9px;border-radius:50%}.discussion{display:grid;gap:10px;margin-top:20px;padding-top:17px;border-top:1px solid var(--line)}.table-scroll{overflow:auto;border:1px solid var(--line);border-radius:4px}.result .table-scroll{margin-top:16px}table{width:100%;border-collapse:collapse;background:#fff;white-space:nowrap}th{padding:11px 13px;border-bottom:1px solid var(--line);background:var(--soft);color:var(--muted);font-size:8px;font-weight:700;letter-spacing:.06em;text-align:left}td{padding:11px 13px;border-bottom:1px solid var(--line);font-size:10px;font-variant-numeric:tabular-nums}tr:last-child td{border-bottom:0}.better{color:#448361;font-weight:650}.worse{color:#d44c47;font-weight:650}.two-column{display:grid;grid-template-columns:1fr 1fr;gap:16px}.two-column .result{margin-top:26px}.protocol{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:1px;margin-top:22px;border:1px solid var(--line);border-radius:5px;background:var(--line);overflow:hidden}.protocol>div{padding:18px;background:#fff}.protocol strong{display:block;font-size:11px}.protocol span{display:block;margin-top:6px;color:var(--muted);font-size:10px;line-height:1.55}.closing{margin-top:70px;padding:24px;border-left:3px solid #448361;background:var(--soft)}.closing h2{font-size:22px}.closing p{max-width:880px;margin-top:10px;color:#5f5e5b;font-size:13px;line-height:1.75}footer{margin-top:32px;padding-top:18px;border-top:1px solid var(--line);color:var(--muted);font-size:9px;line-height:1.6}dialog{width:min(920px,calc(100% - 30px));height:min(86vh,820px);padding:0;border:1px solid var(--line);border-radius:6px;box-shadow:0 18px 70px #0003}dialog::backdrop{background:#37352f80}.drawer-inner{display:grid;grid-template-rows:auto auto 1fr auto;height:100%;background:#fff}.drawer-heading{display:flex;justify-content:space-between;gap:18px;align-items:center;padding:18px 20px;border-bottom:1px solid var(--line)}.drawer-heading h2{font-size:18px}.drawer-heading button,.tabs button,.actions button{border:0;background:none;color:#337ea9;font-size:10px;font-weight:650;cursor:pointer}.tabs{display:flex;gap:18px;padding:0 20px;border-bottom:1px solid var(--line)}.tabs button{padding:12px 0;color:var(--muted)}.tabs button[aria-pressed=true]{color:var(--ink);box-shadow:inset 0 -2px var(--ink)}.drawer-view{min-height:0;padding:16px 20px;overflow:hidden}.sheet-picker{display:flex;align-items:center;gap:10px;color:var(--muted);font-size:9px;font-weight:700;letter-spacing:.05em}.sheet-picker select{max-width:360px;padding:7px 30px 7px 9px;border:1px solid var(--line);border-radius:4px;background:#fff;font:inherit;color:var(--ink)}.actions{display:flex;align-items:center;gap:14px;margin:12px 0;color:var(--muted);font-size:9px}.drawer-view .table-scroll{height:calc(100% - 78px)}#source-code{width:100%;height:calc(100% - 70px);resize:none;border:1px solid var(--line);border-radius:4px;padding:14px;background:var(--soft);color:#37352f;font:10px/1.6 ui-monospace,SFMono-Regular,Menlo,monospace;white-space:pre}#code-note{color:var(--muted);font-size:10px}#copy-status{min-height:28px;padding:0 20px;color:#448361;font-size:9px}.copy-buffer{position:fixed;left:-9999px}.axis{fill:#787774;font-size:10px}.axis-title{fill:#37352f;font-size:11px}.gridline{stroke:#e9e9e7;stroke-width:1}.zero{stroke:#787774;stroke-width:1.2}.diagonal{stroke:#9b9a97;stroke-width:1}.point{opacity:.72}.point:hover{opacity:1;stroke:#fff;stroke-width:1.2}.bar-label{fill:#37352f;font-size:9px}.bar-value{fill:#37352f;font-size:9px;font-weight:650}.line{fill:none;stroke-width:2.2}.hidden{display:none!important}@media(max-width:760px){.page{padding:28px 16px 50px}.hero{padding:44px 0 30px}h1{font-size:36px}.lede{font-size:15px}.summary{grid-template-columns:1fr 1fr}.two-column,.protocol{grid-template-columns:1fr}.result{padding:17px 12px}.result-heading{align-items:stretch;flex-direction:column}.chart{min-height:280px}.topline{font-size:8px}}@media(max-width:480px){.summary{grid-template-columns:1fr}h1{font-size:31px}}
.inspect{text-decoration:none}.result-actions{display:flex;align-items:center;gap:8px;white-space:nowrap}.paper-figure{display:block;width:100%;height:auto;margin:6px 0 12px}
.legend{align-items:center;gap:8px 16px;color:#5f5e5b;font-size:10px;font-weight:600}.legend button,.legend-item{display:inline-flex;align-items:center;gap:7px}.bar-swatch{width:13px;height:9px;border-radius:2px}.line-swatch{display:inline-block;width:24px;height:0;border-top:2px solid}.line-swatch.dashed{border-top-style:dashed}.legend-title{color:var(--ink);font-size:9px;font-weight:750;letter-spacing:.05em;text-transform:uppercase}.legend-block{display:flex;flex-wrap:wrap;align-items:center;gap:8px 16px}.legend-block+.legend-block{margin-top:8px}.main-result{border-top:3px solid #448361}
.method-toggle{display:inline-flex;align-items:center;gap:7px;padding:8px 11px;border:1px solid var(--line);border-radius:4px;background:#fff;color:#5f5e5b;font-size:10px;font-weight:650;cursor:pointer}.method-toggle input{margin:0;accent-color:#448361}.hide-zett20,.hide-pool-baseline{display:none!important}
'''


JS = r'''
const REPORT=JSON.parse(document.getElementById('report-data').textContent);const RESOURCES=JSON.parse(document.getElementById('resources').textContent);
const NS='http://www.w3.org/2000/svg';const COLORS={'broad-source-mix':'#2F8FD0','mixed-source-mix':'#36967B','skewed-source-mix':'#E78042','single-source-mix':'#8657BC'};const NAMES=REPORT.groupNames;
const el=(id)=>document.getElementById(id);const svgEl=(name,attrs={})=>{const x=document.createElementNS(NS,name);for(const[k,v]of Object.entries(attrs))x.setAttribute(k,v);return x};
const ZETT20_STORAGE='anytok-show-zett20';let showZett20=localStorage.getItem(ZETT20_STORAGE)!=='false';
const POOL_BASELINES_STORAGE='anytok-show-pool-baselines';let showPoolBaselines=localStorage.getItem(POOL_BASELINES_STORAGE)!=='false';
function zett20Column(label){const value=label.trim().toLowerCase();return value==='zett'||value==='zett bpb'||value==='zett gap'||value==='zett transfer gap'||value==='zett sampler bpb'||value.includes('zett sampler 20k')||value.includes('zett-20k')||value.includes('zett 20k')||value.includes('uniform − zett')||value.includes('zett40_minus_zett')||value.includes('zett 40k − 20k')}
function syncZett20Tables(root=document){for(const table of root.querySelectorAll('table')){const headers=[...table.querySelectorAll('thead th')];headers.forEach((header,index)=>{const hide=!showZett20&&zett20Column(header.textContent);for(const row of table.rows){row.cells[index]?.classList.toggle('hide-zett20',hide)}});for(const row of table.querySelectorAll('tbody tr')){const first=row.cells[0]?.textContent.trim().toLowerCase();row.classList.toggle('hide-zett20',!showZett20&&first==='zett sampler 20k')}}}
function poolBaselineColumn(label){const value=label.trim().toLowerCase();return value==='raw_bpb'||value==='regret'||value==='hardness'||value.includes('reinforce · raw bpb')||value.includes('reinforce · simple regret')||value.includes('hardness predictor')}
function syncPoolBaselineTables(root=document){for(const table of root.querySelectorAll('table')){const headers=[...table.querySelectorAll('thead th')];headers.forEach((header,index)=>{const hide=!showPoolBaselines&&poolBaselineColumn(header.textContent);for(const row of table.rows)row.cells[index]?.classList.toggle('hide-pool-baseline',hide)})}}
function extent(values,pad=.04){let lo=Math.min(...values),hi=Math.max(...values);const d=(hi-lo)||1;return[lo-d*pad,hi+d*pad]}function linear(a,b,c,d){return x=>c+(x-a)*(d-c)/(b-a)}function tickValues(lo,hi,n=5){return Array.from({length:n},(_,i)=>lo+(hi-lo)*i/(n-1))}function fmt(x,d=3){return`${x>=0?'+':''}${x.toFixed(d)}`}
function baseSvg(container,height=500,margin={top:24,right:30,bottom:55,left:90}){const width=960;const svg=svgEl('svg',{viewBox:`0 0 ${width} ${height}`,role:'img'});container.replaceChildren(svg);return{svg,width,height,margin,innerW:width-margin.left-margin.right,innerH:height-margin.top-margin.bottom}}
function line(svg,x1,y1,x2,y2,cls){svg.append(svgEl('line',{x1,y1,x2,y2,class:cls}))}function text(svg,x,y,value,cls,anchor='start'){const t=svgEl('text',{x,y,class:cls,'text-anchor':anchor});t.textContent=value;svg.append(t);return t}
function tooltip(container){let tip=container.querySelector('.chart-tooltip');if(!tip){tip=document.createElement('div');tip.className='chart-tooltip hidden';container.append(tip)}return tip}function showTip(container,event,html){const tip=tooltip(container);tip.innerHTML=html;tip.classList.remove('hidden');const box=container.getBoundingClientRect();tip.style.left=`${Math.min(event.clientX-box.left+12,box.width-tip.offsetWidth-8)}px`;tip.style.top=`${Math.max(8,event.clientY-box.top-tip.offsetHeight-10)}px`}function hideTip(container){tooltip(container).classList.add('hidden')}
function axes(ctx,xDomain,yDomain,xLabel,yLabel){const{xmin,xmax}=xDomain,{ymin,ymax}=yDomain;const{x,y}=ctx;for(const value of tickValues(ymin,ymax)){const py=y(value);line(ctx.svg,ctx.margin.left,py,ctx.width-ctx.margin.right,py,'gridline');text(ctx.svg,ctx.margin.left-9,py+3,value.toFixed(2),'axis','end')}for(const value of tickValues(xmin,xmax)){const px=x(value);text(ctx.svg,px,ctx.height-ctx.margin.bottom+20,value.toFixed(2),'axis','middle')}text(ctx.svg,ctx.margin.left+ctx.innerW/2,ctx.height-10,xLabel,'axis-title','middle');const label=text(ctx.svg,16,ctx.margin.top+ctx.innerH/2,yLabel,'axis-title','middle');label.setAttribute('transform',`rotate(-90 16 ${ctx.margin.top+ctx.innerH/2})`)}
function renderMainSummary(){const container=el('main-summary-chart'),data=REPORT.mainSummary,methods=[['mean_zett_bpb','ZeTT sampler 20k','#89949B','zett20'],['mean_zett40_bpb','ZeTT sampler 40k','#8657BC'],['mean_uniform_bpb','Broad Uniform 20k','#2F8FD0'],['mean_online_bpb','Online generation 20k','#36967B']].filter(m=>showZett20||m[3]!=='zett20'),keys=methods.map(m=>m[0]),names=methods.map(m=>m[1]),colors=methods.map(m=>m[2]),values=data.flatMap(r=>keys.map(k=>r[k])),ymin=Math.floor((Math.min(...values)-.012)*100)/100,ymax=Math.ceil((Math.max(...values)+.006)*100)/100,height=500,ctx=baseSvg(container,height,{top:25,right:24,bottom:105,left:72});ctx.y=linear(ymin,ymax,ctx.height-ctx.margin.bottom,ctx.margin.top);for(const value of tickValues(ymin,ymax)){const py=ctx.y(value);line(ctx.svg,ctx.margin.left,py,ctx.width-ctx.margin.right,py,'gridline');text(ctx.svg,ctx.margin.left-9,py+3,value.toFixed(2),'axis','end')}const short={'broad-source-mix':['Broad mix','<25%'],'mixed-source-mix':['Mixed','25–50%'],'skewed-source-mix':['Skewed','50–90%'],'single-source-mix':['Nearly single-source','≥90%']};const groupW=ctx.innerW/data.length,barStep=Math.min(39,groupW*.19),barW=barStep*.82,baseY=ctx.y(ymin);data.forEach((r,i)=>{const cx=ctx.margin.left+(i+.5)*groupW;keys.forEach((key,j)=>{const x=cx+(j-(keys.length-1)/2)*barStep-barW/2,y=ctx.y(r[key]),bar=svgEl('rect',{x,y,width:barW,height:baseY-y,fill:colors[j],rx:2});bar.addEventListener('pointerenter',e=>showTip(container,e,`<strong>${NAMES[r.group]}</strong>${names[j]}<br>Mean raw BPB <b>${r[key].toFixed(4)}</b><br>${r.count} tokenizers`));bar.addEventListener('pointermove',e=>showTip(container,e,tooltip(container).innerHTML));bar.addEventListener('pointerleave',()=>hideTip(container));ctx.svg.append(bar);text(ctx.svg,x+barW/2,y-6,r[key].toFixed(3),'bar-value','middle')});text(ctx.svg,cx,baseY+20,short[r.group][0],'bar-label','middle');text(ctx.svg,cx,baseY+34,short[r.group][1]+' largest source','axis','middle');text(ctx.svg,cx,baseY+50,`n=${r.count}`,'axis','middle')});const axis=text(ctx.svg,17,ctx.margin.top+ctx.innerH/2,'Mean raw transferred BPB · clipped scale · lower is better','axis-title','middle');axis.setAttribute('transform',`rotate(-90 17 ${ctx.margin.top+ctx.innerH/2})`);renderSeriesLegend('main-summary-legend',keys.map((key,j)=>({label:names[j],color:colors[j]})))}
function renderRawProperty(containerId,legendId,data,{rotate=false,values=true}={}){const container=el(containerId),methods=[['zett','ZeTT sampler 20k','#89949B','zett20'],['zett40','ZeTT sampler 40k','#8657BC'],['uniform','Broad Uniform 20k','#2F8FD0'],['online','Online generation 20k','#36967B']].filter(m=>showZett20||m[3]!=='zett20'),keys=methods.map(m=>m[0]),names=methods.map(m=>m[1]),colors=methods.map(m=>m[2]),all=data.flatMap(r=>keys.map(k=>r[k])),ymin=Math.floor((Math.min(...all)-.012)*100)/100,ymax=Math.ceil((Math.max(...all)+.006)*100)/100,height=500,ctx=baseSvg(container,height,{top:25,right:24,bottom:rotate?115:78,left:72});ctx.y=linear(ymin,ymax,ctx.height-ctx.margin.bottom,ctx.margin.top);for(const value of tickValues(ymin,ymax)){const py=ctx.y(value);line(ctx.svg,ctx.margin.left,py,ctx.width-ctx.margin.right,py,'gridline');text(ctx.svg,ctx.margin.left-9,py+3,value.toFixed(2),'axis','end')}const groupW=ctx.innerW/data.length,barStep=Math.min(34,groupW*.19),barW=barStep*.82,baseY=ctx.y(ymin);data.forEach((r,i)=>{const cx=ctx.margin.left+(i+.5)*groupW;keys.forEach((key,j)=>{const x=cx+(j-(keys.length-1)/2)*barStep-barW/2,y=ctx.y(r[key]),bar=svgEl('rect',{x,y,width:barW,height:baseY-y,fill:colors[j],rx:1});bar.addEventListener('pointerenter',e=>showTip(container,e,`<strong>${r.label}</strong>${names[j]}<br>Mean raw BPB <b>${r[key].toFixed(4)}</b><br>${r.count} tokenizers`));bar.addEventListener('pointermove',e=>showTip(container,e,tooltip(container).innerHTML));bar.addEventListener('pointerleave',()=>hideTip(container));ctx.svg.append(bar);if(values)text(ctx.svg,x+barW/2,y-5,r[key].toFixed(3),'bar-value','middle')});const label=text(ctx.svg,cx,baseY+20,r.label,'bar-label',rotate?'end':'middle');if(rotate)label.setAttribute('transform',`rotate(-28 ${cx} ${baseY+20})`);text(ctx.svg,cx,baseY+(rotate?58:36),`n=${r.count}`,'axis','middle')});const axis=text(ctx.svg,17,ctx.margin.top+ctx.innerH/2,'Mean raw transferred BPB · clipped scale · lower is better','axis-title','middle');axis.setAttribute('transform',`rotate(-90 17 ${ctx.margin.top+ctx.innerH/2})`);renderSeriesLegend(legendId,keys.map((key,j)=>({label:names[j],color:colors[j]})))}
function renderVocabScaling(){renderRawProperty('vocab-scaling-chart','vocab-scaling-legend',REPORT.vocabScaling,{rotate:true,values:false})}
function renderDistribution(){const container=el('distribution-chart'),rows=REPORT.rows,transitions=[...(showZett20?[['uniform_minus_zett_bpb','7 5','ZeTT → Uniform']]:[]),['end_to_end_bpb_change','','Uniform → Online']],all=rows.flatMap(r=>transitions.map(([key])=>r[key]));let[ymin,ymax]=extent(all,.06);const ctx=baseSvg(container,520,{top:24,right:30,bottom:55,left:78});ctx.x=linear(0,100,ctx.margin.left,ctx.width-ctx.margin.right);ctx.y=linear(ymin,ymax,ctx.height-ctx.margin.bottom,ctx.margin.top);axes(ctx,{xmin:0,xmax:100},{ymin,ymax},'Tokenizer percentile within concentration band','Later − earlier BPB');line(ctx.svg,ctx.margin.left,ctx.y(0),ctx.width-ctx.margin.right,ctx.y(0),'zero');for(const group of REPORT.groupOrder){const selected=rows.filter(r=>r.group===group);for(const[key,dash]of transitions){const values=selected.map(r=>r[key]).sort((a,b)=>a-b),d=values.map((v,i)=>`${i?'L':'M'}${ctx.x(i*100/(values.length-1||1))},${ctx.y(v)}`).join(' ');ctx.svg.append(svgEl('path',{d,class:'line',stroke:COLORS[group],'stroke-dasharray':dash}))}}renderSeriesLegend('distribution-transition-legend',transitions.map(([,dash,label])=>({label,color:'#555',line:true,dash:Boolean(dash)})));renderLegend('distribution-legend',true)}
function renderScatter(){const container=el('scatter-chart'),width=960,height=530,margin={top:28,right:24,bottom:58,left:58},gap=showZett20?66:0,panels=[...(showZett20?[{x:'zett_bpb',y:'uniform_bpb',xl:'ZeTT-sampler 20k BPB',yl:'Uniform-20k BPB',title:'Broad uniform training after ZeTT sampling'}]:[]),{x:'uniform_bpb',y:'online20_bpb',xl:'Uniform-20k BPB',yl:'Online-20k BPB',title:'Online curriculum after broad uniform training'}],panelW=(width-margin.left-margin.right-gap*(panels.length-1))/panels.length,valueKeys=[...new Set(panels.flatMap(p=>[p.x,p.y]))],values=REPORT.rows.flatMap(r=>valueKeys.map(k=>r[k])),[lo,hi]=extent(values,.03),svg=svgEl('svg',{viewBox:`0 0 ${width} ${height}`});container.replaceChildren(svg);panels.forEach((p,j)=>{const left=margin.left+j*(panelW+gap),bottom=height-margin.bottom,x=linear(lo,hi,left,left+panelW),y=linear(lo,hi,bottom,margin.top);for(const v of tickValues(lo,hi)){line(svg,left,y(v),left+panelW,y(v),'gridline');text(svg,left-7,y(v)+3,v.toFixed(2),'axis','end');text(svg,x(v),bottom+19,v.toFixed(2),'axis','middle')}line(svg,x(lo),y(lo),x(hi),y(hi),'diagonal');const same=text(svg,x(lo+(hi-lo)*.72),y(lo+(hi-lo)*.72)-6,'same BPB','axis','middle');same.setAttribute('transform',`rotate(-45 ${x(lo+(hi-lo)*.72)} ${y(lo+(hi-lo)*.72)-6})`);text(svg,left+panelW/2,16,p.title,'axis-title','middle');text(svg,left+panelW/2,height-8,p.xl,'axis-title','middle');const yl=text(svg,left-43,margin.top+(bottom-margin.top)/2,p.yl,'axis-title','middle');yl.setAttribute('transform',`rotate(-90 ${left-43} ${margin.top+(bottom-margin.top)/2})`);for(const r of REPORT.rows){const c=svgEl('circle',{cx:x(r[p.x]),cy:y(r[p.y]),r:2.7,fill:COLORS[r.group],class:'point','data-group':r.group}),zett=showZett20?`<br>ZeTT 20k ${r.zett_bpb.toFixed(4)}<br><b>Uniform − ZeTT ${fmt(r.uniform_minus_zett_bpb,4)}</b>`:'',tip=`<strong>${r.id}</strong>${NAMES[r.group]}<br>Largest source ${(100*r.max_source_share).toFixed(1)}% · ${r.dominant_bucket}<br>${r.pretokenizer} · ${Number(r.vocab_size).toLocaleString()} vocab${zett}<br>ZeTT 40k ${r.zett40_bpb.toFixed(4)}<br>Uniform ${r.uniform_bpb.toFixed(4)}<br>Online ${r.online20_bpb.toFixed(4)}<br><b>Online − Uniform ${fmt(r.end_to_end_bpb_change,4)}</b>`;c.addEventListener('pointerenter',e=>showTip(container,e,tip));c.addEventListener('pointermove',e=>showTip(container,e,tip));c.addEventListener('pointerleave',()=>hideTip(container));svg.append(c)}});renderLegend('scatter-legend',true,(group,on)=>{for(const p of container.querySelectorAll(`[data-group="${group}"]`))p.classList.toggle('hidden',!on)})}
function renderLegend(id,toggle,callback){const holder=el(id);holder.replaceChildren();for(const group of REPORT.groupOrder){const button=document.createElement(toggle?'button':'span');button.innerHTML=`<i class="swatch" style="background:${COLORS[group]}"></i>${NAMES[group]}`;if(toggle){let on=true;button.type='button';button.addEventListener('click',()=>{on=!on;button.classList.toggle('off',!on);callback?.(group,on)})}holder.append(button)}}
function renderSeriesLegend(id,items){const holder=el(id);holder.replaceChildren(...items.map(item=>{const span=document.createElement('span');span.className='legend-item';const mark=item.line?`<i class="line-swatch${item.dash?' dashed':''}" style="border-color:${item.color}"></i>`:`<i class="bar-swatch" style="background:${item.color}"></i>`;span.innerHTML=`${mark}${item.label}`;return span}))}
function horizontalGrouped(containerId,data,label,valueKeys,colors,xLabel){const container=el(containerId);const values=data.flatMap(r=>valueKeys.map(k=>r[k]));let[xmin,xmax]=extent([...values,0],.08);const height=Math.max(390,data.length*48+90);const ctx=baseSvg(container,height,{top:22,right:45,bottom:52,left:205});ctx.x=linear(xmin,xmax,ctx.margin.left,ctx.width-ctx.margin.right);const rowH=ctx.innerH/data.length;for(const value of tickValues(xmin,xmax)){const px=ctx.x(value);line(ctx.svg,px,ctx.margin.top,px,ctx.height-ctx.margin.bottom,'gridline');text(ctx.svg,px,ctx.height-ctx.margin.bottom+20,fmt(value,2),'axis','middle')}line(ctx.svg,ctx.x(0),ctx.margin.top,ctx.x(0),ctx.height-ctx.margin.bottom,'zero');data.forEach((r,i)=>{const cy=ctx.margin.top+(i+.5)*rowH;text(ctx.svg,ctx.margin.left-10,cy+3,label(r),'bar-label','end');valueKeys.forEach((key,j)=>{const y=cy+(j-(valueKeys.length-1)/2)*14-5;const x0=ctx.x(Math.min(0,r[key])),x1=ctx.x(Math.max(0,r[key]));ctx.svg.append(svgEl('rect',{x:x0,y,width:Math.max(1,x1-x0),height:10,fill:colors[j],rx:1}));text(ctx.svg,r[key]<0?x0-4:x1+4,y+8,fmt(r[key],3),'bar-value',r[key]<0?'end':'start')})});text(ctx.svg,ctx.margin.left+ctx.innerW/2,ctx.height-9,xLabel,'axis-title','middle')}
function renderFamilies(){const colors=['#89949B','#C34F61','#2F8FD0','#E78042'];horizontalGrouped('family-chart',REPORT.families,r=>`${r.algorithm.toUpperCase()} · ${r.pretokenizer} (n=${r.count})`,['uz_actual','uz_transfer','uo_actual','uo_transfer'],colors,'Later − earlier BPB · negative is better');renderSeriesLegend('family-legend',[{label:'Uniform − ZeTT · raw BPB',color:colors[0]},{label:'Uniform − ZeTT · transfer gap',color:colors[1]},{label:'Online − Uniform · raw BPB',color:colors[2]},{label:'Online − Uniform · transfer gap',color:colors[3]}])}
function renderVocab(){const colors=['#89949B','#C34F61','#2F8FD0','#E78042'];horizontalGrouped('vocab-chart',REPORT.vocabFamilies,r=>`${r.pretokenizer} vocab (n=${r.count})`,['uz_actual','uz_transfer','uo_actual','uo_transfer'],colors,'Later − earlier BPB · negative is better');renderSeriesLegend('vocab-legend',[{label:'Uniform − ZeTT · raw BPB',color:colors[0]},{label:'Uniform − ZeTT · transfer gap',color:colors[1]},{label:'Online − Uniform · raw BPB',color:colors[2]},{label:'Online − Uniform · transfer gap',color:colors[3]}])}
function renderNonUnigram(){const series=showZett20?[['uz_actual','Uniform − ZeTT · raw BPB','#89949B'],['uz_transfer','Uniform − ZeTT · transfer gap','#C34F61'],['uo_actual','Online − Uniform · raw BPB','#2F8FD0'],['uo_transfer','Online − Uniform · transfer gap','#E78042']]:[['uo_actual','Online − Uniform · raw BPB','#2F8FD0'],['uo_transfer','Online − Uniform · transfer gap','#E78042']];horizontalGrouped('nonunigram-chart',REPORT.nonUnigramFamilies,r=>`${r.algorithm.toUpperCase()} · ${r.pretokenizer} (n=${r.count})`,series.map(s=>s[0]),series.map(s=>s[2]),'Later − earlier BPB · negative is better');renderSeriesLegend('nonunigram-legend',series.map(([,label,color])=>({label,color})))}
function renderDecomposition(){const colors=['#2F8FD0','#E78042','#8657BC'];horizontalGrouped('decomposition-chart',REPORT.decomposition,r=>NAMES[r.group],['lm','hn','interaction'],colors,'Contribution to Online − Uniform BPB');renderSeriesLegend('decomposition-legend',[{label:'LM contribution',color:colors[0]},{label:'Hypernetwork contribution',color:colors[1]},{label:'LM × hypernetwork interaction',color:colors[2]}])}
function renderScores(){const container=el('score-chart'),data=REPORT.scoreRows,methods=[['zett','ZeTT sampler 20k','#89949B','zett20'],['zett40','ZeTT sampler 40k','#8657BC'],['uniform','Broad Uniform 20k','#2F8FD0'],['online','Online generation 20k','#36967B']].filter(m=>showZett20||m[3]!=='zett20'),keys=methods.map(m=>m[0]),names=methods.map(m=>m[1]),colors=methods.map(m=>m[2]),values=data.flatMap(r=>keys.map(k=>r[k])),xmin=Math.floor((Math.min(...values)-.004)*100)/100,xmax=Math.ceil((Math.max(...values)+.004)*100)/100,height=390,ctx=baseSvg(container,height,{top:24,right:52,bottom:52,left:180});ctx.x=linear(xmin,xmax,ctx.margin.left,ctx.width-ctx.margin.right);const rowH=ctx.innerH/data.length;for(const v of tickValues(xmin,xmax)){const px=ctx.x(v);line(ctx.svg,px,ctx.margin.top,px,ctx.height-ctx.margin.bottom,'gridline');text(ctx.svg,px,ctx.height-ctx.margin.bottom+20,v.toFixed(2),'axis','middle')}data.forEach((r,i)=>{const cy=ctx.margin.top+(i+.5)*rowH;text(ctx.svg,ctx.margin.left-10,cy+3,`${r.algorithm} · ${r.scores}`,'bar-label','end');keys.forEach((key,j)=>{const y=cy+(j-(keys.length-1)/2)*13-5,x0=ctx.x(xmin),x1=ctx.x(r[key]);ctx.svg.append(svgEl('rect',{x:x0,y,width:Math.max(1,x1-x0),height:9,fill:colors[j],rx:1}));text(ctx.svg,x1+4,y+8,r[key].toFixed(4),'bar-value')})});text(ctx.svg,ctx.margin.left+ctx.innerW/2,ctx.height-9,'Raw transferred BPB · lower is better','axis-title','middle');renderSeriesLegend('score-legend',keys.map((key,j)=>({label:names[j],color:colors[j]})))}
function mixtureName(id){if(id==='base64')return'Base · 64k';return id.replace('ood48-','').replace('code50','Code 50%').replace('papers25','Papers 25%').replace('math50','Math 50%').replace('qa25','QA 25%').replace('books25','Books 25%').replace('medical40','Medical 40%').replace('legal40','Legal 40%').replace('spanish35','Spanish 35%').replace('chinese35','Chinese 35%').replace('japanese35','Japanese 35%').replace('base','Base')+' · 48k'}
function renderFiveWay(){const poolKeys=new Set(['raw_bpb','regret','hardness']),container=el('fiveway-chart'),rows=REPORT.fiveWayRows,order=REPORT.fiveWayOrder.filter(key=>(showZett20||key!=='zett')&&(showPoolBaselines||!poolKeys.has(key))),names=REPORT.fiveWayNames,colorMap={zett:'#89949B',zett40:'#8657BC',uniform:'#2F8FD0',raw_bpb:'#C34F61',regret:'#E78042',hardness:'#D5A62C',online20:'#36967B'},colors=order.map(key=>colorMap[key]);const values=rows.flatMap(r=>order.map(k=>r[k])),ymin=Math.floor((Math.min(...values)-.005)*100)/100,ymax=Math.ceil((Math.max(...values)+.003)*100)/100;const height=610,ctx=baseSvg(container,height,{top:24,right:24,bottom:132,left:70});ctx.y=linear(ymin,ymax,ctx.height-ctx.margin.bottom,ctx.margin.top);for(const value of tickValues(ymin,ymax)){const py=ctx.y(value);line(ctx.svg,ctx.margin.left,py,ctx.width-ctx.margin.right,py,'gridline');text(ctx.svg,ctx.margin.left-9,py+3,value.toFixed(2),'axis','end')}const groupW=ctx.innerW/rows.length,barStep=groupW*.12,barW=barStep*.88,baseY=ctx.y(ymin);rows.forEach((r,i)=>{const cx=ctx.margin.left+(i+.5)*groupW,label=text(ctx.svg,cx,baseY+19,mixtureName(r.paired_bpe_id),'bar-label','end');label.setAttribute('transform',`rotate(-38 ${cx} ${baseY+19})`);order.forEach((key,j)=>{const x=cx+(j-(order.length-1)/2)*barStep-barW/2,y=ctx.y(r[key]),bar=svgEl('rect',{x,y,width:barW,height:baseY-y,fill:colors[j],rx:1});bar.addEventListener('pointerenter',e=>showTip(container,e,`<strong>${mixtureName(r.paired_bpe_id)}</strong>${names[key]}<br>Raw BPB <b>${r[key].toFixed(4)}</b><br>${r.id}`));bar.addEventListener('pointermove',e=>showTip(container,e,tooltip(container).innerHTML));bar.addEventListener('pointerleave',()=>hideTip(container));ctx.svg.append(bar)})});const axis=text(ctx.svg,17,ctx.margin.top+ctx.innerH/2,'Raw transferred BPB · clipped scale · lower is better','axis-title','middle');axis.setAttribute('transform',`rotate(-90 17 ${ctx.margin.top+ctx.innerH/2})`);const legend=el('fiveway-legend');legend.replaceChildren(...order.map((key,j)=>{const span=document.createElement('span');span.style.cssText='display:inline-flex;align-items:center;gap:6px';span.innerHTML=`<i class="swatch" style="display:inline-block;background:${colors[j]}"></i>${names[key]}`;return span}))}
function csvText(ds){const esc=v=>{const s=String(v??'');return/[",\n]/.test(s)?`"${s.replaceAll('"','""')}"`:s};return[ds.columns,...ds.rows].map(row=>row.map(esc).join(',')).join('\n')}function download(name,text,type='text/plain'){const a=document.createElement('a');a.href=URL.createObjectURL(new Blob([text],{type}));a.download=name;a.click();setTimeout(()=>URL.revokeObjectURL(a.href),1000)}
const drawer=el('drawer');const ui={title:el('drawer-title'),dataTab:el('data-tab'),codeTab:el('code-tab'),dataView:el('data-view'),codeView:el('code-view'),sheet:el('sheet'),table:el('source-table'),rows:el('row-count'),code:el('source-code'),note:el('code-note'),status:el('copy-status')};let item,opener;
function showData(){const ds=item.datasets[ui.sheet.value];const table=document.createElement('table');const tr=table.createTHead().insertRow();for(const name of ds.columns){const th=document.createElement('th');th.textContent=name;tr.append(th)}const body=table.createTBody();for(const values of ds.rows){const row=body.insertRow();for(const value of values){const cell=row.insertCell();cell.textContent=typeof value==='number'?Number(value).toPrecision(7):value}}ui.table.replaceChildren(table);syncZett20Tables(ui.table);syncPoolBaselineTables(ui.table);ui.rows.textContent=`${ds.rows.length.toLocaleString()} rows`;ui.status.textContent=''}function switchView(code){ui.dataView.hidden=code;ui.codeView.hidden=!code;ui.dataTab.setAttribute('aria-pressed',String(!code));ui.codeTab.setAttribute('aria-pressed',String(code));ui.status.textContent=''}function openDrawer(button){opener=button;item=RESOURCES[button.dataset.result];ui.title.textContent=item.title;ui.codeTab.textContent=item.kind==='figure'?'Plotting code':'Table code';ui.note.textContent=item.kind==='figure'?'Standalone Python with all plotted data built in. Run it to produce a PDF or pass another output filename.':'Standalone Python that writes the displayed table as CSV.';ui.code.value=item.code;ui.sheet.replaceChildren(...Object.keys(item.datasets).map(name=>new Option(name,name)));showData();switchView(false);drawer.showModal()}
for(const button of document.querySelectorAll('.inspect[data-result]'))button.addEventListener('click',()=>openDrawer(button));el('close-drawer').addEventListener('click',()=>drawer.close());drawer.addEventListener('close',()=>opener?.focus());ui.sheet.addEventListener('change',showData);ui.dataTab.addEventListener('click',()=>switchView(false));ui.codeTab.addEventListener('click',()=>switchView(true));el('download-csv').addEventListener('click',()=>download(`${ui.sheet.value.toLowerCase().replaceAll(/[^a-z0-9]+/g,'-')}.csv`,csvText(item.datasets[ui.sheet.value]),'text/csv'));el('download-code').addEventListener('click',()=>download('figure.py',item.code,'text/x-python'));el('copy-csv').addEventListener('click',async()=>{await navigator.clipboard.writeText(csvText(item.datasets[ui.sheet.value]));ui.status.textContent='CSV copied'});el('copy-code').addEventListener('click',async()=>{await navigator.clipboard.writeText(item.code);ui.status.textContent='Python copied'});
el('download-all-csv').addEventListener('click',()=>download('online20-vs-uniform20-tokenizers.csv',csvText(RESOURCES.scatter.datasets['Every tokenizer']),'text/csv'));el('download-summary').addEventListener('click',()=>download('online20-vs-uniform20-summary.json',JSON.stringify(REPORT.summary,null,2),'application/json'));
function renderAll(){renderMainSummary();renderRawProperty('vocab-scaling-chart','vocab-scaling-legend',REPORT.vocabScaling,{rotate:true,values:false});renderRawProperty('pretok-raw-chart','pretok-raw-legend',REPORT.pretokRaw);renderRawProperty('domain-raw-chart','domain-raw-legend',REPORT.domainRaw,{rotate:true,values:false});renderDistribution();renderScatter();renderDecomposition();renderNonUnigram();renderScores();renderFiveWay();syncZett20Tables();syncPoolBaselineTables()}
const zettToggle=el('show-zett20'),poolToggle=el('show-pool-baselines');zettToggle.checked=showZett20;poolToggle.checked=showPoolBaselines;zettToggle.addEventListener('change',()=>{showZett20=zettToggle.checked;localStorage.setItem(ZETT20_STORAGE,String(showZett20));renderAll()});poolToggle.addEventListener('change',()=>{showPoolBaselines=poolToggle.checked;localStorage.setItem(POOL_BASELINES_STORAGE,String(showPoolBaselines));renderAll()});window.addEventListener('storage',event=>{if(event.key===ZETT20_STORAGE){showZett20=event.newValue!=='false';zettToggle.checked=showZett20;renderAll()}if(event.key===POOL_BASELINES_STORAGE){showPoolBaselines=event.newValue!=='false';poolToggle.checked=showPoolBaselines;renderAll()}});renderAll();
'''


def build_html(summary: dict, dashboard: dict, final_policy: dict, score_fitting: dict,
               prior_zero: dict, five_way: dict, zett_extension: dict,
               zett40_extension: dict) -> str:
    dashboard = attach_zett40_endpoint(dashboard, zett40_extension)
    score_rows = score_diagnostic(score_fitting, zett_extension, zett40_extension)
    resources = build_resources(summary, dashboard, score_rows, five_way)
    main_rows = intrinsic_unigram_rows(dashboard["rows"])
    groups = summarize_unigram_groups(main_rows)
    pretok_raw = raw_property_groups(
        main_rows, lambda r: r["pretokenizer"], ("regex", "no-regex", "line256")
    )
    domain_raw = raw_property_groups(
        main_rows, lambda r: r["dominant_domain"],
        ("web", "wikipedia", "code", "papers", "math", "qa", "books", "medical", "legal"),
    )
    vocab_scaling = vocab_scaling_groups(main_rows)
    group_table = [
        (GROUP_NAMES[g["group"]], g["count"], g["mean_uniform_minus_zett"],
         g["mean_change"], g["mean_transfer_change"], f"{100*g['improved_fraction']:.1f}%")
        for g in groups
    ]
    unigram_families = endpoint_families(main_rows, {"unigram"})
    vocab_families = vocab_size_families(main_rows)
    nonunigram_families = endpoint_families(
        dashboard["rows"], {"bpe", "wordpiece"}, provenance="original-pool"
    )
    family_table = [(r["algorithm"].upper(), r["pretokenizer"], r["count"], r["uz_actual"],
                     r["uz_transfer"], r["uo_actual"], r["uo_transfer"])
                    for r in unigram_families]
    vocab_table = [(r["algorithm"].upper(), r["pretokenizer"], r["count"], r["uz_actual"],
                    r["uz_transfer"], r["uo_actual"], r["uo_transfer"])
                   for r in vocab_families]
    nonunigram_table = [(r["algorithm"].upper(), r["pretokenizer"], r["count"], r["uz_actual"],
                         r["uz_transfer"], r["uo_actual"], r["uo_transfer"])
                        for r in nonunigram_families]
    score_table = [(r["algorithm"], r["scores"], r["count"], r["zett"], r["zett40"], r["uniform"],
                    r["online"], r["zett_gap"], r["zett40_gap"], r["uniform_gap"], r["online_gap"])
                   for r in score_rows]
    ordered = sorted(main_rows, key=lambda row: row["end_to_end_bpb_change"])
    best = [(r["id"], GROUP_NAMES[r["group"]], PROVENANCE_NAMES[r["provenance"]],
             r["algorithm"], r["pretokenizer"], r["vocab_size"],
             r["zett_bpb"], r["uniform_bpb"], r["online20_bpb"],
             r["uniform_minus_zett_bpb"], r["end_to_end_bpb_change"]) for r in ordered[:12]]
    worst = [(r["id"], GROUP_NAMES[r["group"]], PROVENANCE_NAMES[r["provenance"]],
              r["algorithm"], r["pretokenizer"], r["vocab_size"],
              r["zett_bpb"], r["uniform_bpb"], r["online20_bpb"],
              r["uniform_minus_zett_bpb"], r["end_to_end_bpb_change"])
             for r in reversed(ordered[-12:])]
    final20 = next(row for row in final_policy["comparisons"] if row["endpoint"] == "online20" and row["baseline"] == "uniform20")
    broad = next(row for row in groups if row["group"] == "broad-source-mix")
    mixed = next(row for row in groups if row["group"] == "mixed-source-mix")
    skewed = next(row for row in groups if row["group"] == "skewed-source-mix")
    single = next(row for row in groups if row["group"] == "single-source-mix")
    canonical_delta = summary["canonical"]["online20_bpb"] - summary["canonical"]["uniform_bpb"]
    fast_rows = five_way_rows(five_way)
    fast_means = {label: statistics.mean(row[label] for row in fast_rows)
                  for label in five_way["model_order"]}
    best_fast = min(fast_means, key=fast_means.get)
    report_data = {
        "groupOrder": MAIN_GROUP_ORDER,
        "groupNames": GROUP_NAMES,
        "rows": main_rows,
        "mainSummary": [
            {"group": r["group"], "count": r["count"],
             "mean_zett_bpb": r["mean_zett_bpb"],
             "mean_zett40_bpb": r["mean_zett40_bpb"],
             "mean_uniform_bpb": r["mean_uniform_bpb"],
             "mean_online_bpb": r["mean_online_bpb"]}
            for r in groups
        ],
        "pretokRaw": pretok_raw,
        "domainRaw": domain_raw,
        "vocabScaling": vocab_scaling,
        "families": unigram_families,
        "vocabFamilies": vocab_families,
        "nonUnigramFamilies": nonunigram_families,
        "decomposition": [{"group": r["group"], "lm": r["lm"], "hn": r["hn"],
                           "interaction": r["interaction"]} for r in groups],
        "scoreRows": score_rows,
        "fiveWayRows": fast_rows,
        "fiveWayOrder": five_way["model_order"],
        "fiveWayNames": five_way["model_names"],
        "summary": summary,
    }
    group_html = visible_table(("Source-mixture concentration", "n", "Uniform − ZeTT BPB",
                                "Online − Uniform BPB", "Online − Uniform gap",
                                "Improved Online − Uniform"), group_table)
    main_summary_html = visible_table(
        ("Source-mixture concentration", "n", "ZeTT sampler 20k BPB", "ZeTT sampler 40k BPB", "Broad Uniform BPB",
         "Online generation BPB", "Uniform − ZeTT", "Online − Uniform"),
        [(GROUP_NAMES[g["group"]], g["count"], f'{g["mean_zett_bpb"]:.4f}',
          f'{g["mean_zett40_bpb"]:.4f}',
          f'{g["mean_uniform_bpb"]:.4f}', f'{g["mean_online_bpb"]:.4f}',
          g["mean_uniform_minus_zett"], g["mean_change"]) for g in groups],
    )
    raw_summary_headers = ("Property value", "n", "ZeTT sampler 20k BPB", "ZeTT sampler 40k BPB", "Broad Uniform BPB",
                           "Online generation BPB", "Uniform − ZeTT", "Online − Uniform")
    raw_summary_table = lambda records: visible_table(
        raw_summary_headers,
        [(r["label"], r["count"], f'{r["zett"]:.4f}', f'{r["zett40"]:.4f}', f'{r["uniform"]:.4f}',
          f'{r["online"]:.4f}', r["uniform_minus_zett"], r["online_minus_uniform"])
         for r in records],
    )
    pretok_raw_html = raw_summary_table(pretok_raw)
    domain_raw_html = raw_summary_table(domain_raw)
    pretok_raw_by_label = {row["label"]: row for row in pretok_raw}
    domain_raw_by_label = {row["label"]: row for row in domain_raw}
    vocab_scaling_html = visible_table(
        ("Vocabulary range", "n", "ZeTT sampler 20k BPB", "ZeTT sampler 40k BPB", "Broad Uniform BPB",
         "Online generation BPB", "Uniform − ZeTT", "Online − Uniform"),
        [(r["label"], r["count"], f'{r["zett"]:.4f}', f'{r["zett40"]:.4f}', f'{r["uniform"]:.4f}',
          f'{r["online"]:.4f}', r["uniform_minus_zett"], r["online_minus_uniform"])
         for r in vocab_scaling],
    )
    family_headers = ("Algorithm", "Splitting", "n", "Uniform − ZeTT BPB", "Uniform − ZeTT gap",
                      "Online − Uniform BPB", "Online − Uniform gap")
    family_html = visible_table(family_headers, family_table)
    vocab_html = visible_table(family_headers, vocab_table)
    pretok = {row["pretokenizer"]: row for row in unigram_families}
    vocab = {row["pretokenizer"]: row for row in vocab_families}
    nonunigram_html = visible_table(family_headers, nonunigram_table)
    score_html = visible_table(("Algorithm", "Token scores", "n", "ZeTT-20k BPB", "ZeTT-40k BPB", "Uniform BPB",
                                "Online BPB", "ZeTT-20k gap", "ZeTT-40k gap", "Uniform gap", "Online gap"),
                               score_table, signed_values=False)
    fiveway_html = visible_table(
        ("Mixture", "Vocab", *[five_way["model_names"][label] + " BPB"
                                for label in five_way["model_order"]]),
        [(r["paired_bpe_id"], r["vocab_size"],
          *[r[label] for label in five_way["model_order"]]) for r in fast_rows],
        signed_values=False,
    )
    top_headers = ("Tokenizer", "Source mixture", "Provenance", "Algorithm", "Splitting", "Vocab", "ZeTT BPB",
                   "Uniform BPB", "Online BPB", "Uniform − ZeTT", "Online − Uniform")
    best_html = visible_table(top_headers, best)
    worst_html = visible_table(top_headers, worst)
    css = CSS.replace("__FONT__", base64.b64encode(FONT.read_bytes()).decode())
    license_text = html.escape(FONT_LICENSE.read_text()) if FONT_LICENSE.is_file() else "Manrope is licensed under the SIL Open Font License 1.1."
    return f'''<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>ZeTT-20k/40k, Uniform-20k and Online-20k · AnyTok</title><style>{css}</style></head>
<body><main class="page"><header class="topline"><span>ANYTOK / END-TO-END COMPARISON</span><span>COMPLETE EVALUATION · 2026-12-07</span></header>
<section class="hero"><span class="kicker">Online adversarial curriculum</span><h1>Online training improves every Unigram tokenizer we tested.</h1>
<p class="lede">We compare four intact students: the ZeTT tokenizer sampler at 20k and 40k steps, our broad Uniform tokenizer pool at 20k, and online adversarial generation at 20k. The main results contain only Unigram tokenizers; BPE and WordPiece remain a separate token-score diagnostic.</p>
<span class="sign-note">Changes follow training order: Uniform − ZeTT, then Online − Uniform. Negative is better.</span>
<div class="hero-actions"><label class="method-toggle"><input id="show-zett20" type="checkbox" checked> Show ZeTT sampler 20k</label><a class="inspect" href="/reports/presentation-figures/">Presentation figures ↗</a><button id="download-all-csv" type="button">Download all 640 Unigram rows ↓</button><button id="download-summary" type="button">Download summary JSON ↓</button></div></section>
<dl class="summary"><div><dt>NEARLY SINGLE-SOURCE</dt><dd class="better">{signed(single['mean_change'])}</dd><small>Largest source ≥90% · n={single['count']}.</small></div><div><dt>SKEWED SOURCE MIX</dt><dd class="better">{signed(skewed['mean_change'])}</dd><small>Largest source 50–90% · n={skewed['count']}.</small></div><div><dt>MIXED SOURCE MIX</dt><dd class="better">{signed(mixed['mean_change'])}</dd><small>Largest source 25–50% · n={mixed['count']}.</small></div><div><dt>BROAD SOURCE MIX</dt><dd class="better">{signed(broad['mean_change'])}</dd><small>No source above 25% · n={broad['count']}.</small></div></dl>

<section class="section"><div class="section-heading"><span class="kicker">1 · Main result</span><h2>Performance changes with how concentrated the tokenizer’s training mixture is.</h2><p>Each tokenizer is assigned using one intrinsic property: the share of its largest training source. A source is one corpus-language bucket, such as Arabic web text, code, or English medical text. The bins do not use which policy generated the tokenizer or whether it appeared during training.</p></div>
<article class="result main-result"><div class="result-heading"><div><h3>ZeTT sampler at 20k and 40k, broad Uniform, and online generation</h3><p>Mean raw BPB across all 640 Unigram tokenizers. Lower is better.</p></div><button class="inspect" data-result="main_summary" type="button">Data &amp; code ↗</button></div><div id="main-summary-chart" class="chart"></div><div id="main-summary-legend" class="legend"></div>{main_summary_html}<div class="discussion"><p>The paired ZeTT bars show what another 20k steps of the original tokenizer-family sampler buy on exactly the same panel. Uniform improves over ZeTT-20k on broad and mixed tokenizers, but loses that advantage as the tokenizer becomes concentrated on one source.</p><p>Online is best in every concentration band. Its largest improvement over Uniform is on nearly single-source tokenizers ({signed(single['mean_change'])} BPB), but it also improves the broadest mixtures by {signed(broad['mean_change'])} BPB. This is the central result without using training provenance as an evaluation category.</p></div></article></section>

<section id="tokenizer-properties" class="section"><div class="section-heading"><span class="kicker">2 · Other tokenizer properties</span><h2>The same comparison viewed through vocabulary size, splitting rule and domain.</h2><p>Each plot regroups the same 640 Unigram tokenizers using only one tokenizer property. All three show raw BPB for the same four intact systems.</p></div>
<article class="result"><div class="result-heading"><div><h3>Scaling with tokenizer vocabulary size</h3><p>Fixed 12k-wide bins from 32k through 128k vocabulary. Counts appear beneath each bin.</p></div><button class="inspect" data-result="vocab_scaling" type="button">Data &amp; code ↗</button></div><div id="vocab-scaling-chart" class="chart"></div><div id="vocab-scaling-legend" class="legend"></div>{vocab_scaling_html}<div class="discussion"><p>Uniform is weakest at small vocabulary sizes: its mean BPB is {vocab_scaling[0]['uniform']:.4f} in the 32–43k bin, compared with {vocab_scaling[0]['zett']:.4f} for ZeTT. Its performance improves steadily as vocabulary size grows.</p><p>Online is almost flat across the full 32k–128k range: the eight bin means stay between {min(r['online'] for r in vocab_scaling):.4f} and {max(r['online'] for r in vocab_scaling):.4f}. The curriculum largely removes the small-vocabulary weakness rather than merely shifting it to larger vocabularies.</p></div></article>
<article class="result"><div class="result-heading"><div><h3>Raw BPB by splitting rule</h3><p>Regex, no-regex and line-256 tokenizers; each tokenizer appears exactly once.</p></div><button class="inspect" data-result="pretok_raw" type="button">Data &amp; code ↗</button></div><div id="pretok-raw-chart" class="chart"></div><div id="pretok-raw-legend" class="legend"></div>{pretok_raw_html}<div class="discussion"><p>Online is best under every splitting rule. Its largest advantage over Uniform is on no-regex tokenizers ({signed(pretok_raw_by_label['no-regex']['online_minus_uniform'])} BPB), but regex and line-256 also improve.</p><p>This matters because the concentration result is not simply a synonym for “the policy chose no-regex.” The improvement remains visible when the tokenizers are separated by pretokenization.</p></div></article>
<article class="result"><div class="result-heading"><div><h3>Raw BPB by dominant tokenizer-training domain</h3><p>The domain with the largest share in each tokenizer’s training mixture.</p></div><button class="inspect" data-result="domain_raw" type="button">Data &amp; code ↗</button></div><div id="domain-raw-chart" class="chart"></div><div id="domain-raw-legend" class="legend"></div>{domain_raw_html}<div class="discussion"><p>The largest Online-over-Uniform improvement is on web-dominant tokenizers ({signed(domain_raw_by_label['web']['online_minus_uniform'])} BPB), where Uniform has the clearest weakness. Online is also better in every other dominant-domain group.</p><p>Domain alone does not explain the whole effect: the non-web groups still improve, while source concentration and vocabulary size show separate trends.</p></div></article></section>

<section class="section"><div class="section-heading"><span class="kicker">3 · Breadth</span><h2>The improvement covers every tested Unigram tokenizer.</h2><p>Each curve sorts the individual tokenizer-level changes within one concentration band. This shows whether a mean improvement came from a small tail or from the whole distribution.</p></div>
<article class="result"><div class="result-heading"><div><h3>Signed BPB change within each source-concentration band</h3><p>Every line is identified below. Values below zero improved.</p></div><button class="inspect" data-result="distribution" type="button">Data &amp; code ↗</button></div><div id="distribution-chart" class="chart"></div><div class="legend-block"><span class="legend-title">Training transition</span><div id="distribution-transition-legend" class="legend"></div></div><div class="legend-block"><span class="legend-title">Tokenizer property</span><div id="distribution-legend" class="legend"></div></div>{group_html}<div class="discussion"><p>The concentration trend is not caused by one or two outliers. Every Online-minus-Uniform curve stays below zero: all 640 Unigram tokenizers improve.</p><p>The size of the gain changes smoothly with concentration, from {signed(broad['mean_change'])} BPB for broad mixtures to {signed(single['mean_change'])} BPB for nearly single-source tokenizers.</p></div></article></section>

<section class="section"><div class="section-heading"><span class="kicker">4 · Every tokenizer</span><h2>The result is visible before any averaging.</h2><p>The left panel shows ZeTT-20k to Uniform; the right shows Uniform to Online. Points below either diagonal improved at that stage. Hover for the tokenizer-level raw BPBs.</p></div>
<article class="result"><div class="result-heading"><div><h3>ZeTT, Uniform and Online on 640 Unigrams</h3><p>Every tokenizer uses the same 156 passages and 4,992 continuation tokens.</p></div><button class="inspect" data-result="scatter" type="button">Data &amp; code ↗</button></div><div id="scatter-chart" class="chart"></div><div id="scatter-legend" class="legend"></div><div class="discussion"><p>The paired panels separate what broad tokenizer coverage buys over the original ZeTT sampler from what the online curriculum adds afterward.</p><p>The Online canonical LM improves by {signed(canonical_delta)} BPB relative to Uniform. Transfer gaps remain reported separately in the downloadable table.</p></div></article></section>

<section class="section"><div class="section-heading"><span class="kicker">5 · Where did the change come from?</span><h2>The crossed checkpoints separate the LM from the hypernetwork.</h2><p>For every Unigram tokenizer, we also score the Online LM with the Uniform hypernetwork and the Uniform LM with the Online hypernetwork. These swaps separate the LM contribution, hypernetwork contribution and their interaction.</p></div>
<article class="result"><div class="result-heading"><div><h3>Mean contribution to Online-20k minus Uniform-20k BPB</h3><p>The three bars for a source-concentration band sum to its end-to-end change.</p></div><button class="inspect" data-result="decomposition" type="button">Data &amp; code ↗</button></div><div id="decomposition-chart" class="chart"></div><div id="decomposition-legend" class="legend"></div><div class="discussion"><p>On broad mixtures, most of the gain comes from the LM ({signed(broad['lm'])} BPB), while the hypernetwork contribution is slightly worse ({signed(broad['hn'])}).</p><p>On nearly single-source tokenizers, both parts improve substantially: {signed(single['lm'])} BPB from the LM and {signed(single['hn'])} from the hypernetwork. The online curriculum is therefore repairing both components where Uniform is weakest.</p></div></article></section>

<section class="section diagnostic"><div class="section-heading"><span class="kicker">Separate diagnostic · BPE and WordPiece</span><h2>Why do the non-Unigram results look so different?</h2><p>BPE and WordPiece are kept out of the main plots because they enter the hypernetwork through a different interface: unlike Unigram, they do not provide native token scores. The first two controls show the raw result and repair the missing score input. The final chart returns to Unigram and compares all seven saved students on the same deliberately skewed mixtures.</p></div>
<article class="result"><div class="result-heading"><div><h3>Raw BPE and WordPiece results</h3><p>Original-pool tokenizers, grouped by algorithm and splitting rule.</p></div><button class="inspect" data-result="nonunigram" type="button">Data &amp; code ↗</button></div><div id="nonunigram-chart" class="chart"></div><div id="nonunigram-legend" class="legend"></div>{nonunigram_html}<div class="discussion"><p>All six raw BPE and WordPiece groups regress. Regex splitting is worst, at roughly +0.172 BPB for both algorithms.</p><p>This is real behavior under the zero-score input used by the raw evaluation. It is not, by itself, evidence that the online checkpoint forgot how to transfer to these tokenizers.</p></div></article>
<article class="result"><div class="result-heading"><div><h3>Repairing the missing token-score input</h3><p>Absolute end-to-end BPB for all four students; 20 tokenizers per algorithm.</p></div><button class="inspect" data-result="scores" type="button">Data &amp; code ↗</button></div><div id="score-chart" class="chart"></div><div id="score-legend" class="legend"></div>{score_html}<div class="discussion"><p>The all-zero and fitted rows keep segmentation fixed and change only the token-score input. Showing raw BPB avoids hiding model quality inside a pairwise delta.</p><p>Every checkpoint uses its own jointly trained LM and hypernetwork throughout; no components are crossed in this diagnostic.</p></div></article>
<article class="result"><div class="result-heading"><div><h3>Seven saved students on the fast matched Unigrams</h3><p>Absolute raw BPB. Lower is better; these are not deltas or transfer gaps.</p></div><div class="result-actions"><label class="method-toggle"><input id="show-pool-baselines" type="checkbox" checked> Show pool-based curriculum baselines</label><button class="inspect" data-result="fiveway" type="button">Data &amp; code ↗</button></div></div><div id="fiveway-chart" class="chart"></div><div id="fiveway-legend" class="legend"></div>{fiveway_html}<div class="discussion"><p>Every group uses one fast Unigram tokenizer and the exact same 156 passages for all seven intact students. The only thing changing within a group is the jointly trained LM and hypernetwork checkpoint.</p><p>ZeTT-20k’s mean raw BPB is {fast_means['zett']:.4f}; ZeTT-40k is {fast_means['zett40']:.4f}; Uniform is {fast_means['uniform']:.4f}; Online is {fast_means['online20']:.4f}. The lowest mean across all seven methods is {five_way['model_names'][best_fast]}.</p></div></article></section>

<section class="section"><div class="section-heading"><span class="kicker">Concrete Unigram cases</span><h2>The gain ranges from modest to very large.</h2><p>The left table shows the largest improvements. The right shows the smallest improvements; even these remain below zero.</p></div><div class="two-column"><article class="result"><div class="result-heading"><h3>Largest improvements</h3><button class="inspect" data-result="best" type="button">Data &amp; code ↗</button></div>{best_html}</article><article class="result"><div class="result-heading"><h3>Smallest improvements</h3><button class="inspect" data-result="worst" type="button">Data &amp; code ↗</button></div>{worst_html}</article></div></section>

<section class="section"><div class="section-heading"><span class="kicker">Evaluation protocol</span><h2>What was scored?</h2><p>The presentation separates tokenizer families, but the underlying evaluation is unchanged and complete.</p></div><div class="protocol"><div><strong>640 main Unigram tokenizers</strong><span>340 original-pool, 100 seen online, 100 fresh final-policy, and 100 fresh initial-generator tokenizers.</span></div><div><strong>Intrinsic summary bins</strong><span>Every Unigram is grouped by the largest corpus-language share in its own tokenizer-training mixture. Run provenance never determines the bin.</span></div><div><strong>672 separate non-Unigram tokenizers</strong><span>660 original-pool BPE/WordPiece tokenizers plus twelve held-out BPEs.</span></div><div><strong>12 fast matched Unigrams</strong><span>Each uses its BPE partner’s exact consumed source prefixes, splitting rule and vocabulary target.</span></div><div><strong>Seven end-to-end students on the matched panel</strong><span>ZeTT at 20k and 40k, Uniform, raw-BPB REINFORCE, simple-regret REINFORCE, hardness predictor and online generation.</span></div><div><strong>Same scored text</strong><span>156 passages, 32 continuation tokens per passage, 4,992 continuation tokens and 14,429 continuation bytes per tokenizer.</span></div><div><strong>Two complete ZeTT extensions</strong><span>For both ZeTT-20k and ZeTT-40k: 1,312 main scores, 40 fitted-score diagnostics and twelve fast matched-Unigram scores. No hybrid ZeTT systems were evaluated.</span></div></div></section>

<section class="closing"><h2>What should we take away?</h2><p>Across all 640 Unigram tokenizers, the most important axis is source-mixture concentration. Broad Uniform training works well on broad mixtures but leaves a large weakness on highly concentrated tokenizers. Online generation repairs that weakness most strongly and still improves broad mixtures, every splitting rule and every vocabulary range. BPE and WordPiece remain a separate interface diagnostic because their token-score input is missing in the raw comparison.</p></section>
<footer>Generated from the complete saved evaluation on 2026-12-07. The page contains its plotted data and standalone plotting scripts. <details><summary>Font license</summary><pre>{license_text}</pre></details></footer>
</main>
<dialog id="drawer" aria-labelledby="drawer-title"><div class="drawer-inner"><header class="drawer-heading"><h2 id="drawer-title"></h2><button id="close-drawer" type="button">Close</button></header><div class="tabs"><button id="data-tab" type="button" aria-pressed="true">Data table</button><button id="code-tab" type="button" aria-pressed="false">Plotting code</button></div><div id="data-view" class="drawer-view"><label class="sheet-picker">Data sheet <select id="sheet"></select></label><div class="actions"><button id="copy-csv" type="button">Copy CSV</button><button id="download-csv" type="button">Download CSV</button><span id="row-count"></span></div><div id="source-table" class="table-scroll"></div></div><div id="code-view" class="drawer-view" hidden><p id="code-note"></p><div class="actions"><button id="copy-code" type="button">Copy Python</button><button id="download-code" type="button">Download .py</button></div><textarea id="source-code" readonly spellcheck="false"></textarea></div><p id="copy-status" aria-live="polite"></p></div></dialog>
<script id="report-data" type="application/json">{json_for_html(report_data)}</script><script id="resources" type="application/json">{json_for_html(resources)}</script><script>{JS}</script></body></html>'''


def write_readme(summary: dict) -> None:
    text = f"""# Online-20k versus Uniform-20k

Open `index.html` directly in a browser. It is one self-contained interactive file: it needs no server, network connection, or adjacent assets. The HTML embeds the Manrope font, figures, plotted data, complete tables, and standalone Python plotting code for each figure. Each plotting script also embeds Manrope, so copied scripts retain the report style without local font files.

## Evaluation coverage

- {summary['tokenizers']:,} tokenizers
- {summary['model_tokenizer_pairs']:,} crossed model/tokenizer pairs
- {summary['scored_continuation_tokens_per_tokenizer']:,} continuation tokens per tokenizer
- {summary['scored_continuation_bytes_per_tokenizer']:,} continuation bytes per tokenizer
- Frozen plan SHA-256: `{summary['plan_sha256']}`

The `data/` directory contains the machine-readable analysis. The `code/` directory contains the report builder and the evaluation-analysis script.
"""
    (OUTPUT / "README.md").write_text(text)


def copy_inputs(summary: dict, five_way: dict) -> None:
    data = OUTPUT / "data"
    code = OUTPUT / "code"
    figures = OUTPUT / "figures"
    for directory in (data, code, figures):
        directory.mkdir(parents=True, exist_ok=True)
    for name in ("summary.json", "dashboard.json", "tokenizers.csv", "groups.csv",
                 "original-pool-families.csv", "largest-improvements.csv",
                 "largest-regressions.csv", "domains.csv", "positions.csv"):
        shutil.copy2(ANALYSIS / name, data / name)
    shutil.copy2(FINAL_POLICY, data / "final-policy-summary.json")
    shutil.copy2(SCORE_FITTING, data / "score-fitting-summary.json")
    shutil.copy2(PRIOR_ZERO, data / "prior-zero-summary.json")
    shutil.copy2(FAST_UNIGRAM_FIVE_WAY, data / "fast-unigram-five-way.json")
    if ZETT_EXTENSION.is_file():
        shutil.copy2(ZETT_EXTENSION, data / "zett-end-to-end-extension.json")
    if ZETT40_EXTENSION.is_file():
        shutil.copy2(ZETT40_EXTENSION, data / "zett40-end-to-end-extension.json")
    shutil.copy2(ANALYSIS / "overview.png", figures / "overview.png")
    shutil.copy2(ANALYSIS / "overview.pdf", figures / "overview.pdf")
    # Regenerate the static matched-Unigram artifacts from the same seven-way
    # data embedded in the HTML; never carry forward the older five-way plot.
    plot_script = code / "plot_fast_unigram_five_way.py"
    plot_script.write_text(five_way_code(five_way))
    for suffix in ("pdf", "png"):
        subprocess.run(
            [sys.executable, str(plot_script), str(figures / f"fast_unigram_five_way.{suffix}")],
            check=True,
        )
    fast_rows = five_way_rows(five_way)
    fast_columns = ("id", "paired_bpe_id", "vocab_size", *five_way["model_order"])
    with (data / "fast_unigram_five_way.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(fast_columns)
        for row in fast_rows:
            writer.writerow([row[column] for column in fast_columns])
    shutil.copy2(Path(__file__), code / Path(__file__).name)
    shutil.copy2(ROOT / "scripts/analyze_online20_comparison.py", code / "analyze_online20_comparison.py")
    shutil.copy2(ROOT / "scripts/modal_eval_fast_unigram_five_way.py",
                 code / "modal_eval_fast_unigram_five_way.py")
    write_readme(summary)
    files = sorted(path for path in OUTPUT.rglob("*") if path.is_file() and path.name != "MANIFEST.sha256")
    lines = [f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {path.relative_to(OUTPUT)}" for path in files]
    (OUTPUT / "MANIFEST.sha256").write_text("\n".join(lines) + "\n")


def main() -> None:
    summary = read(ANALYSIS / "summary.json")
    dashboard = read(ANALYSIS / "dashboard.json")
    final_policy = read(FINAL_POLICY)
    score_fitting = read(SCORE_FITTING)
    prior_zero = read(PRIOR_ZERO)
    zett_extension = read(ZETT_EXTENSION)
    zett40_extension = read(ZETT40_EXTENSION)
    five_way = extend_fast_panel(read(FAST_UNIGRAM_FIVE_WAY), zett_extension["fast"],
                                 zett40_extension["fast"])
    OUTPUT.mkdir(parents=True, exist_ok=True)
    report = build_html(summary, dashboard, final_policy, score_fitting, prior_zero,
                        five_way, zett_extension, zett40_extension)
    (OUTPUT / "index.html").write_text(report)
    copy_inputs(summary, five_way)
    print(json.dumps({"report": str(OUTPUT / "index.html"), "bytes": len(report.encode()),
                      "tokenizers": summary["tokenizers"]}, indent=2))


if __name__ == "__main__":
    main()
