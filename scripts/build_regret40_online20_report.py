#!/usr/bin/env python3
"""Build the complete 20k/40k tokenizer-curriculum comparison report."""

from __future__ import annotations

import base64
import csv
import hashlib
import html
import json
import math
from pathlib import Path
import shutil
import statistics
import textwrap

import build_online20_vs_uniform20_report as base


ROOT = Path(__file__).resolve().parents[1]
BASE_ANALYSIS = ROOT / "modal_results/online20_comparison/analysis"
REGRET_ANALYSIS = ROOT / "modal_results/regret40_online20_eval/analysis"
ZETT_EXTENSION = ROOT / "modal_results/zett_online20_eval/analysis/summary.json"
ZETT40_EXTENSION = ROOT / "modal_results/zett40_online20_eval/analysis/summary.json"
REGRET_EXTENSION = REGRET_ANALYSIS / "summary.json"
UNIFORM40_EXTENSION = ROOT / "modal_results/uniform40_online20_eval/analysis/summary.json"
SCORE_FITTING = ROOT / "modal_results/unigramified_prior_rescue_online20/analysis/summary.json"
FAST_PANEL = ROOT / "modal_results/fast_unigram_five_way/eval-complete.json"
OUTPUT = ROOT / "reports/online20-vs-uniform20-regret40"

METHODS = (
    ("zett_bpb", "ZeTT sampler 20k", "zett", "#89949B"),
    ("zett40_bpb", "ZeTT sampler 40k", "zett40", "#8657BC"),
    ("uniform_bpb", "Broad Uniform 20k", "uniform", "#A8B8C0"),
    ("uniform40_bpb", "Broad Uniform 40k", "uniform40", "#2F8FD0"),
    ("regret40_bpb", "Regret RL 40k", "regret40", "#C34F61"),
    ("online20_bpb", "Online generation 20k", "online", "#36967B"),
)


def read(path: Path):
    return json.loads(path.read_text())


def json_for_html(value) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")


def signed(value: float, digits: int = 4) -> str:
    return f"{value:+.{digits}f}"


def property_groups(rows: list[dict], key, order: tuple[str, ...]) -> list[dict]:
    result = []
    for label in order:
        selected = [row for row in rows if key(row) == label]
        if not selected:
            continue
        item = {"label": label, "count": len(selected)}
        for field, _name, short, _color in METHODS:
            item[short] = statistics.mean(row[field] for row in selected)
        item["uniform40_minus_uniform"] = item["uniform40"] - item["uniform"]
        item["online_minus_uniform40"] = item["online"] - item["uniform40"]
        item["zett40_minus_zett"] = item["zett40"] - item["zett"]
        item["zett40_minus_uniform40"] = item["zett40"] - item["uniform40"]
        item["regret40_minus_uniform40"] = item["regret40"] - item["uniform40"]
        item["regret40_minus_online"] = item["regret40"] - item["online"]
        result.append(item)
    return result


def concentration_groups(rows: list[dict]) -> list[dict]:
    return property_groups(rows, lambda row: row["group"], base.MAIN_GROUP_ORDER)


def vocab_groups(rows: list[dict]) -> list[dict]:
    edges = (32_000, 44_000, 56_000, 68_000, 80_000, 92_000, 104_000, 116_000, 128_001)
    result = []
    for lower, upper in zip(edges, edges[1:]):
        selected = [row for row in rows if lower <= row["vocab_size"] < upper]
        label = f"{lower // 1000}–{(upper - 1) // 1000}k"
        item = {"label": label, "count": len(selected)}
        for field, _name, short, _color in METHODS:
            item[short] = statistics.mean(row[field] for row in selected)
        item["uniform40_minus_uniform"] = item["uniform40"] - item["uniform"]
        item["online_minus_uniform40"] = item["online"] - item["uniform40"]
        item["zett40_minus_zett"] = item["zett40"] - item["zett"]
        item["zett40_minus_uniform40"] = item["zett40"] - item["uniform40"]
        item["regret40_minus_uniform40"] = item["regret40"] - item["uniform40"]
        item["regret40_minus_online"] = item["regret40"] - item["online"]
        result.append(item)
    return result


def nonunigram_groups(rows: list[dict]) -> list[dict]:
    keys = sorted({(row["algorithm"], row["pretokenizer"]) for row in rows
                   if row["algorithm"] in {"bpe", "wordpiece"}
                   and row["group"] == "original-pool"})
    result = []
    for algorithm, pretokenizer in keys:
        selected = [row for row in rows if row["algorithm"] == algorithm
                    and row["pretokenizer"] == pretokenizer
                    and row["group"] == "original-pool"]
        item = {"label": f"{algorithm.upper()} · {pretokenizer}", "count": len(selected)}
        for field, _name, short, _color in METHODS:
            item[short] = statistics.mean(row[field] for row in selected)
        item["uniform40_minus_uniform"] = item["uniform40"] - item["uniform"]
        item["online_minus_uniform40"] = item["online"] - item["uniform40"]
        item["zett40_minus_zett"] = item["zett40"] - item["zett"]
        item["zett40_minus_uniform40"] = item["zett40"] - item["uniform40"]
        item["regret40_minus_uniform40"] = item["regret40"] - item["uniform40"]
        item["regret40_minus_online"] = item["regret40"] - item["online"]
        result.append(item)
    return result


def weighted(rows: list[dict], value) -> float:
    total = sum(float(row["sampling_weight"]) for row in rows)
    return sum(float(row["sampling_weight"]) * value(row) for row in rows) / total


def fitted_rows(score_fitting: dict, zett: dict, zett40: dict, uniform40: dict,
                regret: dict) -> list[dict]:
    names = {"pool-bpe": "BPE", "pool-wordpiece": "WordPiece"}
    endpoint_data = {}
    for label, extension in (("zett", zett), ("zett40", zett40),
                             ("uniform40", uniform40), ("regret40", regret)):
        main = {row["id"]: row["system"] for row in extension["main"]}
        fitted = extension["fitted"]["tokenizers"]
        endpoint_data[label] = (main, fitted)
    result = []
    for family in ("pool-bpe", "pool-wordpiece"):
        selected_zett = [row for row in endpoint_data["zett"][1] if row["family"] == family]
        selected_zett40 = [row for row in endpoint_data["zett40"][1] if row["family"] == family]
        selected_uniform40 = [row for row in endpoint_data["uniform40"][1]
                              if row["family"] == family]
        selected_regret = [row for row in endpoint_data["regret40"][1] if row["family"] == family]
        if (len(selected_zett) != 20 or len(selected_zett40) != 20
                or len(selected_uniform40) != 20 or len(selected_regret) != 20):
            raise ValueError(f"Incomplete fitted-score panel: {family}")
        existing = score_fitting["groups"][family]["substring-log-frequency"]
        for score_name, existing_field in (("all zero", "weighted_zero_bpb"),
                                             ("fitted token scores", "weighted_fitted_bpb")):
            item = {
                "label": f"{names[family]} · {score_name}",
                "count": 20,
                "uniform": existing["uniform"][existing_field],
                "online": existing["online20"][existing_field],
            }
            for label, selected in (("zett", selected_zett), ("zett40", selected_zett40),
                                    ("uniform40", selected_uniform40),
                                    ("regret40", selected_regret)):
                main = endpoint_data[label][0]
                item[label] = weighted(
                    selected,
                    (lambda row: main[row["id"]]["bpb"])
                    if score_name == "all zero" else (lambda row: row["system"]["bpb"]),
                )
            item["uniform40_minus_uniform"] = item["uniform40"] - item["uniform"]
            item["online_minus_uniform40"] = item["online"] - item["uniform40"]
            item["zett40_minus_zett"] = item["zett40"] - item["zett"]
            item["zett40_minus_uniform40"] = item["zett40"] - item["uniform40"]
            item["regret40_minus_uniform40"] = item["regret40"] - item["uniform40"]
            item["regret40_minus_online"] = item["regret40"] - item["online"]
            result.append(item)
    return result


def fast_panel(base_panel: dict, zett: dict, zett40: dict, uniform40: dict,
               regret: dict) -> tuple[list[dict], list[dict]]:
    panel = json.loads(json.dumps(base_panel))
    panel["model_names"]["uniform"] = "Broad Uniform 20k"
    panel["model_names"]["online20"] = "Online generation 20k"
    for extension in (zett, zett40, uniform40, regret):
        endpoint = extension["fast"]
        if len(endpoint.get("tokenizers", [])) != 12:
            raise ValueError(f"Incomplete fast matched-Unigram endpoint: {endpoint.get('model')}")
        panel["model_order"].append(endpoint["model"])
        panel["model_names"][endpoint["model"]] = endpoint["model_name"]
        panel["models"].append(endpoint)
    rows = base.five_way_rows(panel)
    labels = {
        "ood48-base": "Base 48k",
        "base64": "Base 64k",
        "ood48-books25": "Books 25%",
        "ood48-chinese35": "Chinese 35%",
        "ood48-code50": "Code 50%",
        "ood48-japanese35": "Japanese 35%",
        "ood48-legal40": "Legal 40%",
        "ood48-math50": "Math 50%",
        "ood48-medical40": "Medical 40%",
        "ood48-papers25": "Papers 25%",
        "ood48-qa25": "QA 25%",
        "ood48-spanish35": "Spanish 35%",
    }
    for row in rows:
        row["label"] = labels[row["paired_bpe_id"]]
        row["count"] = 1
    methods = [
        {"key": key, "name": panel["model_names"][key],
         "color": ("#C34F61" if key == "regret40" else
                   "#2F8FD0" if key == "uniform40" else
                   "#8657BC" if key == "zett40" else
                   "#89949B" if key == "zett" else
                   ["#E78042", "#8657BC", "#D09A2F", "#36967B", "#2F8FD0"][i % 5])}
        for i, key in enumerate(panel["model_order"])
    ]
    return rows, methods


def dataset(rows: list[dict]) -> dict:
    columns = list(rows[0])
    return {"columns": columns, "rows": [[row.get(column) for column in columns] for row in rows]}


def grouped_plot_code(title: str, rows: list[dict]) -> str:
    payload = [[row["label"], row["count"], *[row[short] for _f, _n, short, _c in METHODS]]
               for row in rows]
    return base.python_header(title) + f"\nDATA = {payload!r}\n" + textwrap.dedent(
        f'''\
        NAMES = {[name for _field, name, _short, _color in METHODS]!r}
        COLORS = {[color for _field, _name, _short, color in METHODS]!r}
        labels = [f"{{row[0]}}\\n(n={{row[1]}})" for row in DATA]
        x = np.arange(len(DATA)); width = .18
        values = [value for row in DATA for value in row[2:]]
        ymin = np.floor((min(values) - .012) * 100) / 100
        ymax = np.ceil((max(values) + .006) * 100) / 100
        fig, ax = plt.subplots(figsize=(10.2, 5.2), layout="constrained")
        for index, (name, color) in enumerate(zip(NAMES, COLORS)):
            offset = (index - (len(NAMES)-1)/2) * width
            ax.bar(x + offset, [row[index+2] for row in DATA], width,
                   color=color, label=name)
        ax.set(xticks=x, xticklabels=labels, ylim=(ymin, ymax),
               ylabel="Mean raw transferred BPB · clipped scale · lower is better")
        ax.tick_params(axis="x", rotation=24)
        ax.grid(axis="y", color=GRID, linewidth=.7)
        ax.legend(ncol=4)
        fig.savefig(OUTPUT)
        '''
    )


def scatter_code(rows: list[dict]) -> str:
    payload = [[row["group"], row["id"], row["uniform40_bpb"], row["online20_bpb"],
                row["regret40_bpb"]] for row in rows]
    return base.python_header("Plot Uniform-40k against Online-20k and Regret-RL-40k for every Unigram tokenizer.") + f"\nDATA = {payload!r}\n" + textwrap.dedent(
        f'''\
        NAMES = {base.GROUP_NAMES!r}
        ORDER = {base.MAIN_GROUP_ORDER!r}
        fig, axes = plt.subplots(1, 2, figsize=(12.4, 5.8), layout="constrained")
        values = [value for row in DATA for value in row[2:]]
        lo, hi = min(values), max(values)
        for ax, ycol, ylabel in ((axes[0], 3, "Online generation 20k BPB"),
                                 (axes[1], 4, "Regret RL 40k BPB")):
            ax.plot([lo, hi], [lo, hi], color=MUTED, linewidth=1)
            for group in ORDER:
                selected = [row for row in DATA if row[0] == group]
                ax.scatter([row[2] for row in selected], [row[ycol] for row in selected],
                           s=15, alpha=.65, color=COLORS[group], label=NAMES[group])
            ax.set(xlabel="Broad Uniform 40k BPB", ylabel=ylabel,
                   xlim=(lo,hi), ylim=(lo,hi), aspect="equal")
        axes[1].legend(fontsize=7)
        fig.savefig(OUTPUT)
        '''
    )


def distribution_code(rows: list[dict]) -> str:
    payload = [[row["group"], row["id"], row["uniform40_bpb"] - row["uniform_bpb"],
                row["online20_bpb"] - row["uniform40_bpb"],
                row["regret40_bpb"] - row["uniform40_bpb"],
                row["zett40_bpb"] - row["zett_bpb"]] for row in rows]
    return base.python_header("Plot the breadth of the four 20k-to-40k training continuations.") + f"\nDATA = {payload!r}\n" + textwrap.dedent(
        f'''\
        NAMES = {base.GROUP_NAMES!r}; ORDER = {base.MAIN_GROUP_ORDER!r}
        fig, ax = plt.subplots(figsize=(10.2, 5.2), layout="constrained")
        for group in ORDER:
            selected = [row for row in DATA if row[0] == group]
            for column, style, method in ((2, "-.", "Uniform 40k − 20k"),
                                           (3, "--", "Online 20k − Uniform 40k"),
                                           (4, "-", "Regret 40k − Uniform 40k"),
                                           (5, ":", "ZeTT 40k − ZeTT 20k")):
                values = np.sort([row[column] for row in selected])
                ax.plot(np.linspace(0,100,len(values)), values, color=COLORS[group],
                        linestyle=style, linewidth=2,
                        label=f"{{NAMES[group]}} · {{method}}")
        ax.axhline(0, color=ZERO, linewidth=1)
        ax.set(xlabel="Tokenizer percentile within concentration band",
               ylabel="Signed BPB change · negative is better")
        ax.grid(axis="y", color=GRID, linewidth=.7); ax.legend(ncol=2, fontsize=7)
        fig.savefig(OUTPUT)
        '''
    )


def fast_code(title: str, rows: list[dict], methods: list[dict], y_domain: tuple[float, float]) -> str:
    payload = [[row["label"], *[row[method["key"]] for method in methods]] for row in rows]
    return base.python_header(title) + f"\nDATA = {payload!r}\nMETHODS = {methods!r}\nY_DOMAIN = {y_domain!r}\n" + textwrap.dedent(
        '''\
        labels = [row[0] for row in DATA]
        x=np.arange(len(DATA)); width=min(.105, .78/len(METHODS))
        fig,ax=plt.subplots(figsize=(11.4,5.2),layout="constrained")
        for j,method in enumerate(METHODS):
            offset=(j-(len(METHODS)-1)/2)*width
            ax.bar(x+offset,[row[j+1] for row in DATA],width,color=method["color"],label=method["name"])
        ax.set(xticks=x,xticklabels=labels,ylim=Y_DOMAIN,ylabel="Raw BPB · clipped scale · lower is better")
        ax.tick_params(axis="x",rotation=30);ax.grid(axis="y",color=GRID,linewidth=.7);ax.legend(ncol=4)
        fig.savefig(OUTPUT)
        '''
    )


def table_html(rows: list[dict], columns: tuple[str, ...], signed_columns: set[str] | None = None) -> str:
    signed_columns = signed_columns or set()
    head = "".join(f"<th>{html.escape(column)}</th>" for column in columns)
    body = []
    for row in rows:
        cells = []
        for column in columns:
            value = row.get(column, "")
            if isinstance(value, float):
                shown = signed(value) if column in signed_columns else f"{value:.4f}"
                cls = "better" if column in signed_columns and value < 0 else "worse" if column in signed_columns and value > 0 else ""
            else:
                shown = html.escape(str(value)); cls = ""
            cells.append(f'<td class="{cls}">{shown}</td>')
        body.append("<tr>" + "".join(cells) + "</tr>")
    return f'<div class="table-scroll"><table><thead><tr>{head}</tr></thead><tbody>{"".join(body)}</tbody></table></div>'


def resource(title: str, rows: list[dict], code: str) -> dict:
    return {"title": title, "kind": "figure", "code": code, "datasets": {title: dataset(rows)}}


def build() -> str:
    dashboard = read(REGRET_ANALYSIS / "dashboard.json")
    zett = read(ZETT_EXTENSION)
    zett40 = read(ZETT40_EXTENSION)
    uniform40 = read(UNIFORM40_EXTENSION)
    regret = read(REGRET_EXTENSION)
    score_fitting = read(SCORE_FITTING)
    zett40_main = {row["id"]: row["system"] for row in zett40["main"]}
    uniform40_main = {row["id"]: row["system"] for row in uniform40["main"]}
    dashboard_ids = {row["id"] for row in dashboard["rows"]}
    if set(zett40_main) != dashboard_ids or set(uniform40_main) != dashboard_ids:
        raise ValueError("The 40k endpoints do not cover the same complete tokenizer panel")
    for row in dashboard["rows"]:
        score = zett40_main[row["id"]]
        row["zett40_bpb"] = score["bpb"]
        row["zett40_gap_bpb"] = score["gap_bpb"]
        score = uniform40_main[row["id"]]
        row["uniform40_bpb"] = score["bpb"]
        row["uniform40_gap_bpb"] = score["gap_bpb"]
    dashboard["canonical"]["zett40_bpb"] = zett40["canonical_bpb"]
    dashboard["canonical"]["uniform40_bpb"] = uniform40["canonical_bpb"]
    rows = base.intrinsic_unigram_rows(dashboard["rows"])
    if len(rows) != 640 or any(
            "regret40_bpb" not in row or "zett40_bpb" not in row
            or "uniform40_bpb" not in row for row in rows):
        raise ValueError("The complete 640-tokenizer 40k panels are unavailable")

    concentration = concentration_groups(rows)
    vocab = vocab_groups(rows)
    splitting = property_groups(rows, lambda row: row["pretokenizer"],
                                ("regex", "no-regex", "line256"))
    domains = property_groups(rows, lambda row: row["dominant_domain"],
                             ("web", "wikipedia", "code", "papers", "math", "qa", "books", "medical", "legal"))
    nonunigram = nonunigram_groups(dashboard["rows"])
    fitted = fitted_rows(score_fitting, zett, zett40, uniform40, regret)
    fast_rows, fast_methods = fast_panel(read(FAST_PANEL), zett, zett40, uniform40, regret)
    fast_by_id = {row["paired_bpe_id"]: row for row in fast_rows}
    base_language_ids = ("ood48-base", "base64", "ood48-chinese35",
                         "ood48-japanese35", "ood48-spanish35")
    domain_ids = ("ood48-books25", "ood48-code50", "ood48-legal40", "ood48-math50",
                  "ood48-medical40", "ood48-papers25", "ood48-qa25")
    fast_base_language = [fast_by_id[tokenizer_id] for tokenizer_id in base_language_ids]
    fast_domains = [fast_by_id[tokenizer_id] for tokenizer_id in domain_ids]
    fast_values = [row[method["key"]] for row in fast_rows for method in fast_methods]
    fast_span = max(fast_values) - min(fast_values)
    fast_y_domain = (
        math.floor((min(fast_values) - .05 * fast_span - .005) * 100) / 100,
        math.ceil((max(fast_values) + .05 * fast_span + .005) * 100) / 100,
    )

    methods_json = [{"field": field, "name": name, "key": short, "color": color}
                    for field, name, short, color in METHODS]
    report = {
        "methods": methods_json,
        "groupOrder": base.MAIN_GROUP_ORDER,
        "groupNames": base.GROUP_NAMES,
        "rows": rows,
        "concentration": concentration,
        "vocab": vocab,
        "splitting": splitting,
        "domains": domains,
        "nonunigram": nonunigram,
        "fitted": fitted,
        "fastBaseLanguage": fast_base_language,
        "fastDomains": fast_domains,
        "fastMethods": fast_methods,
        "fastYDomain": fast_y_domain,
        "canonical": dashboard["canonical"],
    }
    resources = {
        "concentration": resource("Source-mixture concentration", concentration,
                                  grouped_plot_code("Raw BPB by source-mixture concentration.", concentration)),
        "distribution": resource("Every Unigram", rows, distribution_code(rows)),
        "scatter": resource("Every Unigram", rows, scatter_code(rows)),
        "vocab": resource("Vocabulary size", vocab, grouped_plot_code("Raw BPB by vocabulary size.", vocab)),
        "splitting": resource("Splitting rule", splitting, grouped_plot_code("Raw BPB by splitting rule.", splitting)),
        "domains": resource("Dominant domain", domains, grouped_plot_code("Raw BPB by dominant domain.", domains)),
        "nonunigram": resource("Raw BPE and WordPiece", nonunigram,
                               grouped_plot_code("Raw BPE and WordPiece BPB.", nonunigram)),
        "fitted": resource("Token-score diagnostic", fitted,
                           grouped_plot_code("BPE and WordPiece token-score diagnostic.", fitted)),
        "fast-base-language": resource(
            "Fast matched Unigrams · base and language mixtures", fast_base_language,
            fast_code("Plot the base and language-mixture fast matched Unigrams.",
                      fast_base_language, fast_methods, fast_y_domain)),
        "fast-domains": resource(
            "Fast matched Unigrams · domain mixtures", fast_domains,
            fast_code("Plot the domain-mixture fast matched Unigrams.",
                      fast_domains, fast_methods, fast_y_domain)),
    }

    uniform_mean = statistics.mean(row["uniform_bpb"] for row in rows)
    uniform40_mean = statistics.mean(row["uniform40_bpb"] for row in rows)
    online_mean = statistics.mean(row["online20_bpb"] for row in rows)
    zett20_mean = statistics.mean(row["zett_bpb"] for row in rows)
    zett40_mean = statistics.mean(row["zett40_bpb"] for row in rows)
    regret_mean = statistics.mean(row["regret40_bpb"] for row in rows)
    uniform40_fraction = statistics.mean(row["uniform40_bpb"] < row["uniform_bpb"]
                                         for row in rows)
    regret_fraction = statistics.mean(row["regret40_bpb"] < row["uniform40_bpb"]
                                      for row in rows)
    online_fraction = statistics.mean(row["online20_bpb"] < row["uniform40_bpb"]
                                      for row in rows)
    regret_vs_online_fraction = statistics.mean(row["regret40_bpb"] < row["online20_bpb"] for row in rows)
    concentration_by = {row["label"]: row for row in concentration}
    splitting_by = {row["label"]: row for row in splitting}
    domain_by = {row["label"]: row for row in domains}
    fast_means = {
        method["key"]: statistics.mean(row[method["key"]] for row in fast_rows)
        for method in fast_methods
    }
    concentration_table = table_html(
        concentration,
        ("label", "count", "zett", "zett40", "uniform", "uniform40", "regret40",
         "online", "uniform40_minus_uniform", "zett40_minus_zett",
         "zett40_minus_uniform40", "regret40_minus_uniform40",
         "online_minus_uniform40", "regret40_minus_online"),
        {"uniform40_minus_uniform", "zett40_minus_zett", "zett40_minus_uniform40",
         "regret40_minus_uniform40", "online_minus_uniform40",
         "regret40_minus_online"},
    )
    property_table = lambda values: table_html(
        values, ("label", "count", "zett", "zett40", "uniform", "uniform40",
                 "regret40", "online", "uniform40_minus_uniform",
                 "zett40_minus_zett", "zett40_minus_uniform40",
                 "regret40_minus_uniform40", "online_minus_uniform40",
                 "regret40_minus_online"),
        {"uniform40_minus_uniform", "zett40_minus_zett", "zett40_minus_uniform40",
         "regret40_minus_uniform40", "online_minus_uniform40",
         "regret40_minus_online"},
    )
    canonical_rows = [{
        "Method": name,
        "Canonical BPB": dashboard["canonical"][f"{short}_bpb"]
        if f"{short}_bpb" in dashboard["canonical"] else dashboard["canonical"].get(
            "online20_bpb" if short == "online" else f"{short}_bpb"
        ),
    } for _field, name, short, _color in METHODS]
    canonical_html = table_html(canonical_rows, ("Method", "Canonical BPB"))
    cases = []
    for row in rows:
        cases.append({
            "Tokenizer": row["id"],
            "Source concentration": base.GROUP_NAMES[row["group"]],
            "Splitting": row["pretokenizer"],
            "Vocabulary": row["vocab_size"],
            "ZeTT 20k BPB": row["zett_bpb"],
            "ZeTT 40k BPB": row["zett40_bpb"],
            "ZeTT 40k − 20k": row["zett40_bpb"] - row["zett_bpb"],
            "Uniform 20k BPB": row["uniform_bpb"],
            "Uniform 40k BPB": row["uniform40_bpb"],
            "Uniform 40k − 20k": row["uniform40_bpb"] - row["uniform_bpb"],
            "Online BPB": row["online20_bpb"],
            "Regret 40k BPB": row["regret40_bpb"],
            "Regret − Uniform 40k": row["regret40_bpb"] - row["uniform40_bpb"],
            "Online − Uniform 40k": row["online20_bpb"] - row["uniform40_bpb"],
            "Regret − Online": row["regret40_bpb"] - row["online20_bpb"],
        })
    case_columns = ("Tokenizer", "Source concentration", "Splitting", "Vocabulary",
                    "ZeTT 20k BPB", "ZeTT 40k BPB", "ZeTT 40k − 20k",
                    "Uniform 20k BPB", "Uniform 40k BPB", "Uniform 40k − 20k",
                    "Online BPB", "Regret 40k BPB", "Regret − Uniform 40k",
                    "Online − Uniform 40k", "Regret − Online")
    strongest = sorted(cases, key=lambda row: row["Regret − Uniform 40k"])[:15]
    weakest = sorted(cases, key=lambda row: row["Regret − Uniform 40k"], reverse=True)[:15]
    strongest_html = table_html(strongest, case_columns,
                                {"ZeTT 40k − 20k", "Uniform 40k − 20k",
                                 "Regret − Uniform 40k", "Online − Uniform 40k",
                                 "Regret − Online"})
    weakest_html = table_html(weakest, case_columns,
                              {"ZeTT 40k − 20k", "Uniform 40k − 20k",
                               "Regret − Uniform 40k", "Online − Uniform 40k",
                               "Regret − Online"})

    font = base64.b64encode(base.FONT.read_bytes()).decode()
    css = base.CSS.replace("__FONT__", font)
    js = JS
    return f'''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>40k endpoints · AnyTok</title><style>{css}</style></head><body>
<main class="page"><header class="topline"><span>ANYTOK / SIX END-TO-END STUDENTS</span><span>THREE EXACT 1,364-SCORE EXTENSIONS · 2026-12-07</span></header>
<section class="hero"><span class="kicker">Complete 20k and 40k comparison</span><h1>What changed after another 20,000 updates?</h1><p class="lede">The report uses the same tokenizer panel and scored text for every endpoint. It now includes all three intact 40k students: ZeTT-sampler, Broad Uniform, and Regret RL. Online generation also ends after 40k total student updates: 20k broad-uniform updates followed by 20k online updates. No LM or hypernetwork components are mixed across runs.</p><span class="sign-note">Raw BPB: lower is better. Signed changes: negative means improvement.</span><div class="hero-actions"><label class="method-toggle"><input id="show-zett20" type="checkbox" checked> Show ZeTT sampler 20k</label><a class="inspect" href="/reports/presentation-figures/">Presentation figures ↗</a><button id="download-all">Download all 640 Unigrams as CSV</button></div></section>
<dl class="summary"><div><dt>UNIFORM 40K VS 20K</dt><dd class="better">{signed(uniform40_mean-uniform_mean)}</dd><small>{100*uniform40_fraction:.1f}% of the 640 Unigrams improved.</small></div><div><dt>ONLINE VS UNIFORM 40K</dt><dd class="{'better' if online_mean < uniform40_mean else 'worse'}">{signed(online_mean-uniform40_mean)}</dd><small>{100*online_fraction:.1f}% of tokenizers improved.</small></div><div><dt>POOL-RL VS UNIFORM 40K</dt><dd class="{'better' if regret_mean < uniform40_mean else 'worse'}">{signed(regret_mean-uniform40_mean)}</dd><small>{100*regret_fraction:.1f}% of tokenizers improved.</small></div><div><dt>EXACT 40K SCORES</dt><dd>3 × 1,364</dd><small>Each extension covers 1,312 main + 40 fitted-score + 12 matched-Unigram conditions.</small></div></dl>

<section class="section"><div class="section-heading"><span class="kicker">1 · Main result</span><h2>Six intact students, grouped by tokenizer source concentration.</h2><p>These bins use only the tokenizer's own training mixture. The same 640 Unigram tokenizers appear here as in the established report.</p></div><article class="result main-result"><div class="result-heading"><div><h3>Raw BPB by largest source share</h3><p>Clipped y-axis; lower is better.</p></div><button class="inspect" data-result="concentration">Data &amp; code ↗</button></div><div id="concentration-chart" class="chart"></div><div id="concentration-legend" class="legend"></div>{concentration_table}<div class="discussion"><p>Plain uniform continuation is a strong baseline: its overall Unigram mean changes by {signed(uniform40_mean-uniform_mean)} BPB from 20k to 40k and {100*uniform40_fraction:.1f}% of the 640 tokenizers improve. Continuing the original ZeTT sampler changes its mean by {signed(zett40_mean-zett20_mean)} BPB.</p><p>Against the step-matched Uniform-40k baseline, Online-RL changes broad, mixed, skewed, and nearly single-source mixtures by {signed(concentration_by['broad-source-mix']['online_minus_uniform40'])}, {signed(concentration_by['mixed-source-mix']['online_minus_uniform40'])}, {signed(concentration_by['skewed-source-mix']['online_minus_uniform40'])}, and {signed(concentration_by['single-source-mix']['online_minus_uniform40'])} BPB. Pool-RL changes the same four regimes by {signed(concentration_by['broad-source-mix']['regret40_minus_uniform40'])}, {signed(concentration_by['mixed-source-mix']['regret40_minus_uniform40'])}, {signed(concentration_by['skewed-source-mix']['regret40_minus_uniform40'])}, and {signed(concentration_by['single-source-mix']['regret40_minus_uniform40'])}.</p></div></article></section>

<section class="section"><div class="section-heading"><span class="kicker">2 · Breadth</span><h2>Is the change broad, or driven by a small tail?</h2><p>The curves include Uniform-40k minus Uniform-20k, Online-20k minus Uniform-40k, Pool-RL-40k minus Uniform-40k, and ZeTT-40k minus ZeTT-20k. Values below zero improved.</p></div><article class="result"><div class="result-heading"><div><h3>Signed changes for every Unigram</h3></div><button class="inspect" data-result="distribution">Data &amp; code ↗</button></div><div id="distribution-chart" class="chart"></div><div id="distribution-method-legend" class="legend"></div><div id="distribution-group-legend" class="legend"></div><div class="discussion"><p>This view separates the gain from simply training Uniform longer from the gain or loss caused by changing the curriculum. The horizontal zero line is the exact no-change threshold.</p></div></article></section>

<section class="section"><div class="section-heading"><span class="kicker">3 · Every tokenizer</span><h2>Uniform-40k versus Online-20k and Pool-RL-40k.</h2><p>All three students have 40k total updates. Points below the diagonal beat Uniform-40k. Hovering a point shows all six raw BPBs and the tokenizer's settings.</p></div><article class="result"><div class="result-heading"><div><h3>Paired raw-BPB scatter</h3></div><button class="inspect" data-result="scatter">Data &amp; code ↗</button></div><div id="scatter-chart" class="chart"></div><div id="scatter-legend" class="legend"></div></article></section>

<section class="section"><div class="section-heading"><span class="kicker">4 · Tokenizer properties</span><h2>Vocabulary size, splitting rule, and dominant domain.</h2><p>Each chart regroups the same Unigrams by one intrinsic tokenizer property.</p></div>
<article class="result"><div class="result-heading"><div><h3>Vocabulary-size bins</h3></div><button class="inspect" data-result="vocab">Data &amp; code ↗</button></div><div id="vocab-chart" class="chart"></div><div id="vocab-legend" class="legend"></div>{property_table(vocab)}</article>
<article class="result"><div class="result-heading"><div><h3>Splitting rule</h3></div><button class="inspect" data-result="splitting">Data &amp; code ↗</button></div><div id="splitting-chart" class="chart"></div><div id="splitting-legend" class="legend"></div>{property_table(splitting)}<div class="discussion"><p>Relative to Uniform-40k, Pool-RL changes regex, no-regex, and line-bounded Unigrams by {signed(splitting_by['regex']['regret40_minus_uniform40'])}, {signed(splitting_by['no-regex']['regret40_minus_uniform40'])}, and {signed(splitting_by['line256']['regret40_minus_uniform40'])} BPB. Online-RL changes the same groups by {signed(splitting_by['regex']['online_minus_uniform40'])}, {signed(splitting_by['no-regex']['online_minus_uniform40'])}, and {signed(splitting_by['line256']['online_minus_uniform40'])}.</p></div></article>
<article class="result"><div class="result-heading"><div><h3>Dominant tokenizer-training domain</h3></div><button class="inspect" data-result="domains">Data &amp; code ↗</button></div><div id="domains-chart" class="chart"></div><div id="domains-legend" class="legend"></div>{property_table(domains)}<div class="discussion"><p>The domain table reports the signed 40k-to-40k comparison directly. For the largest web-dominant group, Pool-RL is {signed(domain_by['web']['regret40_minus_uniform40'])} BPB relative to Uniform-40k and Online-RL is {signed(domain_by['web']['online_minus_uniform40'])}. Negative values are improvements.</p></div></article></section>

<section class="section diagnostic"><div class="section-heading"><span class="kicker">5 · Separate BPE and WordPiece diagnostic</span><h2>Raw zero-score inputs and the fitted-score repair.</h2><p>BPE and WordPiece do not provide the native token scores used by Unigram. They are therefore shown separately, both before and after fitting a compatible score vector.</p></div>
<article class="result"><div class="result-heading"><div><h3>Raw BPE and WordPiece</h3></div><button class="inspect" data-result="nonunigram">Data &amp; code ↗</button></div><div id="nonunigram-chart" class="chart"></div><div id="nonunigram-legend" class="legend"></div>{property_table(nonunigram)}<div class="discussion"><p>Uniform-40k improves every raw BPE/WordPiece family over Uniform-20k. Against that stronger baseline, Pool-RL ranges from {signed(min(row['regret40_minus_uniform40'] for row in nonunigram))} to {signed(max(row['regret40_minus_uniform40'] for row in nonunigram))} BPB across the six families. Online-RL remains much weaker here because BPE and WordPiece were outside its online generator's action space.</p></div></article>
<article class="result"><div class="result-heading"><div><h3>Missing token-score input diagnostic</h3></div><button class="inspect" data-result="fitted">Data &amp; code ↗</button></div><div id="fitted-chart" class="chart"></div><div id="fitted-legend" class="legend"></div>{property_table(fitted)}<div class="discussion"><p>Fitting the missing token-score input barely changes the ranking. Relative to Uniform-40k with fitted scores, Pool-RL changes BPE by {signed(fitted[1]['regret40_minus_uniform40'])} BPB and WordPiece by {signed(fitted[3]['regret40_minus_uniform40'])}. This isolates the curriculum comparison from the all-zero score interface.</p></div></article></section>

<section class="section"><div class="section-heading"><span class="kicker">6 · Common matched panel</span><h2>All saved training methods on twelve fast matched Unigrams.</h2><p>This adds both ZeTT 40k and Regret RL 40k to the exact matched panel used in the existing report. The tokenizers are split into two complementary plots so each comparison remains legible; both plots use exactly the same y-axis.</p><label class="method-toggle"><input id="show-pool-baselines" type="checkbox" checked> Show pool-based curriculum baselines</label></div>
<article class="result"><div class="result-heading"><div><h3>Base and language-skewed tokenizers</h3><p>Two base tokenizers and three language-mixture interventions.</p></div><button class="inspect" data-result="fast-base-language">Data &amp; code ↗</button></div><div id="fast-base-language-chart" class="chart"></div><div id="fast-base-language-legend" class="legend"></div></article>
<article class="result"><div class="result-heading"><div><h3>Domain-skewed tokenizers</h3><p>Seven matched interventions that increase one domain's tokenizer-training share.</p></div><button class="inspect" data-result="fast-domains">Data &amp; code ↗</button></div><div id="fast-domains-chart" class="chart"></div><div id="fast-domains-legend" class="legend"></div><div class="discussion"><p>Across all twelve matched Unigrams, Uniform improves from {fast_means['uniform']:.4f} BPB at 20k to {fast_means['uniform40']:.4f} at 40k. Pool-RL reaches {fast_means['regret40']:.4f}, while Online-RL reaches {fast_means['online20']:.4f}. This panel therefore shows whether the online advantage survives a stronger, step-matched uniform baseline.</p></div></article></section>

<section class="section"><div class="section-heading"><span class="kicker">7 · Concrete cases</span><h2>Where Pool-RL changes the most.</h2><p>The first table contains the fifteen largest improvements over Uniform-40k. The second contains the fifteen largest regressions. Negative values are improvements.</p></div><article class="result"><div class="result-heading"><div><h3>Largest Pool-RL gains over Uniform-40k</h3></div></div>{strongest_html}</article><article class="result"><div class="result-heading"><div><h3>Largest Pool-RL regressions relative to Uniform-40k</h3></div></div>{weakest_html}</article></section>

<section class="section"><div class="section-heading"><span class="kicker">Protocol</span><h2>What is directly comparable?</h2></div><div class="protocol"><div><strong>Same 1,312 main tokenizers</strong><span>640 Unigram and 672 separate BPE/WordPiece tokenizers.</span></div><div><strong>Same held-out text</strong><span>156 passages, 32 continuation tokens each: 4,992 tokens and 14,429 bytes per tokenizer.</span></div><div><strong>Six intact endpoints</strong><span>ZeTT-20k, ZeTT-40k, Uniform-20k, Uniform-40k, Online-20k and Regret-RL-40k each use their own jointly trained LM and hypernetwork.</span></div><div><strong>No hybrids</strong><span>No report row swaps LMs or hypernetworks across runs.</span></div><div><strong>Canonical BPB</strong>{canonical_html}</div><div><strong>Separate diagnostics</strong><span>All three 40k extensions cover the 40 fitted-score BPE/WordPiece conditions and twelve fast matched Unigrams.</span></div></div></section>
<footer>Generated from the complete saved evaluations. Every plot has a visible legend; every figure exposes its exact data and a standalone Python reproduction script.</footer></main>

<dialog id="drawer"><div class="drawer-inner"><header class="drawer-heading"><h2 id="drawer-title"></h2><button id="close-drawer">Close</button></header><div class="tabs"><button id="data-tab" aria-pressed="true">Data table</button><button id="code-tab" aria-pressed="false">Plotting code</button></div><div id="data-view" class="drawer-view"><div class="actions"><button id="copy-csv">Copy CSV</button><button id="download-csv">Download CSV</button><span id="row-count"></span></div><div id="source-table" class="table-scroll"></div></div><div id="code-view" class="drawer-view" hidden><div class="actions"><button id="copy-code">Copy Python</button><button id="download-code">Download .py</button></div><textarea id="source-code" readonly></textarea></div><p id="copy-status"></p></div></dialog>
<script id="report-data" type="application/json">{json_for_html(report)}</script><script id="resources" type="application/json">{json_for_html(resources)}</script><script>{js}</script></body></html>'''


JS = r'''
const REPORT=JSON.parse(document.getElementById('report-data').textContent),RESOURCES=JSON.parse(document.getElementById('resources').textContent),NS='http://www.w3.org/2000/svg';
const el=id=>document.getElementById(id),svgEl=(name,attrs={})=>{const node=document.createElementNS(NS,name);for(const[k,v]of Object.entries(attrs))node.setAttribute(k,v);return node};
const ZETT20_STORAGE='anytok-show-zett20';let showZett20=localStorage.getItem(ZETT20_STORAGE)!=='false';
const POOL_BASELINES_STORAGE='anytok-show-pool-baselines';let showPoolBaselines=localStorage.getItem(POOL_BASELINES_STORAGE)!=='false';
function zett20Column(label){const value=label.trim().toLowerCase();return value==='zett'||value==='zett bpb'||value==='zett gap'||value==='zett transfer gap'||value==='zett sampler bpb'||value.includes('zett sampler 20k')||value.includes('zett-20k')||value.includes('zett 20k')||value.includes('uniform − zett')||value.includes('zett40_minus_zett')||value.includes('zett 40k − 20k')}
function syncZett20Tables(root=document){for(const table of root.querySelectorAll('table')){const headers=[...table.querySelectorAll('thead th')];headers.forEach((header,index)=>{const hide=!showZett20&&zett20Column(header.textContent);for(const row of table.rows){row.cells[index]?.classList.toggle('hide-zett20',hide)}});for(const row of table.querySelectorAll('tbody tr')){const first=row.cells[0]?.textContent.trim().toLowerCase();row.classList.toggle('hide-zett20',!showZett20&&first==='zett sampler 20k')}}for(const node of document.querySelectorAll('.zett20-dependent'))node.classList.toggle('hide-zett20',!showZett20)}
function poolBaselineColumn(label){const value=label.trim().toLowerCase();return value==='raw_bpb'||value==='regret'||value==='hardness'||value.includes('reinforce · raw bpb')||value.includes('reinforce · simple regret')||value.includes('hardness predictor')}
function syncPoolBaselineTables(root=document){for(const table of root.querySelectorAll('table')){const headers=[...table.querySelectorAll('thead th')];headers.forEach((header,index)=>{const hide=!showPoolBaselines&&poolBaselineColumn(header.textContent);for(const row of table.rows)row.cells[index]?.classList.toggle('hide-pool-baseline',hide)})}}
function extent(v,p=.04){let lo=Math.min(...v),hi=Math.max(...v),d=hi-lo||1;return[lo-d*p,hi+d*p]}function scale(a,b,c,d){return x=>c+(x-a)*(d-c)/(b-a)}function ticks(a,b,n=5){return Array.from({length:n},(_,i)=>a+(b-a)*i/(n-1))}function fmt(x,d=4){return`${x>=0?'+':''}${x.toFixed(d)}`}
function baseSvg(container,height=500,margin={top:24,right:25,bottom:82,left:72}){const width=960,svg=svgEl('svg',{viewBox:`0 0 ${width} ${height}`});container.replaceChildren(svg);return{svg,width,height,margin,innerW:width-margin.left-margin.right,innerH:height-margin.top-margin.bottom}}
function text(svg,x,y,value,cls='axis',anchor='start'){const node=svgEl('text',{x,y,class:cls,'text-anchor':anchor});node.textContent=value;svg.append(node);return node}function line(svg,x1,y1,x2,y2,cls){svg.append(svgEl('line',{x1,y1,x2,y2,class:cls}))}
function tooltip(container){let tip=container.querySelector('.chart-tooltip');if(!tip){tip=document.createElement('div');tip.className='chart-tooltip hidden';container.append(tip)}return tip}function showTip(container,event,content){const tip=tooltip(container);tip.innerHTML=content;tip.classList.remove('hidden');const box=container.getBoundingClientRect();tip.style.left=`${Math.min(event.clientX-box.left+12,box.width-tip.offsetWidth-8)}px`;tip.style.top=`${Math.max(8,event.clientY-box.top-tip.offsetHeight-10)}px`}function hideTip(c){tooltip(c).classList.add('hidden')}
function legend(id,methods=REPORT.methods){const holder=el(id);holder.replaceChildren(...methods.map(m=>{const s=document.createElement('span');s.className='legend-item';s.innerHTML=`<i class="bar-swatch" style="background:${m.color}"></i>${m.name}`;return s}))}
function grouped(containerId,legendId,rows,methods=REPORT.methods,rotate=false,forcedDomain=null){methods=methods.filter(m=>showZett20||m.key!=='zett');const container=el(containerId),all=rows.flatMap(r=>methods.map(m=>r[m.key])),calculated=extent(all,.05),ymin=forcedDomain?forcedDomain[0]:Math.floor((calculated[0]-.005)*100)/100,ymax=forcedDomain?forcedDomain[1]:Math.ceil((calculated[1]+.005)*100)/100,ctx=baseSvg(container,510,{top:26,right:20,bottom:rotate?125:82,left:72}),y=scale(ymin,ymax,ctx.height-ctx.margin.bottom,ctx.margin.top);for(const v of ticks(ymin,ymax)){line(ctx.svg,ctx.margin.left,y(v),ctx.width-ctx.margin.right,y(v),'gridline');text(ctx.svg,ctx.margin.left-8,y(v)+3,v.toFixed(2),'axis','end')}const gw=ctx.innerW/rows.length,step=Math.min(36,gw/(methods.length+.8)),bw=step*.82,baseline=y(ymin);rows.forEach((r,i)=>{const cx=ctx.margin.left+(i+.5)*gw;methods.forEach((m,j)=>{const x=cx+(j-(methods.length-1)/2)*step-bw/2,py=y(r[m.key]),bar=svgEl('rect',{x,y:py,width:bw,height:baseline-py,fill:m.color,rx:1});bar.onpointerenter=e=>showTip(container,e,`<strong>${r.label}</strong>${m.name}<br>Raw BPB <b>${r[m.key].toFixed(4)}</b><br>n=${r.count}`);bar.onpointermove=e=>showTip(container,e,tooltip(container).innerHTML);bar.onpointerleave=()=>hideTip(container);ctx.svg.append(bar)});const label=text(ctx.svg,cx,baseline+20,r.label,'bar-label',rotate?'end':'middle');if(rotate)label.setAttribute('transform',`rotate(-30 ${cx} ${baseline+20})`);text(ctx.svg,cx,baseline+(rotate?62:36),`n=${r.count}`,'axis','middle')});const yl=text(ctx.svg,16,ctx.margin.top+ctx.innerH/2,'Mean raw BPB · clipped scale · lower is better','axis-title','middle');yl.setAttribute('transform',`rotate(-90 16 ${ctx.margin.top+ctx.innerH/2})`);legend(legendId,methods)}
function groupLegend(id){const holder=el(id),colors={'broad-source-mix':'#2F8FD0','mixed-source-mix':'#36967B','skewed-source-mix':'#E78042','single-source-mix':'#8657BC'};holder.replaceChildren(...REPORT.groupOrder.map(g=>{const s=document.createElement('span');s.className='legend-item';s.innerHTML=`<i class="bar-swatch" style="background:${colors[g]}"></i>${REPORT.groupNames[g]}`;return s}))}
function renderDistribution(){const container=el('distribution-chart'),transitions=[['uniform40_bpb','uniform_bpb','9 4 2 4','Uniform 40k − 20k'],['online20_bpb','uniform40_bpb','7 5','Online 20k − Uniform 40k'],['regret40_bpb','uniform40_bpb','','Regret 40k − Uniform 40k'],...(showZett20?[['zett40_bpb','zett_bpb','2 4','ZeTT 40k − ZeTT 20k']]:[])],values=REPORT.rows.flatMap(r=>transitions.map(([field,reference])=>r[field]-r[reference])),[lo,hi]=extent([...values,0],.06),ctx=baseSvg(container,520,{top:25,right:25,bottom:58,left:78}),x=scale(0,100,ctx.margin.left,ctx.width-ctx.margin.right),y=scale(lo,hi,ctx.height-ctx.margin.bottom,ctx.margin.top),colors={'broad-source-mix':'#2F8FD0','mixed-source-mix':'#36967B','skewed-source-mix':'#E78042','single-source-mix':'#8657BC'};for(const v of ticks(lo,hi)){line(ctx.svg,ctx.margin.left,y(v),ctx.width-ctx.margin.right,y(v),'gridline');text(ctx.svg,ctx.margin.left-8,y(v)+3,v.toFixed(2),'axis','end')}line(ctx.svg,ctx.margin.left,y(0),ctx.width-ctx.margin.right,y(0),'zero');for(const g of REPORT.groupOrder){const selected=REPORT.rows.filter(r=>r.group===g);for(const[field,reference,dash]of transitions){const vals=selected.map(r=>r[field]-r[reference]).sort((a,b)=>a-b),d=vals.map((v,i)=>`${i?'L':'M'}${x(100*i/(vals.length-1))},${y(v)}`).join(' ');ctx.svg.append(svgEl('path',{d,class:'line',stroke:colors[g],'stroke-dasharray':dash}))}}text(ctx.svg,ctx.margin.left+ctx.innerW/2,ctx.height-10,'Tokenizer percentile within concentration band','axis-title','middle');const yl=text(ctx.svg,16,ctx.margin.top+ctx.innerH/2,'Signed BPB change · negative is better','axis-title','middle');yl.setAttribute('transform',`rotate(-90 16 ${ctx.margin.top+ctx.innerH/2})`);const ml=el('distribution-method-legend');ml.replaceChildren(...transitions.map(([, ,dash,label])=>{const span=document.createElement('span');span.className='legend-item';span.innerHTML=`<i class="line-swatch${dash?' dashed':''}" style="border-color:#555;${dash==='2 4'?'border-style:dotted':''}"></i>${label}`;return span}));groupLegend('distribution-group-legend')}
function renderScatter(){const container=el('scatter-chart'),width=960,height=520,margin={top:28,right:20,bottom:58,left:58},gap=66,pw=(width-margin.left-margin.right-gap)/2,valueKeys=['uniform_bpb','uniform40_bpb','online20_bpb','regret40_bpb','zett40_bpb',...(showZett20?['zett_bpb']:[])],values=REPORT.rows.flatMap(r=>valueKeys.map(k=>r[k])),[lo,hi]=extent(values,.03),svg=svgEl('svg',{viewBox:`0 0 ${width} ${height}`}),panels=[['online20_bpb','Online generation 20k'],['regret40_bpb','Regret RL 40k']],colors={'broad-source-mix':'#2F8FD0','mixed-source-mix':'#36967B','skewed-source-mix':'#E78042','single-source-mix':'#8657BC'};container.replaceChildren(svg);panels.forEach(([field,name],j)=>{const left=margin.left+j*(pw+gap),bottom=height-margin.bottom,x=scale(lo,hi,left,left+pw),y=scale(lo,hi,bottom,margin.top);for(const v of ticks(lo,hi)){line(svg,left,y(v),left+pw,y(v),'gridline');text(svg,left-7,y(v)+3,v.toFixed(2),'axis','end');text(svg,x(v),bottom+19,v.toFixed(2),'axis','middle')}line(svg,x(lo),y(lo),x(hi),y(hi),'diagonal');text(svg,left+pw/2,16,`${name} versus Uniform 40k`,'axis-title','middle');text(svg,left+pw/2,height-8,'Broad Uniform 40k BPB','axis-title','middle');const yl=text(svg,left-42,margin.top+(bottom-margin.top)/2,`${name} BPB`,'axis-title','middle');yl.setAttribute('transform',`rotate(-90 ${left-42} ${margin.top+(bottom-margin.top)/2})`);for(const r of REPORT.rows){const c=svgEl('circle',{cx:x(r.uniform40_bpb),cy:y(r[field]),r:2.7,fill:colors[r.group],class:'point'}),zett=showZett20?`<br>ZeTT 20k ${r.zett_bpb.toFixed(4)}<br><b>ZeTT 40k − 20k ${fmt(r.zett40_bpb-r.zett_bpb)}</b>`:'',tip=`<strong>${r.id}</strong>${REPORT.groupNames[r.group]}<br>${r.pretokenizer} · ${Number(r.vocab_size).toLocaleString()} vocab${zett}<br>ZeTT 40k ${r.zett40_bpb.toFixed(4)}<br>Uniform 20k ${r.uniform_bpb.toFixed(4)}<br>Uniform 40k ${r.uniform40_bpb.toFixed(4)}<br>Regret 40k ${r.regret40_bpb.toFixed(4)}<br>Online 20k ${r.online20_bpb.toFixed(4)}<br><b>${name} − Uniform 40k ${fmt(r[field]-r.uniform40_bpb)}</b>`;c.onpointerenter=e=>showTip(container,e,tip);c.onpointermove=e=>showTip(container,e,tip);c.onpointerleave=()=>hideTip(container);svg.append(c)}});groupLegend('scatter-legend')}
function renderFast(){const poolKeys=new Set(['raw_bpb','regret','hardness']),methods=REPORT.fastMethods.filter(m=>showPoolBaselines||!poolKeys.has(m.key));grouped('fast-base-language-chart','fast-base-language-legend',REPORT.fastBaseLanguage,methods,true,REPORT.fastYDomain);grouped('fast-domains-chart','fast-domains-legend',REPORT.fastDomains,methods,true,REPORT.fastYDomain)}
function csv(ds){const esc=v=>{const s=String(v??'');return/[",\n]/.test(s)?`"${s.replaceAll('"','""')}"`:s};return[ds.columns,...ds.rows].map(r=>r.map(esc).join(',')).join('\n')}function download(name,text,type='text/plain'){const a=document.createElement('a');a.href=URL.createObjectURL(new Blob([text],{type}));a.download=name;a.click();setTimeout(()=>URL.revokeObjectURL(a.href),1000)}
const drawer=el('drawer'),title=el('drawer-title'),dataView=el('data-view'),codeView=el('code-view'),table=el('source-table'),source=el('source-code'),status=el('copy-status'),dataTab=el('data-tab'),codeTab=el('code-tab');let active;
function showData(){const ds=Object.values(active.datasets)[0],node=document.createElement('table'),hr=node.createTHead().insertRow();for(const c of ds.columns){const th=document.createElement('th');th.textContent=c;hr.append(th)}const body=node.createTBody();for(const values of ds.rows){const row=body.insertRow();for(const value of values){row.insertCell().textContent=typeof value==='number'?Number(value).toPrecision(7):value}}table.replaceChildren(node);syncZett20Tables(table);syncPoolBaselineTables(table);el('row-count').textContent=`${ds.rows.length} rows`}function mode(code){dataView.hidden=code;codeView.hidden=!code;dataTab.setAttribute('aria-pressed',String(!code));codeTab.setAttribute('aria-pressed',String(code))}
for(const button of document.querySelectorAll('.inspect'))button.onclick=()=>{active=RESOURCES[button.dataset.result];title.textContent=active.title;source.value=active.code;showData();mode(false);drawer.showModal()};el('close-drawer').onclick=()=>drawer.close();dataTab.onclick=()=>mode(false);codeTab.onclick=()=>mode(true);el('copy-csv').onclick=async()=>{await navigator.clipboard.writeText(csv(Object.values(active.datasets)[0]));status.textContent='CSV copied'};el('download-csv').onclick=()=>download('figure-data.csv',csv(Object.values(active.datasets)[0]),'text/csv');el('copy-code').onclick=async()=>{await navigator.clipboard.writeText(active.code);status.textContent='Python copied'};el('download-code').onclick=()=>download('figure.py',active.code,'text/x-python');el('download-all').onclick=()=>download('regret40-unigrams.csv',csv(RESOURCES.scatter.datasets['Every Unigram']),'text/csv');
function renderAll(){grouped('concentration-chart','concentration-legend',REPORT.concentration);renderDistribution();renderScatter();grouped('vocab-chart','vocab-legend',REPORT.vocab,REPORT.methods,true);grouped('splitting-chart','splitting-legend',REPORT.splitting);grouped('domains-chart','domains-legend',REPORT.domains,REPORT.methods,true);grouped('nonunigram-chart','nonunigram-legend',REPORT.nonunigram,REPORT.methods,true);grouped('fitted-chart','fitted-legend',REPORT.fitted,REPORT.methods,true);renderFast();syncZett20Tables();syncPoolBaselineTables()}
const zettToggle=el('show-zett20'),poolToggle=el('show-pool-baselines');zettToggle.checked=showZett20;poolToggle.checked=showPoolBaselines;zettToggle.addEventListener('change',()=>{showZett20=zettToggle.checked;localStorage.setItem(ZETT20_STORAGE,String(showZett20));renderAll()});poolToggle.addEventListener('change',()=>{showPoolBaselines=poolToggle.checked;localStorage.setItem(POOL_BASELINES_STORAGE,String(showPoolBaselines));renderAll()});window.addEventListener('storage',event=>{if(event.key===ZETT20_STORAGE){showZett20=event.newValue!=='false';zettToggle.checked=showZett20;renderAll()}if(event.key===POOL_BASELINES_STORAGE){showPoolBaselines=event.newValue!=='false';poolToggle.checked=showPoolBaselines;renderAll()}});renderAll();
'''


def write_outputs() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    text = build()
    (OUTPUT / "index.html").write_text(text)
    data = OUTPUT / "data"
    code = OUTPUT / "code"
    data.mkdir(exist_ok=True); code.mkdir(exist_ok=True)
    for source, name in (
        (REGRET_ANALYSIS / "dashboard.json", "dashboard.json"),
        (REGRET_EXTENSION, "regret40-end-to-end-extension.json"),
        (ZETT_EXTENSION, "zett-end-to-end-extension.json"),
        (ZETT40_EXTENSION, "zett40-end-to-end-extension.json"),
        (UNIFORM40_EXTENSION, "uniform40-end-to-end-extension.json"),
        (SCORE_FITTING, "score-fitting-summary.json"),
        (FAST_PANEL, "fast-unigram-panel.json"),
    ):
        shutil.copy2(source, data / name)
    shutil.copy2(Path(__file__), code / Path(__file__).name)
    files = sorted(path for path in OUTPUT.rglob("*") if path.is_file() and path.name != "MANIFEST.sha256")
    (OUTPUT / "MANIFEST.sha256").write_text("\n".join(
        f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {path.relative_to(OUTPUT)}" for path in files
    ) + "\n")
    print(json.dumps({"report": str(OUTPUT / "index.html"), "bytes": len(text.encode()),
                      "unigram_tokenizers": 640}, indent=2))


if __name__ == "__main__":
    write_outputs()
