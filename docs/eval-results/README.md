---
pretty_name: AnyTok evaluation results
tags:
  - tokenization
  - language-modeling
  - reinforcement-learning
  - evaluation
---

# AnyTok evaluation results

This is the score bundle behind the current AnyTok 20k/40k comparison report. It contains the exact per-tokenizer scores and tokenizer metadata used to compare ZeTT sampling, broad uniform sampling, pool-based regret RL, and online tokenizer generation.

The main panel contains 1,312 tokenizers. Every model-tokenizer pair uses the same 156 passages and scores the same 32-token continuation from each passage: 4,992 continuation tokens and 14,429 continuation bytes in total. The bundle also contains the fitted-token-score diagnostic and the 12 fast-matched Unigram tokenizers.

The separate `pool-trajectories` directory contains the checkpoint-by-checkpoint evaluation of the original 1,000-tokenizer pool. It covers 172 checkpoints across Uniform, simple-regret RL, the hardness predictor, and raw-BPB RL. Start with `pool-trajectories/export/scores.csv.gz`; it is one tidy table with one row per checkpoint and tokenizer. See `pool-trajectories/README.md` for the exact coverage and plotting commands.

## Open the reports

Download the dataset:

```bash
hf download cminst/anytok-eval-results \
  --repo-type dataset \
  --local-dir anytok-eval-results
```

Then serve the directory:

```bash
cd anytok-eval-results
python3 -m http.server 8000
```

Open these pages:

- Full interactive report: <http://localhost:8000/reports/online20-vs-uniform20-regret40/>
- Presentation figures: <http://localhost:8000/reports/presentation-figures/>

The full report is self-contained. Each figure has a **Data & code** button. It shows the exact table behind the plot and a standalone Python script that recreates it. You can copy either one directly, or download the CSV and Python files. The Python file includes the plotting style and font, so it does not depend on the AnyTok repository.

## Rebuild the complete pages

The report builders live in the [AnyTok repository](https://github.com/qingy1337/anytok/tree/zett-modal-20k):

- `scripts/build_regret40_online20_report.py` builds the full interactive report.
- `scripts/build_presentation_figures.py` builds the presentation page.
- `scripts/build_online20_vs_uniform20_report.py` contains their shared plotting helpers and style.

In an AnyTok checkout, install the downloaded data into the original experiment paths:

```bash
python3 scripts/install_eval_results_bundle.py /path/to/anytok-eval-results
```

Then rebuild both pages:

```bash
python3 scripts/build_regret40_online20_report.py
python3 scripts/build_presentation_figures.py
```

The outputs appear in:

```text
reports/online20-vs-uniform20-regret40/index.html
reports/presentation-figures/index.html
```

## Bundle layout

```text
reports/
├── online20-vs-uniform20-regret40/
│   ├── index.html
│   ├── MANIFEST.sha256
│   ├── code/
│   │   └── build_regret40_online20_report.py
│   └── data/
│       ├── dashboard.json
│       ├── regret40-end-to-end-extension.json
│       ├── uniform40-end-to-end-extension.json
│       ├── zett-end-to-end-extension.json
│       ├── zett40-end-to-end-extension.json
│       ├── score-fitting-summary.json
│       └── fast-unigram-panel.json
└── presentation-figures/
    └── index.html
pool-trajectories/
├── README.md
├── export/
│   ├── explorer.json
│   └── scores.csv.gz
└── source/
    ├── base/
    ├── raw-bpb/
    └── regret-continuation/
```

`dashboard.json` contains the common 1,312-tokenizer panel and the 20k endpoint scores. The four endpoint-extension files add the complete 40k and ZeTT comparisons. The other two JSON files contain the fitted-score and fast-matched-Unigram panels.

Verify the published report data before using it:

```bash
cd reports/online20-vs-uniform20-regret40
sha256sum -c MANIFEST.sha256
```

The bundle contains the scores required by the current reports. Model checkpoints remain in their original Hugging Face repositories.
