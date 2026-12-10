# Paper figures

This folder contains the self-contained plotting scripts for the paper figures. The canonical exports use the AnyTok repository style: Manrope typography, one stable color per method, light grids, direct scientific labels, and figures sized at their final ICML print width.

## Build

Install `numpy`, `matplotlib`, and `fonttools`, then run:

```bash
python -B -E -s paper_figures/make_all.py --style repo
```

The command writes PDF, SVG, and 300 dpi PNG versions to `paper_figures/out/repo_style/`. Data figures also write tidy CSV files beside the graphics. The PDF is the paper-ready artifact; the SVG and CSV make later editing straightforward.

## Exact inputs

The endpoint and trajectory figures verify their inputs before drawing them.

- `fig_results_by_property.py`, `fig_online_vs_uniform.py`, and `fig_matched_tokenizers.py` read the pinned public dataset `cminst/anytok-eval-results` at revision `dc285d2037804a902a9404103ac36dc6e63a7aaa`.
- `fig_pool_heldout.py` reads the same dataset at revision `b3b7d331bc7e17a42e5ba381de1164068512ab5b`.
- `fig_curriculum.py` reads the completed Online-RL update table in `reports/online-tokenizer-regret-20k/`.
- `fig_selector_collapse.py` reads the public Raw-BPB RL event log from `Dekiofsa/RLtokenizers`, checks the selection counts against the saved Raw-BPB RL policy, and reads the Regret RL continuation log.
- `fig_regret_pilot.py` reads `modal_results/paired_pilot/analysis.json`, the exact 52-run specialist-tuning analysis produced by that pilot.
- The three `fig_overview_*.py` files are method diagrams and need no experimental data.

Fetch the two public evaluation bundles with:

```bash
hf download cminst/anytok-eval-results --repo-type dataset \
  --revision dc285d2037804a902a9404103ac36dc6e63a7aaa \
  --local-dir modal_results/archive/2026-11-scratch/b5e42a0f-paper-figures/eval-results-dc285d2

hf download cminst/anytok-eval-results --repo-type dataset \
  --revision b3b7d331bc7e17a42e5ba381de1164068512ab5b \
  --local-dir modal_results/archive/2026-11-scratch/b5e42a0f-paper-figures/eval-results-b3b7d33

hf download Dekiofsa/RLtokenizers raw-bpb-rl-20k/events.jsonl \
  --local-dir modal_results/archive/2026-11-scratch/7b43dee0-log-analysis/source
```

Every score-based script contains assertions against the published report values. These are intentional: if an input revision, grouping, or scoring protocol changes, figure generation should fail instead of quietly drawing a different experiment.
