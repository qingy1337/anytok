# Full-pool checkpoint trajectories

This directory contains the held-out evaluation of the original 1,000-tokenizer pool across training. Every checkpoint uses the same 156 passages, 4,992 scored continuation tokens, and 14,429 continuation bytes per tokenizer. The canonical baseline is scored separately at each checkpoint.

## What is here

| Method | Checkpoints | Coverage |
| --- | ---: | --- |
| Uniform | 40 | Every 500 steps from 500 through 20,000 |
| Simple-regret RL | 41 | 500 through 8,000, two saved intermediate checkpoints, then every 500 steps from 9,000 through 20,000 |
| Hardness predictor | 49 | Every 500 steps from 500 through 20,000, plus nine saved intermediate checkpoints |
| Raw-BPB RL | 42 | Step 0, every 500 steps through 20,000, and step 16,409 |

The simple-regret 8,500 checkpoint is the only missing regular 500-step point. The hardness-predictor trajectory is complete through 20,000.

The easiest input for a new graph is:

```text
export/scores.csv.gz
```

It has 172,000 rows: one for each of 172 checkpoints and 1,000 tokenizers. The columns are:

```text
rank, checkpoint, tokenizer, algorithm, pretokenizer, vocab,
canonical_bpb, transferred_bpb, gap_bpb, scoring_platform, canonical_file
```

`export/explorer.json` stores the same trajectories in the compact format used by the AnyTok dashboard.

## Recreate the existing plots

Use the checked-in plotting script from the [AnyTok repository](https://github.com/qingy1337/anytok/tree/zett-modal-20k):

```bash
python3 plotting_scripts/plot_rift_pool_sweep.py \
  --input /path/to/anytok-eval-results/pool-trajectories/source/base \
  --raw-bpb-import /path/to/anytok-eval-results/pool-trajectories/source/raw-bpb \
  --regret-continuation /path/to/anytok-eval-results/pool-trajectories/source/regret-continuation \
  --output plots
```

This validates the frozen panel, every checkpoint receipt, all 1,000 tokenizer IDs, and the paired canonical BPB before producing the plots and exports.

## Export checksums

```text
2ac8ec26e45e0761f5ad5dd791f588b0241427af00973a0755cd6f2dae65ce1a  explorer.json
4d801ecc94234c6aac53150c6d96103d8fc80be20400bb97dcd482dc694f4d65  scores.csv.gz
```
