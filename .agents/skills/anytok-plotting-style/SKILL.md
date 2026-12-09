---
name: anytok-plotting-style
description: Create or revise AnyTok research plots, dashboard charts, and figure-heavy reports using the project's established visual language and scientific labeling conventions. Use for plotting scripts, paper or presentation figures, interactive evaluation charts, and visual reviews of experiment results.
---

# AnyTok plotting style

Use this visual language for AnyTok research figures, dashboard charts, and
figure-heavy reports. The goal is not merely to make a plot look polished. A
reader should understand, within a few seconds, what is being compared, what
the metric means, which direction is better, and what the important result is.

This file is self-contained. Do not rely on a reader having seen another report
or knowing the experiment's internal names.

## Start with the claim

Before writing plotting code, state the figure's job in one plain sentence.
Examples:

- "Compare the four training methods on tokenizer source concentration."
- "Show whether Online-RL improves many tokenizers or only a few outliers."
- "Show how the policy's selected reward changes during training."
- "Compare the same tokenizer under two model checkpoints."

Then write down the plotted quantity in equally explicit terms:

- raw BPB;
- transferred BPB minus canonical BPB;
- Online-RL BPB minus Uniform BPB;
- fraction of tokenizers with a change at or below a threshold;
- selection probability;
- seconds per training step.

Never begin with a chart type and search for a claim afterward. If the plotted
quantity cannot be named in one line, the figure is not ready to build.

## Preserve the experiment before styling it

Visual polish must not blur experimental fidelity.

- Use the complete agreed evaluation set and scoring protocol. Do not silently
  substitute a subset, a cheaper sample, a different continuation length, or a
  different checkpoint.
- Verify row identity and coverage before aggregating. Check tokenizer IDs,
  checkpoint steps, document IDs, scored bytes, token counts, and missing
  values where those fields exist.
- Put the evaluation unit in the figure or caption: number of tokenizers,
  passages, continuation tokens, seeds, or checkpoints as appropriate.
- If methods were evaluated on paired examples, preserve the pairing in the
  calculation and uncertainty estimate.
- Distinguish a training statistic from a held-out evaluation. A reward seen by
  a changing teacher and student is not a frozen ranking of tokenizers.
- Distinguish raw performance from a transfer penalty. Do not put both in one
  panel unless their definitions and roles are immediately clear.

If a figure uses a selected panel rather than the full population, say how the
panel was selected. Do not let styling imply population-wide coverage.

## Typography

Manrope is the project font. The tracked font file is:

```text
monitoring/web/Manrope.ttf
```

Use Manrope for titles, axes, legends, annotations, tables, and dashboard UI.
For a standalone artifact, embed the font when practical. If the font file is
unavailable, use `DejaVu Sans` for Matplotlib or the system sans-serif stack in
HTML; do not fail an otherwise valid analysis solely because of the font.

The hierarchy should be obvious but compact:

- figure or section title: bold or semibold, largest text;
- one-line subtitle or protocol note: regular, muted;
- panel titles: semibold, shorter than a sentence;
- axis titles: medium or semibold;
- tick labels and legends: regular;
- direct values: medium or semibold, but smaller than panel titles.

For a two-column paper figure, start near these Matplotlib sizes and adjust for
the final physical size rather than the monitor preview:

```python
font.size       = 8.5
axes.titlesize  = 10
axes.labelsize  = 9
xtick.labelsize = 8
ytick.labelsize = 8
legend.fontsize = 8
```

For slide or dashboard figures, increase labels relative to the plotting area.
Do not scale the entire canvas and all text down together. When a figure feels
too sparse, first reduce unused plot area, margins, or aspect ratio; preserve
readable text.

Avoid uppercase everywhere. Small uppercase kickers are acceptable in HTML
reports, but scientific labels and titles should use sentence case.

## Color system

Use color consistently across a report. A method must not change color from
one panel to the next.

### Main four-method comparison

These are the canonical presentation names and colors:

| Method | Color | Role |
|---|---:|---|
| ZeTT sampler | `#A6AAAC` | quiet neutral baseline |
| Uniform | `#8EA4B0` | cool blue-gray baseline |
| Pool-RL | `#B6927D` | warm clay comparison |
| Online-RL | `#237A57` | saturated green focus method |

In grouped comparisons, place Online-RL at the right. Keep the other methods in
one fixed order throughout the artifact. The established order in the current
presentation figures is ZeTT sampler, Uniform, Pool-RL, Online-RL.

The baselines are quieter, but they must still be easy to distinguish. Do not
mute every series until the plot becomes gray soup. Online-RL receives the
strongest saturation and, for line charts, may also receive a slightly heavier
stroke.

### General categorical palette

For experiments that do not use the four-method comparison, use a small subset
of this palette:

| Color | Hex | Typical use |
|---|---:|---|
| Blue | `#2F8FD0` | primary comparison or baseline |
| Orange | `#E78042` | contrasting method or condition |
| Green | `#36967B` | improvement or a second primary series |
| Purple | `#8657BC` | checkpoint or additional method |
| Rose | `#C34F61` | warning, regression, or final category |

Do not use all five simply because they exist. Use the fewest colors needed to
decode the plot. Avoid neon colors, rainbow palettes, and low-contrast pastel
sets.

### Neutrals and semantic colors

Recommended neutrals:

```text
Primary ink        #30332F  or #263038
Secondary text     #747974  or #68727A
Axis/spine         #BFC3BD
Grid               #EFF0ED
Very light grid    #F3F4F1
Page background    #F7F7F5
Panel background   #FFFFFF
```

For signed differences, green may indicate improvement and a restrained warm
red may indicate regression. Never rely on color alone: include a zero line,
signed tick labels, values, or textual direction. In this project, when plotting
`method BPB - baseline BPB`, negative values are improvements. Keep that sign;
do not rename it as a positive "reduction" merely to make improvements positive.

## Choose the chart from the relationship

Do not default to grouped bars for every result.

### Grouped bars

Use grouped bars when:

- there are a small number of meaningful, unordered regimes;
- each regime contains the same small set of methods;
- absolute levels matter;
- the comparison is a headline result.

Keep bars wide enough to read, with modest space between groups. Use the same
method order in every group. Put Online-RL at the right. A legend is mandatory
unless every bar is directly labeled without ambiguity.

Do not make a grouped bar chart whose categories are merely two arbitrary text
samples. If the scientific question is robustness across text samples, show
the variability directly. If the question is average model improvement, pool
the agreed samples and show that quantity.

### Lines

Use a line chart only when the horizontal axis is ordered and connecting points
has meaning: training step, vocabulary size, time, prefix length, or another
continuous/ordinal variable.

- Do not connect unrelated tokenizers just because they can be sorted.
- Use a heavier line for the focus method and quieter lines for baselines.
- Show checkpoints or observations with subtle markers when the sampling grid
  matters.
- Label the x-axis in human units such as `5k`, `10k`, and `20k`.

### Paired scatter plots

Use a paired scatter plot to compare the same items under two systems. Put the
baseline on x and the new method on y, add a clearly labeled `y = x` reference,
and say which side is better. Keep equal axis scales when the point's distance
from the diagonal carries meaning.

Hover text in an interactive scatter should present the tokenizer setting in a
clean field order, followed by vertically stacked metrics:

```text
Uniform:   1.142 BPB
Online-RL: 1.097 BPB
Delta:    -0.045 BPB
```

Include algorithm, vocabulary size, pretokenizer, language/domain mixture, and
other settings that explain the point. Do not display a large redundant popup
title on every hover.

### Small multiples

Use a grid of small bar charts when many concrete settings must remain legible.
Each panel should share the same scale, method order, and color mapping. Put the
setting label above the panel. A 3-by-4 or 4-by-3 grid is often clearer than a
single chart with dozens of groups.

Small multiples should retain ordinary axis spines where they help delimit each
mini plot. Do not add decorative card borders around every panel.

### ECDFs and distribution plots

Use an ECDF when the claim is about breadth: whether a method improves most
tokenizers, a narrow tail, or only a few outliers. The x-axis should be an
explicit signed change such as `Method minus Uniform BPB`; include a zero line
and state that negative is better. The y-axis should say exactly what fraction
is accumulated.

An ECDF complements a mean. It does not replace a table of headline aggregates
when readers need exact values.

### Heatmaps

Use a heatmap to compress a method-by-regime matrix of signed changes. Center
the color scale at zero. Use a restrained diverging palette, print values in the
cells, and state what negative and positive mean. Omit a baseline row if every
cell in it would be zero.

### Tables

Include a table when exact values are important or when a figure will be used
to make later paper plots. Use the same display names, order, units, rounding,
and signs as the figure. A reader should never need to reverse-engineer values
from pixels.

## Axes and scales

Use plain, exact labels. Prefer:

- `Mean raw BPB · lower is better`
- `Online-RL minus Uniform BPB · negative is better`
- `Transferred BPB minus canonical BPB`
- `Tokenizer vocabulary size`
- `Online-training step`

Avoid labels such as `Actual BPB`, `Score`, `Performance`, or `Gap` without a
definition. If both raw BPB and transfer gap appear, put them in separate,
clearly titled views unless their relationship is itself the point.

For deltas, include zero. For percentages, use percentages such as `85%` rather
than counts such as `10/12` when the rate is the intended comparison.

### Nonzero baselines

BPB differences are often small relative to the absolute value. A clipped
y-axis can be useful in a comparison figure, but it must be honest:

- label it as a clipped scale in the axis or caption;
- show direct values when space allows;
- use one shared scale across comparable groups or small multiples;
- leave visible breathing room above and below the data;
- do not crop so tightly that tiny differences look catastrophic.

As a starting point, pad the observed span by roughly 8–15%, then inspect the
rendered artifact. Use clean tick boundaries. If bars use a nonzero baseline,
make the baseline visually clear and do not imply that bar length represents a
ratio from zero.

Use zero-based bars when their physical length is meant to communicate absolute
magnitude. Use a dot plot or interval plot instead if clipping bars would be too
easy to misread.

## Grid, spines, and visual weight

The data should be darker than the scaffolding.

- Put grids behind marks with `ax.set_axisbelow(True)` or the SVG equivalent.
- Prefer horizontal grids for vertical bars and time-series plots.
- Use very light gray grids, approximately `#EFF0ED`, around 0.5–0.7 pt.
- Do not let gridlines run visually in front of bars.
- Use a slightly darker zero/reference line only when it encodes meaning.
- Matplotlib plots usually omit top and right spines.
- Keep left and bottom spines light. Mini plots may keep them for structure.
- Do not wrap static paper figures in heavy bordered containers.
- Do not add shadows, gradients, 3-D effects, glossy fills, or decorative ink.

## Layout and spacing

Size the figure to its information.

- A compact three-group comparison or vocabulary trend should be closer to
  square than widescreen.
- A dense matched-tokenizer grid or broad ECDF may use the full available width.
- Two training plots can be square panels beside one another.
- Avoid large empty margins around a small chart.
- Avoid squeezing labels into the plot. Reserve margins deliberately.
- Use `constrained_layout=True` or explicit layout adjustment, then inspect the
  exported PDF/SVG; automatic layout is not a substitute for inspection.

For paper output, choose the intended physical width first:

- single column: about 3.25–3.5 inches;
- two columns: about 6.7–7.1 inches.

For presentations, use larger type and less detail rather than merely exporting
a paper figure at a larger pixel size.

## Legends, direct labels, and annotations

Every multi-series plot must explain its series. Missing legends are never
acceptable.

- Put compact legends above or inside unused space when this avoids expanding
  the canvas.
- Keep legend order identical to visual order.
- Use short display names: `Uniform`, `ZeTT sampler`, `Pool-RL`, `Online-RL`.
- Do not expose internal run IDs in the primary legend. Put exact checkpoint
  mappings in a note or caption.
- Remove the legend frame unless a background is required for readability.
- Do not duplicate the same information with a legend, direct labels, and a
  prose annotation unless the redundancy genuinely helps.

Annotations should explain a result, not narrate obvious geometry. Prefer one
or two precise notes over many arrows. Do not write a paragraph inside a static
plot; use the caption or the surrounding report.

## Titles and captions

Use descriptive, literal titles. Good examples:

- `Performance across tokenizer splitting rules`
- `Distribution of per-tokenizer changes relative to Uniform`
- `Online-RL regret reward during training`
- `Raw BPB as tokenizer vocabulary size increases`

Avoid clever titles and undefined internal shorthand.

A useful caption or report paragraph answers:

1. What is plotted?
2. On what evaluation set and checkpoint(s)?
3. Which direction is better?
4. What is the one important takeaway?

Do not merely repeat the values shown in the plot. Explain why the pattern
matters. Keep conclusions within what the evaluation supports.

## Interactive dashboard charts

Interactive charts use the same names, colors, units, and signs as static
figures.

- Tooltips should be compact and field-oriented.
- Show tokenizer settings in a stable, readable order.
- Stack compared BPB values and their delta vertically.
- Do not repeat the chart title in the tooltip.
- Keep the tooltip within the viewport and away from the point when possible.
- Hover must add detail, not provide information required to understand the
  default view.
- Include visible legends; do not make the reader discover series by hovering.
- Use responsive sizing without shrinking labels below readability.

HTML reports may use `#F7F7F5` as a soft page background and white figure
panels with a very light border. Static figures should normally remain white or
transparent and should not imitate dashboard cards.

## Reproducibility and exports

Every final figure should have a maintained plotting script. Prefer one script
that can be run from the repository root and that:

- resolves paths relative to the repository rather than the caller's shell;
- loads the exact committed or documented data source;
- asserts expected row counts, methods, checkpoints, and identifiers;
- computes plotted aggregates explicitly;
- applies the style in code;
- emits the figure and a tidy table of the plotted data;
- records enough metadata to identify the protocol and source files.

For paper and presentation figures, export at least:

- PDF with editable TrueType text (`pdf.fonttype = 42`);
- SVG when the figure may be edited in design software;
- PNG at 250–300 dpi for quick preview or chat sharing.

Use deterministic ordering and stable rounding. When building an interactive
report, provide a downloadable SVG and a table view when practical. The code
for a report figure should be self-contained enough that a teammate can copy it
and regenerate that figure without reverse-engineering dashboard state.

## Matplotlib starting point

This is a starting point, not a requirement to force every figure into the same
geometry:

```python
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib import font_manager

ROOT = Path(__file__).resolve().parents[1]
FONT = ROOT / "monitoring/web/Manrope.ttf"

if FONT.is_file():
    font_manager.fontManager.addfont(str(FONT))
    family = "Manrope"
else:
    family = "DejaVu Sans"

plt.rcParams.update({
    "font.family": family,
    "font.size": 8.5,
    "axes.titlesize": 10,
    "axes.titleweight": 650,
    "axes.labelsize": 9,
    "axes.labelcolor": "#30332F",
    "axes.edgecolor": "#BFC3BD",
    "axes.linewidth": 0.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "xtick.color": "#68727A",
    "ytick.color": "#68727A",
    "text.color": "#30332F",
    "legend.fontsize": 8,
    "legend.frameon": False,
    "grid.color": "#EFF0ED",
    "grid.linewidth": 0.6,
    "grid.alpha": 1.0,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "savefig.bbox": "tight",
    "savefig.facecolor": "white",
})

METHODS = [
    ("zett", "ZeTT sampler", "#A6AAAC"),
    ("uniform", "Uniform", "#8EA4B0"),
    ("pool_rl", "Pool-RL", "#B6927D"),
    ("online_rl", "Online-RL", "#237A57"),
]

fig, ax = plt.subplots(figsize=(6.9, 3.4), constrained_layout=True)
ax.grid(axis="y")
ax.set_axisbelow(True)
# Draw marks after configuring the grid.
# Add explicit axis labels, units, legend, and protocol note.

fig.savefig("figure.pdf")
fig.savefig("figure.svg")
fig.savefig("figure.png", dpi=300)
```

Inspect all three exports. PDF and SVG text metrics can differ from the screen;
check for clipped labels, collisions, tiny legends, unexpectedly heavy grids,
and excessive whitespace.

## Final review checklist

Before calling a figure complete, verify all of the following:

- The figure answers one stated question.
- The full agreed data and protocol are used.
- Checkpoint, tokenizer, passage, and token coverage are correct.
- The metric is defined, including its baseline and sign.
- `lower is better`, `higher is better`, or the equivalent is visible.
- Every color and line is decoded by a legend or direct label.
- Method names and colors match the rest of the report.
- Online-RL is rightmost in grouped method comparisons.
- Gridlines are light, behind the data, and not visually dominant.
- Axis clipping is disclosed and not overly aggressive.
- The canvas shape matches the information density.
- Text remains readable at the actual paper or slide size.
- No labels overlap and no marks are cut off.
- Exact values are available in a table when they matter.
- The plot has a reproducible script and documented data source.
- PDF/SVG and PNG exports have been visually inspected.

If any item fails, revise the figure before publishing it.
