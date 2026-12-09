"""Rebuild the paper figures.

    python -B -E -s paper_figures/make_all.py                 the plain set, into out/
    python -B -E -s paper_figures/make_all.py --style repo    every figure in the repository's plotting style,
                                                              into out/repo_style/
"""
import importlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import style as S  # noqa: E402

DATA = ['fig_results_by_property', 'fig_online_vs_uniform', 'fig_curriculum', 'fig_matched_tokenizers', 'fig_pool_heldout',
        'fig_selector_collapse', 'fig_regret_pilot']
OVERVIEWS = ['fig_overview_streams', 'fig_overview_flow', 'fig_overview_loop']

if __name__ == '__main__':
    repo = sys.argv[1:] == ['--style', 'repo']
    assert repo or not sys.argv[1:], __doc__
    if repo:
        S.use('repo')
    # Build every figure in either mode.  The overview diagrams use their own
    # Manrope-based visual language, but still inherit the selected output folder.
    for name in DATA + OVERVIEWS:
        importlib.import_module(name).main()
