"""Alternative design schematic. The photographic manuscript Figure 1 is not distributed.

Reuses code/figures/figures_20260601_F1_illustration_redraw.py with the current condition
names. The setup panel is cropped from data/figure_assets/fig1_illustration_original_ai.png.

Run from the repository root (needs Pillow):
    python code/revision2/figure1_design.py
Output: output/revision2/figures/fig1_design.png
"""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'output/revision2/figures'
OUT.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(ROOT / 'code/figures'))
import figures_20260601_F1_illustration_redraw as f

original = f.draw_condition
labels = {
    'Scrolling': ('Self-paced viewing', 'click to advance\nminimum 0.8 s per image'),
    'Watching': ('Automatic viewing', 'matched durations, rearranged\nnew photographs'),
    'Baseline': ('Single picture', 'one photograph after a fixation cross\nmatched block duration'),
}


def draw_condition(ax, fig, left, bottom, width, height, **kwargs):
    kwargs['title'], kwargs['caption'] = labels[kwargs['title']]
    original(ax, fig, left, bottom, width, height, **kwargs)


# f.draw_setup is used as it is: it crops the original artwork.
f.draw_condition = draw_condition
f.save_figure = lambda fig, _: fig.savefig(OUT / 'fig1_design.png', dpi=300, facecolor='white')
if __name__ == '__main__':
    f.main()