"""Display names of the three conditions in the second revision.

The manuscript now calls the conditions
    Self-paced      (data code `active`;   earlier label Scrolling)
    Automatic       (data code `passive`;  earlier label Watching)
    Single picture  (data code `constant`; earlier label Baseline)

The earlier labels are still the keys inside several data tables and scripts. Those keys
are left untouched; `disp()` is applied only where text is drawn (tick labels, axis labels,
legend entries, titles).

"Baseline-corrected" in the EEG sense is not a condition label and is never changed.

Environment switches:
    RELABEL_OFF=1      draw the earlier labels
    RELABEL_OUT=<dir>  write the PNGs somewhere other than output/revision2/figures
"""
import os
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(os.environ.get("RELABEL_OUT", ROOT / "output/revision2/figures"))
OUT.mkdir(parents=True, exist_ok=True)
OLD_LABELS = os.environ.get("RELABEL_OFF") == "1"

# whole strings whose new wording is not a plain token swap
_EXACT = {
    "Baseline − sequential condition (s)": "Single picture − sequence condition (s)",
    "B  Baseline contrasts": "B  Single-picture contrasts",
    # line breaks only: the longer wording collided with a neighbour, was clipped, or squeezed
    # the panels enough to change their tick marks
    "3rd\nafter\nBaseline": "3rd\nafter\nSingle\npicture",                        # S4.1 A, x tick
    "Watching 3rd − 2nd": "Automatic\n3rd − 2nd",                                 # S4.1 B, row label
    "Baseline 3rd − 2nd": "Single picture\n3rd − 2nd",                            # S4.1 B, row label
    "Watching 2nd (after Scrolling)": "Automatic 2nd\n(after Self-paced)",        # S4.2 B, row label
    "Watching 3rd (after Baseline)": "Automatic 3rd\n(after Single picture)",     # S4.2 B, row label
    "Scrolling − Watching lambda (µV)": "Self-paced − Automatic\nlambda (µV)",    # S6.2 B, y label
}
_TOKENS = [
    (re.compile(r"\bS − W\b"), "S − A"),
    (re.compile(r"\bScrolling\b"), "Self-paced"),
    (re.compile(r"\bWatching\b"), "Automatic"),
    (re.compile(r"\bBaseline\b(?!-corrected)"), "Single picture"),
]


def disp(text):
    """Old condition wording -> round-2 display wording. Use only on text that is drawn."""
    if OLD_LABELS or not isinstance(text, str):
        return text
    if text in _EXACT:
        return _EXACT[text]
    for pattern, new in _TOKENS:
        text = pattern.sub(new, text)
    return text
