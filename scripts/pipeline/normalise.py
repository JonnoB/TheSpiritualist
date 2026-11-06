"""Text normalisation applied to both ground truth and OCR output before scoring.

Every SpACER (or CER) score in the multi-model experiments is computed on
`normalise(gt)` against `normalise(ocr)`. The models format differently:
olmOCR and LightOn emit markdown emphasis and headings, olmOCR renders tables
as HTML, and all of them prefer straight quotes and hyphens where the
transcription has curly quotes and em dashes. None of that is a misreading, but
scored raw it counts as inserted or substituted characters, and unevenly by
model. On the pilot it moved median SpACER by up to 0.006 (35% relative for
DeepSeek), the same size as the effects being measured, while means and
catastrophic rates barely changed. So the rules are fixed here, once, and
changing them means rescoring everything.

Rules, in order:

1. Unicode NFKC (ligatures such as "ﬁ" become "fi", full-width forms fold).
2. Typography: curly double quotes -> '"', curly single quotes -> "'",
   em/en dashes and the Unicode hyphen -> '-'.
3. Markup: image placeholders `![alt](...)` and HTML tags are removed (as
   whitespace); heading markers `#` at a line start, `**` and `__`, and single
   `*` or `_` at a word edge (emphasis) are removed.
4. Lowercase, and collapse all whitespace to single spaces.

The same function is applied to both sides, so a rule that also removes
something genuine in the ground truth (the transcription has 61 asterisks,
mostly `* * *` section breaks, and no underscores, `#` or `<`) removes it from
both and cannot create an error.

`NORMALISATION` names this rule set; store it with any table of scores.
"""

import re
import unicodedata

NORMALISATION = "v1: NFKC, quotes/dashes folded, markdown/HTML stripped, lowercase, whitespace collapsed"

_TYPOGRAPHY = str.maketrans(
    {
        "“": '"',  # “
        "”": '"',  # ”
        "„": '"',  # „
        "‘": "'",  # ‘
        "’": "'",  # ’
        "—": "-",  # —
        "–": "-",  # –
        "‐": "-",  # ‐
    }
)
_IMAGE = re.compile(r"!\[[^\]]*\]\([^)]*\)")
_HTML_TAG = re.compile(r"<[^>]+>")
_HEADING = re.compile(r"(?m)^\s{0,3}#{1,6}\s+")
_EMPHASIS_EDGE = re.compile(r"(?<!\w)[*_]|[*_](?!\w)")
_WHITESPACE = re.compile(r"\s+")


def normalise(text) -> str:
    """Normalise one string for scoring; None and NaN become ''."""
    if text is None or text != text:  # NaN from a missing result
        return ""
    t = unicodedata.normalize("NFKC", str(text)).translate(_TYPOGRAPHY)
    t = _IMAGE.sub(" ", t)
    t = _HTML_TAG.sub(" ", t)
    t = _HEADING.sub("", t)
    t = t.replace("**", "").replace("__", "")
    t = _EMPHASIS_EDGE.sub("", t)
    return _WHITESPACE.sub(" ", t.lower()).strip()
