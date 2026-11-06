"""Anachronistic and control terms searched for in the production dataset.

The same list as the TERMS cell of notebooks/term_search.py. "telegraphy" is a
control: a period word that should really be in the text, so it is reported but
left out of the hallucination rate.
"""

import re

TERMS = {
    "Ouija": (r"ou(?:ij|ji)as?", "Topical"),
    "Ectoplasm": (r"ectoplasm\w*", "Topical"),
    "Parapsychology": (r"parapsycholog\w*", "Topical"),
    "Telepathy": (r"telepath\w*", "Topical"),  # coined 1882
    "Television": (r"televisions?", "Off-topic"),
    "Empathy": (r"empathy", "Off-topic"),
    "Laser": (r"lasers?", "Off-topic"),
    "Nylon": (r"nylons?", "Off-topic"),
    "telegraphy": (r"telegraphy", "Control"),
}
_LETTER = "a-zß-öø-ÿ"
TERM_RES = {t: re.compile(rf"(?<![{_LETTER}])(?:{p})(?![{_LETTER}])") for t, (p, _) in TERMS.items()}


def find_terms(normalised_text: str) -> list[str]:
    """The terms present in already-normalised text, each once."""
    return [t for t, r in TERM_RES.items() if r.search(normalised_text)]
