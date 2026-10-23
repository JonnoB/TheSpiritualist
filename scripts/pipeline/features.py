"""GT-free features the routing model is trained and scored on.

The router decides which OCR outputs to re-run at temperature 1 using nothing
but the text that came back -- no ground truth, no image, no per-token
logprobs (the Doubleword olmOCR endpoint rejects `logprobs`, so that route was
ruled out during the hallucination-detector work).

This module exists so the notebook that fits the model and the script that
applies it compute the features from one definition. Reimplementing
`gt_free_feats` on the serving side would skew silently the first time either
copy changed -- no error, just wrong scores.

`gt_free_feats` is kept byte-for-byte as it was when the model was trained.
Changing it invalidates any persisted router.
"""

import gzip

import pandas as pd

FEAT_COLS = ["clen", "cwords", "crep", "ccomp"]


def gt_free_feats(text) -> tuple:
    """Return (chars, words, trigram repetition rate, gzip compression ratio).

    Repetition rate and compression ratio are the two that carry the signal:
    a collapsed output loops, which drives repeated trigrams up and compressed
    size down.
    """
    t = str(text)
    words = t.split()
    comp = len(gzip.compress(t.encode())) / max(1, len(t.encode()))
    tri = list(zip(words, words[1:], words[2:]))
    rep = 1 - len(set(tri)) / len(tri) if len(words) >= 4 else 0.0
    return len(t), len(words), rep, comp


def feature_frame(texts) -> pd.DataFrame:
    """Build the model matrix for an iterable of OCR texts.

    Returned as a DataFrame with `FEAT_COLS` in order so that fitting on it
    populates sklearn's `feature_names_in_`; the scoring side can then assert
    agreement instead of trusting positional order.
    """
    return pd.DataFrame([gt_free_feats(t) for t in texts], columns=FEAT_COLS)
