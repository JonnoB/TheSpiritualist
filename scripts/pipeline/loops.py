"""The ground-truth-free loop rule used to build the 240 DPI dataset.

An output is a loop when it hit the token cap, or when its trigram repetition
is above `LOOP_TAU`. Unlike `features.gt_free_feats` (kept byte-for-byte for the
persisted router), the trigram rate here ignores tokens with no letter or digit.
The Spiritualist prints dot leaders in subscription lists, price lists and
contents tables, and `... ... ...` is genuine print rather than a decoding loop.
Token-cap hits are unaffected: a decode that really is stuck on dots still ends
at the cap.
"""

LOOP_TAU = 0.3


def content_trigram_rate(text) -> float:
    """Trigram repetition over whitespace tokens holding a letter or digit."""
    words = [w for w in str(text).split() if any(c.isalnum() for c in w)]
    if len(words) < 4:
        return 0.0
    trigrams = list(zip(words, words[1:], words[2:]))
    return 1 - len(set(trigrams)) / len(trigrams)


def is_loop(text, capped: bool) -> bool:
    return bool(capped) or content_trigram_rate(text) > LOOP_TAU
