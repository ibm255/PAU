"""
featurize.py — deterministic perception descriptors (the "P" vector).

=============================================================================
What this is
=============================================================================
The PAU receives two kinds of input for every conversational turn:

  * ``h_trunk``  — the contextual representation produced by the frozen
    language-model trunk (what was said, in context);
  * ``P``        — an 8-dimensional **interpretable** descriptor vector of the
    utterance itself (how it was said).

``P`` is deliberately *hand-computed and non-learned*.  Two reasons:

  1. **Interpretability.**  A reviewer must be able to look at a phase label
     and know which surface cues contributed.  A learned 8-dim code would
     carry no such guarantee.
  2. **Label firewall.**  The descriptors are functions of the raw text only.
     They cannot leak emotion-intensity annotations, which are banned from
     the training loop.

The lexicon is a compact, hand-curated English affect/support inventory.  It
is deliberately small and transparent: the descriptors are used as *offsets*
to the trunk representation, not as the primary signal, so lexical noise is
harmless for the overall model.

Descriptor order (n_percept = 8)
---------------------------------
    0  neg_ratio             negative-affect hits / token count
    1  pos_ratio             positive-affect hits / token count
    2  question_rate         '?' per sentence
    3  first_person_rate     first-person pronouns / token count
    4  exclaim_rate          '!' per sentence
    5  len_log               log1p(token count) / 8
    6  negation_rate         negations / token count
    7  support_marker_rate   support / validation markers / token count
"""

from __future__ import annotations

import math
import re
from typing import List, Sequence

import numpy as np

N_PERCEPT = 8

DESCRIPTOR_NAMES = [
    "neg_ratio",
    "pos_ratio",
    "question_rate",
    "first_person_rate",
    "exclaim_rate",
    "len_log",
    "negation_rate",
    "support_marker_rate",
]

NEG_AFFECT = {
    "sad", "sadness", "depressed", "depressing", "hopeless", "hopelessness",
    "worthless", "useless", "helpless", "alone", "lonely", "loneliness",
    "afraid", "fear", "fearful", "scared", "terrified", "anxious", "anxiety",
    "angry", "anger", "furious", "rage", "upset", "hurt", "hurting", "pain",
    "painful", "suffering", "suffer", "crying", "cry", "cried", "tears",
    "exhausted", "exhaustion", "tired", "overwhelmed", "stressed", "stress",
    "worried", "worry", "guilty", "shame", "embarrassed", "disappointed",
    "disappointing", "frustrated", "frustrating", "regret", "miss", "lost",
    "failure", "failed", "fail", "broken", "crisis", "conflict", "abuse",
    "abused", "trauma", "traumatic", "deprived", "neglect", "rejected",
    "reject", "ignored", "invisible", "burden", "trapped", "unwanted",
    "unwanted", "alone'", "dark", "nightmare", "relapse", "relapsed",
    "suicidal", "suicide", "selfharm", "self-harm", "hopelessness",
}

POS_AFFECT = {
    "good", "great", "better", "best", "happy", "happiness", "joy", "joyful",
    "glad", "grateful", "gratitude", "thankful", "thanks", "thank", "hope",
    "hopeful", "proud", "pride", "calm", "peaceful", "relieved", "relief",
    "safe", "safety", "secure", "supported", "support", "loved", "love",
    "cared", "care", "encouraged", "encouragement", "positive", "improved",
    "improving", "improvement", "progress", "strong", "strength", "stronger",
    "capable", "confident", "confidence", "optimistic", "optimism", "worth",
    "worthy", "valuable", "value", "able", "success", "successful", "win",
    "win", "winning", "beautiful", "goodness", "kind", "kindness", "warm",
    "comfort", "comfortable", "recovered", "recovery", "healing", "healed",
    "motivated", "motivation", "excited", "excitement", "stable", "stability",
}

FIRST_PERSON = {
    "i", "me", "my", "mine", "myself", "we", "us", "our", "ours", "ourselves",
}

NEGATIONS = {
    "not", "no", "never", "none", "nobody", "nothing", "nowhere", "cannot",
    "can't", "won't", "wont", "don't", "dont", "doesn't", "doesnt", "didn't",
    "didnt", "isn't", "isnt", "aren't", "arent", "wasn't", "wasnt",
    "weren't", "werent", "hasn't", "hasnt", "haven't", "havent", "hadn't",
    "hadnt", "shouldn't", "shouldnt", "wouldn't", "wouldnt", "couldn't",
    "couldnt", "ain't", "aint",
}

SUPPORT_MARKERS = [
    "i hear you", "that sounds", "it sounds", "thank you for sharing",
    "thank you for telling", "thank you for opening up", "you're not alone",
    "you are not alone", "that must be", "i can imagine", "it makes sense",
    "makes sense that", "you're doing", "you are doing", "it takes courage",
    "takes courage", "i'm glad", "im glad", "that's great", "thats great",
    "i'm proud", "im proud", "you deserve", "it will get better",
    "it gets better", "let me know", "i'm here", "im here", "hang in there",
    "keep going", "you're strong", "you are strong", "that is valid",
    "that's valid", "your feelings", "your feelings are", "i understand",
    "i'm listening", "im listening", "continue", "keep sharing",
    "so you feel", "you feel", "that must feel", "how do you feel",
]

_WORD_RE = re.compile(r"[a-z']+")
_SENT_RE = re.compile(r"[.!?]+")


def tokenize(text: str) -> List[str]:
    return _WORD_RE.findall((text or "").lower())


def count_phrases(text: str, phrases: Sequence[str]) -> int:
    low = " " + re.sub(r"\s+", " ", (text or "").lower()).strip() + " "
    return sum(1 for p in phrases if (" " + p + " ") in low)


def perception_features(text: str) -> np.ndarray:
    """Return the 8-dimensional perception descriptor vector for one utterance."""
    toks = tokenize(text)
    n_tok = max(1, len(toks))
    sents = [s for s in _SENT_RE.split((text or "").strip()) if s.strip()]
    n_sent = max(1, len(sents))
    tok_set = set(toks)

    neg_ratio = sum(1 for t in toks if t in NEG_AFFECT) / n_tok
    pos_ratio = sum(1 for t in toks if t in POS_AFFECT) / n_tok
    question_rate = (text or "").count("?") / n_sent
    first_person_rate = sum(1 for t in toks if t in FIRST_PERSON) / n_tok
    exclaim_rate = (text or "").count("!") / n_sent
    len_log = math.log1p(len(toks)) / 8.0
    negation_rate = sum(1 for t in toks if t in NEGATIONS) / n_tok
    support_marker_rate = count_phrases(text, SUPPORT_MARKERS) / n_sent

    return np.array([
        neg_ratio, pos_ratio, question_rate, first_person_rate,
        exclaim_rate, len_log, negation_rate, support_marker_rate,
    ], dtype=np.float64)


def perception_matrix(texts: Sequence[str]) -> np.ndarray:
    """Stack :func:`perception_features` into an (n, 8) matrix."""
    if len(texts) == 0:
        return np.zeros((0, N_PERCEPT), dtype=np.float64)
    return np.stack([perception_features(t) for t in texts], axis=0)


def describe(text: str) -> str:
    """Human-readable dump of the descriptor vector (used in error reports)."""
    v = perception_features(text)
    return ", ".join(f"{k}={x:.4f}" for k, x in zip(DESCRIPTOR_NAMES, v))


if __name__ == "__main__":  # pragma: no cover - manual smoke test
    for t in [
        "I am so tired of everything, I feel hopeless.",
        "That sounds really hard. Thank you for sharing with me.",
        "Have you tried talking to someone?",
    ]:
        print(f"> {t}\n  {describe(t)}\n")
