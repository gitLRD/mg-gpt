"""
reward.py — the score a reply gets during RL training (see docs/superpowers/specs/2026-12-09-grpo-demo-design.md).

Goal: stay on topic, and reply cleanly. Uses the STRICT word list from evals/lexicon_check.py
(the gate list in evals/topics.py has known misfires and stays frozen).

    +0.5  reply mentions the question's own topic
    -0.5  for each OTHER topic the reply mentions
    -1.0  reply is empty / under 10 words       (-0.5 instead if just outside the 15-150 word band)
    -0.5  more than 30% of its 4-grams are repeats

The own-topic bonus and the length rules exist so "say almost nothing" is not the easy way to a
high score.
"""
from evals.lexicon_check import STRICT

MIN_WORDS, BAND_LO, BAND_HI, REPEAT_MAX = 10, 15, 150, 0.30


def topics_in(text):
    return {t for t, pat in STRICT.items() if pat.search(text or "")}


def label_topic(question):
    """The question's topic by strict list: the one with strictly the most matches, else None."""
    counts = {t: len(pat.findall(question or "")) for t, pat in STRICT.items()}
    best = max(counts.values())
    top = [t for t, n in counts.items() if n == best]
    return top[0] if best > 0 and len(top) == 1 else None


def repeat_share(text):
    """Share of 4-word windows that already appeared earlier in the text (0 if under 4 words)."""
    w = (text or "").lower().split()
    grams = [tuple(w[i:i + 4]) for i in range(len(w) - 3)]
    return 0.0 if not grams else 1 - len(set(grams)) / len(grams)


def reward(topic, reply):
    seen = topics_in(reply)
    r = (0.5 if topic in seen else 0.0) - 0.5 * len(seen - {topic})
    n = len((reply or "").split())
    if n < MIN_WORDS:
        r -= 1.0
    elif not BAND_LO <= n <= BAND_HI:
        r -= 0.5
    if repeat_share(reply) > REPEAT_MAX:
        r -= 0.5
    return r
