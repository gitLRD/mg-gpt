import pytest

from evals.lexicon_check import STRICT, intrusion
from evals.topics import TOPICS


@pytest.mark.parametrize("topic,text", [
    ("oil", "replace the door seals"),
    ("gearbox", "a different bracket, which is difficult to fit"),
    ("electrical", "check the mounting points"),
    ("price", "it is worth checking"),
    ("brakes", "check the clutch master cylinder"),
])
def test_strict_drops_ordinary_english(topic, text):
    assert TOPICS[topic].search(text) and not STRICT[topic].search(text)


@pytest.mark.parametrize("topic,text", [
    ("oil", "change the oil"), ("gearbox", "fit a diff or a differential"), ("price", "about £500"),
    ("brakes", "bleed the brake pads"), ("electrical", "replace the distributor"),
])
def test_strict_keeps_real_topic_words(topic, text):
    assert STRICT[topic].search(text)


def test_untouched_topics_are_identical():
    for t in ("fuel", "cooling", "body", "susp"):
        assert STRICT[t] is TOPICS[t]


def test_intrusion_uses_given_lexicon():
    rows = [{"topic": "brakes", "clean": "mind the door seals"}, {"topic": "oil", "clean": "x"}]
    assert intrusion(rows, TOPICS)["oil"] == 1.0
    assert intrusion(rows, STRICT)["oil"] == 0.0
