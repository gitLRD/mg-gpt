"""
topic_bias.py — inference-time experiment: nudge the model away from words about OTHER car topics.

For a question, every topic the question does not mention gets its (single-token) keywords pushed
down by `penalty` logits. It is a soft nudge, not a ban, so an answer that really needs "oil" can
still say it. Needs no retraining.

Caveat that matters: these words overlap with the lexicon that MEASURES leakage (evals/topics.py), so a
lower leakage number is partly built in. The test of whether answers got better is the pairwise judge
and val loss, neither of which uses this list. (Multi-token words such as "carburettor" are not
penalised, but the leakage lexicon still counts them.)
"""
import torch

from evals.topics import TOPICS, tag_topics

WORDS = {
    "fuel": "fuel petrol diesel carb carbs injector injectors octane ethanol",
    "cooling": "coolant radiator thermostat antifreeze overheat overheating",
    "brakes": "brake brakes caliper calipers servo disc discs pads",
    "electrical": "battery alternator dynamo starter wiring fuse fuses relay ignition coil coils distributor",
    "oil": "oil sump seal seals",
    "body": "rust sill sills floor chassis panel panels weld bumper paint",
    "gearbox": "gearbox clutch overdrive gears transmission diff",
    "susp": "suspension damper dampers shock shocks spring springs bush bushes steering tyre tyres",
    "price": "price value worth cost £",
}


def topic_token_ids(enc):
    """{topic: sorted token ids}; a word counts only if it is exactly one token (with/without space, any case)."""
    out = {}
    for t, words in WORDS.items():
        ids = set()
        for w in words.split():
            for form in (f" {w}", f" {w.capitalize()}", w.capitalize()):
                toks = enc.encode(form)
                if len(toks) == 1:
                    ids.add(toks[0])
        out[t] = sorted(ids)
    return out


def bias_for(question, penalty, ids_by_topic, vocab_size=50257):
    """1-D tensor to add to the logits: -penalty on the keywords of every topic the question does not mention."""
    bias = torch.zeros(vocab_size)
    if penalty:
        mentioned = tag_topics(question)
        for t in TOPICS:
            if t not in mentioned and ids_by_topic.get(t):
                bias[ids_by_topic[t]] = -penalty
    return bias
