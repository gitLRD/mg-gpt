"""
penalty_check.py — did the topic penalty remove leakage, or just the words it was told to avoid?

The penalty (evals/topic_bias.py) pushes down a word list written from the same lexicon that measures
leakage (evals/topics.py), so a lower leakage score is partly built in. This re-scores replies counting
ONLY lexicon matches that are not in the penalty list (e.g. "carburettor", "head gasket", "20w").
If the penalty just swaps in synonyms, this number does not fall.

    python3 -m evals.penalty_check bal v10 v10_seedB v10_seedC v10lp1 v10lp2
"""
import json
import sys

from evals.topic_bias import WORDS
from evals.topics import TOPICS

PENALISED = {t: set(w.lower() for w in ws.split()) for t, ws in WORDS.items()}


def hits(topic, text, only_unpenalised):
    ms = [m.group(0).lower() for m in TOPICS[topic].finditer(text or "")]
    if only_unpenalised:
        ms = [m for m in ms if m not in PENALISED[topic]]
    return len(ms)


def rates(rows, only_unpenalised):
    labelled = [r for r in rows if r.get("topic")]
    out = {}
    for t in TOPICS:
        others = [r for r in labelled if r["topic"] != t]
        out[t] = sum(hits(t, r["clean"], only_unpenalised) > 0 for r in others) / len(others) if others else None
    return out


def load(p, name):
    rows = []
    for s in range(3):
        rows += [json.loads(l) for l in open(f"eval_runs/{p}_{name}_s{s}.jsonl")]
    return rows


def main(argv):
    p, names = argv[0], argv[1:]
    for label, flag in (("ALL lexicon words", False), ("ONLY words not in the penalty list", True)):
        print(f"\n{p}: leakage, {label} (share of other-topic replies mentioning the topic)")
        print(f"{'':12}" + "".join(f"{n:>11}" for n in names))
        data = {n: rates(load(p, n), flag) for n in names}
        for t in TOPICS:
            print(f"{t:12}" + "".join(f"{data[n][t]:>11.1%}" for n in names))
        print(f"{'mean':12}" + "".join(f"{sum(data[n].values())/len(TOPICS):>11.1%}" for n in names))


if __name__ == "__main__":
    main(sys.argv[1:])
