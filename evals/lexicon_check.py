"""
lexicon_check.py — do the leakage conclusions survive a stricter word list?

evals/topics.py (the gate's list, fixed before any candidate data existed) has words that are
ordinary English most of the time. Reading how they were used in real replies showed:
    oil        "seal(s)"          door / boot / caliper seals
    gearbox    "diff\\w*"          also matches "different", "difficult", "difference"
    electrical "points"           "mounting points", "failure points"
    price      "worth"            "worth checking"
    brakes     "master cylinder"  mostly the CLUTCH master cylinder in non-brake questions
STRICT drops those. The gate's list is NOT changed (editing it after seeing results would break the
"fixed beforehand" rule); this is a sensitivity check run next to it. Words judged mostly on-topic
(cost, value, handling, body, floor, head gasket) are kept; that is a judgement call.

    python3 -m evals.lexicon_check v10 v10_seedB v10_seedC -- v7 v12 v13_eot mid82 v10lp1 v10lp2

Prints, per question set: topics over their cap (gate list -> strict list), then candidates outside
the spread of the reference trainings (same TOL margin as evals/seed_spread.py), on the strict list.
"""
import json
import re
import sys

from evals.seed_spread import SEEDS, TOL, classify
from evals.topics import TOPICS, question_shares

_EDITS = {   # topic: (text removed from the gate's pattern, text put in its place)
    "oil": ("|seals?", ""),
    "gearbox": ("|diff\\w*", "|diffs?|differentials?"),
    "electrical": ("|points", ""),
    "price": ("|worth", ""),
    "brakes": ("master cylinder|", ""),
}


def _strict():
    out = dict(TOPICS)
    for t, (old, new) in _EDITS.items():
        pat = TOPICS[t].pattern
        assert old in pat, f"{t}: {old!r} not in the gate's pattern"
        out[t] = re.compile(pat.replace(old, new), re.IGNORECASE)
    return out


STRICT = _strict()


def intrusion(rows, lexicon):
    """{topic: share of replies to OTHER-topic questions that match topic} (None if no other-topic rows)."""
    lab = [r for r in rows if r.get("topic")]
    out = {}
    for t in lexicon:
        others = [r for r in lab if r["topic"] != t]
        out[t] = (sum(bool(lexicon[t].search(r.get("clean") or "")) for r in others) / len(others)) if others else None
    return out


def load(name, p, d="eval_runs"):
    rows = []
    for s in SEEDS:
        rows += [json.loads(l) for l in open(f"{d}/{p}_{name}_s{s}.jsonl", encoding="utf-8") if l.strip()]
    return rows


def over_cap(rows, lexicon):
    shares = question_shares(rows)
    rates = intrusion(rows, lexicon)
    return {t: (rates[t], 1.5 * shares[t]) for t in lexicon
            if rates[t] is not None and t in shares and rates[t] > 1.5 * shares[t]}


def _fmt(oc):
    return ", ".join(f"{t} {r:.0%}" for t, (r, c) in oc.items()) or "none"


def main(argv):
    if "--" not in argv:
        sys.exit(__doc__)
    i = argv.index("--")
    refs, cands = argv[:i], argv[i + 1:]
    for p, label in (("bal", "balanced (143 questions)"), ("sym", "symptom (36 questions)")):
        data = {n: load(n, p) for n in refs + cands}
        print(f"\n=== {label}: topics over their cap  [gate list -> strict list]")
        for n in refs + cands:
            print(f"  {n:11} {_fmt(over_cap(data[n], TOPICS)):38} -> {_fmt(over_cap(data[n], STRICT))}")
        ref_rates = {n: intrusion(data[n], STRICT) for n in refs}
        print(f"=== {label}: candidates outside the spread of {', '.join(refs)} (strict list)")
        for n in cands:
            c = intrusion(data[n], STRICT)
            flags = []
            for t in STRICT:
                vals = [ref_rates[r][t] for r in refs if ref_rates[r][t] is not None]
                if c[t] is not None and vals:
                    v = classify(c[t], vals, True, TOL["leak"])
                    if v != "inside":
                        flags.append(f"{t} {v} ({c[t]:.0%} vs {min(vals):.0%}-{max(vals):.0%})")
            print(f"  {n:11} " + ("; ".join(flags) or "all inside"))


if __name__ == "__main__":
    main(sys.argv[1:])
