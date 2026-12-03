"""
seed_spread.py — judge a candidate against the SPREAD of several same-recipe re-trainings.

Why: three trainings of the identical v10 recipe differ in val loss by 0.03 and flip the oil-leakage
verdict, so one run of the live model is a poor yardstick. A candidate is only called better or worse
than the live recipe when it lies OUTSIDE the range the reference trainings span.
This does not replace evals/release_gate.py (its thresholds are untouched); it is a second opinion.

    python -m evals.seed_spread v10 v10_seedB v10_seedC -- v7 v12 v13_eot mid82
        reference trainings ......^         candidates ....^

A candidate is flagged only when it is outside the reference range by more than TOL (val 0.01,
judge 0.05, leakage 2 points). Three runs under-state the true noise, so treat a flag as "look closer".

Reads eval_runs/{bal,sym}_<name>_s{0,1,2}.jsonl, *_judge_* files, bal_<name>_s0.summary.json (val
loss; symptom runs do not record it) and eval_runs/pairwise_{bal,sym}_<ref0>_vs_<name>.json.
"""
import json
import statistics
import sys

from evals.topics import TOPICS, intrusion_rates

SEEDS = (0, 1, 2)


TOL = {"val": 0.01, "judge": 0.05, "leak": 0.02}   # extra margin: three runs under-state the true noise


def classify(x, refs, lower_is_better, tol=0.0):
    """'inside' if x is within [min(refs)-tol, max(refs)+tol], else 'better' or 'worse' than every reference."""
    lo, hi = min(refs), max(refs)
    if lo - tol <= x <= hi + tol:
        return "inside"
    below = x < lo
    return "better" if below == lower_is_better else "worse"


def _rows(path):
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]


def metrics(name, p, d="eval_runs"):
    """{'intrusion': {topic: rate}, 'judge': mean of per-seed means, 'val': val loss or None}"""
    rows = [r for s in SEEDS for r in _rows(f"{d}/{p}_{name}_s{s}.jsonl")]
    intr = {t: v for t, v in intrusion_rates(rows).items() if v is not None}
    judge = statistics.mean(
        statistics.mean(r["score"] for r in _rows(f"{d}/{p}_judge_{name}_s{s}.jsonl") if r.get("score") is not None)
        for s in SEEDS)
    val = None
    try:
        val = next(v for v in (json.load(open(f"{d}/bal_{name}_s{s}.summary.json")).get("val_loss") for s in SEEDS)
                   if v is not None)
    except (FileNotFoundError, StopIteration):
        pass
    return {"intrusion": intr, "judge": judge, "val": val}


def report(refs, cands, p, d="eval_runs"):
    ref_m = {n: metrics(n, p, d) for n in refs}
    lines = [f"== {p} set; reference trainings: {', '.join(refs)}"]

    def line(label, vals, x, lower_better, fmt, tol):
        v = classify(x, vals, lower_better, tol)
        return f"  {label:<14} refs {fmt(min(vals))}-{fmt(max(vals))}  candidate {fmt(x)}  -> {v}"

    for c in cands:
        m = metrics(c, p, d)
        lines.append(f"-- {c}")
        if m["val"] is not None and all(r["val"] is not None for r in ref_m.values()):
            lines.append(line("val loss", [r["val"] for r in ref_m.values()], m["val"], True, lambda x: f"{x:.3f}", TOL["val"]))
        lines.append(line("judge (1-5)", [r["judge"] for r in ref_m.values()], m["judge"], False, lambda x: f"{x:.2f}", TOL["judge"]))
        for t in TOPICS:
            if t in m["intrusion"] and all(t in r["intrusion"] for r in ref_m.values()):
                vals = [r["intrusion"][t] for r in ref_m.values()]
                if classify(m["intrusion"][t], vals, True, TOL["leak"]) != "inside":
                    lines.append(line(f"leak {t}", vals, m["intrusion"][t], True, lambda x: f"{x:.0%}", TOL["leak"]))
    return "\n".join(lines)


def main(argv):
    if "--" not in argv:
        print(__doc__)
        return 2
    i = argv.index("--")
    refs, cands = argv[:i], argv[i + 1:]
    for p in ("bal", "sym"):
        print(report(refs, cands, p))
        print()
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
