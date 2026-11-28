"""
data/synthesize_topic_qa.py — extra grounded Q&A for the topics the training set under-covers.

Same sources and rules as synthesize_mech_qa.py, but each pass is told to focus on ONE topic and we
only keep pairs whose QUESTION mentions that topic (so the topic labeller counts them). Several passes
over the best chunks (temperature 0.7) give different pairs; duplicate questions are dropped.
Output: data/corpus_topic_qa/<topic>__NNN.txt (train-only, same licences as corpus_mech_qa).

    python data/synthesize_topic_qa.py --limit-calls 3      # smoke test
    python data/synthesize_topic_qa.py                      # all targets (skips finished topics)
"""
import argparse, glob, os, re, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import synthesize_mech_qa as m
from evals.topics import _count

OUT = "data/corpus_topic_qa"
TARGETS = {"oil": 400, "brakes": 400, "electrical": 300, "body": 300}
FOCUS = {"oil": "engine oil, oil pressure, leaks, seals, viscosity, filters and oil changes",
         "brakes": "brakes: pads, discs, drums, calipers, fluid, bleeding, servo, handbrake, wear and faults",
         "electrical": "the electrical system: battery, charging, starter, wiring, fuses, ignition, lights, earthing",
         "body": "bodywork and structure: rust, sills, floors, panels, welding, paint, chassis, corrosion"}


def pairs_of(text):
    return [b for b in re.split(r"\n\s*\n", text) if b.strip()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit-calls", type=int, default=0)
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    files = sorted(f for d in m.INPUTS for f in glob.glob(os.path.join(d, "*.txt")))
    chunks_all = []
    for f in files:
        t = open(f, encoding="utf-8").read()
        title, body = t.split("\n\n", 1) if "\n\n" in t else (os.path.basename(f), t)
        chunks_all += [(title, c) for c in m.chunks(body)]
    seen, calls, t0 = set(), 0, time.time()
    for topic, target in TARGETS.items():
        have = [f for f in glob.glob(f"{OUT}/{topic}__*.txt")]
        n = sum(len(pairs_of(open(f).read())) for f in have)
        ranked = sorted(chunks_all, key=lambda x: -_count(topic, x[1]))
        pool = [c for c in ranked if _count(topic, c[1]) >= 3]
        print(f"{topic}: target {target}, have {n}, {len(pool)} usable chunks", flush=True)
        m.SYSTEM_PROMPT = m.SYSTEM_PROMPT.split("\n\nFOCUS")[0] + (
            f"\n\nFOCUS: write ALL the pairs about {FOCUS[topic]}. Every USER question must name the topic "
            f"clearly. Skip facts that are about something else.")
        rnd = 0
        while n < target and rnd < 4 and pool:
            rnd += 1
            for title, ch in pool:
                if n >= target or (args.limit_calls and calls >= args.limit_calls):
                    break
                try:
                    got = m.valid(m.ask(title, ch))
                except Exception as e:  # noqa: BLE001
                    print("  error", e); continue
                calls += 1
                keep = []
                for b in pairs_of(got):
                    q = b.split("ASSISTANT:")[0].replace("USER:", "").strip().lower()
                    if _count(topic, q) and q not in seen:
                        seen.add(q); keep.append(b)
                if keep:
                    with open(f"{OUT}/{topic}__{len(have):04d}.txt", "w", encoding="utf-8") as fh:
                        fh.write("\n\n".join(keep) + "\n")
                    have.append("x"); n += len(keep)
                if calls % 20 == 0:
                    print(f"  {topic} {n}/{target} ({calls} calls, {(time.time()-t0)/60:.0f}m)", flush=True)
            if args.limit_calls and calls >= args.limit_calls:
                break
        print(f"{topic}: done with {n}", flush=True)


if __name__ == "__main__":
    main()
