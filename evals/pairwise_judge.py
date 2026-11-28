"""
pairwise_judge.py — "which reply is better?" judge (local Qwen via LM Studio).

Why: the 1-5 judge agreed poorly with the owner (kappa 0.29). Picking the better of two
replies is an easier job. Each pair is asked in BOTH orders; a win only counts if the two
orders agree, otherwise it is a tie (this cancels the judge's habit of favouring A or B).

    python -m evals.pairwise_judge validate    # judge vs owner hand scores (bar: MIN_AGREE)
    python -m evals.pairwise_judge compare NAME_A NAME_B   # e.g. v7 v10, balanced + symptom sets

Bar fixed BEFORE running (2026-11-28): >= 70% agreement with the owner on decided pairs.
"""
import itertools, json, random, re, sys, urllib.request

MIN_AGREE = 0.70
URL, MODEL = "http://localhost:1234/v1/chat/completions", "qwen/qwen3-vl-30b"
RUBRIC = """You compare two answers from a very small, home-made language model that was asked about classic MG cars.
Pick the answer that makes more sense for the question: on topic, plausible, coherent, would help a real owner.
Ignore style and length. Position does not matter; judge only the content.
First write one short sentence on what is wrong or right with each answer, then give the verdict.
Reply with ONLY a JSON object: {"note": "<max 30 words>", "better": "A"} (or "B", or "tie" if truly equal)"""


def ask(q, a, b):
    body = {"model": MODEL, "temperature": 0, "max_tokens": 150, "messages": [
        {"role": "system", "content": RUBRIC},
        {"role": "user", "content": f"QUESTION A: {q[0]}\nANSWER A: {a}\n\nQUESTION B: {q[1]}\nANSWER B: {b}\n\n/no_think"}]}
    req = urllib.request.Request(URL, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=300) as r:
        t = json.load(r)["choices"][0]["message"]["content"]
    m = re.search(r'"better"\s*:\s*"(A|B|tie)"', t)
    return m.group(1) if m else "tie"


def pick(q1, a1, q2, a2):
    """'1', '2' or 'tie' — only if both orders agree."""
    x, y = ask((q1, q2), a1, a2), ask((q2, q1), a2, a1)
    if x == "A" and y == "B":
        return "1"
    if x == "B" and y == "A":
        return "2"
    return "tie"


def validate(n=120, seed=0):
    h = [x for x in json.load(open("eval_runs/handscores_32.json")) if x["hand"] is not None]
    pairs = [(a, b) for a, b in itertools.combinations(h, 2) if a["hand"] != b["hand"]]
    random.Random(seed).shuffle(pairs)
    ok = bad = tie = 0
    for a, b in pairs[:n]:
        w = pick(a["q"], a["a"], b["q"], b["a"])
        better = "1" if a["hand"] > b["hand"] else "2"
        if w == "tie": tie += 1
        elif w == better: ok += 1
        else: bad += 1
    agree = ok / max(ok + bad, 1)
    print(f"pairs {min(n, len(pairs))}: agree {ok}, disagree {bad}, tie {tie} -> {agree:.0%} of decided "
          f"(bar {MIN_AGREE:.0%}): {'PASS' if agree >= MIN_AGREE else 'FAIL'}")
    json.dump({"agree": agree, "ok": ok, "bad": bad, "tie": tie}, open("eval_runs/pairwise_validation.json", "w"))


def compare(na, nb):
    for p in ("bal", "sym"):
        w = {"1": 0, "2": 0, "tie": 0}
        for s in range(3):
            A = {r["q"]: r["clean"] for r in map(json.loads, open(f"eval_runs/{p}_{na}_s{s}.jsonl"))}
            B = {r["q"]: r["clean"] for r in map(json.loads, open(f"eval_runs/{p}_{nb}_s{s}.jsonl"))}
            for q in A.keys() & B.keys():
                w[pick(q, A[q] or "(empty)", q, B[q] or "(empty)")] += 1
            print(p, "seed", s, w, flush=True)
        d = w["1"] + w["2"]
        print(f"{p}: {na} wins {w['1']}, {nb} wins {w['2']}, ties {w['tie']} -> {nb} wins {w['2']/max(d,1):.0%} of decided")
        json.dump(w, open(f"eval_runs/pairwise_{p}_{na}_vs_{nb}.json", "w"))


if __name__ == "__main__":
    validate() if sys.argv[1] == "validate" else compare(sys.argv[2], sys.argv[3])
