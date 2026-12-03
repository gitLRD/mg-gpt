"""
live_canary.py — ask the DEPLOYED model a fixed set of questions and check the replies.

Why: the trailing-space bug (two-thirds of live replies empty) only existed in the deployed
handler; every offline eval looked fine. This is the post-release check that catches that kind
of thing, plus a rough drift check on reply length and topic leakage.

    python -m evals.live_canary [--n 36] [--questions data/eval/balanced_questions.jsonl]

One fresh connection per question (the handler keeps chat history per connection). Questions are
sent with log=false so they never reach the QLOG log. The handler replaces an empty reply with
a stock fallback line, so those lines are counted as empty here.
Exit code: 0 healthy, 1 a health check failed.
"""
import argparse
import asyncio
import json
import random
import statistics
import sys
import time

import websockets

from evals.topics import intrusion_rates

URL = "wss://1hy06rtzql.execute-api.eu-west-2.amazonaws.com/prod"
FALLBACKS = (
    "Hmm, you've lost me",
    "Need more from you. Year, model, exact symptom.",
    "Tell me more — what are you starting with",
    "Tell me more — I didn't quite catch that.",
)
EMPTY_MAX = 0.05          # same bar as the release gate
MIN_WORDS_MEDIAN = 15     # offline replies run ~60 words; far below this means something broke


async def ask_one(q, timeout=180):
    """Return (reply, seconds). Retries the connect once: the first call after a deploy can 504."""
    for attempt in range(2):
        try:
            async with websockets.connect(URL, open_timeout=120) as ws:
                t0 = time.time()
                await ws.send(json.dumps({"message": q, "log": False}))
                while True:
                    msg = json.loads(await asyncio.wait_for(ws.recv(), timeout))
                    if msg.get("type") == "response":
                        return msg["text"], time.time() - t0
                    if msg.get("type") == "error":
                        return "", time.time() - t0
        except Exception as e:  # noqa: BLE001
            if attempt == 1:
                print(f"  connection failed: {e}", file=sys.stderr)
                return "", 0.0
    return "", 0.0


def is_empty(reply):
    return (not reply.strip()) or any(reply.startswith(f) for f in FALLBACKS)


def sample(path, n, seed):
    rows = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
    random.Random(seed).shuffle(rows)
    return rows[:n]


async def run(rows):
    out = []
    for i, r in enumerate(rows, 1):
        reply, secs = await ask_one(r["q"])
        out.append(dict(r, clean=reply, seconds=round(secs, 1), empty=is_empty(reply)))
        print(f"[{i}/{len(rows)}] {secs:5.1f}s {'EMPTY' if out[-1]['empty'] else 'ok   '} {r['q'][:60]}", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=36)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--questions", default="data/eval/balanced_questions.jsonl")
    ap.add_argument("--out", default=None, help="default eval_runs/canary_<unixtime>.jsonl")
    a = ap.parse_args()
    out = asyncio.run(run(sample(a.questions, a.n, a.seed)))
    path = a.out or f"eval_runs/canary_{int(time.time())}.jsonl"
    with open(path, "w", encoding="utf-8") as f:
        for r in out:
            f.write(json.dumps(r) + "\n")
    empty = sum(r["empty"] for r in out) / len(out)
    words = [len(r["clean"].split()) for r in out if not r["empty"]]
    med = statistics.median(words) if words else 0
    secs = sorted(r["seconds"] for r in out)
    intr = {t: v for t, v in intrusion_rates(out).items() if v is not None}
    worst = sorted(intr.items(), key=lambda kv: -kv[1])[:3]
    print(f"\nreplies: {len(out)}  empty: {empty:.1%} (max {EMPTY_MAX:.0%})  median words: {med}  "
          f"median latency {secs[len(secs)//2]:.1f}s  p90 {secs[int(len(secs)*0.9)]:.1f}s")
    print("highest intrusion (informational, n is small): " + ", ".join(f"{t} {v:.0%}" for t, v in worst))
    ok = empty <= EMPTY_MAX and med >= MIN_WORDS_MEDIAN
    print("CANARY:", "HEALTHY" if ok else "FAILED", f"-> {path}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
