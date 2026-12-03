"""
pull_qlog.py — collect the questions visitors chose to log (the site's "log questions" tick box)
from the Lambda's CloudWatch log into an eval question file.

    python -m evals.pull_qlog [--days 90] [--out data/eval/real_questions.jsonl]

Output rows match the other question files ({"q", "topic", "source"}); `topic` is the lexicon's
primary topic or null. The file holds visitors' own words, so it is gitignored: never commit it.
Needs the AWS CLI configured for the account that hosts the Lambda.
"""
import argparse
import json
import subprocess
import time

from evals.topics import primary_topic

LOG_GROUP = "/aws/lambda/mg-gpt-handler"
REGION = "eu-west-2"


def parse_events(messages):
    """QLOG lines -> unique, non-empty question strings in first-seen order."""
    seen, out = set(), []
    for m in messages:
        if "QLOG " not in m:
            continue
        try:
            q = json.loads(m.split("QLOG ", 1)[1])["q"].strip()
        except (ValueError, KeyError):
            continue
        if q and q.lower() not in seen:
            seen.add(q.lower())
            out.append(q)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=int, default=90)
    ap.add_argument("--out", default="data/eval/real_questions.jsonl")
    a = ap.parse_args()
    start = int((time.time() - a.days * 86400) * 1000)
    res = subprocess.run(
        ["aws", "logs", "filter-log-events", "--log-group-name", LOG_GROUP, "--filter-pattern", "QLOG",
         "--region", REGION, "--start-time", str(start), "--query", "events[].message", "--output", "json"],
        capture_output=True, text=True, check=True)
    qs = parse_events(json.loads(res.stdout))
    with open(a.out, "w", encoding="utf-8") as f:
        for q in qs:
            f.write(json.dumps({"q": q, "topic": primary_topic(q), "source": "real"}) + "\n")
    print(f"{len(qs)} unique logged questions -> {a.out}")
    if len(qs) < 30:
        print("Too few to score anything (need ~30+); keep collecting.")


if __name__ == "__main__":
    main()
