"""
make_manifest.py — write the gate manifest for a candidate vs a previous version from the standard file names.

    python3 -m evals.make_manifest CANDIDATE [--previous v10] [--sets bal,sym]

Writes eval_runs/gate_{set}_{CANDIDATE}_vs_{previous}.json. Run `python3 -m evals.release_gate <that file>` next.
The symptom set's own summaries have no val loss, so its manifest reads val loss from the balanced
summaries ("val_summary"): same val.bin, same number, no threshold touched.
"""
import argparse
import json


def version(name, p, val_from=None):
    v = {"name": name,
         "eval": [f"eval_runs/{p}_{name}_s{i}.jsonl" for i in range(3)],
         "judge": [f"eval_runs/{p}_judge_{name}_s{i}.jsonl" for i in range(3)],
         "summary": [f"eval_runs/{p}_{name}_s{i}.summary.json" for i in range(3)]}
    if val_from:
        v["val_summary"] = [f"eval_runs/{val_from}_{name}_s{i}.summary.json" for i in range(3)]
    return v


def manifest(cand, prev, p):
    val_from = None if p == "bal" else "bal"
    return {"candidate": version(cand, p, val_from), "previous": version(prev, p, val_from),
            "agreement": "eval_runs/agreement.json"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("candidate")
    ap.add_argument("--previous", default="v10")
    ap.add_argument("--sets", default="bal,sym")
    a = ap.parse_args()
    for p in a.sets.split(","):
        out = f"eval_runs/gate_{p}_{a.candidate}_vs_{a.previous}.json"
        json.dump(manifest(a.candidate, a.previous, p), open(out, "w"), indent=1)
        print(out)


if __name__ == "__main__":
    main()
