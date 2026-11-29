"""TRIG text-to-image prompts -> Flow-Factory online dataset (train.jsonl / test.jsonl).

Rows: {"prompt", "data_id", "pair", "relation", "dominant", "subprompts"}; the non-prompt columns reach
the reward as the per-sample `metadata` JSON. `relation`/`dominant` come from a DTM json (build_dtm.py);
without --dtm every pair is "undefined" (plain mean reward). `subprompts` (JSON text of {dim: note}, from
scripts/diag/make_subprompts.py) are passed to the criteria judge, as in the evaluation scores.

    python trig_rl/data/make_grpo_dataset.py --dtm trig_rl/data/dtm.json --subprompts data/diag/subprompts.jsonl --out trig_rl/data/grpo

With --train-prompts (make_train_prompts.py output) the training rows are those prompts and the benchmark
is only sampled for test.jsonl (--test-per-pair each, for the in-training eval); give both sub-prompt files:

    ... --train-prompts trig_rl/data/train_prompts/train_prompts.jsonl \
        --subprompts data/diag/subprompts.jsonl trig_rl/data/train_prompts/subprompts.jsonl

test.jsonl is written round-robin over the pairs, so any leading slice of it (eval max_dataset_size) is balanced.
"""
import argparse
import json
import os
import random
import sys
from collections import defaultdict

from datasets import load_dataset

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from rewards.relations import DTM  # noqa: E402
from trig.dimensions import EXCLUDED_DIMS  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="RISys-Lab/TRIG")
    ap.add_argument("--split", default="text_to_image")
    ap.add_argument("--exclude", nargs="*", default=list(EXCLUDED_DIMS))
    ap.add_argument("--dtm", default=None)
    ap.add_argument("--subprompts", nargs="*", default=None, help="sub-prompt files (keyed by data_id), e.g. data/diag/subprompts.jsonl")
    ap.add_argument("--train-prompts", default=None, help="training-only prompts (make_train_prompts.py); the benchmark then only feeds test.jsonl")
    ap.add_argument("--test-per-pair", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="trig_rl/data/grpo")
    args = ap.parse_args()

    dtm = DTM.load(args.dtm) if args.dtm else None
    hints = {}
    for path in args.subprompts or []:
        hints.update({r["data_id"]: r["subprompts"] for r in map(json.loads, open(path, encoding="utf-8"))})

    def rows_by_pair(records):
        rows = defaultdict(list)
        for r in records:
            a, b = r["dimensions"]
            if a in args.exclude or b in args.exclude:
                continue
            rel, dom = dtm.relation(a, b, default="undefined") if dtm else ("undefined", None)
            row = {"prompt": r["prompt"], "data_id": r["data_id"], "pair": f"{a}_{b}", "relation": rel, "dominant": dom}
            if args.subprompts:
                if r["data_id"] not in hints:
                    raise SystemExit(f"no sub-prompt for {r['data_id']}")
                row["subprompts"] = json.dumps(hints[r["data_id"]], ensure_ascii=False)   # a string: the keys differ per pair and Arrow needs one type per column
            rows[f"{a}_{b}"].append(row)
        return rows

    rng = random.Random(args.seed)
    bench = rows_by_pair(load_dataset(args.dataset, split=args.split).remove_columns(["image"]))
    for pair in sorted(bench):
        rng.shuffle(bench[pair])
    test = {pair: bench[pair][:args.test_per_pair] for pair in sorted(bench)}
    if args.train_prompts:
        train = rows_by_pair(map(json.loads, open(args.train_prompts, encoding="utf-8")))
    else:
        train = {pair: bench[pair][args.test_per_pair:] for pair in sorted(bench)}
    os.makedirs(args.out, exist_ok=True)
    counts = {"train": 0, "test": 0}
    with open(os.path.join(args.out, "train.jsonl"), "w", encoding="utf-8") as f:
        for pair in sorted(train):
            for r in train[pair]:
                f.write(json.dumps(r, ensure_ascii=False) + "\n"); counts["train"] += 1
    with open(os.path.join(args.out, "test.jsonl"), "w", encoding="utf-8") as f:
        for i in range(args.test_per_pair):
            for pair in sorted(test):
                if i < len(test[pair]):
                    f.write(json.dumps(test[pair][i], ensure_ascii=False) + "\n"); counts["test"] += 1
    print(f"{len(train)} train pairs, {len(test)} test pairs -> {counts} in {args.out}")


if __name__ == "__main__":
    main()
