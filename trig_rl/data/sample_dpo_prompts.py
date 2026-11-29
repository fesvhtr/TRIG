"""Balanced sample of the training prompts for the offline-DPO image pool: N prompts per dimension pair.

    python trig_rl/data/sample_dpo_prompts.py --per-pair 50 --out trig_rl/data/dpo_pool/prompts.jsonl
"""
import argparse
import json
import os
import random
from collections import defaultdict


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompts", default="trig_rl/data/train_prompts/train_prompts.jsonl")
    ap.add_argument("--per-pair", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="trig_rl/data/dpo_pool/prompts.jsonl")
    args = ap.parse_args()

    by_pair = defaultdict(list)
    for l in open(args.prompts, encoding="utf-8"):
        if l.strip():
            r = json.loads(l)
            by_pair["_".join(r["dimensions"])].append(r)
    rng = random.Random(args.seed)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    n = 0
    with open(args.out, "w", encoding="utf-8") as f:
        for pair in sorted(by_pair):
            for r in rng.sample(by_pair[pair], min(args.per_pair, len(by_pair[pair]))):
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
                n += 1
    print(f"{len(by_pair)} pairs, {n} prompts -> {args.out}")


if __name__ == "__main__":
    main()
