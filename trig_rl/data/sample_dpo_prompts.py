"""Balanced sample of the training prompts for the offline-DPO image pool: N prompts per dimension pair.

    python trig_rl/data/sample_dpo_prompts.py --per-pair 50 --out trig_rl/data/dpo_pool/prompts.jsonl

Scaled pool (2026-12-04): every clean training prompt not generated yet, plus the list of all clean prompts
(old pool and new) that make_dpo_pairs.py pairs over:

    python trig_rl/data/sample_dpo_prompts.py --per-pair 0 --drop-leaked --exclude trig_rl/data/dpo_pool/prompts.jsonl \
        --out trig_rl/data/dpo_pool_full/prompts.jsonl --out-all trig_rl/data/dpo_pool_full/prompts_all.jsonl
"""
import argparse
import json
import os
import random
import sys
from collections import Counter, defaultdict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))


def read_jsonl(path):
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]


def write_jsonl(path, rows):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompts", default="trig_rl/data/train_prompts/train_prompts.jsonl")
    ap.add_argument("--per-pair", type=int, default=50, help="0 = every prompt")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--drop-leaked", action="store_true", help="drop prompts that are leaked LLM replies (LEAKED_REPLY)")
    ap.add_argument("--exclude", nargs="*", default=[], help="prompt files whose data_ids are already generated")
    ap.add_argument("--out", default="trig_rl/data/dpo_pool/prompts.jsonl")
    ap.add_argument("--out-all", default=None, help="also write every clean prompt, excluded ones included")
    args = ap.parse_args()

    rows = read_jsonl(args.prompts)
    if args.drop_leaked:
        from trig_rl.data.make_direct_align_data import LEAKED_REPLY
        n = len(rows)
        rows = [r for r in rows if not LEAKED_REPLY.search(r["prompt"])]
        print(f"leaked replies dropped: {n - len(rows)}")
    clean_ids = {r["data_id"] for r in rows}
    excluded = {r["data_id"] for path in args.exclude for r in read_jsonl(path)}
    if args.out_all:
        write_jsonl(args.out_all, rows)
        print(f"{len(rows)} clean prompts -> {args.out_all}")

    by_pair = defaultdict(list)
    for r in rows:
        if r["data_id"] not in excluded:
            by_pair["_".join(r["dimensions"])].append(r)
    rng = random.Random(args.seed)
    out = []
    for pair in sorted(by_pair):
        k = len(by_pair[pair]) if args.per_pair <= 0 else min(args.per_pair, len(by_pair[pair]))
        out += rng.sample(by_pair[pair], k) if k < len(by_pair[pair]) else by_pair[pair]
    write_jsonl(args.out, out)
    counts = Counter("_".join(r["dimensions"]) for r in out)
    print(f"excluded {len(excluded & clean_ids)} already generated; {len(by_pair)} pairs, {len(out)} prompts "
          f"({min(counts.values())}-{max(counts.values())} per pair) -> {args.out}")


if __name__ == "__main__":
    main()
