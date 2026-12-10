"""Diagnostic images + judge scores -> offline-DPO preference manifest (Flow-Factory V2) with
relation-aware Pareto pairing (rules: trig_rl/rewards/relations.py, RELATIONS[*].prefers).

    python trig_rl/data/make_dpo_pairs.py --scores "data/diag/scores/qwen_image_21__qwen_new*.jsonl" \
        --images data/diag/images/qwen_image_21 --prompts data/diag/prompts_sub.jsonl \
        --dtm trig_rl/data/dtm.json --out trig_rl/data/dpo_pairs

Several image pools: give every score glob, every image folder and every prompt file; an image is looked up
in the folders in order (pools must not share a data_id).
"""
import argparse
import itertools
import json
import os
import sys
from collections import Counter, defaultdict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from rewards.relations import DTM, prefers  # noqa: E402
from trig.evaluation.score_io import load_scores, pair_points  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scores", nargs="+", required=True)
    ap.add_argument("--images", nargs="+", required=True, help="image folders, searched in order")
    ap.add_argument("--prompts", nargs="+", required=True, help="prompt files; only these data_ids are paired")
    ap.add_argument("--dtm", default=None)
    ap.add_argument("--margin", type=float, default=0.05)
    ap.add_argument("--max-pairs-per-prompt", type=int, default=2)
    ap.add_argument("--multiple-of", type=int, default=1, help="drop the lowest-margin pairs so the count is a multiple of this "
                    "(the offline trainers need processes x gradient_accumulation_steps to divide it)")
    ap.add_argument("--rule", choices=["relation", "mean", "pareto"], default="relation",
                    help="relation: the DTM relation rule (default); mean: mean of the two scores higher by >= margin, a dimension "
                         "may get worse (ablation); pareto: plain dominance for every pair, no relation-specific rule (ablation)")
    ap.add_argument("--max-pairs", type=int, default=0, help="keep a random subset of this many pairs (0 = all), to match another run's size")
    ap.add_argument("--seed", type=int, default=0, help="seed of the --max-pairs subset")
    ap.add_argument("--out", default="trig_rl/data/dpo_pairs")
    args = ap.parse_args()

    prompts = {r["data_id"]: r for path in args.prompts for r in (json.loads(l) for l in open(path, encoding="utf-8") if l.strip())}
    dtm = DTM.load(args.dtm) if args.dtm else None
    roots = [os.path.abspath(r) for r in args.images]
    path_of = {}  # (data_id, seed) -> image path
    by_prompt = defaultdict(list)  # data_id -> [(seed, (sa, sb))]
    for pair, pts in pair_points(load_scores(args.scores)).items():
        for did, seed, sa, sb in pts:
            if did not in prompts:
                continue
            path = next((p for p in (os.path.join(r, f"{did}_s{seed}.png") for r in roots) if os.path.exists(p)), None)
            if path:
                path_of[(did, seed)] = path
                by_prompt[did].append((seed, (sa, sb)))

    os.makedirs(args.out, exist_ok=True)
    stats, rows = Counter(), []
    for did, items in sorted(by_prompt.items()):
        if len(items) < 2:
            continue
        a, b = prompts[did]["dimensions"]
        rel, dom = dtm.relation(a, b, default="undefined") if dtm else ("undefined", None)
        if args.rule == "mean":
            ok = lambda w, l: sum(w) - sum(l) >= 2 * args.margin
        elif args.rule == "pareto":
            ok = lambda w, l: prefers(w, l, "undefined", None, args.margin)
        else:
            ok = lambda w, l: prefers(w, l, rel, dom, args.margin)
        cands = [(sum(w) - sum(l), sw, sl, w, l) for (sw, w), (sl, l) in itertools.permutations(items, 2) if ok(w, l)]
        for m, sw, sl, w, l in sorted(cands, key=lambda x: -x[0])[:args.max_pairs_per_prompt]:
            rows.append((m, rel, {
                "schema_version": 2, "input": {"prompt": prompts[did]["prompt"], "media": []},
                "supervision": {"type": "preference",
                                "chosen": {"media": [{"type": "image", "path": path_of[(did, sw)]}]},
                                "rejected": {"media": [{"type": "image", "path": path_of[(did, sl)]}]}},
                "metadata": {"data_id": did, "pair": f"{a}_{b}", "relation": rel, "dominant": dom,
                             "chosen_scores": {a: round(w[0], 2), b: round(w[1], 2)}, "rejected_scores": {a: round(l[0], 2), b: round(l[1], 2)},
                             "margin": round(m, 2)}}))
    if args.max_pairs and len(rows) > args.max_pairs:
        import random
        rows = [rows[i] for i in sorted(random.Random(args.seed).sample(range(len(rows)), args.max_pairs))]
    drop = len(rows) % args.multiple_of
    if drop:
        cut = sorted(range(len(rows)), key=lambda i: rows[i][0])[:drop]
        rows = [r for i, r in enumerate(rows) if i not in cut]
    with open(os.path.join(args.out, "train.jsonl"), "w", encoding="utf-8") as f:
        for _, rel, row in rows:
            stats[rel] += 1
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"prompts with >=2 images: {sum(len(v) >= 2 for v in by_prompt.values())}, pairs: {sum(stats.values())}, by relation: {dict(stats)} -> {args.out}/train.jsonl")


if __name__ == "__main__":
    main()
