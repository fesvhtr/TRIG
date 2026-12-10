"""Paired comparison of judge scores against a baseline: same (pair, data_id, seed), both dimensions scored.
Per run: overall (per-image mean of the two dimensions), min of the two, each dimension, each pair, with
bootstrap 95% intervals over images; numbers rounded to 2 decimals.

    # benchmark: LoRAs vs the trvg baseline (2,100 test prompts, seed 0)
    python trig_rl/scripts/compare_scores.py --base "trig_rl/data/dpo_eval/scores/*.jsonl" \
        --run "seed DPO ep2=trig_rl/data/dpo_eval/ckpt2/scores/*.jsonl" --run "rewrite SFT ep4=trig_rl/data/rewrite_eval/sft_ckpt4/scores/*.jsonl"
    # training prompts: LoRAs vs the pool's own seed-0 images
    python trig_rl/scripts/compare_scores.py --base "trig_rl/data/dpo_pool/scores/*.jsonl" --seed 0 \
        --prompts trig_rl/data/dpo_pool_rewrite/pool_prompts.jsonl --run "seed DPO ep2=trig_rl/data/train_check/seed_dpo_ep2/scores/*.jsonl"
"""
import argparse
import json
import os
import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from trig.dimensions import DIMS  # noqa: E402
from trig.evaluation.score_io import load_scores  # noqa: E402


def ci(x, rng, n):
    x = np.asarray(x, float)
    m = x[rng.integers(0, len(x), (n, len(x)))].mean(1)
    return float(x.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def r2(x):
    return round(x, 2) + 0.0  # no "-0.00"


def fmt(c):
    return f"{r2(c[0]):+.2f} [{r2(c[1]):+.2f}, {r2(c[2]):+.2f}]"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", nargs="+", required=True, help="baseline score globs")
    ap.add_argument("--run", action="append", required=True, help="NAME=GLOB[,GLOB...] (repeatable)")
    ap.add_argument("--seed", type=int, default=0, help="seed to compare (-1 = all seeds the run has)")
    ap.add_argument("--prompts", default=None, help="restrict to these data_ids")
    ap.add_argument("--bootstrap", type=int, default=2000)
    ap.add_argument("--per-pair", action="store_true", help="print the per-pair table")
    ap.add_argument("--json", default=None, help="also write the summary here")
    args = ap.parse_args()

    rng = np.random.default_rng(0)
    seed = None if args.seed < 0 else args.seed
    ids = {json.loads(l)["data_id"] for l in open(args.prompts, encoding="utf-8") if l.strip()} if args.prompts else None
    base = load_scores(args.base, seed=seed)
    full = {k: v for k, v in base.items() if len(v) == 2 and (ids is None or k[1] in ids)}
    print(f"baseline: {len(full)} images with both dimensions, overall {np.mean([np.mean(list(v.values())) for v in full.values()]):.2f}, "
          f"min of two {np.mean([min(v.values()) for v in full.values()]):.2f}")

    summary, pair_tab = {}, {}
    for spec in args.run:
        name, _, globs = spec.partition("=")
        run = load_scores(globs.split(","), seed=seed)
        keys = sorted(k for k in run if k in full and len(run[k]) == 2)
        if not keys:
            print(f"\n== {name}: no image in common with the baseline")
            continue
        d_mean = np.array([np.mean([run[k][d] - full[k][d] for d in run[k]]) for k in keys])
        d_min = np.array([min(run[k].values()) - min(full[k].values()) for k in keys])
        by_dim, by_pair = defaultdict(list), defaultdict(list)
        for k, dm in zip(keys, d_mean):
            by_pair[k[0]].append(dm)
            for d in run[k]:
                by_dim[d].append(run[k][d] - full[k][d])
        pairs = {p: ci(v, rng, 1000) for p, v in sorted(by_pair.items())}
        s = {"n": len(keys), "overall": ci(d_mean, rng, args.bootstrap), "min_of_two": ci(d_min, rng, args.bootstrap),
             "dims": {d: ci(by_dim[d], rng, args.bootstrap) for d in DIMS if by_dim[d]},
             "pairs_up": sum(c[1] > 0 for c in pairs.values()), "pairs_down": sum(c[2] < 0 for c in pairs.values()),
             "n_pairs": len(pairs), "images_up": float(np.mean(d_mean > 0)), "images_down": float(np.mean(d_mean < 0))}
        summary[name], pair_tab[name] = s, {p: c[0] for p, c in pairs.items()}
        print(f"\n== {name}: {s['n']} images")
        print(f"  overall {fmt(s['overall'])}   min of two {fmt(s['min_of_two'])}")
        print("  " + "  ".join(f"{d} {r2(c[0]):+.2f}" for d, c in s["dims"].items()))
        print(f"  pairs with interval above 0: {s['pairs_up']}/{s['n_pairs']}, below 0: {s['pairs_down']}/{s['n_pairs']}; "
              f"images up {s['images_up']:.2f}, down {s['images_down']:.2f}")

    if args.per_pair and pair_tab:
        names = list(pair_tab)
        print("\nper pair (mean of the two dimensions):")
        print("pair".ljust(12) + "".join(n[:18].rjust(20) for n in names))
        for p in sorted({p for t in pair_tab.values() for p in t}):
            print(p.ljust(12) + "".join((f"{r2(pair_tab[n][p]):+.2f}" if p in pair_tab[n] else "-").rjust(20) for n in names))
    if args.json:
        rnd = lambda x: [round(v, 2) for v in x] if isinstance(x, tuple) else round(x, 2) if isinstance(x, float) else x
        out = {n: {k: ({d: rnd(c) for d, c in v.items()} if isinstance(v, dict) else rnd(v)) for k, v in s.items()}
               for n, s in summary.items()}
        out["_pairs"] = {n: {p: round(v, 2) for p, v in t.items()} for n, t in pair_tab.items()}
        os.makedirs(os.path.dirname(os.path.abspath(args.json)), exist_ok=True)
        json.dump(out, open(args.json, "w"), indent=1)
        print(f"wrote {args.json}")


if __name__ == "__main__":
    main()
