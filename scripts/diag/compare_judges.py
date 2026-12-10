"""Compare two judges that scored the same images (e.g. Qwen3.8-27B vs Qwen4-35B-A3B, both protocol `criteria`).

Per image set: health of the new judge's answers (rows without a score, rows whose first token's top logprobs hold no
rating word -- trig.judge.logprobs_to_score then returns 0.0 -- and its most common first tokens), mean and spread
per dimension under each judge, and Pearson / Spearman agreement per dimension. With two or more sets, the first is
the baseline: each later set's gain over it under both judges, overall and per dimension, and how well the two
judges agree on which images went up. Numbers rounded to 2 decimals.

    python scripts/diag/compare_judges.py --old-name qwen38 --new-name qwen4 \
        --set baseline "trig_rl/data/dpo_eval/scores/*.jsonl" "trig_rl/data/qwen4_check/baseline/scores/*.jsonl" \
        --set "round 2 ep2" "trig_rl/data/iter_eval/r2_ckpt2/scores/*.jsonl" "trig_rl/data/qwen4_check/r2_ckpt2/scores/*.jsonl"
"""
import argparse
import glob
import json
import os
import sys
from collections import Counter

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from trig.dimensions import DIMS  # noqa: E402
from trig.evaluation.score_io import load_scores  # noqa: E402


def r2(x):
    return round(float(x), 2) + 0.0  # no "-0.00"


def spearman(a, b):
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


def health(pattern):
    rows = [json.loads(l) for p in sorted(glob.glob(pattern)) for l in open(p, encoding="utf-8") if l.strip()]
    no_score = sum(r.get("score") is None for r in rows)
    no_word = sum(r.get("score") is not None and not r.get("word_probs") for r in rows)
    firsts = Counter(r.get("first_token") for r in rows if r.get("score") is not None)
    errors = Counter(str(r.get("error"))[:80] for r in rows if r.get("score") is None)
    return len(rows), no_score, no_word, firsts.most_common(8), errors.most_common(3)


def flat(scores):  # {(pair, did, seed, dim): score} for images scored on both of their dimensions
    return {(*k, d): s for k, v in scores.items() if len(v) == 2 for d, s in v.items()}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--set", nargs=3, action="append", required=True, metavar=("LABEL", "OLD_GLOB", "NEW_GLOB"),
                    help="one image set scored by both judges; the first set is the baseline for the gains")
    ap.add_argument("--old-name", default="old")
    ap.add_argument("--new-name", default="new")
    ap.add_argument("--json", default=None)
    args = ap.parse_args()
    o, n = args.old_name, args.new_name
    out, sets = {}, []

    for label, old_glob, new_glob in args.set:
        rows, no_score, no_word, firsts, errors = health(new_glob)
        print(f"== {label}: {n} wrote {rows} rows; no score {no_score}, no rating word in the top logprobs {no_word}")
        print(f"   {n} first tokens: {firsts}")
        if errors:
            print(f"   errors: {errors}")
        old, new = flat(load_scores([old_glob])), flat(load_scores([new_glob]))
        keys = sorted(set(old) & set(new))
        print(f"   image-dims scored by both: {len(keys)} (old {len(old)}, new {len(new)})")
        s = {"rows": rows, "no_score": no_score, "no_rating_word": no_word, "n": len(keys), "dims": {}}
        print(f"   {'dim':6} {'n':>5} {o + ' mean':>12} {n + ' mean':>12} {o + ' sd':>10} {n + ' sd':>10} {'pearson':>8} {'spearman':>9}")
        for d in DIMS:
            kd = [k for k in keys if k[3] == d]
            if len(kd) < 3:
                continue
            a, b = np.array([old[k] for k in kd]), np.array([new[k] for k in kd])
            row = {"n": len(kd), "old_mean": r2(a.mean()), "new_mean": r2(b.mean()), "old_sd": r2(a.std()), "new_sd": r2(b.std()),
                   "pearson": r2(np.corrcoef(a, b)[0, 1]), "spearman": r2(spearman(a, b))}
            s["dims"][d] = row
            print(f"   {d:6} {row['n']:5d} {row['old_mean']:12.2f} {row['new_mean']:12.2f} {row['old_sd']:10.2f} {row['new_sd']:10.2f} "
                  f"{row['pearson']:8.2f} {row['spearman']:9.2f}")
        a, b = np.array([old[k] for k in keys]), np.array([new[k] for k in keys])
        s["all_dims"] = {"old_mean": r2(a.mean()), "new_mean": r2(b.mean()), "pearson": r2(np.corrcoef(a, b)[0, 1]),
                         "spearman": r2(spearman(a, b))}
        print(f"   all dims: {o} mean {s['all_dims']['old_mean']:.2f}, {n} mean {s['all_dims']['new_mean']:.2f}, "
              f"pearson {s['all_dims']['pearson']:.2f}, spearman {s['all_dims']['spearman']:.2f}")
        out[label] = s
        sets.append((label, old, new))

    if len(sets) > 1:
        _, bo, bn = sets[0]
        print(f"\n== gains over {sets[0][0]} (same image ids, both dimensions)")
        for label, ro, rn in sets[1:]:
            keys = sorted(set(bo) & set(bn) & set(ro) & set(rn))
            img = sorted({k[:3] for k in keys})
            per_img = {i: [k for k in keys if k[:3] == i] for i in img}
            img = [i for i in img if len(per_img[i]) == 2]
            go = np.array([np.mean([ro[k] - bo[k] for k in per_img[i]]) for i in img])
            gn = np.array([np.mean([rn[k] - bn[k] for k in per_img[i]]) for i in img])
            both = (np.abs(go) > 0.05) & (np.abs(gn) > 0.05)
            g = {"images": len(img), "old_gain": r2(go.mean()), "new_gain": r2(gn.mean()),
                 "per_image_pearson": r2(np.corrcoef(go, gn)[0, 1]),
                 "same_direction_where_both_moved": r2(np.mean(np.sign(go[both]) == np.sign(gn[both]))) if both.any() else None,
                 "dims": {}}
            for d in DIMS:
                kd = [k for k in keys if k[3] == d]
                if kd:
                    g["dims"][d] = {"old": r2(np.mean([ro[k] - bo[k] for k in kd])), "new": r2(np.mean([rn[k] - bn[k] for k in kd]))}
            out[label]["gain"] = g
            print(f"   {label}: {g['images']} images; gain {o} {g['old_gain']:+.2f}, {n} {g['new_gain']:+.2f}; "
                  f"per-image gain correlation {g['per_image_pearson']:.2f}; same direction where both moved >0.05: "
                  f"{g['same_direction_where_both_moved']}")
            print("   " + "  ".join(f"{d} {v['old']:+.2f}/{v['new']:+.2f}" for d, v in g["dims"].items()) + f"   ({o}/{n})")

    if args.json:
        os.makedirs(os.path.dirname(os.path.abspath(args.json)), exist_ok=True)
        json.dump(out, open(args.json, "w"), indent=1)
        print(f"wrote {args.json}")


if __name__ == "__main__":
    main()
