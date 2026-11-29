"""Judge scores -> dtm.json: relation type per dimension pair.

Default (`--calibration quantile`): each score becomes a percentile of its own dimension, pooled over
every pair that dimension appears in, and the pair is classified on percentiles
(`classify_pair_calibrated`). The relation then says how this pairing moves each dimension relative
to its usual level, whatever the judge's scale. The percentile tables are saved under `reference`
so the rewards can use the same scale. `stability` is the share of bootstrap resamples of the
pair's images that give the same type and dominant dimension.

`--calibration absolute` is the paper's Relationator rule (fixed 0.8 / 0.5 score thresholds).

    python trig_rl/relations/build_dtm.py --scores "data/diag/scores/qwen_image_21__criteria*.jsonl" --seed 0 --out trig_rl/data/dtm.json
"""
import argparse
import json
import os
import sys
from collections import Counter, defaultdict

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from trig.evaluation.relation_rules import (CALIBRATED, THRESHOLDS, classify_pair, classify_pair_calibrated,  # noqa: E402
                                            reference_quantiles, to_percentile)
from trig.evaluation.score_io import load_scores, pair_arrays  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scores", nargs="+", required=True, help="score jsonl files or globs (one protocol)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=None, help="only this generation seed (default: all)")
    ap.add_argument("--calibration", choices=["quantile", "absolute"], default="quantile")
    ap.add_argument("--bootstrap", type=int, default=500, help="resamples for `stability` (0 = skip)")
    for k, v in {**THRESHOLDS, **CALIBRATED}.items():
        ap.add_argument(f"--{k}", type=float, default=v)
    args = ap.parse_args()
    quantile = args.calibration == "quantile"
    thr = {k: getattr(args, k) for k in (CALIBRATED if quantile else THRESHOLDS)}
    classify = classify_pair_calibrated if quantile else classify_pair

    arrays = pair_arrays(load_scores(args.scores, seed=args.seed))
    out = {"calibration": args.calibration, "thresholds": {k: round(v, 2) for k, v in thr.items()}, "sources": args.scores}
    if quantile:
        pooled = defaultdict(list)
        for pair, pts in arrays.items():
            for dim, col in zip(pair.split("_"), pts.T):
                pooled[dim].extend(col)
        ref = {dim: reference_quantiles(v) for dim, v in pooled.items()}
        # lookup table, kept at the 3 decimals of the raw scores
        out["reference"] = {dim: [round(float(x), 3) for x in q] for dim, q in sorted(ref.items())}
        arrays = {pair: np.column_stack([to_percentile(pts[:, i], out["reference"][d]) for i, d in enumerate(pair.split("_"))])
                  for pair, pts in arrays.items()}

    rng = np.random.default_rng(0)
    out["pairs"] = {}
    for pair, pts in sorted(arrays.items()):
        a, b = pair.split("_")
        rel, dom, info = classify(pts[:, 0], pts[:, 1], thr)
        if args.bootstrap:
            same = 0
            for _ in range(args.bootstrap):
                s = pts[rng.integers(0, len(pts), len(pts))]
                same += classify(s[:, 0], s[:, 1], thr)[:2] == (rel, dom)
            info["stability"] = round(same / args.bootstrap, 2)
        out["pairs"][pair] = {**info, "type": rel, "dominant": [a, b][dom] if dom is not None else None}
        print(f"{pair:12s} " + " ".join(f"{k}={v}" for k, v in info.items()) + f" -> {rel}" + (f" (dominant {[a, b][dom]})" if dom is not None else ""))
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    json.dump(out, open(args.out, "w", encoding="utf-8"), indent=2)
    print("summary:", dict(Counter(v["type"] for v in out["pairs"].values())), "->", args.out)


if __name__ == "__main__":
    main()
