"""Prompt rewrites -> training data that teaches Qwen-Image-2.1 to draw, from the ORIGINAL prompt, what it
draws from a rewrite of that prompt.

The rewrite check (2026-11-29; 207 pool prompts x seeds 0-3; trig_rl/data/rewrite_prompts.py rewrites with
Qwen3.8-27B, the judge still scores against the original prompt) put rewrite images at +0.06 over images of
the original prompt, and the best of 4 rewrite images at +0.10, above the +0.08 best-of-8 ceiling of the
seed-selection DPO pool. Two supervisions are built from the same images, both conditioned on the original
prompt:

  dpo  chosen = a rewrite image, rejected = an original-prompt image of the same prompt, paired with the
       relation rule of make_dpo_pairs.py (prefers(), --margin, top --max-pairs-per-prompt by margin). The
       rule and the trainer config match the seed-selection run, so where `chosen` comes from is the only
       change.
  sft  target = a rewrite image that the relation rule prefers over the per-dimension mean of the prompt's
       original-prompt images; flow-matching SFT on it.

    # 1. prompt lists: the clean pool (leaked-reply prompts dropped) and the part not generated yet
    python trig_rl/data/make_rewrite_data.py prompts
    # 2. rewrite, generate and judge (trig_rl/scripts/submit_rewrite_train.sh), then
    python trig_rl/data/make_rewrite_data.py build --dtm trig_rl/data/dtm.json

Result (2026-12-03): +0.08 in the pool, but +0.01 (DPO) and 0.00 (SFT) on the benchmark. `build` also takes other
candidate pools in the same layout, e.g. switch images (trig_rl/scripts/submit_switch_train.sh: first K denoising
steps on the rewrite, the rest on the original prompt), with --same-seed (chosen and rejected share the initial
noise) and --guard-dims (the candidate must not score lower on, e.g., IQ-R / IQ-A, judged through `guard-prompts`).
"""
import argparse
import json
import os
import sys
from collections import Counter, defaultdict

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from trig.evaluation.score_io import load_scores, pair_points  # noqa: E402
from trig_rl.data.make_direct_align_data import LEAKED_REPLY  # noqa: E402
from trig_rl.rewards.relations import DTM, prefers  # noqa: E402

POOL = "trig_rl/data/dpo_pool"
RW = "trig_rl/data/dpo_pool_rewrite"
GEN = "qwen_image_21"


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def write_jsonl(path, rows):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path + ".partial", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    os.replace(path + ".partial", path)


def cmd_prompts(args):
    pool = read_jsonl(args.pool)
    leaked = [r for r in pool if LEAKED_REPLY.search(r["prompt"])]
    unknown = set(args.drop) - {r["data_id"] for r in pool}
    if unknown:
        raise SystemExit(f"--drop ids not in {args.pool}: {sorted(unknown)}")
    clean = [r for r in pool if not LEAKED_REPLY.search(r["prompt"]) and r["data_id"] not in args.drop]
    done = {r["data_id"] for r in read_jsonl(args.done)} if os.path.exists(args.done) else set()
    stray = done - {r["data_id"] for r in clean}
    if stray:
        raise SystemExit(f"{len(stray)} already generated prompts are not in the clean pool: {sorted(stray)[:5]}")
    new = [r for r in clean if r["data_id"] not in done]
    write_jsonl(args.out_all, clean)
    write_jsonl(args.out_new, new)
    print(f"pool {len(pool)}, leaked replies dropped {len(leaked)}, --drop {len(args.drop)}, clean {len(clean)} -> "
          f"{args.out_all}; already generated {len(done)}, to generate {len(new)} -> {args.out_new}")


def pool(root):
    """A pool folder as diag_all_in_one.sh writes it (DIAG_IMAGES=<root>/images, DIAG_SCORES=<root>/scores)."""
    root = os.path.abspath(root)
    return {"images": os.path.join(root, "images", GEN), "scores": [os.path.join(root, "scores", f"{GEN}__criteria*.jsonl")],
            "guard": [os.path.join(root, "scores_guard", f"{GEN}__criteria*.jsonl")]}


def label_of(root):
    name = os.path.basename(os.path.normpath(root))
    return name[len("dpo_pool_"):] if name.startswith("dpo_pool_") else name


def points(score_globs, img_root, ids, label=None):
    """data_id -> {key: (score of dimensions[0], score of dimensions[1])}, images that exist only; key = seed, or
    (label, seed) when a label is given."""
    by = defaultdict(dict)
    for pts in pair_points(load_scores(score_globs)).values():
        for did, seed, sa, sb in pts:
            if did in ids and os.path.exists(os.path.join(img_root, f"{did}_s{seed}.png")):
                by[did][seed if label is None else (label, seed)] = (sa, sb)
    return by


def guard_scores(score_globs):
    """(data_id, seed) -> {dim: score} from a guard judging run (prompts with dimensions = the guard dims)."""
    out = defaultdict(dict)
    for (_, did, seed), d in load_scores(score_globs).items():
        out[(did, seed)].update(d)
    return out


def image(root, did, seed):
    return {"media": [{"type": "image", "path": os.path.join(root, f"{did}_s{seed}.png")}]}


def trim(rows, multiple_of):
    """Drop the lowest-margin rows so the count divides by processes x gradient_accumulation_steps."""
    drop = len(rows) % multiple_of
    if drop:
        cut = set(sorted(range(len(rows)), key=lambda i: rows[i][0])[:drop])
        rows = [r for i, r in enumerate(rows) if i not in cut]
    return rows


def cmd_build(args):
    prompts = {r["data_id"]: r for r in read_jsonl(args.prompts)}
    dtm = DTM.load(args.dtm) if args.dtm else None
    o_pool = pool(args.orig_root)
    orig = points(o_pool["scores"], o_pool["images"], prompts)
    if args.orig_seeds is not None:
        orig = {d: {s: v for s, v in O.items() if s in args.orig_seeds} for d, O in orig.items()}
    c_pools = {label_of(r): pool(r) for r in args.cand_roots}
    if len(c_pools) != len(args.cand_roots):
        raise SystemExit(f"candidate roots need distinct folder names: {args.cand_roots}")
    cand = defaultdict(dict)
    for label, cp in c_pools.items():
        for did, d in points(cp["scores"], cp["images"], prompts, label).items():
            cand[did].update(d)
    both = sorted(d for d in prompts if orig.get(d) and cand.get(d))

    guard_o, guard_c = {}, {}
    if args.guard_dims:
        guard_o = guard_scores(o_pool["guard"])
        for label, cp in c_pools.items():
            guard_c.update({(did, (label, seed)): v for (did, seed), v in guard_scores(cp["guard"]).items()})

    def guarded(did, ckey, ref):
        """ref: the rejected image's guard scores, or the mean over the prompt's original images."""
        g = guard_c.get((did, ckey), {})
        return all(d in g and d in ref and g[d] >= ref[d] - args.guard_tol for d in args.guard_dims)

    dpo, sft = [], []
    gain = defaultdict(list)  # mean of the two dimensions minus the original-prompt mean, per kind of image
    guard_stats = Counter()
    for did in both:
        a, b = prompts[did]["dimensions"]
        rel, dom = dtm.relation(a, b, default="undefined") if dtm else ("undefined", None)
        O, C = orig[did], cand[did]
        o_mean = tuple(float(np.mean([v[i] for v in O.values()])) for i in (0, 1))
        meta = {"data_id": did, "pair": f"{a}_{b}", "relation": rel, "dominant": dom,
                "original_mean": {a: round(o_mean[0], 2), b: round(o_mean[1], 2)}}
        name = (lambda k: f"{k[0]}_s{k[1]}")
        cands = []
        for ck, w in C.items():
            for sl, l in O.items():
                if args.same_seed and ck[1] != sl:
                    continue
                if not prefers(w, l, rel, dom, args.margin):
                    continue
                if args.guard_dims:
                    ok = guarded(did, ck, guard_o.get((did, sl), {}))
                    guard_stats["dpo pass" if ok else "dpo fail"] += 1
                    if not ok:
                        continue
                cands.append((sum(w) - sum(l), ck, sl, w, l))
        for m, ck, sl, w, l in sorted(cands, key=lambda x: -x[0])[:args.max_pairs_per_prompt]:
            dpo.append((m, rel, {
                "schema_version": 2, "input": {"prompt": prompts[did]["prompt"], "media": []},
                "supervision": {"type": "preference", "chosen": image(c_pools[ck[0]]["images"], did, ck[1]),
                                "rejected": image(o_pool["images"], did, sl)},
                "metadata": {**meta, "chosen": name(ck), "rejected": f"original_s{sl}",
                             "chosen_scores": {a: round(w[0], 2), b: round(w[1], 2)},
                             "rejected_scores": {a: round(l[0], 2), b: round(l[1], 2)}, "margin": round(m, 2)}}))
        g_mean = {}
        if args.guard_dims:
            for d in args.guard_dims:
                vals = [guard_o[(did, s)][d] for s in O if d in guard_o.get((did, s), {})]
                if vals:
                    g_mean[d] = float(np.mean(vals))
        targets = []
        for ck, w in C.items():
            if not prefers(w, o_mean, rel, dom, args.margin):
                continue
            if args.guard_dims:
                ok = guarded(did, ck, g_mean)
                guard_stats["sft pass" if ok else "sft fail"] += 1
                if not ok:
                    continue
            targets.append((sum(w) - sum(o_mean), ck, w))
        targets = sorted(targets, key=lambda x: -x[0])[:args.max_targets_per_prompt]
        for m, ck, w in targets:
            sft.append((m, rel, {
                "schema_version": 2, "input": {"prompt": prompts[did]["prompt"], "media": []},
                "supervision": {"type": "demonstration", "target": image(c_pools[ck[0]]["images"], did, ck[1])},
                "metadata": {**meta, "target": name(ck), "target_scores": {a: round(w[0], 2), b: round(w[1], 2)},
                             "margin": round(m, 2)}}))
        for label in c_pools:
            vals = [sum(w) for ck, w in C.items() if ck[0] == label]
            if vals:
                gain[f"{label}, every image"] += [v / 2 - sum(o_mean) / 2 for v in vals]
                gain[f"{label}, best image"].append(max(vals) / 2 - sum(o_mean) / 2)
        gain["original, best image"].append(max(sum(l) for l in O.values()) / 2 - sum(o_mean) / 2)
        gain["sft targets"] += [m / 2 for m, _, _ in targets]
        if args.guard_dims:
            for ck in C:
                g = guard_c.get((did, ck), {})
                for d in args.guard_dims:
                    if d in g and d in g_mean:
                        gain[f"{ck[0]} {d} (guard score), every image"].append(g[d] - g_mean[d])

    dpo, sft = trim(dpo, args.multiple_of), trim(sft, args.multiple_of)
    write_jsonl(os.path.join(args.out_dpo, "train.jsonl"), [r for _, _, r in dpo])
    write_jsonl(os.path.join(args.out_sft, "train.jsonl"), [r for _, _, r in sft])
    print(f"prompts {len(prompts)}, with original and candidate images {len(both)}; candidates {sorted(c_pools)}"
          + (", same seed" if args.same_seed else "") + (f", guard {args.guard_dims} tol {args.guard_tol}" if args.guard_dims else ""))
    if guard_stats:
        print(f"guard: {dict(guard_stats)}")
    print(f"dpo pairs {len(dpo)} from {len({r['metadata']['data_id'] for _, _, r in dpo})} prompts, "
          f"by relation {dict(Counter(rel for _, rel, _ in dpo))} -> {args.out_dpo}/train.jsonl")
    print(f"sft targets {len(sft)} from {len({r['metadata']['data_id'] for _, _, r in sft})} prompts, "
          f"by relation {dict(Counter(rel for _, rel, _ in sft))} -> {args.out_sft}/train.jsonl")
    print("mean of the two dimensions minus the original-prompt mean:")
    for k, v in gain.items():
        print(f"  {k}: {np.mean(v):+.2f} (n={len(v)})")


def cmd_guard_prompts(args):
    """Prompt records with dimensions = the guard dims, for a judge-only diag_all_in_one.sh run (SKIP_GEN=1,
    DIAG_SCORES=<pool>/scores_guard) that scores every image of a pool on those dims too."""
    rows = [{**r, "dimensions": list(args.dims), "dimension_prompt": [""] * len(args.dims)} for r in read_jsonl(args.prompts)]
    write_jsonl(args.out, rows)
    print(f"{len(rows)} prompts with dimensions {args.dims} -> {args.out}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prompts", help="clean pool prompt list and the part still to generate")
    p.add_argument("--pool", default=f"{POOL}/prompts.jsonl")
    p.add_argument("--done", default=f"{RW}/prompts_original.jsonl", help="prompts already rewritten, generated and judged")
    p.add_argument("--out-all", default=f"{RW}/pool_prompts.jsonl")
    p.add_argument("--out-new", default=f"{RW}/prompts_original_new.jsonl")
    p.add_argument("--drop", nargs="*", default=[], help="data_ids to leave out, e.g. prompts the rewriter failed on "
                   "(2026-12-01: train_IQ-R_D-K_77 train_IQ-R_IQ-A_52 train_IQ-R_TA-R_475 hit max_tokens while thinking)")
    p.set_defaults(func=cmd_prompts)
    b = sub.add_parser("build", help="DPO pairs and SFT targets from the original pool and candidate pools")
    b.add_argument("--prompts", default=f"{RW}/pool_prompts.jsonl", help="original prompt records")
    b.add_argument("--orig-root", default=POOL, help="pool of original-prompt images: <root>/images/%s, <root>/scores" % GEN)
    b.add_argument("--orig-seeds", type=int, nargs="*", default=None, help="original-prompt seeds to use (default all)")
    b.add_argument("--cand-roots", nargs="+", default=[RW], help="candidate pools (rewrite or switch images), same layout; "
                   "the folder name (minus 'dpo_pool_') labels them")
    b.add_argument("--same-seed", action="store_true", help="DPO pairs only between a candidate and the original image "
                   "of the same seed (same initial noise)")
    b.add_argument("--guard-dims", nargs="*", default=[], help="also require the candidate not to score lower than the "
                   "rejected image (SFT: the original mean) by more than --guard-tol on these dims, read from "
                   "<root>/scores_guard (see the guard-prompts command)")
    b.add_argument("--guard-tol", type=float, default=0.0)
    b.add_argument("--dtm", default=None)
    b.add_argument("--margin", type=float, default=0.05)
    b.add_argument("--max-pairs-per-prompt", type=int, default=2)
    b.add_argument("--max-targets-per-prompt", type=int, default=4)
    b.add_argument("--multiple-of", type=int, default=8, help="processes x gradient_accumulation_steps of the configs")
    b.add_argument("--out-dpo", default="trig_rl/data/rewrite_dpo")
    b.add_argument("--out-sft", default="trig_rl/data/rewrite_sft")
    b.set_defaults(func=cmd_build)
    g = sub.add_parser("guard-prompts", help="prompt records whose dimensions are the guard dims")
    g.add_argument("--prompts", default=f"{RW}/pool_prompts.jsonl")
    g.add_argument("--dims", nargs="+", default=["IQ-R", "IQ-A"])
    g.add_argument("--out", required=True)
    g.set_defaults(func=cmd_guard_prompts)
    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
