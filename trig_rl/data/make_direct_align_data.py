"""Image pool -> Flow-Factory V2 `demonstration` manifest for the Direct-Align trainer
(trig_rl/trainers/direct_align.py). One row per existing image (prompt x seed): the image is the starting
point x0, not a target to imitate; the judge reward on the recovered image is what trains the model.
Metadata carries what the reward needs: prompt, pair, relation / dominant (from the DTM) and the
judge's sub-prompts.

    python trig_rl/data/make_direct_align_data.py --pool trig_rl/data/dpo_pool --out trig_rl/data/direct_align
"""
import argparse
import json
import os
import random
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from trig_rl.rewards.relations import DTM  # noqa: E402

# Training prompts whose text is a leaked LLM reply instead of a caption (make_train_prompts.py got an empty
# photo description for some TA-R_TA-S items, e.g. "In a pencil drawing style. Please paste the photograph
# description you'd like condensed ..."): 84 of 8,300 in train_prompts.jsonl, all TA-R_TA-S; none in the benchmark.
LEAKED_REPLY = re.compile(
    r"photo(graph)? description|description to condense|\b18 to 35\b|\bI(?:'ll| will) (?:reply|return)\b|"
    r"please (?:send|provide|paste)\b|no (?:new )?description|none was (?:provided|included|given)|haven't written|"
    r"nothing to turn into|once I have it|\bI cannot\b|\bI can't\b|\bas an AI\b", re.I)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", default="trig_rl/data/dpo_pool", help="dir with prompts.jsonl and images/<gen>/<data_id>_s<seed>.png")
    ap.add_argument("--gen", default="qwen_image_21")
    ap.add_argument("--subprompts", default="trig_rl/data/train_prompts/subprompts.jsonl")
    ap.add_argument("--dtm", default="trig_rl/data/dtm.json")
    ap.add_argument("--seeds", type=int, nargs="+", default=None, help="default: every seed found")
    ap.add_argument("--multiple-of", type=int, default=16, help="processes x gradient_accumulation_steps; extra rows are dropped")
    ap.add_argument("--out", default="trig_rl/data/direct_align")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    prompts = [json.loads(l) for l in open(os.path.join(args.pool, "prompts.jsonl"), encoding="utf-8") if l.strip()]
    hints = {r["data_id"]: r["subprompts"] for r in map(json.loads, open(args.subprompts, encoding="utf-8"))}
    dtm = DTM.load(args.dtm)
    img_dir = os.path.abspath(os.path.join(args.pool, "images", args.gen))
    have = {}
    for fn in os.listdir(img_dir):
        if fn.endswith(".png") and ".partial" not in fn:
            stem, _, s = fn[:-4].rpartition("_s")
            have.setdefault(stem, []).append(int(s))

    leaked = [r["data_id"] for r in prompts if LEAKED_REPLY.search(r["prompt"])]
    if leaked:
        print(f"dropping {len(leaked)} prompts whose text is a leaked LLM reply: {', '.join(sorted(leaked))}")
    prompts = [r for r in prompts if r["data_id"] not in set(leaked)]
    rows, missing = [], []
    for r in prompts:
        if r["data_id"] not in hints:
            missing.append(r["data_id"])
            continue
        a, b = r["dimensions"]
        rel, dom = dtm.relation(a, b, default="undefined")
        for s in sorted(have.get(r["data_id"], [])):
            if args.seeds is not None and s not in args.seeds:
                continue
            rows.append({"schema_version": 2, "input": {"prompt": r["prompt"], "media": []},
                         "supervision": {"type": "demonstration",
                                         "target": {"media": [{"type": "image", "path": os.path.join(img_dir, f"{r['data_id']}_s{s}.png")}]}},
                         "metadata": {"data_id": r["data_id"], "seed": s, "prompt": r["prompt"], "pair": f"{a}_{b}",
                                      "relation": rel, "dominant": dom, "subprompts": hints[r["data_id"]]}})
    if missing:
        raise SystemExit(f"{len(missing)} prompts have no sub-prompts, e.g. {missing[:3]}")
    random.Random(args.seed).shuffle(rows)
    rows = rows[: len(rows) - len(rows) % args.multiple_of]
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "train.jsonl"), "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"{len(prompts)} prompts, {len(rows)} rows -> {args.out}/train.jsonl")


if __name__ == "__main__":
    main()
