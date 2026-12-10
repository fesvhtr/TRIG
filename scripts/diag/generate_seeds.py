"""Generate several seeds per prompt with one model alias (any _DiffusersT2IModel subclass).
Output <out>/<model>/<data_id>_s<seed>.png; existing files are skipped, so it resumes.

    python scripts/diag/generate_seeds.py --model qwen_image_21 --seeds 0 1 2 3 --shard 0/4 --batch-size 8
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from trig.models import import_model  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen_image_21")
    ap.add_argument("--prompts", default="data/diag/prompts.jsonl")
    ap.add_argument("--out", default="data/diag/images")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3])
    ap.add_argument("--shard", default="0/1", help="i/n: take every n-th prompt starting at i")
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--width", type=int); ap.add_argument("--height", type=int); ap.add_argument("--steps", type=int)
    ap.add_argument("--cfg", type=float, help="true_cfg_scale (> 1 turns classifier-free guidance on, with --negative)")
    ap.add_argument("--negative", default=" ", help="negative prompt used with --cfg")
    ap.add_argument("--gen-prompts", default=None, help="jsonl whose `prompt` (by data_id) is fed to the generator instead of "
                    "--prompts' text, e.g. trig_rl/data/rewrite_prompts.py output; --prompts still sets the ids and sharding")
    ap.add_argument("--first-prompts", default=None, help="jsonl whose `prompt` (by data_id) conditions the first --switch-step "
                    "denoising steps; the rest use the --gen-prompts / --prompts text (model.generate_switch, Qwen-Image-2.1)")
    ap.add_argument("--switch-step", type=int, default=None, help="denoising steps conditioned on --first-prompts")
    args = ap.parse_args()
    if (args.first_prompts is None) != (args.switch_step is None):
        raise SystemExit("--first-prompts and --switch-step go together")

    def by_id(path, records):
        texts = {r["data_id"]: r["prompt"] for r in (json.loads(l) for l in open(path, encoding="utf-8") if l.strip())}
        missing = [r["data_id"] for r in records if r["data_id"] not in texts]
        if missing:
            raise SystemExit(f"{len(missing)} prompts missing from {path}, e.g. {missing[:3]}")
        return texts

    i, n = (int(x) for x in args.shard.split("/"))
    records = [json.loads(l) for l in open(args.prompts, encoding="utf-8") if l.strip()][i::n]
    if args.gen_prompts:
        override = by_id(args.gen_prompts, records)
        records = [{**r, "prompt": override[r["data_id"]]} for r in records]
    if args.first_prompts:
        first = by_id(args.first_prompts, records)
        records = [{**r, "first_prompt": first[r["data_id"]]} for r in records]
    out_dir = os.path.join(args.out, args.model)
    os.makedirs(out_dir, exist_ok=True)
    todo = [(r, s) for r in records for s in args.seeds if not os.path.exists(os.path.join(out_dir, f"{r['data_id']}_s{s}.png"))]
    print(f"[gen] model={args.model} shard={args.shard} prompts={len(records)} todo={len(todo)}"
          + (f" switch_step={args.switch_step}" if args.switch_step else ""), flush=True)
    if not todo:
        return

    cls = import_model(args.model)
    if args.width: cls.width = args.width
    if args.height: cls.height = args.height
    if args.steps: cls.call_kwargs = {**cls.call_kwargs, "num_inference_steps": args.steps}
    if args.cfg: cls.call_kwargs = {**cls.call_kwargs, "true_cfg_scale": args.cfg, "negative_prompt": args.negative}
    model = cls()

    if args.switch_step:
        # generate_switch with the same prompt on both sides must reproduce generate(): stop before drawing a pool
        # from a schedule or latent hand-off that is off
        import numpy as np
        chk = todo[:2]
        ref = model.generate([r["prompt"] for r, _ in chk], seeds=[s for _, s in chk])
        sw = model.generate_switch([r["prompt"] for r, _ in chk], [r["prompt"] for r, _ in chk], [s for _, s in chk], args.switch_step)
        diff = max(float(np.abs(np.asarray(a, np.float32) - np.asarray(b, np.float32)).mean()) for a, b in zip(ref, sw))
        print(f"[gen] switch self-check: mean |pixel difference| {diff:.2f} (0-255) between generate() and generate_switch() "
              f"with identical prompts", flush=True)
        if diff > 1.0:
            raise SystemExit("generate_switch does not reproduce generate(); not generating")

    t0 = time.time()
    for b in range(0, len(todo), args.batch_size):
        chunk = todo[b:b + args.batch_size]
        try:
            if args.switch_step:
                images = model.generate_switch([r["first_prompt"] for r, _ in chunk], [r["prompt"] for r, _ in chunk],
                                               [s for _, s in chunk], args.switch_step)
            else:
                images = model.generate([r["prompt"] for r, _ in chunk], seeds=[s for _, s in chunk])
            for (r, s), img in zip(chunk, images):
                path = os.path.join(out_dir, f"{r['data_id']}_s{s}.png")
                img.save(path + ".partial.png")
                os.replace(path + ".partial.png", path)
        except Exception as e:  # keep the shard alive
            print(f"[gen] FAILED {', '.join(f'{r['data_id']}:s{s}' for r, s in chunk)}: {type(e).__name__}: {e}", flush=True)
        done = b + len(chunk)
        if (b // args.batch_size) % 10 == 9 or done == len(todo):
            print(f"[gen] {done}/{len(todo)} done, {(time.time() - t0) / done:.1f}s per image (batch {args.batch_size})", flush=True)


if __name__ == "__main__":
    main()
