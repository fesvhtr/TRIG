"""Write a copy of a Flow-Factory offline config for a given GPU count, keeping the images per optimizer step:
num_processes = gpus, train.gradient_accumulation_steps = images_per_step / (gpus x per_device_batch_size).
With --rows it also checks that the manifest divides into whole optimizer steps on every rank.

    python trig_rl/scripts/scale_config.py <config.yaml> <out.yaml> --gpus 4 --images-per-step 16 --rows <train.jsonl>
"""
import argparse

import yaml


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("out")
    ap.add_argument("--gpus", type=int, required=True)
    ap.add_argument("--images-per-step", type=int, default=16)
    ap.add_argument("--rows", default=None, help="manifest to check: rows must be a multiple of images_per_step")
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config, encoding="utf-8"))
    per_device = int(cfg["train"].get("per_device_batch_size", 1))
    if args.gpus < 1 or args.images_per_step % (args.gpus * per_device):
        raise SystemExit(f"{args.images_per_step} images per step do not divide over {args.gpus} GPUs x {per_device} per device")
    gas = args.images_per_step // (args.gpus * per_device)
    cfg["num_processes"] = args.gpus
    cfg["train"]["gradient_accumulation_steps"] = gas
    msg = f"[scale_config] {args.gpus} processes x {per_device} per device x {gas} accumulation = {args.images_per_step} images per step"
    if args.rows:
        n = sum(1 for line in open(args.rows, encoding="utf-8") if line.strip())
        if n % args.images_per_step:
            raise SystemExit(f"{args.rows}: {n} rows is not a multiple of {args.images_per_step}")
        msg += f", {n} rows -> {n // args.images_per_step} optimizer steps per epoch"
    yaml.safe_dump(cfg, open(args.out, "w", encoding="utf-8"), sort_keys=False)
    print(msg + f" -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
