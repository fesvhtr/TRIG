"""Take the transformer LoRA out of a Flow-Factory checkpoint (training state, DeepSpeed
`mp_rank_00_model_states.pt`, or the PEFT adapter directory of `save_model_only: true`) and write it as one PEFT-style safetensors file, which
`trig.models` alias `qwen_image_21_lora` loads through TRIG_LORA.

    python trig_rl/scripts/export_lora.py trig_rl/saves/<run>/checkpoints/checkpoint-180
    -> <checkpoint>/lora_transformer.safetensors
"""
import argparse
import os

import torch
from safetensors.torch import save_file

PREFIX = "members.transformer.base_model.model."


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint")
    ap.add_argument("--out", default=None)
    ap.add_argument("--lora-alpha", type=float, default=128, help="model.lora_alpha of the training config")
    args = ap.parse_args()
    peft = os.path.join(args.checkpoint, "adapter_model.safetensors")
    if os.path.exists(peft):  # `save_model_only: true` checkpoint: a PEFT adapter directory
        import json
        from safetensors.torch import load_file
        args.lora_alpha = float(json.load(open(os.path.join(args.checkpoint, "adapter_config.json")))["lora_alpha"])
        lora = {k[len("base_model.model."):]: v.float() for k, v in load_file(peft).items() if ".lora_" in k}
    else:
        state = torch.load(os.path.join(args.checkpoint, "pytorch_model", "mp_rank_00_model_states.pt"),
                           map_location="cpu", weights_only=False, mmap=True)["module"]
        lora = {k[len(PREFIX):].replace(".default.", "."): v.float().clone() for k, v in state.items() if k.startswith(PREFIX) and ".lora_" in k}
    if not lora:
        raise SystemExit("no transformer LoRA weights in this checkpoint")
    rank = next(v.shape[0] for k, v in lora.items() if ".lora_A." in k)
    out = args.out or os.path.join(args.checkpoint, "lora_transformer.safetensors")
    save_file(lora, out, metadata={"r": str(rank), "lora_alpha": str(args.lora_alpha)})
    b = sum(float(v.pow(2).sum()) for k, v in lora.items() if ".lora_B." in k) ** 0.5
    print(f"{len(lora)} tensors, rank {rank}, alpha {args.lora_alpha}, |B| = {b:.2f} -> {out}")


if __name__ == "__main__":
    main()
