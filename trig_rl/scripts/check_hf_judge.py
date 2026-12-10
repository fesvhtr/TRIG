"""Does the criteria judge, loaded with transformers (venv/ff) instead of vLLM, give the same score, and is
the score differentiable w.r.t. the generated image's pixels? Groundwork for a reward-gradient trainer.

For each (image, dim) taken from an existing vLLM score file it computes:
  hf_pil    the vLLM path replayed in transformers: PIL thumbnail to 448 px, HF processor, top-10 first-token
            logprobs -> trig.judge.logprobs_to_score
  hf_torch  the differentiable path: the 1024 px image as a float tensor, antialiased bicubic resize to 448 in
            torch, the processor's normalisation and patchify re-done in torch, score from the full-vocab
            softmax restricted to rating-word tokens; then d score / d pixels by backward
and prints them next to the stored vLLM score, plus forward / backward times.

    python trig_rl/scripts/check_hf_judge.py --scores "trig_rl/data/dpo_pool/scores/*.jsonl" \
        --images trig_rl/data/dpo_pool/images/qwen_image_21 --prompts trig_rl/data/dpo_pool/prompts.jsonl --n 6
"""
import argparse
import glob
import json
import os
import random
import sys
import time
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from trig.judge import RATING_WEIGHTS, build_messages, logprobs_to_score, token_to_rating_word  # noqa: E402

QWEN_27B = "/dpc/kuin0164/hf_home/hub/models--Qwen--Qwen3.8-27B"


def judge_dir():
    return os.path.join(QWEN_27B, "snapshots", open(os.path.join(QWEN_27B, "refs", "main")).read().strip())


def hf_messages(dim, prompt, hint, image):
    """trig.judge.build_messages (criteria) in the transformers chat format, the image as a PIL object."""
    sys_msg, user = build_messages("criteria", dim, prompt, "IMAGE", hint=hint)
    text = next(p["text"] for p in user["content"] if p["type"] == "text")
    return [{"role": "system", "content": [{"type": "text", "text": sys_msg["content"]}]},
            {"role": "user", "content": [{"type": "image", "image": image}, {"type": "text", "text": text}]}]


def torch_pixel_values(x, side, ip):
    """x: (3, H, W) float in [0, 1] -> (patches, C*T*ps*ps) like Qwen2VLImageProcessorFast for a side x side image."""
    x = F.interpolate(x[None], size=(side, side), mode="bicubic", antialias=True, align_corners=False)[0].clamp(0, 1)
    mean = torch.tensor(ip.image_mean, dtype=x.dtype).view(3, 1, 1)
    std = torch.tensor(ip.image_std, dtype=x.dtype).view(3, 1, 1)
    x = (x - mean) / std
    ps, tps, ms = ip.patch_size, ip.temporal_patch_size, ip.merge_size
    gh, gw = side // ps, side // ps
    p = x[None].repeat(tps, 1, 1, 1)                                     # (T, C, H, W)
    p = p.reshape(1, tps, 3, gh // ms, ms, ps, gw // ms, ms, ps)
    p = p.permute(0, 3, 6, 4, 7, 2, 1, 5, 8)
    return p.reshape(gh * gw, 3 * tps * ps * ps)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scores", default="trig_rl/data/dpo_pool/scores/*.jsonl")
    ap.add_argument("--images", default="trig_rl/data/dpo_pool/images/qwen_image_21")
    ap.add_argument("--prompts", default="trig_rl/data/dpo_pool/prompts.jsonl")
    ap.add_argument("--n", type=int, default=6, help="(image, dim) items to check")
    ap.add_argument("--max-side", type=int, default=448)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    torch.set_num_threads(int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count())))

    if args.device == "cpu":
        sys.modules["fla"] = None   # FLA has no CPU backend; use the torch fallback
    from transformers import AutoModelForImageTextToText, AutoProcessor
    path = judge_dir()
    t0 = time.time()
    proc = AutoProcessor.from_pretrained(path)
    model = AutoModelForImageTextToText.from_pretrained(path, dtype=torch.bfloat16, device_map=args.device).eval()
    model.requires_grad_(False)
    print(f"[load] {path} in {time.time() - t0:.2f}s, {type(model).__name__}, device {args.device}", flush=True)

    tok = proc.tokenizer
    vocab = tok.convert_ids_to_tokens(list(range(len(tok))))
    word_ids = {w: [i for i, t in enumerate(vocab) if t is not None and token_to_rating_word(t) == w] for w in RATING_WEIGHTS}
    print("[vocab] rating tokens per word:", {w: len(v) for w, v in word_ids.items()}, flush=True)

    prompts = {r["data_id"]: r for r in map(json.loads, open(args.prompts, encoding="utf-8"))}
    rows = [json.loads(l) for p in sorted(glob.glob(args.scores)) for l in open(p, encoding="utf-8")]
    rows = [r for r in rows if r.get("score") is not None and r["data_id"] in prompts]
    rows.sort(key=lambda r: r["score"])
    random.Random(args.seed).shuffle(rows)
    picked, seen_dims = [], set()
    for r in rows:   # spread over dims first
        if r["dim"] not in seen_dims or len(seen_dims) >= 7:
            picked.append(r); seen_dims.add(r["dim"])
        if len(picked) >= args.n:
            break

    diffs_pil, diffs_torch = [], []
    for r in picked:
        img_path = os.path.join(args.images, f"{r['data_id']}_s{r['seed']}.png")
        full = Image.open(img_path).convert("RGB")
        thumb = full.copy(); thumb.thumbnail((args.max_side, args.max_side))
        prompt = prompts[r["data_id"]]["prompt"]
        inputs = proc.apply_chat_template(hf_messages(r["dim"], prompt, r.get("hint"), thumb), add_generation_prompt=True,
                                          tokenize=True, return_dict=True, return_tensors="pt",
                                          enable_thinking=False).to(args.device)
        # 1) vLLM path replayed
        t0 = time.time()
        with torch.no_grad():
            logits = model(**inputs).logits[0, -1].float()
        t_fwd = time.time() - t0
        lp = torch.log_softmax(logits, -1)
        top = torch.topk(lp, 10)
        items = [SimpleNamespace(token=vocab[i], logprob=float(v)) for v, i in zip(top.values.tolist(), top.indices.tolist())]
        s_pil, probs = logprobs_to_score(items)

        # 2) differentiable path
        x = torch.from_numpy(np.asarray(full, dtype=np.float32) / 255.0).permute(2, 0, 1).contiguous().requires_grad_(True)
        side = thumb.size[0]
        assert thumb.size == (side, side), "check assumes square images"
        pv = torch_pixel_values(x, side, proc.image_processor)
        pv_err = float((pv.detach() - inputs["pixel_values"].float().cpu()).abs().max())
        t0 = time.time()
        logits = model(**{**inputs, "pixel_values": pv.to(args.device, torch.bfloat16)}).logits[0, -1].float()
        p = torch.softmax(logits, -1)
        pw = torch.stack([p[word_ids[w]].sum() for w in RATING_WEIGHTS])
        s_torch = (pw * torch.tensor(list(RATING_WEIGHTS.values()), device=pw.device)).sum() / pw.sum()
        t_fwd_g = time.time() - t0
        t0 = time.time()
        s_torch.backward()
        t_bwd = time.time() - t0
        g = x.grad
        diffs_pil.append(abs(s_pil - r["score"])); diffs_torch.append(abs(float(s_torch) - r["score"]))
        print(f"[item] {r['data_id']} s{r['seed']} {r['dim']}: vllm {r['score']:.2f} | hf_pil {s_pil:.2f} | hf_torch {float(s_torch):.2f} "
              f"| rating-token mass {float(pw.sum()):.2f} | pixel_values max err {pv_err:.2f} | grad |mean| {float(g.abs().mean()):.2e} "
              f"finite {bool(torch.isfinite(g).all())} | fwd {t_fwd:.2f}s, fwd+graph {t_fwd_g:.2f}s, bwd {t_bwd:.2f}s | "
              f"vllm top {r.get('first_token')} hf top {max(probs, key=probs.get) if probs else None}", flush=True)
    print(f"[summary] n={len(picked)} mean |hf_pil - vllm| {np.mean(diffs_pil):.2f} (max {np.max(diffs_pil):.2f}); "
          f"mean |hf_torch - vllm| {np.mean(diffs_torch):.2f} (max {np.max(diffs_torch):.2f})", flush=True)


if __name__ == "__main__":
    main()
