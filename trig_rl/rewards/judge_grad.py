"""The TRIGScore `criteria` judge (Qwen3.8-27B) as a differentiable function of the image pixels.

Same prompts as trig.judge (build_messages, protocol criteria, sub-prompts as hints), loaded with
transformers instead of vLLM so that d score / d pixels exists:

  image (4, H, W) RGBA in [0, 1] -> composite onto white (what vLLM does with an RGBA PNG)
  -> optional random crop / resize (augmentation against pixel-level exploits)
  -> antialiased bicubic resize to the judge side (448 by default; PIL thumbnail at eval)
  -> the Qwen2-VL image processor's normalise + patchify, redone in torch
  -> first-token softmax over the rating-word tokens -> expected rating in [0, 1].

Checked against the stored vLLM scores by trig_rl/scripts/check_hf_judge.py (6 items: mean |diff|
0.00, max 0.01, finite non-zero pixel gradients).
"""
from __future__ import annotations

import os
import random
from collections import OrderedDict
from typing import Optional, Sequence

import torch
import torch.nn.functional as F
from PIL import Image

from trig.judge import RATING_WEIGHTS, build_messages, token_to_rating_word

QWEN_27B_CACHE = "/dpc/kuin0164/hf_home/hub/models--Qwen--Qwen3.8-27B"


def qwen_27b_dir() -> str:
    """Snapshot of the judge in the read-only group cache (same as scripts/slurm/lib.sh qwen_27b_dir)."""
    ref = open(os.path.join(QWEN_27B_CACHE, "refs", "main")).read().strip()
    return os.path.join(QWEN_27B_CACHE, "snapshots", ref)


def hf_messages(dim: str, prompt: str, hint: Optional[str], image: Image.Image) -> list:
    """trig.judge.build_messages (criteria) in the transformers chat format, the image as a PIL object."""
    sys_msg, user = build_messages("criteria", dim, prompt, "IMAGE", hint=hint)
    text = next(p["text"] for p in user["content"] if p["type"] == "text")
    return [{"role": "system", "content": [{"type": "text", "text": sys_msg["content"]}]},
            {"role": "user", "content": [{"type": "image", "image": image}, {"type": "text", "text": text}]}]


def composite_on_white(rgba: torch.Tensor) -> torch.Tensor:
    """(..., 4, H, W) or (..., 3, H, W) in [0, 1] -> RGB as vLLM's rgba_to_rgb (white background)."""
    if rgba.shape[-3] == 3:
        return rgba
    rgb, a = rgba[..., :3, :, :], rgba[..., 3:4, :, :]
    return rgb * a + (1.0 - a)


def patchify(x: torch.Tensor, image_processor) -> torch.Tensor:
    """(3, S, S) in [0, 1] -> (patches, C*T*ps*ps), the Qwen2VLImageProcessorFast layout for one image."""
    side = x.shape[-1]
    mean = torch.tensor(image_processor.image_mean, dtype=x.dtype, device=x.device).view(3, 1, 1)
    std = torch.tensor(image_processor.image_std, dtype=x.dtype, device=x.device).view(3, 1, 1)
    x = (x - mean) / std
    ps, tps, ms = image_processor.patch_size, image_processor.temporal_patch_size, image_processor.merge_size
    g = side // ps
    p = x[None].repeat(tps, 1, 1, 1).reshape(1, tps, 3, g // ms, ms, ps, g // ms, ms, ps)
    return p.permute(0, 3, 6, 4, 7, 2, 1, 5, 8).reshape(g * g, 3 * tps * ps * ps)


def resize(x: torch.Tensor, side: int) -> torch.Tensor:
    return F.interpolate(x[None], size=(side, side), mode="bicubic", antialias=True, align_corners=False)[0].clamp(0, 1)


class DifferentiableJudge:
    """Frozen Qwen3.8-27B; `score` returns a differentiable expected rating per (image, dim)."""

    def __init__(self, path: Optional[str] = None, device="cuda", dtype=torch.bfloat16, side: int = 448,
                 aug_sides: Sequence[int] = (), aug_crop_min: float = 1.0, cache_size: int = 4096):
        from transformers import AutoModelForImageTextToText, AutoProcessor
        path = path or qwen_27b_dir()
        self.processor = AutoProcessor.from_pretrained(path)
        self.model = AutoModelForImageTextToText.from_pretrained(path, dtype=dtype, device_map={"": device}).eval()
        self.model.requires_grad_(False)
        self.device, self.dtype, self.side = torch.device(device), dtype, side
        self.aug_sides, self.aug_crop_min = tuple(aug_sides), aug_crop_min
        ps = self.processor.image_processor.patch_size * self.processor.image_processor.merge_size
        for s in (side, *self.aug_sides):
            if s % ps:
                raise ValueError(f"judge side {s} is not a multiple of {ps} (the processor would resize it)")
        tok = self.processor.tokenizer
        vocab = tok.convert_ids_to_tokens(list(range(len(tok))))
        self.word_ids = [torch.tensor([i for i, t in enumerate(vocab) if t is not None and token_to_rating_word(t) == w],
                                      device=self.device) for w in RATING_WEIGHTS]
        self.word_weights = torch.tensor(list(RATING_WEIGHTS.values()), device=self.device, dtype=torch.float32)
        self._inputs: OrderedDict = OrderedDict()
        self._cache_size = cache_size

    def _text_inputs(self, dim, prompt, hint, side):
        """Tokenised conversation for one (dim, prompt, hint) at one image side (CPU, cached)."""
        key = (dim, prompt, hint, side)
        if key not in self._inputs:
            dummy = Image.new("RGB", (side, side))
            enc = self.processor.apply_chat_template(hf_messages(dim, prompt, hint, dummy), add_generation_prompt=True,
                                                     tokenize=True, return_dict=True, return_tensors="pt",
                                                     enable_thinking=False)
            self._inputs[key] = {k: v for k, v in enc.items() if k != "pixel_values"}
            if len(self._inputs) > self._cache_size:
                self._inputs.popitem(last=False)
        self._inputs.move_to_end(key)
        return self._inputs[key]

    def view(self, image: torch.Tensor, augment: bool):
        """(C, H, W) in [0, 1] -> (3, S, S) at the judge side, with optional random crop / side."""
        x = composite_on_white(image.float())
        side = self.side
        if augment:
            if self.aug_crop_min < 1.0:
                h, w = x.shape[-2:]
                c = random.uniform(self.aug_crop_min, 1.0)
                ch, cw = max(1, round(h * c)), max(1, round(w * c))
                top, left = random.randint(0, h - ch), random.randint(0, w - cw)
                x = x[:, top:top + ch, left:left + cw]
            if self.aug_sides:
                side = random.choice(self.aug_sides)
        if x.shape[-1] != x.shape[-2]:
            raise ValueError(f"judge expects square images, received {tuple(x.shape)}")
        return resize(x, side), side

    def score(self, image: torch.Tensor, prompt: str, dim: str, hint: Optional[str] = None, augment: bool = False) -> torch.Tensor:
        """Expected rating (0-dim fp32 tensor) of one image on one dimension; gradients flow to `image`."""
        x, side = self.view(image, augment)
        inputs = {k: v.to(self.device) for k, v in self._text_inputs(dim, prompt, hint, side).items()}
        pv = patchify(x, self.processor.image_processor).to(self.device, self.dtype)
        logits = self.model(**inputs, pixel_values=pv, logits_to_keep=1).logits[0, -1].float()
        p = torch.softmax(logits, -1)
        pw = torch.stack([p[ids].sum() for ids in self.word_ids])
        return (pw * self.word_weights).sum() / pw.sum().clamp(min=1e-10)
