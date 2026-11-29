"""Pipeline check reward: mean image brightness in [0, 1], computed locally (no judge). A working GRPO
setup raises it within a few epochs; if it stays flat, the fault is in the training setup rather than in
the judge signal.

  rewards:
    - {name: brightness, reward_model: trig_rl.rewards.sanity.BrightnessReward, device: cpu, dtype: float32,
       score_log: trig_rl/saves/<run>/brightness.jsonl}
"""
from __future__ import annotations

import json
import os
from typing import List, Optional

import numpy as np
import torch
from PIL import Image

from flow_factory.rewards.abc import PointwiseRewardModel, RewardModelOutput


class BrightnessReward(PointwiseRewardModel):
    required_fields = ("image", "prompt")
    use_tensor_inputs = False

    def __init__(self, config, accelerator):
        super().__init__(config, accelerator)
        self.score_log = config.extra_kwargs.get("score_log")
        if self.score_log:
            self.score_log = self.score_log.replace(".jsonl", f".rank{accelerator.process_index}.jsonl")
            os.makedirs(os.path.dirname(os.path.abspath(self.score_log)), exist_ok=True)

    @torch.no_grad()
    def __call__(self, prompt: List[str], image: Optional[List[Image.Image]] = None, **kwargs) -> RewardModelOutput:
        scores = [float(np.asarray(img.convert("L"), dtype=np.float32).mean() / 255.0) for img in image]
        if self.score_log:
            with open(self.score_log, "a", encoding="utf-8") as f:
                for p, s in zip(prompt, scores):
                    f.write(json.dumps({"brightness": round(s, 4), "prompt": p[:200]}, ensure_ascii=False) + "\n")
        return RewardModelOutput(rewards=torch.tensor(scores, dtype=torch.float32))
