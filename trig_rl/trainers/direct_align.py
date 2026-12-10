"""Reward-gradient training of the generator with the TRIG judge: SRPO's Direct-Align objective on
Flow-Factory's offline (dataset) trainer.

Ported from Tencent-Hunyuan/SRPO `fastvideo/SRPO_Qwen.py::SRPO_train` (Direct-Align, "offline" mode,
the Qwen-Image recipe's defaults; SRPO is licensed for academic use only). Per sample:

  1. clean latent x0 of an existing image (Flow-Factory `encode_output_state`, VAE, no grad);
  2. inject noise at sigma_s:   x_s = (1 - sigma_s) x0 + sigma_s eps;
  3. one transformer step to sigma_b < sigma_s, with gradient:   x_b = x_s + (sigma_b - sigma_s) v;
  4. recover the image with the known noise:   x0_hat = (x_b - sigma_b eps) / (1 - sigma_b);
  5. decode x0_hat with gradient, score it with the differentiable judge (trig_rl/rewards/judge_grad.py)
     on both dimensions of the prompt's pair, combine them with the DTM relation (relations.combine_torch,
     on percentiles), loss = -discount(t) * reward.

The schedule follows SRPO: sigma_s / sigma_b are two points of a `timestep_length`-point grid between
`sigma_high` and `sigma_low`, at most `(1 - groundtruth_ratio) * timestep_length + 1` points apart;
discount = sd3_time_shift(discount_shift, t) at the sampled grid position. SRPO's control-word prompt
pairs (its HPS / CLIP reward) are not used: the TRIG judge reads the prompt and sub-prompt directly.

Data: Flow-Factory V2 `demonstration` rows (trig_rl/data/make_direct_align_data.py); each row's metadata
carries data_id, prompt, pair, relation, dominant and subprompts. Rows are trained once per data epoch.
Model-only LoRA checkpoints: `checkpoint-p<NN>` at `save_fractions` of every epoch, and Flow-Factory's
`checkpoint-<epoch>` at the epoch end (save_freq).
"""
from __future__ import annotations

import json
import os
import random
from collections import defaultdict
from dataclasses import dataclass, field
from typing import ClassVar, List, Literal, Optional

import torch

from flow_factory.contracts.execution import OFFLINE_EXECUTION_CONTRACT, ExecutionContract
from flow_factory.hparams.training_args._offline import OfflineFlowMatchingTrainingArguments
from flow_factory.hparams.training_args._registry import _TRAINING_ARGS_REGISTRY
from flow_factory.samples import LatentState
from flow_factory.trainers.common.offline_batch import bind_prepared_condition_output, move_condition_to_device
from flow_factory.trainers.forward_process import forward_velocity_state
from flow_factory.trainers.offline.sft import SFTTrainer
from flow_factory.trainers.registry import register_trainer
from flow_factory.utils.logger_utils import setup_logger

from trig.dimensions import DIMS
from trig_rl.rewards.judge_grad import DifferentiableJudge
from trig_rl.rewards.relations import DTM, combine_torch

logger = setup_logger(__name__)
NAME = "trig-direct-align"


def sd3_time_shift(shift: float, t: torch.Tensor) -> torch.Tensor:
    return (shift * t) / (1 + (shift - 1) * t)


def direct_align_schedule(batch_size: int, sigma_high: float, sigma_low: float, length: int,
                          groundtruth_ratio: float, discount_shift: float, rng: random.Random):
    """(sigma_s, sigma_b, weight) per sample, as in SRPO_train (one draw per sample)."""
    grid = torch.linspace(sigma_high, sigma_low, length)
    discount = sd3_time_shift(discount_shift, torch.linspace(0, 1, length + 1))
    k0 = int((1 - groundtruth_ratio) * length) + 1
    out = []
    for _ in range(batch_size):
        mid = rng.randint(2, length - 2)
        k = min(length - mid, k0, mid)
        start = min(mid + k, length)
        out.append((float(grid[length - start]), float(grid[length - mid]), float(discount[mid])))
    s, b, w = (torch.tensor(c) for c in zip(*out))
    return s, b, w


def recover_clean(x_s: torch.Tensor, v: torch.Tensor, eps: torch.Tensor, sigma_s: torch.Tensor, sigma_b: torch.Tensor):
    """Direct-Align steps 3-4: one Euler step from sigma_s to sigma_b, then remove the known noise."""
    shape = (-1,) + (1,) * (x_s.ndim - 1)
    sigma_s, sigma_b = sigma_s.view(shape).to(x_s), sigma_b.view(shape).to(x_s)
    x_b = x_s + (sigma_b - sigma_s) * v
    return (x_b - sigma_b * eps) / (1 - sigma_b)


@dataclass
class DirectAlignTrainingArguments(OfflineFlowMatchingTrainingArguments):
    """Offline Direct-Align with the differentiable TRIG judge (see module docstring)."""

    execution_contract: ClassVar[ExecutionContract] = OFFLINE_EXECUTION_CONTRACT

    trainer_type: Literal["trig-direct-align"] = field(default=NAME)
    # Direct-Align schedule (SRPO Qwen-Image recipe: train_timestep 5..40 of a 50-step shift-1 grid -> 0.9..0.2)
    sigma_high: float = field(default=0.9)
    sigma_low: float = field(default=0.2)
    timestep_length: int = field(default=100)
    groundtruth_ratio: float = field(default=0.6)
    discount_shift: float = field(default=3.0)
    # judge
    judge_path: Optional[str] = field(default=None, metadata={"help": "Qwen3.8-27B snapshot (default: group cache refs/main)"})
    judge_side: int = field(default=448)
    judge_aug_sides: List[int] = field(default_factory=lambda: [416, 448, 480])
    judge_aug_crop_min: float = field(default=0.94)
    dtm: str = field(default="trig_rl/data/dtm.json")
    use_percentile: bool = field(default=True, metadata={"help": "combine the two scores on DTM percentiles"})
    # bookkeeping
    save_fractions: List[float] = field(default_factory=lambda: [0.25, 0.5])
    score_log: Optional[str] = field(default=None, metadata={"help": "per-sample JSONL (rank suffix added)"})

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.trainer_type != NAME:
            raise ValueError(f"DirectAlignTrainingArguments requires train.trainer_type={NAME!r}, received {self.trainer_type!r}")
        if not 0 < self.sigma_low < self.sigma_high < 1:
            raise ValueError(f"expected 0 < sigma_low < sigma_high < 1, received {self.sigma_low}, {self.sigma_high}")
        if self.timestep_length < 5 or not 0 <= self.groundtruth_ratio < 1:
            raise ValueError("expected timestep_length >= 5 and 0 <= groundtruth_ratio < 1")
        if any(not 0 < f < 1 for f in self.save_fractions):
            raise ValueError(f"save_fractions must lie in (0, 1), received {self.save_fractions}")

    @property
    def requires_ref_model(self) -> bool:
        return False


class DirectAlignTrainer(SFTTrainer):
    """SFTTrainer's offline data path and optimizer cadence, Direct-Align loss with the TRIG judge."""

    execution_contract = OFFLINE_EXECUTION_CONTRACT

    # ------------------------------------------------------------------ setup (lazy, on first batch)
    def _setup_direct_align(self):
        if getattr(self, "_da_ready", False):
            return
        ta = self.training_args
        logger.info("loading the differentiable judge on %s", self.accelerator.device)
        self.judge = DifferentiableJudge(ta.judge_path, device=self.accelerator.device, side=ta.judge_side,
                                         aug_sides=ta.judge_aug_sides, aug_crop_min=ta.judge_aug_crop_min)
        self.dtm = DTM.load(ta.dtm)
        if ta.use_percentile and not self.dtm.reference:
            raise ValueError(f"{ta.dtm} has no `reference` table; rebuild it with build_dtm.py --calibration quantile")
        self._rng = random.Random(ta.seed * 1000 + self.accelerator.process_index)
        self._score_log = None
        if ta.score_log:
            self._score_log = ta.score_log.replace(".jsonl", f".rank{self.accelerator.process_index}.jsonl")
            os.makedirs(os.path.dirname(os.path.abspath(self._score_log)), exist_ok=True)
        steps = len(self.dataloader) // ta.gradient_accumulation_steps
        self._save_at = {max(1, round(f * steps)): f for f in ta.save_fractions}
        self._da_ready = True

    # ------------------------------------------------------------------ reward
    def _combine(self, s: torch.Tensor, m: dict) -> torch.Tensor:
        """Relation scalar of the pair's two raw scores s (2,), on DTM percentiles by default."""
        a, b = m["pair"].split("_")
        rel, dom = m.get("relation", "undefined"), m.get("dominant")
        dom = {a: 0, b: 1}.get(dom, dom) if isinstance(dom, str) else dom
        if self.training_args.use_percentile:
            u = torch.stack([self.dtm.percentile_torch(d, s[i]) for i, d in enumerate((a, b))])
            return combine_torch(u[0], u[1], rel, dom, floor=self.dtm.q_low)
        return combine_torch(s[0], s[1], rel, dom)

    def _reward_grad(self, images: torch.Tensor, metas: List[dict], weight: torch.Tensor):
        """reward (B,), raw scores (B, 2) and G = d loss / d images for loss = -mean(weight * reward).

        Each dimension's judge graph is differentiated to the image and freed before the next one, so
        only one judge graph is alive at a time; the chain rule through the relation scalar is applied
        on the two detached scores. The caller backpropagates G through the VAE and the policy."""
        n = len(metas)
        grad_images = torch.zeros_like(images)
        rewards, scores = [], []
        for i, m in enumerate(metas):
            hints = m.get("subprompts") or {}
            vals, grads = [], []
            for d in m["pair"].split("_"):
                img = images[i].detach().requires_grad_(True)
                s = self.judge.score(img, m["prompt"], d, hints.get(d), augment=True)
                (g,) = torch.autograd.grad(s, img)
                vals.append(s.detach())
                grads.append(g)
            s2 = torch.stack(vals).requires_grad_(True)
            r = self._combine(s2, m)
            (c,) = torch.autograd.grad(r, s2)
            grad_images[i] = -(weight[i] / n) * (c[0] * grads[0] + c[1] * grads[1])
            rewards.append(r.detach())
            scores.append(s2.detach())
        return torch.stack(rewards), torch.stack(scores), grad_images

    # ------------------------------------------------------------------ one microstep
    def optimize_batch(self, batch) -> None:
        self._setup_direct_align()
        ta = self.training_args
        output = self._require_demonstration_batch(batch)
        metas = [json.loads(m) for m in batch.metadata_json]
        condition = move_condition_to_device(batch.condition, self.accelerator.device)
        self.adapter.train()

        prepared = self.adapter.prepare_condition_state(condition)
        with torch.no_grad():
            encoded = self.adapter.encode_output_state(output.target_media, prepared)
        model_batch = bind_prepared_condition_output(prepared, encoded.forward_context)
        x0 = encoded.clean_state.components["latent"]
        n = x0.shape[0]
        sigma_s, sigma_b, weight = direct_align_schedule(n, ta.sigma_high, ta.sigma_low, ta.timestep_length,
                                                         ta.groundtruth_ratio, ta.discount_shift, self._rng)
        device = x0.device
        sigma_s, sigma_b, weight = sigma_s.to(device), sigma_b.to(device), weight.to(device)
        eps = torch.randn_like(x0)
        times = self.adapter.build_training_component_times(sigma_s * 1000.0, batch=model_batch)
        noised = self.adapter.apply_forward_process_noise(encoded.clean_state, times, LatentState({"latent": eps}))

        with self.accumulate_gradients():
            with self.autocast():
                velocity = forward_velocity_state(self, model_batch, noised.state, times, source="Direct-Align policy",
                                                  **self.adapter.offline_training_forward_overrides)
            x0_hat = recover_clean(noised.state.components["latent"].float(), velocity.components["latent"].float(),
                                   eps.float(), sigma_s, sigma_b)
            ctx = encoded.decode_context
            with self.autocast():
                images = self.adapter.decode_latents(x0_hat, height=ctx["height"], width=ctx["width"], output_type="pt")
            images = images.float()
            reward, scores, grad_images = self._reward_grad(images, metas, weight)
            loss = -(weight * reward).mean()
            # surrogate with d/d images = grad_images: backpropagates the judge gradient through VAE + policy
            self.accelerator.backward((images * grad_images).sum())

            alpha = images[:, 3].mean(dim=(-1, -2)) if images.shape[1] == 4 else torch.ones(n, device=device)
            info = self._get_loss_info()
            info["loss"].append(loss.detach())
            info["reward"].append(reward.detach().mean())
            info["score_a"].append(scores[:, 0].detach().mean())
            info["score_b"].append(scores[:, 1].detach().mean())
            info["alpha_mean"].append(alpha.detach().mean())
            info["alpha_min"].append(images[:, 3].detach().amin() if images.shape[1] == 4 else torch.ones((), device=device))
            info["sigma_s"].append(sigma_s.mean())
            # every rank logs every dimension (fixed keys keep the cross-rank reduction aligned): sum / n = mean
            for d in DIMS:
                vals = [scores[i, j].detach() for i, m in enumerate(metas) for j, dd in enumerate(m["pair"].split("_")) if dd == d]
                info[f"dim_sum/{d}"].append(torch.stack(vals).sum() if vals else torch.zeros((), device=device))
                info[f"dim_n/{d}"].append(torch.tensor(float(len(vals)), device=device))
            self._write_log(metas, scores, reward, alpha, sigma_s, sigma_b, loss)
            if self.accelerator.sync_gradients:
                self._loss_info = self._apply_optimizer_step(info)
                self._maybe_save_fraction()

    def _write_log(self, metas, scores, reward, alpha, sigma_s, sigma_b, loss):
        if not self._score_log:
            return
        with open(self._score_log, "a", encoding="utf-8") as f:
            for i, m in enumerate(metas):
                a, b = m["pair"].split("_")
                f.write(json.dumps({"step": self.step, "data_id": m["data_id"], "seed": m.get("seed"), "pair": m["pair"],
                                    "relation": m.get("relation"), a: round(float(scores[i, 0]), 4), b: round(float(scores[i, 1]), 4),
                                    "reward": round(float(reward[i]), 4), "alpha": round(float(alpha[i]), 4),
                                    "sigma_s": round(float(sigma_s[i]), 4), "sigma_b": round(float(sigma_b[i]), 4),
                                    "loss": round(float(loss), 4)}) + "\n")

    def _maybe_save_fraction(self):
        """Model-only LoRA at the configured fractions of the current data epoch (all ranks call it)."""
        steps = len(self.dataloader) // self.training_args.gradient_accumulation_steps
        within = self.step - self.epoch * steps if hasattr(self, "epoch") else self.step
        frac = self._save_at.get(within)
        if frac is None or not self.log_args.save_dir:
            return
        name = f"checkpoint-e{getattr(self, 'epoch', 0)}-p{round(frac * 100)}"
        path = os.path.join(self.log_args.save_dir, str(self.log_args.run_name), "checkpoints", name)
        logger.info("saving %s (step %d)", path, self.step)
        self.adapter.save_checkpoint(save_directory=path, model_only=True, include_training_roles=True)


def register():
    """Make `train.trainer_type: trig-direct-align` resolve in this process (both Flow-Factory registries)."""
    _TRAINING_ARGS_REGISTRY[NAME] = DirectAlignTrainingArguments
    register_trainer(NAME)(DirectAlignTrainer)


register()
