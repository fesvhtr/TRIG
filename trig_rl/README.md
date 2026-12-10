# trig_rl — optimising generators with TRIG's multi-dimensional judge

Everything for the "use the eval results to train the model" stage lives here. The trainers are
**not** written from scratch: we build on [Flow-Factory](https://github.com/X-GenGroup/Flow-Factory)
(vendored as a git submodule in `third_party/Flow-Factory`, Apache-2.0), which already supports
Qwen-Image-2.1 / Z-Image, Flow-GRPO/DanceGRPO-style GRPO, online and offline Diffusion-DPO, LoRA,
DeepSpeed/FSDP2, and custom reward classes. Our code is the thin TRIG-specific layer.

## Layout

| Path | What |
|---|---|
| `rewards/relations.py` | `RELATIONS` registry: per relation type the reward scalar and the DPO pairing rule; Pareto fronts / rewards; DTM loader |
| `rewards/online_dtm.py` | `OnlineDTM`: the DTM re-estimated from rollout groups during training (optional) |
| `rewards/trig_judge.py` | Flow-Factory reward classes: `TRIGDimReward` (one dim), `TRIGPairReward` (relation scalar), `TRIGParetoGroupReward` (Pareto-GRPO, groupwise) |
| `relations/build_dtm.py` | Scores JSONL → `dtm.json`; quantile-calibrated by default (`classify_pair_calibrated` in `trig/evaluation/relation_rules.py`), `--calibration absolute` for the paper's rule |
| `data/make_train_prompts.py` | Training-only prompts for the 21 pairs, built like the benchmark (DOCCI descriptions + Claude Sonnet 5.5); `scripts/make_train_prompts.sh` runs it as a CPU job |
| `data/make_grpo_dataset.py` | TRIG prompts → `data/grpo/{train,test}.jsonl`; `--dtm` stamps `relation`/`dominant` per row (rewards read these, no DTM at train time) |
| `data/make_dpo_pairs.py` | Diagnostic images + scores → offline-DPO V2 manifest with relation-aware Pareto pairing |
| `rewards/judge_grad.py` | `DifferentiableJudge`: the `criteria` judge (Qwen3.8-27B, transformers) as a differentiable function of the pixels (RGBA composited on white, torch resize / patchify, rating-token expectation); `scripts/check_hf_judge.py` compares it with the stored vLLM scores |
| `trainers/direct_align.py` | Reward-gradient trainer `trig-direct-align`: SRPO's Direct-Align loss (ported from Tencent-Hunyuan/SRPO `SRPO_Qwen.py`, academic-use licence) on Flow-Factory's offline SFT trainer, reward = DTM relation scalar of the two judged dimensions |
| `train.py` | `python -m trig_rl.train launch <config>`: like `ff-train`, with the TRIG trainers registered in every process |
| `scripts/compare_scores.py` | Paired comparison of judge scores against a baseline (same pair, data_id, seed): overall, min of two, per dimension, per pair, bootstrap intervals, 2 decimals |
| `data/rewrite_prompts.py`, `data/make_rewrite_data.py` | Rewrite distillation: Qwen3.8-27B rewrites of the pool prompts (the rewriter never sees the judge's sub-prompts) → images generated from the rewrites, judged against the original prompts → DPO pairs (chosen = rewrite image, rejected = original-prompt image) and SFT targets (rewrite images the relation rule prefers over the original-prompt mean), both conditioned on the original prompt |
| `data/make_direct_align_data.py` | Image pool (`dpo_pool`) → V2 demonstration manifest with prompt / pair / relation / sub-prompts in the metadata |
| `configs/*.yaml` | GRPO, offline-DPO and Direct-Align recipes for Qwen-Image-2.1 (LoRA) |
| `scripts/*.sh` | Slurm launchers (`train_grpo.sh`: judge split over all GPUs of the job, every GPU also trains; `JUDGE_MODE=dedicated` for judge on GPU 0 + training on the rest). Large jobs: ask before submitting |
| `tests/test_relations.py` | Offline tests for the rules |

## Environment

`/dpc/kuin0164/zsc/venv/ff` (Python 3.12, torch 2.13 cu130, Flow-Factory + its pinned diffusers
submodule, transformers 5.20). Run everything from the TRIG repo root with
`PYTHONPATH=/dpc/kuin0164/zsc/TRIG` so that both `trig` and `trig_rl` import. Judge server:
Qwen3.8-27B on vLLM from `venv/vllm`, started inline by `trig_rl/scripts/train_grpo.sh`
(reached through `TRIG_JUDGE_ENDPOINT` / `TRIG_JUDGE_MODEL`).

## Pipeline

The judge is Qwen3.8-27B with protocol `criteria`: per-dimension criteria, the five rating words, score = expected rating from first-token logprobs, images downscaled to 448 px, the prompt shown for every dimension, plus a per-prompt sub-prompt for TA-C / TA-R / TA-S / D-K / IQ-O (`data/diag/subprompts.jsonl`, written by Claude Sonnet 5.5 with `scripts/diag/make_subprompts.py`; carried in the GRPO rows as `subprompts`). It lives in `trig/judge.py` (`JudgeClient`) and is shared with the evaluation scripts. JEV-27B-VL was compared on the same criteria on 2026-11-10 and dropped (it put almost every IQ-R / IQ-A / IQ-O image at 3); its code was removed.

1. **Scores → DTM**: `python trig_rl/relations/build_dtm.py --scores "data/diag/scores/qwen_image_21__criteria*.jsonl" --out trig_rl/data/dtm.json`
   (the committed `data/dtm.json` is built from the full-set `criteria` scores with sub-prompts, seed 0; run from `venv/ff`)
1b. **GRPO data**: training-only prompts with `sbatch trig_rl/scripts/make_train_prompts.sh`, then `sbatch trig_rl/scripts/prepare_train_data.sh` (their sub-prompts + `make_grpo_dataset.py --train-prompts ...`: train = the new prompts, test = 20 benchmark prompts per pair). Without `--train-prompts` the benchmark itself is split, which leaks: its prompts repeat across pairs.
2. **Offline DPO data**: `python trig_rl/data/make_dpo_pairs.py --scores "data/diag/scores/qwen_image_21__criteria*.jsonl" --images data/diag/images/qwen_image_21 --prompts data/diag/prompts_sub.jsonl --dtm trig_rl/data/dtm.json --out trig_rl/data/dpo_pairs`
   (needs ≥2 seeds per prompt; the 147-prompt subset has 4, the full set has 1 → generate more seeds for training prompts first)
3. **Offline DPO**: `ff-train trig_rl/configs/offline_dpo_qwen_image_21_trig.yaml`
4. **GRPO** (warm-start from the DPO LoRA via `model.resume_path`): `ff-train trig_rl/configs/grpo_qwen_image_21_trig.yaml`
   Reward variants are switched in the `rewards:` block: Pareto-GRPO (default), two per-dimension rewards with `gdpo` (Multi-GRPO baseline), or the relation scalar.
4b. **Direct-Align (reward gradient)**: `python trig_rl/data/make_direct_align_data.py`, then `sbatch trig_rl/scripts/train_direct_align.sh` (8 GPUs, judge loaded in every process, no judge server). Model-only LoRA checkpoints `checkpoint-e0-p25`, `checkpoint-e0-p50`, `checkpoint-1`; resuming is weights-only (`model.resume_path`), the data order restarts.
4c. **Rewrite distillation**: `python trig_rl/data/make_rewrite_data.py prompts`, then `bash trig_rl/scripts/submit_rewrite_train.sh` (rewrite → generate + judge → build data → DPO arm `configs/rewrite_dpo_qwen_image_21.yaml` and SFT arm `configs/rewrite_sft_qwen_image_21.yaml` → export + benchmark the epoch-2 and epoch-4 LoRAs into `data/rewrite_eval/`, each job `afterok` the one before). Rewrite check on 207 pool prompts × 4 seeds (2026-11-29): rewrite images +0.06 over original-prompt images, best of 4 +0.10. Result (2026-12-03, 1,034 prompts): in the pool the rewrites were +0.08, but on the benchmark DPO gave +0.01 and SFT 0.00 (TA-S +0.08, IQ-R −0.05); the rewrite gain did not transfer.
4d. **Train-set check**: `bash trig_rl/scripts/submit_train_check.sh` regenerates the 1,034 pool prompts at seed 0 with the seed-DPO, rewrite-DPO and rewrite-SFT LoRAs and compares them with the pool's own seed-0 images (`data/train_check/summary.json`): a large gain on the training prompts and a small one on the benchmark means the training does not generalise. Result (2026-12-05): +0.01 to +0.02 on the training prompts too, while DPO's implicit accuracy reached 0.93 (seed) and 0.99 (rewrite): the pairs are fitted but the model's own samples barely move.
4e. **Scaled pool**: `bash trig_rl/scripts/submit_full_pool.sh` draws the other ~7,180 clean training prompts at seeds 0-3 (`data/dpo_pool_full/`), pairs them with the 1,050-prompt pool (`make_dpo_pairs.py` takes several pools), trains `configs/offline_dpo_full_qwen_image_21.yaml` for 2 epochs and benchmarks both epochs into `data/full_eval/`. Result (2026-12-05, 10,200 pairs): epoch 1 +0.02, epoch 2 +0.03 [+0.03, +0.04], 17 of 21 pairs up and none down (IQ-O +0.07, TA-S +0.09, IQ-R −0.01); implicit accuracy only 0.63 / 0.76, loss still falling.
4f. **Switch distillation**: `bash trig_rl/scripts/submit_switch_train.sh` draws switch images (first K of 40 steps on the rewrite, the rest on the original prompt, same initial noise: `QwenImage21Model.generate_switch`, `generate_seeds.py --first-prompts --switch-step`, which first checks that identical prompts reproduce `generate()`) for K = 10 and 20, judges every image on IQ-R / IQ-A as well (`make_rewrite_data.py guard-prompts`, `<pool>/scores_guard`), builds same-seed DPO pairs and SFT targets that do not lose IQ-R / IQ-A (`build --cand-roots ... --same-seed --guard-dims IQ-R IQ-A`), trains `configs/switch_{dpo,sft}_qwen_image_21.yaml` and benchmarks them into `data/switch_eval/`. Result (2026-12-05): self-check 0.00 on every shard and +0.06 / +0.07 per image at inference (K = 10 / 20), but switch DPO −0.02 (16-18 of 21 pairs down) and switch SFT −0.01 on the benchmark.
4g. **Iterative DPO, round 2**: `bash trig_rl/scripts/submit_iter_dpo.sh` draws the 8,216 clean training prompts at seeds 10-13 with the round-1 LoRA (full-pool checkpoint-2) into `data/iter_pool_r2/`, pairs only those on-policy images (`data/iter_pairs_r2/`), keeps training the same LoRA for 2 epochs (`configs/iter_dpo_r2_qwen_image_21.yaml`: `model.resume_path` + `resume_type: lora`; the DPO reference stays the base model) and benchmarks both epochs into `data/iter_eval/r2_ckpt{1,2}/`. Control (`CONTROL=1`, default): the round-1 LoRA trained 2 more epochs on the round-1 pairs (`configs/offline_dpo_full_cont_qwen_image_21.yaml`, `data/iter_eval/cont_ckpt{1,2}/`), so round 2 minus control is the effect of on-policy data. Summary: `data/iter_eval/r2_summary.json`.
5. **Evaluate**: regenerate the TRIG test prompts with the LoRA and score all dimensions with `scripts/diag/judge_protocols.py --protocols criteria --max-side 448`; compare DTMs with `build_dtm.py`.

## Dimensions

Seven dimensions, 21 pairs: IQ-R, IQ-O, IQ-A, TA-C, TA-R, TA-S, D-K (`trig.dimensions.DIMS`). R-T, R-B and D-A from the paper are excluded everywhere (`EXCLUDED_DIMS`); every loader filters on it.

## DTM calibration

The paper's classifier uses absolute score thresholds (both > 0.8 / both < 0.5 for 40% of images), which
depend on the judge's scale: with the `criteria` judge they label 19 of 21 pairs dispersion. `build_dtm.py`
therefore classifies on percentiles. Each score becomes its percentile within its own dimension (pooled
over all pairs of that dimension, base model, seed 0); high / low are the top / bottom third; a region
counts when it holds `lift` (2) times the share expected under independence (2/9 = 0.22):

- synergy: both high; bottleneck: both low;
- tilt: one dimension high while the other is low, at least 1.5 times as often as the reverse (the high one is dominant);
- otherwise dispersion (Spearman < 0.7) or undefined.

So a relation describes how the pairing moves each dimension relative to its usual level. `dtm.json` also
stores the percentile tables (`reference`) and, per pair, `stability` (share of 500 bootstrap resamples
with the same label). With `dtm:` set on a reward, the relation scalar is computed on those percentiles
and the tilt floor is `q_low` (1/3); Pareto ranks and logged scores stay on raw scores.

### Online DTM (optional)

`online_dtm: true` on the training reward (`rewards/online_dtm.py`) keeps the static `dtm.json` as the
starting point and re-estimates it from the rollout groups with the same rule:

- percentile tables: the static table (101 points) plus the last 1,024 rollout scores of each dimension, so
  the scale follows the rollout setting (512 px, 10 steps) and the current model;
- relations: region shares and correlation over the last 32 groups (prompts) of a pair, blended with the
  static values counted as 64 images (`window_groups`, `prior_n`). A pair gets about one group per epoch
  with the default config, so labels move over tens of epochs.

The row's stamped `relation` is then ignored. State lives next to `score_log`: `online_dtm.rank<r>.jsonl`
(append-only, read by every process, replayed on resume), `online_dtm.json` (current DTM, same layout as
`dtm.json`, plus `rho_within` = mean rank correlation inside a prompt's group) and
`online_dtm.changes.jsonl` (each label change with the number of groups seen). Percentiles are relative to
a dimension's pooled rollout scores, so they only carry level information when all pairs are trained together.

## Relation rules (from the DTM)

| relation | reward scalar (`combine`) | DPO pair rule (on top of Pareto dominance by ≥ eps) |
|---|---|---|
| synergy | mean | sum improves by ≥ 2 eps, no dim worse |
| bottleneck | 0.7·min + 0.3·mean | winner's min ≥ loser's min + eps |
| tilt (D dominant) | 0.7·weak + 0.3·D − penalty·max(0, floor − D) | weak dim ≥ +eps, dominant not worse |
| dispersion | mean (Pareto rank does the work) | strict dominance with margin 2 eps |
| undefined | mean | plain dominance |

Upstream commit used: see `git submodule status` (Flow-Factory `fb96d991`, 2026-10-18).
The checkout carries a local patch for Qwen-Image-2.1's RGBA VAE in the offline trainers, saved as
`third_party/flow_factory_local.patch`; after a fresh clone apply it with
`git -C trig_rl/third_party/Flow-Factory apply ../flow_factory_local.patch`.
