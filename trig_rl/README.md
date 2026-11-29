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
| `configs/*.yaml` | GRPO and offline-DPO recipes for Qwen-Image-2.1 (LoRA) |
| `scripts/*.sh` | Slurm launchers (`train_grpo.sh`: judge split over all GPUs of the job, every GPU also trains; `JUDGE_MODE=dedicated` for judge on GPU 0 + training on the rest). Large jobs: ask before submitting |
| `tests/test_relations.py` | Offline tests for the rules |

## Environment

`/dpc/kuin0164/zsc/venv/ff` (Python 3.12, torch 2.13 cu130, Flow-Factory + its pinned diffusers
submodule, transformers 5.20). Run everything from the TRIG repo root with
`PYTHONPATH=/dpc/kuin0164/zsc/TRIG` so that both `trig` and `trig_rl` import. Judge server:
Qwen3.8-27B on vLLM from `venv/jev`, started inline by `trig_rl/scripts/train_grpo.sh`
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
