# PIM 0.3 RoboTwin Clean

This recipe initializes the multi-view H32 action policy from the verified PIM 0.3 CoT checkpoint at step 65,000. It removes only the language output projection during strict loading. The run has a fresh optimizer and scheduler. The original checkpoint stays intact.

The loader uses the 50-task EEF20 Clean split with 549,787 transitions, pads each epoch to a multiple of 128 and shuffles it. Ten epochs give 42,960 optimizer updates. The saved steps are 10,740, 21,480, 32,220 and 42,960. The final model path links to the last checkpoint. The recipe preserves the RoboTwin normalization of relative translations and rotations, absolute grippers and current state.

## Run layout

Set `RUN` to a fresh directory on the experiments volume and `CHECKPOINT` to the original pretraining file. Launch from a checkout or a snapshot containing the training modules, deployment wrapper, RoboTwin files and PIM 0.3 runtime scripts.

```bash
recipe=examples/simBenchmarks/Robotwin/pim03
bash "$recipe/train.sh" "$RUN" "$CHECKPOINT"
```

Training uses one node with eight GPUs. The step logs, curve and final checksum are in `train/metrics.jsonl`, `train/loss.png` and `train/complete.json`. The launcher refuses to overwrite an existing training directory.

For a separate eight-GPU evaluation job, record the source revision in `$RUN/revision.txt` and enable NVIDIA graphics in the job environment. Launch only after training succeeds.

```bash
bash "$recipe/eval.sh" "$RUN"
```

The evaluator checks the final checksum and stages BF16 weights in temporary shared memory. It runs Clean and Randomized with 50 tasks and 20 fixed scenes per task. `eval/REPORT.md` and `eval/summary.json` contain the results. This uses the local RoboScope scene protocol.

For an isolated single-GPU check on a development machine, append `--smoke` to each command. These checks use `smoke/` and `eval-smoke/`. They exercise one optimizer update and one Clean episode and have no effect on the formal results.

## Paired auxiliary CoT run

Use a new run directory with the same step 65,000 source. Set `PIM_ROBOTWIN_BASELINE` to the completed action-only run to overlay its logged action loss.

```bash
export PIM_ROBOTWIN_BASELINE="$BASELINE_RUN"
bash "$recipe/train.sh" "$COT_RUN" "$CHECKPOINT" --with-cot
bash "$recipe/eval.sh" "$COT_RUN"
python "$recipe/compare.py" "$BASELINE_RUN" "$COT_RUN"
```

The opt-in `robotwin_multiview_v1` mode keeps all three images, the task instruction and the action prefix. It retains the source language head and optimizes action loss plus 0.1 times the global token-mean CoT cross-entropy. The coordinate setup is appended after the action prefix. Action queries cannot read the setup or answers. Only answers and their end markers receive language supervision.

The experiment uses the full candidate text of `groundingpi_extended` from `clean/annotations/cot/20261029_v1`. The cache contains 549,787 answers including 117,199 frames marked for alignment review. The semantic fields have no human approval. Unknown labels remain explicit. Head camera boxes use the original 0–999 grid and TCP coordinates keep the supplied world XYZ quantization. Only the temporary BF16 inference copy drops the language head and auxiliary training settings.

The comparison requires both complete evaluations and identical cached seeds. See `comparison.md` and `comparison.json` in the CoT run for per-suite and per-task differences in percentage points.

For paired evaluation, keep `PIM_ROBOTWIN_BASELINE` set through the evaluation command. Each simulator process uses a private Warp cache. RoboScope can fill a crashed worker's missing episodes with zero-step failures. The paired evaluation reruns only the affected ten-episode shards with the original policy, weights, scene hashes and episode indices. Recovery keeps real episodes, including legitimate failures. The comparison reads replacements for unexecuted episodes from `replays/` without overwriting either raw report. Missing or failed recovery prevents publication of the paired result.

## PIM object boxes and motion descriptions

Use a fresh directory for the third run. The two reference directories hold the action-only and extended CoT runs above.

```bash
export PIM_ROBOTWIN_BASELINE="$BASELINE_RUN"
export PIM_ROBOTWIN_EXTENDED="$COT_RUN"
bash "$recipe/train.sh" "$MOTION_RUN" "$CHECKPOINT" --pim-bbox-motion
bash "$recipe/eval.sh" "$MOTION_RUN"
```

The public prompt in training and inference is the PIM language-action prompt.

```text
Task: {instruction};
Describe each arm's upcoming motion in its base frame and the final gripper state.
```

All 549,787 frames receive a `<motion>…</motion>` answer derived from the current EEF state and last valid absolute action in the 32-step chunk. Only the language calculation transforms poses into the ALOHA-AgileX arm bases. The continuous state and action targets stay identical to the reference runs.

On 423,529 frames with validated alignment and visible, geometry-checked head-camera boxes, the language branch also receives a private localization prompt and predicts PIM object labels and 0–999 boxes before the motion text. Remaining frames omit both the localization prompt and the boxes. The action branch cannot read either the private prompt or the answers. Evaluation keeps the public prompt and exports a BF16 action policy without the language head. The three-way report uses the same cached scenes and recovered episodes for both reference runs.
