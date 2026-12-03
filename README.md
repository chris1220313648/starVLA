# GroundingPI for StarVLA

StarVLA uses **GroundingPI as its vision-language backbone** to train and deploy robot action policies.
GroundingPI encodes camera images and task instructions. The action module combines these features with the robot state to predict a sequence of actions the robot can execute.
This repository uses StarVLA's trainer, data interfaces, normalization, and checkpoint management. [RoboScope-Kit](https://github.com/chris1220313648/RoboScope-Kit) runs evaluations in parallel simulation environments.

The main example pairs **GroundingPI × π0.5 with RoboTwin**. It uses LeRobot v3 data, EEF20 states and actions, a five-frame image history, and optional chain-of-thought (CoT) supervision. Evaluation covers both the clean and randomized suites.

## GroundingPI repository layout

```text
starVLA/
├── starVLA/model/
│   ├── modules/vlm/GroundingPI.py             # Vision-language backbone interface
│   └── framework/VLM4A/
│       └── GroundingPIPI05.py                 # π0.5 action expert, training, and inference
│
├── examples/
│   ├── modelExtensions/GroundingPI/
│   │   ├── README.md                          # Installation and model integration guide
│   │   ├── setup.sh                           # Create the model environment
│   │   ├── download_weights.py                # Download GroundingPI and the FAST tokenizer
│   │   └── run_smoke.sh                       # Run the model smoke test
│   │
│   └── simBenchmarks/
│       ├── Robotwin/
│       │   ├── robotwin_eef.py                # End-effector conversions and frame indexing
│       │   ├── train_files/
│       │   │   ├── robotwin_eef_lerobot_dataset.py
│       │   │   ├── groundingpipi05_eef_history5_stride40_causal.yaml
│       │   │   └── run_groundingpi_pi05_pipeline.py
│       │   └── eval_files/
│       │       ├── roboscope_policy.py        # Adapt the policy for RoboScope
│       │       └── evaluate_groundingpi_cached.sh
│       ├── LIBERO/                            # GroundingPI training and evaluation
│       └── RoboDojo/                          # GroundingPI training configuration and launcher
│
├── playground/Pretrained_models/GroundingPI/  # Local pretrained model package
└── tests/
    ├── test_groundingpi.py
    ├── test_groundingpi_pi05.py
    └── test_groundingpi_robotwin.py
```

## Model architecture and supported frameworks

GroundingPI processes images and text with its native processor, tokenizer, and chat template.
[`GroundingPIInterface`](starVLA/model/modules/vlm/GroundingPI.py) connects it to StarVLA. Training and inference load the full model package from disk and use the same input encoding.

| `framework.name` | Action prediction | Implementation |
| --- | --- | --- |
| `GroundingPIPI05` | π0.5-style flow matching. Each action expert layer reads the corresponding backbone layer's prefix keys and values (K/V). | [PI05](starVLA/model/framework/VLM4A/GroundingPIPI05.py) |
| `GroundingPIPI` | Uses QwenPI's layer-wise flow-matching action module. | [PI](starVLA/model/framework/VLM4A/GroundingPIPI.py) |
| `GroundingPIPIV3` | Uses QwenPI_v3's layer-wise feature projections and cross-DiT action module. | [PI v3](starVLA/model/framework/VLM4A/GroundingPIPIV3.py) |
| `GroundingPIOFT` | Regresses continuous actions in parallel. | [OFT](starVLA/model/framework/VLM4A/GroundingPIOFT.py) |
| `GroundingPIFast` | Generates FAST action tokens autoregressively. | [FAST](starVLA/model/framework/VLM4A/GroundingPIFast.py) |

The data, training, and evaluation commands below use `GroundingPIPI05`. For configurations and smoke tests for the other frameworks, see the [GroundingPI integration guide](examples/modelExtensions/GroundingPI/README.md).

### GroundingPI × π0.5

GroundingPI encodes the images and instruction as a prefix. The action expert takes the normalized robot state and noisy actions as input and learns to predict action sequences through flow matching.
At inference time, it reuses the prefix K/V at each denoising step to produce an action chunk.
The reference configuration uses `continuous_expert_token` to encode the robot state as a continuous token in the action stream.

The reference script sets `vlm_attention_mode: causal`. Vision-language tokens use causal attention. Action tokens attend to one another bidirectionally and can read the shared image and instruction prefix.
The attention mask prevents prefix tokens from reading actions. With CoT enabled, it also prevents action tokens from reading ground-truth answer tokens.
This mode uses FlashAttention2. Older checkpoints configured with `prefix_bidirectional` retain their saved attention mode.

CoT supplies auxiliary text targets such as bounding boxes. The total loss is `action_loss + cot_loss_weight * cot_loss`.
At inference time, the policy predicts actions directly from the images, instruction, and robot state.

## Environment and pretrained weights

Run the commands from the repository root. The GroundingPI setup script installs the model environment with Python 3.12, PyTorch 2.7.1, GroundingPI's Transformers fork, and FlashAttention2.
For the full setup on a new machine, see “RoboScope inference and evaluation” below.

If the model environment already exists locally, use `../../envs/starvla/bin/python`.
To create one, install `uv` and prepare a GroundingPI source directory containing `third_party/manifest.json` and the dependency archives. Then run the setup script.

```bash
ENV_DIR=/path/to/new/starvla-env \
GROUNDINGPI_SOURCE=/path/to/GroundingPI-source \
bash examples/modelExtensions/GroundingPI/setup.sh
```

The script creates the environment in a new directory, verifies the SHA-256 checksum of the Transformers archive, and records the environment's dependencies.
The full model package must include weights, configuration, the processor and tokenizer, and custom model code.
If you already have the package, point `framework.qwenvl.base_vlm` to its directory. The default is `playground/Pretrained_models/GroundingPI`.

To download the weights, run the following command.

```bash
/path/to/starvla-env/bin/python examples/modelExtensions/GroundingPI/download_weights.py
```

The script downloads GroundingPI and the FAST tokenizer to `playground/Pretrained_models/`. It records the resolved model revision and reuses it on subsequent runs.
The team stores public weights for long-term reuse under `/share/project/robot-model`.
For dependency details, download instructions, and model verification, see the [GroundingPI environment guide](examples/modelExtensions/GroundingPI/README.md).

The RoboScope SDK, model server, and RoboTwin simulator each use a separate Python environment.
By default, the local launchers look for them under `envs/roboscope-kit`, `envs/starvla`, and `envs/robotwin` in the workspace, with simulation assets in `simulation/RoboTwin`.
The evaluation guide below covers directory setup and how to move a cache between machines.

## RoboTwin data and input conventions

The reference pipeline reads LeRobot v3 episode metadata, Parquet files, and RGB videos directly and aligns them by task, episode, and frame.
States and actions use **EEF20**. The pipeline reads the source data and writes indices, statistics, and preprocessing caches to a separate writable directory.

| Input or setting | Reference configuration |
| --- | --- |
| Dataset | Clean split of `robotwin2.0_EEF20_RGB_Lerobotv3` |
| Images | Each composite image is 320 pixels wide and 384 pixels high, with the head camera view above the left and right wrist views. |
| History | `history_frames: 4` and `history_stride: 40` yield five composite images, including the first and current frames. |
| Short histories | `history_padding: current_at_end` orders the available frames chronologically, then repeats the current frame to fill the remaining slots. |
| States and actions | Both have 20 dimensions. Actions specify absolute end-effector targets. New LeRobot checkpoints record the `wxyz` quaternion convention. |
| Action prediction | `action_horizon: 32` with 10 denoising steps in the reference inference configuration. |
| CoT | Answers are matched by the original task, episode, and frame. Samples without an answer contribute only to the action loss. |
| Training augmentation | The reference script sets color augmentation to 0.2 and filters out static segments. Evaluation disables random training augmentation. |

The history window is indexed by environment step. RoboScope collects an observation every 8 steps. Every 32 steps, the model predicts a sequence that the policy executes as four consecutive 8-step chunks.
The policy wrapper uses training statistics to normalize states and denormalize actions, then converts the predictions into end-effector commands for the simulator.
It clears the image history and pending actions between episodes. Inference uses the history padding and action settings saved in the checkpoint.

The default dataset root is `/share/project/robot-rfm/robot-processed-data/lerobot_v3_data/robotwin2.0_EEF20_RGB_Lerobotv3`.
The default CoT directory is `/share/project/robot-rfm/robot-processed-data/lerobot_v3_data/robotwin2.0_Lerobotv3_cot/clean/20261029_v1`. Override it with `--cot-root`.
Use `--dataset-root` for the source data and `--data-root` for the writable cache. Choose a new cache directory when switching datasets or CoT versions.
For the alignment logic, see the [LeRobot dataset adapter](examples/simBenchmarks/Robotwin/train_files/robotwin_eef_lerobot_dataset.py).

## Training GroundingPI × π0.5 with history5

Use the reference training script [`run_groundingpi_pi05_eef_lerobot_rgb_cot01_seen100_aug_causal_history5_stride40.sh`](examples/simBenchmarks/Robotwin/train_files/run_groundingpi_pi05_eef_lerobot_rgb_cot01_seen100_aug_causal_history5_stride40.sh).

The script starts from the [history5 causal YAML configuration](examples/simBenchmarks/Robotwin/train_files/groundingpipi05_eef_history5_stride40_causal.yaml). The LeRobot training entry point then overrides the data loader, CoT settings, and run parameters.
The run directory records the resulting configuration in `launch.yaml`, `config.full.yaml`, and the launch command.

| Setting | Reference script default |
| --- | --- |
| GPUs and batch size | 8 GPUs with 24 samples per GPU, for a global batch size of 192 with one gradient accumulation step |
| Full training run | 50,000 steps, with a checkpoint every 5,000 steps |
| Smoke test | 30 steps |
| CoT and instructions | CoT loss weight of 0.1, using the seen instruction split |
| Attention | Causal attention with FlashAttention2 |
| GPU memory | Gradient checkpointing for the language and vision components. The batch size is fixed, and training stops on an out-of-memory error. |
| Evaluation after training | Automatically runs the RoboScope clean and randomized suites, each with 50 tasks and 20 episodes per task |

The pipeline checks the scene cache and validates the data, then runs and verifies a short training smoke test.
It runs full training, verifies the final checkpoint, and starts RoboScope evaluation.
Set the paths for your machine and choose a new output directory for this run.

```bash
STARVLA_PYTHON=/path/to/starvla-env/bin/python \
SDK_PYTHON=/path/to/roboscope-kit-env/bin/python \
CACHE_SOURCE=/path/to/verified_robotwin_cache \
OUTPUT_PATH=/path/to/new_train_run \
GPUS=0,1,2,3,4,5,6,7 BATCH_SIZE=24 \
bash examples/simBenchmarks/Robotwin/train_files/run_groundingpi_pi05_eef_lerobot_rgb_cot01_seen100_aug_causal_history5_stride40.sh
```

Set `GPUS`, `BATCH_SIZE`, and `OUTPUT_PATH` to select the resources and output directory.
Append pipeline arguments to override defaults, for example `--steps 10000`, `--dataset-root /path/to/dataset`, `--data-root /path/to/new_cache`, or `--cot-root /path/to/cot`.
Use `OUTPUT_PATH` consistently so automatic evaluation finds the training run.
The reference shell script starts evaluation automatically. For training alone, pass `--train-only` directly to [`run_groundingpi_pi05_pipeline.py`](examples/simBenchmarks/Robotwin/train_files/run_groundingpi_pi05_pipeline.py).

The run directory stores configurations, logs, code and environment records, and `status.json`.
With the default batch size, the final weights are in `train_b24/final_model/pytorch_model.pt`. For the actual subdirectory, check `run_dir` in `status.json`.
Checkpoint loading and inference use the weights, `config.yaml`, and `dataset_statistics.json` from the same run directory.

## RoboScope inference and evaluation

RoboScope schedules simulation workers and model replicas independently so episodes can run in parallel across multiple GPUs.
The scene cache records which scenes the expert completed successfully, saving setup time when evaluating multiple checkpoints.
The history5 policy predicts 32 steps at a time and executes them in four 8-step chunks.
The implementation is on the [GroundingPI branch of RoboScope-Kit](https://github.com/chris1220313648/RoboScope-Kit/tree/groundingpi-local-20261109).

The following workflow uses the `robotwin-local-v1` protocol and reports clean and randomized scores separately.
On a new machine, start at step 1. If you already have the environments and a scene cache, set the workspace variables, prepare your checkpoint, and go to step 5.

### 1. Set up the workspace and clone the repositories

Use a Linux x86_64 GPU host with an NVIDIA driver, Vulkan, the CUDA Toolkit (including `nvcc`), `git`, `curl`, `unzip`, build tools, `uv`, and either `conda` or `micromamba`.
Set `WORKSPACE` to an absolute path and use the same shell for the following commands.

```bash
export WORKSPACE=/path/to/groundingpi-workspace
export STARVLA_ROOT="$WORKSPACE/project/starVLA"
export KIT="$WORKSPACE/project/RoboScope-Kit"
export STARVLA_PYTHON="$WORKSPACE/envs/starvla/bin/python"
export SDK_PYTHON="$WORKSPACE/envs/roboscope-kit/bin/python"
export DISPLAY=''
mkdir -p "$WORKSPACE/project" "$WORKSPACE/envs" "$WORKSPACE/simulation" "$WORKSPACE/experiments"
```

The evaluation launcher expects the model environment, simulator, and adjacent RoboScope-Kit checkout in the following locations.

```text
<WORKSPACE>/
├── project/
│   ├── starVLA/
│   ├── GroundingPI/
│   └── RoboScope-Kit/
├── envs/
│   ├── starvla/
│   ├── roboscope-kit/
│   └── robotwin/                 # points to the built simulation environment
├── simulation/
│   ├── robotwin-runtime/         # simulation environment, source code, and assets
│   └── RoboTwin/                 # points to RoboTwin in the runtime directory
└── experiments/                 # checkpoints, caches, and evaluation results
```

Clone these branches for history5 training, inference, and autotuning support.

```bash
git clone --branch starvla-local-20261109 \
  https://github.com/chris1220313648/starVLA.git "$STARVLA_ROOT"
git clone --branch groundingpi-local-20261109 \
  https://github.com/chris1220313648/RoboScope-Kit.git "$KIT"
git clone --branch groundingpi-local-20261109 \
  https://github.com/chris1220313648/GroundingPI.git "$WORKSPACE/project/GroundingPI"
cd "$STARVLA_ROOT"
```

The source repositories are the [StarVLA fork](https://github.com/chris1220313648/starVLA), [GroundingPI fork](https://github.com/chris1220313648/GroundingPI), and [RoboScope-Kit fork](https://github.com/chris1220313648/RoboScope-Kit).

### 2. Install the model, SDK, and simulation environments

Use this repository's setup script for the model environment and install the SDK from the RoboScope-Kit checkout.
Run the commands below for each environment you need to create. Skip the setup for any environment that already exists.

```bash
cd "$STARVLA_ROOT"
ENV_DIR="$WORKSPACE/envs/starvla" \
GROUNDINGPI_SOURCE="$WORKSPACE/project/GroundingPI" \
bash examples/modelExtensions/GroundingPI/setup.sh

uv venv --python 3.12 --seed "$WORKSPACE/envs/roboscope-kit"
uv pip install --python "$SDK_PYTHON" -e "$KIT/packages/roboscope-kit"
"$SDK_PYTHON" -c 'import roboscope_kit; print("RoboScope SDK ready")'
```

RoboScope-Kit manages the RoboTwin environment, asset downloads, and dependency versions through [build-runtime.sh](https://github.com/chris1220313648/RoboScope-Kit/blob/groundingpi-local-20261109/benchmarks/robotwin/build-runtime.sh).
After the build finishes, link the environment and simulator to the paths expected by the workspace.

```bash
ROBOTWIN_RUNTIME="$WORKSPACE/simulation/robotwin-runtime"
KIT_PYTHON="$SDK_PYTHON" \
  bash "$KIT/benchmarks/robotwin/build-runtime.sh" "$ROBOTWIN_RUNTIME"
ln -sT "$ROBOTWIN_RUNTIME/env" "$WORKSPACE/envs/robotwin"
ln -sT "$ROBOTWIN_RUNTIME/RoboTwin" "$WORKSPACE/simulation/RoboTwin"
```

The build script runs the simulation self-test and writes its output to `$ROBOTWIN_RUNTIME/self-test`.
To reuse existing asset archives, place `background_texture.zip`, `embodiments.zip`, and `objects.zip` in one directory and set `ROBOSCOPE_ROBOTWIN_ASSETS_DIR=/path/to/archives` before running the build command. The script verifies the archives before using them.

### 3. Prepare the model package and checkpoint

Place the full GroundingPI model package used for training on the evaluation machine.
If you need to download it, run the following command from the StarVLA repository root.

```bash
cd "$STARVLA_ROOT"
"$STARVLA_PYTHON" examples/modelExtensions/GroundingPI/download_weights.py
```

When copying a training run, preserve the layout below. The model loader reads the configuration and statistics from the directory two levels above the weights file.

```text
train_b24/
├── config.yaml
├── dataset_statistics.json
├── final_model/
│   └── pytorch_model.pt
└── checkpoints/
    └── steps_45000_pytorch_model.pt    # an intermediate checkpoint is also valid
```

In the local copy of `config.yaml`, set `framework.qwenvl.base_vlm` to the absolute path of the full model package.
Keep the history settings, quaternion convention, action horizon, and normalization statistics from training. Select the weights and GPUs for evaluation.

```bash
export CHECKPOINT=/path/to/train_b24/final_model/pytorch_model.pt
export GPUS=0,1,2,3,4,5,6,7
```

### 4. Build the scene cache and run the first evaluation

For the first evaluation in a given RoboTwin environment, choose an output directory that does not yet exist and run RoboScope-Kit's [evaluate_local.py](https://github.com/chris1220313648/RoboScope-Kit/blob/groundingpi-local-20261109/examples/groundingpi/evaluate_local.py).

```bash
export EVAL_OUTPUT="$WORKSPACE/experiments/robotwin-first-eval"
"$SDK_PYTHON" "$KIT/examples/groundingpi/evaluate_local.py" \
  --root "$WORKSPACE" \
  --checkpoint "$CHECKPOINT" \
  --output "$EVAL_OUTPUT" \
  --gpus "$GPUS" \
  --episodes 20
```

For each of the 50 tasks in each suite, the launcher scans for scenes the expert can complete and saves 20 per task.
It runs the clean smoke test and full evaluation, followed by the randomized smoke test and full evaluation.
Each smoke test runs one episode of the first task. Each full suite runs 1,000 episodes, for a total of 2,000 scored episodes.
On its first prediction, each inference replica checks numerical agreement with native StarVLA inference.

The initial scan writes its logs to `scan-*.log`. The run directory also stores the reusable cache.

```text
robotwin-first-eval/
├── manifest.json
├── provenance.json
├── seed-hashes.json
└── seed-cache/
    ├── demo_clean/               # .pkl files for all 50 tasks
    └── demo_randomized/          # .pkl files for all 50 tasks
```

Use the entire run directory as `CACHE_SOURCE` for subsequent evaluations.
The `seed-cache/` distributed with the build script contains scene files for a different evaluation entry point.

### 5. Reuse the cache for subsequent evaluations

Set `CACHE_SOURCE` to the run directory from step 4 or an existing cache for the same RoboTwin revision.
First, verify the task set, RoboTwin revision, and scene file hashes.

```bash
cd "$STARVLA_ROOT"
export CACHE_SOURCE="$WORKSPACE/experiments/robotwin-first-eval"
bash examples/simBenchmarks/Robotwin/eval_files/evaluate_groundingpi_cached.sh \
  --cache-source "$CACHE_SOURCE" \
  --check-cache
```

A successful check reports `"passed": true` and `"cache_files": 100`. The check reads the cache and can run before the model loads.
The default location of the existing cache on this machine is `/share/project/robot-rfm/robot-exp/usr/cjy/experiments/roboscope-groundingpi/cache_20261110_170840`.

To reuse the cache on another machine, copy all four entries shown in step 4. Update the following fields in the copied `manifest.json` to use absolute paths on the destination machine.

| Field | Local path |
| --- | --- |
| `runtime.benchmark_python` | `$WORKSPACE/envs/robotwin/bin/python` |
| `runtime.benchmark_root` | `$WORKSPACE/simulation/RoboTwin` |
| `runtime.deploy_policy_path` | `$WORKSPACE/simulation/RoboTwin/policy/Your_Policy/deploy_policy.yml` |

The evaluation launcher generates the launcher paths and new cache paths. Preserve the original records in `provenance.json` and `seed-hashes.json`.
If the local RoboTwin revision differs from the cached revision, follow step 4 to generate a cache on this machine.

Choose another checkpoint and a new output directory, then start the evaluation for both suites.

```bash
export CHECKPOINT=/path/to/another_run/final_model/pytorch_model.pt
export EVAL_OUTPUT="$WORKSPACE/experiments/robotwin-cached-eval"
bash examples/simBenchmarks/Robotwin/eval_files/evaluate_groundingpi_cached.sh \
  --checkpoint "$CHECKPOINT" \
  --output "$EVAL_OUTPUT" \
  --cache-source "$CACHE_SOURCE" \
  --gpus "$GPUS" --concurrency 8 \
  --suites demo_clean demo_randomized
```

With a cached run, the launcher completes both smoke tests first, then runs the full clean suite followed by the full randomized suite.
Each evaluation copies the scene cache into its own output directory, together with the configuration, hashes, and results for that run.

### 6. Configure concurrency and autotuning

Evaluation uses fixed concurrency by default. `--gpus` selects the GPU IDs, with one model replica on each GPU.
`--concurrency` sets the total number of simulation workers and defaults to the number of GPUs.
The initial cache-building run uses one worker and one model replica per GPU. Both launchers run their smoke tests on the first GPU in the list.

| Setup | Cached evaluation arguments |
| --- | --- |
| Eight GPUs, both suites | `--gpus 0,1,2,3,4,5,6,7 --concurrency 8 --suites demo_clean demo_randomized` |
| One GPU, both suites | `--gpus 0 --concurrency 1 --suites demo_clean demo_randomized` |
| Two GPUs, clean only | `--gpus 0,1 --concurrency 2 --suites demo_clean` |

For example, run the clean suite on a single GPU as follows.

```bash
export EVAL_OUTPUT="$WORKSPACE/experiments/robotwin-clean-single-gpu"
bash examples/simBenchmarks/Robotwin/eval_files/evaluate_groundingpi_cached.sh \
  --checkpoint "$CHECKPOINT" \
  --output "$EVAL_OUTPUT" \
  --cache-source "$CACHE_SOURCE" \
  --gpus 0 --concurrency 1 \
  --suites demo_clean
```

The cached evaluation launcher also supports `--autotune`. RoboScope runs tuning episodes on the selected GPUs for each suite independently.
It selects the number of simulation workers `K` and model replicas `g`, then starts the full evaluation automatically.

```bash
export EVAL_OUTPUT="$WORKSPACE/experiments/robotwin-autotune"
bash examples/simBenchmarks/Robotwin/eval_files/evaluate_groundingpi_cached.sh \
  --checkpoint "$CHECKPOINT" \
  --output "$EVAL_OUTPUT" \
  --cache-source "$CACHE_SOURCE" \
  --gpus "$GPUS" --autotune \
  --suites demo_clean demo_randomized
```

`--autotune` and `--concurrency` are mutually exclusive. Omitting both uses fixed concurrency.
Autotuning uses `defaults.autotune_strategy` from the cache manifest, falling back to RoboScope's default `diagonal` strategy if the field is absent.
Tuning starts after the smoke tests pass. Probe episodes are stored separately, and each suite scores 20 episodes for each of its 50 tasks.
When multiple workers share a model replica, the [policy adapter](examples/simBenchmarks/Robotwin/eval_files/roboscope_policy.py) keeps a separate image history and queue of pending actions for each episode.

The launcher records the tuning search in `<suite>/autotune/selection.json`. It writes the selected `k` and `g` to the `autotune` field in `<suite>/result.json` and to `suites.<suite>.autotune` in `summary.json`.
Use the following command to inspect the search progress for the clean suite.

```bash
"$SDK_PYTHON" -m json.tool "$EVAL_OUTPUT/demo_clean/autotune/selection.json"
```

### 7. Monitor progress and read the results

In a second terminal, set `SDK_PYTHON` and `EVAL_OUTPUT` for this run, then check the current stage.

```bash
"$SDK_PYTHON" -m json.tool "$EVAL_OUTPUT/summary.json"
```

Once a suite starts, you can inspect its progress and log. For example, these commands show the full clean evaluation.

```bash
"$SDK_PYTHON" -m json.tool "$EVAL_OUTPUT/demo_clean/progress.json"
tail -n 60 "$EVAL_OUTPUT/demo_clean.log"
```

When the run finishes, `state` in `summary.json` is `complete`. `REPORT.md` summarizes the results by task and suite.
The following commands display the report and print a table of suite success rates.

```bash
cat "$EVAL_OUTPUT/REPORT.md"
"$SDK_PYTHON" - "$EVAL_OUTPUT/summary.json" <<'PY'
import json
import sys

summary = json.load(open(sys.argv[1]))
print("State:", summary["state"])
print("| Suite | Successes | Episodes | Success rate |")
print("| --- | ---: | ---: | ---: |")
for suite, values in summary["suites"].items():
    result = values["result"]
    print(f'| {suite} | {result["successes"]} | {result["episodes"]} | {result["success_rate"]:.1%} |')
PY
```

| Output | Contents |
| --- | --- |
| `summary.json`, `REPORT.md` | Run status and success rates by suite and task |
| `<suite>/result.json` | Full results and counts for the suite |
| `<suite>/progress.json`, `<suite>.log` | Suite progress and log |
| `<suite>/errors.jsonl`, `<suite>/workers/`, `<suite>/native-logs/` | Runtime errors, worker logs, and simulator logs |
| `provenance.json`, `seed-hashes.json` | Checkpoint hash, code revisions, and scene provenance |
| `parity-*.json` | Numerical agreement checks against native inference |

By default, each suite scores 1,000 episodes, with 20 episodes per task. Smoke test results are stored separately in `<suite>-smoke/`.
Unsuccessful task attempts count toward the episode results. Simulation and model exceptions are recorded in `errors.jsonl` and can be investigated using the corresponding logs.

## Code and documentation

| Topic | Reference |
| --- | --- |
| Backbone loading, vision-language inputs, and tokenizer | [GroundingPIInterface](starVLA/model/modules/vlm/GroundingPI.py) |
| π0.5 action expert, training, and inference | [GroundingPIPI05](starVLA/model/framework/VLM4A/GroundingPIPI05.py) |
| LeRobot v3 dataset adapter | [robotwin_eef_lerobot_dataset.py](examples/simBenchmarks/Robotwin/train_files/robotwin_eef_lerobot_dataset.py) |
| End-effector conversions and history frame indexing | [robotwin_eef.py](examples/simBenchmarks/Robotwin/robotwin_eef.py) |
| Environment setup and other action frameworks | [GroundingPI model guide](examples/modelExtensions/GroundingPI/README.md) |
| Data validation and training entry point | [groundingpi_robotwin.py](examples/simBenchmarks/Robotwin/train_files/groundingpi_robotwin.py) |
| RoboScope evaluation scheduling | [evaluate_groundingpi_cached.py](examples/simBenchmarks/Robotwin/eval_files/evaluate_groundingpi_cached.py) |

To add a benchmark, reuse the shared trainer and model interfaces. Define the camera, language, state, action, and normalization conventions in the dataset and policy adapters.
Validate the data, run a training smoke test, reload the checkpoint, and run a simulation smoke test before the full evaluation. Save the configuration, code revisions, and results.
