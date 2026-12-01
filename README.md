# GroundingPI for StarVLA

以 **GroundingPI 作为视觉语言骨干（backbone）**，在 StarVLA 中训练和部署机器人动作策略。
GroundingPI 编码相机图像与任务指令，动作模块结合这些特征和机器人状态，预测可执行的动作序列。
本仓库复用 StarVLA 的训练器、数据接口、归一化和 checkpoint 管理，并通过
[RoboScope-Kit](https://github.com/chris1220313648/RoboScope-Kit) 接入并行仿真评测。

当前主要使用示例是 **GroundingPI × π0.5 + RoboTwin**：LeRobot v3 数据、EEF20 状态与动作、
五帧历史图像、可选 CoT 辅助监督，以及 clean / randomized 双场景评测。

## 模型结构与支持的框架

GroundingPI 通过原生 processor、tokenizer 和 chat template 处理视觉语言输入；
[`GroundingPIInterface`](starVLA/model/modules/vlm/GroundingPI.py) 将它接入 StarVLA 的模型接口。
模型从完整的本地权重包加载，训练与推理使用相同的输入编码约定。

| `framework.name` | 动作预测方式 | 实现 |
| --- | --- | --- |
| `GroundingPIPI05` | π0.5 风格 flow matching；动作专家逐层读取骨干前缀 K/V | [PI05](starVLA/model/framework/VLM4A/GroundingPIPI05.py) |
| `GroundingPIPI` | 复用 QwenPI 的逐层 flow-matching 动作模块 | [PI](starVLA/model/framework/VLM4A/GroundingPIPI.py) |
| `GroundingPIPIV3` | 复用 QwenPI_v3 的逐层特征投影与 cross-DiT 动作模块 | [PI v3](starVLA/model/framework/VLM4A/GroundingPIPIV3.py) |
| `GroundingPIOFT` | 并行连续动作回归 | [OFT](starVLA/model/framework/VLM4A/GroundingPIOFT.py) |
| `GroundingPIFast` | 自回归生成 FAST 动作 token | [FAST](starVLA/model/framework/VLM4A/GroundingPIFast.py) |

下面的训练、数据和评测命令面向 `GroundingPIPI05`。其他框架的配置与 smoke 入口见
[GroundingPI 模型接入说明](examples/modelExtensions/GroundingPI/README.md)。

### GroundingPI × π0.5

图像与指令进入 GroundingPI 前缀，归一化状态与带噪动作进入动作专家。
动作专家通过 flow matching 学习动作序列，推理时复用前缀 K/V，迭代去噪得到动作块。
参考配置使用 `continuous_expert_token`，将机器人状态编码为动作流中的连续 token。

参考脚本采用 `vlm_attention_mode: causal`：视觉语言序列保持因果注意力，动作流内部双向可见，
并读取公共图像／指令前缀；骨干前缀不能读取动作。启用 CoT 时，动作流不能读取真实答案 token。
此模式配合 FlashAttention2；旧 checkpoint 中的 `prefix_bidirectional` 模式仍按保存配置加载。

CoT 提供目标框等辅助文本监督，总损失为 `action_loss + cot_loss_weight * cot_loss`。
推理直接使用图像、指令和机器人状态预测动作。

## 环境与预训练权重

从仓库根目录执行命令。模型环境使用 Python 3.12、PyTorch 2.7.1 和 GroundingPI 配套的
Transformers fork 和 FlashAttention2，统一通过 GroundingPI 专用安装脚本安装。
新机器的完整环境准备步骤见下方“RoboScope 推理与评测”。

本机已有模型环境时可直接使用 `../../envs/starvla/bin/python`。新建环境时，先准备包含
`third_party/manifest.json` 及依赖归档的 GroundingPI 源码目录，并配置网络代理与 `uv`：

```bash
ENV_DIR=/path/to/new/starvla-env \
GROUNDINGPI_SOURCE=/path/to/GroundingPI-source \
bash examples/modelExtensions/GroundingPI/setup.sh
```

安装脚本在新目录中创建环境，校验 Transformers 归档的 SHA256，并记录环境依赖。
完整模型包应包含权重、配置、processor/tokenizer 和模型自定义代码。已有模型时，将
`framework.qwenvl.base_vlm` 指向该目录；默认位置为 `playground/Pretrained_models/GroundingPI`。

需要下载时可使用现有入口：

```bash
/path/to/starvla-env/bin/python examples/modelExtensions/GroundingPI/download_weights.py
```

该脚本下载 GroundingPI 和 FAST tokenizer 到 `playground/Pretrained_models/`，并记录解析到的模型 revision；
再次运行会沿用已记录的 revision。团队长期复用的公开权重按存储约定整理到 `/share/project/robot-model`。
详细依赖、下载和模型验证说明见 [GroundingPI 环境文档](examples/modelExtensions/GroundingPI/README.md)。

RoboScope SDK、模型服务和 RoboTwin 仿真使用独立 Python 环境。本机启动入口默认使用工作区
`envs/roboscope-kit`、`envs/starvla`、`envs/robotwin`，以及 `simulation/RoboTwin` 中的仿真资源。
下方评测教程说明这些目录的建立方式和缓存迁移方法。

## RoboTwin 数据与输入约定

参考流程直接读取 LeRobot v3 的 episode 元数据、Parquet 和 RGB 视频，并按任务、episode 和 frame 对齐。
状态和动作采用 **EEF20**；源数据保持只读，索引、统计量和预处理缓存写入独立的可写目录。

| 项目 | 参考配置 |
| --- | --- |
| 数据 | `robotwin2.0_EEF20_RGB_Lerobotv3` 的 clean 划分 |
| 图像 | 头部视角在上、左右腕部视角在下，拼图宽 320、高 384 |
| 历史 | `history_frames: 4`、`history_stride: 40`，共 5 张拼图，包含首帧和当前帧 |
| 历史不足时 | `history_padding: current_at_end`，可用窗口帧按时间顺序排列，末尾用当前帧补齐 |
| 状态／动作 | 20 维，绝对末端动作；新 LeRobot checkpoint 保存 `wxyz` 四元数约定 |
| 动作预测 | `action_horizon: 32`；参考推理去噪步数为 10 |
| CoT | 按原始任务、episode 和 frame 对齐；缺失答案的样本只计算动作损失 |
| 训练增强 | 参考脚本使用颜色增强 0.2，并过滤静态片段；评测不使用随机训练增强 |

历史窗口使用环境步索引；RoboScope 每 8 步观察一次，模型每 32 步预测一次动作，再依次执行四个 8 步动作块。
策略封装使用训练统计量完成状态归一化和动作反归一化，再将预测转换为仿真末端动作。
回合切换时清空图像历史和未执行动作。推理始终读取 checkpoint 的历史填充及动作配置。

数据默认根目录为 `/share/project/robot-rfm/robot-processed-data/lerobot_v3_data/robotwin2.0_EEF20_RGB_Lerobotv3`。
CoT 默认目录为 `/share/project/robot-rfm/robot-processed-data/lerobot_v3_data/robotwin2.0_Lerobotv3_cot/clean/20261029_v1`，
可用 `--cot-root` 覆盖；对齐逻辑见 [LeRobot 数据适配](examples/simBenchmarks/Robotwin/train_files/robotwin_eef_lerobot_dataset.py)。
`--dataset-root` 指定源数据，`--data-root` 指定可写缓存；更换源数据或 CoT 版本时使用新的缓存目录。

## 训练：GroundingPI × π0.5 history5

参考脚本示例：
[`run_groundingpi_pi05_eef_lerobot_rgb_cot01_seen100_aug_causal_history5_stride40.sh`](examples/simBenchmarks/Robotwin/train_files/run_groundingpi_pi05_eef_lerobot_rgb_cot01_seen100_aug_causal_history5_stride40.sh)。

该脚本使用 [history5 causal YAML](examples/simBenchmarks/Robotwin/train_files/groundingpipi05_eef_history5_stride40_causal.yaml)，
再由 LeRobot 训练入口覆盖数据加载器、CoT 和运行参数。运行目录中的 `launch.yaml`、
`config.full.yaml` 和启动命令记录最终配置。

| 参数 | 参考脚本默认值 |
| --- | --- |
| GPU / 每卡 batch | 8 卡 / 24；梯度累积为 1 时全局 batch 为 192 |
| 正式训练 | 50,000 步，每 5,000 步保存 checkpoint |
| Smoke | 30 步 |
| CoT / 指令 | CoT 权重 0.1，使用 seen 指令 |
| 注意力 | causal + FlashAttention2 |
| 显存策略 | 开启语言和视觉梯度检查点；严格 batch，OOM 时停止 |
| 后续评测 | 自动运行 RoboScope clean 和 randomized，各 50×20 回合 |

完整流程为：场景缓存校验 → 数据验证 → smoke 训练及验证 → 正式训练 → 最终 checkpoint 验证 → RoboScope 评测。
将路径替换为本机位置，并为本次训练设置新的输出目录：

```bash
STARVLA_PYTHON=/path/to/starvla-env/bin/python \
SDK_PYTHON=/path/to/roboscope-kit-env/bin/python \
CACHE_SOURCE=/path/to/verified_robotwin_cache \
OUTPUT_PATH=/path/to/new_train_run \
GPUS=0,1,2,3,4,5,6,7 BATCH_SIZE=24 \
bash examples/simBenchmarks/Robotwin/train_files/run_groundingpi_pi05_eef_lerobot_rgb_cot01_seen100_aug_causal_history5_stride40.sh
```

用 `GPUS`、`BATCH_SIZE`、`OUTPUT_PATH` 设置资源与输出，用追加参数覆盖训练流水线参数，
例如 `--steps 10000`、`--dataset-root /path/to/dataset`、`--data-root /path/to/new_cache`、`--cot-root /path/to/cot`。
输出路径统一使用 `OUTPUT_PATH`，以保证后续自动评测找到同一运行目录。
外层参考脚本会自动评测；仅需训练时应直接使用
[`run_groundingpi_pi05_pipeline.py`](examples/simBenchmarks/Robotwin/train_files/run_groundingpi_pi05_pipeline.py) 并设置 `--train-only`。

运行目录保留配置、日志、代码与环境记录及 `status.json`。默认 batch 对应的最终模型位于
`train_b24/final_model/pytorch_model.pt`；实际子目录以 `status.json` 的 `run_dir` 为准。
模型恢复与推理使用同一运行目录中的 `config.yaml`、`dataset_statistics.json` 和权重。

## RoboScope 推理与评测

评测加速代码位于
[RoboScope-Kit 的 GroundingPI 分支](https://github.com/chris1220313648/RoboScope-Kit/tree/groundingpi-local-20261109)。
它将仿真 worker 与模型副本分开调度，在多张 GPU 上并行执行回合；场景缓存复用已完成的专家有效性检查，
减少重复评测不同 checkpoint 时的准备开销。history5 策略每次预测 32 步动作，分四个 8 步动作块执行。

以下流程采用 `robotwin-local-v1` 协议，分别报告 clean 和 randomized 成绩。
新机器从第 1 步开始；已有环境和场景缓存时，设置工作区变量、准备 checkpoint 后直接使用第 5 步。

### 1. 准备工作区与代码

使用 Linux x86_64 GPU 主机，先准备 NVIDIA 驱动及 Vulkan、CUDA Toolkit（含 `nvcc`）、
`git`、`rsync`、`curl`、`unzip`、编译工具、`uv`，以及 `conda` 或 `micromamba`。
下面的变量在同一个终端中使用，`WORKSPACE` 设置为绝对路径：

```bash
export WORKSPACE=/path/to/groundingpi-workspace
export STARVLA_ROOT="$WORKSPACE/project/starVLA"
export KIT="$WORKSPACE/project/RoboScope-Kit"
export STARVLA_PYTHON="$WORKSPACE/envs/starvla/bin/python"
export SDK_PYTHON="$WORKSPACE/envs/roboscope-kit/bin/python"
export DISPLAY=''
mkdir -p "$WORKSPACE/project" "$WORKSPACE/envs" "$WORKSPACE/simulation" "$WORKSPACE/experiments"
```

评测入口按以下布局查找模型环境、仿真和相邻的 RoboScope-Kit 仓库：

```text
<WORKSPACE>/
├── project/
│   ├── starVLA/
│   ├── GroundingPI/
│   └── RoboScope-Kit/
├── envs/
│   ├── starvla/
│   ├── roboscope-kit/
│   └── robotwin/                 # 指向构建出的仿真环境
├── simulation/
│   ├── robotwin-runtime/         # 仿真环境、源码和资源
│   └── RoboTwin/                 # 指向 runtime 中的 RoboTwin
└── experiments/                 # checkpoint、缓存和评测结果
```

**history5 代码版本：**2026-12-01 检查时，StarVLA 与 RoboScope-Kit 的远程分支尚未同步本工作区的 history5 改动。
本工作区的 RoboScope-Kit 提交为 `12a3dd1`，包含历史帧、动作缓存和 checkpoint 历史填充配置支持。
新机器先从训练工作区同步 StarVLA 和 RoboScope-Kit，包括 Git 记录及本地代码改动；环境在新机器上重新安装。
将 `SOURCE_HOST` 替换为可通过 SSH 访问的源主机。
在团队服务器上访问 GitHub、Hugging Face 前使用 `proxy intl`；国内源使用 `proxy cn`。
若当前终端没有 `proxy` 命令，先执行 `source /etc/profile.d/99-default-proxy.sh`。

```bash
SOURCE_HOST=user@source-server
SOURCE_WORKSPACE=/share/project/robot-rfm/robot-exp/usr/cjy

rsync -a --exclude='/playground/' --exclude='/wandb/' --exclude='/logs/' \
  --exclude='/.venv/' --exclude='__pycache__/' --exclude='.pytest_cache/' \
  "$SOURCE_HOST:$SOURCE_WORKSPACE/project/starVLA/" "$STARVLA_ROOT/"
rsync -a --exclude='/.venv/' --exclude='__pycache__/' --exclude='.pytest_cache/' \
  "$SOURCE_HOST:$SOURCE_WORKSPACE/project/RoboScope-Kit/" "$KIT/"
git clone --branch groundingpi-local-20261109 \
  https://github.com/chris1220313648/GroundingPI.git "$WORKSPACE/project/GroundingPI"
cd "$STARVLA_ROOT"
```

源仓库分别为 [StarVLA fork](https://github.com/chris1220313648/starVLA)、
[GroundingPI fork](https://github.com/chris1220313648/GroundingPI) 和
[RoboScope-Kit fork](https://github.com/chris1220313648/RoboScope-Kit)。

### 2. 安装模型、SDK 和仿真环境

模型环境使用本仓库的专用安装脚本；SDK 从刚同步的 RoboScope-Kit 源码安装。
以下命令在新环境目录中执行，已有对应环境时可跳过：

```bash
cd "$STARVLA_ROOT"
ENV_DIR="$WORKSPACE/envs/starvla" \
GROUNDINGPI_SOURCE="$WORKSPACE/project/GroundingPI" \
bash examples/modelExtensions/GroundingPI/setup.sh

uv venv --python 3.12 --seed "$WORKSPACE/envs/roboscope-kit"
uv pip install --python "$SDK_PYTHON" -e "$KIT/packages/roboscope-kit"
"$SDK_PYTHON" -c 'import roboscope_kit; print("RoboScope SDK ready")'
```

RoboTwin 的环境、资源下载和依赖版本由
[build-runtime.sh](https://github.com/chris1220313648/RoboScope-Kit/blob/groundingpi-local-20261109/benchmarks/robotwin/build-runtime.sh)
统一管理。构建完成后，将其接到工作区的固定入口：

```bash
ROBOTWIN_RUNTIME="$WORKSPACE/simulation/robotwin-runtime"
KIT_PYTHON="$SDK_PYTHON" \
  bash "$KIT/benchmarks/robotwin/build-runtime.sh" "$ROBOTWIN_RUNTIME"
ln -sT "$ROBOTWIN_RUNTIME/env" "$WORKSPACE/envs/robotwin"
ln -sT "$ROBOTWIN_RUNTIME/RoboTwin" "$WORKSPACE/simulation/RoboTwin"
```

构建脚本自动执行仿真 self-test，输出位于 `$ROBOTWIN_RUNTIME/self-test`。
已有资源压缩包时，可在构建命令前设置
`ROBOSCOPE_ROBOTWIN_ASSETS_DIR=/path/to/archives`，目录内放置
`background_texture.zip`、`embodiments.zip` 和 `objects.zip`，脚本校验后直接使用。

### 3. 准备模型包与 checkpoint

将训练时使用的 GroundingPI 完整模型包放到本机；需要下载时，在 StarVLA 根目录运行：

```bash
cd "$STARVLA_ROOT"
"$STARVLA_PYTHON" examples/modelExtensions/GroundingPI/download_weights.py
```

复制训练运行目录时，保留以下相对位置。模型加载器从权重文件的上两级目录读取配置和统计量：

```text
train_b24/
├── config.yaml
├── dataset_statistics.json
├── final_model/
│   └── pytorch_model.pt
└── checkpoints/
    └── steps_45000_pytorch_model.pt    # 也可选择中间 checkpoint
```

在本机副本的 `config.yaml` 中，将 `framework.qwenvl.base_vlm` 指向本机完整模型包的绝对路径。
历史帧、四元数约定、动作 horizon 和归一化统计量沿用训练配置。然后选择本次评测的权重和 GPU：

```bash
export CHECKPOINT=/path/to/train_b24/final_model/pytorch_model.pt
export GPUS=0,1,2,3,4,5,6,7
```

### 4. 首次运行：生成场景缓存并评测

首次在当前 RoboTwin 环境下评测时，使用 RoboScope-Kit 的
[evaluate_local.py](https://github.com/chris1220313648/RoboScope-Kit/blob/groundingpi-local-20261109/examples/groundingpi/evaluate_local.py)。
为本次运行选择尚不存在的输出目录：

```bash
export EVAL_OUTPUT="$WORKSPACE/experiments/robotwin-first-eval"
"$SDK_PYTHON" "$KIT/examples/groundingpi/evaluate_local.py" \
  --root "$WORKSPACE" \
  --checkpoint "$CHECKPOINT" \
  --output "$EVAL_OUTPUT" \
  --gpus "$GPUS" \
  --episodes 20
```

入口为 clean 和 randomized 各 50 个任务扫描专家可完成的场景，每任务保存 20 个，
然后依次执行 clean smoke、clean 正式评测、randomized smoke 和 randomized 正式评测。
每个 smoke 运行首个任务的一个回合；每个正式场景运行 1,000 回合，共 2,000 回合。
推理副本首次预测会检查与 StarVLA 原生推理的数值一致性。

首次扫描的日志为 `scan-*.log`。运行目录同时保存可复用的缓存：

```text
robotwin-first-eval/
├── manifest.json
├── provenance.json
├── seed-hashes.json
└── seed-cache/
    ├── demo_clean/               # 50 个任务的 .pkl 文件
    └── demo_randomized/          # 50 个任务的 .pkl 文件
```

后续将该运行目录作为 `CACHE_SOURCE`。这里使用的是本地评测入口生成的完整缓存目录；
构建脚本自带的 `seed-cache/` 是另一套入口使用的场景文件。

### 5. 后续运行：复用缓存评测

设置 `CACHE_SOURCE` 为上一步的运行目录，或已有的同版本 RoboTwin 缓存目录。
先检查任务集合、RoboTwin revision 和场景文件哈希：

```bash
cd "$STARVLA_ROOT"
export CACHE_SOURCE="$WORKSPACE/experiments/robotwin-first-eval"
bash examples/simBenchmarks/Robotwin/eval_files/evaluate_groundingpi_cached.sh \
  --cache-source "$CACHE_SOURCE" \
  --check-cache
```

成功时输出包含 `"passed": true` 和 `"cache_files": 100`。检查只读取缓存，可在模型加载前执行。
本机已有缓存的默认位置是
`/share/project/robot-rfm/robot-exp/usr/cjy/experiments/roboscope-groundingpi/cache_20261110_170840`。

跨机器复用时，复制上方列出的四项内容，在复制后的 `manifest.json` 中将以下字段改为本机绝对路径：

| 字段 | 本机位置 |
| --- | --- |
| `runtime.benchmark_python` | `$WORKSPACE/envs/robotwin/bin/python` |
| `runtime.benchmark_root` | `$WORKSPACE/simulation/RoboTwin` |
| `runtime.deploy_policy_path` | `$WORKSPACE/simulation/RoboTwin/policy/Your_Policy/deploy_policy.yml` |

启动器路径和新缓存路径由评测入口生成。`provenance.json` 与 `seed-hashes.json` 保留原记录；
若本机 RoboTwin revision 与缓存不同，使用第 4 步在本机生成缓存。

选择另一个 checkpoint，并设置新的输出目录，启动双场景评测：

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

缓存入口先完成两个场景的 smoke，再依次运行 clean 和 randomized 正式评测。
每次评测会将场景缓存复制到自己的输出目录，保留本次使用的配置、哈希和结果。

### 6. 固定并发与自动调优

默认使用固定并发：`--gpus` 指定 GPU 编号，每张卡启动一个模型副本；`--concurrency` 指定仿真 worker 总数，
省略时等于 GPU 数。首次生成缓存的入口使用每卡一个 worker 和一个模型副本。
两个入口的 smoke 都使用 GPU 列表中的第一张卡。

| 用法 | 缓存评测参数 |
| --- | --- |
| 八卡双场景 | `--gpus 0,1,2,3,4,5,6,7 --concurrency 8 --suites demo_clean demo_randomized` |
| 单卡双场景 | `--gpus 0 --concurrency 1 --suites demo_clean demo_randomized` |
| 两卡仅 clean | `--gpus 0,1 --concurrency 2 --suites demo_clean` |

例如，用单卡只评测 clean：

```bash
export EVAL_OUTPUT="$WORKSPACE/experiments/robotwin-clean-single-gpu"
bash examples/simBenchmarks/Robotwin/eval_files/evaluate_groundingpi_cached.sh \
  --checkpoint "$CHECKPOINT" \
  --output "$EVAL_OUTPUT" \
  --cache-source "$CACHE_SOURCE" \
  --gpus 0 --concurrency 1 \
  --suites demo_clean
```

缓存评测入口也支持 `--autotune`。RoboScope 在指定 GPU 上分别为 clean 和 randomized
运行调优回合，选择仿真 worker 数 `K` 和模型副本数 `g`，然后自动开始正式评测：

```bash
export EVAL_OUTPUT="$WORKSPACE/experiments/robotwin-autotune"
bash examples/simBenchmarks/Robotwin/eval_files/evaluate_groundingpi_cached.sh \
  --checkpoint "$CHECKPOINT" \
  --output "$EVAL_OUTPUT" \
  --cache-source "$CACHE_SOURCE" \
  --gpus "$GPUS" --autotune \
  --suites demo_clean demo_randomized
```

`--autotune` 与 `--concurrency` 互斥；省略两者时仍使用固定并发。
调优策略沿用缓存 manifest 的 `defaults.autotune_strategy`，未设置时使用 RoboScope 默认的 `diagonal`。
调优在 smoke 通过后进行，探测回合独立保存，正式计分仍为每场景 50×20 回合。
多个 worker 共享模型副本时，本仓库的
[策略适配器](examples/simBenchmarks/Robotwin/eval_files/roboscope_policy.py)
为每个回合保留独立的历史图像和待执行动作。

调优过程记录在 `<suite>/autotune/selection.json`，最终 `k`、`g` 写入
`<suite>/result.json` 的 `autotune` 字段，并同步到
`summary.json` 的 `suites.<suite>.autotune`。例如查看 clean 的搜索进度：

```bash
"$SDK_PYTHON" -m json.tool "$EVAL_OUTPUT/demo_clean/autotune/selection.json"
```

### 7. 查看进度和结果

在另一个终端设置 `SDK_PYTHON` 和本次运行的 `EVAL_OUTPUT`，查看当前阶段：

```bash
"$SDK_PYTHON" -m json.tool "$EVAL_OUTPUT/summary.json"
```

进入某个场景后，可查看该场景的详细进度与日志。以下以 clean 正式评测为例：

```bash
"$SDK_PYTHON" -m json.tool "$EVAL_OUTPUT/demo_clean/progress.json"
tail -n 60 "$EVAL_OUTPUT/demo_clean.log"
```

全部完成时，`summary.json` 的 `state` 为 `complete`，`REPORT.md` 提供逐任务和场景汇总：

```bash
cat "$EVAL_OUTPUT/REPORT.md"
"$SDK_PYTHON" - "$EVAL_OUTPUT/summary.json" <<'PY'
import json
import sys

summary = json.load(open(sys.argv[1]))
print("State:", summary["state"])
print("| 场景 | 成功次数 | 回合数 | 成功率 |")
print("| --- | ---: | ---: | ---: |")
for suite, values in summary["suites"].items():
    result = values["result"]
    print(f'| {suite} | {result["successes"]} | {result["episodes"]} | {result["success_rate"]:.1%} |')
PY
```

| 输出 | 用途 |
| --- | --- |
| `summary.json`、`REPORT.md` | 运行状态、两种场景及逐任务成功率 |
| `<suite>/result.json` | 对应场景的完整结果和计数 |
| `<suite>/progress.json`、`<suite>.log` | 进度及场景日志 |
| `<suite>/errors.jsonl`、`<suite>/workers/`、`<suite>/native-logs/` | 运行异常、worker 和仿真日志 |
| `provenance.json`、`seed-hashes.json` | checkpoint 哈希、代码版本和场景来源 |
| `parity-*.json` | 原生推理一致性检查 |

默认双场景结果各包含 1,000 回合，每任务 20 回合；smoke 单独存放在 `<suite>-smoke/`。
任务未成功计入回合结果，仿真或模型异常记录在 `errors.jsonl`，对应日志用于定位问题。

## 代码与文档导航

| 内容 | 入口 |
| --- | --- |
| 骨干加载、视觉语言输入与 tokenizer | [GroundingPIInterface](starVLA/model/modules/vlm/GroundingPI.py) |
| π0.5 动作专家与训练／推理 | [GroundingPIPI05](starVLA/model/framework/VLM4A/GroundingPIPI05.py) |
| LeRobot v3 数据适配 | [robotwin_eef_lerobot_dataset.py](examples/simBenchmarks/Robotwin/train_files/robotwin_eef_lerobot_dataset.py) |
| EEF 转换与历史帧索引 | [robotwin_eef.py](examples/simBenchmarks/Robotwin/robotwin_eef.py) |
| 环境安装及其他动作框架 | [GroundingPI 模型说明](examples/modelExtensions/GroundingPI/README.md) |
| 数据校验与训练入口 | [groundingpi_robotwin.py](examples/simBenchmarks/Robotwin/train_files/groundingpi_robotwin.py) |
| RoboScope 评测组织 | [evaluate_groundingpi_cached.py](examples/simBenchmarks/Robotwin/eval_files/evaluate_groundingpi_cached.py) |

接入其他 benchmark 时，复用公共训练器与模型接口，在数据和策略适配层定义相机、语言、状态、动作及归一化约定。
按数据检查、训练 smoke、checkpoint 重载、仿真 smoke 和完整评测逐步验证，并保存配置、代码版本和结果。
