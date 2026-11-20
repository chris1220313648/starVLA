# GroundingPI for StarVLA

以 **GroundingPI 作为视觉语言骨干（backbone）**，在 StarVLA 中训练和部署机器人动作策略。
GroundingPI 编码相机图像与任务指令，动作模块结合这些特征和机器人状态，预测可执行的动作序列。
本仓库复用 StarVLA 的训练器、数据接口、归一化和 checkpoint 管理，并通过 RoboScope 接入仿真评测。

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
框架已注册、通过前向／反向或 checkpoint 重载检查，并不等于已经获得完整的机器人任务成功率；
任务成绩应以相应 checkpoint 的完整评测结果为准。

### GroundingPI × π0.5

图像与指令进入 GroundingPI 前缀，归一化状态与带噪动作进入动作专家。
动作专家通过 flow matching 学习动作序列，推理时复用前缀 K/V，迭代去噪得到动作块。
参考配置使用 `continuous_expert_token`，将机器人状态编码为动作流中的连续 token。

参考脚本采用 `vlm_attention_mode: causal`：视觉语言序列保持因果注意力，动作流内部双向可见，
并读取公共图像／指令前缀；骨干前缀不能读取动作。启用 CoT 时，动作流不能读取真实答案 token。
此模式配合 FlashAttention2；旧 checkpoint 中的 `prefix_bidirectional` 模式仍按保存配置加载。

CoT 提供目标框等辅助文本监督，总损失为 `action_loss + cot_loss_weight * cot_loss`。
推理使用图像、指令和机器人状态，不需要 CoT 标注，也不额外生成一段 CoT 文本后再预测动作。

## 环境与预训练权重

从仓库根目录执行命令。模型环境使用 Python 3.12、PyTorch 2.7.1 和 GroundingPI 配套的
Transformers fork；专用安装脚本还安装 FlashAttention2。应使用该环境的依赖，根目录
`requirements.txt` 中的 Transformers 版本不适用于这套 GroundingPI 接入。

本机已有模型环境时可直接使用 `../../envs/starvla/bin/python`。新建环境时，先准备包含
`third_party/manifest.json` 及依赖归档的 GroundingPI 源码目录，并配置网络代理与 `uv`：

```bash
ENV_DIR=/path/to/new/starvla-env \
GROUNDINGPI_SOURCE=/path/to/GroundingPI-source \
bash examples/modelExtensions/GroundingPI/setup.sh
```

安装脚本校验 Transformers 归档的 SHA256，并记录环境依赖；目标环境目录必须尚不存在。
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
迁移机器时需核对生成的 policy 配置、benchmark manifest 和对应资源路径。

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
状态归一化由策略封装完成，动作预测经同一份训练统计量反归一化后转换为仿真末端动作，避免重复处理。
回合切换时清空图像历史和未执行动作。推理始终读取 checkpoint 的历史填充及动作配置。

数据默认根目录为 `/share/project/robot-rfm/robot-processed-data/lerobot_v3_data/robotwin2.0_EEF20_RGB_Lerobotv3`。
CoT 默认目录为 `/share/project/robot-rfm/robot-processed-data/lerobot_v3_data/robotwin2.0_Lerobotv3_cot/clean/20261029_v1`，
可用 `--cot-root` 覆盖；对齐逻辑见 [LeRobot 数据适配](examples/simBenchmarks/Robotwin/train_files/robotwin_eef_lerobot_dataset.py)。
`--dataset-root` 指定源数据，`--data-root` 指定可写缓存；更换源数据或 CoT 版本时使用新的缓存目录。

## 训练：GroundingPI × π0.5 history5

参考脚本示例：
[`run_groundingpi_pi05_eef_lerobot_rgb_cot01_seen100_aug_causal_history5_stride40.sh`](examples/simBenchmarks/Robotwin/train_files/run_groundingpi_pi05_eef_lerobot_rgb_cot01_seen100_aug_causal_history5_stride40.sh)。

该脚本使用 [history5 causal YAML](examples/simBenchmarks/Robotwin/train_files/groundingpipi05_eef_history5_stride40_causal.yaml)，
再由 LeRobot 训练入口覆盖数据加载器、CoT 和运行参数。应以运行目录中保存的 `launch.yaml`、
`config.full.yaml` 和启动命令为准。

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
所有路径占位符均需替换，输出目录必须是新目录：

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
`config.yaml`、`dataset_statistics.json` 和权重共同用于模型恢复与推理，应一起保留。

## RoboScope 推理与评测

已有 checkpoint 可单独评测，使用新的输出目录：

```bash
SDK_PYTHON=/path/to/roboscope-kit-env/bin/python \
bash examples/simBenchmarks/Robotwin/eval_files/evaluate_groundingpi_cached.sh \
  --checkpoint /path/to/train_b24/final_model/pytorch_model.pt \
  --output /path/to/new_eval_run \
  --cache-source /path/to/verified_robotwin_cache \
  --gpus 0,1,2,3,4,5,6,7 --concurrency 8 \
  --suites demo_clean demo_randomized
```

入口先核对缓存对应的 RoboTwin revision、任务集合和文件哈希，再进行两个场景的单回合 smoke，
通过后正式评测。每个场景 50 个任务、每任务 20 回合，共 2,000 个正式回合；smoke 不计入成绩。
每个推理副本首次预测还检查与 StarVLA 原生推理的数值一致性。

| 输出 | 用途 |
| --- | --- |
| `summary.json`、`REPORT.md` | 运行状态、两种场景及逐任务成功率 |
| `<suite>/result.json` | 对应场景的完整结果和计数 |
| `<suite>/progress.json`、日志及 `errors.jsonl`（发生错误时） | 进度及运行异常 |
| `provenance.json`、`seed-hashes.json` | checkpoint 哈希、代码版本和场景来源 |
| `parity-*.json` | 原生推理一致性检查 |

完整结果应满足两个场景各 1,000 回合、每个任务各 20 回合，并且无运行错误。
分别报告 clean 和 randomized 的成功率及成功次数；任务未成功与仿真／模型运行异常分开处理。
这里使用本地 `robotwin-local-v1` 协议和缓存场景，不能标为官方冻结协议成绩。
训练 loss、smoke 结果和未完成的评测均不能代替完整任务成功率。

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
