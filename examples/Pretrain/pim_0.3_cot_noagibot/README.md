# PIM 0.3 六源 CoT 预训练

以 GroundingPI-nano-base-stage3 初始化，训练 100,000 步。每步 4 节点 × 8 卡 × 每卡 65 条，共 2,080 条，合计 2.08 亿次采样。梯度累积为 1，使用 ZeRO-2 和 BF16 自动混合精度。学习率为 5e-5，预热 2,000 步，每 5,000 步保存一次。

## 数据和监督

清洗片段来自 `/robot/robot-ewm-raw-data/user/cjy/first/pretrained_update/process_final_pim0.3_lifuhao`。各数据源的动作、视频和标注路径见 [训练配置](groundingpipi05_eef20_full.yaml)。排除 Agibot 和 31 个主视角错配的 RoboCoin 子集。剩余 408 个 RoboCoin 子集中，`AI2_Alphabot_2_move_basket` 经清洗后没有有效帧。

| 数据源 | 有效训练帧 | 采样权重 |
|---|---:|---:|
| MolmoAct2 | 73,212,158 | 1 |
| RoboCoin | 87,986,685 | 1 |
| DROID | 14,748,515 | 1 |
| InternData-A1-sim | 366,991,882 | 0.1 |
| Galbot | 15,496,292 | 1 |
| RH20T | 32,367,909 | 1 |
| 合计 | 590,803,441 | |

全局批次按有效帧数乘采样权重分配。只含末端执行器位姿和夹爪数据的文件使用 `meta/episodes` 中的行区间，对照轨迹长度及文件行数校验。InternData 仍校验每行的 `episode_index` 和 `frame_index`。

训练目标为 `action_dit_loss + 0.1 * cot_loss`。四类标注按[格式说明](../../../docs/pim_cot_formats.md)合并。此版本显式允许读取历史占位的 `training_mask=false`。缺少离线标注时仍训练连续动作和可用的在线运动描述。

## 校验数据

从仓库根目录执行。已有正式缓存时只需运行 `--check`。首次构建缓存可在没有训练任务使用该版本时执行同一命令并去掉 `--check`。

```bash
version=pim_0.3_cot_noagibot
recipe=examples/Pretrain/$version
python_bin=/robot/robot-research-exp-0/user/cjy/miniforge3/envs/pim03-cot/bin/python
PYTHONPATH="$PWD" "$python_bin" -Bu "$recipe/compute_norm_stats.py" --check --world-size 32
```

## 单卡 smoke

在同一个 shell 内执行。单独生成 smoke 缓存和统计量。固定种子选取六个数据源各两条真实样本，检查四类监督是否齐全。训练结束后在 CPU 上回读最终权重，对照基础模型，核查六次优化器更新和损失。

```bash
(
  set -e
  export PYTHONPATH="$PWD" CUDA_VISIBLE_DEVICES=0
  "$python_bin" -Bu "$recipe/prepare_smoke.py"
  export PIM_NNODES=1 PIM_NODE_RANK=0 PIM_GPUS_PER_NODE=1 MASTER_PORT=29756
  export PIM_DATA_VERSION="${version}_smoke"
  export PIM_RUN_NAME="${version}_smoke_$(date +%Y%m%d_%H%M%S)"
  bash "$recipe/launch_multinode.sh" \
    --datasets.vla_data.global_batch_size 2 --datasets.vla_data.max_episodes_per_subset 1 \
    --datasets.vla_data.stats_key v00_eef20_smoke --datasets.vla_data.num_workers 0 \
    --trainer.max_train_steps 6 --trainer.num_warmup_steps 1 \
    --trainer.health_check_interval 1 --trainer.logging_frequency 1
  CUDA_VISIBLE_DEVICES="" "$python_bin" -B "$recipe/check_smoke.py" "playground/Checkpoints/$PIM_RUN_NAME"
)
```

## 正式作业

[CloudML 配置](cloudml.yaml)在每个节点启动一次 [launch_multinode.sh](launch_multinode.sh)。每个节点校验缓存后将低维数据放入 `/dev/shm`，启动前至少需要 68.2 GiB 可用共享内存，另需为预取留空间。四个节点全部就绪后才会启动训练进程。

正式输出位于 `playground/Checkpoints/pim_0.3_cot_noagibot/`。查看 `train_node0.log` 到 `train_node3.log` 核对启动进度，查看 `health.jsonl` 和 `metrics.jsonl` 核对参数更新、损失及显存。再次启动时应为所有节点设置同一个未使用的 `PIM_RUN_NAME`，脚本拒绝覆盖已有目录。

## 单机 8 卡 CoT 性能对照

[短测配置](cloudml_infra_8g.yaml)通过 [独立入口](benchmark_infra_8g.sh)在同一台 8 卡机器依次运行三组实验。每卡 65 条，全局 batch 为 520。沿用正式训练的六源数据缓存、ZeRO-2、BF16、学习率日程和梯度重算。每组重建模型、优化器和数据迭代器，预热 20 步后测量 100 步。仅保存指标与配置，正式训练目录保持独立。

| `framework.cot_infra_benchmark` | 文本和动作分别复用 mask | 文本 MLP 跳过 padding |
|---|---|---|
| A，默认值 | 否 | 否 |
| B | 是 | 否 |
| C | 是 | 单卡批次中 padding 至少占 10% 时启用 |

B 和 C 使用因果 FlashAttention 2，需要 `framework.reuse_pim_attention_mask=true`。C 还需要启用 `framework.infra.enabled` 和 `framework.infra.prefix_mlp_unpad`。文本注意力可读取答案，动作注意力只能访问图像、公开提示和动作分支自己的 token。通过 `tests/test_pim_cot_infra.py` 进行 CUDA 前后向与答案隔离测试。

默认输出目录为 `playground/Checkpoints/pim_0.3_cot_noagibot_infra_8g_v1`。三组目录各有 `train.log`、`gpu.csv` 和八份 `rank*.json`。脚本拒绝复用已有目录，重复实验需设置新的 `PIM_RUN_NAME`。所有组成功后自动生成 `summary.json`、`report.md` 与 `performance.png`。使用本地已登录的 CloudML 客户端补充 SM 活跃度时，在仓库根目录执行以下命令，将作业 ID 换成对应的短测 ID。

```bash
recipe=examples/Pretrain/pim_0.3_cot_noagibot
out=playground/Checkpoints/pim_0.3_cot_noagibot_infra_8g_v1
python_bin=/robot/robot-research-exp-0/user/cjy/miniforge3/envs/pim03-cot/bin/python
"$python_bin" -B "$recipe/report_infra_8g.py" "$out" --cloudml-job t-20261221155509-zcplr --workspace-id 10076
```

吞吐按 52,000 条样本除以计时窗口内最慢进程的总耗时计算。各步在本卡完成 CUDA 同步后计时，P50 和 P95 取每步最慢卡耗时的分位数。GPU 利用率来自 NVML，SM 活跃度使用 CloudML 的 30 秒采样，两项均只统计各组八卡共同的计时窗口。报告会检查各组相同 rank 的初始权重抽样摘要、帧和文本指纹、token 数、优化开关命中及每步梯度和损失。三组使用相同随机种子与逐步噪声，5,000 步存盘及正式训练的周期性检查不计入短测。B/A 表示 mask 复用收益，C/B 表示已复用 mask 后再启用 MLP 去 padding 的增量，C/A 表示合计收益。单机结果无法直接推算四节点训练性能。

## 可选的 32 卡 CoT 留出验证

[validation.sh](validation.sh) 使用单独的缓存和训练目录，默认均为 `pim_0.3_cot_noagibot_val01`。原有启动命令保持不变。首次使用时从仓库根目录运行以下命令，按原始 episode 和种子 42 留出约 1%，仅用训练部分重算归一化统计量。

```bash
recipe=examples/Pretrain/pim_0.3_cot_noagibot
bash "$recipe/validation.sh" prepare
bash "$recipe/validation.sh" check
```

缓存准备好后，在四个节点分别执行 `bash examples/Pretrain/pim_0.3_cot_noagibot/validation.sh train`。重复启动需为各节点设置相同且未使用的 `PIM_RUN_NAME`。修改划分参数时也需更换 `PIM_DATA_VERSION`，准备、校验和训练使用相同参数。

每 5000 个优化器步在固定的 `validation_samples.json` 上验证，按原有数据源权重最多取 4096 帧。补充清单 `validation_geometry_samples.json` 另选最多 128 帧精确点和 128 帧未来轨迹，排除重复和主清单中的帧。恢复训练会核对清单。汇总指标写入 `metrics.jsonl`。

- `val/flow_loss`、`val/action_mse` 按有效动作元素统计。`val/cot_loss` 是有效答案 token 的全局平均交叉熵。`val/total_loss` 使用模型实际的 `cot_loss_weight` 加权，本配置为 `flow_loss + 0.1 × cot_loss`。无答案 token 时只报告计数和动作指标。
- `trainer.eval_cot_generate` 默认关闭，本入口开启。所有样本仅凭图像、任务和公共提示词做贪心生成，上限 512 个新 token。主清单数值指标用 `val/`，补充清单用 `val_geom/`，补充样本不计入主清单损失。仅需损失时将 `--trainer.eval_cot_generate false --trainer.eval_cot_geometry_per_type 0` 追加到训练命令。
- 框按原图宽高和 `q/999` 还原，与连续像素真值按最大总 IoU 一一配对。报告 `bbox_iou`、每坐标 `bbox_mae_px` 和独立的 `bbox_name_accuracy`。三维坐标按 `4q/999 - 2` 米还原，按已匹配框、手臂和类型依次对应，计算 `point3d_l2_mm`。未来轨迹跳过观测点，仅等长配对计入 `traj_ade_mm` 和 `traj_fde_mm`，另报 `traj_length_match_rate`。
- 每臂取最后一个有效的原始动作，按轴比较位移和相对旋转，得到 `motion_position_mae_cm` 和 `motion_rotation_mae_deg`。省略轴按零解码，角度取最短环绕差，夹爪开度至少 0.5 表示打开，报告 `gripper_accuracy`。
- 每种类型的 `*_coverage` 为带该类标注的帧占比，`*_gt` 为标注总数，`*_match_rate` 为匹配数除以标注总数。另报解析失败、缺失、多余和截断。未标注类型不当作负例。无有效配对时省略相应误差。子任务只检查文本格式与覆盖情况。
- 每类按清单顺序固定保留最多 8 个样例，包含生成失败，同一帧合并保存到 `validation_examples/step_005000.jsonl`。对照 `raw_targets`、`decoded_labels` 和 `decoded_prediction` 可区分量化误差和预测误差。例如 YAM 的 episode 32145 中第 204 帧的标注 `<594><366><503>` 解码为约 `[0.37838, -0.53453, 0.01401]` 米。即使完全复现这些 token，与原始 3D 点仍相差约 1.19 毫米。
