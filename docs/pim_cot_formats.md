# PIM 多视角预训练的 CoT 与可选位姿监督

适用范围为 [pim_0.3](../examples/Pretrain/pim_0.3/groundingpipi05_eef20_full.yaml) 的 `GroundingPIPI05`、`v00_eef_lerobot`、`multi_view` 和连续状态专家。默认配置只训练连续动作。开启 CoT 后，任务指令仍作为输入，模型额外学习预测当前帧对应的文字和坐标。

| `framework.cot_profile` | 监督内容 | 数据来源 | 时间基准 |
|---|---|---|---|
| `general` | 当前子任务 | `cot/general` 的 `segments[].caption` | 片段覆盖当前帧 |
| `bbox` | 操作目标名称和二维框 | `cot/bbox` 的 `targets[].boxes` | 仅匹配当前帧 |
| `bbox_point` | 目标框与该臂的 3D 交互点或未来轨迹 | `cot/bbox_point` 的 `pairs` 和 `targets` | 当前帧的框与其配对的时间序列 |
| `language_action` | 每臂的净位移、净旋转和最终夹爪状态 | 当前原始状态与有效动作，在线计算 | 当前帧至动作块最后一个有效目标 |

`all` 表示组合以上四类。每个样本只拼接可用部分，顺序为子任务、目标框及其配对几何、运动描述。相同名称和坐标的框只输出一次。缺失部分不补 `None` 字符串，不当作负样本。整条答案缺失时，样本仍参与动作训练。

`all` 模式下，训练和推理共用以下默认提示。第一行取自样本的任务指令，第二行可通过 `framework.cot_prompt` 覆盖。默认提示使用自然语言，`<subtask>` 和 `<motion>` 只出现在监督答案中。

```text
Task: Pick up the cup;
Predict the current subtask, target boxes, 3D points or trajectories, and arm motion.
```

## 如何启用

在原有 YAML 中合并以下设置，或通过启动脚本传递同名参数。仅需在 `framework` 选择一次类型。数据加载器会将类型传给数据集。

```yaml
framework:
  cot_training_mode: pim_multiview_v1
  cot_profile: all
  cot_loss_weight: 0.1
datasets:
  vla_data:
    cot_allow_legacy_false_mask: true
    cot_roots: {}
```

只训练在线运动描述时，可在具备预训练环境的计算节点运行以下命令。沿用启动脚本的节点和批次设置，所有节点使用同一个未占用的实验名。

```bash
PIM_RUN_NAME=pim_0.3_language_action bash examples/Pretrain/pim_0.3/launch_multinode.sh \
  --framework.cot_training_mode pim_multiview_v1 \
  --framework.cot_profile language_action \
  --framework.cot_loss_weight 0.1
```

- `cot_allow_legacy_false_mask` 默认是 `false`，只读取布尔值 `training_mask=true` 的离线记录。对于已确认以 `false` 为历史占位符的标注，显式设为 `true` 后也读取这些记录。缺失或非布尔的标记均跳过。开关对所选离线源统一生效，不能代替数据清洗、排除名单或质量核验。
- `cot_roots: {}` 时，在每个 LeRobot 子集根目录下查找 `cot/`。标注和训练数据分开存放时，按 `sources[].name` 指定镜像根目录，例如 `cot_roots: {molmoact2: /data/annotations/YAM}`。镜像保留原有的子集相对目录，路径应指向包含 `cot/` 的目录或它的源级父目录。非空映射中未列出的源跳过离线标注。仅有 `cot/` 的目录不能替代包含 EEF20 字段的训练数据。
- `language_action` 不需要任何离线标注。切换 CoT 配置不会重算动作归一化统计。可以保留 `preprocess_pim_multiview: true`。该模式不与历史拼图或 `knowledge_insulation` 同时使用。

## 可选的 GroundingPI 位姿标签

[位姿编解码器](../starVLA/dataloader/pim_pose.py) 直接使用原词表的 `<0>` 到 `<999>`。只需编解码时可以独立调用以下接口，无需修改训练配置。

```python
from starVLA.dataloader.pim_pose import encode_pose_tokens, decode_pose_tokens

pose = [0.1546, -0.0111, 0.1904, 0.3624, -0.6082, 0.6078, -0.3596]
tokens = encode_pose_tokens(pose)
assert tokens == '<538><497><547><681><196><803><320>'
decoded = decode_pose_tokens(tokens)  # 反量化后的 XYZ WXYZ，四元数已归一化
```

每行一个字段，例如 `Camera:<538><497><547><681><196><803><320>`。数值占 7 个 token，字段名和分隔符另计。使用 `decode_cot(text)['poses']` 解析带字段名的生成答案。XYZ 沿用三维点的 [−2, 2] 米范围，WXYZ 归一化后每维使用 [−1, 1]。编码先将四元数第一个非零分量转为正数，再按 `round_half_up((v + limit) * 999 / (2 * limit))` 取整。独立编码接口对越界平移、非有限值和零四元数报错。

| `framework.cot_profile` | 位姿监督 | 原有四类 CoT |
|---|---|---|
| `camera_pose` | 仅 Camera | 关闭 |
| `all_camera_pose` | 仅 Camera | 保留 |
| `pose` | Camera 和各臂在相机系、基座系的当前位姿 | 关闭 |
| `all_pose` | 同上 | 保留 |

完整顺序是 `Camera`、`Left_in_Camera`、`Right_in_Camera`、`Left_in_Base`、`Right_in_Base`。Camera 表示主相机到 v0_0 机械臂参考系的变换。每条手臂的当前状态在归一化前从 EEF20 取出，按 `T_cam_eef = inv(T_base_cam) @ T_base_eef` 计算，最后才量化。单臂只输出存在的手臂。无效或缺失的相机外参会省略 Camera 和相机系 EEF，仍可输出基座系 EEF。位置超出量化范围的字段单独跳过。位姿只出现在答案中，和其他 CoT 共用交叉熵及 `cot_loss_weight`。动作推理无需生成位姿。

### 接入已有训练配置

1. 保留 `cot_training_mode: pim_multiview_v1`、`multi_view` 和原来的 CoT 权重。例如把 `framework.cot_profile` 从 `all` 改成 `all_camera_pose`。如数据配置也显式设置了 `cot_profile`，两处需一致。使用默认提示时会自动包含位姿请求。
2. 在 `datasets.vla_data.sources` 里，为有外参的源各加一行 `head_pose_dir: /robot/robot-ewm-raw-data/user/cjy/first/ready_v0_0`，保留原有 path、相机和视频设置。PIM 0.3 六源配置中可用于 `droid`、`interndata_a1_sim`、`galbot`。DROID 的 head 使用 `left`。Galbot 外参为估计值。
3. 首次加入外参时，使用新的 `PIM_DATA_VERSION` 按原流程重新准备 lowdim 缓存。每个匹配帧多存 7 个与原缓存同精度的浮点数。更换外参文件内容时也需重新准备缓存。之后可在同一份带外参的缓存上切换上述配置或原有 `all`。

准备时按 `manifest.csv` 的 `source_shard`、主视角键、行组和行数核对。匹配发生在帧重排、清洗之前。未覆盖的子集保留其他监督，单个源完全匹配不上或已匹配子集的分片缺失、行数及视角不一致时会报错。训练时无需再次读取外参 Parquet。开启生成验证后，`camera_l2_mm` 和 `camera_rotation_deg` 分别报告相对原始标签的位置和旋转误差，其他字段按同名小写前缀统计。

## 四类基础输出格式

二维框沿用 GroundingPI 原生格式，三维轨迹采用 VFlash 风格的紧凑布局。两者都用 `<0>` 至 `<999>` 表示坐标。四类输出共用现有 tokenizer，不扩充词表。下文的坐标数只统计数值，结构标记、物体名、分隔符和英文要按实际 tokenizer 计数。`<motion>` 等标记可能被拆成多个 token。

### 1. general · 当前子任务

```text
<subtask>Pick up the purple towel from the table with the right hand.</subtask>
```

读取满足 `lo <= t < hi` 的非空 `caption`。同一帧命中多个片段时按原顺序分行输出。物体名和子任务文字中的 `&`、`<`、`>` 使用 HTML 转义。整集指令 `lang` 仍放在公开提示中。

### 2. bbox · 当前帧的目标框

```text
<|object_ref_start|>cup<|object_ref_end|><|box_start|><200><300><800><900><|box_end|>
```

每条 `boxes` 记录的第一个元素是集内帧号，第五个元素是已经量化的四个坐标。依次取左、上、右、下，即 `x1, y1, x2, y2`。框以独立的主视角图像为基准，保持原标注值。多视角输入不需要做拼接画布的纵向缩放。缺框时不插值。

同名且未配对 3D 信息的多个框共用一组 `<|box_start|>` 和 `<|box_end|>`，每四个坐标组成一个框，框之间用英文逗号分隔。不同名称各自保留完整的名称段和框段，用英文逗号连接成一行。逗号两侧不加空格。下例包含两个杯子和一个瓶子。

```text
<|object_ref_start|>cup<|object_ref_end|><|box_start|><100><200><300><400>,<500><200><700><400><|box_end|>,<|object_ref_start|>bottle<|object_ref_end|><|box_start|><750><150><900><450><|box_end|>
```

### 3. bbox_point · 目标框与 3D 交互点或轨迹

每个 `pair` 通过 `target_index` 和 `box_index` 对应到目标框，并核对手臂、事件 `uid` 和实体 `entity`。只使用当前帧和该样本存在的手臂。带有 3D 交互点或轨迹的框单独保留名称和框段，紧跟对应的 3D 信息，即使同名也不与其他框合并。以下示例来自 YAM 的 `episode_032145`。

**交互点**使用 `mode=exact` 的当前帧 XYZ。第 204 帧的右臂示例如下，左臂使用 `L:`。每点 3 个坐标。

```text
<|object_ref_start|>purple towel<|object_ref_end|><|box_start|><788><350><933><571><|box_end|>R:<point_3d><594><366><503></point_3d>
```

**轨迹**使用 `mode=future` 的未来 XYZ。第 144 帧的原始 `frames` 为 `[144, 159, 174, 189, 204]`。去掉当前帧，按时间顺序输出后四个点，依次排列每点的 X、Y、Z。左臂以 `<robot_left>` 开始，右臂以 `<robot_right>` 开始，统一以 `</robot>` 结束。P 个未来点共 3P 个坐标。

```text
<|object_ref_start|>purple towel<|object_ref_end|><|box_start|><787><350><893><541><|box_end|><robot_right><591><377><532><586><363><510><594><365><511><594><366><503></robot>
```

- 3D 坐标读取 `xyz_m`，保持交付标注中的 EEF 坐标系，不假定为主相机坐标。三轴范围均为 [−2, 2] 米，量化公式为 `q = round_half_up((x + 2) × 999 / 4)`，每格约 4.004 毫米。越界值报错，避免静默截断。
- 轨迹的跨度由标注帧号决定，可长于 32 步动作块。跨越清洗片段末尾的整条轨迹跳过。只有 `exact` 标注才生成交互点，不把未来轨迹末点自动解释为真实交互点。

### 4. language_action · 在线运动描述

配置名为 `language_action`。每条答案至多包含一组 `<motion>...</motion>`。双臂共用这组标记，两臂描述之间用英文句号和一个空格分隔。

```text
<motion>Left arm: move forward 4 cm, move up 2 cm, open gripper. Right arm: move back 3 cm, close gripper</motion>
```

这段文字由 [在线生成器](../starVLA/dataloader/language_action.py) 根据 EEF20 原始数值生成。每臂 10 维，依次为 XYZ、旋转矩阵的前两列和夹爪位置。按左臂、右臂顺序，各自选择 `action_mask` 中该臂 10 维均有效的最后一步。缺失手臂和填充步不参与计算。单臂样本只输出实际存在的手臂。两臂均无有效动作时省略整段，不生成空标记。

| 顺序 | 正向短语 | 负向短语 | 量化 |
|---|---|---|---|
| X | move forward | move back | 1 cm |
| Z | move up | move down | 1 cm |
| Y | move left | move right | 1 cm |
| 绕 X | tilt left | tilt right | 10 degrees |
| 绕 Y | tilt back | tilt forward | 10 degrees |
| 绕 Z | rotate counterclockwise | rotate clockwise | 10 degrees |
| 最终夹爪 | open gripper | close gripper | 原值 ≥ 0.5 为打开 |

在各臂基座坐标系中计算 `p_end − p_now` 与 `R_end @ R_now.T`，随后将相对旋转转成外旋 xyz 欧拉角。位移和角度使用 `numpy.rint` 舍入，量化后为零的分量省略，夹爪状态始终保留。计算发生在 `state_rel_so3` 和归一化之前。采用下一状态作为位姿目标的数据源仍沿用原动作字段中的夹爪值。

**数据源假设**为位置单位米、基座正 X/Y/Z 对应前/左/上、夹爪高值为开。接入新来源时应核对轴向和夹爪量纲。净运动描述无法反映中途绕行或夹爪反复开合，这些信息可由轨迹与连续动作补充。

## 组合示例

下例对应 [格式测试](../tests/test_pim_cot.py) 中 `all` 模式的第 10 帧。子任务、带轨迹的杯子框和单臂运动描述各占一行。`bbox` 和 `bbox_point` 引用了相同的杯子框，因此合并后只出现一次。

```text
<subtask>Pick &lt;A&gt; &amp; B.</subtask>
<|object_ref_start|>cup<|object_ref_end|><|box_start|><200><300><800><900><|box_end|><robot_right><0><500><999><549><599><649></robot>
<motion>Right arm: move right 7 cm, close gripper</motion>
```

## 对齐、训练与验证

离线标注路径为 `<子集>/cot/<类型>/chunk-XXX/episode_XXXXXX.json`。按原始集号除以 `meta/info.json` 的 `chunks_size` 向下取整确定分块，缺省值为 1000。使用清洗前集内帧号 `t = frame_offset + local_frame` 查找标注，不能使用拼接视频的绝对帧号或固定步长推算。离线记录校验集号、帧率和有效范围，二维框还需匹配主视角相机及其视频起帧。

[数据集](../starVLA/dataloader/v00_eef_lerobot.py) 在样本中填入 `cot` 和 `cot_coordinate_frame`。各类型的提示和坐标系标识见 [pim_cot.py](../starVLA/dataloader/pim_cot.py)。[模型](../starVLA/model/framework/VLM4A/GroundingPIPI05.py) 的训练目标为

```text
total_loss = action_loss + cot_loss_weight × cot_loss
```

`cot_loss` 按有效答案 token 求交叉熵均值。动作专家只读取公开的图像和提示前缀，真实 CoT 答案不可见。推理直接生成连续动作。训练期间可查看 `cot_samples`、`cot_loss` 与 `action_dit_loss`。在 `all` 模式下，仅有在线运动描述的样本也计入 `cot_samples`，检查离线标注覆盖时应单独抽查各类型。

在仓库根目录运行下列 CPU 测试，可核对标注格式、屏蔽逻辑、归一化顺序、多视角打包和动作分支的答案隔离。

```bash
python -m pytest -q tests/test_language_action.py tests/test_pim_cot.py \
  tests/test_pim_validation_data.py tests/test_groundingpi.py
```
