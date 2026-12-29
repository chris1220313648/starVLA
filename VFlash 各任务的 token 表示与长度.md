# VFlash 各任务的 token 表示与长度

VFlash 开源实现把一个坐标轴的值量化成 \<0\> 到 \<1000\> 中的一个特殊 token。图像点由两个坐标 token 表示，3D 路径点由三个表示。每个点在图像或空间中的含义由任务、坐标系和数值范围决定。本文对应 NVlabs/Eagle 提交 06edcff。

# 各任务的输出布局

P 表示每条轨迹的路径点数，双臂任务按每只手臂分别计数。F 表示未来帧数。表中长度含各段首尾标记，物体名称、子任务文字及工具调用另外分词。

下表示例用一至两个路径点展示完整的起止标记。连续的数字属于哪个轴，由它在段中的位置决定。

|任务|输出 token 序列示例|该段的 token 数|
|---|---|---|
|图像点|\<point\>\<218\>\<365\>\</point\><br>依次是 u, v（像素位置归一化后的横、纵坐标）。|4|
|目标框|\<box\>\<102\>\<340\>\<218\>\<505\>\</box\><br>依次是 x1, y1, x2, y2（左、上、右、下）。|6|
|单臂 2D|\<robot\_single\_2d\>\<612\>\<540\>\<560\>\<548\>\</robot\><br>依次是 u1, v1, u2, v2（两个时刻的图像位置）。|2P \+ 2|
|单臂 3D|\<robot\_single\>\<521\>\<489\>\<61\>\<520\>\<488\>\<64\>\</robot\><br>依次是 x1, y1, z1, x2, y2, z2（两个时刻的相机坐标）。|3P \+ 2|
|单臂 2D \+ 3D|\<robot\_single\_2d\>\<612\>\<540\>\<560\>\<548\>\</robot\>\<robot\_single\>\<521\>\<489\>\<61\>\<520\>\<488\>\<64\>\</robot\><br>依次是 u1, v1, u2, v2，然后是 x1, y1, z1, x2, y2, z2。|5P \+ 4|
|双臂 2D|\<robot\_left\_2d\>\<612\>\<540\>\</robot\>\<robot\_right\_2d\>\<380\>\<505\>\</robot\><br>依次是 左 u, v，然后是右 u, v。|4P \+ 4|
|双臂 3D|\<robot\_left\>\<521\>\<489\>\<61\>\</robot\>\<robot\_right\>\<475\>\<490\>\<65\>\</robot\><br>依次是 左 x, y, z，然后是右 x, y, z。|6P \+ 4|
|双臂 2D \+ 3D|\<robot\_left\_2d\>\<612\>\<540\>\</robot\>\<robot\_left\>\<521\>\<489\>\<61\>\</robot\>\<robot\_right\_2d\>\<380\>\<505\>\</robot\>\<robot\_right\>\<475\>\<490\>\<65\>\</robot\><br>依次是 左 \(u, v\)、左 \(x, y, z\)、右 \(u, v\)、右 \(x, y, z\)。|10P \+ 8|
|驾驶轨迹（含航向）|\<drive\>\<62\>\<500\>\<500\>\<86\>\<500\>\<500\>\</drive\><br>依次是 x1, y1, h1, x2, y2, h2。h 是航向角。|3P \+ 2|
|驾驶轨迹（仅俯视 XY）|\<drive\>\<62\>\<500\>\<86\>\<501\>\</drive\><br>依次是 x1, y1, x2, y2（自车坐标系）。|2P \+ 2|
|驾驶轨迹（图像投影 \+ 俯视 XY）|\<drive\_2d\>\<610\>\<520\>\<600\>\<514\>\</drive\>\<drive\>\<62\>\<500\>\<86\>\<501\>\</drive\><br>依次是 u1, v1, u2, v2，然后是 x1, y1, x2, y2。|4P \+ 4|
|稠密 3D 运动|\<dense\>\<500\>\<500\>\<500\>\<503\>\<498\>\<502\>\</dense\><br>依次是 x1, y1, z1, x2, y2, z2（同一查询点在两个未来帧的位置）。|每点 3F \+ 2|
|稠密运动（2D \+ 3D）|\<dense\_2d\>\<218\>\<365\>\<220\>\<366\>\</dense\_2d\>\<dense\>\<500\>\<500\>\<500\>\<503\>\<498\>\<502\>\</dense\><br>依次是 同一查询点先排两帧的 u, v，再排两帧的 x, y, z。|每点 5F \+ 4|
|子任务文字|\<action\>Pull the drawer open\.\</action\><br>句子按语言 tokenizer 分词。|随文字长度变化|

实现依据见 [任务与组合布局定义](https://github.com/NVlabs/Eagle/blob/06edcff802dbdd167d196c7a1c5b44929e07d951/Embodied/eaglevl/model/vflash/physical_atoms.py#L105-L196)、[单 token 校验](https://github.com/NVlabs/Eagle/blob/06edcff802dbdd167d196c7a1c5b44929e07d951/Embodied/eaglevl/model/vflash/physical_atoms.py#L251-L292) 和 [数据格式说明](https://github.com/NVlabs/Eagle/blob/06edcff802dbdd167d196c7a1c5b44929e07d951/Embodied/document/vflash/DATA_PREPARATION.md#physical-primitives)。

# 从标注读出 token

**2D 定位。** 下例是某个杯子的一个框。cup 按普通文本分词。框内 4 个坐标各占一个 token，加上框的两端共 6 个。同一类别可以并列多个框。类别缺失时，标注写作 \<objects\>None\</objects\>。

```plaintext
<ref>cup</ref><objects><box><102><340><218><505></box></objects>
```

**单臂 3D。** 下面是一条含 10 个未来点的完整示例。第一个点的三个 token 是 \<521\>\<489\>\<61\>。在当前主相机坐标系里，X 向右、Y 向下、Z 向前。X、Y 的范围为 −5 至 5 米，Z 为 0 至 10 米，每格 1 厘米。这个点对应 \(0\.21, −0\.11, 0\.61\) 米。

```plaintext
<action>Pull the drawer open.</action>
<tool_call>{"name":"atomic_decoding","arguments":{"block_size":32}}</tool_call>
<robot_single><521><489><61><520><488><64><518><487><67><517><485><70><516><483><73><515><480><76><513><478><78><512><475><80><510><473><83><509><470><85></robot>
```

示例按三个部分换行展示。block\_size 的 32 来自起始标记 1 个、坐标 10 × 3 个和结束标记 1 个。前面的子任务文字及 JSON 在该计数之外。[仓库中的完整训练样例](https://github.com/NVlabs/Eagle/blob/06edcff802dbdd167d196c7a1c5b44929e07d951/Embodied/document/vflash/DATA_PREPARATION.md#data-format)

# 

# pim 在当前 RoboTwin 训练中的表示

2026 年 12 月 6 日启动的 StarVLA 单帧训练使用 GroundingPI 的目标框标注。物体名按普通文本分词，坐标先量化到 0–999。词表给 \<0\> 到 \<999\> 共 1000 个值各分配一个独立 token。前文的 VFlash 使用 0–1000，共 1001 个值。

## 一个瓶子的框如何分词

```plaintext
<|object_ref_start|>bottle<|object_ref_end|><|box_start|><371><424><825><611><|box_end|>
```

本地 tokenizer 把 bottle 切成 b 和 ottle。上面这一条标注共 **10 个 token**，包括物体名 2 个、名称与框的边界标记 4 个、坐标 4 个。四个坐标按左、上、右、下排列。

```plaintext
token    <371>    <424>    <825>    <611>
词表 ID  152040   152093   152494   152280
```

当前样本把头部和两个腕部相机的图像拼成 320 × 384 的画布。目标取自头部视图，归一化坐标以整张画布为基准。头部视图占上方三分之二，测试样例里的原始框 \(371, 636, 825, 917\) 映射成 \(371, 424, 825, 611\)。 [测试样例](https://github.com/chris1220313648/starVLA/blob/c2b3879722ffca0d4390d60b7a89d45c02fae7e8/tests/test_robotwin_eef_lerobot.py#L24-L31) · [坐标变换](https://github.com/chris1220313648/starVLA/blob/c2b3879722ffca0d4390d60b7a89d45c02fae7e8/examples/simBenchmarks/Robotwin/train_files/robotwin_eef_lerobot_dataset.py#L57-L80)

## 原生点、目标框与项目扩展

|任务|输出 token 序列示例|仅坐标的 token 数|
|---|---|---|
|原生 2D 点|\<\|object\_ref\_start\|\>bottle center\<\|object\_ref\_end\|\>\<\|box\_start\|\>\<371\>\<424\>\<\|box\_end\|\><br>依次是 x, y（图像点）。|2|
|当前 RoboTwin 目标框|\<\|object\_ref\_start\|\>bottle\<\|object\_ref\_end\|\>\<\|box\_start\|\>\<371\>\<424\>\<825\>\<611\>\<\|box\_end\|\><br>依次是 x1, y1, x2, y2（整张拼接图的左、上、右、下）。|4|
|原生协议中的无匹配目标|\<\|object\_ref\_start\|\>bottle\<\|object\_ref\_end\|\>\<\|box\_start\|\>None\<\|box\_end\|\><br>None 是无匹配目标的文本标记。|0|
|扩展版左臂交互点|L:\<\|object\_ref\_start\|\>interaction point\<\|object\_ref\_end\|\>\<\|box\_start\|\>\<507\>\<418\>\<388\>\<\|box\_end\|\><br>依次是 x, y, z（世界坐标系内的夹爪 TCP 位置）。|3|
|扩展版左臂轨迹|L:\<\|object\_ref\_start\|\>trajectory\<\|object\_ref\_end\|\>\<\|box\_start\|\>\<349\>\<403\>\<471\>,\<507\>\<418\>\<388\>\<\|box\_end\|\><br>依次是 x1, y1, z1，然后是 x2, y2, z2。逗号分隔两个时刻。|每点 3，本例 6|

**原生 2D 点和框。** 两者共用 \<\|box\_start\|\> 和 \<\|box\_end\|\>。点包含 \(x, y\) 两个坐标 token，框包含 \(x1, y1, x2, y2\) 四个。同一物体有多个位置时，坐标组之间用逗号分隔。原生协议用文本 None 表示没有匹配目标。 [GroundingPI 原生标注语法](https://github.com/chris1220313648/GroundingPI/blob/7e014b84a59b927554d283443f1346347614112f/grounding_pi/protocol.py#L7-L42)



**可选的 groundingpi\_extended 配置。** 该项目扩展按段记录场景物体框、左右臂操作目标、3D 交互点和未来轨迹。L/R 表示机器人左右臂。每个 3D 点是夹爪 TCP 的世界坐标，X、Y 范围为 −1 至 1 米，Z 为 0 至 2 米，每轴仍用一个 0–999 的 token。轨迹按时间排列，每个点占三个坐标 token，点之间用逗号分隔。

```plaintext
L:<|object_ref_start|>trajectory<|object_ref_end|><|box_start|><349><403><471>,<507><418><388><|box_end|>
```

这个两点示例含 6 个坐标 token。VFlash 的机器人 3D 示例用主相机坐标系，所以跨模型解释相同的数字时，需要同时看坐标系和量化范围。 [RoboTwin 扩展定义](https://github.com/chris1220313648/starVLA/blob/c2b3879722ffca0d4390d60b7a89d45c02fae7e8/examples/simBenchmarks/Robotwin/train_files/robotwin_eef_lerobot_dataset.py#L42-L53) · [轨迹样例](https://github.com/chris1220313648/starVLA/blob/c2b3879722ffca0d4390d60b7a89d45c02fae7e8/tests/test_robotwin_eef_lerobot.py#L24-L31) · [VFlash 坐标定义](https://github.com/NVlabs/Eagle/blob/06edcff802dbdd167d196c7a1c5b44929e07d951/Embodied/document/vflash/DATA_PREPARATION.md#physical-primitives)

# GroundingPI 官方任务与下游输出

GroundingPI 官方论文表 7 定义了 8 种图像任务提示。模型生成的语义标签可以是物体名、指代表达、点击指令或识别出的文字，几何部分共用 0–999 的坐标 token 词表。点用两个数，框用四个数。

## 8 种单图任务的 token 示例

下表的标签和数值用于演示编码。图像坐标中，x 对应图像横向位置，y 对应纵向位置，含义与前文的 u、v 相同。框坐标按左、上、右、下排列。

|任务与指令示例|输出 token 序列示例|如何读坐标|
|---|---|---|
|**目标检测 / 密集检测**<br>找出图中所有杯子。|\<\|object\_ref\_start\|\>cup\<\|object\_ref\_end\|\>\<\|box\_start\|\>\<102\>\<340\>\<218\>\<505\>,\<640\>\<322\>\<731\>\<480\>\<\|box\_end\|\>|两个杯子各用一组 x1, y1, x2, y2。逗号分隔实例。|
|**指代表达定位**<br>找出红杯左侧的积木。|\<\|object\_ref\_start\|\>the block left of the red cup\<\|object\_ref\_end\|\>\<\|box\_start\|\>\<215\>\<410\>\<308\>\<522\>\<\|box\_end\|\>|描述对应的框，依次是 x1, y1, x2, y2。|
|**物体指点**<br>各用一个点指出图中的杯子。|\<\|object\_ref\_start\|\>cup\<\|object\_ref\_end\|\>\<\|box\_start\|\>\<160\>\<423\>,\<685\>\<401\>\<\|box\_end\|\>|两组 \(x, y\)，每组对应一个杯子。|
|**指代表达指点**<br>用一个点指出红杯左侧的积木。|\<\|object\_ref\_start\|\>the block left of the red cup\<\|object\_ref\_end\|\>\<\|box\_start\|\>\<260\>\<465\>\<\|box\_end\|\>|目标点的 x, y。|
|**GUI 定位**<br>在截图中指出打开设置菜单的点击位置。|\<\|object\_ref\_start\|\>open the settings menu\<\|object\_ref\_end\|\>\<\|box\_start\|\>\<914\>\<72\>\<\|box\_end\|\>|屏幕点击点的 x, y。|
|**OCR**<br>读出标牌上的文字并定位。|\<\|object\_ref\_start\|\>EXIT\<\|object\_ref\_end\|\>\<\|box\_start\|\>\<102\>\<340\>\<218\>\<505\>\<\|box\_end\|\>|EXIT 是识别出的文字，随后四个数是文字框的 x1, y1, x2, y2。|
|**文档版面分析**<br>定位文档中的标题。|\<\|object\_ref\_start\|\>title\<\|object\_ref\_end\|\>\<\|box\_start\|\>\<120\>\<65\>\<873\>\<142\>\<\|box\_end\|\>|title 是版面类别，随后四个数是标题区域的 x1, y1, x2, y2。|
|**视觉提示定位**<br>给一个参考框，找出图中的同类实例。|\<\|object\_ref\_start\|\>object\<\|object\_ref\_end\|\>\<\|box\_start\|\>\<102\>\<340\>\<218\>\<505\>,\<640\>\<322\>\<731\>\<480\>\<\|box\_end\|\>|输入用框示范目标。输出中每组 x1, y1, x2, y2 表示一个匹配框。|



