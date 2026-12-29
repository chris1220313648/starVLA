# conda环境使用和安装都在 /robot/robot-research-exp-0/user/cjy/miniforge3/envs

# pip安装用pip config set global.index-url https://pkgs.d.xiaomi.net/artifactory/api/pypi/pypi-virtual/simple
channel_alias: https://pkgs.d.xiaomi.net/artifactory/api/conda/conda-forge conda 用这个

# hunggingface 数据和模型下载用小米的镜像

export HF_HUB_ETAG_TIMEOUT=86400
export HF_HUB_DOWNLOAD_TIMEOUT=86400
export HF_ENDPOINT=http://ai-artifactory.xiaomi.srv/artifactory/api/huggingfaceml/huggingface-remote
export HF_TOKEN="<YOUR_HF_TOKEN>"
export HF_HUB_DISABLE_XET=1 // 新版本 huggingface cli 不加这个参数会报错

hf download xxx --repo-type=dataset

# CloudML 提交规则

- CloudML 任务的 `jobName` 必须按用途添加前缀：评测用 `eval-`，训练用 `train-`，数据处理、生成、预处理和缓存构建用 `data-`。例如 `eval-starvla-u0-libero-all-h2-8gpu`、`train-starvla-u0-libero-all-h2`、`data-starvla-u0-vision-cache`。新建、克隆和重提任务时均遵守此规则；其他类型使用能明确表达用途的前缀。

- 当前队列无法提交时，优先尝试同类资源的其他允许队列（例如 H20 可在 `global-robot-rfm-h20`、`robot-dev-h20` 等队列之间切换），并同步修改 `queueId` 与 `resourceName`。
- 换队列会改变集群和资源规格。必须向用户展示新队列、集群、资源规格、GPU 数量及训练参数，获得明确确认后再提交。
- robot-gm403-wm 优先用这个队列
- 提交任务的时候设置提交提醒，失败提醒，完成提醒
- CloudML 评测直接运行全量正式评测，不自动运行 smoke 测试，可以在本机进行单卡smoke。
- 作业查询可以屏蔽yx，xc，flora

# 存储规则
raw-data 盘放原始数据，处理后的数据 如 robot-ewm-raw-data robot-rfm-raw-data
exp实验盘，放模型权重，检查点，模型结果，代码  如 robot-ewm-exps robot-research-exp-0
cache盘 高速缓存，尽量不用 如 robot-ewm-cache robot-research-cache-0



# 推理权重格式都用bf16吧，训练完转换完推理格式后把最后一个检查点之前的fsdp权重删了

# 推理记得开启 NVIDIA_DRIVER_CAPABILITIES=compute,utility,graphics

