# remote101 四卡 Qwen3.8-27B 文本 SFT

本次部署使用 `/mnt/shared/yaokl/miles` 下的代码和 `/mnt/shared/yaokl/qwen38-sft` 下的运行产物。模型和数据均从用户指定的共享盘路径读取。实际训练参数见同目录的 `train.py`。

## 运行环境

远端账号可以用 `bwrap` 创建自己的用户、PID 和网络命名空间。通过它运行仓库的官方镜像，并只挂载物理 GPU 4、5、6、7 的设备文件。容器内的四张卡会重新编号为 0、1、2、3，可通过 UUID 与宿主机对应。每次启动有独立的 Ray 集群。

下列命令在 remote101 上执行，用于从头准备本次镜像。当前部署用 `skopeo` 拉取并校验镜像层，用 `umoci` 展开，两个工具均来自 Ubuntu 的软件包，解包在用户目录内。若服务器无法直接访问 Docker Hub，本次使用 Mac 的本地代理并经 SSH 转发。在 Mac 上建立 `ssh -NT -R 127.0.0.1:17897:127.0.0.1:7897 remote101` 后，在运行 `skopeo` 的终端设置 `HTTPS_PROXY=http://127.0.0.1:17897`。下载完成后即可关闭隧道。

```bash
mkdir -p /data/yaokl/miles-env/packages
cd /data/yaokl/miles-env/packages
apt download skopeo umoci
for pkg in *.deb; do dpkg-deb -x "$pkg" .; done
cd ..
image=docker.io/radixark/miles@sha256:b97d35a621651dfbc4d9ebc40e2037f39ba9b35d6c8849360d66a1b8eff982bd
packages/usr/bin/skopeo copy --insecure-policy --retry-times 3 "docker://$image" oci:miles-oci:dev
packages/usr/bin/umoci unpack --rootless --image miles-oci:dev miles-bundle
```

amd64 镜像中的 `miles.image-inputs` 与本地 `docker/image_inputs.py --variant cu13-x86 --rev HEAD` 的结果一致。基础代码来自本地提交 `daa739af0f`。在 Mac 的 Miles 根目录运行以下命令可以同步仓库、子模块、训练入口和本次 SFT 修改。命令保留远程目录中已有的其他文件。

```bash
git ls-files -z -- ':!3rdparty/miles-ext-kernels' | rsync -rltc --from0 --files-from=- . remote101:/mnt/shared/yaokl/miles/
git -C 3rdparty/miles-ext-kernels ls-files -z | rsync -rltc --from0 --files-from=- 3rdparty/miles-ext-kernels/ remote101:/mnt/shared/yaokl/miles/3rdparty/miles-ext-kernels/
rsync -rltR experiments/qwen38_sft remote101:/mnt/shared/yaokl/miles/
```

## 数据和监督目标

这一配方按行建立字节偏移索引。每个 epoch 打乱行号，按 batch 读取完整对话，使用 Miles 的样本编号和 checkpoint 游标。索引只为每行保存一个偏移量，训练进程按需读取 69 GB JSONL 中的样本。

`--loss-mask-type chat_template` 把整段对话和 `metadata.tools` 交给模型目录中的 tokenizer。样本的 `metadata.chat_template_kwargs` 覆盖同名的启动默认值。模板的每个 assistant generation 区间对应一条助手消息，`step_loss_mask=0` 会把该区间清零。旧的 loss mask 模式继续使用各自的实现。

在 Mac 上运行下列命令可用服务器上的训练镜像复测这条路径。本次 3 个测试通过，模型目录中的实际 tokenizer 也已用合成对话验证过不同推理参数与逐轮监督掩码。

```bash
ssh remote101 'cd /mnt/shared/yaokl/miles && python3 experiments/qwen38_sft/container.py python3 -m pytest -q tests/fast/rollout/test_sft_rollout.py'
```

## 后台启动和恢复

训练采用 BF16 全参数 SFT，四卡张量并行，每步 4 条对话，学习率固定为 `1e-5`。AdamW 使用 FP32 主权重和 BF16 一、二阶矩。Megatron 将优化器状态保存在主存，每次在 GPU 上分块更新，块大小为 256 MiB。启动器用 `numactl --interleave=all` 将主存分配分散到两个 NUMA 节点。每 100 步保存一次 checkpoint。

在 Mac 上选择对应命令。先核对 GPU 分配。新实验使用一个尚未用过的名字，从 HF 权重开始，将 checkpoint 写入 `/mnt/shared/yaokl/qwen38-sft/experiments/<名字>/checkpoints`。可在名字后传入另一份已准备好的共享盘 JSONL 的绝对路径；续训会沿用该数据。需要恢复时用 `resume` 指定原实验名，启动器会检查 checkpoint 并启用 Megatron 的严格加载。所有实验共用四卡训练锁。

```bash
ssh remote101 'cd /mnt/shared/yaokl/miles && python3 experiments/qwen38_sft/container.py nvidia-smi --query-gpu=index,name,uuid --format=csv'
```

例如，使用默认数据新建名为 `baseline-v2` 的实验。

```bash
ssh remote101 'bash /mnt/shared/yaokl/miles/experiments/qwen38_sft/start.sh new baseline-v2'
```

该实验已有训练 checkpoint 时，使用以下命令续训。

```bash
ssh remote101 'bash /mnt/shared/yaokl/miles/experiments/qwen38_sft/start.sh resume baseline-v2'
```

启动器返回本次启动编号和 PID。每次启动都向 `logs/<编号>/train.log` 写日志，`logs/<编号>/experiment` 记录所属实验，`exitcode` 记录结束状态，`tensorboard/<编号>/` 保存事件。无参数的 `start.sh` 保留给早期无名实验，会按原逻辑使用共享根目录下的 `checkpoints`。

## 本地观察

在 Mac 的 Miles 根目录运行。同步程序每 60 秒通过 SSH 增量拉取训练日志和 TensorBoard 事件，读取指定启动编号的结束状态后完成最后一次同步并退出。TensorBoard 只监听本机。

```bash
dest=../miles-runs/qwen38-sft
attempt=替换为启动编号
mkdir -p "$dest/setup"
nohup bash experiments/qwen38_sft/sync.sh "$attempt" "$dest" > "$dest/setup/sync-$attempt.log" 2>&1 < /dev/null &
curl -fsS http://127.0.0.1:6006/data/logdir
```

若 6006 已指向上述同步目录，直接使用已有服务。需要重新启动本地 TensorBoard 时，复用现有的 `.tb-env`，仅在工具缺失时安装。

```bash
if [ ! -x "$dest/.tb-env/bin/tensorboard" ]; then
    python3 -m venv "$dest/.tb-env"
    "$dest/.tb-env/bin/python" -m pip install tensorboard==2.22.0
fi
nohup "$dest/.tb-env/bin/tensorboard" --logdir "$dest/tensorboard" --host 127.0.0.1 --port 6006 --load_fast=false > "$dest/setup/tensorboard-local.log" 2>&1 < /dev/null &
```

本地查看地址为 [TensorBoard](http://127.0.0.1:6006/)。本次 rollout batch 与 global batch 相同，每个 rollout 对应一个优化器 step。用 `perf/actor_train_time` 看训练段时间，用 `perf/step_time` 看包含训练前等待的时间。也可在 TensorBoard 中比较连续 `train/loss` 事件的 wall time 计算实际更新间隔。首步可能包含编译和预热，统计稳定速度时单独列出，同时记录每步 token 数及 checkpoint 写入。

## 2026 年 12 月 11 日运行记录

首次启动 `20261211-123226` 使用 CPU Adam。首批 48,137 个 token 的整步耗时 429.12 秒，随后整机内存占用达 501.71/503.48 GiB，Ray 结束了一个训练进程。该次启动在保存 checkpoint 前退出。

第二次启动 `20261211-130342` 从同一份 HF 权重开始，沿用同一打乱顺序。分块 Adam 在 GPU 上更新，主存按 NUMA 节点交错分配。启动 PID 为 `817543`，本地同步目录为 `../miles-runs/qwen38-sft`。首次参数更新完成后观测到整机约 298 GiB 可用内存。

下表来自同步到本机的 TensorBoard 事件。每步 4 条对话，token 数包含输入和输出，由 `perf/actor_train_tok_per_s` 乘以 `perf/actor_train_time` 得到。排除首步后，接下来 5 步的整步耗时中位数为 43.54 秒，范围为 35.79–105.29 秒。相邻 loss 事件的实际时间间隔与整步计时一致，误差小于 0.02 秒。此处各步均在首次计划保存 checkpoint 之前。

| TensorBoard step | 总 token 数 | 整步耗时（秒） | 训练段（秒） | 训练 loss |
|---:|---:|---:|---:|---:|
| 0 | 48,137 | 61.95 | 59.45 | 0.3936 |
| 1 | 33,551 | 56.88 | 55.69 | 0.6690 |
| 2 | 41,184 | 43.54 | 42.34 | 0.4339 |
| 3 | 61,269 | 105.29 | 104.01 | 0.7248 |
| 4 | 24,783 | 35.79 | 34.59 | 0.6144 |
| 5 | 25,980 | 35.88 | 34.73 | 0.4070 |

该任务共完成 28 次更新（step 0–27）。下一批的 `rollout/response_len/max` 为 137,810，随后出现 CUDA OOM，于北京时间 13:46 退出，未到首次 checkpoint。相同数据、打乱顺序和配置会再次遇到这一批。配方的 `--seq-length 262144` 是配置上限，四卡完整跑过的最大长度需要另行验证。复用这份数据做完整训练时，先验证长样本的显存方案，并记录是否改变样本或监督 token。
