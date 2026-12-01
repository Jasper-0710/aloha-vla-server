# DreamZero 推理服务（与 ACT 分离）

此入口在 **aloha_vla_server 项目内**启动 DreamZero，机器人沿用 `aloha_vla_client`，直接请求服务器 IP。无需 SSH 隧道，不需要在机器人、笔记本上装模型。

## 1. 隔离原则

| 项目 | ACT（保持原样） | DreamZero（新增） |
| --- | --- | --- |
| 启动入口 | `./serve.sh` | `./serve_dreamzero.sh` |
| Python | 原 Flash/ACT 环境 | 原 DreamZero 环境，推荐 `--python` 显式指定 |
| 默认 HTTP 端口 | 8000 | **8001** |
| 加载代码 | `act_checkpoint.py` | `dreamzero_checkpoint.py` |
| 权重格式 | ACT `.ckpt` | DreamZero `checkpoint-N/`，拒绝 ACT `.ckpt` |
| 输出 | 按 ACT 权重声明 | 原生 **[24,14]，50Hz**，不补齐成50帧 |
| 模型 ID | 原 ACT 逻辑 | `dreamzero-<run>-stepN-<精度>-<指纹>` |

共享的是 `aloha.vla.v1` 网络契约，不是模型实例、预处理、统计或权重。DreamZero 不导入 ACT/Flash 模型代码，不改写 checkpoint，也不在磁盘生成量化版本。可选 INT8 只在当前进程内处理权重。多个服务同时运行时还需分别安排空闲 GPU，不能只靠端口隔离显存占用。

## 2. 本机同步到服务器（不上传模型/数据）

在本机执行。服务器沿用已有 `/data1/wp_ws/dreamzero-git` 模型仓库。服务项目另放目录，不要塞进 ACT/DreamZero 权重目录：

```bash
rsync -av --exclude='.git/' --exclude='__pycache__/' --exclude='*.pyc' \
  /home/ubuntu/Desktop/code/VLA/aloha_vla_server/ \
  omnisky@192.168.2.40:/data1/wp_ws/aloha_vla_server/
```

适配器会导入 DreamZero 仓库原有的 `serve_pillow.py` / `pillow_eval_policy.py`，以复用已验收的 LoRA 恢复、训练统计、官方 transforms 和绝对动作 `unapply()`。同时同步这两个文件的本次兼容改动（GPU参数/可选组件路径）；没有更改模型算法：

```bash
cd '/home/ubuntu/Desktop/file/感知决策部门/work_RESEARCH/code/dreamzero'
rsync -av ws/src/inference/serve_pillow.py \
  omnisky@192.168.2.40:/data1/wp_ws/dreamzero-git/ws/src/inference/
rsync -av ws/src/evaluation/pillow_eval_policy.py \
  omnisky@192.168.2.40:/data1/wp_ws/dreamzero-git/ws/src/evaluation/
```

服务器仍需保留：完整 DreamZero 仓库及原推理环境、AgiBot 基座、Wan 的 T5/CLIP/VAE、tokenizer、完整 checkpoint 目录、**该节点原训练集的 `meta/`**。只读推理不需要训练视频。

## 3. 服务器预检与启动

以下示例使用之前做过 benchmark 的节点，不表示它已经被选为最佳 checkpoint。换节点时同时指定正确的原训练统计。

### CPU 预检

```bash
cd /data1/wp_ws/aloha_vla_server
./serve_dreamzero.sh \
  --python /data1/wp_ws/envs/dreamzero/bin/python \
  --dreamzero-root /data1/wp_ws/dreamzero-git \
  --checkpoint checkpoints/flip_150_lora_4000_swanlab_01/checkpoint-4000 \
  --train-data data/flip_150_dz_train \
  --check-only
```

只读文件头/统计，不加载模型、不启动 GPU/端口。所有相对权重和数据路径均相对于 **`--dreamzero-root`**，不是服务项目目录。

### 内网直连

```bash
./serve_dreamzero.sh \
  --python /data1/wp_ws/envs/dreamzero/bin/python \
  --dreamzero-root /data1/wp_ws/dreamzero-git \
  --checkpoint checkpoints/flip_150_lora_4000_swanlab_01/checkpoint-4000 \
  --train-data data/flip_150_dz_train \
  --gpu 1 \
  --host 0.0.0.0 \
  --port 8001 \
  --weight-mode bf16
```

不需要 export，不用 torchrun。`--gpu 1` 是物理 GPU 1，内部映射到 `cuda:0`。默认单卡推理，不会自动拼六张卡。若曾设置 `LOAD_TRT_ENGINE`，原 DreamZero 加载器会拒绝复用其他权重的引擎；请在干净终端启动。选择的 GPU 也必须有足够空闲显存。

等出现 `ALOHA VLA READY dreamzero ...` 后再请求。默认 host 是安全的回环地址；显式 `--host 0.0.0.0` 才开放直连，也可绑定服务器特定内网 IP。**HTTP 无认证/TLS，仅用于可信、有访问控制的内网，不要开放公网。** 路由或防火墙不通需由现场网络配置解决；本脚本不会修改防火墙。

主要参数：

- `--checkpoint`、`--train-data`：必填，严格校验同一训练任务/统计；不会悄悄使用 ACT 或别的训练集。
- `--dreamzero-root`：必填，提供 DreamZero 源码/权重仓库。
- `--python`：shell 入口参数；不传则选择当前 `python`，没有则 `python3`。推荐显式使用 DreamZero 解释器，避免误入 ACT 环境。
- `--gpu 1..6`、`--host`、`--port`：分配的单卡和监听地址；DreamZero 默认8001。
- `--weight-mode bf16|int8-weight-only`：默认 BF16。当前 INT8 路径只省权重显存，实测并未加速，也不保证能放进4090。
- `--seed 1140`：每次独立窗口固定种子。
- `--base /path/DreamZero-AgiBot`、`--wan /path/Wan2.1-I2V-14B-480P`、`--tokenizer /path/umt5-xxl`：迁移时用CLI覆盖组件位置，不必设置环境变量。
- `--check-only`、`--help`。

### nohup（可选）

```bash
mkdir -p logs
nohup ./serve_dreamzero.sh \
  --python /data1/wp_ws/envs/dreamzero/bin/python \
  --dreamzero-root /data1/wp_ws/dreamzero-git \
  --checkpoint checkpoints/flip_150_lora_4000_swanlab_01/checkpoint-4000 \
  --train-data data/flip_150_dz_train \
  --gpu 1 --host 0.0.0.0 --port 8001 --weight-mode bf16 \
  > logs/dreamzero_4000_8001.log 2>&1 < /dev/null &
echo "DreamZero PID: $!"
tail -f logs/dreamzero_4000_8001.log
```

不同节点使用不同日志名。换节点先停止对应服务进程，再改参数重启，并重新启动客户端握手。

## 4. 机器人直接请求

机器人使用已有 `aloha_vla_client`，不需要完整 DreamZero 环境。假设客户端已放在 `/home/robot/Desktop/code/aloha_vla_client`。

### 只查模型身份（不需要 ROS）

```bash
cd /home/robot/Desktop/code/aloha_vla_client
./run.sh --backend http --endpoint http://192.168.2.40:8001 \
  --timeout 30 --probe
```

核对模型 ID 前缀 `dreamzero-`、`step=4000`、`action_shape=[24,14]`、`fps=50`。

也可在任意可达的机器检查：

```bash
curl --max-time 10 -fsS http://192.168.2.40:8001/v1/info
```

### 先用录制数据验证（不需要 ROS）

把路径改成机器人上实际存在的**原始 ALOHA 录制 Parquet**；它需包含同一行的状态和三张内嵌图像，不能误用只保存视频引用的 DreamZero 转换产物。

```bash
./run.sh --backend http --endpoint http://192.168.2.40:8001 \
  --timeout 30 \
  --episode /home/robot/Desktop/record_data/flip_the_pillow/data/chunk-000/episode_000091.parquet \
  --row 216 \
  --prompt 'Flip the pillow over so the side with the red tape faces up.'
```

### 实时三相机/双臂状态，只请求一次（只读）

保持录制时的相机和从臂反馈驱动运行，沿用机器人 ROS Noetic 采集配置。`aloha_vla_client` 的实时采集还依赖机器人原有 `/home/robot/aloha_pillow_inference` 观测模块；路径不同用 `--legacy-root /实际路径`。不需要启动遥操作/回放来发动作。

```bash
./run.sh --backend http --endpoint http://192.168.2.40:8001 \
  --timeout 30 \
  --prompt 'Flip the pillow over so the side with the red tape faces up.' \
  --once
```

当前服务是红胶带面朝上的**单任务** checkpoint。空 prompt 会用训练指令；非空则必须与上述指令一致。不会接受随便的指令后静默忽略。可以用客户端 `--expected-model <probe得到的完整model_id>` 锁定模型。

机器人客户端默认超时3秒，低于目前 DreamZero 实测延迟，因此示例显式用30秒。该设置只便于只读诊断，不代表允许实机执行30秒前的观测。`--rate` 不是动作执行频率，改大发送频率不能缩短模型推理时间。

## 5. 动作语义与限制

输入三图为 RGB uint8 HWC `(480,640,3)`：`cam_high`、`cam_left_wrist`、`cam_right_wrist`；自动对应 DreamZero top/left/right 训练视角。状态/输出顺序均为左臂6轴、左夹爪、右臂6轴、右夹爪。

- 状态手臂为实际 rad；状态夹爪为录制同款从臂单指距离归一化 `(finger_m-0.01844)/(0.05800-0.01844)`。
- 输出手臂是**绝对目标 rad**，已通过官方 `unapply()` 还原，不可再加当前状态。
- 输出夹爪是录制主臂标签 `(master_motor_rad+1.65)/0.85`，不是从臂电机弧度，不能将14维整行直接发布成14个弧度。
- 每次请求重置缓存并固定seed，沿用已做离线评估的独立窗口推理，**不是跨请求的连续自回归控制器**。
- 服务只允许一个推理请求进入；忙碌时503拒绝，不在模型前排队堆积旧观测。身份不匹配409、输入错误400、模型失败500。
- 模型身份哈希读取微调权重和配置，冻结大组件使用路径/大小/修改时间作为部署身份；不是整个基座逐字节的完整校验。

**当前不下发机器人动作。** 本机实际读取到的通用客户端只有预测/可选JSON发布入口；服务旧README中提到的执行入口需按机器人实际版本另行核对。本次不添加执行器、不把24帧补成50帧。

先前同机BF16约4.36秒产生24步，而24/50=0.48秒，尚不满足连续控制。需另行验收延迟、闭环刷新策略、绝对动作/夹爪标定、限位/速度/加速度、过期拒绝、超时看门狗、人工接管和物理急停。模型服务或本次CPU测试均不证明实机任务成功或安全。

## 6. CPU 测试

在本服务项目目录、装有 NumPy 的 Python 环境中：

```bash
python -m unittest discover -s tests -p 'test_dreamzero.py' -v
```

测试不加载真实模型、不使用GPU、不依赖ROS。覆盖协议解析、输入限制、相机顺序、任务/模型身份、绝对动作、不并发推理、Python/入口隔离及模型上下文清理。真实GPU、真实网络及机器人观测仍需按上面的步骤在现场验收。
