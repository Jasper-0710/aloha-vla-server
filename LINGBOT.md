# LingBot-VLA 2.0 标准 ALOHA HTTP 封装

本适配器按本仓库 [README.md](README.md) 的要求接入 `aloha.vla.v1`。
通过 `lingbot_pillow_inference.http_adapter:load_policy` 加载模型，直接复用标准项目的
启动器、`service_info`、HTTP 路由、请求解码和输出校验，不维护另一套 HTTP 协议实现。

在 `aloha-vla-server` 仓库根目录运行，依赖同级 `lingbot-vla-v2` 源码及安装了推理依赖的 Python 环境。
检查点需由操作者在本机准备，并以 `--checkpoint` 指定；`models/` 下的权重不提交到 Git。

服务器部署与机器人直连中转见 [SERVER_FP32.md](SERVER_FP32.md)。服务器直接加载训练输出的
原始 FP32 权重；FP32 路径使用 eager 视觉注意力与 eager MoE，关闭 TF32，默认不进行 Torch 编译。

## 启动

```bash
cd /path/to/aloha-vla-server
ALOHA_VLA_GPU_PYTHON=/path/to/lingbot-python bash serve_lingbot.sh \
  --checkpoint /path/to/global_step_6000/hf_ckpt \
  --precision bf16 --num-steps 10 --port 8000
```

看到 `ALOHA VLA READY http 127.0.0.1:8000` 才表示加载、三次预热和 HTTP 监听均完成。
首次启动需要编译；预热与正式 HTTP 请求都走不指定种子的生成路径。
前台停止使用 `Ctrl+C`。`--num-steps` 是每次预测的去噪步数，与训练步数无关。

从 `192.168.2.40:/data1/wp_ws/lingbot-vla-v2` 拷贝的第 7500 步模型可直接启动：

```bash
bash serve_lingbot.sh --checkpoint /path/to/global_step_7500_wp/hf_ckpt \
  --precision bf16 --num-steps 10 --port 8000
```

支持 `global_step_N` 和带标签的 `global_step_N_LABEL` 目录；训练步数仍按数字解析。
加载时优先使用同级 `global_step_N_LABEL/inference_assets/` 中的
`training_config.yaml`、`robot_config.yaml`、`norm_stats.json` 和 `Qwen3-VL-4B-Instruct/`。
显式 `--assets` 优先级最高，没有随模型保存 assets 时沿用项目默认 `assets/`。
`global_step_7500_wp/inference_assets` 已从此次训练使用的配置和统计同步，来源记录在
`source.json`：该模型训练的是绝对关节动作，不应套用旧 `global_step_6000` 的增量动作配置或统计。
输出仍为标准接口要求的绝对关节目标，适配器按训练配置决定是否加回当前关节状态。

`bash scripts/gpu_server.sh ...` 是上述标准入口的兼容别名。
`bash scripts/local_gpu_server.sh` 会先完整校验 BF16 导出清单，再用本机 4090、
BF16、10 次去噪、端口 8000 启动。

常用选项：

| 选项/环境变量 | 默认值与用途 |
|---|---|
| `--precision bf16` | 本机 4090 使用 BF16；服务器原始权重使用 `fp32`，拒绝把 BF16 导出冒充原始 FP32 |
| `--num-steps 10` | Flow 去噪次数 |
| `--no-compile` | 关闭 Torch 编译，便于诊断，通常更慢 |
| `--cpu-threads 4` | CPU 运算线程数 |
| `--memory-fraction 0.9` | 当前 CUDA 设备分配器的显存比例上限 |
| `--assets /path/to/assets` | 必须与所选检查点匹配的训练配置、归一化、分词器 |
| `--device cuda:0` | 进程可见的 CUDA 设备 |
| `LINGBOT_GPU=0` | 设置 `CUDA_VISIBLE_DEVICES`，如物理第 8 张卡可用 `LINGBOT_GPU=7` |
| `ALOHA_VLA_GPU_PYTHON` | 模型环境 Python；也兼容 `LINGBOT_PYTHON` |
| `ALOHA_VLA_SERVER_ROOT` | 默认当前仓库根目录 |
| `LINGBOT_ROOT` | 默认同级 `../lingbot-vla-v2` |

标准启动器只监听 `127.0.0.1`；服务器部署使用 `scripts/server_tunnel.sh` 开放来源受限的
`192.168.2.54:18001` 中转，允许机器人 `192.168.10.40` 直接访问；旧 SSH 隧道脚本仍保留。
`--warmup-prompt`（旧别名 `--prompt`）只用于预热。**实际推理始终采用每个 HTTP 请求里的 prompt**，
不会把客户端指令替换为固定翻枕头文本。

## 检查标准接口

```bash
curl -fsS http://127.0.0.1:8000/v1/info
```

声明包含：

```json
{
  "schema": "aloha.vla.v1",
  "model_id": "lingbot-vla-v2:step-6000:<实际策略摘要>",
  "camera_names": ["cam_high", "cam_left_wrist", "cam_right_wrist"],
  "image_shape": [480, 640, 3],
  "image_encoding": "rgb8-zlib-base64",
  "state_space": "aloha_recorded_qpos_v1",
  "action_space": "aloha_recorded_absolute_v1",
  "action_shape": [50, 14],
  "fps": 50.0,
  "prompt_required": true,
  "step": 6000
}
```

`model_id` 由实际完整权重、训练实现、归一化/分词器等 assets、推理设置和适配代码生成，
同一服务进程中固定。切换权重或推理设置后应重启客户端重新握手。
请求、错误码、大小限制和夹爪单位详见同级标准项目 README；本服务直接复用其实现。

## 用训练数据离线回放

服务启动后另开终端：

```bash
cd /path/to/aloha-vla-server
bash scripts/training_client.sh \
  --endpoint http://127.0.0.1:8000 \
  --dataset /home/ubuntu/VLA_Add_Box/flip_150 \
  --episode 0 --whole-episode --expected-step 6000 \
  --prompt 'Flip the pillow so that the red-marked side faces up.' \
  --output-dir "$PWD/logs/training_replay/http_manual_01"
```

去掉 `--whole-episode` 只请求第 0 帧；`--frame N` 可指定起点。
`--expected-model` 可固定 `/v1/info` 返回的完整模型标识。
输出目录需为空，包括 `summary.json`、`requests.jsonl`、每个请求的 NPZ 和 `actions.png`。
HTTP 标准不包含 seed 字段，因此不会发送自定义随机种子；本客户端对此显式报错。
这是录制观测的开环回放，不驱动机器人，不代表独立验证损失或闭环成功率。

## 后台启动、查看和停止

```bash
cd /path/to/aloha-vla-server
bash scripts/service.sh \
  --checkpoint /path/to/global_step_6000/hf_ckpt --gpu 0 --port 8000
bash scripts/service.sh --status
tail -f logs/server.log
bash scripts/service.sh --stop
```

管理器校验 PID、进程启动时刻和本项目命令，仅停止它记录的本项目服务。
启动命令返回后仍需等日志出现 READY；`--status` 会读取标准 `/v1/info`。

## 标准 ALOHA 客户端接入

当前服务器部署：机器人 `192.168.10.40` 直接访问服务器。在服务器另开终端：

```bash
bash scripts/server_tunnel.sh
```

默认将服务器 `192.168.2.54:18001` 转发到模型服务 `127.0.0.1:8000`，无需机器人 SSH。
模型服务使用其他端口时设置 `ALOHA_VLA_LOCAL_PORT`；中转端口可用 `ALOHA_RELAY_PORT` 调整。

在标准 ALOHA 客户端目录，由操作者运行以下只读命令：

```bash
./run.sh --backend http --endpoint http://192.168.2.54:18001 --probe
./run.sh --backend http --endpoint http://192.168.2.54:18001 \
  --episode /path/to/episode.parquet --row 0 \
  --prompt 'Flip the pillow so that the red-marked side faces up.'
./run.sh --backend http --endpoint http://192.168.2.54:18001 --once \
  --prompt 'Flip the pillow so that the red-marked side faces up.'
```

实时采集、初始对齐、限位检查和动作执行由标准客户端负责。
本项目新 HTTP 入口不导入 ROS、控制器或机械臂初始化模块。

## 数据处理与动作单位

- 输入为三路原生 480×640 RGB uint8 图像，经 zlib + Base64 传输。
- 服务端保留训练流程：CHW float/255 → torchvision 256×256 antialias resize →
  训练所用 FeatureTransform/Qwen 图像处理器。没有改成 pi0.5 的 224/448 letterbox。
- 状态采用训练 mean/std 和 55 维规范布局，活动轴仍是左右各 6 个手臂关节和 1 个夹爪。
- 手臂的 delta 按输入观测恢复为绝对目标；输出为 50×14、50 Hz。
- 手臂单位为弧度，顺序保持左 6 关节、左夹爪、右 6 关节、右夹爪。
- 标准协议规定状态夹爪为 `(follower_single_finger_m - 0.01844) / (0.05800 - 0.01844)`；
  动作夹爪为主臂标签 `(master_motor_rad + 1.65) / 0.85`。
  模型反归一化后直接返回录制标签，适配器不额外乘夹爪比例、不裁剪标签。
  标准客户端负责协议定义的从臂换算。本次没有取得原采集脚本的标定依据，
  因此离线格式通过不等于已经验证现场夹爪标定；原物理映射确认状态保持不变。
- 新任务或不同采集标定必须使用匹配的 assets/归一化，不能仅换权重就假设单位兼容。

## 直接使用标准项目的模型工厂入口

也可以不使用本项目启动脚本，直接调用标准启动器：

```bash
cd /path/to/aloha-vla-server
ALOHA_VLA_GPU_PYTHON=/path/to/lingbot-python \
  ./serve.sh --backend http \
  --model-factory lingbot_pillow_inference.http_adapter:load_policy \
  --checkpoint /path/to/global_step_6000/hf_ckpt \
  --device cuda:0 --port 8000
```

工厂默认 BF16、10 次去噪、4 CPU 线程、启用编译。直接使用工厂时可设置
`LINGBOT_PRECISION`、`LINGBOT_NUM_STEPS`、`LINGBOT_CPU_THREADS`、`LINGBOT_COMPILE=0/1`、
`LINGBOT_MEMORY_FRACTION`、`LINGBOT_ASSETS`、`LINGBOT_WARMUP_PROMPT`。
使用 `serve_lingbot.sh` 时以上模型设置由显式命令行选项决定。

## 旧 TCP 入口与检查

旧自定义 TCP 服务仅作兼容，显式运行 `scripts/tcp_gpu_server.sh`，默认端口 8765；
旧回放需显式 `--backend tcp --host ... --port 8765`。
`node.py`、`robot_node.sh` 和旧控制模块只支持旧 TCP；标准接入应使用前述标准 ALOHA 客户端。
原有硬件、动作执行及采集代码没有修改。旧隧道脚本保存在 `scripts/tcp_tunnel.sh`。

环境复查：`/path/to/lingbot-python scripts/check_local_runtime.py`。
离线协议测试：

```bash
PYTHONPATH="$PWD" /path/to/test-python -m pytest -q tests
```

测试与本机实测结果见 [VALIDATION.md](VALIDATION.md)。
