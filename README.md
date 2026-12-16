# ALOHA VLA 推理服务

GPU 服务加载模型后提供 `aloha.vla.v1` HTTP 接口。机器人客户端采集三路 RGB 图像和 14 维双臂状态，将当前观测和语言指令发给服务，再读取返回的双臂动作段。服务端负责模型加载、图像与状态预处理、模型推理和动作换算。机器人客户端负责实机的初始对齐、限位检查和动作下发。

## LingBot-VLA 2.0

新版 [RECAP 控制台](linbot_vla_server/README.md#recap-客户端选目标) 在机器人实时顶视图上拖红框选抓取物体，点击蓝点选放置位置。通过 `POST /v1/target/submit` 一次提交原始顶视图、指令和坐标。选目标时不运行模型。按 `S` 后用新观测和确认的 `target_id` 请求预测。原服务端页面仍可查看参考画面和动作曲线。

放置任务用 `./serve_linbot.sh --mode place --hint-layout reference_panel --checkpoint <放置权重目录>` 启动。`reference_panel` 拼接带蓝点的冻结图与实时图，`native` 只给实时图加蓝点。两种布局都沿用双臂平滑和动作曲线。放置权重需要配套的 `aloha_release_rgb3` 资源，详见 [放置模式](linbot_vla_server/README.md#用放置权重启动)。

抓取服务支持两套训练布局。按默认画框规则，`--mode pickup --hint-layout native` 只在首次成功推理的主相机图上画红框，`--hint-layout reference_panel` 则持续将带框参考图拼到实时图左侧。网页可切换持续画框或取消画框，并同时查看一次预测的双臂动作曲线。客户端在两种布局下都发送三路原图。运行 `./serve_linbot.sh --demo input/linbo_pickup --hint-layout native --port 8010` 可用样例视频试选目标。`--mode plain` 用于原始三路相机模型。启动命令和权重配置见 [linbot_vla_server 使用说明](linbot_vla_server/README.md)。

LingBot 枕头任务适配器已合入本仓库，使用独立入口 `./serve_lingbot.sh`，复用本仓库的 HTTP 协议和启动器。启动时用 `--checkpoint` 指向本机已有的训练权重；权重不包含在 Git 仓库中。环境准备、启动参数和离线验证见 [LINGBOT.md](LINGBOT.md)。

## DreamZero（新增独立入口，不影响 ACT）

DreamZero 使用 **`./serve_dreamzero.sh`**，默认 HTTP **8001**；ACT 继续使用 `./serve.sh` 和原来的默认8000。模型加载器、checkpoint、Python环境和进程分开，只共享机器人HTTP协议。支持机器人直接请求服务器IP。

服务器启动、同步代码、机器人请求及限制见 **[DREAMZERO.md](DREAMZERO.md)**。不要把 DreamZero `checkpoint-N/` 交给 ACT 的默认 `serve.sh`，也不要把 ACT `.ckpt` 交给 DreamZero 入口。

## 启动 ACT 并切换权重

在 GPU 电脑的服务端目录运行以下命令。启动成功后会打印 `ALOHA VLA READY`。

```bash
weights=../flash-aloha/ckpts/wp_ws/flip_the_pillow
./serve.sh --checkpoint "$weights/act_mix8_b16_10k_v1/best.ckpt"
```

切换到兼容的 checkpoint 时，在 GPU 服务终端按 `Ctrl+C`，修改 `--checkpoint` 后重新启动服务和机器人客户端。`last.ckpt` 可直接指定，`--model-dir` 可选用该训练目录里的 `best.ckpt`。

```bash
./serve.sh --checkpoint "$weights/act_flip150_mix8_b16_40k_v1/best.ckpt"
```

内置 ACT 加载器读取 Flash ALOHA 的 `wp_ws.act_baseline.v1` checkpoint，采用文件内的模型配置、归一化统计和训练步数。模型 ID 在启动时自动生成。加载时会校验训练实现与权重的兼容性，遇到实现不匹配时，用 `--flash-root` 指向该权重对应的训练代码。默认使用同级的 `flash-aloha` 仓库。可用 `ALOHA_VLA_GPU_PYTHON` 选择模型环境的 Python。

## 接入其他 VLA 模型

模型可以用本项目的 HTTP 启动器加载。已有独立推理服务的项目也可以按下文的 HTTP 协议提供两个路由，并把机器人客户端的 `--endpoint` 指向该服务。

### 使用 `--model-factory` 加载模型

把适配器放在模型环境可以导入的位置。服务环境需要 Python、NumPy 和模型的推理依赖。启动器调用一次 `load_policy(checkpoint=Path(...), device='cuda:0')`。返回的对象提供以下成员。

| 成员 | 约定 |
| --- | --- |
| `info` | 用 `aloha_vla_server.contracts.service_info(model_id, [T, 14], fps, prompt_required, step=None)` 构建。`model_id` 在当前服务进程中保持固定，并标识实际载入的权重及版本。 |
| `infer(state, images, prompt)` | `state` 是形状 `(14,)` 的 `float32` NumPy 数组。`images` 是以相机名为键的字典，值为 `(480, 640, 3)` 的 RGB `uint8` NumPy 数组。`prompt` 是字符串。返回 `[T, 14]` 的有限数值数组或二维列表。 |
| `warmup()` | 可选，在服务开始接收请求前运行。 |

下面的 `my_adapter.py` 展示了适配器的入口。其中 `my_vla` 的加载与推理由模型项目实现，`infer_aloha` 负责把模型的输入输出转换成下文定义的 ALOHA 格式。

```python
from pathlib import Path

import numpy as np

from aloha_vla_server.contracts import service_info
from my_vla import infer_aloha, load_model


class Policy:
    def __init__(self, checkpoint: Path, device: str):
        self.model = load_model(checkpoint, device=device)
        self.info = service_info("my-vla:ckpt-20000", [50, 14], 50.0, prompt_required=True, step=20000)

    def infer(self, state, images, prompt):
        actions = infer_aloha(self.model, state=state, images=images, prompt=prompt)
        return np.asarray(actions, dtype=np.float32)


def load_policy(*, checkpoint: Path, device: str):
    return Policy(checkpoint, device)
```

在服务端目录启动适配器。`--checkpoint` 支持模型所需的文件或目录。`PYTHONPATH` 指向包含 `my_adapter.py` 的目录，`ALOHA_VLA_GPU_PYTHON` 指向装有模型依赖的解释器。

```bash
PYTHONPATH="/path/to/adapter${PYTHONPATH:+:$PYTHONPATH}" \
  ALOHA_VLA_GPU_PYTHON=/path/to/model_env/bin/python \
  ./serve.sh --backend http --model-factory my_adapter:load_policy \
    --checkpoint /path/to/checkpoint --device cuda:0 --port 8000
```

### 换算模型输入和动作

- 模型需要的图像尺寸、裁剪、张量布局、相机映射和归一化由适配器处理。输入状态归一化和输出动作反归一化采用对应 checkpoint 的训练统计。
- 输出必须是两臂关节的**绝对目标角度**和协议定义的夹爪动作。对增量模型，按训练时的参考点和步进定义换成绝对目标。对末端位姿模型，先求对应的关节目标，再按协议排列并换算夹爪。
- `fps` 表示返回动作相邻两帧的时间间隔 `1 / fps`。通用预测支持 `1 <= T <= 512` 和任意有限正数 `fps`。当前机器人客户端的 `--execute` 要求 **`[50, 14]`、`50 Hz`**，相邻动作间隔为 `20 ms`。模型的原始节拍不同时，在适配器中根据实际时间轴生成对应的 50 帧。其他动作长度或频率用 `--episode` 或 `--once` 验证预测。

## `aloha.vla.v1` HTTP 协议

### `GET /v1/info`

返回 HTTP 200 和 JSON 对象。以下是一个符合机器人执行入口的模型声明。

```json
{
  "schema": "aloha.vla.v1",
  "model_id": "my-vla:ckpt-20000",
  "camera_names": ["cam_high", "cam_left_wrist", "cam_right_wrist"],
  "image_shape": [480, 640, 3],
  "image_encoding": "rgb8-zlib-base64",
  "state_space": "aloha_recorded_qpos_v1",
  "action_space": "aloha_recorded_absolute_v1",
  "action_shape": [50, 14],
  "fps": 50.0,
  "prompt_required": true,
  "step": 20000
}
```

保留示例中的协议标识、相机名称及排列、图像尺寸和状态／动作空间标识。`model_id` 是非空字符串，长度最多 180 个字符。`action_shape` 是 `[T, 14]`。`prompt_required` 是布尔值。`step` 可省略，提供时为非负整数。客户端启动时读取 `model_id`，指定 `--expected-model` 时才要求匹配预设版本。更换权重后重新启动客户端以完成握手。

### `POST /v1/predict`

发送 UTF-8 JSON 对象，`Content-Type` 为 `application/json`。内置服务读取 `Content-Length`，请求体上限为 4 MiB。

| 字段 | 值 |
| --- | --- |
| `schema` | `"aloha.vla.v1"`。 |
| `request_id` | 请求标识，长度 1 至 80 个字符，例如 `uuid.uuid4().hex`。 |
| `model_id` | `GET /v1/info` 返回的模型标识。 |
| `prompt` | 最多 4096 个 UTF-8 字节。`prompt_required` 为 `true` 时填有效指令，为 `false` 时可发送空字符串。 |
| `state` | 14 个有限数值，顺序与量纲见下文。 |
| `images` | 三个相机名为键，每个值是标准 Base64 字符串。按 HWC 的 C-order 取原生 RGB `uint8` 字节，再依次执行 zlib 压缩和 Base64 编码。每个图像解压后须恰好是 `480 * 640 * 3 = 921600` 字节。 |

单张 `rgb` 图像的编码方式如下。

```python
import base64
import zlib

encoded = base64.b64encode(zlib.compress(rgb.tobytes(order="C"))).decode("ascii")
```

成功时返回 HTTP 200 和以下字段组成的 JSON 对象，客户端接收的响应体上限为 512 KiB。

| 字段 | 值 |
| --- | --- |
| `schema`、`request_id`、`model_id` | 回传本次请求的对应值。 |
| `action_space` | `"aloha_recorded_absolute_v1"`。 |
| `actions` | 按时间从近到远排列的二维 JSON 数组，形状与 `action_shape` 一致，每个元素都是有限数值。 |
| `inference_ms` | 可选，非负有限数值，单位毫秒。 |

内置服务对无效观测或指令返回 `400`，对 `model_id` 不匹配返回 `409`，对推理异常或非法动作结果返回 `500`。收到 `409` 后重启客户端以读取当前服务的模型标识。

### 14 维状态和动作顺序

| 下标（从 0 开始） | 对应轴 |
| --- | --- |
| `0–5` | 左臂 `waist, shoulder, elbow, forearm_roll, wrist_angle, wrist_rotate` |
| `6` | 左夹爪 |
| `7–12` | 右臂 `waist, shoulder, elbow, forearm_roll, wrist_angle, wrist_rotate` |
| `13` | 右夹爪 |

手臂状态为当前关节角，动作是绝对目标角，单位都是弧度。两侧夹爪各自按数据集的定义换算，状态与动作采用不同的归一化约定。

| 夹爪字段 | 记录约定 |
| --- | --- |
| `state[6]`、`state[13]` | `(follower_single_finger_m - 0.01844) / (0.05800 - 0.01844)`，由对应从臂的单指反馈位置（米）计算。 |
| `actions[t][6]`、`actions[t][13]` | `(master_motor_rad + 1.65) / 0.85`，沿用训练数据的主臂电机角标签。机器人执行器会将该标签转换成从臂夹爪目标。 |

## 验证服务和客户端

GPU 服务默认监听 `127.0.0.1:8000`。可以先在 GPU 电脑确认模型信息。

```bash
curl -fsS http://127.0.0.1:8000/v1/info
```

使用反向 SSH 隧道时，在 GPU 电脑另开一个终端，将 `ROBOT_IP` 替换为机器人电脑的 IP。下面将机器人的 `127.0.0.1:18000` 转发到 GPU 服务的 `127.0.0.1:8000`。

```bash
robot_addr=ROBOT_IP
ssh -NT -o ExitOnForwardFailure=yes \
  -R 127.0.0.1:18000:127.0.0.1:8000 "robot@$robot_addr"
```

在机器人电脑的客户端目录先读取模型信息，再用 LeRobot Parquet 文件的一行观测测试模型响应。`--probe` 和 `--episode` 都可以在 ROS 停止时运行。`--episode` 需要客户端环境安装 Pillow 和 PyArrow。Parquet 文件需包含 `observation.state`、`episode_index`、`frame_index`，以及三个 `observation.images.<相机名>` 列中的内嵌图像字节。内置 ACT 的 `prompt_required` 为 `false`，可省略 `--prompt`。

```bash
./run.sh --backend http --endpoint http://127.0.0.1:18000 --probe
./run.sh --backend http --endpoint http://127.0.0.1:18000 \
  --episode /path/to/episode.parquet --row 0 --prompt 'flip the pillow'
```

检查返回的 `model_id`、`action_shape`、`fps` 和 `actions`，再用 `--once` 验证实时 ROS 观测。实机执行时按 `i` 初始化，第一次按 `s` 慢速对齐，看到 `FIRST FRAME ALIGNED` 后第二次按 `s` 开始执行。客户端在下发动作前检查位置、步进速度和观测时效。按 `p` 或空格暂停，按 `q` 退出。

## 兼容旧 ACT TCP 客户端

使用 `./serve.sh --backend act-tcp --port 18865 --checkpoint /path/to/best.ckpt`。对应的反向隧道为 `-R 127.0.0.1:8765:127.0.0.1:18865`，机器人客户端参数为 `--backend act-tcp --endpoint tcp://127.0.0.1:8765`。



#####################################################################


已用合并后的仓库代码验证指定权重：第 7500 步模型加载成功，完成预热并输出 ALOHA VLA READY。用 flip_150 第 0 帧发起的 HTTP 推理返回了有限的 [50, 14] 动作；本次模型耗时约 299 ms，往返约 338 ms。测试服务已关闭，仓库无新增改动。这是离线推理验证，未连接机器人。

终端 1：启动模型服务
cd /home/ubuntu/VLA_Add_Box/aloha-vla-server
ALOHA_VLA_GPU_PYTHON=/home/ubuntu/VLA_Add_Box/aloha_pillow_inference_lingbot_v2/.venv/bin/python \
bash serve_lingbot.sh \
  --checkpoint /home/ubuntu/VLA_Add_Box/aloha_pillow_inference_lingbot_v2/models/global_step_7500_wp/hf_ckpt \
  --precision bf16 \
  --num-steps 10 \
  --port 8000
等待出现 ALOHA VLA READY http 127.0.0.1:8000；首次预热可能需要几分钟。
终端 2：建立机器人 18001 隧道

cd /home/ubuntu/VLA_Add_Box/aloha-vla-server
PILLOW_ROBOT_SSH='robot@192.168.3.51' \
ALOHA_VLA_ROBOT_PORT=18001 \
bash scripts/tunnel.sh

隧道建立后，机器人端使用 http://127.0.0.1:18001。
