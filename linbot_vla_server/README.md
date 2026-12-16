# LingBot 抓取与放置推理服务

`./serve_linbot.sh` 启动 `python -m linbot_vla_server`。在仓库根目录运行下列命令，路径相对于当前工作目录。默认监听 `127.0.0.1:8000`，每个进程管理一个机器人的一个目标。服务只返回动作，浏览器没有执行机械臂的接口。

## RECAP 客户端选目标

在工作站启动匹配训练任务的服务。以 4000 步 `aloha_release_rgb3` 放置权重为例，等 `ALOHA VLA READY` 后在另一个终端启动客户端。

```bash
cd /home/ubuntu/Desktop/code/VLA/aloha_vla_server
./serve_linbot.sh --mode place --hint-layout native \
  --checkpoint ckpt/hf_ckpt_4000_native --action-lowpass-alpha 0.25

# 工作站第二个终端，SSH 到机器人运行客户端，同时转发模型和网页端口
/home/ubuntu/Desktop/code/VLA/aloha_vla_server/scripts/recap_client.sh --execute --task release
```

打开 [机器人控制台](http://127.0.0.1:8766/)。三路画面直接来自机器人。可去掉 `--execute` 测试选目标和录制，此时不启动运动控制。每个服务进程共享一个目标，预览模式提交也会更新它。

- **抓取**使用 `--mode pickup` 和抓取权重，客户端用 `--task pickup`。`I` 初始化后，在顶视图拖红框，松开自动提交。确认后按 `S` 对齐，再按 `S` 用新观测执行。对齐预测的动作块会丢弃，RECAP 对齐后第一次正式抓取显式传 `frame_index=0`，使首帧红框仍生效。后续遵循模型的标记规则。
- **放置**使用 `--mode place` 和放置权重，对应客户端 `--task release`。`I` 初始化，托稳主臂按 `T` 人工夹持，再按 `T` 交回。保持后点击顶视图选择蓝点，核对位置和指令，按 `S` 从当前姿态执行。
- 文字与目标一同提交，留空使用服务默认指令。可以直接重新框选或点选，也可以单击「更新指令」沿用坐标。`X` 清除目标。选择不会触发推理。`S` 将重新采集三路相机和关节状态。`P` 或空格暂停。
- 单服务未显式选任务时，RECAP 首次连接 `place` 会自动选择 `release`。两套权重各自运行在 `8000`（抓取）和 `8001`（放置）时，使用 `scripts/recap_client.sh --execute --place-port 8001`，按 `1` 或 `2` 切换，重新选择目标。切换文字指令不会加载其他权重。

服务端页面展示最近收到的帧、参考画面和预测曲线。实时选目标不需要先请求预测，也不需要持续向模型服务器发送相机流。更新服务需重启进程，客户端重新连接并选目标，模型标识按当前代码和权重计算。

## 本机 Conda 环境

```bash
conda activate lingbot-vla
python -B scripts/check_local_runtime.py
```

自检会在 GPU 上运行 BF16 FlashAttention，导入 LingBot 模型并用仓库里的样本检查预处理。自检不加载抓取权重。若需指定解释器，可设置 `export ALOHA_VLA_GPU_PYTHON="$CONDA_PREFIX/bin/python"`。

在新机器上重建时，先准备同级 `../lingbot-vla-v2` 源码、`uv` 和 `scripts/setup_local_env.sh` 指定的 FlashAttention wheel，再运行以下命令。本机已有环境可以跳过。

```bash
conda create -n lingbot-vla python=3.12 pip
conda activate lingbot-vla
bash scripts/setup_local_env.sh --conda
```

## 用样例视频试选目标

需要 Python 3.10+、NumPy、Pillow 和 OpenCV。可以用 `ALOHA_VLA_GPU_PYTHON` 选择解释器。

```bash
./serve_linbot.sh --demo input/linbo_pickup --hint-layout native --port 8010
```

打开 `http://127.0.0.1:8010/`。点击「冻结视角」，在左图拖出红框，核对指令并点击「确认目标」。默认点击「查看模型主视图」可看带框首帧，拖到下一帧再点一次可看干净的主视图。也可在「模型主视角红框」选择「持续画框」或「取消画框」，再打开预览查看效果。要预览旧拼接方式，将参数改为 `--hint-layout reference_panel`。点击「重置目标」可以重选。

样例 `cam_high.mp4` 已经左右拼接。演示只读取右半幅，从第 1 帧开始，避开第 0 帧原有的红框。也可以传入单幅 640×480 的主相机 MP4。演示无需 GPU，`/v1/predict` 返回 503。视频中没有 14 维状态，不能单独用于动作推理。

## 用放置权重启动

训练侧的 `release` 对应服务端的 `--mode place`。默认指令为 `Place the object held in the gripper at the blue marked point.`。把 `PLACE_CKPT` 换成自己训练的权重目录。下面的示例假设该目录下已有 `inference_assets/`。

```bash
conda activate lingbot-vla
PLACE_CKPT=/path/to/hf_ckpt_5000_place_reference_panel
ALOHA_VLA_GPU_PYTHON="$CONDA_PREFIX/bin/python" ./serve_linbot.sh \
  --mode place --hint-layout reference_panel \
  --checkpoint "$PLACE_CKPT" --action-lowpass-alpha 0.5 --port 8000
```

单幅主视图模型使用 `--hint-layout native`，同时把 `PLACE_CKPT` 换成对应的权重。平铺目录可用 `hf_ckpt_N`、`hf_ckpt_N_place`、`hf_ckpt_N_place_native` 或 `hf_ckpt_N_place_reference_panel`，也识别 `release` 标签。布局由 `--hint-layout` 指定。

放置模型使用同次训练的 `aloha_release_rgb3` 配置和统计。若权重没有自带资源，将 `--assets /path/to/release_export` 加入启动命令。可使用完整导出目录，也可以用 `--assets /path/to/inference_assets` 指定部署目录。

| 完整导出目录内的文件 | `inference_assets/` 内的名称 |
| --- | --- |
| `configs/train.yaml` | `training_config.yaml` |
| `configs/robot_configs/aloha_release_rgb3.yaml` | `robot_config.yaml` |
| `assets/norm_stats/aloha_release_rgb3.json` | `norm_stats.json` |
| `export_manifest.json` | `export_manifest.json`（可选，建议保留） |

打开 `http://127.0.0.1:8000/`，等客户端发送预览。点击「冻结视角」，在左图单击放置位置，再点一次可以改选。核对蓝点和指令后点击「确认目标」。客户端请求的 `prompt` 留空字符串即可沿用网页指令。点击「查看拼接图」或「查看模型主视图」检查输入。

自动模式读取训练清单的 `release_point_mode`，默认 `persistent`，每帧显示蓝点。若训练只标首帧且没有清单，启动时加 `--release-point-mode first_frame`，此时实时图只在首帧显示蓝点，拼接布局的冻结图仍持续带点。若参数与清单冲突，服务会在加载模型前报错。网页可随时选择「持续显示蓝点」或「隐藏蓝点」，对下一次预测输入生效。冻结图保留选点供核对。

要单独试网页，可用 `./serve_linbot.sh --mode place --demo input/linbo_pickup --hint-layout native --port 8010`。这里使用抓取视频的干净实时画面。`input/linbot_place` 样例自带全程蓝点，隐藏服务新增的标记时，原视频中的蓝点仍可见。

## 用抓取权重启动

**新模型 · 首帧画框**。本机的 2000 步权重使用随目录放置的 `inference_assets/`。也可以通过 `--assets /path/to/PP_task_pickup_one_box_training` 读取这次训练的数据导出配置。

```bash
conda activate lingbot-vla
./serve_linbot.sh --mode pickup --hint-layout native \
  --checkpoint ckpt/hf_ckpt_2000_one_box \
  --action-lowpass-alpha 0.5 \
  --port 8000
```

**参考图拼接**。同一次训练的 5000 步和 10000 步权重可以共用一套推理资源。本机资源放在 `ckpt/hf_ckpt_10000_reference_panel/inference_assets/`，其中 `norm_stats.json` 链接到 `aloha_pickup_rgb3.json`。用 5000 步权重时显式指定该目录。

```bash
./serve_linbot.sh --mode pickup --hint-layout reference_panel \
  --checkpoint ckpt/hf_ckpt_5000_reference_panel \
  --assets ckpt/hf_ckpt_10000_reference_panel/inference_assets \
  --action-lowpass-alpha 0.5 \
  --port 8000
```

试 10000 步时，将 `--checkpoint` 改为 `ckpt/hf_ckpt_10000_reference_panel`，此时可以省略 `--assets`。

两套导出中的统计文件都可能叫 `aloha_pickup_rgb3.json`。`--assets` 接受下面结构的**目录**。若包含 `export_manifest.json`，服务会核对其中的 `hint_layout` 与启动参数，布局不符会在加载模型前退出。缺少清单时以启动参数为准。`LINGBOT_ROOT` 默认指向同级 `../lingbot-vla-v2`。环境配置见 [LingBot 推理环境](../LINGBOT.md)。

```text
<pickup 导出根目录>/
├── configs/train.yaml
├── configs/robot_configs/aloha_pickup_rgb3.yaml
├── assets/norm_stats/aloha_pickup_rgb3.json
└── export_manifest.json                       # 有此文件时校验布局并读取指令
```

也可指定 `inference_assets/`，将上面三个必需文件依次保存为 `training_config.yaml`、`robot_config.yaml`、`norm_stats.json`。省略 `--assets` 时，单独拷贝的 `hf_ckpt_N`、`hf_ckpt_N_one_box` 和 `hf_ckpt_N_reference_panel` 会在自身的 `inference_assets/` 子目录查找，原始 `global_step_N/hf_ckpt` 则会在 `global_step_N/inference_assets/` 查找。抓取模式校验三路相机、关节排列、`subtract_state: false`、50 帧和训练配置。请使用与权重同一次训练的统计，避免套用翻枕头或少量样例的统计。分词器依次查找 `--tokenizer` 指定的目录、资源目录中的 `Qwen3-VL-4B-Instruct/`、仓库内同名分词器。

## 兼容旧客户端的服务端选目标流程

预热完成见 `ALOHA VLA READY`。在服务端浏览器打开 `http://127.0.0.1:8000/`。如需在其他电脑操作，可从该电脑运行 `ssh -NT -L 18080:127.0.0.1:8000 user@gpu-host`，然后打开 `http://127.0.0.1:18080/`。推理和目标管理共用端口，限可信网络使用。

1. 从客户端发送当前主相机画面到 `POST /v1/preview`。也可以先发一次正常的 `/v1/predict`，未确认目标时会缓存主相机并返回 HTTP 428。只有客户端持续发送图像时，实时预览才会更新。
2. 在浏览器冻结主视角，抓取时拖框，放置时单击选点，然后确认。左侧保留冻结图和所选坐标，右侧显示原始相机流。服务按当前设置标记预测请求中的 `cam_high`，`reference_panel` 还会在左边拼入冻结图。
3. 发送新的标准预测请求。客户端仍传三路 640×480 RGB 和 14 维状态。`prompt` 传空字符串时使用网页确认的指令，非空时采用请求的文本。可用 `--prompt` 指定默认指令。抓取模式优先读取清单中的抓取指令，缺省时使用 `Pick up the object in the red box.`。
4. 每个新任务先重置再重新选择。重启服务会清空目标。如果推理过程中重置了目标，旧结果会被丢弃。已返回给客户端的动作不受页面重置控制。

## 训练画面和动作约定

| 模式（默认标记规则） | 第 0 帧送入模型的主视图（resize 前） | 后续主视图 |
| --- | --- | --- |
| `pickup --hint-layout native` | 640×480，当前主相机图上画 4 像素红框 | 640×480，原始实时图 |
| `pickup --hint-layout reference_panel`（默认） | 1280×480，左侧带框冻结图，右侧带框当前图 | 1280×480，左侧仍为带框冻结图，右侧为原始实时图 |
| `place --hint-layout native` | 640×480，当前主相机图上画蓝色十字点 | 每帧在相同位置画蓝点 |
| `place --hint-layout reference_panel` | 1280×480，左侧带蓝点冻结图，右侧带蓝点当前图 | 左侧保持冻结，右侧实时更新，两侧均带蓝点 |
| `plain` | 640×480，原始实时图 | 640×480，原始实时图 |

在「自动（训练规则）」下，两种抓取布局都以每次确认目标后的**首次成功预测**为第 0 帧。预览、选框和失败重试都不会消耗它。离线回放可以在 `/v1/predict` 请求体中显式传 `frame_index` 覆盖该判断，`0` 表示首帧，正整数表示后续帧。这个帧号指输入观测，与一次推理返回的 50 步动作无关。

冻结后即可设置「模型主视角红框」，从第一次预测起使用所选模式。确认后也可以随时切换。选择**持续画框**会按同一组选框坐标在每次预测的当前图上画框，选择**取消画框**会使用原始像素。在拼接布局下，这两个手动选项分别让左右两幅图都带框或都无框，并优先于 `frame_index`。服务在组装每次预测的输入时读取设置。切回自动会按当前预测进度继续，重新冻结或重置目标则恢复自动模式。

`native` 对每张新加标记的图按训练导出的 JPEG 质量 95、4:4:4 编解码，无标记时直接使用请求中的 RGB 像素。`reference_panel` 对每张拼接图做相同的 JPEG 处理。两路腕相机均取请求中的原图，三路分别做 256×256 resize。抓取和放置模式均使用绝对关节和夹爪标签，HTTP 返回 `[50,14]`、50 Hz 的绝对关节角和录制夹爪标签。`plain` 按其训练配置处理相对或绝对关节，使用相同的 HTTP 动作约定，每次请求提供非空指令。

### 动作块首步和夹爪滤波

`pickup` 和 `place` 的两种布局都在反归一化后，对双臂的 12 个绝对关节角做一阶低通滤波。每个 50 步 chunk 独立处理。默认 `--arm-seed first`，保留首步 `y[0] = x[0]`。从第二步起，`y[t] = α * x[t] + (1 - α) * y[t-1]`，其中 `x` 是模型预测，`y` 是服务返回的目标。`--action-lowpass-alpha` 取值为 `0 < α <= 1`，默认 `0.5`。值越小，关节变化越平缓，跟随预测的滞后也越大。`1.0` 关闭机械臂滤波。

如果日志显示 `New first target differs`，且机械臂第一步有明显尖峰，可先只开启 `--arm-seed guarded-median5`，保持其他参数与对照实验一致。例如在 `native` 布局下运行

```bash
./serve_linbot.sh --mode pickup --hint-layout native \
  --checkpoint ckpt/hf_ckpt_2000_one_box \
  --action-lowpass-alpha 0.25 --arm-seed guarded-median5
```

- `guarded-median5` 要求 `α < 1`。各关节分别取本次预测前 5 步的中值。仅当中值位于本次采集到的关节角与原预测首步之间，且到原第二步的距离不增加时，才用它替换滤波起点。其余关节保留原首步。该规则也适用于慢速对齐时请求的目标。采集时的位置可能与上一条电机指令不同，客户端仍需校验实际衔接偏差。
- 双夹爪（列下标 6、13）默认使用原始标签值。若出现快速开合，可另外添加 `--gripper-median3`。它对每侧第 1–48 步分别取前、中、后三个原始标签的中值，保留第 0、49 步。单步抓放脉冲也可能被滤掉，需单独验证抓取和释放时机。这个选项独立于机械臂滤波。
- 两个选项都不复用上一段动作，也不改变 50 Hz、50 步、客户端限位和观测有效期。同步推理期间仍会保持位置。更换配置时先让机器人停止执行，退出客户端，再重启服务和客户端，重新选择并确认目标。启动时的 `Pickup filters` 或 `Place filters` 和服务端日志首行会显示当前配置。去掉两个新参数并保持相同的 `α` 即可恢复原处理方式。

客户端成功调用一次 `/v1/predict` 后，网页下方「双臂动作平滑对比」同时显示该 chunk 的 14 条动作轴。左、右两列对应双臂，每行对齐同名关节或夹爪。橙色虚线是原始预测，蓝色实线是同一次请求返回的目标。横轴是第 0–49 步，纵轴按各轴独立缩放，关节单位为 rad，夹爪使用原始标签值。每幅图下方显示两条曲线各自的 `max(abs(q[t] - q[t-1]))`。新预测成功后双臂一起更新，重选目标会清空曲线。`--demo` 仅提供视频预览。

## 排查抖动和频繁暂停

`place` 服务在 `logs/place/server-*.jsonl` 记录放置点坐标和显示模式，沿用原有动作日志格式，模型标识以 `linbot-place:` 开头。

`pickup` 服务和连接 `linbot-pickup:` 模型的新版 HTTP `--execute` 客户端默认写日志。两端各自启动时在终端打印 `PICKUP TRACE | 文件路径`。每个进程在自己的项目目录下创建 `logs/pickup/server-*.jsonl` 或 `logs/pickup/client-*.jsonl`。可用 `--trace-dir DIR` 更改本端目录，用 `--no-trace` 关闭本端记录。日志由后台线程写入，单文件最多 128 MiB，超过上限会提示并停止记录。正常关闭时最后一行 `end.dropped` 统计丢弃的事件数，异常中断时可能缺少末尾记录。诊断日志不保存图片或指令文本。

客户端按 `i` 初始化，第一次 `s` 请求首帧对齐，等待 `FIRST FRAME ALIGNED` 后再按 `s` 执行。运行时可按 `m` 标记抖动时刻。`p` 或空格暂停，`q` 退出并刷新日志。如果频繁出现 `HELD`，保留这次记录即可。`--transition-chunk-entry` 允许后续动作块在原有速度、位置、过渡幅度、时长和观测时效约束内插入短过渡。超出保护范围仍然会暂停。

- 两端用 `request_id` 匹配，`t` 是各机本地的单调时钟秒数，`wall_ns` 是系统时间。跨机耗时请分别用本地测量，不要直接相减。未读取请求体就被拒绝的请求可能没有 ID。
- 服务端 `prediction` 包含目标版本、画框模式、推理耗时、状态、原始动作 `raw` 和实际返回的 `filtered`。失败时记录 HTTP 状态和原因。客户端 `response` 是收到的动作，`planner_input` 是左夹爪死区处理后的动作。以上动作中夹爪仍使用训练标签单位。
- 客户端 `entry_check` 列出触发检查的关节和偏差。`plan` 包含限位、限速报告和以电机弧度表示的完整计划。`tick.kind` 为 `target` 时执行目标，`hold` 表示重复保持，`check` 表示仅检查。`command_at` 对应执行器发令时间，`motor_rad` 为成功调用后的电机目标。`feedback` 为左右臂各自最近一条 `[本机接收时间, 七维电机角度]`。相邻记录可能引用同一反馈，分析时按接收时间去重。目标与反馈的瞬时误差包含伺服滞后。`held` 记录暂停原因。

把机器人端文件复制到本机后，在服务项目根目录执行 `python scripts/analyze_pickup_trace.py <服务端文件> <客户端文件>`。每条结果区分对齐和执行，报告段间目标间隔、速度检查、发送帧数和延迟。`seed_changes` 列出首步发生改变的机械臂关节，`gripper_filter_edits` 是服务端改动的夹爪标量个数。`arm_reversals` 对 12 个手臂关节求和，`gripper_reversals` 对两侧夹爪的电机指令求和，连续两步方向相反且各大于 0.01 rad 计一次。提前中断时 `sent` 只统计实际发出的部分。

## 保留原有模式

```bash
ALOHA_VLA_GPU_PYTHON=/path/to/lingbot/bin/python ./serve_linbot.sh \
  --mode plain --checkpoint /path/to/global_step_7500_wp/hf_ckpt --port 8000
```

`plain` 复用原 `PillowPolicy` 和 HTTP 适配器，直接调用 `/v1/info`、`/v1/predict`，无需选框。三种模式都支持 `--precision bf16|fp32`、`--compile`、`--no-compile`、`--num-steps`、`--cpu-threads`、`--memory-fraction`、`--device`。原 `./serve_lingbot.sh` 和旧 TCP 入口保留。更新服务后，客户端重新读取 `model_id`。

## 客户端一次提交目标

`GET /v1/info` 返回 `target_submit: "v1"`、`default_prompt`、`mode` 和 `model_id`。读取 `GET /v1/target` 的 `revision`，然后向 `POST /v1/target/submit` 提交 JSON。`cam_high` 按 `rgb8-zlib-base64` 编码原始 `480×640×3` RGB，坐标基于这张图的整数像素。`prompt` 可省略，显式传入时应为非空指令。

```json
{
  "model_id": "从 /v1/info 获取的完整标识",
  "revision": "从 /v1/target 获取的版本",
  "mode": "pickup",
  "cam_high": "编码后的顶视图",
  "bbox_xyxy": [408, 159, 468, 213],
  "prompt": "Pick up the object in the red box."
}
```

放置请求将 `mode` 改为 `place`，用 `"point_xy": [546,209]` 替换 `bbox_xyxy`，并传放置指令或省略 `prompt`。成功返回 `stage=ready`、新 `revision`、`model_id`、确认后的坐标与指令，`frame_id` 等于 `frozen_id`。此时 `predictions=0`，提示模式恢复为 `auto`。不合规的图片、坐标或指令返回 400，版本或模型冲突返回 409，原有目标保持不变。客户端使用新观测请求 `/v1/predict`，附带 `target_id` 等于刚确认的新版本。其他页面重置或修改目标将使旧版本失效。已发送的动作应在机器人端暂停。

## 接口与接入示例

沿用 [标准推理协议](../README.md)。扩展路由在 `pickup` 和 `place` 模式可用。POST 使用 `Content-Type: application/json`。在当前客户端拿到 RGB `uint8` 数组 `cam_high` 后，可按下列方式单独发送预览。只需主相机，不触发模型。

```python
import base64, json, urllib.request, zlib


def preview(endpoint, cam_high):
    assert cam_high.shape == (480, 640, 3) and cam_high.dtype.name == 'uint8'
    encoded = base64.b64encode(zlib.compress(cam_high.tobytes(order='C'), 1)).decode('ascii')
    request = urllib.request.Request(endpoint.rstrip('/') + '/v1/preview',
        json.dumps({'cam_high': encoded}).encode(), {'Content-Type': 'application/json'})
    with urllib.request.urlopen(request, timeout=3) as response:
        return json.load(response)['frame_id']
```

| 路由 | 用法 |
| --- | --- |
| `GET /v1/info` | 获取模型信息、`mode`、`hint_layout`、`action_lowpass_alpha`、`arm_seed` 和 `gripper_median3`。放置模式还返回 `release_point_mode`。更换任务、布局或滤波设置都会改变 `model_id` |
| `GET /v1/target` | 获取 `mode`、`hint_layout`、`stage`、`revision`、`prompt`、`predictions` 和最近画面时间。抓取时返回 `box_mode`、`bbox_xyxy`，放置时返回 `point_mode`、`point_xy`、`release_point_mode` |
| `GET /v1/action-trace?revision=...` | 读取当前目标最近的成功预测，返回 `revision`、从 1 开始的 `chunk` 编号、`fps`、`action_lowpass_alpha`、`arm_seed`、`gripper_median3` 和两组 `[50,14]` 数组 `raw`、`filtered`。`filtered` 与该次 `/v1/predict` 返回的 `actions` 一致。尚无预测时返回 404，目标版本过期返回 409，视频预览模式返回 503 |
| `GET /v1/frame.png` | 原始主相机预览，响应头 `X-Frame-Id` 标识当前展示的帧 |
| `POST /v1/target/submit` | 一次提交主相机 RGB、模型、任务、版本、坐标及可选指令，返回新目标，不发起推理 |
| `POST /v1/target/freeze` | 传 `revision` 和可选 `frame_id`，省略帧 ID 时冻结最新帧 |
| `POST /v1/target` | 传冻结后的 `revision` 和可选 `prompt`。抓取传 `bbox_xyxy`，如 `[408,159,468,213]`，包含右下角。放置传 `point_xy`，如 `[546,209]`。使用原始 640×480 画面的整数像素坐标 |
| `POST /v1/target/point-mode` | 放置模式传 `{"revision":"当前版本","point_mode":"off"}`。`auto` 按训练规则，`on` 持续画点，`off` 隐藏蓝点。冻结或确认后可切换 |
| `POST /v1/target/box-mode` | 传 `{"revision":"当前版本","box_mode":"off"}`。`auto` 按训练规则，`on` 持续画框，`off` 取消画框。在 `frozen` 或 `ready` 阶段可用，保留目标版本、预测计数和动作曲线 |
| `GET /v1/reference.png?revision=...` | 查看冻结图，确认后包含红框或蓝点 |
| `GET /v1/panel.png?revision=...` | 预览当前标记规则下、resize 和 JPEG 处理前的主视图。`native` 返回单图，`reference_panel` 返回拼接图。自动模式可附加 `&frame_index=0` 或 `&frame_index=1` 查看首帧或后续帧效果，预览不消耗首次预测 |
| `POST /v1/target/reset` | 传当前 `revision` 清除目标 |

冻结、确认或重置目标会返回新的 `revision`，后续操作使用最新值。预测可附带 `target_id` 指定已确认的 `revision`，防止其他操作者重选后继续使用旧目标。缺少目标返回 428，目标版本或模型不匹配返回 409，并发推理繁忙返回 503。处理这些状态后应重新采集观测。
