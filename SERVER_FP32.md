# 服务器原始 FP32 推理

服务器项目：`/mnt/data1/gzb/vla/aloha-vla-server`。
直接复用服务器训练环境 `../lingbot-vla-v2/.venv`，不安装或修改训练环境的依赖。
标准 HTTP 组件位于本仓库。

## 服务启动：在服务器执行

```bash
cd /mnt/data1/gzb/vla/aloha-vla-server
LINGBOT_GPU=0 bash serve_lingbot.sh \
  --checkpoint /mnt/data1/gzb/vla/lingbot-vla-v2/outputs/aloha_flip_pillow_all_v1_8gpu/checkpoints/global_step_6000/hf_ckpt \
  --precision fp32 \
  --num-steps 10 \
  --port 8000
```

相同默认设置的快捷入口：`LINGBOT_GPU=0 bash scripts/server_fp32.sh`。
看到 `ALOHA VLA READY http 127.0.0.1:8000` 后才开始接收请求；停止用 Ctrl+C。
`LINGBOT_GPU=7` 可选择物理第 8 张 GPU，进程内部仍使用 `cuda:0`。
启动前请确认所选显卡空闲；FP32 推理需约 25–30 GiB 或更多，具体实测见日志。

原始 6000 步权重含 1708 个 FP32 张量，无需复制或导出模型。
FP32 路径使用 eager 视觉注意力与 eager MoE，并关闭 TF32；避免原快速内核内部转为 BF16。
堆叠的 MoE 权重仅按专家拆成视图，数值不变。FP32 默认关闭 Torch 编译，减少首次启动等待。
该路径可能比原 BF16 快速内核更慢，应以真实图像回放及隧道往返耗时判断执行节奏。
2026-12-01 在服务器 RTX 5880 上实测：峰值 allocated 24.21 GiB，reserved 24.25 GiB；
完整 641 帧训练演示共 13 次 HTTP 请求全部通过，模型耗时中位数 1.365 秒，
服务器本机 HTTP 往返中位数 1.429 秒。该速度超过一个 50 帧动作块的 1 秒时长，
适合先做 FP32 精度对照，不能沿用原 BF16 服务的实时重规划节奏。
实机网络与机器人执行未测试；报告 `logs/fp32_server_validation_20261201.json`。
默认 assets 与 `aloha_flip_pillow_all_v1_8gpu` 匹配，归一化 SHA256：
`628a7411146114bbc34e00c0c0f9a6a7978b1786e93ef2dc217c3e43a16f2d57`。
不要把清洗版 v2 的归一化用于这份 v1 权重。切换新训练的检查点时，必须同步准备匹配的 assets。

本机 4090 的权重是 FP32 权重转出的 BF16 权重，并使用 BF16 推理；没有 INT8/INT4 量化。
仅把那份 BF16 权重改用 FP32 计算，不能恢复原始精度。因此这里直接选服务器原始训练权重。

## 服务器中转端口：机器人直接联网

机器人电脑 IP 为 `192.168.10.40`，直接连接推理服务器 `192.168.2.54`。
模型服务仍监听服务器的 `127.0.0.1:8000`；在服务器另一个终端启动透明 TCP 中转：

```bash
cd /mnt/data1/gzb/vla/aloha-vla-server
bash scripts/server_tunnel.sh
```

默认转发关系：
`机器人 192.168.10.40 → 服务器 192.168.2.54:18001 → 服务器 127.0.0.1:8000`。
仅允许机器人 IP 和服务器本机 IP 访问；不需要 SSH 到机器人或原本机中转。
中转只复制 TCP 字节，不修改标准 HTTP 请求、图像、状态或动作。
看到 `ALOHA RELAY READY 192.168.2.54:18001` 表示中转监听已启动；前台 Ctrl+C 停止。
环境变量 `PILLOW_ROBOT_IP`、`ALOHA_RELAY_BIND`、`ALOHA_RELAY_PORT`、`ALOHA_VLA_LOCAL_PORT`
可以分别覆盖机器人 IP、监听地址、中转端口、模型端口。

机器人客户端 endpoint 设置为 **`http://192.168.2.54:18001`**，不要使用机器人自己的 127.0.0.1。
机器人端可以先执行只读检查：`curl -fsS http://192.168.2.54:18001/v1/info`。
切换 FP32 后 model_id 会变化，需要客户端重新握手；若固定了旧 model_id，请更新。
本部署脚本不会启动机器人控制或执行动作。

## 仅使用录制数据测试

服务启动后，在服务器另开终端：

```bash
cd /mnt/data1/gzb/vla/aloha-vla-server
curl -fsS http://127.0.0.1:8000/v1/info
bash scripts/training_client.sh \
  --endpoint http://127.0.0.1:8000 \
  --dataset /mnt/data1/gzb/vla/lingbot-vla-v2/data/lerobot/local/aloha_flip_pillow_all_v1 \
  --episode 0 --frame 0 --expected-step 6000 \
  --prompt 'Flip the pillow so that the red-marked side faces up.' \
  --output-dir "$PWD/logs/training_replay/fp32_manual_01"
```

该测试只读取录制图像和关节数据，调用推理接口，不连接机器人执行器。
重复测试时换一个输出目录。
