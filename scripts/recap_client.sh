#!/usr/bin/env bash
# Run on the workstation. One SSH session owns the UI, model tunnel(s), and robot terminal.
set -euo pipefail
robot=${PILLOW_ROBOT_SSH:-robot@192.168.3.51}
port=${ALOHA_VLA_LOCAL_PORT:-8000}
root=/home/robot/Desktop/code/aloha_vla_client
client=("$root/recap.sh")
reuse=0
place=''
while (($#)); do
    case "$1" in
        --help|-h)
            cat <<'HELP'
用法  recap_client.sh [--execute] [--task release] [--max-duration 30] [--place-port 8001 | --reuse-tunnel]
默认可以预览、录制、提交目标，禁用运动。连接本机模型 8000，浏览器打开 http://127.0.0.1:8766/
--execute        允许现场操作，等待 I 初始化
--task ID        单服务默认根据模型选择 pickup 或 release，也可指定配置文件中的任务
--entry-max-delta RAD  指定本次客户端允许的起点和段间偏差（默认 0.15 rad）
--max-duration SEC     单轮自动运行的时间上限（默认 15 秒，含推理等待）
--place-port N   同时转发本机放置模型端口，使用机器人双服务预设
--reuse-tunnel   机器人已有 18000 模型隧道时使用，只建立网页转发
--tasks-file P   指定机器人上的任务配置文件
--record-dir P   指定机器人上的录制目录
--no-trace       关闭诊断日志，手动录制仍可用
可设置 PILLOW_ROBOT_SSH 和 ALOHA_VLA_LOCAL_PORT。按 Q 退出，SSH 隧道随之关闭。
HELP
            exit 0 ;;
        --execute|--no-trace) client+=("$1") ;;
        --task|--tasks-file|--record-dir|--entry-max-delta|--max-duration)
            client+=("$1" "${2:?缺少参数值}")
            shift ;;
        --place-port) place=${2:?缺少放置端口}; shift ;;
        --reuse-tunnel) reuse=1 ;;
        *) echo "未知参数 $1，请查看 --help" >&2; exit 2 ;;
    esac
    shift
done
for value in "$port" "${place:-8001}"; do
    if ! [[ "$value" =~ ^[1-9][0-9]{0,4}$ ]] || (( value > 65535 )); then
        echo '模型端口必须是 1 到 65535 的整数' >&2
        exit 2
    fi
done
forward=(-L 127.0.0.1:8766:127.0.0.1:8766)
if (( ! reuse )); then
    forward+=(-R "127.0.0.1:18000:127.0.0.1:$port")
fi
if [[ -n $place ]]; then
    if (( reuse )) || [[ " ${client[*]} " == *' --tasks-file '* ]]; then
        echo '--place-port 已选用双服务预设，请勿与 --reuse-tunnel 或 --tasks-file 一起使用' >&2
        exit 2
    fi
    forward+=(-R "127.0.0.1:18001:127.0.0.1:$place")
    client+=(--tasks-file "$root/recap_tasks.example.json")
fi
printf -v remote_command '%q ' "${client[@]}"
printf '机器人 %s  ·  现场控制台 http://127.0.0.1:8766/  ·  Q 退出\n' "$robot"
printf 'LingBot 引导任务可在实时顶视图拖框抓取或点击放置，X 清除目标。\n'
exec ssh -t -o ControlPath=none -o ExitOnForwardFailure=yes -o ServerAliveInterval=5 \
    -o ServerAliveCountMax=2 "${forward[@]}" "$robot" "exec $remote_command"
