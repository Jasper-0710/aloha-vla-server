#!/usr/bin/env bash
set -euo pipefail

server_port=${ACT_SERVER_PORT:-18865}
robot_port=${ACT_ROBOT_PORT:-8765}

usage() {
    cat <<'EOF'
用法
  run_act.sh server                             交互选择 checkpoint 并启动
  run_act.sh server --list                      列出 checkpoint
  run_act.sh server --checkpoint FILE           使用指定文件（含 last.ckpt）
  run_act.sh server --model-dir DIR             使用 DIR/best.ckpt
  run_act.sh tunnel [USER@HOST]                  建立反向 SSH 隧道
  run_act.sh client-command [probe|once|execute] 输出在机器人终端运行的命令

直接运行 run_act.sh 等同于 run_act.sh server。
server 可用 --checkpoint-root DIR 改扫描目录，默认扫描 Flash ALOHA 的 ckpts/wp_ws。
server 可用 --flash-root DIR 指定训练代码，--device DEVICE 指定设备（默认 cuda:0）。
默认端口为本机 18865、机器人 8765，可用 ACT_SERVER_PORT 和 ACT_ROBOT_PORT 覆盖。
隧道默认连接 robot@192.168.10.40，并使用已验证的 192.168.1.101 主机密钥记录。
EOF
}

fail() {
    printf 'run_act.sh: %s\n' "$*" >&2
    exit 2
}

validate_port() {
    [[ $2 =~ ^[1-9][0-9]{0,4}$ ]] && (( $2 <= 65535 )) || fail "$1 必须在 1–65535 之间"
}

run_server() {
    local server_root flash_root checkpoint_root='' checkpoint='' device=cuda:0
    local action='' list_only=0 index selection checkpoint_count
    local -a checkpoints=()
    server_root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
    flash_root=${ALOHA_FLASH_ROOT:-$server_root/../flash-aloha}

    while (( $# )); do
        case $1 in
            --help|-h) usage; return ;;
            --list) list_only=1; shift ;;
            --checkpoint|--model-dir|--checkpoint-root|--flash-root|--device)
                [[ -n ${2:-} && $2 != --* ]] || fail "$1 需要一个参数"
                case $1 in
                    --checkpoint|--model-dir)
                        [[ -z $action ]] || fail '只能指定一个 --checkpoint 或 --model-dir'
                        action=$1
                        checkpoint=$2
                        [[ $action == --checkpoint ]] || checkpoint=${checkpoint%/}/best.ckpt
                        ;;
                    --checkpoint-root) checkpoint_root=$2 ;;
                    --flash-root) flash_root=$2 ;;
                    --device) device=$2 ;;
                esac
                shift 2
                ;;
            *) fail "不支持的服务端参数 $1，查看 --help" ;;
        esac
    done

    if [[ -z $checkpoint ]]; then
        checkpoint_root=${checkpoint_root:-${flash_root%/}/ckpts/wp_ws}
        [[ -d $checkpoint_root ]] || fail "找不到权重目录 $checkpoint_root，使用 --checkpoint-root 或 --checkpoint 指定"
        checkpoint_root=$(cd -- "$checkpoint_root" && pwd -P)
        mapfile -d '' -t checkpoints < <(find "$checkpoint_root" -xtype f -name '*.ckpt' -print0 | LC_ALL=C sort -z)
        checkpoint_count=${#checkpoints[@]}
        (( checkpoint_count )) || fail "目录中没有 .ckpt 文件 $checkpoint_root"
        printf 'ACT checkpoint 目录 %s\n' "$checkpoint_root"
        for index in "${!checkpoints[@]}"; do
            printf '%2d) %q\n' "$((index + 1))" "${checkpoints[index]#"$checkpoint_root"/}"
        done
        (( ! list_only )) || return 0
        read -r -p '输入 checkpoint 编号并回车：' selection || fail '没有选择 checkpoint，可用 --checkpoint 直接指定'
        if [[ ! $selection =~ ^[1-9][0-9]*$ ]] || (( ${#selection} > ${#checkpoint_count} || selection > checkpoint_count )); then
            fail 'checkpoint 编号超出范围'
        fi
        checkpoint=${checkpoints[selection - 1]}
    elif (( list_only )); then
        fail '--list 不能和 --checkpoint 或 --model-dir 一起使用'
    fi

    [[ -f $checkpoint && -r $checkpoint ]] || fail "找不到或无法读取 checkpoint $checkpoint"
    validate_port ACT_SERVER_PORT "$server_port"
    printf '启动 ACT TCP 127.0.0.1:%s，checkpoint %s\n' "$server_port" "$checkpoint"
    exec bash "$server_root/serve.sh" --backend act-tcp --port "$server_port" \
        --checkpoint "$checkpoint" --flash-root "$flash_root" --device "$device"
}

open_tunnel() {
    (( $# <= 1 )) || fail 'tunnel 只接受一个 USER@HOST'
    validate_port ACT_SERVER_PORT "$server_port"
    validate_port ACT_ROBOT_PORT "$robot_port"
    local target=${1:-robot@192.168.10.40}
    local -a options=(-NT -o ExitOnForwardFailure=yes)
    if [[ $target == robot@192.168.10.40 ]]; then
        options+=(-o HostKeyAlias=192.168.1.101 -o HostKeyAlgorithms=ssh-ed25519 -o StrictHostKeyChecking=yes)
    fi
    printf 'SSH 隧道 %s 127.0.0.1:%s → 本机 127.0.0.1:%s\n' "$target" "$robot_port" "$server_port"
    exec ssh "${options[@]}" -R "127.0.0.1:$robot_port:127.0.0.1:$server_port" -- "$target"
}

print_client_command() {
    (( $# <= 1 )) || fail 'client-command 只接受一种模式'
    validate_port ACT_ROBOT_PORT "$robot_port"
    local -a flags
    case ${1:-probe} in
        probe) flags=(--probe) ;;
        once) flags=(--once) ;;
        execute) flags=(--execute --alignment-speed 0.2 --max-observation-age 1.0 --rate-limit-arms --rate-limit-grippers) ;;
        *) fail 'client-command 模式必须是 probe、once 或 execute' ;;
    esac
    printf '%s \\\n' 'bash /home/robot/Desktop/code/aloha_vla_client/run.sh'
    printf '  --backend act-tcp --endpoint tcp://127.0.0.1:%s \\\n' "$robot_port"
    printf '  --act-image-transport prepared'
    printf ' %q' "${flags[@]}"
    printf '\n'
}

case ${1:-server} in
    server) if (( $# )); then shift; fi; run_server "$@" ;;
    tunnel) shift; open_tunnel "$@" ;;
    client-command) shift; print_client_command "$@" ;;
    --help|-h) usage ;;
    *) fail "不支持的命令 $1，查看 --help" ;;
esac
