#!/usr/bin/env bash
# One-shot register snapshot. No client launch, servo writes or control topics.
set -euo pipefail
if [[ $# -gt 1 ]]; then echo '用法  recap_check.sh [--local]' >&2; exit 2; fi
case "${1:-}" in
  '') runner=(ssh -T -o StrictHostKeyChecking=yes -o ConnectTimeout=5 -o ClearAllForwardings=yes -- "${PILLOW_ROBOT_SSH:-robot@192.168.3.51}") ;;
  --local) runner=(bash -c) ;;
  --help|-h)
    echo '工作站执行 recap_check.sh，机器人本机执行 recap_check.sh --local。仅在停止运动后检查。'
    echo '只读检查主从臂力矩和硬件错误，以及主臂位置范围。0 表示未见异常，3 表示有项目需现场核对，其他非零值表示检查未完成。'
    exit 0 ;;
  *) echo '用法  recap_check.sh [--local]' >&2; exit 2 ;;
esac
"${runner[@]}" 'source /opt/ros/noetic/setup.bash && source /home/robot/interbotix_ws/devel/setup.bash && exec timeout 16 /home/robot/miniconda3/envs/aloha-pillow/bin/python -B -' <<'PY'
import sys
import time
import rosgraph
import rospy
from interbotix_xs_msgs.srv import RegisterValues, RobotInfo


ARMS = {'master_left': '左主臂', 'master_right': '右主臂', 'puppet_left': '左从臂', 'puppet_right': '右从臂'}
JOINTS = ('waist', 'shoulder', 'elbow', 'forearm_roll', 'wrist_angle', 'wrist_rotate')


def snapshot():
    rospy.init_node('recap_readonly_check', anonymous=True, disable_rosout=True)
    pubs = rosgraph.Master(rospy.get_name()).getSystemState()[0]
    if any(nodes and topic.startswith(tuple('/' + arm + '/commands/' for arm in ARMS)) for topic, nodes in pubs):
        raise RuntimeError('检测到机械臂命令发布者，请在退出运动控制后再复查。')
    issues = []
    print(time.strftime('%Y-%m-%d %H:%M:%S %Z'), '· 只读快照 · 位置单位为编码器计数', flush=True)
    for arm, label in ARMS.items():
        prefix = '/' + arm + '/'
        for service in ('get_robot_info', 'get_motor_registers'):
            rospy.wait_for_service(prefix + service, timeout=2.)
        info = rospy.ServiceProxy(prefix + 'get_robot_info', RobotInfo)
        names = tuple(info('group', 'arm').joint_names)
        if names != JOINTS:
            raise ValueError(f'{label}关节顺序不匹配，无法解释读数 {names}')
        read = rospy.ServiceProxy(prefix + 'get_motor_registers', RegisterValues)
        for kind, group, joints in [('group', 'arm', names), ('single', 'gripper', ('gripper',))]:
            bank = label if group == 'arm' else label + '夹爪'

            def reg(name):
                data = list(read(kind, group, name, 0).values)
                if len(data) != len(joints) or any(type(v) is not int for v in data):
                    raise ValueError(f'{bank} {name} 读数无效')
                return data

            power = reg('Torque_Enable')
            errors = reg('Hardware_Error_Status')
            if any(t not in (0, 1) for t in power):
                raise ValueError(f'{bank} 力矩反馈无效')
            off = [name for name, value in zip(joints, power) if not value]
            if off:
                issues.append(bank + ('力矩已关闭' if not any(power) else '未启用力矩 ' + ', '.join(off)))
            print(f'{bank}  力矩开启 {sum(power)}/{len(power)}  硬件错误 {sum(e != 0 for e in errors)}')
            for name, code in zip(joints, errors):
                if code:
                    issues.append(f'{bank}/{name} 硬件错误码 {code}')
            if arm.startswith('master_'):
                modes = reg('Operating_Mode')
                lo, hi = reg('Min_Position_Limit'), reg('Max_Position_Limit')
                positions = reg('Present_Position')
                for name, mode, bottom, top, q in zip(joints, modes, lo, hi, positions):
                    if mode != 3 or not 0 <= bottom < top <= 4095:
                        raise ValueError(f'{bank}/{name} 模式或限位配置与主臂驱动不符')
                    if not bottom <= q <= top:
                        issues.append(f'{bank}/{name} 位置 {q}，允许范围 [{bottom}, {top}]')
    if issues:
        print('需现场核对，请保持支撑，勿用初始化尝试恢复力矩。')
        for issue in issues:
            print('  - ' + issue)
        return 3
    print('本次读数未见上述异常。未检查碰撞、工作区、负载或接管能力。')
    return 0


try:
    sys.exit(snapshot())
except Exception as exc:
    print(f'检查未完成 · {exc}', file=sys.stderr)
    sys.exit(1)
PY
