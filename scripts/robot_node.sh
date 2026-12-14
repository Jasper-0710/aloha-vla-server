#!/usr/bin/env bash
set -eo pipefail
# catkin setup scripts inspect positional parameters; keep node flags out of them.
pillow_node_args=("$@")
set --
source /opt/ros/noetic/setup.bash
source /home/robot/interbotix_ws/devel/setup.bash
set -u
pillow_project="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$pillow_project"
exec "${PILLOW_ROBOT_PYTHON:-/home/robot/miniconda3/envs/aloha-pillow/bin/python}" -m lingbot_pillow_inference.node "${pillow_node_args[@]}"
