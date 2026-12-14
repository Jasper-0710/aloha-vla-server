"""Deployment declarations only; never apply capture or motor configuration."""
import json
from pathlib import Path

from .dependencies import PROJECT
from .model import CAMERAS
from .robot import JOINTS
from .ros_camera import ROS_TOPICS

DEFAULT_SITE = PROJECT / 'config/robot.json'


def load_site(path=DEFAULT_SITE, *, execute=False):
    site = json.loads(Path(path).expanduser().read_text())
    if site.get('schema_version') != 1 or site.get('task') != 'flip_the_pillow':
        raise ValueError('Unknown robot site declaration')
    if site.get('camera_source', 'ros') not in ('ros', 'shared'):
        raise ValueError('camera_source must be ros or shared')
    topics = site.get('camera_ros_topics', ROS_TOPICS)
    if (set(topics) != set(CAMERAS) or len(set(topics.values())) != 3
            or any(not isinstance(t, str) or not t.startswith('/') or t == '/' for t in topics.values())):
        raise ValueError('Declare exactly three distinct absolute ROS camera topics')
    mapping = site.get('camera_cache_mapping', {})
    if set(mapping) != set(CAMERAS) or len(set(mapping.values())) != 3:
        raise ValueError('Declare exactly three distinct camera cache sources')
    for name in mapping.values():
        if not isinstance(name, str) or not name.startswith('video_') or '/' in name or len(name) <= 6:
            raise ValueError('Camera cache names must use the original video_<name> convention')
    if site.get('native_image_shape') != [480, 640, 3] or site.get('shared_source_color') != 'BGR':
        raise ValueError('The original camera-server cache must expose native BGR 480x640x3')
    if site.get('joint_order_per_arm') != list(JOINTS):
        raise ValueError('Unexpected live joint order')
    if execute and not (site.get('physical_camera_mapping_verified') is True
                        and site.get('state_action_mapping_verified') is True):
        raise RuntimeError('Execution blocked: this site has not verified physical camera identity and '
                           'state/action units against the recording. Complete the README prerequisites; '
                           'the current file deliberately records both as unverified.')
    return site
