"""Broadcast the ROS map correction from time-matched visual and odometry poses."""

from collections import deque
from threading import Lock

import numpy as np
from scipy.spatial.transform import Rotation

from geometry_msgs.msg import Transform, TransformStamped
from rclpy.clock import JumpThreshold
from rclpy.duration import Duration
from rclpy.time import Time
from std_msgs.msg import Header
from tf2_ros import Buffer, TransformBroadcaster, TransformException, TransformListener


class MapOdomPublisher:
    def __init__(self, node, config):
        self._odom_frame = config.get("odom_frame", "odom")
        rate_hz = float(config.get("publish_rate_hz", 20.0))
        max_age_sec = float(config.get("max_pose_age_sec", 3.0))
        if not np.isfinite([rate_hz, max_age_sec]).all() or min(rate_hz, max_age_sec) <= 0:
            raise ValueError(
                "ROS_tf publish_rate_hz and max_pose_age_sec must be positive and finite"
            )
        if (
            not isinstance(self._odom_frame, str)
            or not self._odom_frame
            or self._odom_frame == "map"
            or self._odom_frame.startswith("/")
        ):
            raise ValueError("ROS_tf.odom_frame must be a TF frame distinct from map")

        self._clock = node.get_clock()
        self._logger = node.get_logger()
        self._max_age = Duration(seconds=max_age_sec)
        self._buffer = Buffer(cache_time=Duration(seconds=max(10.0, max_age_sec)))
        self._listener = TransformListener(self._buffer, node)
        self._broadcaster = TransformBroadcaster(node)
        self._lock = Lock()
        # TF can arrive after a tracked frame over the bridge. Keep a bounded
        # queue so another frame can be matched while waiting for newer TF.
        self._pending = deque(maxlen=64)
        self._correction = None
        self._clock_jump = self._clock.create_jump_callback(
            JumpThreshold(min_forward=None, min_backward=Duration(nanoseconds=-1)),
            post_callback=self._on_clock_jump,
        )
        self._timer = node.create_timer(1.0 / rate_hz, self._publish)

    def update(self, image_header, map_from_camera):
        stamp = Time.from_msg(image_header.stamp)
        if not image_header.frame_id or not stamp.nanoseconds:
            self._logger.warn(
                "map -> odom requires an RGB frame_id and stamp", throttle_duration_sec=5.0
            )
            return
        if not np.isfinite(map_from_camera).all():
            return
        now = self._clock.now()
        offset_ns = abs(now.nanoseconds - stamp.nanoseconds)
        if now.nanoseconds and offset_ns > self._max_age.nanoseconds:
            self._logger.warn(
                "RGB pose time is outside max_pose_age_sec; check tracking latency and use_sim_time",
                throttle_duration_sec=5.0,
            )
            return
        with self._lock:
            self._pending.append((stamp, image_header.frame_id, map_from_camera))

    def clear(self):
        with self._lock:
            self._pending.clear()
            self._correction = None

    def close(self):
        self._clock_jump.unregister()

    def _on_clock_jump(self, _jump):
        self.clear()
        self._buffer.clear()

    def _publish(self):
        now = self._clock.now()
        if not now.nanoseconds:
            return
        with self._lock:
            if self._correction is not None and now - self._correction[0] > self._max_age:
                self._correction = None
            while self._pending and now - self._pending[0][0] > self._max_age:
                self._pending.popleft()

            lookup_error = None
            for stamp, camera_frame, map_from_camera in reversed(self._pending):
                if stamp > now or now - stamp > self._max_age:
                    continue
                if self._correction is not None and stamp <= self._correction[0]:
                    continue
                try:
                    odom_from_camera = self._buffer.lookup_transform(
                        self._odom_frame, camera_frame, stamp
                    )
                except TransformException as error:
                    lookup_error = error
                    continue

                observed = odom_from_camera.transform
                odom_from_camera_matrix = np.eye(4)
                q = observed.rotation
                odom_from_camera_matrix[:3, :3] = Rotation.from_quat(
                    [q.x, q.y, q.z, q.w]
                ).as_matrix()
                p = observed.translation
                odom_from_camera_matrix[:3, 3] = [p.x, p.y, p.z]
                map_from_odom = map_from_camera @ np.linalg.inv(odom_from_camera_matrix)
                transform = Transform()
                p = transform.translation
                p.x, p.y, p.z = map_from_odom[:3, 3].tolist()
                q = transform.rotation
                q.x, q.y, q.z, q.w = Rotation.from_matrix(map_from_odom[:3, :3]).as_quat().tolist()
                self._correction = (stamp, transform)
                while self._pending and self._pending[0][0] <= stamp:
                    self._pending.popleft()
                break

            if self._correction is None:
                if lookup_error is not None:
                    self._logger.warn(
                        f"Waiting for {self._odom_frame} -> RGB camera TF at image time: {lookup_error}",
                        throttle_duration_sec=5.0,
                    )
                return

            self._broadcaster.sendTransform(
                TransformStamped(
                    header=Header(stamp=now.to_msg(), frame_id="map"),
                    child_frame_id=self._odom_frame,
                    transform=self._correction[1],
                )
            )
