"""Print AprilTag position and bearing relative to the robot."""

import argparse
import math
import sys

import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.utilities import remove_ros_args
from tf2_msgs.msg import TFMessage


CAMERA_FRAME = "camera_frame"
# HW2 mount is level and points straight ahead.
CAMERA_FORWARD_M = 0.090
CAMERA_HEIGHT_M = 0.120


def robot_coordinates(optical_x, optical_y, optical_z):
    """Convert camera right/down/forward to robot forward/left/up."""
    return optical_z + CAMERA_FORWARD_M, -optical_x, CAMERA_HEIGHT_M - optical_y


class AprilTagDistanceCheck(Node):
    def __init__(self, camera_frame, tag_id, true_range):
        super().__init__("apriltag_distance_check")
        self.camera_frame = camera_frame
        self.tag_frame = None if tag_id is None else f"tag_{tag_id}"
        self.true_range = true_range
        self.subscription = self.create_subscription(
            TFMessage, "/tf", self.on_tf, qos_profile_sensor_data
        )
        self.get_logger().info(f"Waiting for {camera_frame} -> tag_* on /tf")

    def on_tf(self, message):
        for item in message.transforms:
            frame = item.child_frame_id
            if item.header.frame_id != self.camera_frame or not frame.startswith("tag_"):
                continue
            if self.tag_frame is not None and frame != self.tag_frame:
                continue

            point = item.transform.translation
            if point.z <= 0 or not all(
                math.isfinite(value) for value in (point.x, point.y, point.z)
            ):
                continue

            x, y, z = robot_coordinates(point.x, point.y, point.z)
            planar_range = math.hypot(x, y)
            bearing = math.degrees(math.atan2(y, x))
            stamp = item.header.stamp
            line = (
                f"t={stamp.sec}.{stamp.nanosec:09d} | {frame} | "
                f"x={x:+.4f} m | y={y:+.4f} m | z={z:+.4f} m | "
                f"planar range={planar_range:.4f} m | bearing={bearing:+.2f} deg"
            )
            if self.true_range is not None:
                camera_range = math.hypot(point.x, point.y, point.z)
                line += f" | camera 3D error={100 * (camera_range - self.true_range):+.1f} cm"
            print(line, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag-id", type=int, help="Only print this numeric tag ID")
    parser.add_argument("--camera-frame", default=CAMERA_FRAME)
    parser.add_argument("--true-range", type=float, metavar="METERS",
                        help="Tape-measured 3D distance from camera to tag center")
    args = parser.parse_args(remove_ros_args(args=sys.argv)[1:])
    if args.true_range is not None:
        if args.tag_id is None:
            parser.error("--true-range requires --tag-id")
        if not math.isfinite(args.true_range) or args.true_range <= 0:
            parser.error("--true-range must be a finite positive distance")

    rclpy.init(args=sys.argv)
    node = AprilTagDistanceCheck(args.camera_frame, args.tag_id, args.true_range)
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
