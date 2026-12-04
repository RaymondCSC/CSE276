#!/usr/bin/env python3
"""CSE276A HW2: measure -> short movement -> stop -> measure again.

Place beside robot_control/robot_control/waypoint_controller.py.
Run with python3 (no setup.py change needed):
    python3 hw2_waypoint_controller.py          # localization only; no motor output
    python3 hw2_waypoint_controller.py --drive  # run the four homework waypoints

Keep your camera, apriltag_ros, and motor_control nodes running separately.
Do not run HW1 or keyboard_control at the same time as this controller.

Uses the repo's motor_commands Float32MultiArray [left, right] interface.
Uses apriltag_ros /tf poses, NOT the detection array (which has no pose).
The detector must use pose_estimation_method: pnp and calibrated RECTIFIED images.

World: x/y along floor, z up; yaw 0 faces +x, +90 degrees faces +y.
Robot origin: floor point below the centre of rotation; x forward, y left, z up.
Camera optical: x right, y down, z forward (even if named camera_frame).
Tags: mount vertically, upright relative to their canonical printed orientation.
The pnp tag axes are x right, y up, z OUT of the printed face.

CSV files and trajectory.png go in hw2_logs/<timestamp>/ under the working directory.
The graph is saved at each waypoint and on normal exit / Ctrl+C, without a screen.
When tags are lost in --drive mode, rotate until a mapped tag is found.
Ctrl+C stops the robot. Localization-only mode never rotates the robot.
Errors in waypoint_errors.csv are ESTIMATED tracking errors, not ground truth.
Measure actual errors at floor markers separately for the report.
"""

import argparse
import csv
import math
import time
from collections import deque
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # Save PNG files on the robot without a display.
import matplotlib.pyplot as plt
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.signals import SignalHandlerOptions
from std_msgs.msg import Float32MultiArray
from tf2_msgs.msg import TFMessage


# ==================== EDIT THESE SETTINGS ====================
# Each dictionary key is the ID encoded in the printed tag, not its position.
# Value: (world_x_m, world_y_m, tag_centre_height_m, facing_degrees).
# Facing = direction the printed face points OUT toward the room:
#   0 -> +world x; 90 -> +world y; 180 -> -world x; -90 -> -world y.
# Example ONLY: 0: (2.0, 0.0, 0.25, 180.0)
# means a tag centred at (2,0,0.25), facing back toward -x.
# Replace all None values with YOUR measurements. Do not copy example positions.
LANDMARKS = {
    0: (1.5, 0, 0.11, 180),
    1: (1.0, 2.5, 0.11, -90),
    2: (0.0, 2.0, 0.11, 0),
    3: (-0.25, -0.5, 0.11, 90)
}

# Position of the camera optical centre relative to the ROBOT origin, metres.
# Example only: (0.10, 0.0, 0.20) = 10 cm forward, centred, 20 cm above floor.
CAMERA_XYZ = (0.097, 0.0, 0.12)
# Mount angles in degrees: roll around forward, pitch around left, yaw around up.
# Zero = a level, forward-facing camera. Positive pitch tilts it DOWN.
CAMERA_RPY_DEG = (0.0, 0.0, 0.0)
CAMERA_FRAME = "camera_frame"
# Add a fourth ID to LANDMARKS if wanted; names are generated automatically.
TAG_FRAMES = {tag_id: f"tag_{tag_id}" for tag_id in LANDMARKS}

# Positions in metres; final robot heading in radians. Includes the start pose.
WAYPOINTS = [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0),
             (1.0, 2.0, math.pi), (0.0, 0.0, 0.0)]

# Your HW1 values. Re-measure if you change the motor command amplitudes.
FORWARD_LEFT_COMMAND = 0.43
FORWARD_RIGHT_COMMAND = 0.40
FORWARD_SPEED = 0.54       # m/s; only predicts duration of ONE short pulse
TURN_COMMAND = 0.50
TURN_RATE = 4.20          # rad/s; positive turn sends [-command, +command]

MAX_FORWARD_STEP = 0.08   # at most 8 cm before measuring again
MAX_TURN_STEP = math.radians(15)
POSITION_TOLERANCE = 0.06
HEADING_TOLERANCE = math.radians(8)
DRIVE_HEADING_TOLERANCE = math.radians(12)
SETTLE_SECONDS = 0.25     # let wheels stop before collecting new camera frames
MAX_IMAGE_AGE = 0.50      # stale camera/TF poses cannot authorize movement
SEARCH_COMMAND = 0.20    # slow spin: [-0.20, +0.20]; increase if wheels stall
SEARCH_WAIT = 1.0        # allow new images to arrive before starting a search
SAMPLE_COUNT = 5          # five FRAMES of a visible tag, NOT five different tags
MAX_POSITION_SPREAD = 0.08
MAX_HEADING_SPREAD = math.radians(12)
MAX_TAG_DISTANCE = 4.0
# =============================================================


def wrap(angle):
    """Shortest signed angular difference, in [-pi, pi]."""
    return math.atan2(math.sin(angle), math.cos(angle))


def rotation(roll, pitch, yaw):
    """Rotation Rz(yaw) @ Ry(pitch) @ Rx(roll), angles in radians."""
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    return np.array([[cy*cp, cy*sp*sr-sy*cr, cy*sp*cr+sy*sr],
                     [sy*cp, sy*sp*sr+cy*cr, sy*sp*cr-cy*sr],
                     [-sp, cp*sr, cp*cr]])


def transform(R, xyz):
    """T_A_B converts coordinates expressed in B into coordinates in A."""
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, xyz
    return T


def inverse(T):
    R = T[:3, :3].T
    return transform(R, -R @ T[:3, 3])


def tag_in_world(values):
    x, y, z, facing_deg = values
    a = math.radians(facing_deg)
    # Columns = tag's right, up and outward axes, expressed in world coordinates.
    R = np.array([[-math.sin(a), 0, math.cos(a)],
                  [math.cos(a), 0, math.sin(a)], [0, 1, 0]])
    return transform(R, (x, y, z))


def camera_in_robot():
    # Optical right -> robot right; optical down -> robot down; forward -> forward.
    optical_to_forward = np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]])
    mount = rotation(*map(math.radians, CAMERA_RPY_DEG))
    return transform(mount @ optical_to_forward, CAMERA_XYZ)


def from_ros_transform(t):
    q = t.rotation
    v = np.array([q.x, q.y, q.z, q.w], dtype=float)
    norm = np.linalg.norm(v)
    if not np.isfinite(norm) or norm < 1e-8:
        raise ValueError("Invalid quaternion")
    x, y, z, w = v / norm
    R = np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
                  [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
                  [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])
    p = t.translation
    return transform(R, (p.x, p.y, p.z))


def planar_pose(T):
    return np.array([T[0, 3], T[1, 3], math.atan2(T[1, 0], T[0, 0])])


def stable_pose(samples):
    """Median rejects occasional outliers; unwrap angles around first sample."""
    poses = np.array(samples)
    a0 = poses[0, 2]
    angles = np.array([a0 + wrap(a-a0) for a in poses[:, 2]])
    result = np.array([np.median(poses[:, 0]), np.median(poses[:, 1]),
                       wrap(float(np.median(angles)))])
    xy_error = np.linalg.norm(poses[:, :2] - result[:2], axis=1)
    yaw_error = np.array([abs(wrap(a-result[2])) for a in poses[:, 2]])
    # Require at least 4/5 frames to agree before commanding any movement.
    good = (xy_error <= MAX_POSITION_SPREAD) & (yaw_error <= MAX_HEADING_SPREAD)
    return result if np.count_nonzero(good) >= len(samples)-1 else None


def next_action(pose, target):
    """Turn toward target; advance a little; at target, match final heading."""
    x, y, yaw = pose
    gx, gy, gyaw = target
    distance = math.hypot(gx-x, gy-y)
    if distance > POSITION_TOLERANCE:
        error = wrap(math.atan2(gy-y, gx-x)-yaw)
        if abs(error) > DRIVE_HEADING_TOLERANCE:
            return "turn", math.copysign(min(abs(error)*0.6, MAX_TURN_STEP), error)
        return "forward", min(distance*0.5, MAX_FORWARD_STEP)
    error = wrap(gyaw-yaw)
    if abs(error) > HEADING_TOLERANCE:
        return "turn", math.copysign(min(abs(error)*0.6, MAX_TURN_STEP), error)
    return "arrived", 0.0


def validate_config():
    for tag_id, values in LANDMARKS.items():
        if values is None or len(values) != 4 or not np.isfinite(values).all():
            raise ValueError(f"Fill LANDMARKS[{tag_id}] with (x, y, height, facing_deg)")
    if CAMERA_XYZ is None or len(CAMERA_XYZ) != 3 or not np.isfinite(CAMERA_XYZ).all():
        raise ValueError("Fill CAMERA_XYZ with your camera position on the robot")
    if not np.isfinite(CAMERA_RPY_DEG).all() or len(CAMERA_RPY_DEG) != 3:
        raise ValueError("CAMERA_RPY_DEG must contain three finite angles")
    if set(TAG_FRAMES) != set(LANDMARKS) or len(set(TAG_FRAMES.values())) != len(TAG_FRAMES):
        raise ValueError("Each landmark needs a distinct TAG_FRAMES name")
    values = [FORWARD_SPEED, TURN_RATE, FORWARD_LEFT_COMMAND,
              FORWARD_RIGHT_COMMAND, TURN_COMMAND, SEARCH_COMMAND]
    if not all(math.isfinite(v) and v > 0 for v in values) or max(values[2:]) > 0.5:
        raise ValueError("Invalid HW1 calibration; motor amplitudes must be <= 0.5")
    if not WAYPOINTS or not np.isfinite(np.array(WAYPOINTS)).all():
        raise ValueError("Waypoints must contain finite x, y, yaw values")


class Robot(Node):
    def __init__(self, drive):
        super().__init__("hw2_waypoint_controller")
        self.drive = drive
        self.publisher = self.create_publisher(Float32MultiArray, "motor_commands", 10)
        self.subscription = self.create_subscription(
            TFMessage, "/tf", self.on_tf, qos_profile_sensor_data)
        self.world_tags = {TAG_FRAMES[i]: tag_in_world(p) for i, p in LANDMARKS.items()}
        self.T_camera_robot = inverse(camera_in_robot())
        self.samples = deque(maxlen=SAMPLE_COUNT)
        self.collect_after = float("inf")
        self.last_stamp = -float("inf")
        self.last_received = -float("inf")
        self.latest = None
        self.current_waypoint = 0
        self.phase = "waiting"
        self.start = time.monotonic()
        self.files = []
        folder = Path("hw2_logs") / time.strftime("%Y%m%d_%H%M%S")
        folder.mkdir(parents=True, exist_ok=False)
        self.folder = folder
        self.trajectory = self.open_csv(folder / "trajectory.csv", [
            "elapsed_s", "image_stamp_s", "x_m", "y_m", "yaw_rad", "tag_frame",
            "pose_age_s", "fresh", "waypoint", "phase"])
        self.errors = self.open_csv(folder / "waypoint_errors.csv", [
            "waypoint", "elapsed_s", "target_x", "target_y", "target_yaw",
            "estimated_x", "estimated_y", "estimated_yaw",
            "estimated_position_error_m", "estimated_heading_error_rad"])
        self.timer = self.create_timer(0.5, self.log_trajectory)
        self.get_logger().info(f"Logs: {folder.resolve()}")

    def open_csv(self, path, header):
        f = path.open("w", newline="", buffering=1)
        self.files.append(f)
        writer = csv.writer(f)
        writer.writerow(header)
        return writer

    def ros_seconds(self):
        return self.get_clock().now().nanoseconds / 1e9

    def on_tf(self, msg):
        """Convert one fresh camera observation to robot pose in the world."""
        candidates = []
        now = self.ros_seconds()
        for item in msg.transforms:
            if item.child_frame_id not in self.world_tags or item.header.frame_id != CAMERA_FRAME:
                continue
            stamp = item.header.stamp.sec + item.header.stamp.nanosec / 1e9
            if stamp <= self.last_stamp or not 0 <= now-stamp <= MAX_IMAGE_AGE:
                continue
            try:
                T_camera_tag = from_ros_transform(item.transform)
            except ValueError:
                continue
            distance = np.linalg.norm(T_camera_tag[:3, 3])
            if not np.isfinite(T_camera_tag).all() or not 0.05 < distance < MAX_TAG_DISTANCE:
                continue
            if T_camera_tag[2, 3] <= 0:
                continue
            # world<-robot = world<-tag @ tag<-camera @ camera<-robot
            T_world_robot = (self.world_tags[item.child_frame_id]
                             @ inverse(T_camera_tag) @ self.T_camera_robot)
            # A floor robot should have z near zero and its up axis near world up.
            if abs(T_world_robot[2, 3]) > 0.20 or T_world_robot[2, 2] < math.cos(math.radians(25)):
                continue
            candidates.append((stamp, distance, planar_pose(T_world_robot), item.child_frame_id))
        if not candidates:
            return
        # Prefer newest frame, then nearest visible tag. No requirement to see all 3.
        stamp, _, pose, frame = sorted(candidates, key=lambda c: (-c[0], c[1]))[0]
        self.last_stamp, self.last_received = stamp, time.monotonic()
        self.latest = (pose, frame)
        if stamp > self.collect_after:
            self.samples.append(pose)

    def fresh(self):
        return (self.latest is not None
                and 0 <= self.ros_seconds()-self.last_stamp <= MAX_IMAGE_AGE
                and time.monotonic()-self.last_received <= MAX_IMAGE_AGE)

    def send(self, left=0.0, right=0.0):
        if self.drive:
            message = Float32MultiArray()
            message.data = [float(left), float(right)]
            self.publisher.publish(message)

    def stop(self):
        """Repeated zero commands cover the motor driver's 20 Hz send loop."""
        self.phase = "settling"
        end = time.monotonic() + SETTLE_SECONDS
        while rclpy.ok() and time.monotonic() < end:
            self.send()
            rclpy.spin_once(self, timeout_sec=0.01)

    def search_for_tag(self):
        """Turn in place until a fresh, valid mapped tag pose arrives."""
        self.phase = "searching"
        self.collect_after = float("inf")  # Never average frames taken while spinning.
        self.samples.clear()
        self.get_logger().info("Searching for a tag; Ctrl+C to stop.")
        try:
            while rclpy.ok() and not self.fresh():
                self.send(-SEARCH_COMMAND, SEARCH_COMMAND)
                rclpy.spin_once(self, timeout_sec=0.02)
        finally:
            self.stop()

    def measure(self):
        """Stop, then collect five new camera frames; search if no tag is visible."""
        self.stop()
        self.phase = "measuring"
        self.samples.clear()
        self.collect_after = self.ros_seconds()
        wait_started = time.monotonic()
        while rclpy.ok():
            self.send()
            rclpy.spin_once(self, timeout_sec=0.02)
            if len(self.samples) == SAMPLE_COUNT and self.fresh():
                pose = stable_pose(list(self.samples))
                if pose is not None:
                    self.collect_after = float("inf")
                    return pose
            if not self.fresh():
                self.samples.clear()
                if self.drive and time.monotonic()-wait_started >= SEARCH_WAIT:
                    self.search_for_tag()
                    # Search stopped the wheels. Discard ALL pre-stop observations.
                    self.phase = "measuring"
                    self.samples.clear()
                    self.collect_after = self.ros_seconds()
                    wait_started = time.monotonic()
        raise RuntimeError("ROS shut down while waiting for a pose")

    def move(self, kind, amount):
        """HW1 pulse, but bounded; the next pose is MEASURED, never assumed."""
        if not self.fresh():
            return
        if kind == "forward":
            left, right = FORWARD_LEFT_COMMAND, FORWARD_RIGHT_COMMAND
            seconds = amount / FORWARD_SPEED
        else:
            command = math.copysign(TURN_COMMAND, amount)
            left, right = -command, command
            seconds = abs(amount) / TURN_RATE
        self.phase = kind
        end = time.monotonic() + seconds
        try:
            while rclpy.ok() and time.monotonic() < end and self.fresh():
                self.send(left, right)
                rclpy.spin_once(self, timeout_sec=0.01)
        finally:
            self.stop()

    def log_trajectory(self):
        if self.latest is None:
            return
        pose, tag = self.latest
        self.trajectory.writerow([time.monotonic()-self.start, self.last_stamp,
                                  *pose, tag, self.ros_seconds()-self.last_stamp,
                                  int(self.fresh()), self.current_waypoint, self.phase])

    def save_graph(self):
        """Plot the logged 0.5-second samples; leave gaps where pose was lost."""
        for f in self.files:
            f.flush()
        with (self.folder / "trajectory.csv").open() as f:
            rows = list(csv.DictReader(f))
        # NaN breaks the line rather than inventing a path through unseen motion.
        x = [float(r["x_m"]) if r["fresh"] == "1" else np.nan for r in rows]
        y = [float(r["y_m"]) if r["fresh"] == "1" else np.nan for r in rows]
        fig, ax = plt.subplots(figsize=(7, 6))
        try:
            ax.plot(x, y, ".-", linewidth=1, markersize=4, label="Estimated path (0.5 s)")
            wx, wy, _ = np.array(WAYPOINTS).T
            ax.plot(wx, wy, "k--o", label="Requested waypoint route")
            for i, (px, py, _) in enumerate(WAYPOINTS):
                ax.annotate(f"W{i}", (px, py), xytext=(6, 8 + 12*(i == 3)),
                            textcoords="offset points")
            for tag_id, (tx, ty, _, _) in LANDMARKS.items():
                ax.scatter(tx, ty, marker="s", color="tab:orange")
                ax.annotate(f"Tag {tag_id}", (tx, ty), xytext=(6, -12),
                            textcoords="offset points")
            ax.set(xlabel="World x (m)", ylabel="World y (m)",
                   title="Robot trajectory — gaps indicate unavailable localization")
            ax.set_aspect("equal", adjustable="datalim")
            ax.grid(True, alpha=0.3)
            ax.legend()
            fig.tight_layout()
            fig.savefig(self.folder / "trajectory.png", dpi=160)
        finally:
            plt.close(fig)

    def run(self):
        if not self.drive:
            self.get_logger().info("LOCALIZATION ONLY: no motor commands. Move robot by hand to check pose.")
            while rclpy.ok():
                pose = self.measure()
                print(f"x={pose[0]:.3f} m, y={pose[1]:.3f} m, yaw={math.degrees(pose[2]):.1f} deg", flush=True)
            return
        end = time.monotonic() + 5.0
        while self.publisher.get_subscription_count() == 0:
            if time.monotonic() > end:
                raise RuntimeError("Start ros2 run robot_control motor_control first")
            rclpy.spin_once(self, timeout_sec=0.05)
        for i, target in enumerate(WAYPOINTS):
            self.current_waypoint = i
            confirmations = 0
            while rclpy.ok():
                pose = self.measure()
                kind, amount = next_action(pose, target)
                print(f"WP{i}: ({pose[0]:.2f}, {pose[1]:.2f}, {math.degrees(pose[2]):.1f} deg) -> {kind}", flush=True)
                if kind == "arrived":
                    confirmations += 1
                    if confirmations < 2:
                        continue
                    error = math.hypot(target[0]-pose[0], target[1]-pose[1])
                    yaw_error = wrap(target[2]-pose[2])
                    self.errors.writerow([i, time.monotonic()-self.start, *target,
                                          *pose, error, yaw_error])
                    self.log_trajectory()
                    self.save_graph()  # Robot is stopped here.
                    break
                confirmations = 0
                self.move(kind, amount)
        self.get_logger().info("All four waypoints reached; stopped.")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--drive", action="store_true", help="Enable motor commands and execute waypoints")
    args, ros_args = parser.parse_known_args()
    validate_config()
    # Keep context alive on Ctrl+C so finally can still publish stop commands.
    rclpy.init(args=ros_args, signal_handler_options=SignalHandlerOptions.NO)
    robot = None
    try:
        robot = Robot(args.drive)
        robot.run()
    except KeyboardInterrupt:
        print("Interrupted; stopping.")
    finally:
        if robot is not None:
            try:
                if rclpy.ok():
                    robot.stop()
            finally:
                try:
                    robot.log_trajectory()
                    robot.save_graph()
                    print(f"Saved graph: {robot.folder / 'trajectory.png'}")
                finally:
                    for f in robot.files:
                        f.close()
                    robot.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
