"""ROS 2 coverage controller using HW4 timed motors and AprilTag localization."""

import csv
import math
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.signals import SignalHandlerOptions
from std_msgs.msg import Float32MultiArray
from tf2_msgs.msg import TFMessage

from hw5_plan import ARENA_FT, DRIFT_LIMIT_M, FT, TAGS, plan

# HW4 motor and camera calibration.
FORWARD_LEFT_COMMAND = 0.40
FORWARD_RIGHT_COMMAND = 0.40
FORWARD_SPEED = 0.555  # m/s
TURN_COMMAND = 0.5
TURN_RATE = 3.62  # rad/s
CAMERA_XYZ = (0.09, 0.0, 0.12)
CAMERA_FRAME = "camera_frame"
TAG_HEIGHT, TAG_SPIN = 0.11, 90  # meters and degrees CCW facing the print

MAX_POSE_ERROR = 0.40  # dead-reckoning gate in meters
SETTLE_TIME = 0.5
NUM_SAMPLES = 5
MIN_SAMPLES = 3
CLUSTER_RADIUS = 0.10
RELAX_GATE_AFTER = 2
MAX_STEP_M = 0.25
POSITION_TOLERANCE_M = 0.07
HEADING_TOLERANCE_RAD = math.radians(8)
TRACK_PATH = Path("hw5_track.csv")
PLOT_PATH = Path("hw5_track.png")


def wrap(angle):
    return math.atan2(math.sin(angle), math.cos(angle))


def mean_heading(poses):
    return math.atan2(sum(math.sin(p[2]) for p in poses), sum(math.cos(p[2]) for p in poses))


class Robot(Node):
    def __init__(self):
        super().__init__("coverage_controller")
        self.publisher = self.create_publisher(Float32MultiArray, "motor_commands", 10)
        self.total_translation = self.total_rotation = 0.0
        self.predicted_pose = None
        self.use_gate = True
        self.reject = Counter()

    def send(self, left, right):
        message = Float32MultiArray()
        message.data = [float(left), float(right)]
        self.publisher.publish(message)

    def pause(self, seconds):
        """Stand still while processing /tf callbacks."""
        end = time.monotonic() + seconds
        while rclpy.ok() and time.monotonic() < end:
            self.send(0, 0)
            rclpy.spin_once(self, timeout_sec=0.02)

    def stop(self):
        self.pause(0.2)

    def move(self, left, right, seconds, check_pose=None):
        start = time.monotonic()
        start_stamp = self.get_clock().now().nanoseconds / 1e9
        reason = None
        try:
            while rclpy.ok() and time.monotonic() - start < seconds:
                self.send(left, right)
                remaining = seconds - (time.monotonic() - start)
                rclpy.spin_once(self, timeout_sec=max(0, min(0.02, remaining)))
                if check_pose and self.pose_stamp > start_stamp and self.latest_pose:
                    reason = check_pose(self.latest_pose)
                    if reason:
                        break
        finally:
            elapsed = min(seconds, time.monotonic() - start)
            self.stop()
        if not rclpy.ok():
            raise ExternalShutdownException()
        return elapsed, reason

    def forward(self, distance, check_pose):
        elapsed, reason = self.move(
            FORWARD_LEFT_COMMAND, FORWARD_RIGHT_COMMAND, distance / FORWARD_SPEED, check_pose
        )
        traveled = elapsed * FORWARD_SPEED
        self.total_translation += traveled
        x, y, theta = self.predicted_pose
        self.predicted_pose = (x + traveled * math.cos(theta),
                               y + traveled * math.sin(theta), theta)
        return reason

    def turn(self, angle):
        angle = wrap(angle)
        if abs(angle) < 0.001:
            return
        command = math.copysign(TURN_COMMAND, angle)
        self.move(-command, command, abs(angle) / TURN_RATE)
        self.total_rotation += abs(angle)
        if self.predicted_pose is not None:
            x, y, theta = self.predicted_pose
            self.predicted_pose = (x, y, wrap(theta + angle))


def transform(rotation, xyz):
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = rotation, xyz
    return T


def inverse(T):
    rotation = T[:3, :3].T
    return transform(rotation, -rotation @ T[:3, 3])


def setup_apriltag_tracking(robot):
    world_tags = {}
    s = math.radians(TAG_SPIN)
    spin = np.array([
        [math.cos(s), -math.sin(s), 0],
        [math.sin(s), math.cos(s), 0],
        [0, 0, 1],
    ])
    for tag, (x, y, facing) in TAGS.items():
        a = math.radians(facing)
        rotation = np.array([
            [-math.sin(a), 0, math.cos(a)],
            [math.cos(a), 0, math.sin(a)],
            [0, 1, 0],
        ])
        world_tags[f"tag_{tag}"] = transform(rotation @ spin, (x * FT, y * FT, TAG_HEIGHT))
    optical_to_forward = np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]])
    camera_robot = inverse(transform(optical_to_forward, CAMERA_XYZ))
    robot.latest_pose = None
    robot.pose_stamp = robot.measure_after = -math.inf

    def on_tf(message):
        now = robot.get_clock().now().nanoseconds / 1e9
        candidates = {}
        for item in message.transforms:
            if item.header.frame_id != CAMERA_FRAME or item.child_frame_id not in world_tags:
                continue
            robot.reject["tag_seen"] += 1
            stamp = item.header.stamp.sec + item.header.stamp.nanosec / 1e9
            if stamp <= robot.pose_stamp or not 0 <= now - stamp <= 3:
                robot.reject["stale_or_duplicate"] += 1
                continue
            q = item.transform.rotation
            v = np.array([q.x, q.y, q.z, q.w])
            norm = np.linalg.norm(v)
            if not np.isfinite(norm) or norm < 1e-8:
                robot.reject["bad_quaternion"] += 1
                continue
            x, y, z, w = v / norm
            rotation = np.array([
                [1 - 2*(y*y + z*z), 2*(x*y - z*w), 2*(x*z + y*w)],
                [2*(x*y + z*w), 1 - 2*(x*x + z*z), 2*(y*z - x*w)],
                [2*(x*z - y*w), 2*(y*z + x*w), 1 - 2*(x*x + y*y)],
            ])
            p = item.transform.translation
            camera_tag = transform(rotation, (p.x, p.y, p.z))
            distance = np.linalg.norm(camera_tag[:3, 3])
            if p.z <= 0 or not 0.05 < distance < 4:
                robot.reject["range"] += 1
                continue
            T = world_tags[item.child_frame_id] @ inverse(camera_tag) @ camera_robot
            if (not np.isfinite(T).all() or abs(T[2, 3]) > 0.20
                    or T[2, 2] < math.cos(math.radians(25))):
                robot.reject["height_or_tilt"] += 1
                continue
            pose = (float(T[0, 3]), float(T[1, 3]), math.atan2(T[1, 0], T[0, 0]))

            # Reject measurements outside the arena
            if not all(0 <= coordinate <= ARENA_FT * FT for coordinate in pose[:2]):
                robot.reject["outside_arena"] += 1
                continue

            # Reject measurements far from dead reckoning
            if robot.use_gate and robot.predicted_pose is not None:
                error = math.hypot(
                    pose[0] - robot.predicted_pose[0],
                    pose[1] - robot.predicted_pose[1]
                )
                if error > MAX_POSE_ERROR:
                    robot.reject["dead_reckoning_gate"] += 1
                    continue

            robot.reject["accepted"] += 1
            candidates.setdefault(stamp, {})[item.child_frame_id] = pose
        if candidates:
            # Each valid tag in the newest camera frame gets one vote.
            stamp = max(candidates)
            poses = list(candidates[stamp].values())
            robot.pose_stamp = stamp
            if stamp > robot.measure_after:
                robot.latest_pose = (
                    sum(p[0] for p in poses) / len(poses),
                    sum(p[1] for p in poses) / len(poses),
                    mean_heading(poses),
                )

    robot.tag_subscription = robot.create_subscription(
        TFMessage, "/tf", on_tf, qos_profile_sensor_data
    )


def collect_observations(robot, window=3.0):
    """Stand still and gather up to NUM_SAMPLES fresh, distinct tag poses."""
    robot.pause(SETTLE_TIME)
    robot.latest_pose = None
    robot.measure_after = robot.get_clock().now().nanoseconds / 1e9
    robot.reject.clear()
    observations = []
    last_stamp = robot.pose_stamp
    deadline = time.monotonic() + window
    while rclpy.ok() and time.monotonic() < deadline:
        robot.send(0.0, 0.0)
        rclpy.spin_once(robot, timeout_sec=0.02)
        if robot.latest_pose is not None and robot.pose_stamp > last_stamp:
            observations.append(robot.latest_pose)
            last_stamp = robot.pose_stamp
            if len(observations) >= NUM_SAMPLES:
                break
    return observations


def consistent_fix(observations):
    """Median pose of the largest group of frames that agree within CLUSTER_RADIUS."""
    best = []
    for cx, cy, _ in observations:
        group = [pose for pose in observations if math.dist(pose[:2], (cx, cy)) <= CLUSTER_RADIUS]
        if len(group) > len(best):
            best = group
    if len(best) < MIN_SAMPLES:
        return None
    x = float(np.median([p[0] for p in best]))
    y = float(np.median([p[1] for p in best]))
    theta = mean_heading(best)
    return x, y, theta


def get_current_location(robot, safe_position):
    """Median of agreeing stationary frames; if lost, spin 20 deg CCW and retry.

    After RELAX_GATE_AFTER failures the dead-reckoning gate is dropped, so a
    wrong earlier fix cannot lock out every correct measurement."""
    failures = 0
    try:
        while rclpy.ok():
            robot.use_gate = failures < RELAX_GATE_AFTER
            observations = collect_observations(robot)
            fix = consistent_fix(observations)
            if fix is not None:
                robot.predicted_pose = fix
                return fix
            failures += 1
            print(f"Localization attempt {failures} failed: {len(observations)} frames, "
                  f"rejections {dict(robot.reject)}, gate {'on' if robot.use_gate else 'off'}")
            if robot.latest_pose is not None and not safe_position(robot.latest_pose):
                raise RuntimeError("Possible wall clearance violation during localization.")
            robot.turn(math.radians(20))
    finally:
        robot.use_gate = True
    raise ExternalShutdownException()


class CoverageController:
    def __init__(self, robot, sweep, track):
        self.robot = robot
        self.radius = sweep.diameter_m / 2
        self.route = [(x * FT, y * FT) for x, y in sweep.waypoints_ft]
        self.track = track
        self.writer = csv.writer(track)
        self.writer.writerow(("elapsed_s", "x_m", "y_m", "yaw_rad", "phase",
                              "diameter_cm", "intermediate"))
        self.settings = sweep.diameter_m * 100, sweep.intermediate
        self.started = time.monotonic()

    def safe_position(self, pose):
        """Keep the robot footprint inside the virtual arena walls."""
        return all(self.radius <= v <= ARENA_FT * FT - self.radius for v in pose[:2])

    def get_position(self, phase):
        pose = get_current_location(self.robot, self.safe_position)
        self.writer.writerow((time.monotonic() - self.started, *pose, phase, *self.settings))
        self.track.flush()
        if not self.safe_position(pose):
            raise RuntimeError("Estimated robot footprint overlaps a virtual arena wall.")
        return pose

    def adjust_heading(self, target, pose):
        """Turn, measure again, and repeat until within five degrees of the target."""
        def heading_error(current):
            x, y, yaw = current
            bearing = math.atan2(target[1] - y, target[0] - x)
            return wrap(bearing - yaw)

        error = heading_error(pose)
        while (abs(error) > HEADING_TOLERANCE_RAD
               and math.dist(pose[:2], target) > POSITION_TOLERANCE_M):
            self.robot.turn(error)
            pose = self.get_position("turn")
            error = heading_error(pose)
        return pose

    def proceed(self, distance):
        if distance <= POSITION_TOLERANCE_M:
            return
        wall_crossed = self.robot.forward(distance, lambda pose: not self.safe_position(pose))
        if wall_crossed:
            raise RuntimeError("An AprilTag observation crossed the virtual wall limit.")

    def move_to_waypoint(self, target, pose, phase):
        while math.dist(pose[:2], target) > POSITION_TOLERANCE_M:
            pose = self.adjust_heading(target, pose)
            self.proceed(math.dist(pose[:2], target))
            pose = self.get_position(phase)

    def run(self):
        # Move to the first waypoint.
        pose = self.get_position("initial")
        print([[x / FT, y / FT] for x, y in self.route])
        self.move_to_waypoint(self.route[0], pose, "approach")
        start_x, start_y = self.route[0]
        print(f"Reached start ({start_x / FT:g}, {start_y / FT:g}) ft.")

        # Cleaning loop.
        pose = self.get_position("waypoint")
        for previous, target in zip(self.route, self.route[1:]):
            same_x = previous[0] == target[0]
            phase = "sweep" if same_x else "shift"
            while math.dist(pose[:2], target) > POSITION_TOLERANCE_M:
                if same_x and abs(pose[0] - target[0]) > DRIFT_LIMIT_M:
                    print(f"Drifted {abs(pose[0] - target[0]):.3f} m from lane center.")
                    print(f"Moving back to x={target[0]/FT:.3f}, y={target[1]/FT:.3f} ft before continuing the sweep.")
                    self.move_to_waypoint(previous, pose, "recovery")
                    pose = self.get_position("waypoint")

                pose = self.adjust_heading(target, pose)
                self.proceed(min(math.dist(pose[:2], target), MAX_STEP_M))
                pose = self.get_position(phase)


def save_run_plot(sweep):
    """Render the run after its CSV is closed and the robot has stopped."""
    try:
        from hw5_plot import draw, read_track

        _, samples = read_track(TRACK_PATH)
        draw(sweep, samples, PLOT_PATH)
    except (ImportError, OSError, ValueError, KeyError) as exc:
        print(f"Could not save coverage plot to {PLOT_PATH}: {exc}", file=sys.stderr)
        return
    if not samples:
        print("No AprilTag position fixes were recorded. The plot shows the planned route.")
    print(f"Coverage plot saved to {PLOT_PATH}")


def main():
    sweep = plan()

    # Let Python handle Ctrl+C so stop commands can go out before ROS shuts down.
    rclpy.init(args=[], signal_handler_options=SignalHandlerOptions.SIGTERM)
    robot = Robot()
    track_started = False
    try:
        setup_apriltag_tracking(robot)
        deadline = time.monotonic() + 5
        while rclpy.ok() and robot.publisher.get_subscription_count() == 0:
            if time.monotonic() > deadline:
                raise RuntimeError("Start motor_control.py before the coverage controller.")
            rclpy.spin_once(robot, timeout_sec=0.05)
        if not rclpy.ok():
            raise ExternalShutdownException()

        with TRACK_PATH.open("w", newline="") as track:
            track_started = True
            controller = CoverageController(robot, sweep, track)
            controller.run()
        print(f"Completed in {time.monotonic() - controller.started:.1f} s. "
              f"Commanded translation {robot.total_translation:.2f} m, "
              f"rotation {robot.total_rotation:.2f} rad.")
    except (KeyboardInterrupt, ExternalShutdownException):
        print("Coverage run interrupted.")
    finally:
        try:
            if rclpy.ok():
                robot.stop()
        finally:
            try:
                robot.destroy_node()
                rclpy.try_shutdown()
            finally:
                if track_started:
                    print(f"Position fixes saved to {TRACK_PATH}")
                    save_run_plot(sweep)


if __name__ == "__main__":
    main()




