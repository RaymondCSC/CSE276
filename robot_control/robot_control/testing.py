#!/usr/bin/env python3
"""CSE276A HW3: single-file AprilTag EKF-SLAM and polygon controller.

Requires ROS2 rclpy, tf2_msgs, std_msgs, numpy, matplotlib.
Run motor_control.py and the AprilTag launch separately.
All map estimates are in a LOCAL frame anchored at the initial robot pose.
"""
import argparse
import csv
import math
import re
import time
from pathlib import Path

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from std_msgs.msg import Float32MultiArray
from tf2_msgs.msg import TFMessage

# HW2 calibration: validate on the actual floor before a full run.
FORWARD_LEFT_COMMAND = 0.38
FORWARD_RIGHT_COMMAND = 0.40
FORWARD_SPEED = 0.57  # m/s at above commands
TURN_COMMAND = 0.5
TURN_RATE = 3.8  # rad/s at above command
CAMERA_XYZ = (0.097, 0.0, 0.12)  # forward, left, up in robot frame
CAMERA_RPY_DEG = (0.0, 0.0, 0.0)
CAMERA_FRAME = 'camera_frame'
MAX_TAG_DISTANCE = 4.0
# Empirical calibration: ten repeated trials per motion type.
# Q is assumed to be expressed in the robot's local forward-left-yaw frame.
# Straight reference displacement is (0.2525 m forward, 0.0040 m left).
STRAIGHT_REFERENCE_M = 0.2525
STRAIGHT_LATERAL_PER_M = 0.0040 / STRAIGHT_REFERENCE_M
Q_STRAIGHT = np.array([
    [1.40278e-4, -3.33333e-5, 0.0],
    [-3.33333e-5, 2.66667e-5, 0.0],
    [0.0, 0.0, 0.0],
])
Q_TURN_90 = np.diag([0.0, 0.0, 8.67821e-3])
Q_TURN_45 = np.diag([0.0, 0.0, 3.67233e-3])
R_STATIONARY = np.array([
    [2.11128e-6, -1.72727e-8],
    [-1.72727e-8, 2.83609e-9],
])
# Stationary observations understate in-motion / systematic camera errors.
# This is an explicit conservative engineering floor, not an empirical result.
MEASUREMENT_STD_FLOOR_M = 0.02
# Unmeasured motion axes must not be assumed noise-free.
STRAIGHT_YAW_STD_FLOOR_PER_REF = math.radians(1.0)
TURN_XY_STD_FLOOR_PER_45 = 0.005
# Mean observed rotations were 91.4 and 45.5 degrees for nominal 90/45.
TURN_BIAS_SCALE_90 = 91.4 / 90.0
TURN_BIAS_SCALE_45 = 45.5 / 45.0
CHI2_GATE_2D = 9.21  # 99% gate, two degrees of freedom


def wrap(a):
    return math.atan2(math.sin(a), math.cos(a))


def rot3(roll, pitch, yaw):
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    return np.array([
        [cy*cp, cy*sp*sr-sy*cr, cy*sp*cr+sy*sr],
        [sy*cp, sy*sp*sr+cy*cr, sy*sp*cr-cy*sr],
        [-sp, cp*sr, cp*cr]])


def quat_rotation(q):
    a = np.array([q.x, q.y, q.z, q.w], dtype=float)
    norm = np.linalg.norm(a)
    if not np.isfinite(norm) or norm < 1e-8:
        return None
    x, y, z, w = a / norm
    return np.array([
        [1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
        [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
        [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])


def local_motion_covariance(ds, dtheta):
    """Empirical covariance for a commanded incremental displacement.

    Variances scale linearly with distance/angle as a pragmatic independent-
    increments approximation; the ten-trial data do not establish this law.
    """
    if abs(ds) > 0 and abs(dtheta) > 0:
        raise ValueError('This controller expects separate translation and turns')
    if abs(ds) > 0:
        ratio = abs(ds) / STRAIGHT_REFERENCE_M
        Q = Q_STRAIGHT * ratio
        Q[2, 2] += STRAIGHT_YAW_STD_FLOOR_PER_REF**2 * ratio
        return Q
    if abs(dtheta) > 0:
        angle = abs(dtheta)
        ref45 = math.radians(45.5)
        ref90 = math.radians(91.4)
        if angle <= ref45:
            yaw_var = Q_TURN_45[2, 2] * angle / ref45
        elif angle <= ref90:
            t = (angle-ref45)/(ref90-ref45)
            yaw_var = (1-t)*Q_TURN_45[2, 2] + t*Q_TURN_90[2, 2]
        else:
            yaw_var = Q_TURN_90[2, 2] * angle/ref90
        Q = np.diag([0.0, 0.0, yaw_var])
        Q[:2, :2] += np.eye(2) * TURN_XY_STD_FLOOR_PER_45**2 * angle/ref45
        return Q
    return np.zeros((3, 3))


class EKFSLAM:
    """2D point-landmark EKF with full cross-covariance and dynamic tag IDs."""
    def __init__(self):
        self.x = np.zeros(3)
        # Gauge-fixed initial robot pose in LOCAL coordinates (not world truth).
        self.P = np.zeros((3, 3))
        self.ids = {}  # tag ID -> x-coordinate index in joint state
        self.R = R_STATIONARY.copy() + np.eye(2) * MEASUREMENT_STD_FLOOR_M**2
        self.history = [self.x[:3].copy()]
        self.events = []

    def record(self):
        self.history.append(self.x[:3].copy())

    def predict(self, ds, dtheta, Q_local=None):
        n = len(self.x)
        th = self.x[2]
        mid = th + dtheta/2
        # Calibrated lateral drift on forward-only movements.
        lateral = STRAIGHT_LATERAL_PER_M * ds if abs(dtheta) < 1e-10 else 0.0
        self.x[:3] += [ds*math.cos(mid)-lateral*math.sin(mid),
                       ds*math.sin(mid)+lateral*math.cos(mid), dtheta]
        self.x[2] = wrap(self.x[2])
        F = np.eye(n)
        F[0, 2] = -ds*math.sin(mid)-lateral*math.cos(mid)
        F[1, 2] = ds*math.cos(mid)-lateral*math.sin(mid)
        if Q_local is None:
            Q_local = local_motion_covariance(ds, dtheta)
        c, s = math.cos(mid), math.sin(mid)
        J = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
        Q = np.zeros((n, n))
        Q[:3, :3] = J @ Q_local @ J.T
        self.P = F @ self.P @ F.T + Q
        self.P = (self.P + self.P.T)/2
        self.record()

    def observe(self, tag_id, z):
        z = np.asarray(z, dtype=float).reshape(2)
        if not np.all(np.isfinite(z)):
            return 'invalid'
        x, y, th = self.x[:3]
        c, s = math.cos(th), math.sin(th)
        Rwr = np.array([[c, -s], [s, c]])
        if tag_id not in self.ids:
            # Inverse observation model and its Jacobians, including cross-covariances.
            pos = np.array([x, y]) + Rwr @ z
            n = len(self.x)
            Jx = np.zeros((2, n))
            Jx[:, :2] = np.eye(2)
            Jx[:, 2] = np.array([-s*z[0]-c*z[1], c*z[0]-s*z[1]])
            cross = self.P @ Jx.T
            landmark_cov = Jx @ self.P @ Jx.T + Rwr @ self.R @ Rwr.T
            Pnew = np.zeros((n+2, n+2))
            Pnew[:n, :n] = self.P
            Pnew[:n, n:] = cross
            Pnew[n:, :n] = cross.T
            Pnew[n:, n:] = landmark_cov
            self.P = Pnew
            self.x = np.concatenate([self.x, pos])
            self.ids[tag_id] = n
            self.events.append(('new', tag_id))
            self.record()
            return 'new'

        j = self.ids[tag_id]
        dx, dy = self.x[j:j+2] - self.x[:2]
        predicted = np.array([c*dx+s*dy, -s*dx+c*dy])
        H = np.zeros((2, len(self.x)))
        H[:, :2] = np.array([[-c, -s], [s, -c]])
        H[:, 2] = np.array([-s*dx+c*dy, -c*dx-s*dy])
        H[:, j:j+2] = np.array([[c, s], [-s, c]])
        residual = z - predicted
        S = H @ self.P @ H.T + self.R
        try:
            mahal = float(residual @ np.linalg.solve(S, residual))
            if mahal > CHI2_GATE_2D:
                self.events.append(('rejected', tag_id))
                return 'rejected'
            K = np.linalg.solve(S, H @ self.P).T
        except np.linalg.LinAlgError:
            return 'singular'
        self.x += K @ residual
        self.x[2] = wrap(self.x[2])
        I_KH = np.eye(len(self.x)) - K @ H
        self.P = I_KH @ self.P @ I_KH.T + K @ self.R @ K.T
        self.P = (self.P + self.P.T)/2
        self.events.append(('updated', tag_id))
        self.record()
        return 'updated'


class Robot(Node):
    def __init__(self, ekf):
        super().__init__('hw3_slam_controller')
        self.ekf = ekf
        self.publisher = self.create_publisher(Float32MultiArray, 'motor_commands', 10)
        self.subscription = self.create_subscription(
            TFMessage, '/tf', self.on_tf, qos_profile_sensor_data)
        self.last_stamp_by_tag = {}
        self.measurements = []
        self.total_translation = 0.0
        self.total_rotation = 0.0
        # HW2 camera optical axes -> robot forward-left-up axes.
        optical_to_robot = np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]])
        mount = rot3(*np.radians(CAMERA_RPY_DEG))
        self.robot_R_camera = mount @ optical_to_robot
        self.robot_t_camera = np.array(CAMERA_XYZ)
        self.min_accepted_stamp = self.get_clock().now().nanoseconds/1e9

    def send(self, left, right):
        msg = Float32MultiArray()
        msg.data = [float(left), float(right)]
        self.publisher.publish(msg)

    def on_tf(self, message):
        now = self.get_clock().now().nanoseconds/1e9
        for item in message.transforms:
            if item.header.frame_id.lstrip('/') != CAMERA_FRAME:
                continue
            match = re.fullmatch(r'tag_(\d+)', item.child_frame_id.lstrip('/'))
            if match is None:
                continue
            tag_id = int(match.group(1))
            stamp = item.header.stamp.sec + item.header.stamp.nanosec/1e9
            if (stamp <= self.last_stamp_by_tag.get(tag_id, self.min_accepted_stamp)
                    or stamp < self.min_accepted_stamp
                    or not 0 <= now-stamp <= 1.0):
                continue
            # This is camera<-tag; translation is expressed in camera optical axes.
            p = item.transform.translation
            camera_tag = np.array([p.x, p.y, p.z], dtype=float)
            if (not np.all(np.isfinite(camera_tag)) or p.z <= 0
                    or not 0.05 < np.linalg.norm(camera_tag) < MAX_TAG_DISTANCE
                    or quat_rotation(item.transform.rotation) is None):
                continue
            robot_tag = self.robot_t_camera + self.robot_R_camera @ camera_tag
            # Treat the tag center as a 2D point; no known world pose is used.
            z = robot_tag[:2]
            self.last_stamp_by_tag[tag_id] = stamp
            result = self.ekf.observe(tag_id, z)
            self.measurements.append((stamp, tag_id, z[0], z[1], result))
            if result == 'new':
                self.get_logger().info(f'New landmark tag_{tag_id}: {self.ekf.x[-2:]}')

    def move(self, left, right, seconds, speed, yaw_rate):
        """Send commands at ~50 Hz and predict BEFORE spinning callbacks.

        Assumes speed and yaw_rate are calibrated, constant commanded rates.
        The final timing interval includes actual monotonic elapsed time.
        """
        if seconds <= 0:
            return
        start = time.monotonic()
        prev = start
        try:
            while rclpy.ok():
                now = time.monotonic()
                dt = now-prev
                if dt > 0:
                    self.ekf.predict(speed*dt, yaw_rate*dt)
                prev = now
                if now-start >= seconds:
                    break
                self.send(left, right)
                rclpy.spin_once(self, timeout_sec=0.02)
        finally:
            self.stop()

    def stop(self):
        end = time.monotonic()+0.2
        while rclpy.ok() and time.monotonic() < end:
            self.send(0.0, 0.0)
            rclpy.spin_once(self, timeout_sec=0.02)

    def forward(self, distance):
        if distance <= 0:
            raise ValueError('Only positive forward distances are supported')
        self.move(FORWARD_LEFT_COMMAND, FORWARD_RIGHT_COMMAND,
                  distance/FORWARD_SPEED, FORWARD_SPEED, 0.0)
        self.total_translation += distance

    def turn(self, angle):
        if abs(angle) < 1e-5:
            return
        direction = 1 if angle > 0 else -1
        command = direction*TURN_COMMAND
        # Correct expected mean overshoot by shortening the command duration.
        # Prediction uses calibrated yaw rate and the actual elapsed time.
        scale = TURN_BIAS_SCALE_90 if abs(angle) > math.radians(67.5) else TURN_BIAS_SCALE_45
        self.move(-command, command, abs(angle)/(TURN_RATE*scale), 0.0,
                  direction*TURN_RATE*scale)
        self.total_rotation += abs(angle)

    def wait_and_observe(self, seconds=0.6):
        end = time.monotonic()+seconds
        while rclpy.ok() and time.monotonic() < end:
            self.send(0.0, 0.0)
            rclpy.spin_once(self, timeout_sec=0.02)


def save_results(robot, ekf, outdir, shape):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Ellipse
    outdir.mkdir(parents=True, exist_ok=True)
    np.savez(outdir/'slam_state.npz', state=ekf.x, covariance=ekf.P,
             tag_ids=np.array(list(ekf.ids), dtype=int),
             tag_indices=np.array(list(ekf.ids.values()), dtype=int),
             trajectory=np.array(ekf.history),
             Q_straight=Q_STRAIGHT, Q_turn_45=Q_TURN_45,
             Q_turn_90=Q_TURN_90, R_stationary=R_STATIONARY,
             R_effective=ekf.R)
    with open(outdir/'tag_observations.csv', 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['ros_stamp', 'tag_id', 'robot_x', 'robot_y', 'status'])
        w.writerows(robot.measurements)
    with open(outdir/'landmarks_local.csv', 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['tag_id', 'x_local_m', 'y_local_m', 'cov_xx', 'cov_xy', 'cov_yy'])
        for tag_id, j in sorted(ekf.ids.items()):
            P = ekf.P[j:j+2, j:j+2]
            w.writerow([tag_id, *ekf.x[j:j+2], P[0,0], P[0,1], P[1,1]])
    fig, ax = plt.subplots(figsize=(7, 7))
    traj = np.asarray(ekf.history)
    ax.plot(traj[:, 0], traj[:, 1], '-', lw=1.5, label='EKF robot trajectory')
    ax.scatter([0], [0], marker='*', s=120, label='Local origin')
    for tag_id, j in sorted(ekf.ids.items()):
        point = ekf.x[j:j+2]
        cov = ekf.P[j:j+2, j:j+2]
        vals, vecs = np.linalg.eigh(cov)
        vals = np.maximum(vals, 0)
        angle = math.degrees(math.atan2(vecs[1,1], vecs[0,1]))
        # 95% confidence ellipse for a 2D Gaussian: sqrt(chi2_2(0.95)).
        diameters = 2*math.sqrt(5.991)*np.sqrt(vals)
        ax.add_patch(Ellipse(point, diameters[1], diameters[0], angle=angle,
                             fill=False, edgecolor='tab:orange', lw=1.2))
        ax.plot(*point, 'o', color='tab:orange')
        ax.annotate(f'tag_{tag_id}', point, xytext=(5, 5),
                    textcoords='offset points')
    ax.set(title=f'{shape.title()} EKF-SLAM (local frame)', xlabel='x (m)', ylabel='y (m)')
    ax.axis('equal')
    ax.grid(True)
    ax.legend()
    fig.savefig(outdir/'slam_map.png', dpi=180, bbox_inches='tight')
    plt.close(fig)
    print(f'Saved outputs to {outdir}')


def main():
    parser = argparse.ArgumentParser(description='HW3 single-file EKF-SLAM controller')
    parser.add_argument('--shape', choices=['square', 'octagon'], required=True)
    parser.add_argument('--side', type=float, default=None, help='side length in metres')
    parser.add_argument('--loops', type=int, default=1)
    parser.add_argument('--step', type=float, default=0.20,
                        help='max forward movement per segment (m)')
    parser.add_argument('--output', type=Path, default=Path('hw3_results'))
    args = parser.parse_args()
    side = args.side if args.side is not None else (1.2 if args.shape == 'square' else 0.5)
    if not all(math.isfinite(v) and v > 0 for v in [side, args.step]):
        parser.error('--side and --step must be finite positive values')
    if args.loops < 1:
        parser.error('--loops must be >= 1')
    if max(FORWARD_LEFT_COMMAND, FORWARD_RIGHT_COMMAND, TURN_COMMAND) > 0.5:
        parser.error('motor commands must be <= 0.5')
    n = 4 if args.shape == 'square' else 8
    ekf = EKFSLAM()
    rclpy.init()
    robot = Robot(ekf)
    try:
        deadline = time.monotonic()+5.0
        while rclpy.ok() and robot.publisher.get_subscription_count() == 0:
            if time.monotonic() >= deadline:
                raise RuntimeError('Start motor_control.py first')
            rclpy.spin_once(robot, timeout_sec=0.05)
        print(f'{args.shape}: {n} edges, {side:.2f} m each, {args.loops} loops')
        print('Clear the path; robot starts at its own local (0,0,0).')
        robot.wait_and_observe(1.5)
        for loop in range(args.loops):
            for edge in range(n):
                remaining = side
                while remaining > 1e-7:
                    ds = min(remaining, args.step)
                    robot.forward(ds)
                    remaining -= ds
                    robot.wait_and_observe(0.3)
                robot.turn(2*math.pi/n)
                robot.wait_and_observe(0.6)
                print(f'Loop {loop+1}, edge {edge+1}/{n}: '
                      f'pose={np.round(ekf.x[:3], 3)}, landmarks={len(ekf.ids)}')
            # Save a snapshot after each loop for repeated-loop comparison.
            save_results(robot, ekf, args.output/f'loop_{loop+1}', args.shape)
    except KeyboardInterrupt:
        print('Interrupted; saving partial SLAM result.')
    finally:
        try:
            if rclpy.ok():
                robot.stop()
            save_results(robot, ekf, args.output/'final', args.shape)
        finally:
            robot.destroy_node()
            if rclpy.ok():
                rclpy.shutdown()


if __name__ == '__main__':
    main()
