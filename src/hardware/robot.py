"""
Differential Drive Robot Model for my WRO robot 
Includes realistic noise models for encoders and motion
"""

import numpy as np
from dataclasses import dataclass
from typing import Tuple, List, Optional, Dict

from src.common.robot_state import RobotState
from src.config import ROBOT_CONFIG, NOISE_CONFIG, SENSOR_CONFIG

class DifferentialDriveRobot:
    """
    Differential drive robot model based on WRO 2019 specifications
    - Body: 15cm x 15cm (max allowed dimensions)
    - Wheels: 36mm diameter (18mm radius)
    - Motors: LEGO Medium Motor (250 RPM max, 8 Ncm running torque)
    """
    def __init__(
        self,
        initial_state: Optional[RobotState] = None,
        robot_config: Optional[Dict] = None,
        noise_config: Optional[Dict] = None,
        sensor_config: Optional[Dict] = None
    ):
        """
        Initialize differential drive robot with optional config injection.

        This follows clean dependency injection pattern - allows testing with
        custom configs while defaulting to global configs for production use.

        Args:
            initial_state: Starting pose (defaults to center if None)
            robot_config: Robot physical parameters (defaults to ROBOT_CONFIG)
            noise_config: Motion noise parameters (defaults to NOISE_CONFIG)
            sensor_config: Sensor placement (defaults to SENSOR_CONFIG)
        """
        # Use provided configs or fall back to globals (clean dependency injection)
        if robot_config is None:
            robot_config = ROBOT_CONFIG
        if noise_config is None:
            noise_config = NOISE_CONFIG
        if sensor_config is None:
            sensor_config = SENSOR_CONFIG

        # Robot geometry from config
        self.body_width = robot_config['body_width']
        self.body_length = robot_config['body_length']
        self.wheel_base = robot_config['wheel_base']
        self.wheel_radius = robot_config['wheel_radius']
        self.wheel_width = robot_config['wheel_width']

        # Motor specifications from config
        self.max_motor_rpm = robot_config['max_motor_rpm']
        self.max_motor_rad_s = (self.max_motor_rpm / 60) * 2 * np.pi
        self.max_linear_speed = self.max_motor_rad_s * self.wheel_radius

        # Robot state
        if initial_state is None:
            # Start in center if no state provided
            self.true_state = RobotState(1.2, 1.2, 0.0)
        else:
            self.true_state = initial_state.copy()

        # Trail for visualization
        self.trail = [self.true_state.copy()]

        # Noise parameters from config
        self.motion_noise = noise_config['motion_noise']

        # Color sensors configuration from config
        self.sensor_offset_forward = sensor_config['color_sensor_offset_forward']  # Front sensors 8cm ahead
        self.sensor_offset_rear = sensor_config.get('color_sensor_offset_rear', -0.07)  # Rear sensor 7cm behind center
        self.sensor_spacing = sensor_config['color_sensor_spacing']  # Left/right spacing (8cm apart)

        # Command history for debugging
        self.command_history = []

    def motor_power_to_speed(self, power: float) -> float:
        """
        Convert motor power (-100 to 100) to wheel angular velocity (rad/s)

        Args:
            power: Motor power from -100 (full reverse) to 100 (full forward)

        Returns:
            Angular velocity in rad/s
        """
        # Clamp power to valid range
        power = np.clip(power, -100, 100)

        # Linear mapping: power percentage * max speed
        return (power / 100.0) * self.max_motor_rad_s

    def move_with_power(self, left_power: float, right_power: float, dt: float = 0.1) -> Tuple[float, float]:
        """
        Move the robot with LEGO-style motor power commands

        Args:
            left_power: Left motor power (-100 to 100)
            right_power: Right motor power (-100 to 100)
            dt: Time step in seconds

        Returns:
            (actual_left_distance, actual_right_distance) traveled in meters
        """
        # Convert power to angular velocity
        left_speed = self.motor_power_to_speed(left_power)
        right_speed = self.motor_power_to_speed(right_power)

        # Use existing move method
        return self.move(left_speed, right_speed, dt)

    def move(self, left_speed: float, right_speed: float, dt: float = 0.1) -> Tuple[float, float]:
        """
        Move the robot with given wheel speeds (industry-standard physics model)

        This method:
        1. Integrates commanded wheel velocities → ideal wheel rotations
        2. Applies motion noise → actual robot motion (physics)
        3. Updates true robot state using differential drive kinematics
        4. Returns ideal wheel rotations for encoder measurement

        The separation between "ideal rotations" (what encoders measure) and
        "actual motion" (what physically happens) models real robot behavior:
        - Encoders measure commanded motion (minus their own noise)
        - Robot moves with additional noise (slip, drift, dynamics)
        This is why odometry drifts over time!

        Args:
            left_speed: Left wheel angular velocity (rad/s)
            right_speed: Right wheel angular velocity (rad/s)
            dt: Time step (seconds)

        Returns:
            (left_rotation, right_rotation): Ideal wheel rotations in radians
                                             (to be measured by encoders)
        """
        # Ideal wheel rotations (what encoders should measure, before their own noise)
        ideal_left_rotation = left_speed * dt
        ideal_right_rotation = right_speed * dt

        # Ideal linear distances (for physics integration)
        ideal_left_dist = ideal_left_rotation * self.wheel_radius
        ideal_right_dist = ideal_right_rotation * self.wheel_radius

        # ACTUAL motion (what physically happens - includes motion noise!)
        # This is different from ideal due to:
        # - Wheel slip on floor
        # - Motor torque variations
        # - Dynamic effects (inertia, friction)
        actual_left_dist = ideal_left_dist * (1 + np.random.normal(0, self.motion_noise['forward']))
        actual_right_dist = ideal_right_dist * (1 + np.random.normal(0, self.motion_noise['forward']))

        # Update true state using ACTUAL motion (differential drive kinematics)
        if abs(actual_left_dist - actual_right_dist) < 1e-6:
            # Straight line motion
            distance = (actual_left_dist + actual_right_dist) / 2
            self.true_state.x += distance * np.cos(self.true_state.theta)
            self.true_state.y += distance * np.sin(self.true_state.theta)
            # Add drift noise (gyro drift, uneven floor)
            self.true_state.theta += np.random.normal(0, self.motion_noise['drift'])
        else:
            # Arc motion (ICC-based kinematics)
            radius = self.wheel_base * (actual_left_dist + actual_right_dist) / (2 * (actual_right_dist - actual_left_dist))
            angle_change = (actual_right_dist - actual_left_dist) / self.wheel_base

            # Apply turn noise (uneven motor speeds, floor friction)
            angle_change *= (1 + np.random.normal(0, self.motion_noise['turn']))

            # Instantaneous Center of Curvature (ICC) method
            icc_x = self.true_state.x - radius * np.sin(self.true_state.theta)
            icc_y = self.true_state.y + radius * np.cos(self.true_state.theta)

            # Rotate around ICC
            cos_angle = np.cos(angle_change)
            sin_angle = np.sin(angle_change)

            dx = self.true_state.x - icc_x
            dy = self.true_state.y - icc_y

            self.true_state.x = icc_x + dx * cos_angle - dy * sin_angle
            self.true_state.y = icc_y + dx * sin_angle + dy * cos_angle
            self.true_state.theta += angle_change

        # Normalize theta to [-π, π]
        self.true_state.theta = np.arctan2(np.sin(self.true_state.theta), np.cos(self.true_state.theta))

        # Update trail for visualization
        self.trail.append(self.true_state.copy())

        # Store command history for debugging
        self.command_history.append((left_speed, right_speed, dt))

        # Return IDEAL wheel rotations (for encoder measurement)
        # Note: Encoders measure based on commanded motion, NOT actual motion!
        # This is realistic - encoders count motor shaft rotation, not ground truth
        # The encoder's own noise will be added in EncoderSensor.update()
        return ideal_left_rotation, ideal_right_rotation

    def execute_velocity_command(self, v: float, omega: float, dt: float) -> Tuple[float, float]:
        """
        Execute a body-frame velocity command using differential drive inverse kinematics.

        This is the industry-standard interface for differential drive robots:
        - Controller outputs (v, omega) in body frame
        - Robot converts to wheel speeds and executes
        - Returns wheel rotations for encoder measurement

        Args:
            v: Linear velocity (m/s) - forward speed in robot frame
            omega: Angular velocity (rad/s) - turning rate (positive = counter-clockwise)
            dt: Time step (seconds)

        Returns:
            (left_rotation, right_rotation): Ideal wheel rotations in radians for encoder updates
        """
        # Differential drive inverse kinematics
        # Derivation: v = (v_left + v_right)/2, omega = (v_right - v_left)/wheel_base
        # Solving for wheel velocities:
        v_left = v - (omega * self.wheel_base) / 2
        v_right = v + (omega * self.wheel_base) / 2

        # Convert linear wheel velocities to angular velocities (rad/s)
        v_left_angular = v_left / self.wheel_radius
        v_right_angular = v_right / self.wheel_radius

        # Execute motion and return wheel rotations
        return self.move(v_left_angular, v_right_angular, dt)

    # NOTE: Odometry is handled by ExtendedKalmanFilter in RobotSystem
    # See src/system/robot_system.py for the complete sensing→estimation pipeline

    def get_sensor_positions(self) -> Dict[str, Tuple[float, float]]:
        """
        Get the positions of all color sensors
        Returns: Dict with keys 'left', 'right', 'rear' and (x, y) tuples
        """
        # Calculate sensor positions based on robot pose
        left_sensor_local = np.array([
            self.sensor_offset_forward,
            self.sensor_spacing / 2
        ])
        right_sensor_local = np.array([
            self.sensor_offset_forward,
            -self.sensor_spacing / 2
        ])
        rear_sensor_local = np.array([
            self.sensor_offset_rear,
            0.0
        ])

        # Transform to global coordinates
        cos_theta = np.cos(self.true_state.theta)
        sin_theta = np.sin(self.true_state.theta)

        rotation_matrix = np.array([
            [cos_theta, -sin_theta],
            [sin_theta, cos_theta]
        ])

        # Robot position
        pos = np.array([self.true_state.x, self.true_state.y])

        left_global = rotation_matrix @ left_sensor_local + pos
        right_global = rotation_matrix @ right_sensor_local + pos
        rear_global = rotation_matrix @ rear_sensor_local + pos

        return {
            'left': (left_global[0], left_global[1]),
            'right': (right_global[0], right_global[1]),
            'rear': (rear_global[0], rear_global[1])
        }

    def reset_to_state(self, state: RobotState):
        """Reset the robot to a specific state and clear its trail."""
        self.true_state = state.copy()
        self.trail = [self.true_state.copy()]

    def set_state(self, state: RobotState):
        """Set robot state (for testing or initialization)"""
        self.true_state = state.copy()
        self.trail = [self.true_state.copy()]

    # NOTE: visualize() method removed - use RobotVisualizer class instead
    # See src/visualization/robot_visualizer.py for modern visualization