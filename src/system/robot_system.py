"""
RobotSystem - High-level orchestrator for robot control pipeline

This module implements the industry-standard control architecture:
    Controller → Robot → Sensors → State Estimator

By encapsulating the entire control loop, it provides:
- Clean separation of concerns (simulation handles game logic, RobotSystem handles robotics)
- Single entry point for control commands
- Proper abstraction layers matching ROS/industry patterns
"""

from typing import Tuple, Optional, TYPE_CHECKING
import numpy as np

from src.hardware.robot import DifferentialDriveRobot
from src.hardware.sensors import SensorSuite
from src.navigation.localization.ekf import ExtendedKalmanFilter
from src.game.field_image import WRO2019FieldImage
from src.common.robot_state import RobotState

# Avoid circular imports while maintaining type hints
if TYPE_CHECKING:
    from src.navigation.control.tvlqr_controller import TVLQRController
    from src.navigation.planning.trajectory_optimization import Trajectory


class RobotSystem:
    """
    High-level robot system coordinating hardware, sensors, and localization.

    This class orchestrates the complete control→motion→sensing→estimation loop
    that happens every timestep. It follows industry best practices:

    1. Execute velocity command (controller → actuators)
    2. Update encoders (measure motion)
    3. Predict state (odometry-based dead reckoning)
    4. Correct state (vision-based sensor fusion)

    This pattern matches ROS control architecture and provides clean abstraction
    layers between high-level control (simulation/planner) and low-level
    hardware/sensing (robot/sensors/EKF).
    """

    def __init__(
        self,
        robot: DifferentialDriveRobot,
        sensors: SensorSuite,
        ekf: ExtendedKalmanFilter,
        field: WRO2019FieldImage,
        controller: Optional['TVLQRController'] = None,
        line_detection_threshold: int = None
    ):
        """
        Initialize robot system with all components.

        Industry-standard pattern: RobotSystem orchestrates the ENTIRE robotics
        pipeline including control. This matches ROS controller_manager architecture.

        Args:
            robot: Differential drive robot instance
            sensors: Complete sensor suite (encoders + color sensors)
            ekf: Extended Kalman Filter for state estimation
            field: Field image for vision corrections
            controller: Trajectory tracking controller (optional, for follow_trajectory())
            line_detection_threshold: RGB intensity threshold for black/white (uses config default if None)
        """
        self.robot = robot
        self.sensors = sensors
        self.ekf = ekf
        self.field = field
        self.controller = controller

        # Cached sensor positions (computed once per control step)
        # Following best practice: System layer owns computation, visualization reads cached data
        self._sensor_positions = None

    def execute_control_step(self, v_cmd: float, omega_cmd: float, dt: float) -> None:
        """
        Execute one complete control cycle: command → motion → sensing → estimation.

        This is the industry-standard control loop that runs every timestep:

        1. **Execute Command**: Convert body-frame velocities to wheel speeds
           and move the robot (inverse kinematics handled internally)

        2. **Measure Motion**: Update encoders with wheel rotations
           (models real encoder hardware measuring motor shaft rotation)

        3. **Predict State**: Use encoder odometry to predict new state
           (forward propagation with motion model, models wheel slip/drift)

        4. **Correct State**: Fuse vision measurements to correct prediction
           (RGB color sensors detect field lines, corrects odometry drift)

        This encapsulation ensures run_challenge.py only handles game logic,
        not low-level robotics details.

        Args:
            v_cmd: Linear velocity command (m/s) in body frame
            omega_cmd: Angular velocity command (rad/s) in body frame
            dt: Time step (seconds)
        """
        # 1. Execute velocity command via differential drive inverse kinematics
        #    Robot handles conversion from (v, omega) → wheel speeds
        left_rotation, right_rotation = self.robot.execute_velocity_command(v_cmd, omega_cmd, dt)

        # 1b. Cache sensor positions after robot motion (computed once per control step)
        #     This implements the architectural principle: System owns computation, consumers read cache
        self._sensor_positions = self.robot.get_sensor_positions()

        # 2. Update encoders with wheel rotations
        #    Sensors batch-update both encoders (industry pattern: encoder pair = odometry unit)
        self.sensors.update_encoders(left_rotation, right_rotation)

        # 3. EKF Prediction: Forward propagate state using encoder measurements
        #    This is odometry-based dead reckoning (accumulates error over time!)
        left_ticks, right_ticks = self.sensors.read_encoder_deltas()
        self.ekf.predict_from_encoders(left_ticks, right_ticks, dt)

        # 4. EKF Correction: Continuous Photometric Update
        #    Directly fuse RGB sensor readings using map gradient
        #    This replaces the brittle event-based line crossing logic

        # Read current sensor RGB values using cached positions (no recomputation!)
        sensor_readings = self.sensors.read_color_sensors_rgb(self.field, self._sensor_positions)

        # Prepare sensor offsets dictionary for EKF correction
        # These define where sensors are relative to robot center in body frame
        # Format: (x_body, y_body)
        #   - x_body: forward (positive) / backward (negative)
        #   - y_body: left (positive) / right (negative)
        sensor_offsets = {
            'left': (self.robot.sensor_offset_forward, self.robot.sensor_spacing / 2),     # x=+0.08m, y=+0.04m (left)
            'right': (self.robot.sensor_offset_forward, -self.robot.sensor_spacing / 2),   # x=+0.08m, y=-0.04m (right)
            'rear': (self.robot.sensor_offset_rear, 0.0)                                   # x=-0.07m, y=0.0m (center)
        }
        
        # Correct EKF based on sensor intensity gradients
        self.ekf.correct_with_rgb(
            sensor_readings=sensor_readings,
            sensor_offsets=sensor_offsets,
            field=self.field
        )

    def get_state_estimate(self) -> RobotState:
        """
        Get current state estimate from EKF.

        This is what the robot "believes" its position is based on
        fused encoder odometry + vision measurements.

        Returns:
            RobotState: Best estimate of (x, y, theta) based on sensor fusion
        """
        return self.ekf.get_state()

    def get_true_state(self) -> RobotState:
        """
        Get ground truth state (for simulation/visualization only).

        In a real robot, this would not be available! Only the estimated
        state from sensors would be accessible. This is only for debugging
        and visualization in simulation.

        Returns:
            RobotState: True robot state (ground truth from physics sim)
        """
        return self.robot.true_state

    @property
    def sensor_positions(self):
        """
        Current sensor positions in world frame (cached, read-only).

        Cached positions are computed once per control step in execute_control_step().
        This follows the architectural principle: System layer owns computation,
        visualization/consumers just read pre-computed data.

        Returns:
            Dict[str, Tuple[float, float]]: Sensor positions {'left': (x, y), 'right': (x, y), 'rear': (x, y)}
        """
        return self._sensor_positions

    def follow_trajectory(self, trajectory: 'Trajectory', current_time: float, dt: float) -> None:
        """
        High-level trajectory following - the industry-standard interface.

        This is how real robots work: You give them a trajectory to follow,
        they handle all the control details internally. Matches ROS patterns:
        - move_base: Send goal → robot handles path following
        - controller_manager: Manages controllers internally

        This method orchestrates the complete robotics pipeline:
        1. Get target state from trajectory (where we should be)
        2. Get estimated state from sensors (where we think we are)
        3. Calculate velocity commands using controller (close the gap)
        4. Execute control step (motion → sensing → estimation)

        Args:
            trajectory: Trajectory to follow (contains target states over time)
            current_time: Current time along trajectory (seconds)
            dt: Time step (seconds)

        Raises:
            RuntimeError: If no controller was provided during initialization
        """
        if self.controller is None:
            raise RuntimeError(
                "Cannot follow trajectory without a controller. "
                "Provide a controller during RobotSystem initialization, or use "
                "execute_control_step(v, omega, dt) for direct velocity control."
            )

        # 1. Get target state from trajectory (where we should be at this time)
        target_state = trajectory.get_state(current_time)

        # 2. Get current state estimate from EKF (where we think we are)
        estimated_state = self.get_state_estimate()

        # 3. Calculate velocity commands to track trajectory
        #    Controller computes optimal (v, omega) to minimize tracking error
        
        # Check if using MPC (different signature)
        # We check by method signature or class name to avoid hard dependency
        if hasattr(self.controller, 'horizon_time_nominal'): # Characteristic of MPC
             v_command, omega_command = self.controller.calculate_commands(
                estimated_state, trajectory, current_time
            )
        else:
            # Assume TVLQR (legacy)
            v_command, omega_command, _ = self.controller.calculate_commands(
                target_state, estimated_state, trajectory, current_time, dt=dt
            )

        # 4. Execute the complete control cycle
        #    This handles: motion → encoders → EKF predict → vision correction
        self.execute_control_step(v_command, omega_command, dt)
