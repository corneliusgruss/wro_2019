"""
Extended Kalman Filter (EKF) for Robot Localization
Industry-standard optimal state estimator for WRO robot

Theory:
- Maintains state estimate (x, y, θ) with uncertainty (covariance)
- Prediction: propagate state using motion model (encoders)
- Correction: Continuous photometric updates using sensor intensity (Direct EKF)
- Optimal for Gaussian noise and known initial position
"""

import numpy as np
from dataclasses import dataclass
from typing import Tuple, Dict, Optional, List
import matplotlib.pyplot as plt

from src.common.robot_state import RobotState
from src.game.field_image import WRO2019FieldImage
from src.config import LOCALIZATION_CONFIG, SENSOR_CONFIG, ENCODER_CONFIG, ROBOT_CONFIG
from src.hardware.sensors import ColorSensor

class ExtendedKalmanFilter:
    """
    Extended Kalman Filter for 2D robot localization
    
    State: [x, y, θ]ᵀ
    - x: position in meters
    - y: position in meters
    - θ: heading in radians
    """

    def __init__(self,
                 initial_state: RobotState,
                 initial_uncertainty: Dict[str, float] = None,
                 motion_noise: Dict[str, float] = None,
                 measurement_noise: Dict[str, float] = None,
                 color_sensor: Optional[ColorSensor] = None):
        """
        Initialize EKF with known starting position

        Args:
            initial_state: Starting pose (x, y, θ)
            initial_uncertainty: Initial uncertainty {x, y, theta}
            motion_noise: Process noise {forward, rotation}
            measurement_noise: Sensor noise {position, bearing}
            color_sensor: ColorSensor instance for RGB predictions
        """

        # State vector [x, y, θ]
        self.state = np.array([
            initial_state.x,
            initial_state.y,
            initial_state.theta
        ])

        # Covariance matrix (3x3) - represents uncertainty
        if initial_uncertainty is None:
            initial_uncertainty = LOCALIZATION_CONFIG['ekf']['initial_uncertainty']

        self.P = np.diag([
            initial_uncertainty['x']**2,
            initial_uncertainty['y']**2,
            initial_uncertainty['theta']**2
        ])

        # Process noise (motion uncertainty)
        if motion_noise is None:
            motion_noise = LOCALIZATION_CONFIG['ekf']['motion_noise']

        self.motion_noise = motion_noise

        # Measurement noise (sensor uncertainty)
        if measurement_noise is None:
            measurement_noise = LOCALIZATION_CONFIG['ekf']['measurement_noise']

        self.measurement_noise = measurement_noise

        # Color sensor for RGB predictions (use actual sensor model!)
        if color_sensor is None:
            # Create default sensor with standard detection radius
            color_sensor = ColorSensor(
                detection_radius=SENSOR_CONFIG['color_sensor_detection_radius']
            )
        self.color_sensor = color_sensor

        # State history for visualization
        self.state_history = [self.get_state()]
        self.covariance_history = [self.P.copy()]

        print("EKF Initialized:")
        print(f"  Initial state: x={self.state[0]:.3f}, y={self.state[1]:.3f}, θ={self.state[2]:.3f}")
        print(f"  Initial uncertainty: σ_x={np.sqrt(self.P[0,0]):.3f}, σ_y={np.sqrt(self.P[1,1]):.3f}, σ_θ={np.sqrt(self.P[2,2]):.3f}")

    def predict_from_encoders(self, left_ticks: int, right_ticks: int, dt: float,
                              wheel_radius: float = None,
                              encoder_resolution: int = None,
                              wheel_base: float = None):
        """
        Prediction step using encoder tick measurements (industry-standard interface)
        """
        # Load defaults from config if not specified
        if wheel_radius is None:
            wheel_radius = ROBOT_CONFIG['wheel_radius']
        if encoder_resolution is None:
            encoder_resolution = ENCODER_CONFIG['resolution']
        if wheel_base is None:
            wheel_base = ROBOT_CONFIG['wheel_base']

        # Convert ticks to wheel rotations (radians)
        # Each tick = (2π / resolution) radians
        left_rotation = left_ticks * (2 * np.pi / encoder_resolution)
        right_rotation = right_ticks * (2 * np.pi / encoder_resolution)

        # Convert rotations to linear distances (meters)
        # distance = rotation × radius
        left_distance = left_rotation * wheel_radius
        right_distance = right_rotation * wheel_radius

        # Convert distances to velocities (m/s)
        # This assumes constant velocity over the timestep
        v_left = left_distance / dt
        v_right = right_distance / dt

        # Call the standard predict method with velocities
        self.predict(v_left, v_right, dt, wheel_base)

    def predict(self, v_left: float, v_right: float, dt: float, wheel_base: float = 0.13):
        """
        Prediction step: propagate state using motion model (encoders)
        
        Args:
            v_left: Left wheel linear velocity (m/s)
            v_right: Right wheel linear velocity (m/s)
            dt: Time step (seconds)
            wheel_base: Distance between wheels (meters)
        """

        # Current state
        x, y, theta = self.state

        # Compute motion from differential drive kinematics
        v = (v_left + v_right) / 2  # Linear velocity
        omega = (v_right - v_left) / wheel_base  # Angular velocity

        # Predict new state (non-linear motion model)
        if abs(omega) < 1e-6:
            # Straight line motion
            x_new = x + v * np.cos(theta) * dt
            y_new = y + v * np.sin(theta) * dt
            theta_new = theta
        else:
            # Arc motion
            radius = v / omega
            x_new = x + radius * (np.sin(theta + omega * dt) - np.sin(theta))
            y_new = y - radius * (np.cos(theta + omega * dt) - np.cos(theta))
            theta_new = theta + omega * dt

        # Normalize angle to [-π, π]
        theta_new = np.arctan2(np.sin(theta_new), np.cos(theta_new))

        # Jacobian of motion model (linearization)
        # F = ∂f/∂state where f is the motion model
        if abs(omega) < 1e-6:
            # Straight line Jacobian
            F = np.array([
                [1, 0, -v * np.sin(theta) * dt],
                [0, 1,  v * np.cos(theta) * dt],
                [0, 0,  1]
            ])
        else:
            # Arc motion Jacobian
            F = np.array([
                [1, 0, (v/omega) * (np.cos(theta + omega*dt) - np.cos(theta))],
                [0, 1, (v/omega) * (np.sin(theta + omega*dt) - np.sin(theta))],
                [0, 0, 1]
            ])

        # Process noise covariance Q
        # Noise increases with distance traveled
        distance = abs(v) * dt
        rotation = abs(omega) * dt
        
        drift_noise = LOCALIZATION_CONFIG['ekf']['motion_noise'].get('drift', 0.05)
        
        theta_noise_sq = (self.motion_noise['rotation'] * rotation)**2 + \
                        (drift_noise * distance)**2

        Q = np.diag([
            (self.motion_noise['forward'] * distance)**2,
            (self.motion_noise['forward'] * distance)**2,
            theta_noise_sq
        ])

        # Covariance prediction: P = F * P * F^T + Q
        self.P = F @ self.P @ F.T + Q

        # Update state
        self.state = np.array([x_new, y_new, theta_new])

        # Store history
        self.state_history.append(self.get_state())
        self.covariance_history.append(self.P.copy())

    def get_state(self) -> RobotState:
        """Get current state estimate as RobotState with covariance"""
        state = RobotState(self.state[0], self.state[1], self.state[2])
        state.covariance = self.P.copy()
        return state

    def get_uncertainty(self) -> Tuple[float, float, float]:
        """
        Get current uncertainty (standard deviations)
        Returns: (σ_x, σ_y, σ_θ)
        """
        return (
            np.sqrt(self.P[0, 0]),
            np.sqrt(self.P[1, 1]),
            np.sqrt(self.P[2, 2])
        )

    def correct_with_rgb(self, 
                         sensor_readings: Dict[str, Tuple[int, int, int]], 
                         sensor_offsets: Dict[str, Tuple[float, float]],
                         field: WRO2019FieldImage):
        """
        Continuous Direct EKF Correction using RGB Intensity.
        
        Args:
            sensor_readings: Dict {name: (r,g,b)} from actual sensors
            sensor_offsets: Dict {name: (x_body, y_body)} sensor mounting positions
                            x_body: forward, y_body: left
            field: Field image for map lookups
        """
        # 1. Convert RGB readings to Intensity (0-255, where 0=black, 255=white)
        
        corrections_made = 0
        
        for name, reading in sensor_readings.items():
            if name not in sensor_offsets:
                continue
                
            # Calculate measured intensity (scalar z)
            # Invert so 1.0 = Black Line, 0.0 = White Field
            measured_intensity = np.mean(reading)
            z = 1.0 - (measured_intensity / 255.0)
            
            # Skip if we are clearly in open white space
            if z < 0.1: 
                continue
                
            # 2. Predict Measurement h(x)
            # offset is (x_body, y_body)
            body_x, body_y = sensor_offsets[name]
            
            pred_sensor_pos = self._compute_sensor_position(
                self.state[0], self.state[1], self.state[2],
                body_x, body_y
            )
            
            # Get expected RGB from map
            expected_rgb = self.color_sensor.get_rgb_reading(
                pred_sensor_pos[0], pred_sensor_pos[1], field, add_noise=False
            )
            expected_intensity = np.mean(expected_rgb)
            h = 1.0 - (expected_intensity / 255.0)
            
            # Innovation y = z - h
            y = z - h
            
            # 3. Compute Jacobian H = dh/dx
            # dh/dx = (dh/dsensor) * (dsensor/dx_state)
            
            # Numerical gradient of map intensity
            # Perturb sensor position slightly to find local gradient
            # Increased to 2cm to find lines even if slightly off
            epsilon = 0.02
            
            # Intensity at x + eps
            rgb_dx = self.color_sensor.get_rgb_reading(
                pred_sensor_pos[0] + epsilon, pred_sensor_pos[1], field, add_noise=False
            )
            h_dx = 1.0 - (np.mean(rgb_dx) / 255.0)
            
            # Intensity at y + eps
            rgb_dy = self.color_sensor.get_rgb_reading(
                pred_sensor_pos[0], pred_sensor_pos[1] + epsilon, field, add_noise=False
            )
            h_dy = 1.0 - (np.mean(rgb_dy) / 255.0)
            
            # Gradient: [dh/ds_x, dh/ds_y]
            grad_x = (h_dx - h) / epsilon
            grad_y = (h_dy - h) / epsilon
            
            # Jacobian of sensor position w.r.t robot state
            # s_x = x + x_b cos(th) - y_b sin(th)
            # s_y = y + x_b sin(th) + y_b cos(th)
            theta = self.state[2]
            
            # ds_x/dtheta = -x_b sin(th) - y_b cos(th)
            # ds_y/dtheta =  x_b cos(th) - y_b sin(th)
            
            dsx_dtheta = -body_x * np.sin(theta) - body_y * np.cos(theta)
            dsy_dtheta =  body_x * np.cos(theta) - body_y * np.sin(theta)
            
            # J_pos = [ds_x/dx, ds_x/dy, ds_x/dtheta]
            #         [ds_y/dx, ds_y/dy, ds_y/dtheta]
            J_pos = np.array([
                [1.0, 0.0, dsx_dtheta],
                [0.0, 1.0, dsy_dtheta]
            ])
            
            # Chain rule: H = [grad_x, grad_y] @ J_pos
            H = np.array([grad_x, grad_y]) @ J_pos
            H = H.reshape(1, 3)
            
            # 4. Update Step
            sigma_z = 5.0 / 255.0
            R = np.array([[sigma_z**2]])
            
            S = H @ self.P @ H.T + R
            
            try:
                K = self.P @ H.T @ np.linalg.inv(S)
            except np.linalg.LinAlgError:
                continue
                
            # Mahalanobis gating
            M = (y**2) / S[0,0]
            if M > 16.0: # 4 sigma
                continue
                
            correction = (K * y).flatten()
            self.state = self.state + correction
            
            # Normalize theta
            self.state[2] = np.arctan2(np.sin(self.state[2]), np.cos(self.state[2]))
            
            # Update P
            I = np.eye(3)
            self.P = (I - K @ H) @ self.P
            
            corrections_made += 1
            
        return corrections_made

    def _compute_sensor_position(self, x, y, theta, body_x, body_y):
        """
        Compute sensor position in global frame.
        Standard transformation:
        [x_g]   [cos -sin] [x_b]   [x]
        [y_g] = [sin  cos] [y_b] + [y]
        """
        sensor_x = x + body_x * np.cos(theta) - body_y * np.sin(theta)
        sensor_y = y + body_x * np.sin(theta) + body_y * np.cos(theta)
        return (sensor_x, sensor_y)

    def visualize_uncertainty(self, ax, color='blue', alpha=0.3):
        """Visualize uncertainty ellipse on plot"""
        from matplotlib.patches import Ellipse

        x, y, theta = self.state

        # Get 2D position covariance
        cov_xy = self.P[0:2, 0:2]

        # Eigenvalues and eigenvectors (for ellipse)
        eigenvalues, eigenvectors = np.linalg.eig(cov_xy)

        # Sort by eigenvalue
        order = eigenvalues.argsort()[::-1]
        eigenvalues = eigenvalues[order]
        eigenvectors = eigenvectors[:, order]

        # Angle of ellipse
        angle = np.degrees(np.arctan2(eigenvectors[1, 0], eigenvectors[0, 0]))

        # Width and height (2-sigma = 95% confidence)
        width, height = 2 * 2 * np.sqrt(eigenvalues)

        # Draw ellipse
        ellipse = Ellipse((x, y), width, height, angle=angle,
                         facecolor=color, edgecolor=color,
                         alpha=alpha, linewidth=2)
        ax.add_patch(ellipse)

        # Draw heading uncertainty
        theta_std = np.sqrt(self.P[2, 2])
        arrow_length = 0.1

        # Draw mean heading
        ax.arrow(x, y,
                arrow_length * np.cos(theta),
                arrow_length * np.sin(theta),
                head_width=0.02, head_length=0.015,
                fc=color, ec=color, linewidth=2)

        # Draw ±1σ heading uncertainty
        for sign in [-1, 1]:
            theta_bound = theta + sign * theta_std
            ax.arrow(x, y,
                    arrow_length * 0.7 * np.cos(theta_bound),
                    arrow_length * 0.7 * np.sin(theta_bound),
                    head_width=0.015, head_length=0.01,
                    fc=color, ec=color, alpha=0.5, linewidth=1)
