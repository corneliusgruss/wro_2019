"""
Sensor models for WRO robot challenge
Includes color sensors and encoder models
"""

import numpy as np
from typing import Tuple, Dict, Optional

from src.hardware.robot import DifferentialDriveRobot
from src.game.field_image import WRO2019FieldImage
from src.config import SENSOR_CONFIG, ENCODER_CONFIG

class ColorSensor:
    """
    Model for color sensor detecting black lines
    Includes realistic noise and detection characteristics
    """
    def __init__(self, detection_radius: float = SENSOR_CONFIG['color_sensor_detection_radius']):
        self.detection_radius = detection_radius

    def get_rgb_reading(self, x: float, y: float, field: WRO2019FieldImage, add_noise: bool = True) -> Tuple[int, int, int]:
        """
        Get RGB reading from color sensor at position (x, y)

        Simulates a real LEGO color sensor with circular aperture:
        - Samples points in a circular pattern within detection radius
        - Applies Gaussian weighting (center samples weighted more)
        - Adds realistic sensor noise (optional, for actual readings)
        - Integrates light over the entire sensing area

        Args:
            x, y: Position in meters
            field: Field image to sample from
            add_noise: If True, add sensor noise (default). Set False for EKF predictions.

        Returns:
            (R, G, B) tuple with values in range [0, 255]
        """
        # Sample points in concentric circles (more realistic than grid)
        rgb_samples = []
        weights = []

        # Center point has highest weight
        try:
            center_rgb = field.get_color_at(x, y)
            rgb_samples.append(center_rgb)
            weights.append(1.0)
        except:
            rgb_samples.append((255, 255, 255))
            weights.append(1.0)

        # Sample at different radii with decreasing weights
        num_angles = 16  # 16 points per ring (was 8 - under-sampled!)
        num_rings = 5    # 5 concentric rings (was 3 - under-sampled!)

        for ring in range(1, num_rings + 1):
            radius = self.detection_radius * (ring / num_rings)
            # Gaussian weighting: points farther from center have less weight
            weight = np.exp(-2 * (ring / num_rings) ** 2)

            for angle_idx in range(num_angles):
                angle = 2 * np.pi * angle_idx / num_angles
                sample_x = x + radius * np.cos(angle)
                sample_y = y + radius * np.sin(angle)

                try:
                    rgb = field.get_color_at(sample_x, sample_y)
                    rgb_samples.append(rgb)
                    weights.append(weight)
                except:
                    # Out of bounds, assume white
                    rgb_samples.append((255, 255, 255))
                    weights.append(weight)

        # Normalize weights
        total_weight = sum(weights)
        weights = [w / total_weight for w in weights]

        # Weighted average of RGB values
        avg_r = sum(rgb[0] * w for rgb, w in zip(rgb_samples, weights))
        avg_g = sum(rgb[1] * w for rgb, w in zip(rgb_samples, weights))
        avg_b = sum(rgb[2] * w for rgb, w in zip(rgb_samples, weights))

        # Optionally add sensor noise (for actual readings, not EKF predictions)
        if add_noise:
            noise_std = SENSOR_CONFIG['color_sensor_noise_std']
            noisy_r = avg_r + np.random.normal(0, noise_std)
            noisy_g = avg_g + np.random.normal(0, noise_std)
            noisy_b = avg_b + np.random.normal(0, noise_std)
        else:
            # No noise for EKF predictions (expected value)
            noisy_r = avg_r
            noisy_g = avg_g
            noisy_b = avg_b

        # Clip to valid range
        r = int(np.clip(noisy_r, 0, 255))
        g = int(np.clip(noisy_g, 0, 255))
        b = int(np.clip(noisy_b, 0, 255))

        return (r, g, b)

class EncoderSensor:
    """
    Industry-standard wheel encoder model with realistic quantization and noise

    Models a quadrature encoder attached to a wheel, providing:
    - Integer tick counts (quantization effects)
    - Systematic calibration errors (wheel radius uncertainty)
    - Random measurement noise (slip, jitter)
    - Stateful tick accumulation

    This matches how real differential drive robots (TurtleBot, ROS navigation)
    handle wheel odometry.
    """
    def __init__(self,
                 resolution: int = None,
                 systematic_error: float = None,
                 random_noise: float = None,
                 quantization: bool = None):
        """
        Initialize encoder with industry-standard parameters

        Args:
            resolution: Ticks per wheel revolution (default from ENCODER_CONFIG)
            systematic_error: Calibration error fraction (default 0.005 = 0.5%)
            random_noise: Random noise fraction (default 0.002 = 0.2%)
            quantization: Enable integer rounding (default True)
        """
        # Load defaults from config if not specified
        if resolution is None:
            resolution = ENCODER_CONFIG['resolution']
        if systematic_error is None:
            systematic_error = ENCODER_CONFIG['systematic_error']
        if random_noise is None:
            random_noise = ENCODER_CONFIG['random_noise']
        if quantization is None:
            quantization = ENCODER_CONFIG['quantization']

        self.resolution = resolution
        self.systematic_error = systematic_error
        self.random_noise = random_noise
        self.quantization = quantization

        # State variables (industry-standard stateful encoder)
        self.accumulated_ticks = 0.0      # Ticks accumulated since last read (fractional)
        self.fractional_remainder = 0.0   # Sub-tick remainder for quantization accuracy

    def update(self, wheel_rotation_radians: float) -> None:
        """
        Update encoder with new wheel rotation

        This models the physical encoder accumulating ticks as the wheel rotates.
        Call this when the wheel moves, then use read_delta() to get measurements.

        Args:
            wheel_rotation_radians: Actual wheel rotation since last update (radians)
        """
        # Convert radians to ideal ticks
        ideal_ticks = (wheel_rotation_radians / (2 * np.pi)) * self.resolution

        # Apply systematic error (calibration, wheel radius uncertainty)
        # This is PERSISTENT - same bias over time (realistic!)
        ticks_with_systematic = ideal_ticks * (1 + np.random.normal(0, self.systematic_error))

        # Apply random noise (slip, encoder jitter, quantization)
        ticks_with_noise = ticks_with_systematic + np.random.normal(0, self.random_noise * self.resolution)

        # Accumulate ticks (fractional for now)
        self.accumulated_ticks += ticks_with_noise

    def read_delta(self) -> int:
        """
        Read encoder tick delta since last read

        This is what the robot's control system would call to get odometry measurements.
        Returns integer ticks (quantization!) to match real encoder hardware.

        Returns:
            Integer tick delta since last read (can be negative for reverse motion)
        """
        if self.quantization:
            # Realistic: Only report integer ticks
            # Fractional ticks accumulate in remainder (sub-tick precision)
            total_ticks_with_remainder = self.accumulated_ticks + self.fractional_remainder
            integer_ticks = int(np.round(total_ticks_with_remainder))

            # Calculate delta (how many ticks since last read)
            tick_delta = integer_ticks

            # Update remainder for next read (maintains sub-tick accuracy)
            # Remainder = fractional part left over after rounding
            self.fractional_remainder = total_ticks_with_remainder - integer_ticks

            # Reset accumulated ticks for next cycle (delta-based operation)
            self.accumulated_ticks = 0.0

            return tick_delta
        else:
            # Idealized: Report fractional ticks (for testing/debugging)
            tick_delta = int(np.round(self.accumulated_ticks))
            self.accumulated_ticks = 0.0
            return tick_delta

    def reset(self) -> None:
        """
        Reset encoder to zero (re-zeroing operation)

        This is like the robot's encoder reset command in real systems.
        """
        self.accumulated_ticks = 0.0
        self.fractional_remainder = 0.0

    def get_total_ticks(self) -> int:
        """
        Get current accumulated ticks (for debugging)

        Returns:
            Current integer ticks accumulated (before next read)
        """
        return int(np.round(self.accumulated_ticks + self.fractional_remainder))

class SensorSuite:
    """
    Complete sensor suite for the WRO robot.

    Follows clean dependency injection pattern - allows testing with
    custom configs while defaulting to global configs for production use.
    """
    def __init__(
        self,
        robot: DifferentialDriveRobot,
        sensor_config: Optional[Dict] = None,
        encoder_config: Optional[Dict] = None
    ):
        """
        Initialize sensor suite with optional config injection.

        Args:
            robot: Robot instance to attach sensors to
            sensor_config: Color sensor parameters (defaults to SENSOR_CONFIG)
            encoder_config: Encoder parameters (defaults to ENCODER_CONFIG)
        """
        # Use provided configs or fall back to globals
        if sensor_config is None:
            sensor_config = SENSOR_CONFIG
        if encoder_config is None:
            encoder_config = ENCODER_CONFIG

        self.robot = robot

        # Two color sensors for line following
        detection_radius = sensor_config.get('color_sensor_detection_radius', SENSOR_CONFIG['color_sensor_detection_radius'])
        self.left_color_sensor = ColorSensor(detection_radius=detection_radius)
        self.right_color_sensor = ColorSensor(detection_radius=detection_radius)
        # Rear sensor for heading correction
        self.rear_color_sensor = ColorSensor(detection_radius=detection_radius)

        # Encoders (stateful odometry sensors)
        self.left_encoder = EncoderSensor(
            resolution=encoder_config.get('resolution', ENCODER_CONFIG['resolution']),
            systematic_error=encoder_config.get('systematic_error', ENCODER_CONFIG['systematic_error']),
            random_noise=encoder_config.get('random_noise', ENCODER_CONFIG['random_noise']),
            quantization=encoder_config.get('quantization', ENCODER_CONFIG['quantization'])
        )
        self.right_encoder = EncoderSensor(
            resolution=encoder_config.get('resolution', ENCODER_CONFIG['resolution']),
            systematic_error=encoder_config.get('systematic_error', ENCODER_CONFIG['systematic_error']),
            random_noise=encoder_config.get('random_noise', ENCODER_CONFIG['random_noise']),
            quantization=encoder_config.get('quantization', ENCODER_CONFIG['quantization'])
        )

    def read_color_sensors_rgb(self, field: WRO2019FieldImage,
                                sensor_positions=None) -> Dict[str, Tuple[int, int, int]]:
        """
        Read RGB values from all color sensors

        Args:
            field: Field image to sample colors from
            sensor_positions: Optional pre-computed sensor positions dict.
                            If None, will compute from robot (backward compatible).
                            Best practice: Pass cached positions from RobotSystem.

        Returns:
            Dict with keys 'left', 'right', 'rear' and (R, G, B) values
        """
        # Use provided positions or compute if not provided
        if sensor_positions is None:
            sensor_positions = self.robot.get_sensor_positions()

        # Sample RGB at each sensor position
        readings = {
            'left': self.left_color_sensor.get_rgb_reading(
                sensor_positions['left'][0], sensor_positions['left'][1], field),
            'right': self.right_color_sensor.get_rgb_reading(
                sensor_positions['right'][0], sensor_positions['right'][1], field)
        }

        # Rear sensor may not always be present
        if 'rear' in sensor_positions:
            readings['rear'] = self.rear_color_sensor.get_rgb_reading(
                sensor_positions['rear'][0], sensor_positions['rear'][1], field)

        return readings

    def update_encoders(self, left_rotation: float, right_rotation: float) -> None:
        """
        Update both wheel encoders with rotation measurements.

        This is the batch interface for encoder updates - cleaner than accessing
        individual encoders in simulation code. Matches industry pattern of
        treating encoder pair as a single odometry sensor unit.

        Args:
            left_rotation: Left wheel rotation in radians
            right_rotation: Right wheel rotation in radians
        """
        self.left_encoder.update(left_rotation)
        self.right_encoder.update(right_rotation)

    def read_encoder_deltas(self) -> Tuple[int, int]:
        """
        Read encoder tick deltas from both wheels.

        Industry-standard batch interface for differential drive odometry.
        Returns integer tick counts from both encoders in one call.

        Returns:
            (left_ticks, right_ticks): Integer tick deltas since last read
        """
        left_ticks = self.left_encoder.read_delta()
        right_ticks = self.right_encoder.read_delta()
        return left_ticks, right_ticks