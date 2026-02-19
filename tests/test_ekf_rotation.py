"""
Animated EKF Rotation Benchmark Test

Shows real-time visualization of the robot rotating on the field with:
- Robot body and heading visualization
- Sensor positions (left, right, rear)
- Ground truth vs EKF estimate
- Heading error plot updating in real-time
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

from src.navigation.localization.ekf import ExtendedKalmanFilter
from src.common.robot_state import RobotState
from src.game.field_image import WRO2019FieldImage
from src.hardware.robot import DifferentialDriveRobot
from src.hardware.sensors import SensorSuite, ColorSensor
from src.system.robot_system import RobotSystem
from src.config import LOCALIZATION_CONFIG, ROBOT_CONFIG, SENSOR_CONFIG, ENCODER_CONFIG
from src.visualization.robot_visualizer import RobotVisualizer

class RotationTestAnimation:
    """Animated rotation test for EKF"""

    def __init__(self, field, start_x, start_y, rotation_speed=2.0, total_rotations=2.0, dt=0.05):
        self.field = field
        self.start_x = start_x
        self.start_y = start_y
        self.rotation_speed = rotation_speed
        self.total_rotations = total_rotations
        self.dt = dt
        self.total_time = total_rotations * 2 * np.pi / rotation_speed

        # Initialize robot, sensors, and EKF via RobotSystem orchestrator
        initial_state = RobotState(start_x, start_y, 0.0)
        robot = DifferentialDriveRobot(initial_state=initial_state)
        sensors = SensorSuite(robot)
        ekf = ExtendedKalmanFilter(
            initial_state=initial_state,
            initial_uncertainty=LOCALIZATION_CONFIG['ekf']['initial_uncertainty'],
            motion_noise=LOCALIZATION_CONFIG['ekf']['motion_noise'],
            color_sensor=ColorSensor(detection_radius=SENSOR_CONFIG['color_sensor_detection_radius'])
        )

        # Create RobotSystem orchestrator (no controller needed for direct velocity control)
        self.robot_system = RobotSystem(robot, sensors, ekf, field)

        # Motion parameters
        self.v = 0.0
        self.omega = rotation_speed

        # Data storage
        self.current_time = 0.0
        self.times = []
        self.true_headings = []
        self.ekf_headings = []
        self.heading_errors = []
        self.heading_uncertainties = []
        self.sensor_readings_history = []
        self.corrections_history = []
        self.previous_corrections_count = 0  # Track delta of cumulative counter

        # Setup figure
        self.setup_figure()

    def setup_figure(self):
        """Create the figure and axes"""
        self.fig = plt.figure(figsize=(16, 8))

        # Left: Field view with robot
        self.ax_field = plt.subplot(1, 2, 1)

        # Show field image zoomed in around robot
        zoom_size = 0.28  # meters
        self.field.visualize_region(
            self.ax_field,
            x_range=(self.start_x - zoom_size, self.start_x + zoom_size),
            y_range=(self.start_y - zoom_size, self.start_y + zoom_size),
            alpha=0.8
        )
        self.ax_field.set_aspect('equal')
        self.ax_field.set_title('Robot Rotation on Field (Black = Lines)')

        # Create robot visualizers using new reusable class
        # Ground truth robot (blue)
        self.robot_viz = RobotVisualizer(
            self.ax_field,
            show_body=True,
            show_wheels=True,
            show_heading=True,
            show_sensors=True,
            show_trail=False,
            body_color='lightblue',
            body_edgecolor='darkblue',
            heading_color='blue',
            alpha=0.8
        )

        # EKF estimate robot (red, more transparent)
        self.ekf_viz = RobotVisualizer(
            self.ax_field,
            show_body=False,  # Don't show body for EKF (avoid clutter)
            show_wheels=False,
            show_heading=True,
            show_sensors=False,
            show_trail=False,
            heading_color='red',
            alpha=0.7
        )

        # Add legend manually (visualizers don't auto-create labels)
        from matplotlib.lines import Line2D
        legend_elements = [
            Line2D([0], [0], color='blue', lw=2, label='Ground Truth'),
            Line2D([0], [0], color='red', lw=2, linestyle='--', label='EKF Estimate')
        ]
        self.ax_field.legend(handles=legend_elements, loc='upper right')

        # Right: Heading error plot
        self.ax_error = plt.subplot(2, 2, 2)
        self.ax_error.set_xlim(0, self.total_time)
        self.ax_error.set_ylim(-5, 5)
        self.ax_error.set_xlabel('Time (s)')
        self.ax_error.set_ylabel('Heading Error (degrees)')
        self.ax_error.set_title('Heading Error vs Time')
        self.ax_error.grid(True, alpha=0.3)
        self.ax_error.axhline(0, color='black', linewidth=0.5)
        self.error_line, = self.ax_error.plot([], [], 'r-', linewidth=2)
        self.uncertainty_band = None

        # Bottom right: Sensor readings
        self.ax_sensors = plt.subplot(2, 2, 4)
        self.ax_sensors.set_xlim(0, self.total_time)
        self.ax_sensors.set_ylim(0, 260)
        self.ax_sensors.set_xlabel('Time (s)')
        self.ax_sensors.set_ylabel('RGB Intensity (0=black, 255=white)')
        self.ax_sensors.set_title('Sensor Readings (Should alternate black/white)')
        self.ax_sensors.grid(True, alpha=0.3)
        self.sensor_lines = {
            'left': self.ax_sensors.plot([], [], 'g-', linewidth=1, label='Left', alpha=0.7)[0],
            'right': self.ax_sensors.plot([], [], 'b-', linewidth=1, label='Right', alpha=0.7)[0],
            'rear': self.ax_sensors.plot([], [], 'y-', linewidth=1, label='Rear', alpha=0.7)[0],
        }
        self.ax_sensors.legend()

        # Text info
        self.info_text = self.ax_field.text(
            0.02, 0.98, '', transform=self.ax_field.transAxes,
            verticalalignment='top', fontfamily='monospace',
            bbox=dict(boxstyle='round', facecolor='white', alpha=0.8)
        )

        plt.tight_layout()

    def update(self, frame):
        """Update animation frame"""
        if self.current_time >= self.total_time:
            return

        # Execute complete control cycle via RobotSystem orchestrator
        # (Motion → Encoders → Prediction → Sensors → Correction)
        self.robot_system.execute_control_step(self.v, self.omega, self.dt)

        # Get states via RobotSystem API
        true_state = self.robot_system.get_true_state()
        ekf_state = self.robot_system.get_state_estimate()

        # Compute heading error
        heading_error = np.arctan2(
            np.sin(ekf_state.theta - true_state.theta),
            np.cos(ekf_state.theta - true_state.theta)
        )

        sigma_x, sigma_y, sigma_theta = self.robot_system.ekf.get_uncertainty()

        # Get sensor data for visualization
        # Use cached positions from RobotSystem (computed once per control step)
        sensor_positions = self.robot_system.sensor_positions
        rgb_readings = self.robot_system.sensors.read_color_sensors_rgb(self.field, sensor_positions)

        # Store data
        self.times.append(self.current_time)
        self.true_headings.append(true_state.theta)
        self.ekf_headings.append(ekf_state.theta)
        self.heading_errors.append(heading_error)
        self.heading_uncertainties.append(sigma_theta)
        self.sensor_readings_history.append(rgb_readings)

        # Update robot visualizations using efficient visualizer classes
        # Ground truth robot (blue, with sensors that change color based on readings)
        self.robot_viz.update(
            true_state,
            sensor_positions=sensor_positions,
            sensor_readings=rgb_readings,
            append_trail=False
        )

        # EKF estimate robot (red heading arrow only)
        self.ekf_viz.update(
            ekf_state,
            append_trail=False
        )

        # Update heading error plot
        self.error_line.set_data(self.times, np.degrees(self.heading_errors))

        # Update uncertainty band
        if self.uncertainty_band:
            self.uncertainty_band.remove()
        if len(self.times) > 1:
            errors_deg = np.degrees(self.heading_errors)
            uncert_deg = np.degrees(self.heading_uncertainties)
            self.uncertainty_band = self.ax_error.fill_between(
                self.times,
                np.array(errors_deg) - np.array(uncert_deg),
                np.array(errors_deg) + np.array(uncert_deg),
                alpha=0.3, color='orange'
            )

        # Update sensor readings plot
        for sensor_name, line in self.sensor_lines.items():
            if sensor_name in rgb_readings:
                intensities = [np.mean(reading[sensor_name]) for reading in self.sensor_readings_history]
                line.set_data(self.times, intensities)

        # Update info text
        info = f"Time: {self.current_time:.2f}s / {self.total_time:.2f}s\n"
        info += f"θ_true: {np.degrees(true_state.theta):6.1f}°\n"
        info += f"θ_ekf:  {np.degrees(ekf_state.theta):6.1f}°\n"
        info += f"Error:  {np.degrees(heading_error):6.2f}°\n"
        info += f"σ_θ:    {np.degrees(sigma_theta):6.2f}°\n"
        self.info_text.set_text(info)

        self.current_time += self.dt

        # Note: Return value not critical since we use blit=False in FuncAnimation
        return [self.error_line, self.info_text]

    def run(self, save_video=False):
        """Run the animation"""
        num_frames = int(self.total_time / self.dt)

        # Create animation
        anim = FuncAnimation(
            self.fig, self.update, frames=num_frames,
            interval=self.dt * 1000,  # milliseconds
            blit=False, repeat=False
        )

        if save_video:
            print("Saving animation to rotation_test.mp4...")
            anim.save('rotation_test.mp4', writer='ffmpeg', fps=20, dpi=100)
            print("Video saved!")

        plt.show()

        # Print final statistics
        print("\n" + "="*70)
        print("FINAL RESULTS")
        print("="*70)

        heading_errors_deg = np.degrees(self.heading_errors)
        mean_error = np.mean(np.abs(heading_errors_deg))
        max_error = np.max(np.abs(heading_errors_deg))
        rms_error = np.sqrt(np.mean(np.array(heading_errors_deg)**2))

        print(f"Heading Error:")
        print(f"  Mean: {mean_error:.2f}°")
        print(f"  Max:  {max_error:.2f}°")
        print(f"  RMS:  {rms_error:.2f}°")
        print(f"\nTotal corrections: {sum(self.corrections_history)}")
        if len(self.corrections_history) > 0:
            print(f"Correction rate: {sum(self.corrections_history)/len(self.corrections_history):.2f} per timestep")
        else:
            print(f"Correction rate: N/A (no data collected)")


if __name__ == "__main__":
    print("\n" + "="*70)
    print("ANIMATED EKF ROTATION BENCHMARK")
    print("="*70)

    # Load field
    field = WRO2019FieldImage()

    # Use specified cross position (pixel coordinates: 884, 1078)
    #pixel_x, pixel_y = 884, 1078
    # pixel_x, pixel_y = 1962, 426
    pixel_x, pixel_y = 1800, 426
    start_x, start_y = field.pixels_to_meters(pixel_x, pixel_y)

    # Create and run animation
    anim = RotationTestAnimation(
        field,
        start_x, start_y,
        rotation_speed=3.0,  # rad/s
        total_rotations=2.0,
        dt=0.05
    )

    anim.run(save_video=False)  # Set to True to save MP4
