"""
Efficient Robot Visualizer for matplotlib animations

Industry-standard visualization layer that separates artist creation from updates.
Follows matplotlib animation best practices and ROS RViz patterns.

Key Features:
- Create artists once, update data each frame (efficient)
- Consistent robot appearance across all visualizations
- Configurable visibility options
- Support for ground truth vs EKF estimate rendering
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, Circle, FancyArrow
from matplotlib.lines import Line2D
from typing import Optional, Tuple, Dict

from src.common.robot_state import RobotState
from src.config import ROBOT_CONFIG, SENSOR_CONFIG


class RobotVisualizer:
    """
    Efficient robot visualizer for matplotlib animations.

    Creates matplotlib artists once and updates their data each frame,
    avoiding expensive patch recreation. Suitable for real-time animation.

    Usage:
        # Create visualizer (once)
        viz = RobotVisualizer(ax, show_sensors=True, show_trail=True)

        # Update each frame (fast!)
        viz.update(robot.true_state, sensor_positions=robot.get_sensor_positions())
    """

    def __init__(
        self,
        ax: plt.Axes,
        show_body: bool = True,
        show_wheels: bool = True,
        show_heading: bool = True,
        show_sensors: bool = True,
        show_trail: bool = False,
        body_color: str = 'lightblue',
        body_edgecolor: str = 'darkblue',
        heading_color: str = 'blue',
        alpha: float = 0.8,
        robot_config: Optional[Dict] = None,
        sensor_config: Optional[Dict] = None
    ):
        """
        Initialize robot visualizer with matplotlib artists.

        Args:
            ax: Matplotlib axes to draw on
            show_body: Show robot body polygon
            show_wheels: Show wheel rectangles
            show_heading: Show heading arrow
            show_sensors: Show sensor position markers
            show_trail: Show trajectory trail
            body_color: Fill color for robot body
            body_edgecolor: Edge color for robot body
            heading_color: Color for heading arrow
            alpha: Transparency (0=transparent, 1=opaque)
            robot_config: Robot geometry parameters (defaults to ROBOT_CONFIG)
            sensor_config: Sensor placement parameters (defaults to SENSOR_CONFIG)
        """
        self.ax = ax
        self.show_body = show_body
        self.show_wheels = show_wheels
        self.show_heading = show_heading
        self.show_sensors = show_sensors
        self.show_trail = show_trail

        # Load configuration
        if robot_config is None:
            robot_config = ROBOT_CONFIG
        if sensor_config is None:
            sensor_config = SENSOR_CONFIG

        self.body_width = robot_config['body_width']
        self.body_length = robot_config['body_length']
        self.wheel_base = robot_config['wheel_base']
        self.wheel_radius = robot_config['wheel_radius']
        self.wheel_width = robot_config['wheel_width']

        # Create artists (once!)
        self.body_patch = None
        self.wheel_patches = []
        self.heading_arrow = None
        self.front_indicator = None
        self.sensor_markers = {}
        self.trail_line = None
        self.trail_data_x = []
        self.trail_data_y = []

        # Robot body (polygon)
        if self.show_body:
            body_corners = np.array([
                [-self.body_length/2, -self.body_width/2],
                [self.body_length/2, -self.body_width/2],
                [self.body_length/2, self.body_width/2],
                [-self.body_length/2, self.body_width/2],
            ])
            self.body_patch = Polygon(
                body_corners, closed=True,
                facecolor=body_color, edgecolor=body_edgecolor,
                linewidth=2, alpha=alpha, zorder=5
            )
            self.ax.add_patch(self.body_patch)

            # Front indicator (small triangle at front of robot)
            front_indicator = np.array([
                [self.body_length/2, 0],
                [self.body_length/2 - 0.02, 0.015],
                [self.body_length/2 - 0.02, -0.015],
            ])
            self.front_indicator = Polygon(
                front_indicator, closed=True,
                facecolor='red', edgecolor='darkred',
                linewidth=1, alpha=alpha, zorder=6
            )
            self.ax.add_patch(self.front_indicator)

        # Wheels
        if self.show_wheels:
            wheel_rect = np.array([
                [-self.wheel_radius, -self.wheel_width/2],
                [self.wheel_radius, -self.wheel_width/2],
                [self.wheel_radius, self.wheel_width/2],
                [-self.wheel_radius, self.wheel_width/2],
            ])
            # Left wheel
            left_wheel = Polygon(
                wheel_rect, closed=True,
                facecolor='black', edgecolor='black',
                linewidth=1, alpha=alpha, zorder=6
            )
            self.ax.add_patch(left_wheel)
            self.wheel_patches.append(left_wheel)

            # Right wheel
            right_wheel = Polygon(
                wheel_rect, closed=True,
                facecolor='black', edgecolor='black',
                linewidth=1, alpha=alpha, zorder=6
            )
            self.ax.add_patch(right_wheel)
            self.wheel_patches.append(right_wheel)

        # Heading arrow
        if self.show_heading:
            self.heading_arrow = FancyArrow(
                0, 0, 0.1, 0,  # Will be updated in update()
                width=0.02, head_width=0.04, head_length=0.03,
                fc=heading_color, ec=heading_color,
                alpha=alpha, zorder=7
            )
            self.ax.add_patch(self.heading_arrow)

        # Sensor markers
        if self.show_sensors:
            # Create sensor markers (will be positioned in update())
            self.sensor_markers['left'] = Circle(
                (0, 0), 0.015,
                facecolor='green', alpha=0.7,
                edgecolor='darkgreen', linewidth=1.5,
                zorder=10
            )
            self.ax.add_patch(self.sensor_markers['left'])

            self.sensor_markers['right'] = Circle(
                (0, 0), 0.015,
                facecolor='green', alpha=0.7,
                edgecolor='darkgreen', linewidth=1.5,
                zorder=10
            )
            self.ax.add_patch(self.sensor_markers['right'])

            self.sensor_markers['rear'] = Circle(
                (0, 0), 0.015,
                facecolor='yellow', alpha=0.7,
                edgecolor='orange', linewidth=1.5,
                zorder=10
            )
            self.ax.add_patch(self.sensor_markers['rear'])

        # Trail line
        if self.show_trail:
            self.trail_line, = self.ax.plot(
                [], [], 'b-', alpha=0.3, linewidth=2, zorder=3
            )

    def update(
        self,
        state: RobotState,
        sensor_positions: Optional[Dict[str, Tuple[float, float]]] = None,
        sensor_readings: Optional[Dict[str, Tuple[int, int, int]]] = None,
        append_trail: bool = True
    ):
        """
        Update robot visualization with new state (efficient - no recreation!).

        Args:
            state: Robot state (x, y, theta)
            sensor_positions: Dict of sensor positions {name: (x, y)}
            sensor_readings: Dict of RGB readings {name: (r, g, b)} for coloring sensors
            append_trail: Whether to add current position to trail
        """
        x, y, theta = state.x, state.y, state.theta

        # Rotation matrix
        cos_theta = np.cos(theta)
        sin_theta = np.sin(theta)
        rotation = np.array([
            [cos_theta, -sin_theta],
            [sin_theta, cos_theta]
        ])

        # Update body
        if self.body_patch:
            body_corners_local = np.array([
                [-self.body_length/2, -self.body_width/2],
                [self.body_length/2, -self.body_width/2],
                [self.body_length/2, self.body_width/2],
                [-self.body_length/2, self.body_width/2],
            ])
            body_corners_global = (rotation @ body_corners_local.T).T + np.array([x, y])
            self.body_patch.set_xy(body_corners_global)

        # Update front indicator
        if self.front_indicator:
            front_local = np.array([
                [self.body_length/2, 0],
                [self.body_length/2 - 0.02, 0.015],
                [self.body_length/2 - 0.02, -0.015],
            ])
            front_global = (rotation @ front_local.T).T + np.array([x, y])
            self.front_indicator.set_xy(front_global)

        # Update wheels
        if self.wheel_patches:
            wheel_rect_local = np.array([
                [-self.wheel_radius, -self.wheel_width/2],
                [self.wheel_radius, -self.wheel_width/2],
                [self.wheel_radius, self.wheel_width/2],
                [-self.wheel_radius, self.wheel_width/2],
            ])

            # Left wheel position
            left_wheel_pos_local = np.array([0, self.wheel_base/2])
            left_wheel_pos_global = rotation @ left_wheel_pos_local + np.array([x, y])
            left_wheel_corners = (rotation @ wheel_rect_local.T).T + left_wheel_pos_global
            self.wheel_patches[0].set_xy(left_wheel_corners)

            # Right wheel position
            right_wheel_pos_local = np.array([0, -self.wheel_base/2])
            right_wheel_pos_global = rotation @ right_wheel_pos_local + np.array([x, y])
            right_wheel_corners = (rotation @ wheel_rect_local.T).T + right_wheel_pos_global
            self.wheel_patches[1].set_xy(right_wheel_corners)

        # Update heading arrow
        if self.heading_arrow:
            self.heading_arrow.remove()  # FancyArrow needs recreation (matplotlib limitation)
            arrow_len = 0.12
            dx = arrow_len * cos_theta
            dy = arrow_len * sin_theta
            self.heading_arrow = FancyArrow(
                x, y, dx, dy,
                width=0.02, head_width=0.04, head_length=0.03,
                fc=self.heading_arrow.get_facecolor(),
                ec=self.heading_arrow.get_edgecolor(),
                alpha=self.heading_arrow.get_alpha(),
                zorder=7
            )
            self.ax.add_patch(self.heading_arrow)

        # Update sensor markers
        if self.sensor_markers and sensor_positions:
            for name, marker in self.sensor_markers.items():
                if name in sensor_positions:
                    pos = sensor_positions[name]
                    marker.set_center(pos)

                    # Color sensors based on readings (red=black line, green=white field)
                    if sensor_readings and name in sensor_readings:
                        intensity = np.mean(sensor_readings[name])
                        if intensity < 100:  # Seeing black line
                            marker.set_facecolor('red')
                            marker.set_alpha(1.0)
                        else:  # Seeing white field
                            marker.set_facecolor('green')
                            marker.set_alpha(0.5)

        # Update trail
        if self.trail_line and append_trail:
            self.trail_data_x.append(x)
            self.trail_data_y.append(y)
            self.trail_line.set_data(self.trail_data_x, self.trail_data_y)

    def clear_trail(self):
        """Clear the trajectory trail."""
        self.trail_data_x = []
        self.trail_data_y = []
        if self.trail_line:
            self.trail_line.set_data([], [])

    def set_visibility(
        self,
        body: Optional[bool] = None,
        wheels: Optional[bool] = None,
        heading: Optional[bool] = None,
        sensors: Optional[bool] = None,
        trail: Optional[bool] = None
    ):
        """
        Toggle visibility of robot components.

        Args:
            body: Show/hide robot body
            wheels: Show/hide wheels
            heading: Show/hide heading arrow
            sensors: Show/hide sensor markers
            trail: Show/hide trajectory trail
        """
        if body is not None and self.body_patch:
            self.body_patch.set_visible(body)
            if self.front_indicator:
                self.front_indicator.set_visible(body)

        if wheels is not None:
            for wheel in self.wheel_patches:
                wheel.set_visible(wheels)

        if heading is not None and self.heading_arrow:
            self.heading_arrow.set_visible(heading)

        if sensors is not None:
            for marker in self.sensor_markers.values():
                marker.set_visible(sensors)

        if trail is not None and self.trail_line:
            self.trail_line.set_visible(trail)

    def set_colors(self, body_color: Optional[str] = None, heading_color: Optional[str] = None):
        """
        Change robot colors (useful for distinguishing ground truth vs estimate).

        Args:
            body_color: New body fill color
            heading_color: New heading arrow color
        """
        if body_color and self.body_patch:
            self.body_patch.set_facecolor(body_color)

        if heading_color and self.heading_arrow:
            self.heading_arrow.set_facecolor(heading_color)
            self.heading_arrow.set_edgecolor(heading_color)

    def set_alpha(self, alpha: float):
        """Set transparency for all robot elements."""
        if self.body_patch:
            self.body_patch.set_alpha(alpha)
        if self.front_indicator:
            self.front_indicator.set_alpha(alpha)
        for wheel in self.wheel_patches:
            wheel.set_alpha(alpha)
        if self.heading_arrow:
            self.heading_arrow.set_alpha(alpha)
