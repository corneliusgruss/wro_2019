"""
Animated trajectory test - watch the robot drive a pre-computed trajectory
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
import random
import time
from typing import Optional

# Add the src directory to the Python path
import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), 'src')))

from src.game.field_image import WRO2019FieldImage
from src.hardware.robot import RobotState, DifferentialDriveRobot
from src.navigation.planning.trajectory_library import WRO2019TrajectoryLibrary
from src.game.game_logic import WRO2019Game, GameState
from src.game import routers
from src.navigation.localization.ekf import ExtendedKalmanFilter
from src.hardware.sensors import SensorSuite
from src.navigation.control.tvlqr_controller import TVLQRController, TVLQRConfig
from src.navigation.control.mpc_controller import MPCController
from src.system.robot_system import RobotSystem
from src.config import GAME_TIMING_CONFIG, CONTROLLER_CONFIG, ROBOT_CONFIG
from src.visualization.robot_visualizer import RobotVisualizer
from src.visualization.router_visualizer import RouterVisualizer
from src.visualization.path_visualizer import PathVisualizer
from src.visualization.goal_visualizer import GoalVisualizer
from src.visualization.game_info_visualizer import GameInfoVisualizer

print("=" * 60)
print("WRO 2019 FULL GAME")
print("=" * 60)
print("Watch the robot complete the WRO 2019 challenge!")
print("Close the window when done.")
print("=" * 60)

# Initialize components
field = WRO2019FieldImage()

# Load the trajectory library
try:
    library = WRO2019TrajectoryLibrary.load('data/wro2019_trajectory_library.pkl', field)
except FileNotFoundError:
    print("ERROR: Trajectory library 'data/wro2019_trajectory_library.pkl' not found.")
    print("Please run 'python -m src.navigation.planning.trajectory_library' to generate it first.")
    exit()

# State
current_trajectory_key = None
current_trajectory = None
start_waypoint_name = 'home'
end_waypoint_name = None
robot = DifferentialDriveRobot(initial_state=library.waypoints['home'].to_robot_state())
start_frame = 0 # Frame number when the current trajectory started
dt = 0.1 # 100ms per frame
settling_start_time = None  # Track when robot first entered tolerance zone

# Initialize Game
game = WRO2019Game(field)

# Initialize Matplotlib Visualization (industry-standard pattern: orchestrate from main)
fig, ax = plt.subplots(figsize=(16, 8))
ax.set_xlim(0, field.width)
ax.set_ylim(0, field.height)
ax.set_xlabel('X (meters)')
ax.set_ylabel('Y (meters)')
ax.set_title('WRO 2019 Simulation - Trajectory Optimization')
field.visualize(ax)

# Create visualizer components (once! - efficient artist reuse pattern)
robot_viz = RobotVisualizer(
    ax,
    show_body=True,
    show_wheels=True,
    show_heading=True,
    show_sensors=True,
    show_trail=True,  # Robot trail managed by RobotVisualizer
    body_color='lightblue',
    body_edgecolor='darkblue',
    heading_color='blue',
    alpha=0.8
)
router_viz = RouterVisualizer(ax, num_routers=len(routers.ROUTER_POSITIONS_PX))
path_viz = PathVisualizer(ax)
goal_viz = GoalVisualizer(ax)
info_viz = GameInfoVisualizer(ax)

# EKF estimate visualization (marker + uncertainty ellipse)
# Note: We create the marker once and update it, but uncertainty ellipse must be recreated (matplotlib limitation)
ekf_marker, = ax.plot([], [], 'cx', markersize=12, markeredgewidth=2.5, label='EKF Estimate', zorder=20)
ekf_uncertainty_patch = None  # Will be recreated each frame

# Initialize MPC Controller (Modern replacement for TV-LQR)
# Uses adaptive horizon and terminal constraints for precision
controller = MPCController(verbose=False)

# Legacy TV-LQR (kept for reference)
# tvlqr_cfg = CONTROLLER_CONFIG['tvlqr']
# lqr_config = TVLQRConfig(
#     Q_diag=np.array(tvlqr_cfg['Q_diag']),
#     R_diag=np.array(tvlqr_cfg['R_diag']),
#     Q_f_diag=np.array(tvlqr_cfg['Q_f_diag']),
#     wheelbase=ROBOT_CONFIG['wheel_base'],
#     max_velocity=tvlqr_cfg['v_max'],
#     max_angular_velocity=tvlqr_cfg['omega_max'],
#     max_acceleration=tvlqr_cfg['a_max'],
#     max_angular_acceleration=tvlqr_cfg['alpha_max']
# )
# controller = TVLQRController(lqr_config)

# Initialize Robot System (industry-standard architecture)
# RobotSystem owns the controller and orchestrates the complete robotics pipeline:
# Trajectory → Controller → Robot → Sensors → EKF
# This matches ROS controller_manager pattern
sensors = SensorSuite(robot)
ekf = ExtendedKalmanFilter(
    initial_state=robot.true_state,
    color_sensor=sensors.left_color_sensor  # Share sensor model - no more mismatch!
)
system = RobotSystem(robot, sensors, ekf, field, controller)

# Cache the flipped field image to avoid recomputing
field_image_flipped = np.flipud(field.field_image)

def update(frame):
    """Called for each frame of the animation."""
    global robot, start_frame, current_trajectory, start_waypoint_name, end_waypoint_name, settling_start_time, ekf_uncertainty_patch

    if current_trajectory:
        # --- Robot is MOVING along a trajectory ---
        current_time = (frame - start_frame) * dt

        # Check for completion based on EKF estimate with comprehensive arrival criteria
        ekf_state = system.get_state_estimate()
        end_waypoint = library.waypoints[end_waypoint_name]

        # Calculate errors
        dist_to_target = np.hypot(ekf_state.x - end_waypoint.x, ekf_state.y - end_waypoint.y)
        heading_error = abs(np.arctan2(np.sin(ekf_state.theta - end_waypoint.theta),
                                       np.cos(ekf_state.theta - end_waypoint.theta)))

        # Check if within ALL tolerances
        position_ok = dist_to_target < GAME_TIMING_CONFIG['waypoint_tolerance']
        heading_ok = heading_error < GAME_TIMING_CONFIG['heading_tolerance']

        within_tolerances = position_ok and heading_ok

        # Settling time logic
        if within_tolerances:
            if settling_start_time is None:
                # Just entered tolerance zone
                settling_start_time = current_time

            time_settled = current_time - settling_start_time
            is_settled = time_settled >= GAME_TIMING_CONFIG['settling_time']
        else:
            # Exited tolerance zone, reset settling timer
            settling_start_time = None
            is_settled = False

        # Timeout check
        is_timed_out = current_time > current_trajectory.total_time * 2.0  # Increased for tighter tolerances

        if is_settled or is_timed_out:
            if is_settled:
                print(f"✓ Trajectory to '{end_waypoint_name}' finished! "
                      f"(pos err: {dist_to_target*1000:.1f}mm, heading err: {np.degrees(heading_error):.1f}°)")
            else:
                print(f"❌ TIMEOUT: Trajectory to '{end_waypoint_name}' failed to reach target.")
                print(f"   Final errors - pos: {dist_to_target*1000:.1f}mm, heading: {np.degrees(heading_error):.1f}°")
                print(f"   Tolerances met - pos: {position_ok}, heading: {heading_ok}")

            # Reset settling timer for next trajectory
            settling_start_time = None
            start_waypoint_name = end_waypoint_name
            current_trajectory = None
            # Update game state ONCE on arrival to trigger the next action
            game.update(ekf_state.x, ekf_state.y, ekf_state.theta, dt)
        else:
            # Continue moving along the current trajectory
            # Industry-standard pattern: Just tell the robot system to follow the trajectory
            # RobotSystem handles ALL robotics details internally:
            # - Get target state from trajectory
            # - Get estimated state from sensors
            # - Calculate velocity commands (controller)
            # - Execute motion (inverse kinematics)
            # - Update sensors (encoders)
            # - Estimate state (EKF predict + correct)
            system.follow_trajectory(current_trajectory, current_time, dt)

    else:
        # --- Robot is IDLE, waiting for the next task ---
        if game.is_complete():
            print("🎉 Mission Complete! 🎉")
            anim.event_source.stop()  # Stop the animation
            return

        # Ask the game logic what to do next
        next_wp_name = game.get_current_target_waypoint_name()

        if next_wp_name is None:
            # Game logic is in a 'wait' state (e.g., scanning, picking up).
            # The robot does nothing; we just pass time to the game logic to advance its internal timers.
            ekf_state = system.get_state_estimate()
            game.update(ekf_state.x, ekf_state.y, ekf_state.theta, dt)

        elif next_wp_name == start_waypoint_name:
            # The game logic is telling us to go where we already are. This can happen
            # right after arriving, before the state transitions to a 'wait' state.
            # We pass time to allow the state machine to advance.
            ekf_state = system.get_state_estimate()
            game.update(ekf_state.x, ekf_state.y, ekf_state.theta, dt)

        else:
            # We have a new destination! Find and start the next trajectory.
            end_waypoint_name = next_wp_name

            # Get white router position for barrier-aware trajectory variants
            white_col2_row = None
            if game.scanner.white_router_col2 is not None:
                _, row = game.scanner.white_router_col2
                white_col2_row = row

            print(f"➡️ New trajectory: from '{start_waypoint_name}' to '{end_waypoint_name}' ", end='')
            if white_col2_row is not None:
                print(f"(white router at 2,{white_col2_row})")
            else:
                print()

            current_trajectory = library.get_trajectory(start_waypoint_name, end_waypoint_name, white_col2_row)

            if not current_trajectory:
                print(f"❌ FATAL: No trajectory found in library for '{start_waypoint_name}' -> '{end_waypoint_name}'")
                if white_col2_row is not None:
                    print(f"   (white router at column 2, row {white_col2_row})")
                anim.event_source.stop()
                return

            start_frame = frame

    # Visualize the current state in every frame (efficient - no ax.clear!)
    # Each visualizer updates its artists in-place (industry-standard pattern)

    # Update robot visualization
    robot_viz.update(
        robot.true_state,
        sensor_positions=system.sensor_positions,  # Cached from RobotSystem
        append_trail=True
    )

    # Update router visualization
    router_states = []
    for i, (px, py) in enumerate(routers.ROUTER_POSITIONS_PX):
        x, y = field.pixels_to_meters(px, py)
        router_states.append({
            'x': x,
            'y': y,
            'is_black': game.config.router_colors[i],
            'is_picked_up': game.is_router_picked_up(i)
        })
    router_viz.update(router_states)

    # Update path visualization
    path_viz.update(current_trajectory)

    # Update goal visualization
    goal_wp_name = game.get_current_target_waypoint_name()
    if goal_wp_name and goal_wp_name in library.waypoints:
        goal_wp = library.waypoints[goal_wp_name]
        goal_viz.update(x=goal_wp.x, y=goal_wp.y, theta=goal_wp.theta)
    else:
        goal_viz.clear()

    # Update EKF estimate visualization (cyan 'x' marker + uncertainty ellipse)
    ekf_state = ekf.get_state()
    ekf_marker.set_data([ekf_state.x], [ekf_state.y])

    # Remove old uncertainty ellipse and create new one (matplotlib limitation for Ellipse patches)
    if ekf_uncertainty_patch is not None:
        ekf_uncertainty_patch.remove()
    # Note: visualize_uncertainty() returns the patch, but we need to capture it
    # For now, we recreate it - this is acceptable since it's just one patch per frame
    ekf.visualize_uncertainty(ax, color='cyan', alpha=0.4)
    # TODO: Ideally, modify ekf.visualize_uncertainty() to return the patch so we can track it

    # Update game info visualization
    info_viz.update(
        state_name=game.get_state_name(),
        routers_delivered=len(game.routers_delivered)
    )

    # Update legend (safe to call each frame - matplotlib handles efficiently)
    ax.legend()


# Create animation
anim = animation.FuncAnimation(
    fig, update,
    frames=5000,  # Run for 5000 steps (500 seconds)
    interval=100,  # 100ms = 10 FPS (real-time playback)
    blit=False,
    repeat=False
)

plt.show()
