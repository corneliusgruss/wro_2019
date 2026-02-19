"""
Test the Simplified Distance-Based MPC Controller

Validates that it meets the 5mm/3° requirements
"""

import numpy as np
import pickle
from src.navigation.control.mpc_controller import MPCController
from src.common.robot_state import RobotState
from src.navigation.planning.trajectory_library import WaypointInfo
from src.navigation.planning.trajectory_optimization import Trajectory


def simulate_robot(state, v_cmd, omega_cmd, dt):
    """Simulate robot dynamics"""
    theta_next = state.theta + omega_cmd * dt

    if abs(omega_cmd) < 1e-6:
        x_next = state.x + v_cmd * dt * np.cos(state.theta)
        y_next = state.y + v_cmd * dt * np.sin(state.theta)
    else:
        x_next = state.x + v_cmd * (np.sin(theta_next) - np.sin(state.theta)) / omega_cmd
        y_next = state.y + v_cmd * (-np.cos(theta_next) + np.cos(state.theta)) / omega_cmd

    return RobotState(x_next, y_next, theta_next)


def plot_path_comparison(trajectory, positions):
    """Plot planned trajectory vs actual path taken"""
    import matplotlib.pyplot as plt

    # Sample reference path from trajectory
    ref_times = np.linspace(0, trajectory.total_time, 100)
    ref_path = [trajectory.get_state(t) for t in ref_times]

    plt.figure(figsize=(12, 8))
    plt.plot([s.x for s in ref_path], [s.y for s in ref_path],
             'b-', linewidth=3, label='Planned Trajectory', alpha=0.7)
    plt.plot(positions[:, 0], positions[:, 1],
             'r--', linewidth=2, label='Actual Path (MPC)', alpha=0.9)

    # Mark start and end
    plt.plot(ref_path[0].x, ref_path[0].y, 'go', markersize=12, label='Start')
    plt.plot(ref_path[-1].x, ref_path[-1].y, 'rs', markersize=12, label='Goal')

    plt.xlabel('X Position (m)', fontsize=12)
    plt.ylabel('Y Position (m)', fontsize=12)
    plt.title('Path Comparison: Planned vs Actual', fontsize=14, fontweight='bold')
    plt.legend(fontsize=11)
    plt.grid(True, alpha=0.3)
    plt.axis('equal')
    plt.tight_layout()
    plt.show()


def plot_velocity_comparison(trajectory, velocities, dt):
    """Plot reference velocities vs MPC actual velocities"""
    import matplotlib.pyplot as plt

    times = np.arange(len(velocities)) * dt

    # Get reference velocities at matching times
    ref_vels = []
    ref_omegas = []
    for t in times:
        if t < trajectory.total_time:
            v_ref, omega_ref = trajectory.get_velocity_commands(t)
        else:
            v_ref, omega_ref = 0.0, 0.0
        ref_vels.append(v_ref)
        ref_omegas.append(omega_ref)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 9))

    # Linear velocity
    ax1.plot(times, ref_vels, 'b-', linewidth=2.5, label='Reference v', alpha=0.7)
    ax1.plot(times, velocities[:, 0], 'r--', linewidth=2, label='MPC v', alpha=0.9)
    ax1.set_ylabel('Linear Velocity (m/s)', fontsize=12)
    ax1.set_title('Velocity Tracking Comparison', fontsize=14, fontweight='bold')
    ax1.legend(fontsize=11, loc='upper right')
    ax1.grid(True, alpha=0.3)
    ax1.set_xlim([0, times[-1]])

    # Angular velocity
    ax2.plot(times, ref_omegas, 'b-', linewidth=2.5, label='Reference ω', alpha=0.7)
    ax2.plot(times, velocities[:, 1], 'r--', linewidth=2, label='MPC ω', alpha=0.9)
    ax2.set_xlabel('Time (s)', fontsize=12)
    ax2.set_ylabel('Angular Velocity (rad/s)', fontsize=12)
    ax2.legend(fontsize=11, loc='upper right')
    ax2.grid(True, alpha=0.3)
    ax2.set_xlim([0, times[-1]])

    plt.tight_layout()
    plt.show()


def test_controller():
    """Test the simplified distance MPC"""
    print("="*70)
    print("TESTING SIMPLIFIED DISTANCE-BASED MPC")
    print("="*70)

    # Load trajectory
    with open('data/wro2019_trajectory_library.pkl', 'rb') as f:
        traj_lib = pickle.load(f)


    # Test with different trajectories to verify consistency
    # Options: ('home', 'block_scan', None), ('block_scan', 'router_2_1_scan', None)
    traj_key = ('block_scan', 'router_2_1_scan', None)
    trajectory = traj_lib['trajectories'][traj_key]

    print(f"\nTrajectory: {traj_key[0]} → {traj_key[1]}")
    print(f"Length: {trajectory.total_arclength:.3f}m")
    print(f"Duration: {trajectory.total_time:.3f}s")

    # Goal state
    goal_state = trajectory.get_state(trajectory.total_time)
    print(f"\nGoal: x={goal_state.x:.4f}, y={goal_state.y:.4f}, θ={np.degrees(goal_state.theta):.1f}°")

    # Configuration with terminal constraints
    terminal_constraint_params = {
        'name': 'Terminal Constraints MPC',
        'params': {
            # Horizon parameters (adaptive system)
            'horizon_time_nominal': 1.5,      # Nominal time horizon (seconds)
            'min_preview_time': 0.5,          # Minimum time to look ahead
            'stopping_distance_safety': 1.5,  # Safety factor for stopping distance
            'reaction_time': 0.1,             # Reaction/computation delay
            # Position tracking
            'Q_track': 2000.0,        # Cross-track error weight
            'Q_lag': 5.0,             # Along-track error weight
            'Q_heading': 40.0,        # Heading error weight (reduced since constraints handle it)
            # Velocity tracking
            'Q_v': 2.5,               # Velocity tracking
            'Q_omega': 1.25,          # Angular velocity tracking
            # Control penalties
            'R_accel': 0.0,           # Removed (use hard limits)
            'R_alpha': 0.0,           # Removed (use hard limits)
            'R_jerk': 0.1,           # Jerk penalty (smoothness)
            # Terminal constraints disabled for now (causing infeasibility)
            'use_terminal_constraints': False,
        }
    }

    configs = [terminal_constraint_params]  # Test with terminal constraints

    results = []

    for config in configs:
        print(f"\n{'='*50}")
        print(f"Testing: {config['name']}")
        print('='*50)

        # Create controller
        mpc = MPCController(verbose=False, **config['params'])

        # Initialize
        start_state = trajectory.get_state(0.0)
        current_state = RobotState(start_state.x, start_state.y, start_state.theta)

        # Simulate
        dt = 0.05
        current_time = 0.0
        max_time = trajectory.total_time * 2.6  # Allow more time for settling

        positions = []
        velocities = []
        accelerations = []
        tracking_errors = []  # Distance to reference path
        cross_track_errors = []  # Lateral deviation
        along_track_errors = []  # Progress error
        heading_errors = []  # Heading error over time
        solver_failures = 0
        closest_approach = float('inf')
        time_to_10mm = None
        time_to_5mm = None
        max_overshoot = 0.0
        path_length_actual = 0.0
        prev_pos = None

        while current_time < max_time:
            # MPC
            try:
                v_cmd, omega_cmd = mpc.calculate_commands(
                    current_state, trajectory, min(current_time, trajectory.total_time)
                )
            except Exception as e:
                solver_failures += 1
                v_cmd, omega_cmd = 0.0, 0.0

            # Get reference state at current time
            ref_time = min(current_time, trajectory.total_time)
            ref_state = trajectory.get_state(ref_time)

            # Calculate tracking errors
            dist_to_ref = np.sqrt((current_state.x - ref_state.x)**2 +
                                 (current_state.y - ref_state.y)**2)
            tracking_errors.append(dist_to_ref)

            # Cross-track error (lateral deviation from path)
            # Project current position onto path direction
            if ref_time > 0:
                ref_prev = trajectory.get_state(max(0, ref_time - 0.05))
                path_dir = np.array([ref_state.x - ref_prev.x, ref_state.y - ref_prev.y])
                if np.linalg.norm(path_dir) > 1e-6:
                    path_dir = path_dir / np.linalg.norm(path_dir)
                    to_robot = np.array([current_state.x - ref_state.x,
                                        current_state.y - ref_state.y])
                    cross_track = np.abs(np.cross(path_dir, to_robot))
                    cross_track_errors.append(cross_track)
                else:
                    cross_track_errors.append(dist_to_ref)
            else:
                cross_track_errors.append(dist_to_ref)

            # Along-track error (progress along path)
            # Distance along path from start to reference point
            along_track_ref = ref_time * trajectory.total_arclength / trajectory.total_time
            # Actual distance traveled
            if prev_pos is not None:
                path_length_actual += np.sqrt(
                    (current_state.x - prev_pos[0])**2 +
                    (current_state.y - prev_pos[1])**2
                )
            along_track_error = abs(along_track_ref - path_length_actual)
            along_track_errors.append(along_track_error)

            # Heading error
            heading_err = abs(current_state.theta - ref_state.theta)
            heading_err = np.arctan2(np.sin(heading_err), np.cos(heading_err))
            heading_errors.append(np.degrees(heading_err))

            # Record
            positions.append([current_state.x, current_state.y, current_state.theta])
            velocities.append([v_cmd, omega_cmd])
            
            # Calculate acceleration (from velocity change)
            if len(velocities) > 1:
                prev_v, prev_omega = velocities[-2]
                accel = (v_cmd - prev_v) / dt
                alpha = (omega_cmd - prev_omega) / dt
                accelerations.append([accel, alpha])
            else:
                accelerations.append([0.0, 0.0])

            # Distance to goal
            dist_to_goal = np.sqrt((current_state.x - goal_state.x)**2 +
                                  (current_state.y - goal_state.y)**2)

            if dist_to_goal < closest_approach:
                closest_approach = dist_to_goal
            else:
                # Track overshoot
                overshoot = dist_to_goal - closest_approach
                if overshoot > max_overshoot:
                    max_overshoot = overshoot

            # Track time to reach thresholds
            if time_to_10mm is None and dist_to_goal < 0.010:
                time_to_10mm = current_time
            if time_to_5mm is None and dist_to_goal < 0.005:
                time_to_5mm = current_time

            # Print progress near goal
            if dist_to_goal < 0.05 and len(positions) % 4 == 0:
                print(f"  t={current_time:.2f}s: dist={dist_to_goal*1000:.1f}mm, heading_deg={np.degrees(heading_err):.1f}" +
                      f"v={v_cmd:.3f}, ω={omega_cmd:.3f}")

            # Simulate
            prev_pos = [current_state.x, current_state.y]
            current_state = simulate_robot(current_state, v_cmd, omega_cmd, dt)
            current_time += dt

            # Stop conditions
            if dist_to_goal < 0.003 and abs(v_cmd) < 0.01:
                print(f"\n✅ GOAL REACHED at t={current_time:.2f}s!")
                break

            if current_time > max_time:
                print(f"\n⏱️ TIMEOUT at t={current_time:.2f}s")
                break

        # Final metrics
        positions = np.array(positions)
        velocities = np.array(velocities)
        accelerations = np.array(accelerations)
        tracking_errors = np.array(tracking_errors)
        cross_track_errors = np.array(cross_track_errors)
        along_track_errors = np.array(along_track_errors)
        heading_errors = np.array(heading_errors)
        
        final_pos_error = np.sqrt((current_state.x - goal_state.x)**2 +
                                 (current_state.y - goal_state.y)**2) * 1000
        final_heading_error = abs(current_state.theta - goal_state.theta)
        final_heading_error = np.degrees(np.arctan2(np.sin(final_heading_error),
                                                     np.cos(final_heading_error)))

        # Path tracking metrics
        avg_tracking_error = np.mean(tracking_errors) * 1000  # mm
        max_tracking_error = np.max(tracking_errors) * 1000  # mm
        rms_tracking_error = np.sqrt(np.mean(tracking_errors**2)) * 1000  # mm
        
        avg_cross_track = np.mean(cross_track_errors) * 1000  # mm
        max_cross_track = np.max(cross_track_errors) * 1000  # mm
        
        avg_along_track = np.mean(along_track_errors) * 1000  # mm
        max_along_track = np.max(along_track_errors) * 1000  # mm
        
        avg_heading_error = np.mean(heading_errors)  # deg
        max_heading_error = np.max(heading_errors)  # deg
        rms_heading_error = np.sqrt(np.mean(heading_errors**2))  # deg

        # Control quality metrics
        max_velocity = np.max(np.abs(velocities[:, 0]))  # m/s
        max_angular_velocity = np.max(np.abs(velocities[:, 1]))  # rad/s
        max_acceleration = np.max(np.abs(accelerations[:, 0]))  # m/s²
        max_angular_accel = np.max(np.abs(accelerations[:, 1]))  # rad/s²
        
        # Control smoothness (variance in commands)
        velocity_variance = np.var(velocities[:, 0])
        angular_velocity_variance = np.var(velocities[:, 1])
        
        # Control effort (integrated squared commands)
        control_effort_v = np.sum(velocities[:, 0]**2) * dt
        control_effort_omega = np.sum(velocities[:, 1]**2) * dt
        
        # Jerk (rate of change of acceleration)
        if len(accelerations) > 1:
            jerks = np.diff(accelerations[:, 0]) / dt
            max_jerk = np.max(np.abs(jerks)) if len(jerks) > 0 else 0.0
        else:
            max_jerk = 0.0

        # Path efficiency
        path_efficiency = trajectory.total_arclength / path_length_actual if path_length_actual > 0 else 0.0

        # Check oscillations
        if len(positions) > 10:
            last_pos = positions[-10:]
            x_diff = np.diff(last_pos[:, 0])
            oscillations = np.sum(np.diff(np.sign(x_diff[x_diff != 0])) != 0)
        else:
            oscillations = 0

        # Convergence metrics
        convergence_rate = None
        if time_to_10mm is not None and time_to_10mm > 0:
            convergence_rate = 0.010 / time_to_10mm  # m/s convergence rate

        result = {
            'config': config['name'],
            'final_pos_error_mm': final_pos_error,
            'final_heading_error_deg': final_heading_error,
            'closest_approach_mm': closest_approach * 1000,
            'max_overshoot_mm': max_overshoot * 1000,
            'oscillations': oscillations,
            'solver_failures': solver_failures,
            'settling_time': current_time,
            'time_to_10mm': time_to_10mm,
            'time_to_5mm': time_to_5mm,
            # Path tracking
            'avg_tracking_error_mm': avg_tracking_error,
            'max_tracking_error_mm': max_tracking_error,
            'rms_tracking_error_mm': rms_tracking_error,
            'avg_cross_track_mm': avg_cross_track,
            'max_cross_track_mm': max_cross_track,
            'avg_along_track_mm': avg_along_track,
            'max_along_track_mm': max_along_track,
            'avg_heading_error_deg': avg_heading_error,
            'max_heading_error_deg': max_heading_error,
            'rms_heading_error_deg': rms_heading_error,
            # Control quality
            'max_velocity': max_velocity,
            'max_angular_velocity': max_angular_velocity,
            'max_acceleration': max_acceleration,
            'max_angular_accel': max_angular_accel,
            'max_jerk': max_jerk,
            'velocity_variance': velocity_variance,
            'angular_velocity_variance': angular_velocity_variance,
            'control_effort_v': control_effort_v,
            'control_effort_omega': control_effort_omega,
            # Efficiency
            'path_efficiency': path_efficiency,
            'path_length_actual': path_length_actual,
            'convergence_rate': convergence_rate,
            'success': final_pos_error < 5.0 and final_heading_error < 3.0
        }
        results.append(result)

        print(f"\n{'='*70}")
        print(f"RESULTS: {config['name']}")
        print(f"{'='*70}")
        
        print(f"\n📊 FINAL ACCURACY:")
        print(f"  Position error: {final_pos_error:.1f}mm " +
              ("✅ PASS" if final_pos_error < 5 else "❌ FAIL"))
        print(f"  Heading error: {final_heading_error:.1f}° " +
              ("✅ PASS" if final_heading_error < 3 else "❌ FAIL"))
        print(f"  Closest approach: {closest_approach*1000:.1f}mm")
        print(f"  Max overshoot: {max_overshoot*1000:.1f}mm")
        
        print(f"\n⏱️ TIMING:")
        print(f"  Settling time: {current_time:.2f}s")
        if time_to_10mm is not None:
            print(f"  Time to 10mm: {time_to_10mm:.2f}s")
        else:
            print(f"  Time to 10mm: N/A (never reached)")
        if time_to_5mm is not None:
            print(f"  Time to 5mm: {time_to_5mm:.2f}s")
        else:
            print(f"  Time to 5mm: N/A (never reached)")
        if convergence_rate is not None:
            print(f"  Convergence rate: {convergence_rate*1000:.1f}mm/s")
        
        print(f"\n🛤️ PATH TRACKING:")
        print(f"  Avg tracking error: {avg_tracking_error:.1f}mm")
        print(f"  Max tracking error: {max_tracking_error:.1f}mm")
        print(f"  RMS tracking error: {rms_tracking_error:.1f}mm")
        print(f"  Avg cross-track: {avg_cross_track:.1f}mm")
        print(f"  Max cross-track: {max_cross_track:.1f}mm")
        print(f"  Avg along-track: {avg_along_track:.1f}mm")
        print(f"  Max along-track: {max_along_track:.1f}mm")
        print(f"  Avg heading error: {avg_heading_error:.1f}°")
        print(f"  Max heading error: {max_heading_error:.1f}°")
        print(f"  RMS heading error: {rms_heading_error:.1f}°")
        
        print(f"\n🎮 CONTROL QUALITY:")
        print(f"  Max velocity: {max_velocity:.3f}m/s")
        print(f"  Max angular velocity: {max_angular_velocity:.3f}rad/s ({np.degrees(max_angular_velocity):.1f}°/s)")
        print(f"  Max acceleration: {max_acceleration:.3f}m/s²")
        print(f"  Max angular accel: {max_angular_accel:.3f}rad/s²")
        print(f"  Max jerk: {max_jerk:.3f}m/s³")
        print(f"  Velocity variance: {velocity_variance:.6f}")
        print(f"  Angular velocity variance: {angular_velocity_variance:.6f}")
        print(f"  Control effort (v): {control_effort_v:.3f}")
        print(f"  Control effort (ω): {control_effort_omega:.3f}")
        
        print(f"\n📈 EFFICIENCY & STABILITY:")
        print(f"  Path efficiency: {path_efficiency:.3f} (1.0 = perfect)")
        print(f"  Actual path length: {path_length_actual:.3f}m")
        print(f"  Planned path length: {trajectory.total_arclength:.3f}m")
        print(f"  Oscillations: {oscillations}")
        print(f"  Solver failures: {solver_failures}")

        # Visualizations
        print(f"\n📊 Generating visualizations...")
        plot_path_comparison(trajectory, positions)
        plot_velocity_comparison(trajectory, velocities, dt)

    # Summary
    print("\n" + "="*70)
    print("SUMMARY - Adaptive Horizon MPC")
    print("="*70)

    print("\n| Config          | Pos (mm) | Head (°) | Time (s) | RMS Track (mm) | Max Cross (mm) | Max Jerk | Success |")
    print("|-----------------|----------|----------|----------|----------------|----------------|----------|---------|")
    for r in results:
        success = "✅" if r['success'] else "❌"
        max_cross = r.get('max_cross_track_mm', 0.0)
        max_jerk = r.get('max_jerk', 0.0)
        rms_track = r.get('rms_tracking_error_mm', 0.0)
        print(f"| {r['config']:15} | {r['final_pos_error_mm']:8.1f} | {r['final_heading_error_deg']:8.1f} | {r['settling_time']:8.2f} | {rms_track:14.1f} | {max_cross:14.1f} | {max_jerk:8.3f} | {success:^7} |")

    # Detailed comparison table
    print("\n" + "="*70)
    print("DETAILED METRICS COMPARISON")
    print("="*70)
    print("\n| Config          | Avg Cross (mm) | Max Overshoot (mm) | Path Eff | Conv Rate (mm/s) | Control Effort |")
    print("|-----------------|----------------|---------------------|----------|------------------|----------------|")
    for r in results:
        avg_cross = r.get('avg_cross_track_mm', 0.0)
        max_overshoot = r.get('max_overshoot_mm', 0.0)
        path_eff = r.get('path_efficiency', 0.0)
        conv_rate = r.get('convergence_rate', 0.0)
        if conv_rate is None:
            conv_rate_str = "N/A"
        else:
            conv_rate_str = f"{conv_rate*1000:.1f}"
        control_effort = r.get('control_effort_v', 0.0) + r.get('control_effort_omega', 0.0)
        print(f"| {r['config']:15} | {avg_cross:14.1f} | {max_overshoot:19.1f} | {path_eff:8.3f} | {conv_rate_str:16} | {control_effort:14.3f} |")

    # Find best configurations by different criteria
    print("\n" + "="*70)
    print("BEST CONFIGURATIONS BY METRIC")
    print("="*70)
    
    if results:
        best_accuracy = min(results, key=lambda x: x['final_pos_error_mm'] + 10*x['final_heading_error_deg'])
        best_tracking = min(results, key=lambda x: x.get('rms_tracking_error_mm', float('inf')))
        best_smoothness = min(results, key=lambda x: x.get('max_jerk', float('inf')))
        best_efficiency = max(results, key=lambda x: x.get('path_efficiency', 0.0))
        best_speed = min(results, key=lambda x: x['settling_time'])
        
        print(f"\n🎯 Best Accuracy: {best_accuracy['config']}")
        print(f"   Position: {best_accuracy['final_pos_error_mm']:.1f}mm, Heading: {best_accuracy['final_heading_error_deg']:.1f}°")
        
        print(f"\n🛤️ Best Path Tracking: {best_tracking['config']}")
        print(f"   RMS tracking error: {best_tracking.get('rms_tracking_error_mm', 0.0):.1f}mm")
        
        print(f"\n🌊 Best Smoothness: {best_smoothness['config']}")
        print(f"   Max jerk: {best_smoothness.get('max_jerk', 0.0):.3f}m/s³")
        
        print(f"\n⚡ Best Efficiency: {best_efficiency['config']}")
        print(f"   Path efficiency: {best_efficiency.get('path_efficiency', 0.0):.3f}")
        
        print(f"\n🏃 Best Speed: {best_speed['config']}")
        print(f"   Settling time: {best_speed['settling_time']:.2f}s")

    if any(r['success'] for r in results):
        print("\n✅ SUCCESS: At least one configuration meets 5mm/3° requirements!")
    else:
        print("\n❌ Need more tuning to meet requirements")

if __name__ == "__main__":
    # Original end-to-end test on real game trajectory
    test_controller()