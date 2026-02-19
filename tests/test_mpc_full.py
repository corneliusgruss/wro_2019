"""
Test the MPC Controller on full trajectory library
"""

import numpy as np
import pickle
import matplotlib.pyplot as plt
import sys
import os

# Add project root to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.navigation.control.mpc_controller import MPCController
from src.common.robot_state import RobotState
from src.navigation.planning.trajectory_library import WaypointInfo
from src.navigation.planning.trajectory_optimization import Trajectory
from src.config import CONTROLLER_CONFIG, ROBOT_CONFIG

def simulate_robot_kinematics(state, v_cmd, omega_cmd, dt):
    """
    Simulate robot kinematics (perfect velocity tracking).
    """
    # Simple Euler integration for kinematics
    # x[k+1] = x[k] + v[k] * cos(theta[k]) * dt
    # y[k+1] = y[k] + v[k] * sin(theta[k]) * dt
    # theta[k+1] = theta[k] + omega[k] * dt
    
    next_state = RobotState(state.x, state.y, state.theta)
    
    # Update position
    next_state.x += v_cmd * np.cos(state.theta) * dt
    next_state.y += v_cmd * np.sin(state.theta) * dt
    next_state.theta += omega_cmd * dt
    
    # Update velocities (assumed perfect tracking)
    next_state.v = v_cmd
    next_state.omega = omega_cmd
    
    return next_state

def test_mpc(test_all_trajectories=False):
    print("="*70)
    print("TESTING MPC CONTROLLER - MULTI-TRAJECTORY SUITE")
    print("="*70)

    # Load trajectory library
    print("\nLoading trajectory library...")
    try:
        with open('data/wro2019_trajectory_library.pkl', 'rb') as f:
            traj_lib = pickle.load(f)
    except FileNotFoundError:
        print("ERROR: Trajectory library not found!")
        return

    if test_all_trajectories:
        test_cases = list(traj_lib['trajectories'].keys())
        print(f"\n[MODE] Testing ALL {len(test_cases)} trajectories")
    else:
        test_cases = [
            ('router_2_2_pickup', 'placement_red', None),
            ('placement_red', 'router_2_2_scan', None),
            ('home', 'block_scan', None)
        ]
        print(f"\n[MODE] Testing {len(test_cases)} representative trajectories")

    results = []

    for traj_key in test_cases:
        print(f"\n\n>>> TESTING TRAJECTORY: {traj_key[0]} → {traj_key[1]} <<<")
        
        if traj_key not in traj_lib['trajectories']:
            print(f"Skipping {traj_key}: Not found in library")
            continue
            
        trajectory = traj_lib['trajectories'][traj_key]
        result = run_single_test(trajectory, traj_key)
        results.append(result)

    # Print Summary
    print("\n" + "="*70)
    print("TEST SUITE SUMMARY")
    print("="*70)
    print(f"{'Trajectory':<40} | {'Pos Err':<10} | {'Head Err':<10} | {'Time':<8} | {'Result':<10}")
    print("-" * 90)
    
    all_passed = True
    for res in results:
        name = f"{res['start']}->{res['end']}"
        pos_err = f"{res['pos_error']:.2f}mm"
        head_err = f"{res['heading_error']:.2f}°"
        time_str = f"{res['time_ratio']:.1f}x"
        status = "✅ PASS" if res['success'] else "❌ FAIL"
        if not res['success']: all_passed = False
        
        print(f"{name:<40} | {pos_err:<10} | {head_err:<10} | {time_str:<8} | {status:<10}")
    
    print("-" * 90)
    if all_passed:
        print("✅ ALL TESTS PASSED")
    else:
        print("❌ SOME TESTS FAILED")

def run_single_test(trajectory, traj_key):
    # Goal state
    goal_state = trajectory.get_state(trajectory.total_time)
    
    # Initial state (with offset)
    start_state = trajectory.get_state(0.0)
    initial_state = RobotState(start_state.x + 0.05, start_state.y - 0.05, start_state.theta - 0.05)

    # Create controller
    controller = MPCController(verbose=False)

    # Initialize simulation
    current_state = RobotState(initial_state.x, initial_state.y, initial_state.theta)
    current_state.v = 0.0
    current_state.omega = 0.0

    dt = 0.05
    current_time = 0.0
    max_time = trajectory.total_time * 2.0
    
    print(f"  Trajectory Duration: {trajectory.total_time:.2f}s")
    
    while current_time < max_time:
        try:
            v_cmd, omega_cmd = controller.calculate_commands(
                current_state, trajectory, current_time
            )
        except Exception as e:
            print(f"MPC Error: {e}")
            break

        # Distance to goal
        dist_to_goal = np.hypot(current_state.x - goal_state.x, current_state.y - goal_state.y)
        heading_to_goal = abs(current_state.theta - goal_state.theta)
        heading_to_goal = np.arctan2(np.sin(heading_to_goal), np.cos(heading_to_goal))

        current_state = simulate_robot_kinematics(current_state, v_cmd, omega_cmd, dt)
        current_time += dt
        
        if int(current_time / dt) % 20 == 0:
            print(f"    t={current_time:.2f}s | Dist={dist_to_goal*1000:.1f}mm | HeadErr={np.degrees(heading_to_goal):.1f}° | v={v_cmd:.3f} | w={omega_cmd:.3f}")

        # Stop conditions
        if dist_to_goal < 0.005 and abs(heading_to_goal) < np.radians(2) and abs(current_state.v) < 0.01:
            print(f"  Goal reached at t={current_time:.2f}s")
            break

    # Final errors
    final_pos_error = np.hypot(current_state.x - goal_state.x, current_state.y - goal_state.y) * 1000
    final_heading_error = abs(current_state.theta - goal_state.theta)
    final_heading_error = np.degrees(np.arctan2(np.sin(final_heading_error), np.cos(final_heading_error)))
    
    time_ratio = current_time / trajectory.total_time
    print(f"  Final Pos Error: {final_pos_error:.2f}mm")
    print(f"  Final Head Error: {final_heading_error:.2f}°")
    print(f"  Time Ratio: {time_ratio:.2f}x ({current_time:.2f}s / {trajectory.total_time:.2f}s)")

    success = (final_pos_error < 15.0) and (final_heading_error < 10.0) # Slightly relaxed for full suite

    return {
        'start': traj_key[0],
        'end': traj_key[1],
        'success': success,
        'pos_error': final_pos_error,
        'heading_error': final_heading_error,
        'time_ratio': time_ratio,
        'actual_time': current_time,
        'planned_time': trajectory.total_time
    }

if __name__ == "__main__":
    test_all = "--all" in sys.argv or "-a" in sys.argv
    test_mpc(test_all_trajectories=test_all)
