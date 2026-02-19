"""
Stress Test for MPC Controller
Tests robustness against large initial errors and process noise.
"""

import numpy as np
import pickle
import sys
import os
import random

# Add project root to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.navigation.control.mpc_controller import MPCController
from src.common.robot_state import RobotState
from src.navigation.planning.trajectory_optimization import Trajectory

def simulate_robot_kinematics_with_noise(state, v_cmd, omega_cmd, dt, noise_std=0.0):
    """
    Simulate robot kinematics with additive noise.
    """
    next_state = RobotState(state.x, state.y, state.theta)
    
    # Apply noise to commands
    v_noisy = v_cmd + np.random.normal(0, noise_std)
    omega_noisy = omega_cmd + np.random.normal(0, noise_std * 2)
    
    # Update position
    next_state.x += v_noisy * np.cos(state.theta) * dt
    next_state.y += v_noisy * np.sin(state.theta) * dt
    next_state.theta += omega_noisy * dt
    
    # Update velocities
    next_state.v = v_noisy
    next_state.omega = omega_noisy
    
    return next_state

def run_stress_test(trajectory, traj_name, initial_offset, noise_level=0.0):
    print(f"\n>>> STRESS TEST: {traj_name} <<<")
    print(f"  Offset: x={initial_offset['x']:.2f}m, y={initial_offset['y']:.2f}m, theta={np.degrees(initial_offset['theta']):.1f}°")
    print(f"  Noise Level: {noise_level}")

    # Goal state
    goal_state = trajectory.get_state(trajectory.total_time)
    
    # Initial state with offset
    start_state = trajectory.get_state(0.0)
    initial_state = RobotState(
        start_state.x + initial_offset['x'],
        start_state.y + initial_offset['y'],
        start_state.theta + initial_offset['theta']
    )
    
    # Create controller
    controller = MPCController(verbose=False)
    
    # Simulation loop
    current_state = initial_state
    current_state.v = 0.0
    current_state.omega = 0.0
    
    dt = 0.05
    current_time = 0.0
    max_time = trajectory.total_time * 2.0
    
    success = False
    min_dist = float('inf')
    
    while current_time < max_time:
        try:
            v_cmd, omega_cmd = controller.calculate_commands(
                current_state, trajectory, current_time
            )
        except Exception as e:
            print(f"  MPC Error: {e}")
            break
            
        # Simulate motion
        current_state = simulate_robot_kinematics_with_noise(current_state, v_cmd, omega_cmd, dt, noise_level)
        current_time += dt
        
        # Check progress
        dist_to_goal = np.hypot(current_state.x - goal_state.x, current_state.y - goal_state.y)
        min_dist = min(min_dist, dist_to_goal)
        
        if dist_to_goal < 0.01 and abs(current_state.v) < 0.05:
            success = True
            break
            
    # Final metrics
    final_pos_error = np.hypot(current_state.x - goal_state.x, current_state.y - goal_state.y) * 1000
    final_head_error = abs(current_state.theta - goal_state.theta)
    final_head_error = np.degrees(np.arctan2(np.sin(final_head_error), np.cos(final_head_error)))
    
    print(f"  Result: {'✅ PASS' if success else '❌ FAIL'}")
    print(f"  Final Pos Error: {final_pos_error:.2f}mm")
    print(f"  Final Head Error: {final_head_error:.2f}°")
    
    return success, final_pos_error

from src.navigation.planning.trajectory_library import WRO2019TrajectoryLibrary
from src.game.field_image import WRO2019FieldImage

def main():
    # Load library
    try:
        field = WRO2019FieldImage()
        traj_lib = WRO2019TrajectoryLibrary.load('data/wro2019_trajectory_library.pkl', field)
    except FileNotFoundError:
        print("Library not found")
        return

    # Select a challenging trajectory
    traj_key = ('router_2_2_pickup', 'placement_red', None)
    if traj_key not in traj_lib.trajectories:
        print("Trajectory not found")
        return
    trajectory = traj_lib.trajectories[traj_key]
    
    # Define test scenarios
    scenarios = [
        # 1. Large Lateral Offset
        {'x': 0.0, 'y': 0.10, 'theta': 0.0},
        # 2. Large Longitudinal Offset
        {'x': -0.10, 'y': 0.0, 'theta': 0.0},
        # 3. Large Heading Offset
        {'x': 0.0, 'y': 0.0, 'theta': np.radians(20)},
        # 4. Combined Offset
        {'x': 0.05, 'y': -0.05, 'theta': np.radians(-10)},
        # 5. Extreme Offset (Might fail)
        {'x': 0.15, 'y': 0.15, 'theta': np.radians(30)},
    ]
    
    # 6. Noise Test (Standard start, but noisy execution)
    print("\n>>> STRESS TEST: Scenario 6 (Process Noise) <<<")
    success_noise, err = run_stress_test(trajectory, "Scenario 6", {'x': 0.0, 'y': 0.0, 'theta': 0.0}, noise_level=0.02)
    
    print("="*60)
    print("MPC STRESS TEST SUITE")
    print("="*60)
    
    passed_count = 0
    for i, offset in enumerate(scenarios):
        success, err = run_stress_test(trajectory, f"Scenario {i+1}", offset)
        if success: passed_count += 1
        
    if success_noise: passed_count += 1
    
    print(f"\nPassed {passed_count}/{len(scenarios) + 1} tests")

if __name__ == "__main__":
    main()
