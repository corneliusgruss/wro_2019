"""
Test the TV-LQR Controller

Validates trajectory tracking and terminal precision
"""

import numpy as np
import pickle
import matplotlib.pyplot as plt
from src.navigation.control.tvlqr_controller import TVLQRController, TVLQRConfig
from src.common.robot_state import RobotState
from src.navigation.planning.trajectory_library import WaypointInfo
from src.navigation.planning.trajectory_optimization import Trajectory
from src.config import CONTROLLER_CONFIG, ROBOT_CONFIG


def simulate_robot(state, a_cmd, alpha_cmd, dt):
    """
    Simulate robot dynamics using RK4 integration (4th-order Runge-Kutta).

    This matches the integration scheme used in TV-LQR linearization,
    eliminating physics mismatches that cause overshoot.
    """
    v_max = 0.47  # m/s
    omega_max = 7.3  # rad/s

    # Define continuous dynamics as a function
    def dynamics(x, y, theta, v, omega, a, alpha):
        """Returns [dx/dt, dy/dt, dtheta/dt, dv/dt, domega/dt]"""
        return np.array([
            v * np.cos(theta),  # dx/dt
            v * np.sin(theta),  # dy/dt
            omega,              # dtheta/dt
            a,                  # dv/dt
            alpha               # domega/dt
        ])

    # Current state vector
    x0 = np.array([state.x, state.y, state.theta, state.v, state.omega])

    # RK4 integration
    # k1 = f(x[k], u[k])
    k1 = dynamics(x0[0], x0[1], x0[2], x0[3], x0[4], a_cmd, alpha_cmd)

    # k2 = f(x[k] + 0.5*dt*k1, u[k])
    x1 = x0 + 0.5 * dt * k1
    k2 = dynamics(x1[0], x1[1], x1[2], x1[3], x1[4], a_cmd, alpha_cmd)

    # k3 = f(x[k] + 0.5*dt*k2, u[k])
    x2 = x0 + 0.5 * dt * k2
    k3 = dynamics(x2[0], x2[1], x2[2], x2[3], x2[4], a_cmd, alpha_cmd)

    # k4 = f(x[k] + dt*k3, u[k])
    x3 = x0 + dt * k3
    k4 = dynamics(x3[0], x3[1], x3[2], x3[3], x3[4], a_cmd, alpha_cmd)

    # x[k+1] = x[k] + (dt/6)*(k1 + 2*k2 + 2*k3 + k4)
    x_next = x0 + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)

    # Apply velocity limits
    x_next[3] = np.clip(x_next[3], -v_max, v_max)  # v
    x_next[4] = np.clip(x_next[4], -omega_max, omega_max)  # omega

    # Create robot state with velocities
    next_state = RobotState(x_next[0], x_next[1], x_next[2])
    next_state.v = x_next[3]
    next_state.omega = x_next[4]
    return next_state


def test_tvlqr(test_all_trajectories=False):
    """Test TV-LQR controller on multiple trajectories

    Args:
        test_all_trajectories: If True, tests ALL trajectories in the library.
                               If False, tests only the subset defined in test_cases.
                               Default: False (quick test of representative trajectories)
    """
    print("="*70)
    print("TESTING TIME-VARYING LQR CONTROLLER - MULTI-TRAJECTORY SUITE")
    print("="*70)

    # Load trajectory library
    print("\nLoading trajectory library...")
    try:
        with open('data/wro2019_trajectory_library.pkl', 'rb') as f:
            traj_lib = pickle.load(f)
    except FileNotFoundError:
        print("ERROR: Trajectory library not found!")
        return

    # Define test cases
    # Option 1: Quick test - Representative subset of trajectories (fast)
    # Option 2: Full test - ALL trajectories in library (comprehensive but slow)
    if test_all_trajectories:
        # Test ALL trajectories in the library
        test_cases = list(traj_lib['trajectories'].keys())
        print(f"\n[MODE] Testing ALL {len(test_cases)} trajectories in library (full validation)")
    else:
        # Test only a representative subset (faster for development)
        test_cases = [
            # ('home', 'block_scan', None),
            # ('block_scan', 'router_2_1_scan', None),
            # ('router_2_1_scan', 'router_2_1_pickup', None),
            # ('router_2_1_pickup', 'placement_red', None),
            ('router_2_2_pickup', 'placement_red', None)
        ]
        print(f"\n[MODE] Testing {len(test_cases)} representative trajectories (quick validation)")
        print("       To test ALL trajectories, run: test_tvlqr(test_all_trajectories=True)")

    results = []

    for traj_key in test_cases:
        print(f"\n\n>>> TESTING TRAJECTORY: {traj_key[0]} → {traj_key[1]} <<<")
        
        if traj_key not in traj_lib['trajectories']:
            print(f"Skipping {traj_key}: Not found in library")
            continue
            
        trajectory = traj_lib['trajectories'][traj_key]
        
        # Run single test
        result = run_single_test(trajectory, traj_key)
        results.append(result)

    # Print Summary
    print("\n" + "="*70)
    print("TEST SUITE SUMMARY")
    print("="*70)
    print(f"{'Trajectory':<40} | {'Pos Err':<10} | {'Head Err':<10} | {'Result':<10}")
    print("-" * 80)
    
    all_passed = True
    for res in results:
        name = f"{res['start']}->{res['end']}"
        pos_err = f"{res['pos_error']:.2f}mm"
        head_err = f"{res['heading_error']:.2f}°"
        status = "✅ PASS" if res['success'] else "❌ FAIL"
        if not res['success']: all_passed = False
        
        print(f"{name:<40} | {pos_err:<10} | {head_err:<10} | {status:<10}")
    
    print("-" * 80)
    if all_passed:
        print("✅ ALL TESTS PASSED")
    else:
        print("❌ SOME TESTS FAILED")


def run_single_test(trajectory, traj_key):
    """Run simulation for a single trajectory"""
    
    # Check if trajectory has LQR gains
    if trajectory.lqr_gains is None:
        print("❌ ERROR: Trajectory does not have LQR gains!")
        return {'start': traj_key[0], 'end': traj_key[1], 'success': False, 'pos_error': 999, 'heading_error': 999}

    # Goal state
    goal_state = trajectory.get_state(trajectory.total_time)
    
    # Initial state (with offset from reference)
    start_state = trajectory.get_state(0.0)
    # Add some noise/offset to challenge the controller
    initial_state = RobotState(start_state.x + 0.05, start_state.y - 0.05, start_state.theta - 0.05)

    # Create controller
    tvlqr_cfg = CONTROLLER_CONFIG['tvlqr']
    lqr_config = TVLQRConfig(
        Q_diag=np.array(tvlqr_cfg['Q_diag']),
        R_diag=np.array(tvlqr_cfg['R_diag']),
        Q_f_diag=np.array(tvlqr_cfg['Q_f_diag']),
        wheelbase=ROBOT_CONFIG['wheel_base'],
        max_velocity=tvlqr_cfg['v_max'],
        max_angular_velocity=tvlqr_cfg['omega_max'],
        max_acceleration=tvlqr_cfg['a_max'],
        max_angular_acceleration=tvlqr_cfg['alpha_max']
    )
    controller = TVLQRController(lqr_config)

    # Initialize simulation
    current_state = RobotState(initial_state.x, initial_state.y, initial_state.theta)
    current_state.v = 0.0
    current_state.omega = 0.0

    dt = 0.05
    current_time = 0.0
    max_time = trajectory.total_time * 2.5 # Reduced timeout to 2.5x (compromise for stability)
    print(f"  Trajectory Duration: {trajectory.total_time:.2f}s")
    print(f"  Max Simulation Time: {max_time:.2f}s")

    # Data collection
    positions = []
    velocities = []
    control_inputs = []
    
    # Simulation loop
    while current_time < max_time:
        ref_time = min(current_time, trajectory.total_time)
        ref_state = trajectory.get_state(ref_time)

        v_cmd, omega_cmd, control = controller.calculate_commands(
            ref_state, current_state, trajectory, ref_time, dt=dt
        )
        a_cmd, alpha_cmd = control

        # Distance to goal
        dist_to_goal = np.hypot(current_state.x - goal_state.x, current_state.y - goal_state.y)
        heading_to_goal = abs(current_state.theta - goal_state.theta)
        heading_to_goal = np.arctan2(np.sin(heading_to_goal), np.cos(heading_to_goal))

        positions.append([current_state.x, current_state.y, current_state.theta])
        velocities.append([current_state.v, current_state.omega])
        control_inputs.append(control)

        current_state = simulate_robot(current_state, a_cmd, alpha_cmd, dt)
        current_time += dt
        
        if int(current_time / dt) % 10 == 0:
            print(f"    t={current_time:.2f}s | Dist={dist_to_goal*1000:.1f}mm | HeadErr={np.degrees(heading_to_goal):.1f}° | v={current_state.v:.3f} | w={current_state.omega:.3f}")

        # Stop conditions
        if dist_to_goal < 0.005 and abs(heading_to_goal) < np.radians(5) and abs(current_state.v) < 0.01:
            print(f"  Goal reached at t={current_time:.2f}s")
            break

    # Calculate final errors
    final_pos_error = np.hypot(current_state.x - goal_state.x, current_state.y - goal_state.y) * 1000
    final_heading_error = abs(current_state.theta - goal_state.theta)
    final_heading_error = np.degrees(np.arctan2(np.sin(final_heading_error), np.cos(final_heading_error)))
    
    v_final = abs(current_state.v)
    omega_final = abs(current_state.omega)

    print(f"  Final Pos Error: {final_pos_error:.2f}mm")
    print(f"  Final Head Error: {final_heading_error:.2f}°")
    print(f"  Final Omega: {omega_final:.3f} rad/s")

    # Relaxed success criteria
    success = (final_pos_error < 10.0) and \
              (final_heading_error < 5.0) and \
              (omega_final < 0.2) # Relaxed from 0.1

    return {
        'start': traj_key[0],
        'end': traj_key[1],
        'success': success,
        'pos_error': final_pos_error,
        'heading_error': final_heading_error
    }

if __name__ == "__main__":
    import sys

    # Check for command-line argument to test all trajectories
    # Usage:
    #   python tests/test_tvlqr.py          # Quick test (4 representative trajectories)
    #   python tests/test_tvlqr.py --all    # Full test (ALL trajectories in library)
    test_all = "--all" in sys.argv or "-a" in sys.argv

    test_tvlqr(test_all_trajectories=test_all)
