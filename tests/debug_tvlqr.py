
import numpy as np
import pickle
import sys
import os
from dataclasses import dataclass

# Add src to path
sys.path.append(os.getcwd())

from src.navigation.control.tvlqr_controller import TVLQRController, TVLQRConfig, compute_trajectory_lqr_gains
from src.common.robot_state import RobotState
from src.navigation.planning.trajectory_library import WaypointInfo
from src.config import CONTROLLER_CONFIG, ROBOT_CONFIG

def simulate_robot(state, a_cmd, alpha_cmd, dt):
    v_max = 0.47
    omega_max = 7.3
    
    def dynamics(x, y, theta, v, omega, a, alpha):
        return np.array([
            v * np.cos(theta),
            v * np.sin(theta),
            omega,
            a,
            alpha
        ])

    x0 = np.array([state.x, state.y, state.theta, state.v, state.omega])
    
    k1 = dynamics(x0[0], x0[1], x0[2], x0[3], x0[4], a_cmd, alpha_cmd)
    x1 = x0 + 0.5 * dt * k1
    k2 = dynamics(x1[0], x1[1], x1[2], x1[3], x1[4], a_cmd, alpha_cmd)
    x2 = x0 + 0.5 * dt * k2
    k3 = dynamics(x2[0], x2[1], x2[2], x2[3], x2[4], a_cmd, alpha_cmd)
    x3 = x0 + dt * k3
    k4 = dynamics(x3[0], x3[1], x3[2], x3[3], x3[4], a_cmd, alpha_cmd)
    
    x_next = x0 + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
    
    x_next[3] = np.clip(x_next[3], -v_max, v_max)
    x_next[4] = np.clip(x_next[4], -omega_max, omega_max)
    
    next_state = RobotState(x_next[0], x_next[1], x_next[2])
    next_state.v = x_next[3]
    next_state.omega = x_next[4]
    return next_state

def run_debug():
    print("Loading trajectory...")
    try:
        with open('data/wro2019_trajectory_library.pkl', 'rb') as f:
            traj_lib = pickle.load(f)
    except FileNotFoundError:
        print("Library not found")
        return

    traj_key = ('block_scan', 'router_2_1_scan', None)
    trajectory = traj_lib['trajectories'][traj_key]
    
    print(f"Trajectory duration: {trajectory.total_time}")
    
    # Recompute gains
    print("Recomputing LQR gains...")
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
    
    trajectory.lqr_gains = compute_trajectory_lqr_gains(
        trajectory.states,
        trajectory.controls,
        trajectory.dt,
        lqr_config
    )
    
    # Check last gain
    print(f"Last gain matrix norm: {np.linalg.norm(trajectory.lqr_gains[-1])}")
    print(f"Last gain matrix:\n{trajectory.lqr_gains[-1]}")

    # Setup simulation
    start_state = trajectory.get_state(0.0)
    initial_state = RobotState(start_state.x + 0.1, start_state.y - 0.2, start_state.theta - 0.1)
    
    controller = TVLQRController(lqr_config)
    current_state = RobotState(initial_state.x, initial_state.y, initial_state.theta)
    current_state.v = 0.0
    current_state.omega = 0.0
    
    dt = 0.05
    current_time = 0.0
    max_time = trajectory.total_time + 2.0
    
    goal_state = trajectory.get_state(trajectory.total_time)
    
    print("\nStarting simulation...")
    while current_time < max_time:
        ref_time = min(current_time, trajectory.total_time)
        ref_state = trajectory.get_state(ref_time)
        
        v_cmd, omega_cmd, control = controller.calculate_commands(
            ref_state, current_state, trajectory, ref_time
        )
        a_cmd, alpha_cmd = control
        
        dist_to_goal = np.hypot(current_state.x - goal_state.x, current_state.y - goal_state.y)
        
        if current_time > trajectory.total_time - 0.1:
             print(f"t={current_time:.2f}, dist={dist_to_goal*1000:.1f}mm, v={current_state.v:.3f}, a={a_cmd:.3f}, alpha={alpha_cmd:.3f}")
        
        current_state = simulate_robot(current_state, a_cmd, alpha_cmd, dt)
        current_time += dt
        
        if dist_to_goal < 0.005 and abs(current_state.v) < 0.01:
            print("Goal reached!")
            break

if __name__ == "__main__":
    run_debug()
