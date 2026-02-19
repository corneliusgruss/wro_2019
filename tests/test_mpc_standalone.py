import numpy as np
import matplotlib.pyplot as plt
import sys
import os

# Add project root to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.common.robot_state import RobotState
from src.navigation.control.mpc_controller import MPCController
from src.navigation.planning.trajectory_optimization import Trajectory
from src.config import ROBOT_CONFIG

class MockTrajectory:
    def __init__(self, total_time=5.0):
        self.total_time = total_time
        
    def get_state(self, t):
        # Simple straight line trajectory: x = 0.2 * t
        if t > self.total_time:
            t = self.total_time
        return RobotState(0.2 * t, 0.0, 0.0)
        
    def get_velocity_commands(self, t):
        if t >= self.total_time:
            return 0.0, 0.0
        return 0.2, 0.0

def test_mpc_simple():
    print("Initializing MPC Test...")
    
    # 1. Setup
    controller = MPCController(verbose=False)
    
    # Initial state (slightly off from start)
    current_state = RobotState(0.0, 0.05, 0.1) # 5cm y-error, 0.1 rad heading error
    
    # Trajectory
    trajectory = MockTrajectory(total_time=5.0)
    
    # Simulation
    dt = 0.05
    total_time = 6.0 # Run slightly past end
    steps = int(total_time / dt)
    
    path_x = []
    path_y = []
    
    print(f"Starting simulation for {total_time}s...")
    
    for i in range(steps):
        t = i * dt
        
        # 2. Get Control
        try:
            v_cmd, omega_cmd = controller.calculate_commands(current_state, trajectory, t)
        except Exception as e:
            print(f"MPC Failed at t={t:.2f}: {e}")
            break
            
        # 3. Simulate Motion (Simple Kinematics)
        current_state.x += v_cmd * np.cos(current_state.theta) * dt
        current_state.y += v_cmd * np.sin(current_state.theta) * dt
        current_state.theta += omega_cmd * dt
        
        path_x.append(current_state.x)
        path_y.append(current_state.y)
        
        if i % 10 == 0:
            ref = trajectory.get_state(t)
            error = np.sqrt((current_state.x - ref.x)**2 + (current_state.y - ref.y)**2)
            print(f"t={t:.2f} | v={v_cmd:.3f} w={omega_cmd:.3f} | Pos={current_state.x:.3f},{current_state.y:.3f} | Err={error*1000:.1f}mm")

    # 4. Visualize
    plt.figure(figsize=(10, 5))
    plt.plot(path_x, path_y, 'b-', label='Robot Path')
    
    # Draw reference path
    ref_x = [0.2 * t for t in np.linspace(0, 5, 100)]
    ref_y = [0.0 for _ in ref_x]
    plt.plot(ref_x, ref_y, 'g--', label='Reference')
    
    plt.legend()
    plt.axis('equal')
    plt.grid(True)
    plt.title("MPC Tracking Performance")
    plt.savefig("mpc_test.png")
    print("Plot saved to mpc_test.png")

if __name__ == "__main__":
    test_mpc_simple()
