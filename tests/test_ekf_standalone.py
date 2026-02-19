import numpy as np
import matplotlib.pyplot as plt
import sys
import os

# Add project root to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.common.robot_state import RobotState
from src.hardware.robot import DifferentialDriveRobot
from src.hardware.sensors import SensorSuite
from src.navigation.localization.ekf import ExtendedKalmanFilter
from src.game.field_image import WRO2019FieldImage
from src.config import ROBOT_CONFIG

def test_ekf_square_trajectory():
    print("Initializing EKF Test...")
    
    # 1. Setup
    field = WRO2019FieldImage()
    
    # Start near a line intersection for good initial features
    start_x, start_y = 0.5, 0.5 
    initial_state = RobotState(start_x, start_y, 0.0)
    
    robot = DifferentialDriveRobot(initial_state=initial_state)
    sensors = SensorSuite(robot)
    
    # Initialize EKF with small error to test tracking stability
    # 5mm error, 0.05 rad error (approx 3 degrees)
    ekf_start_state = RobotState(start_x + 0.005, start_y - 0.005, 0.05) 
    ekf = ExtendedKalmanFilter(initial_state=ekf_start_state)
    
    # Simulation parameters
    dt = 0.05
    total_time = 30.0
    steps = int(total_time / dt)
    
    # Storage for plotting
    true_path = []
    ekf_path = []
    dr_path = [] # Dead reckoning (odometry only)
    
    # Dead reckoning state (for comparison)
    dr_state = ekf_start_state.copy()
    
    print(f"Starting simulation for {total_time}s...")
    
    for i in range(steps):
        t = i * dt
        
        # 2. Command Robot (Square pattern)
        # 0-2s: Forward
        # 2-3s: Turn 90 deg
        # 3-5s: Forward
        # ...
        
        v = 0.0
        omega = 0.0
        
        cycle_time = 8.0
        phase = t % cycle_time
        
        if phase < 3.0:
            v = 0.3 # 30 cm/s
            omega = 0.0
        elif phase < 4.5:
            v = 0.0
            omega = np.pi / 2 / 1.5 # 90 deg turn
        elif phase < 7.5:
            v = 0.3
            omega = 0.0
        else:
            v = 0.0
            omega = 0.0
            
        # 3. Execute Motion (Physics)
        # Robot updates its true_state internally
        left_rot, right_rot = robot.execute_velocity_command(v, omega, dt)
        true_path.append((robot.true_state.x, robot.true_state.y))
        
        # 4. Update Sensors
        sensors.update_encoders(left_rot, right_rot)
        left_ticks, right_ticks = sensors.read_encoder_deltas()
        
        # 5. EKF Prediction
        ekf.predict_from_encoders(left_ticks, right_ticks, dt)
        
        # Update Dead Reckoning (for comparison)
        # Simple odometry integration
        wheel_radius = ROBOT_CONFIG['wheel_radius']
        wheel_base = ROBOT_CONFIG['wheel_base']
        resolution = 360
        
        d_left = left_ticks * (2*np.pi/resolution) * wheel_radius
        d_right = right_ticks * (2*np.pi/resolution) * wheel_radius
        d_center = (d_left + d_right) / 2
        d_theta = (d_right - d_left) / wheel_base
        
        dr_state.x += d_center * np.cos(dr_state.theta)
        dr_state.y += d_center * np.sin(dr_state.theta)
        dr_state.theta += d_theta
        dr_path.append((dr_state.x, dr_state.y))
        
        # 6. EKF Correction
        # Get sensor readings based on TRUE robot position
        true_sensor_pos = robot.get_sensor_positions()
        sensor_readings = sensors.read_color_sensors_rgb(field, true_sensor_pos)
        
        # Define offsets (x_body, y_body)
        sensor_offsets = {
            'left': (robot.sensor_offset_forward, robot.sensor_spacing / 2),
            'right': (robot.sensor_offset_forward, -robot.sensor_spacing / 2),
            'rear': (robot.sensor_offset_rear, 0.0)
        }
        
        ekf.correct_with_rgb(sensor_readings, sensor_offsets, field)
        
        ekf_state = ekf.get_state()
        ekf_path.append((ekf_state.x, ekf_state.y))
        
        if i % 20 == 0:
            ekf_error = np.sqrt((ekf_state.x - robot.true_state.x)**2 + (ekf_state.y - robot.true_state.y)**2)
            dr_error = np.sqrt((dr_state.x - robot.true_state.x)**2 + (dr_state.y - robot.true_state.y)**2)
            print(f"t={t:.1f}s | EKF Err: {ekf_error*1000:.1f}mm | DR Err: {dr_error*1000:.1f}mm")

    # 7. Visualize
    true_path = np.array(true_path)
    ekf_path = np.array(ekf_path)
    dr_path = np.array(dr_path)
    
    plt.figure(figsize=(10, 10))
    field.visualize(plt.gca())
    
    plt.plot(true_path[:, 0], true_path[:, 1], 'g-', label='Ground Truth', linewidth=2)
    plt.plot(dr_path[:, 0], dr_path[:, 1], 'r--', label='Dead Reckoning (Odom)', linewidth=1)
    plt.plot(ekf_path[:, 0], ekf_path[:, 1], 'b-', label='EKF Estimate', linewidth=2)
    
    # Plot final uncertainty
    ekf.visualize_uncertainty(plt.gca(), color='blue')
    
    plt.legend()
    plt.title("EKF Performance Verification")
    plt.savefig("ekf_verification.png")
    print("Verification plot saved to ekf_verification.png")

if __name__ == "__main__":
    test_ekf_square_trajectory()
