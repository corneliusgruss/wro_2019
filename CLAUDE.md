# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

This is a retrospective project revisiting the WRO (World Robot Olympiad) 2019 Senior challenge - a robotics competition the author competed in during high school, achieving top 10 placement in Germany. Six years later, after studying Mechanical Engineering at TUM and completing a Master's in Robotics & Autonomous Systems at Boston University, this project reimagines how the challenge could be solved using modern probabilistic robotics techniques.

**The Journey**: Back in 2019, the solution relied on traditional approaches - line following with color sensors, dead reckoning with encoder counts, and reactive behavior. Now, equipped with knowledge of Extended Kalman Filters, trajectory optimization, and model predictive control theory, this simulation explores: "How would I solve this problem today?"

**The Constraint**: Without access to the original Lego parts, this is a pure simulation based on best estimates of motor errors and noise characteristics observed during the original competition ([Original 2019 run on YouTube](https://youtu.be/If-FHel8r2U?si=6nJ8uucEKklUUUka)).

**Key Innovation**: The WRO 2019 competition field is represented pixel-perfectly - the actual field PDF is converted to a 6695×3240 pixel numpy array (0.35mm/pixel), allowing exact color sampling at any (x,y) position. This preserves all the nuances of the actual printed field mat.

## Running the Simulation

### Setup
```bash
# Activate virtual environment (already exists)
source venv/bin/activate

# Install dependencies (if needed)
pip install -r requirements.txt
```

### Main Commands
```bash
# Run the full game simulation with real-time visualization
python run_challenge.py

# Generate trajectory library (must be run before simulation)
python -m src.navigation.planning.trajectory_library

# Test MPC controller
python test_mpc.py

# Test individual components
python test_ekf_standalone.py
python test_trajectory_optimization.py
```

### Development Workflow
- The simulation uses matplotlib animation at 10 FPS (100ms intervals)
- Trajectory library must exist at `data/wro2019_trajectory_library.pkl` before running `run_challenge.py`
- All configuration parameters are centralized in `src/config.py`

## Architecture

### Module Organization

**`src/game/`** - Game mechanics and field representation
- `field_image.py`: Loads WRO field PDF as pixel array (0.35mm/pixel resolution)
- `game_logic.py`: State machine implementing WRO 2019 challenge rules
  - Decision tree router scanning: Column 2 scanned top-to-bottom, Column 1 order depends on white router position
  - Fixed delivery pattern: 1st→RED, 2nd→BLUE, 3rd→GREEN, 4th→YELLOW
- `game_config.py`: Game-specific constants (field dimensions, waypoint positions)
- `routers.py`: Router position management and collision detection
  - `get_router_positions_meters()`, `get_router_circles()`, `is_near_router()`
- `obstacles.py`: Barrier and cable collision detection
- `obstacle_detection.py`: Color-based obstacle detection logic

**`src/hardware/`** - Robot and sensor models
- `robot.py`: `DifferentialDriveRobot` with realistic motion noise models
  - `execute_velocity_command()`: Industry-standard interface (v, ω → wheel motion)
  - Clean dependency injection for configs (testable, no global access)
- `sensors.py`: `SensorSuite` with color sensors and encoder noise
  - Batch encoder operations (`update_encoders()`, `read_encoder_deltas()`)
  - Clean dependency injection pattern

**`src/system/`** - High-level robot orchestration
- `robot_system.py`: `RobotSystem` orchestrator class (industry-standard architecture)
  - **Owns the controller** - manages complete robotics pipeline
  - High-level interface: `follow_trajectory(trajectory, time, dt)` ← ONE LINE!
  - Low-level interface: `execute_control_step(v, ω, dt)` for direct velocity control
  - Matches ROS patterns: `controller_manager`, `move_base`
  - Encapsulates: trajectory tracking, inverse kinematics, motion, odometry, sensor fusion
  - **Controller polymorphism**: Automatically detects MPC vs TV-LQR by inspecting controller interface

**`src/navigation/localization/`** - State estimation
- `ekf.py`: Extended Kalman Filter for probabilistic localization
  - Fuses encoder odometry with continuous RGB photometric measurements
  - Uses field gradient for measurement model (robust to lighting variations)
  - Tuned with motion/measurement noise in `LOCALIZATION_CONFIG`

**`src/navigation/planning/`** - Path planning
- `trajectory_optimization.py`: Generates smooth trajectories between waypoints
  - Uses Hermite-Simpson collocation (3rd-order accurate)
- `trajectory_library.py`: Pre-computed trajectory database
  - Stores optimal paths between all waypoint pairs
  - Run as module to generate: `python -m src.navigation.planning.trajectory_library`

**`src/navigation/control/`** - Trajectory following
- `mpc_controller.py`: **Model Predictive Control** (PRIMARY CONTROLLER)
  - Adaptive horizon based on velocity and stopping requirements
  - Contouring control in Frenet frame (cross-track error, lag error)
  - Dynamic dt adaptation, warm starting for efficiency
  - Uses dynamic model with mass/inertia (not purely kinematic)
- `tvlqr_controller.py`: TV-LQR Controller (LEGACY - kept for reference)

**`src/visualization/`** - Modular visualization system
- `robot_visualizer.py`: Robot rendering with trail and sensor visualization
- `router_visualizer.py`: Router state and pickup visualization
- `path_visualizer.py`: Trajectory rendering
- `goal_visualizer.py`: Goal position markers
- `game_info_visualizer.py`: State machine display
- **Pattern**: Each visualizer owns its matplotlib artists, reuses them (no ax.clear()!)

**`src/common/`** - Shared utilities
- `robot_state.py`: `RobotState` dataclass (x, y, theta)

**`src/config.py`** - Centralized configuration
- `ROBOT_CONFIG`: Physical parameters (wheel base, radius, encoder resolution, mass, inertia)
- `SENSOR_CONFIG`: Sensor placement and noise models
- `LOCALIZATION_CONFIG`: EKF parameters
- `CONTROL_CONFIG`: Contains both `mpc` and `tvlqr` sub-configs
- `GAME_TIMING_CONFIG`: Waypoint tolerances, task durations, settling time

### Control Flow (Industry-Standard Architecture)

**Overview**: The simulation uses clean separation of concerns - `run_challenge.py` handles game logic and animation, while `RobotSystem` orchestrates all robotics details (control, motion, sensing, estimation).

1. **Initialization** (`run_challenge.py`)
   - Load field image and trajectory library
   - Initialize robot at 'home' waypoint
   - Create MPC controller: `MPCController(verbose=False)`
   - Create `RobotSystem` orchestrator (encapsulates Robot + Sensors + EKF + Controller)
   - Initialize game state machine and modular visualization

2. **Animation Loop** (`run_challenge.py`)
   - **Moving phase**: Robot follows current trajectory
     - **Follow trajectory**: `system.follow_trajectory(trajectory, time, dt)` ← ONE LINE!
       - RobotSystem handles: control → motion → sensing → estimation
     - Check arrival conditions:
       - Position within tolerance (15mm)
       - Heading within tolerance (5°)
       - Settled for 200ms
       - Or timeout at 2.0x trajectory time
   - **Idle phase**: Robot at waypoint
     - Query game logic for next destination
     - Retrieve trajectory from library
     - Transition to moving phase

3. **RobotSystem Pipeline** (`robot_system.py:follow_trajectory()`)
   - **MPC path** (detects `horizon_time_nominal` attribute):
     - `controller.calculate_commands(estimated_state, trajectory, current_time)` → (v, ω)
     - MPC queries trajectory internally - no target state needed
   - **TV-LQR path** (legacy):
     - Get target: `trajectory.get_state(current_time)`
     - `controller.calculate_commands(target_state, estimated_state, trajectory, current_time, dt)` → (v, ω)
   - **Common pipeline**:
     - Execute motion: `robot.execute_velocity_command(v, ω, dt)`
     - Update sensors: `sensors.update_encoders(left_rot, right_rot)`
     - Predict state: `ekf.predict_from_encoders(...)`
     - Correct state: `ekf.correct_with_rgb(...)`

4. **Game State Machine** (`game_logic.py`)
   - Implements WRO 2019 rules: scan routers, determine delivery order
   - Uses decision tree to optimize scanning order based on white router position

## Key Coordinate Systems

- **World Frame**: Meters, origin at field corner
- **Field Image**: Pixels, 0.35mm/pixel, stored as numpy array (flipped on y-axis)
- **Robot Frame**: x-forward, y-left, theta in radians
- **Game Notation**: (column, row) where column 1=West, 2=East; rows 1-3 from top

## Important Implementation Details

### Architecture Pattern: Velocity-Based Control

**Command Interface**: `execute_velocity_command(v, omega, dt)`
- Controller outputs: Linear velocity `v` (m/s) and angular velocity `ω` (rad/s) in body frame
- Robot handles: Inverse kinematics to convert (v, ω) → wheel speeds
- This is the **ROS standard** (`cmd_vel` topic on `/mobile_base/commands/velocity`)

**MPC Dynamics**: Although MPC uses a dynamic model internally (mass, inertia), it outputs velocity commands that the kinematic robot simulator executes instantly. This matches real hardware where motor controllers handle torque/current control.

**Architectural Layers**:
```
┌─────────────────────────────────┐
│      run_challenge.py           │  Game logic, trajectory selection, animation
└────────────────┬────────────────┘
                 │ Trajectory to follow
                 ↓
┌────────────────────────────────────────────────────────┐
│              RobotSystem                               │
│  ┌──────────┐  ┌────────┐  ┌─────────┐  ┌──────────┐ │
│  │   MPC    │→ │ Robot  │→ │ Sensors │→ │   EKF    │ │
│  └──────────┘  └────────┘  └─────────┘  └──────────┘ │
│                                                        │
│  Orchestrates: Control → Motion → Sensing → Estimate  │
└────────────────────────────────────────────────────────┘
```

**Key Insight**: run_challenge.py never touches control concepts (velocity, commands, states). It only knows about trajectories and game logic. This is how real robots work!

### Configuration Dependency Injection

All components (`Robot`, `SensorSuite`, `EKF`, `MPCController`) follow **clean dependency injection pattern**:

```python
# Production: Uses global configs (defaults)
robot = DifferentialDriveRobot(initial_state=home_state)

# Testing: Inject custom configs (no global dependencies)
test_robot = DifferentialDriveRobot(
    initial_state=test_state,
    robot_config={'wheel_base': 0.12, ...},
    noise_config={'motion_noise': {'forward': 0.0, ...}}  # Zero noise for testing
)
```

**Benefits**:
- Testability: Components can be tested in isolation with controlled parameters
- Flexibility: Different configs for simulation vs hardware vs testing
- No global state: Each instance can have different configs

## Tuning Parameters (src/config.py)

### MPC Controller (`CONTROL_CONFIG['mpc']`)
```python
'horizon': 30,                  # Number of time steps to preview
'dt': 0.05,                    # Time step for discretization (50ms)
'lookahead_distance': 1.0,     # Spatial lookahead for trajectory sampling (1m)
'Q_contouring': 100.0,         # Cross-track error cost
'Q_lag': 100.0,                # Lag error cost (progress along path)
'Q_heading': 200.0,            # Heading alignment cost
'Q_v': 5.0,                    # Linear velocity tracking cost
'Q_omega': 1.0,                # Angular velocity tracking cost
'R': [0.1, 0.01],              # Control effort costs [v, ω]
'R_delta': [5.0, 2.0],         # Control smoothness costs [Δv, Δω]
'adaptive_horizon': True,       # Enable adaptive horizon based on velocity
'horizon_time_nominal': 1.5,   # Nominal preview time (seconds)
```

**Tuning Guide**:
- ↑ `Q_contouring`: Tighter path following, may cause oscillations
- ↑ `Q_lag`: Faster progress, may cut corners
- ↑ `Q_heading`: Better heading alignment, slower turns
- ↑ `R_delta`: Smoother control, slower response

### Noise Models (`ROBOT_CONFIG`, `SENSOR_CONFIG`)
- Motion noise: 1% forward error, 2% turn error, 0.5% drift
- Encoder noise: 0.5% systematic, 0.2% random
- Color sensor: 5.0 RGB units standard deviation

### EKF Parameters (`LOCALIZATION_CONFIG`)
- Process noise: Tuned to motion model characteristics
- Measurement noise: 5.0 RGB units (matches sensor noise)
- Innovation threshold: Prevents bad corrections from outliers
- Max correction: 0.05m limit avoids divergence

### Game Timing (`GAME_TIMING_CONFIG`)
- Waypoint tolerance: 0.015 m (15mm)
- Heading tolerance: 0.087 rad (5°)
- Settling time: 0.2s (must stay in tolerance)
- Timeout factor: 2.0x trajectory time
- Scan/pickup/place durations: 0.5s / 1.0s / 1.0s

## File Paths and Data

- Field PDFs: `WRO2019-RC-Senior-Spielfeldmatte-Druck.pdf`
- Trajectory library: `data/wro2019_trajectory_library.pkl` (must be generated before running)
- Test files: `test_mpc.py`, `test_ekf_standalone.py`, `test_trajectory_optimization.py`

## Configuration Philosophy

**All tunable parameters live in `src/config.py`**. When modifying behavior:
1. Check if parameter exists in config dictionaries
2. Adjust in config rather than hardcoding
3. Use descriptive comments explaining parameter effects
4. Test changes with `test_mpc.py` to verify control performance

## Common Gotchas

- **Field y-axis is flipped** when converting between image pixels and world coordinates
- **Routers use (column, row) notation** in game logic, not (x, y) coordinates
- **Settling time required**: Robot must stay within tolerance for 200ms, not just touch it
- **MPC vs TV-LQR signatures differ**: MPC doesn't need target_state, TV-LQR does
- **Trajectory library must be generated** before running simulation
- **Visualization artists are reused**: Don't use `ax.clear()` - update artists with `set_data()`
