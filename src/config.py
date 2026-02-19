"""
Central configuration file for the WRO 2019 simulation.
All tunable parameters and constants should be defined here.
"""

# ============================================================================
# ROBOT PHYSICAL PARAMETERS (in meters)
# ============================================================================
ROBOT_CONFIG = {
    'body_width': 0.15,
    'body_length': 0.15,
    'wheel_base': 0.13,
    'wheel_radius': 0.018,
    'wheel_width': 0.008,
    'encoder_resolution': 360,
    'max_motor_rpm': 250,
    # Dynamics parameters (for MPC)
    'mass': 0.4,  # kg - LEGO robot mass estimate
    'moment_of_inertia': 0.0015,  # kg⋅m² - Rectangular body approximation
}

# ============================================================================
# SENSOR CONFIGURATION
# ============================================================================
SENSOR_CONFIG = {
    'color_sensor_offset_forward': 0.08,
    'color_sensor_offset_rear': -0.07,  # New rear sensor for heading correction
    'color_sensor_spacing': 0.08,
    'color_sensor_noise_std': 5.0, # RGB units
    'color_sensor_detection_radius': 0.015,
}

# ============================================================================
# ENCODER CONFIGURATION (Industry-Standard Wheel Odometry)
# ============================================================================
ENCODER_CONFIG = {
    # Encoder resolution (ticks per wheel revolution)
    # 360 ticks/rev = 1° angular resolution
    # Each tick = 2π × 18mm / 360 = 0.314mm linear resolution
    'resolution': 360,

    # Systematic error (calibration, wheel radius uncertainty)
    # 0.5% error typical for differential drive robots
    # Causes consistent drift in odometry over time
    'systematic_error': 0.005,

    # Random noise (tick dropout, slip, quantization effects)
    # 0.2% random variation per measurement
    # Models floor friction variations, encoder jitter
    'random_noise': 0.002,

    # Enable quantization (integer tick rounding)
    # True = realistic (only report integer ticks)
    # False = idealized (report fractional ticks)
    'quantization': True,
}

# ============================================================================
# NOISE MODELS
# ============================================================================
NOISE_CONFIG = {
    'motion_noise': {
        'forward': 0.01,
        'turn': 0.02,
        'drift': 0.005,
    },
    'encoder_noise': {
        'systematic': 0.005,
        'random': 0.002,
    },
}

# ============================================================================
# LOCALIZATION EKF
# ============================================================================
LOCALIZATION_CONFIG = {
    'ekf': {
        'initial_uncertainty': {'x': 0.01, 'y': 0.01, 'theta': 0.05},
        # Motion noise kept at original values (already well-tuned)
        # Added drift term for proper heading covariance maintenance
        'motion_noise': {'forward': 0.08, 'rotation': 0.15, 'drift': 0.1},
        'measurement_noise': {'position': 0.05, 'bearing': 0.1},
    }
}

# ============================================================================
# FEEDBACK CONTROLLERS
# ============================================================================
CONTROLLER_CONFIG = {
    'mpc': {
        'min_horizon_distance': 0.1,
        'horizon': 30,  # Increased from 15 - need longer foresight for large maneuvers
        'dt': 0.05,  # Reduced from 0.1 - match benchmark timestep for better dynamics
        # Distance-based lookahead (meters) - horizon collapses near goals for smooth stopping
        # Shorter = more conservative, Longer = more aggressive
        'lookahead_distance': 1.0,  # 1.0m spatial lookahead (was 0.5m - too short!)
        # Contouring control costs - balanced for robustness
        'Q_contouring': 100.0,  # Reduced from 10000 - was paralyzing the controller!
        'Q_lag': 100.0,  # Increased to 100 - need high ratio vs Q_v to ensure convergence!
        'Q_heading': 200.0,  # Increased from 50 - heading alignment is critical!
        'Q_v': 5.0,  # Velocity tracking cost (Increased from 1.0 to enforce stopping)
        'Q_omega': 1.0,  # Angular velocity tracking cost
        # Control costs (for accelerations in new dynamic model)
        'R': [0.1, 0.01],  # Cost on [a, α]
        'R_delta': [5.0, 2.0],  # Smoothness cost on Δ[a, α]
        'terminal_cost_factor': 10.0,
        # Velocity limits
        'v_max': 0.47,  # m/s
        'omega_max': 7.3,  # rad/s
        # Acceleration limits (matches trajectory planner)
        'a_max': 2.0,  # m/s² linear acceleration
        'alpha_max': 10.0,  # rad/s² angular acceleration
    },
    'tvlqr': {
        # State cost matrix diagonal: [x, y, theta, v, omega]
        # Higher values = stronger tracking of that state
        # Increased velocity costs for better damping during tracking
        'Q_diag': [20000.0, 20000.0, 10000.0, 500.0, 250.0],

        # Control cost matrix diagonal: [a, alpha]
        # Lower values = more aggressive control, needed for quick response
        'R_diag': [0.1, 0.05],

        # Terminal cost matrix diagonal: [x, y, theta, v, omega]
        # Critical: Balance position seeking vs velocity damping!
        # Position costs (1e8): Extremely strong goal-seeking (1mm error costs 1000)
        # Velocity costs (1e5): Proportional damping (50mm/s error costs 250)
        # Ratio 500:1 prioritizes position over velocity matching
        # 10x stronger than original to achieve sub-3mm precision!
        'Q_f_diag': [1e8, 1e8, 5e7, 1e5, 1e5],

        # Robot limits (same as trajectory planner)
        'v_max': 0.47,  # m/s
        'omega_max': 7.3,  # rad/s
        'a_max': 2.0,  # m/s²
        'alpha_max': 10.0,  # rad/s²
    },
}

# ============================================================================
# GAME TIMING & TOLERANCES
# ============================================================================
GAME_TIMING_CONFIG = {
    # Precision positioning for Lego placement
    # Relaxed tolerances for LEGO hardware reality
    'waypoint_tolerance': 0.015,  # meters (15mm - realistic for LEGO)
    'heading_tolerance': 0.087,   # radians (5 degrees - realistic alignment)
    'velocity_tolerance': 0.02,   # m/s (robot must be nearly stopped)
    'angular_velocity_tolerance': 0.1,  # rad/s (no spinning)

    # Settling time - robot must stay within tolerances for this duration
    'settling_time': 0.2,  # seconds (ensure stable arrival)

    # Task durations
    'scan_color_time': 0.5,
    'pickup_router_time': 1.0,
    'place_router_time': 1.0,
}
