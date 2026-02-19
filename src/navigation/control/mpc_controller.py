"""
Adaptive Horizon MPC Controller

Physics-based horizon calculation for robust trajectory tracking
Automatically adjusts preview distance based on velocity and stopping requirements
"""

import numpy as np
import casadi as ca
from typing import Optional, Tuple
from src.common.robot_state import RobotState
from src.config import CONTROLLER_CONFIG, GAME_TIMING_CONFIG


class MPCController:
    """
    Adaptive Horizon MPC with dynamics-aware preview

    Key features:
    - Horizon automatically adapts based on current velocity and stopping distance
    - Ensures sufficient preview for safe deceleration to goal
    - Consistent performance across different trajectories
    - No manual tuning needed for different approach speeds
    """

    def __init__(self,
                 # Horizon parameters
                 horizon_time_nominal: float = 1.5,      # Nominal time horizon (seconds)
                 horizon_points: int = 15,               # Number of points in horizon
                 dt_nominal: float = 0.05,               # Nominal time step
                 min_preview_time: float = 0.5,          # Minimum time to look ahead (seconds)
                 stopping_distance_safety: float = 1.5,  # Safety factor for stopping distance
                 reaction_time: float = 0.1,             # Reaction/computation delay (seconds)
                 # Cost weights (tuned based on diagnostics)
                 Q_track: float = 2000.0,         # Cross-track error weight (increased to reduce corner cutting)
                 Q_lag: float = 100.0,            # Lag error weight (increased to ensure convergence)
                 Q_heading: float = 20.0,         # Heading error weight
                 Q_v: float = 5.0,                # Velocity tracking weight (increased to enforce stopping)
                 Q_omega: float = 1.25,           # Angular velocity tracking weight (optimized for speed)
                 R_accel: float = 0.0,            # Acceleration penalty (removed - rely on hard limits)
                 R_alpha: float = 0.0,            # Angular acceleration penalty (removed - rely on hard limits)
                 R_jerk: float = 0.1,            # Jerk penalty (increased to eliminate oscillations)
                 terminal_weight: float = 1000.0,   # Terminal cost multiplier (increased to prevent overshoot)
                 terminal_velocity_weight: float = 120.0, # Terminal velocity penalty (increased to ensure full stop)
                 # Terminal constraints
                 use_terminal_constraints: bool = True,
                 terminal_position_tolerance: float = GAME_TIMING_CONFIG['waypoint_tolerance'],
                 terminal_heading_tolerance: float = GAME_TIMING_CONFIG['heading_tolerance'],
                 terminal_velocity_tolerance: float = GAME_TIMING_CONFIG['velocity_tolerance'],
                 terminal_angular_velocity_tolerance: float = GAME_TIMING_CONFIG['angular_velocity_tolerance'],
                 # Time step bounds
                 dt_min: float = 0.02,  # Minimum time step (seconds)
                 dt_max: float = 0.10,  # Maximum time step (seconds)
                 # Other constants
                 min_horizon_distance: float = 0.02,  # Minimum 2cm horizon
                 velocity_taper_distance: float = 0.05,  # Start velocity taper at 5cm
                 min_velocity_for_calculation: float = 0.1,  # Min velocity for horizon calc (m/s)
                 omega_threshold: float = 1e-6,  # Threshold for straight vs arc motion
                 relaxed_position_tolerance: float = 1.0,  # When constraints inactive (m)
                 # Limits (from robot config)
                 v_max: float = CONTROLLER_CONFIG['mpc']['v_max'],
                 omega_max: float = CONTROLLER_CONFIG['mpc']['omega_max'],
                 a_max: float = CONTROLLER_CONFIG['mpc']['a_max'],
                 alpha_max: float = CONTROLLER_CONFIG['mpc']['alpha_max'],
                 verbose: bool = False):

        # Horizon parameters
        self.horizon_time_nominal = horizon_time_nominal
        self.N = horizon_points
        self.dt_nominal = dt_nominal
        self.min_preview_time = min_preview_time
        self.stopping_distance_safety = stopping_distance_safety
        self.reaction_time = reaction_time

        # Weights
        self.Q_track = Q_track
        self.Q_lag = Q_lag
        self.Q_heading = Q_heading
        self.Q_v = Q_v
        self.Q_omega = Q_omega
        self.R_accel = R_accel
        self.R_alpha = R_alpha
        self.R_jerk = R_jerk
        self.terminal_weight = terminal_weight
        self.terminal_velocity_weight = terminal_velocity_weight

        # Terminal constraints
        self.use_terminal_constraints = use_terminal_constraints
        self.terminal_position_tolerance = terminal_position_tolerance
        self.terminal_heading_tolerance = terminal_heading_tolerance
        self.terminal_velocity_tolerance = terminal_velocity_tolerance
        self.terminal_angular_velocity_tolerance = terminal_angular_velocity_tolerance

        # Time step bounds
        self.dt_min = dt_min
        self.dt_max = dt_max

        # Other constants
        self.min_horizon_distance = min_horizon_distance
        self.velocity_taper_distance = velocity_taper_distance
        self.min_velocity_for_calculation = min_velocity_for_calculation
        self.omega_threshold = omega_threshold
        self.relaxed_position_tolerance = relaxed_position_tolerance

        # Limits
        self.v_max = v_max
        self.omega_max = omega_max
        self.a_max = a_max
        self.alpha_max = alpha_max

        self.verbose = verbose

        # Setup optimization
        self._setup_optimization()

        # Warm start
        self.prev_X = None
        self.prev_U = None
        self.prev_dt = None

        # Debug storage for last solve (used by diagnostic tests)
        self._debug_last_solution = None

        if verbose:
            print(f"=== Adaptive Horizon MPC ===")
            print(f"  Nominal horizon: {horizon_time_nominal:.1f}s over {horizon_points} points")
            print(f"  Min preview time: {min_preview_time:.1f}s")
            print(f"  Stopping safety factor: {stopping_distance_safety:.1f}x")
            print(f"  Reaction time: {reaction_time:.2f}s")
            if use_terminal_constraints:
                print(f"  Terminal constraints ENABLED:")
                print(f"    Position tolerance: {terminal_position_tolerance*1000:.1f}mm")
                print(f"    Heading tolerance: {np.degrees(terminal_heading_tolerance):.1f}°")
                print(f"    Velocity tolerance: {terminal_velocity_tolerance*1000:.1f}mm/s")
            else:
                print(f"  Terminal costs: weight={terminal_weight:.0f}")

    def _setup_optimization(self):
        """Setup CasADi optimization problem"""
        self.opti = ca.Opti()

        # Decision variables
        self.X = self.opti.variable(5, self.N + 1)  # [x, y, θ, v, ω]
        self.U = self.opti.variable(2, self.N)      # [a, α]
        self.dt = self.opti.variable(self.N, 1)     # Variable time steps

        # Parameters
        self.x_init = self.opti.parameter(5, 1)
        self.path_ref = self.opti.parameter(5, self.N + 1)  # [x_ref, y_ref, θ_ref, v_ref, ω_ref]

        # Build objective
        cost = 0

        for k in range(self.N):
            # Reference
            x_ref = self.path_ref[0, k]
            y_ref = self.path_ref[1, k]
            theta_ref = self.path_ref[2, k]
            v_ref = self.path_ref[3, k]
            omega_ref = self.path_ref[4, k]

            # State
            x = self.X[0, k]
            y = self.X[1, k]
            theta = self.X[2, k]
            v = self.X[3, k]
            omega = self.X[4, k]

            # Frenet frame errors
            dx = x - x_ref
            dy = y - y_ref

            # Cross-track error (perpendicular to path)
            e_cross = -ca.sin(theta_ref) * dx + ca.cos(theta_ref) * dy

            # Lag error (along path)
            e_lag = ca.cos(theta_ref) * dx + ca.sin(theta_ref) * dy

            # Heading error
            e_heading = theta - theta_ref

            # Velocity tracking errors
            e_v = v - v_ref
            e_omega = omega - omega_ref

            # Stage cost
            cost += (self.Q_track * e_cross**2 +
                    self.Q_lag * e_lag**2 +
                    self.Q_heading * e_heading**2 +
                    self.Q_v * e_v**2 +
                    self.Q_omega * e_omega**2)

            # Control effort
            u = self.U[:, k]
            cost += self.R_accel * u[0]**2 + self.R_alpha * u[1]**2

            # Jerk penalty for smoothness
            if k > 0:
                du = self.U[:, k] - self.U[:, k-1]
                cost += self.R_jerk * ca.sumsqr(du)

        # Terminal cost or constraints
        k = self.N
        x_ref = self.path_ref[0, k]
        y_ref = self.path_ref[1, k]
        theta_ref = self.path_ref[2, k]

        if not self.use_terminal_constraints:
            # Original terminal cost formulation
            dx = self.X[0, k] - x_ref
            dy = self.X[1, k] - y_ref
            e_cross = -ca.sin(theta_ref) * dx + ca.cos(theta_ref) * dy
            e_lag = ca.cos(theta_ref) * dx + ca.sin(theta_ref) * dy
            e_heading = self.X[2, k] - theta_ref

            # Strong terminal cost for precision
            cost += self.terminal_weight * (
                self.Q_track * e_cross**2 +
                self.Q_lag * e_lag**2 +
                self.Q_heading * e_heading**2 +
                self.terminal_velocity_weight * self.X[3, k]**2 +
                self.terminal_velocity_weight * self.X[4, k]**2
            )
        else:
            # With terminal constraints, use light terminal cost to center within feasible region
            dx = self.X[0, k] - x_ref
            dy = self.X[1, k] - y_ref

            # Use atan2 for proper angle wrapping
            theta_error = ca.atan2(
                ca.sin(self.X[2, k] - theta_ref),
                ca.cos(self.X[2, k] - theta_ref)
            )

            # Light terminal cost to guide toward exact goal
            cost += 10.0 * (dx**2 + dy**2 + theta_error**2 +
                           self.X[3, k]**2 + self.X[4, k]**2)

        self.opti.minimize(cost)

        # Constraints

        # Initial condition
        self.opti.subject_to(self.X[:, 0] == self.x_init)

        # Dynamics with variable time steps
        for k in range(self.N):
            dt_k = self.dt[k]
            x_k = self.X[:, k]
            u_k = self.U[:, k]

            x, y, theta, v, omega = x_k[0], x_k[1], x_k[2], x_k[3], x_k[4]
            a, alpha = u_k[0], u_k[1]

            # Next state
            theta_next = theta + dt_k * omega
            v_next = v + dt_k * a
            omega_next = omega + dt_k * alpha

            # Position update (exact ICC when possible)
            # Straight line motion
            x_straight = x + dt_k * v * ca.cos(theta)
            y_straight = y + dt_k * v * ca.sin(theta)

            # Circular arc motion
            x_arc = x + v * (ca.sin(theta_next) - ca.sin(theta)) / omega
            y_arc = y + v * (-ca.cos(theta_next) + ca.cos(theta)) / omega

            # Smooth switching
            x_next = ca.if_else(ca.fabs(omega) < self.omega_threshold, x_straight, x_arc)
            y_next = ca.if_else(ca.fabs(omega) < self.omega_threshold, y_straight, y_arc)

            x_next_full = ca.vertcat(x_next, y_next, theta_next, v_next, omega_next)
            self.opti.subject_to(self.X[:, k + 1] == x_next_full)

        # Time step constraints (smaller dt for finer control near goal)
        for k in range(self.N):
            self.opti.subject_to(self.opti.bounded(self.dt_min, self.dt[k], self.dt_max))

        # State and control limits
        self.opti.subject_to(self.opti.bounded(-self.v_max, self.X[3, :], self.v_max))
        self.opti.subject_to(self.opti.bounded(-self.omega_max, self.X[4, :], self.omega_max))
        self.opti.subject_to(self.opti.bounded(-self.a_max, self.U[0, :], self.a_max))
        self.opti.subject_to(self.opti.bounded(-self.alpha_max, self.U[1, :], self.alpha_max))

        # Terminal constraints (only if enabled and goal is reachable)
        # We add a parameter to signal if goal is within horizon
        self.goal_in_horizon = self.opti.parameter(1, 1)

        if self.use_terminal_constraints:
            # Get goal reference from the last point
            goal_x = self.path_ref[0, self.N]
            goal_y = self.path_ref[1, self.N]
            goal_theta = self.path_ref[2, self.N]

            # Only apply constraints if goal is actually in the horizon
            # This is controlled by the goal_in_horizon parameter

            # Position: must be within tolerance circle when goal is reachable
            dx_terminal = self.X[0, self.N] - goal_x
            dy_terminal = self.X[1, self.N] - goal_y

            # Use soft switching: when goal_in_horizon=1, apply constraint
            # when goal_in_horizon=0, relax to large value
            position_tolerance_sq = self.terminal_position_tolerance**2 * self.goal_in_horizon + \
                                   self.relaxed_position_tolerance * (1 - self.goal_in_horizon)

            self.opti.subject_to(
                dx_terminal**2 + dy_terminal**2 <= position_tolerance_sq
            )

            # Heading constraint with soft switching
            theta_terminal = self.X[2, self.N]
            theta_error = ca.atan2(
                ca.sin(theta_terminal - goal_theta),
                ca.cos(theta_terminal - goal_theta)
            )

            heading_tolerance = self.terminal_heading_tolerance * self.goal_in_horizon + \
                              np.pi * (1 - self.goal_in_horizon)  # π radians when not at goal

            self.opti.subject_to(
                ca.fabs(theta_error) <= heading_tolerance
            )

            # Velocity constraints with soft switching
            vel_tolerance = self.terminal_velocity_tolerance * self.goal_in_horizon + \
                          self.v_max * (1 - self.goal_in_horizon)

            angular_vel_tolerance = self.terminal_angular_velocity_tolerance * self.goal_in_horizon + \
                                  self.omega_max * (1 - self.goal_in_horizon)

            self.opti.subject_to(
                ca.fabs(self.X[3, self.N]) <= vel_tolerance
            )
            self.opti.subject_to(
                ca.fabs(self.X[4, self.N]) <= angular_vel_tolerance
            )

        # Solver options
        opts = {
            'ipopt.print_level': 5 if self.verbose else 0,
            'print_time': 0,
            'ipopt.max_iter': 100,
            'ipopt.tol': 1e-4,
            'ipopt.acceptable_tol': 1e-3,
            'ipopt.acceptable_iter': 10,
            'ipopt.warm_start_init_point': 'yes',
            'ipopt.warm_start_bound_frac': 1e-6,
            'ipopt.warm_start_bound_push': 1e-6,
            'ipopt.warm_start_mult_bound_push': 1e-6,
            'ipopt.mu_strategy': 'adaptive',
        }
        self.opti.solver('ipopt', opts)

        print("[AdaptiveHorizonMPC] Optimization setup complete")

    def _calculate_minimum_horizon_distance(self, current_velocity: float) -> float:
        """
        Calculate minimum horizon distance based on robot dynamics.

        This ensures the MPC has sufficient preview to safely stop.

        Args:
            current_velocity: Current forward velocity (m/s)

        Returns:
            Minimum horizon distance in meters
        """
        v_abs = abs(current_velocity)

        # Basic kinematic stopping distance: s = v²/(2a)
        stopping_distance = v_abs**2 / (2 * self.a_max)

        # Add reaction distance: distance traveled during computation/reaction time
        reaction_distance = v_abs * self.reaction_time

        # Total minimum preview with safety factor
        # The safety factor ensures smooth deceleration rather than emergency braking
        min_preview = (stopping_distance + reaction_distance) * self.stopping_distance_safety

        # Convert minimum time horizon to distance for comparison
        # Ensures we always look ahead at least min_preview_time seconds
        min_distance_from_time = v_abs * self.min_preview_time

        # Use the larger of physics-based and time-based minimums
        return max(min_preview, min_distance_from_time, self.min_horizon_distance)

    def _calculate_adaptive_horizon(self, current_velocity: float,
                                   dist_to_goal: float) -> Tuple[float, np.ndarray]:
        """
        Calculate adaptive horizon distance and time steps.

        Args:
            current_velocity: Current forward velocity (m/s)
            dist_to_goal: Distance to goal position (m)

        Returns:
            horizon_distance: Total distance to preview (m)
            dt_array: Array of time steps for each horizon point
        """
        v_abs = abs(current_velocity)

        # Calculate minimum required preview
        min_horizon = self._calculate_minimum_horizon_distance(current_velocity)

        # Nominal horizon distance based on time and velocity
        # At higher speeds, we naturally look further ahead
        nominal_horizon = self.horizon_time_nominal * max(v_abs, self.min_velocity_for_calculation)

        # Choose appropriate horizon:
        # - Use nominal when far from goal
        # - Use min_horizon when it's larger (safety critical)
        # - IMPORTANT: Never shrink below stopping distance to prevent overshoot

        # Don't collapse horizon too much near goal - need room to plan stop
        if dist_to_goal < min_horizon:
            # Very close to goal - maintain minimum stopping preview
            horizon_distance = max(min_horizon, dist_to_goal + 0.05)  # 5cm buffer
        else:
            # Normal operation - use larger of nominal and minimum
            horizon_distance = max(nominal_horizon, min_horizon)
            # But don't look too far past the goal
            if horizon_distance > dist_to_goal + 0.1:
                horizon_distance = dist_to_goal + 0.1  # 10cm past goal max

        # Calculate time steps based on horizon distance and velocity
        # Create slightly non-uniform spacing: denser near robot, sparser far ahead
        if v_abs > 0.01:
            # Time to traverse the horizon at current speed
            horizon_time = horizon_distance / v_abs

            # Create geometrically spaced time steps
            # More resolution near the robot for precise control
            dt_base = np.linspace(self.dt_min, self.dt_max * 0.8, self.N)

            # Scale to match horizon time
            dt_array = dt_base * (horizon_time / dt_base.sum())

            # Ensure time steps stay within reasonable bounds
            dt_array = np.clip(dt_array, self.dt_min, self.dt_max)
        else:
            # When nearly stopped, use uniform time steps
            dt_array = np.full(self.N, 0.05)

        return horizon_distance, dt_array

    def _sample_reference_by_distance(self, trajectory, current_time: float,
                                      dist_to_goal: float,
                                      current_velocity: float) -> Tuple[np.ndarray, np.ndarray]:
        """
        Sample reference trajectory using adaptive horizon.

        Args:
            trajectory: Reference trajectory to sample from
            current_time: Current time along trajectory
            dist_to_goal: Distance to goal position (m)
            current_velocity: Current forward velocity (m/s)

        Returns:
            path_ref: (5, N+1) array of [x, y, theta, v, omega] references
            dt_array: (N,) array of time steps for MPC
        """
        path_ref = np.zeros((5, self.N + 1))

        # Calculate adaptive horizon based on dynamics
        horizon_dist, dt_array = self._calculate_adaptive_horizon(
            current_velocity, dist_to_goal
        )

        # Start from current time
        t_current = current_time

        # Calculate cumulative distances for each horizon point
        # This ensures proper spatial distribution of reference points
        if abs(current_velocity) > 0.01:
            # When moving, distribute points based on expected travel distance
            cumulative_time = np.insert(np.cumsum(dt_array), 0, 0)  # [0, dt[0], dt[0]+dt[1], ...]
            distances = current_velocity * cumulative_time
        else:
            # When stopped, use uniform spatial distribution
            distances = np.linspace(0, horizon_dist, self.N + 1)

        # Sample reference points
        for k in range(self.N + 1):
            # Calculate time offset based on expected distance
            if k > 0 and abs(current_velocity) > 0.01:
                # Time to travel to this horizon point at reference velocity
                time_offset = distances[k] / abs(current_velocity)
            else:
                time_offset = 0

            # Get reference time (clamped to trajectory duration)
            ref_time = min(current_time + time_offset, trajectory.total_time)

            # Get state at reference time
            if ref_time >= trajectory.total_time:
                # At or past goal - use final state with zero velocity
                ref_state = trajectory.get_state(trajectory.total_time)
                v_ref_k = 0.0
                omega_ref_k = 0.0

                # Taper reference velocity near goal for smooth stopping
                if dist_to_goal < self.velocity_taper_distance:
                    taper = max(0, dist_to_goal / self.velocity_taper_distance)
                    v_ref_k *= taper
            else:
                ref_state = trajectory.get_state(ref_time)
                v_ref_k, omega_ref_k = trajectory.get_velocity_commands(ref_time)

            # Store reference point
            path_ref[0, k] = ref_state.x
            path_ref[1, k] = ref_state.y
            path_ref[2, k] = ref_state.theta
            path_ref[3, k] = v_ref_k
            path_ref[4, k] = omega_ref_k

        # Unwrap angles for smooth interpolation
        path_ref[2, :] = np.unwrap(path_ref[2, :])

        if self.verbose:
            min_required = self._calculate_minimum_horizon_distance(current_velocity)
            print(f"[AdaptiveHorizon] v={current_velocity:.3f}m/s, "
                  f"horizon={horizon_dist*1000:.0f}mm, min_required={min_required*1000:.0f}mm")

        return path_ref, dt_array

    def calculate_commands(self, estimated_state: RobotState,
                          trajectory, current_time: float) -> Tuple[float, float]:
        """
        Calculate velocity commands using adaptive horizon MPC.

        Args:
            estimated_state: Current estimated robot state
            trajectory: Reference trajectory to follow
            current_time: Current time along trajectory

        Returns:
            v_cmd: Linear velocity command (m/s)
            omega_cmd: Angular velocity command (rad/s)
        """
        # Calculate distance to goal
        goal_state = trajectory.get_state(trajectory.total_time)
        dist_to_goal = np.sqrt((estimated_state.x - goal_state.x)**2 +
                                 (estimated_state.y - goal_state.y)**2)

        # Get current velocity estimate
        # Use previous MPC solution if available, otherwise assume stopped
        if self.prev_X is not None:
            v_current = self.prev_X[3, 1]  # Velocity from previous solution
            omega_current = self.prev_X[4, 1]
        else:
            v_current = 0.0
            omega_current = 0.0

        # Sample reference trajectory with adaptive horizon
        path_ref, dt_adaptive = self._sample_reference_by_distance(
            trajectory, current_time, dist_to_goal, v_current
        )

        # Get the actual horizon distance used
        horizon_dist, _ = self._calculate_adaptive_horizon(v_current, dist_to_goal)

        # Prepare initial state
        theta_current = estimated_state.theta
        # Align angle with reference to avoid discontinuities (use atan2 for robustness)
        theta_error = np.arctan2(
            np.sin(path_ref[2, 0] - theta_current),
            np.cos(path_ref[2, 0] - theta_current)
        )
        theta_current_aligned = path_ref[2, 0] - theta_error  # Aligned with reference frame

        x_init = np.array([
            estimated_state.x,
            estimated_state.y,
            theta_current_aligned,
            v_current,
            omega_current
        ])

        # Set optimization parameters
        self.opti.set_value(self.x_init, x_init)
        self.opti.set_value(self.path_ref, path_ref)

        # Determine if goal is within the current horizon
        # Check if the last reference point is actually the goal (trajectory has ended)
        # AND we're close enough that the goal is reachable
        trajectory_ended = (current_time + self.horizon_time_nominal >= trajectory.total_time)
        close_to_goal = dist_to_goal < (horizon_dist + 0.1)  # Within horizon + small margin

        goal_in_horizon_value = 1.0 if (trajectory_ended and close_to_goal) else 0.0
        self.opti.set_value(self.goal_in_horizon, goal_in_horizon_value)

        if self.verbose and goal_in_horizon_value > 0:
            print(f"[Terminal Constraints] ACTIVE - dist_to_goal={dist_to_goal*1000:.1f}mm")

        # Store inputs for debugging
        self._debug_last_solution = {
            'x_init': x_init.copy(),
            'path_ref': path_ref.copy(),
            'dt_adaptive': dt_adaptive.copy(),
            'horizon_distance': horizon_dist,
            'min_horizon': self._calculate_minimum_horizon_distance(v_current),
            'v_current': v_current,
            'omega_current': omega_current,
        }

        # Warm start strategy
        if self.prev_X is not None:
            # Shift previous solution forward by one time step
            X_init = np.hstack([self.prev_X[:, 1:], self.prev_X[:, -1:]])
            U_init = np.hstack([self.prev_U[:, 1:], np.zeros((2, 1))])

            # Use adaptive time steps
            self.opti.set_initial(self.X, X_init)
            self.opti.set_initial(self.U, U_init)
            self.opti.set_initial(self.dt, dt_adaptive)
        else:
            # Cold start: use reference trajectory as initial guess
            X_init = path_ref
            self.opti.set_initial(self.X, X_init)
            self.opti.set_initial(self.dt, dt_adaptive)

        # Solve
        try:
            sol = self.opti.solve()

            X_sol = sol.value(self.X)
            U_sol = sol.value(self.U)
            dt_sol = sol.value(self.dt)

            # Store for warm start
            self.prev_X = X_sol
            self.prev_U = U_sol
            self.prev_dt = dt_sol

            # Extend debug info with solution
            if self._debug_last_solution is not None:
                self._debug_last_solution.update({
                    'X': X_sol,
                    'U': U_sol,
                    'dt': dt_sol,
                })

            # Return commanded velocities (from next state)
            v_cmd = X_sol[3, 1]
            omega_cmd = X_sol[4, 1]

            if self.verbose:
                goal_state = trajectory.get_state(trajectory.total_time)
                dist_to_goal = np.sqrt((estimated_state.x - goal_state.x)**2 +
                                     (estimated_state.y - goal_state.y)**2)
                print(f"[MPC] v={v_cmd:.3f}, ω={omega_cmd:.3f}, dist_to_goal={dist_to_goal*1000:.1f}mm")

            return v_cmd, omega_cmd

        except RuntimeError as e:
            # Always log solver failures (not just when verbose)
            import sys
            print(f"[MPC WARNING] Solver failed: {e}", file=sys.stderr)

            # Try to use warm-start solution as fallback
            if self.prev_X is not None and self.prev_U is not None:
                # Use the velocities from the warm-start trajectory
                v_fallback = self.prev_X[3, 1]  # Next velocity from previous solution
                omega_fallback = self.prev_X[4, 1]  # Next angular velocity
                print(f"[MPC] Using warm-start fallback: v={v_fallback:.3f}, ω={omega_fallback:.3f}")

                # Still store partial debug info
                if self._debug_last_solution is not None:
                    self._debug_last_solution['solver_failed'] = True

                return v_fallback, omega_fallback
            else:
                # No warm-start available - use gentle deceleration
                print(f"[MPC] No warm-start available, applying gentle deceleration")

                # Clear debug info
                self._debug_last_solution = None

                # Gentle forward motion to avoid sudden stop
                return 0.05, 0.0  # 5cm/s forward, no rotation

    def reset(self):
        """Reset warm start"""
        self.prev_X = None
        self.prev_U = None
        self.prev_dt = None
        self._debug_last_solution = None

    def get_debug_data(self):
        """
        Return debug data from the last successful optimization solve.

        Returns:
            dict with keys:
                - 'x_init': initial state vector (5,)
                - 'path_ref': reference path array (3, N+1)
                - 'X': optimal state trajectory (5, N+1)
                - 'U': optimal control sequence (2, N)
                - 'dt': optimal time steps (N,)
            or None if no successful solve has occurred yet.
        """
        return self._debug_last_solution