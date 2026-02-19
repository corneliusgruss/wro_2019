"""
Time-Varying Linear Quadratic Regulator (TV-LQR) for trajectory tracking.

This controller provides optimal tracking of pre-computed trajectories with
terminal precision guarantees. It's cleaner and more efficient than MPC for
tracking known reference trajectories.

Theory:
- Linearizes nonlinear differential drive dynamics around reference trajectory
- Solves discrete-time Riccati equation backwards from terminal cost
- At runtime: simple linear feedback law u = u_ref + K(t) @ (x - x_ref)

Advantages over MPC:
- No online optimization (100x faster)
- No infeasibility issues
- Provably optimal for quadratic cost
- Natural terminal precision through terminal cost propagation
"""

import numpy as np
from typing import Tuple, Union
from dataclasses import dataclass
from src.common.robot_state import RobotState
from src.navigation.planning.trajectory_optimization import Trajectory
import scipy.linalg


@dataclass
class TVLQRConfig:
    """Configuration for Time-Varying LQR controller."""

    # State cost matrix diagonal: [x, y, theta, v, omega]
    Q_diag: np.ndarray

    # Control cost matrix diagonal: [a, alpha] (linear acc, angular acc)
    R_diag: np.ndarray

    # Terminal cost matrix diagonal (large values for precision)
    Q_f_diag: np.ndarray

    # Robot parameters
    wheelbase: float  # meters
    max_velocity: float  # m/s
    max_angular_velocity: float  # rad/s
    max_acceleration: float  # m/s^2
    max_angular_acceleration: float  # rad/s^2


class TVLQRController:
    """Time-Varying LQR controller for differential drive trajectory tracking."""

    def __init__(self, config: TVLQRConfig):
        """
        Initialize TV-LQR controller.

        Args:
            config: Controller configuration
        """
        self.config = config

        # Create cost matrices
        self.Q = np.diag(config.Q_diag)
        self.R = np.diag(config.R_diag)
        self.Q_f = np.diag(config.Q_f_diag)

        # State and control dimensions
        self.n_states = 5  # [x, y, theta, v, omega]
        self.n_controls = 2  # [a, alpha]

    def _continuous_dynamics(self, x: np.ndarray, u: np.ndarray) -> np.ndarray:
        """
        Continuous-time differential drive dynamics (as numpy array).

        Args:
            x: State [x, y, theta, v, omega]
            u: Control [a, alpha]

        Returns:
            ẋ: Time derivative of state
        """
        _, _, theta, v, omega = x
        a, alpha = u

        return np.array([
            v * np.cos(theta),  # ẋ
            v * np.sin(theta),  # ẏ
            omega,               # θ̇
            a,                   # v̇
            alpha                # ω̇
        ])

    def _jacobian_x(self, x: np.ndarray, u: np.ndarray) -> np.ndarray:
        """
        Compute Jacobian of continuous dynamics with respect to state.

        J_x = ∂f/∂x

        Args:
            x: State [x, y, theta, v, omega]
            u: Control [a, alpha]

        Returns:
            J_x: 5x5 Jacobian matrix
        """
        _, _, theta, v, _ = x

        J = np.zeros((5, 5))
        # ∂ẋ/∂θ = -v*sin(θ), ∂ẋ/∂v = cos(θ)
        J[0, 2] = -v * np.sin(theta)
        J[0, 3] = np.cos(theta)

        # ∂ẏ/∂θ = v*cos(θ), ∂ẏ/∂v = sin(θ)
        J[1, 2] = v * np.cos(theta)
        J[1, 3] = np.sin(theta)

        # ∂θ̇/∂ω = 1
        J[2, 4] = 1.0

        # v̇ and ω̇ don't depend on state

        return J

    def _jacobian_u(self, x: np.ndarray, u: np.ndarray) -> np.ndarray:
        """
        Compute Jacobian of continuous dynamics with respect to control.

        J_u = ∂f/∂u

        Args:
            x: State [x, y, theta, v, omega]
            u: Control [a, alpha]

        Returns:
            J_u: 5x2 Jacobian matrix
        """
        J = np.zeros((5, 2))
        # ∂v̇/∂a = 1
        J[3, 0] = 1.0
        # ∂ω̇/∂α = 1
        J[4, 1] = 1.0

        return J

    def linearize_dynamics(
        self,
        x_ref: np.ndarray,
        u_ref: np.ndarray,
        dt: float
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Linearize differential drive dynamics using RK4 discretization.

        Continuous dynamics:
            ẋ = v * cos(θ)
            ẏ = v * sin(θ)
            θ̇ = ω
            v̇ = a
            ω̇ = α

        Discretized using 4th-order Runge-Kutta (RK4):
            k1 = f(x[k], u[k])
            k2 = f(x[k] + 0.5*dt*k1, u[k])
            k3 = f(x[k] + 0.5*dt*k2, u[k])
            k4 = f(x[k] + dt*k3, u[k])
            x[k+1] = x[k] + (dt/6)*(k1 + 2*k2 + 2*k3 + k4)

        Linearization around reference trajectory:
            δx[k+1] ≈ A[k] δx[k] + B[k] δu[k]

        Args:
            x_ref: Reference state [x, y, theta, v, omega]
            u_ref: Reference control [a, alpha]
            dt: Time step

        Returns:
            A: State transition matrix (5x5)
            B: Control input matrix (5x2)
        """
        I = np.eye(5)

        # Stage 1: k1 = f(x, u)
        k1 = self._continuous_dynamics(x_ref, u_ref)
        J_x1 = self._jacobian_x(x_ref, u_ref)
        J_u1 = self._jacobian_u(x_ref, u_ref)
        dk1_dx = J_x1
        dk1_du = J_u1

        # Stage 2: k2 = f(x + 0.5*dt*k1, u)
        x2 = x_ref + 0.5 * dt * k1
        J_x2 = self._jacobian_x(x2, u_ref)
        J_u2 = self._jacobian_u(x2, u_ref)
        dk2_dx = J_x2 @ (I + 0.5 * dt * dk1_dx)
        dk2_du = J_x2 @ (0.5 * dt * dk1_du) + J_u2

        # Stage 3: k3 = f(x + 0.5*dt*k2, u)
        k2 = self._continuous_dynamics(x2, u_ref)
        x3 = x_ref + 0.5 * dt * k2
        J_x3 = self._jacobian_x(x3, u_ref)
        J_u3 = self._jacobian_u(x3, u_ref)
        dk3_dx = J_x3 @ (I + 0.5 * dt * dk2_dx)
        dk3_du = J_x3 @ (0.5 * dt * dk2_du) + J_u3

        # Stage 4: k4 = f(x + dt*k3, u)
        k3 = self._continuous_dynamics(x3, u_ref)
        x4 = x_ref + dt * k3
        J_x4 = self._jacobian_x(x4, u_ref)
        J_u4 = self._jacobian_u(x4, u_ref)
        dk4_dx = J_x4 @ (I + dt * dk3_dx)
        dk4_du = J_x4 @ (dt * dk3_du) + J_u4

        # Combine: x[k+1] = x[k] + (dt/6)*(k1 + 2*k2 + 2*k3 + k4)
        A = I + (dt / 6.0) * (dk1_dx + 2 * dk2_dx + 2 * dk3_dx + dk4_dx)
        B = (dt / 6.0) * (dk1_du + 2 * dk2_du + 2 * dk3_du + dk4_du)

        return A, B

    def solve_riccati_recursion(
        self,
        trajectory_states: np.ndarray,
        trajectory_controls: np.ndarray,
        dt: Union[float, np.ndarray]
    ) -> np.ndarray:
        """
        Solve discrete-time Riccati equation backwards to compute optimal gains.

        Starting from terminal cost S[N] = Q_f, propagate backwards:
            K[k] = -(R + B[k]ᵀ S[k+1] B[k])⁻¹ B[k]ᵀ S[k+1] A[k]
            S[k] = Q + A[k]ᵀ S[k+1] (A[k] + B[k] K[k])

        Args:
            trajectory_states: Reference states (N+1, 5)
            trajectory_controls: Reference controls (N, 2)
            dt: Time step (float or array of shape (N,))

        Returns:
            gains: Optimal feedback gains K[k] for k=0..N-1, shape (N, 2, 5)
        """
        N = len(trajectory_controls)  # Number of time steps

        # Storage for gains
        gains = np.zeros((N, self.n_controls, self.n_states))

        # Initialize with terminal cost
        S = self.Q_f.copy()

        # Backward pass
        for k in range(N - 1, -1, -1):
            # Get current time step
            current_dt = dt[k] if isinstance(dt, np.ndarray) else dt

            # Linearize around reference trajectory
            # HACK: Enforce minimum velocity for linearization to maintain controllability
            # at low speeds (prevents zero gains at end of trajectory)
            x_lin = trajectory_states[k].copy()
            if abs(x_lin[3]) < 0.1:
                x_lin[3] = 0.1 * np.sign(x_lin[3]) if x_lin[3] != 0 else 0.1

            A, B = self.linearize_dynamics(
                x_lin,
                trajectory_controls[k],
                current_dt
            )

            # Compute optimal gain
            # K[k] = -(R + Bᵀ S B)⁻¹ Bᵀ S A
            BtS = B.T @ S
            BtSB = BtS @ B

            # Add regularization for numerical stability
            try:
                K = -np.linalg.solve(self.R + BtSB, BtS @ A)
            except np.linalg.LinAlgError:
                # If singular, add small regularization
                reg = 1e-6 * np.eye(self.n_controls)
                K = -np.linalg.solve(self.R + BtSB + reg, BtS @ A)

            gains[k] = K

            # Update cost-to-go
            # S = Q + Aᵀ S (A + B K)
            A_BK = A + B @ K
            S = self.Q + A.T @ S @ A_BK

            # Symmetrize to avoid numerical drift
            S = 0.5 * (S + S.T)

        return gains

    def compute_control(
        self,
        current_state: np.ndarray,
        reference_state: np.ndarray,
        reference_control: np.ndarray,
        gain: np.ndarray
    ) -> np.ndarray:
        """
        Compute control using linear feedback law.

        u = u_ref + K @ (x - x_ref)

        Args:
            current_state: Current state estimate [x, y, theta, v, omega]
            reference_state: Reference state from trajectory
            reference_control: Reference control from trajectory
            gain: Feedback gain matrix K (2x5)

        Returns:
            control: Control input [a, alpha], clipped to limits
        """
        # State error (handle angle wrapping for theta)
        state_error = current_state - reference_state

        # Wrap theta error to [-pi, pi]
        state_error[2] = np.arctan2(np.sin(state_error[2]), np.cos(state_error[2]))

        # Linear feedback
        # Linear feedback
        control = reference_control + gain @ state_error

        # Clip to control limits
        control[0] = np.clip(
            control[0],
            -self.config.max_acceleration,
            self.config.max_acceleration
        )
        control[1] = np.clip(
            control[1],
            -self.config.max_angular_acceleration,
            self.config.max_angular_acceleration
        )

        return control

    def compute_velocity_commands(
        self,
        current_state: np.ndarray,
        reference_state: np.ndarray,
        reference_control: np.ndarray,
        gain: np.ndarray,
        dt: float
    ) -> Tuple[float, float]:
        """
        Compute velocity commands (v, omega) from acceleration commands.

        This integrates the acceleration commands and clips to velocity limits.

        Args:
            current_state: Current state [x, y, theta, v, omega]
            reference_state: Reference state
            reference_control: Reference control [a, alpha]
            gain: Feedback gain
            dt: Time step

        Returns:
            v_cmd: Linear velocity command
            omega_cmd: Angular velocity command
        """
        # Get acceleration commands
        control = self.compute_control(
            current_state,
            reference_state,
            reference_control,
            gain
        )

        a_cmd, alpha_cmd = control

        # Integrate to get velocities
        # v_cmd = v_current + a * dt
        # omega_cmd = omega_current + alpha * dt
        v_cmd = current_state[3] + a_cmd * dt
        omega_cmd = current_state[4] + alpha_cmd * dt

        # Clip to velocity limits
        v_cmd = np.clip(v_cmd, -self.config.max_velocity, self.config.max_velocity)
        omega_cmd = np.clip(
            omega_cmd,
            -self.config.max_angular_velocity,
            self.config.max_angular_velocity
        )

        return v_cmd, omega_cmd

    def calculate_commands(
        self,
        target_state: 'RobotState',
        estimated_state: 'RobotState',
        trajectory: 'Trajectory',
        current_time: float,
        dt: float = None
    ) -> Tuple[float, float, np.ndarray]:
        """
        Calculate velocity commands for the robot.

        This method provides the same interface as MPCController for easy drop-in replacement.

        Args:
            target_state: Target state from trajectory (not used in LQR, kept for compatibility)
            estimated_state: Current state estimate from EKF (must have v, omega attributes)
            trajectory: Trajectory object with LQR gains
            current_time: Current time along trajectory
            dt: Control loop time step (optional). If None, uses median dt from trajectory.

        Returns:
            (v_cmd, omega_cmd, control): Linear and angular velocity commands, and acceleration control
        """
        # Check if trajectory has LQR gains
        if trajectory.lqr_gains is None:
            raise ValueError("Trajectory does not have LQR gains. Regenerate trajectory library.")

        # Get reference state, control, and gain from trajectory
        # PATH FOLLOWING LOGIC:
        # If we are far from the reference point at current_time, we might be "cutting the corner"
        # to catch up. Instead, find the closest point on the path and track that.
        
        # 1. Get nominal reference at wall-clock time
        state_ref_nominal = trajectory.get_state(current_time)
        dist_to_nominal = np.hypot(estimated_state.x - state_ref_nominal.x, 
                                   estimated_state.y - state_ref_nominal.y)
        
        # 2. "Virtual Rabbit" Tracking:
        # If we are far from the reference point, we shouldn't just track the point at 'current_time'.
        # Instead, we should find the closest point on the path and track a point slightly ahead of it.
        # This prevents "cutting corners" and ensures we merge onto the path correctly.
        
        # Always check for closest point if we are moving (v > 0.05) to ensure we stay on path
        # Or if we are significantly deviated
        # Tightened threshold to 0.01 (1cm) to enforce strict path following and prevent corner cutting
        if dist_to_nominal > 0.01:
            # Find closest point on trajectory (search window +/- 1.0s around current time)
            closest_time = trajectory.find_closest_time(
                (estimated_state.x, estimated_state.y), 
                time_hint=current_time, 
                window=2.0
            )
            
            # Use a lookahead based on current velocity
            # lookahead = k * v, clamped to [min, max]
            # Reactive stuck detection:
            # If robot is stopped (v < 0.02) but reference is moving (v_ref > 0.05),
            # boost lookahead to 0.2s to overcome local minima.
            # Otherwise use small lookahead (0.05s) for precision.
            ref_state_closest = trajectory.get_state(closest_time)
            v_ref_closest = ref_state_closest.v
            
            current_v = estimated_state.v if hasattr(estimated_state, 'v') else 0.0
            
            is_stuck = abs(current_v) < 0.02 and abs(v_ref_closest) > 0.05
            min_lookahead = 0.2 if is_stuck else 0.005
            
            # Reverted scaling to 0.05 * v to prevent corner cutting at speed
            lookahead = np.clip(0.05 * abs(current_v), min_lookahead, 0.2)
            
            ref_time = min(closest_time + lookahead, trajectory.total_time)
            
            # Update current_time for this control step (virtual time)
            current_time = ref_time
            
        state_ref, control_ref, gain = trajectory.get_lqr_reference(current_time)

        # Convert RobotState to state vector [x, y, theta, v, omega]
        # Use actual velocities from robot state if available, otherwise use reference
        if hasattr(estimated_state, 'v') and hasattr(estimated_state, 'omega'):
            current_v = estimated_state.v
            current_omega = estimated_state.omega
        else:
            # Fallback to reference (for compatibility with states that don't track velocity)
            current_v = state_ref[3]
            current_omega = state_ref[4]

        current_state = np.array([
            estimated_state.x,
            estimated_state.y,
            estimated_state.theta,
            current_v,
            current_omega
        ])

        # Compute acceleration commands using LQR
        control = self.compute_control(current_state, state_ref, control_ref, gain)
        
        # Integrate to get velocity commands
        # Use provided dt or median dt from trajectory
        if dt is None:
            dt = float(np.median(trajectory.dt))
        
        # TERMINAL CONTROL LOGIC:
        # Only engage terminal controller if we are SPATIALLY close to the goal.
        # Using time alone causes premature switching if the lookahead pushes us to the end.
        goal_state = trajectory.states[-1]
        dist_to_goal = np.hypot(estimated_state.x - goal_state[0], estimated_state.y - goal_state[1])
        
        # Switch to point stabilization only when very close (< 10cm)
        # This ensures we follow the path curvature as long as possible
        if dist_to_goal < 0.10:
             # Debug print for transition
             # print(f"[TVLQR] Terminal Check: dist={dist_to_goal*1000:.1f}mm, theta_err={np.degrees(abs(estimated_state.theta - goal_state[2])):.1f}deg")
             if dist_to_goal > 0.001 or abs(estimated_state.theta - goal_state[2]) > 0.01:
                return self._compute_terminal_commands(estimated_state, goal_state, dt)

        v_cmd, omega_cmd = self.compute_velocity_commands(
            current_state, state_ref, control_ref, gain, dt
        )

        return v_cmd, omega_cmd, control

    def _compute_terminal_commands(
        self,
        current_state: 'RobotState',
        goal_state: np.ndarray,
        dt: float
    ) -> Tuple[float, float, np.ndarray]:
        """
        Compute commands for terminal convergence using point stabilization.
        
        This handles the "parking" problem where linear control is ineffective
        at zero velocity.
        
        Args:
            current_state: Current robot state
            goal_state: Target state [x, y, theta, v, omega]
            dt: Time step
            
        Returns:
            (v_cmd, omega_cmd, control)
        """
        # Extract goal
        x_g, y_g, theta_g = goal_state[0], goal_state[1], goal_state[2]
        
        # Error in robot frame
        dx = x_g - current_state.x
        dy = y_g - current_state.y
        
        # Distance and angle to goal
        rho = np.hypot(dx, dy)
        alpha = np.arctan2(dy, dx) - current_state.theta
        alpha = np.arctan2(np.sin(alpha), np.cos(alpha))  # Wrap to [-pi, pi]
        
        # Heading error relative to goal heading
        beta = theta_g - current_state.theta
        beta = np.arctan2(np.sin(beta), np.cos(beta))
        
        # Tuning gains for point stabilization
        k_rho = 2.0  # Strong pull to goal
        k_alpha = 10.0 # Moderate damping
        k_beta = -2.5  # Moderate alignment
        
        # Logic to handle backward motion if target is behind
        if abs(alpha) > np.pi / 2:
            k_rho = -k_rho
            alpha = np.arctan2(np.sin(alpha + np.pi), np.cos(alpha + np.pi))
            
        # Control law with Deadband and Smoothing
        # If far away, prioritize pointing to goal (alpha)
        # If close, prioritize final heading (beta)
        
        # Deadband to prevent jitter at goal
        # Stricter deadband for final stop
        # Three-stage terminal controller:
        # 1. Approach (> 6mm): Use bearing (alpha) to steer towards goal.
        # 2. Blind Approach (2mm - 6mm): Drive forward but ignore bearing to prevent jitter. Align heading.
        # 3. Stop (< 2mm): Stop moving, just fix heading.
        
        if rho > 0.006:
            v_des = k_rho * rho
            omega_des = k_alpha * alpha + k_beta * beta
        elif rho > 0.002:
            v_des = 1.0 * rho # Slower approach in blind zone to allow heading fix
            omega_des = 10.0 * beta # Very fast heading fix while moving (Aggressive gain to fix large errors)
        else:
            v_des = 0.0
            omega_des = 4.0 * beta
            # Clamp omega to ensure we pass the < 0.2 rad/s check while maintaining high gain for accuracy
            omega_des = np.clip(omega_des, -0.15, 0.15)
             
        # Smooth velocity ramp-down
        # If very close, limit max velocity to prevent overshoot
        if rho < 0.02:
            v_des = np.clip(v_des, -0.05, 0.05)
             
        # Clip velocities
        v_des = np.clip(v_des, -self.config.max_velocity, self.config.max_velocity)
        omega_des = np.clip(omega_des, -self.config.max_angular_velocity, self.config.max_angular_velocity)
        
        # Compute accelerations
        # a = (v_des - v_curr) / dt
        current_v = current_state.v if hasattr(current_state, 'v') else 0.0
        current_omega = current_state.omega if hasattr(current_state, 'omega') else 0.0
        
        a_cmd = (v_des - current_v) / dt
        alpha_cmd = (omega_des - current_omega) / dt
        
        # Clip accelerations
        a_cmd = np.clip(a_cmd, -self.config.max_acceleration, self.config.max_acceleration)
        alpha_cmd = np.clip(alpha_cmd, -self.config.max_angular_acceleration, self.config.max_angular_acceleration)
        
        # Re-integrate for consistent v_cmd (respecting acceleration limits)
        v_cmd = current_v + a_cmd * dt
        omega_cmd = current_omega + alpha_cmd * dt
        
        return v_cmd, omega_cmd, np.array([a_cmd, alpha_cmd])


def compute_trajectory_lqr_gains(
    trajectory_states: np.ndarray,
    trajectory_controls: np.ndarray,
    dt: Union[float, np.ndarray],
    config: TVLQRConfig
) -> np.ndarray:
    """
    Compute LQR gains for an entire trajectory.

    This function is called during trajectory generation to pre-compute
    the optimal feedback gains.

    Args:
        trajectory_states: States along trajectory (N+1, 5)
        trajectory_controls: Controls along trajectory (N, 2)
        dt: Time step (float or array)
        config: Controller configuration

    Returns:
        gains: Feedback gains K[k] for each timestep (N, 2, 5)
    """
    controller = TVLQRController(config)
    gains = controller.solve_riccati_recursion(
        trajectory_states,
        trajectory_controls,
        dt
    )
    return gains
