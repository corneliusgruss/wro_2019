"""
Time-Optimal Trajectory Optimization for Differential Drive Robot
Uses direct collocation via CasADi to find minimum-time trajectories
"""

import numpy as np
from typing import List, Tuple, Optional, Set
from dataclasses import dataclass, field

try:
    import casadi as ca
    CASADI_AVAILABLE = True
except ImportError:
    CASADI_AVAILABLE = False
    print("[WARNING] CasADi not installed. Run: pip install casadi")

from src.common.robot_state import RobotState
from src.game import obstacles as obs


@dataclass
class Trajectory:
    """
    Time-optimal trajectory for differential drive robot
    Supports arc-length parameterization for distance-based MPC lookahead

    Attributes:
        states: Array of shape (N+1, 5) with columns [x, y, theta, v, omega]
        controls: Array of shape (N, 2) with columns [u_v, u_omega] (accelerations)
        dt: Time step(s) - either float (uniform) or array of length N
        total_time: Total trajectory duration in seconds
        time_points: Cumulative time points for each state, shape (N+1,)
        arc_lengths: Cumulative arc-length at each state, shape (N+1,)
        total_arclength: Total path length in meters
        lqr_gains: Optional LQR feedback gains, shape (N, 2, 5) or None
    """
    states: np.ndarray  # (N+1, 5)
    controls: np.ndarray  # (N, 2)
    dt: np.ndarray  # Can be a single float or an array of shape (N,)
    total_time: float
    lqr_gains: Optional[np.ndarray] = None  # (N, 2, 5) - optional LQR gains
    time_points: np.ndarray = field(init=False)
    arc_lengths: np.ndarray = field(init=False)
    total_arclength: float = field(init=False)

    def __post_init__(self):
        """Compute cumulative time points and arc-lengths for dual parameterization."""
        # Ensure dt is a 1D numpy array with length = number of control intervals
        if isinstance(self.dt, (float, int)):
            self.dt = np.full(len(self.controls), float(self.dt), dtype=float)
        else:
            # Convert to numpy array and flatten any (N,1) style shapes coming from CasADi
            self.dt = np.asarray(self.dt, dtype=float).reshape(-1)

        # Safety check – keep dt length consistent with controls
        if len(self.dt) != len(self.controls):
            raise ValueError(
                f"Trajectory.dt length ({len(self.dt)}) does not match number of control intervals "
                f"({len(self.controls)})."
            )

        # Create time points array [0, dt_0, dt_0+dt_1, ..., total_time]
        self.time_points = np.concatenate(([0.0], np.cumsum(self.dt)))
        # Ensure total time consistency
        self.time_points[-1] = self.total_time

        # Compute arc-lengths (cumulative Euclidean distance along path)
        # s[i] = ∫√(dx² + dy²) from start to state i
        dx = np.diff(self.states[:, 0])  # Δx between consecutive states
        dy = np.diff(self.states[:, 1])  # Δy between consecutive states
        ds = np.sqrt(dx**2 + dy**2)      # Arc-length increments
        self.arc_lengths = np.concatenate(([0.0], np.cumsum(ds)))
        self.total_arclength = float(self.arc_lengths[-1])


    def get_state(self, t: float) -> RobotState:
        """
        Get robot state at time t via linear interpolation

        Args:
            t: Time in seconds (0 <= t <= total_time)

        Returns:
            RobotState at time t
        """
        t = np.clip(t, 0, self.total_time)

        # Find which segment we're in using the pre-computed time points
        idx = np.searchsorted(self.time_points, t, side='right') - 1
        idx = max(0, min(idx, len(self.states) - 2))

        # Interpolation factor
        segment_dt = float(self.dt[idx])
        if segment_dt < 1e-9:
             # Avoid division by zero if dt is tiny
            alpha = 0.0
        else:
            alpha = (t - self.time_points[idx]) / segment_dt
        alpha = np.clip(alpha, 0, 1)

        # Interpolate state
        state = (1 - alpha) * self.states[idx] + alpha * self.states[idx + 1]

        state_obj = RobotState(state[0], state[1], state[2])
        state_obj.v = state[3]
        state_obj.omega = state[4]
        return state_obj

    def get_velocity_commands(self, t: float) -> Tuple[float, float]:
        """
        Get velocity commands (v, omega) at time t

        Args:
            t: Time in seconds

        Returns:
            (linear_velocity, angular_velocity)
        """
        t = np.clip(t, 0, self.total_time)

        # Find which segment we're in
        idx = np.searchsorted(self.time_points, t, side='right') - 1
        idx = max(0, min(idx, len(self.states) - 2))

        # Interpolation factor
        segment_dt = float(self.dt[idx])
        if segment_dt < 1e-9:
            alpha = 0.0
        else:
            alpha = (t - self.time_points[idx]) / segment_dt
        alpha = np.clip(alpha, 0, 1)


        # Get velocities from state
        v = (1 - alpha) * self.states[idx, 3] + alpha * self.states[idx + 1, 3]
        omega = (1 - alpha) * self.states[idx, 4] + alpha * self.states[idx + 1, 4]

        return v, omega

    def to_robot_states(self) -> List[RobotState]:
        """Convert trajectory to list of RobotState objects"""
        return [RobotState(s[0], s[1], s[2]) for s in self.states]

    def get_state_at_arclength(self, s: float) -> RobotState:
        """
        Get robot state at arc-length s via linear interpolation

        Arc-length parameterization enables distance-based MPC lookahead.
        The horizon naturally "collapses" when approaching goals.

        Args:
            s: Arc-length in meters (0 <= s <= total_arclength)

        Returns:
            RobotState at arc-length s
        """
        s = np.clip(s, 0, self.total_arclength)

        # Find which segment we're in using arc-lengths
        idx = np.searchsorted(self.arc_lengths, s, side='right') - 1
        idx = max(0, min(idx, len(self.states) - 2))

        # Interpolation factor based on arc-length
        segment_ds = self.arc_lengths[idx + 1] - self.arc_lengths[idx]
        if segment_ds < 1e-9:
            # Avoid division by zero if segment has no spatial extent
            alpha = 0.0
        else:
            alpha = (s - self.arc_lengths[idx]) / segment_ds
        alpha = np.clip(alpha, 0, 1)

        # Interpolate state
        state = (1 - alpha) * self.states[idx] + alpha * self.states[idx + 1]

        return RobotState(state[0], state[1], state[2])

    def get_velocity_at_arclength(self, s: float) -> Tuple[float, float]:
        """
        Get velocity commands (v, omega) at arc-length s

        Args:
            s: Arc-length in meters (0 <= s <= total_arclength)

        Returns:
            (linear_velocity, angular_velocity)
        """
        s = np.clip(s, 0, self.total_arclength)

        # Find which segment we're in
        idx = np.searchsorted(self.arc_lengths, s, side='right') - 1
        idx = max(0, min(idx, len(self.states) - 2))

        # Interpolation factor
        segment_ds = self.arc_lengths[idx + 1] - self.arc_lengths[idx]
        if segment_ds < 1e-9:
            alpha = 0.0
        else:
            alpha = (s - self.arc_lengths[idx]) / segment_ds
        alpha = np.clip(alpha, 0, 1)

        # Get velocities from state
        v = (1 - alpha) * self.states[idx, 3] + alpha * self.states[idx + 1, 3]
        omega = (1 - alpha) * self.states[idx, 4] + alpha * self.states[idx + 1, 4]

        return v, omega

    def get_arclength_at_time(self, t: float) -> float:
        """
        Convert time to arc-length (for debugging/conversion)

        Args:
            t: Time in seconds (0 <= t <= total_time)

        Returns:
            Arc-length at time t
        """
        t = np.clip(t, 0, self.total_time)

        # Find which segment we're in
        idx = np.searchsorted(self.time_points, t, side='right') - 1
        idx = max(0, min(idx, len(self.states) - 2))

        # Interpolation factor
        segment_dt = float(self.dt[idx])
        if segment_dt < 1e-9:
            alpha = 0.0
        else:
            alpha = (t - self.time_points[idx]) / segment_dt
        alpha = np.clip(alpha, 0, 1)

        # Interpolate arc-length
        s = (1 - alpha) * self.arc_lengths[idx] + alpha * self.arc_lengths[idx + 1]

        return float(s)

    def get_lqr_reference(self, t: float) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]:
        """
        Get LQR reference state, control, and gain at time t.

        Args:
            t: Time in seconds (0 <= t <= total_time)

        Returns:
            Tuple of (state_ref, control_ref, gain):
                - state_ref: Reference state [x, y, theta, v, omega]
                - control_ref: Reference control [a, alpha]
                - gain: LQR feedback gain K (2x5) or None if not available
        """
        t = np.clip(t, 0, self.total_time)

        # Find which segment we're in
        idx = np.searchsorted(self.time_points, t, side='right') - 1
        idx = max(0, min(idx, len(self.states) - 2))

        # Interpolation factor
        segment_dt = float(self.dt[idx])
        if segment_dt < 1e-9:
            alpha = 0.0
        else:
            alpha = (t - self.time_points[idx]) / segment_dt
        alpha = np.clip(alpha, 0, 1)

        # Interpolate state
        state_ref = (1 - alpha) * self.states[idx] + alpha * self.states[idx + 1]

        # For control, use the current segment's control (piecewise constant)
        if t >= self.total_time - 1e-9:
            control_ref = np.zeros(2)
        else:
            control_ref = self.controls[idx]

        # For LQR gain, use the current segment's gain (piecewise constant)
        gain = None
        if self.lqr_gains is not None:
            gain = self.lqr_gains[idx]

        return state_ref, control_ref, gain

    def find_closest_time(self, position: Tuple[float, float], time_hint: float = 0.0, window: float = 1.0) -> float:
        """
        Find the time on the trajectory closest to the given position.
        
        Args:
            position: (x, y) tuple of current robot position
            time_hint: Estimated time to start search from
            window: Time window (+/-) to search around hint
            
        Returns:
            t_closest: Time in seconds corresponding to closest point
        """
        # Determine search bounds
        t_start = max(0.0, time_hint - window)
        t_end = min(self.total_time, time_hint + window)
        
        # Find indices corresponding to time bounds
        idx_start = np.searchsorted(self.time_points, t_start, side='left')
        idx_end = np.searchsorted(self.time_points, t_end, side='right')
        idx_end = min(idx_end, len(self.states))
        
        if idx_start >= idx_end:
            idx_start = max(0, idx_end - 1)
            
        # Extract segment of states to search
        search_states = self.states[idx_start:idx_end]
        
        # Compute distances squared
        dx = search_states[:, 0] - position[0]
        dy = search_states[:, 1] - position[1]
        d2 = dx*dx + dy*dy
        
        # Find minimum distance index relative to segment
        min_idx_local = np.argmin(d2)
        min_idx_global = idx_start + min_idx_local
        
        # Refine with projection onto segments adjacent to the closest point
        # Check segment before and segment after
        t_closest = float(self.time_points[min_idx_global])
        
        # Candidates for refinement: (segment_index, t_start, t_end)
        candidates = []
        if min_idx_global > 0:
            candidates.append((min_idx_global - 1, self.time_points[min_idx_global-1], self.time_points[min_idx_global]))
        if min_idx_global < len(self.states) - 1:
            candidates.append((min_idx_global, self.time_points[min_idx_global], self.time_points[min_idx_global+1]))
            
        best_dist_sq = d2[min_idx_local]
        best_t = t_closest
        
        p = np.array(position)
        
        for idx, t0, t1 in candidates:
            p0 = self.states[idx, :2]
            p1 = self.states[idx+1, :2]
            
            # Vector of segment
            v = p1 - p0
            l2 = np.dot(v, v)
            
            if l2 < 1e-9:
                continue
                
            # Project p onto line segment p0-p1
            # t_seg = dot(p - p0, p1 - p0) / |p1 - p0|^2
            t_seg = np.dot(p - p0, v) / l2
            t_seg = np.clip(t_seg, 0.0, 1.0)
            
            # Closest point on segment
            p_proj = p0 + t_seg * v
            
            # Distance
            dist_sq = np.sum((p - p_proj)**2)
            
            if dist_sq < best_dist_sq:
                best_dist_sq = dist_sq
                # Interpolate time
                best_t = t0 + t_seg * (t1 - t0)
                
        return best_t

class TimeOptimalDifferentialDrivePlanner:
    """
    Time-optimal trajectory planner for differential drive robot
    using direct collocation via CasADi

    Solves:
        minimize: T (total time)
        subject to:
            - Differential drive dynamics
            - Velocity/acceleration limits
            - Obstacle avoidance
            - Boundary conditions
    """

    def __init__(self,
                 v_max: float = 0.40,        # m/s (Reduced from 0.47 for controller headroom)
                 omega_max: float = 6.0,     # rad/s (Reduced from 7.3)
                 a_max: float = 1.5,         # m/s² (Reduced from 2.0 for smoother starts/stops)
                 alpha_max: float = 8.0,     # rad/s² (Reduced from 10.0)
                 robot_radius: float = 0.085, # m - Reduced to 8.5cm (1cm margin) to allow tight paths
                 N: int = 50,                # Number of collocation points
                 verbose: bool = True,
                 use_hermite_simpson: bool = True,
                 # If True, disallow reverse motion (v >= 0). If False, allow v in [-v_max, v_max].
                 enforce_forward_motion: bool = False,
                 time_weight: float = 1.0,
                 control_weight: float = 0.01,           # Increased for smoother control inputs
                 velocity_smooth_weight: float = 0.1,    # Increased to penalize jerky velocity changes
                 acceleration_smooth_weight: float = 0.1,# Increased to penalize jerky acceleration changes
                 orientation_rate_weight: float = 0.01,  # Increased to penalize rapid wiggling
                 backward_weight: float = 5e-2):
        """
        Initialize time-optimal differential drive planner
        """

        if not CASADI_AVAILABLE:
            raise RuntimeError("CasADi not available. Install with: pip install casadi")

        self.v_max = v_max
        self.omega_max = omega_max
        self.a_max = a_max
        self.alpha_max = alpha_max
        self.robot_radius = robot_radius
        self.N = N
        self.verbose = verbose
        self.use_hermite_simpson = use_hermite_simpson
        self.enforce_forward_motion = enforce_forward_motion

        # Cost weights
        self.time_weight = time_weight
        self.control_weight = control_weight
        self.velocity_smooth_weight = velocity_smooth_weight
        self.acceleration_smooth_weight = acceleration_smooth_weight
        self.orientation_rate_weight = orientation_rate_weight
        self.backward_weight = backward_weight

        if verbose:
            print(f"[TRAJECTORY OPT] Initialized time-optimal planner")
            print(f"  Max velocity: {v_max:.2f} m/s")
            print(f"  Max angular velocity: {omega_max:.2f} rad/s")
            print(f"  Max acceleration: {a_max:.2f} m/s²")
            print(f"  Max angular accel: {alpha_max:.2f} rad/s²")
            print(f"  Collocation points: {N}")
            print(f"  Integration scheme: {'Hermite-Simpson' if use_hermite_simpson else 'Euler'}")

    def _dynamics(self, x, u):
        """
        Differential drive dynamics (CasADi symbolic)

        State: x = [x_pos, y_pos, theta, v, omega]
        Control: u = [u_v, u_omega] (accelerations)

        Returns: ẋ = f(x, u)
        """
        return ca.vertcat(
            x[3] * ca.cos(x[2]),  # ẋ = v cos(θ)
            x[3] * ca.sin(x[2]),  # ẏ = v sin(θ)
            x[4],                  # θ̇ = ω
            u[0],                  # v̇ = u_v
            u[1]                   # ω̇ = u_ω
        )

    def _generate_rsr_initial_guess(self, start: RobotState, goal: RobotState) -> Tuple[np.ndarray, np.ndarray]:
        """
        Generate initial guess using Rotate-Straight-Rotate heuristic

        Returns:
            X_guess: (5, N+1) state trajectory
            U_guess: (2, N) control trajectory
        """
        N = self.N

        # Allocate arrays
        X_guess = np.zeros((5, N + 1))
        U_guess = np.zeros((2, N))

        # Phase breakdown (rough estimate)
        # 20% rotate to target, 60% straight, 20% rotate to final heading
        rotate1_end = int(0.2 * N)
        straight_end = int(0.8 * N)

        # Calculate angles
        dx = goal.x - start.x
        dy = goal.y - start.y
        distance = np.sqrt(dx**2 + dy**2)
        angle_to_goal = np.arctan2(dy, dx)

        rotation1 = angle_to_goal - start.theta
        rotation2 = goal.theta - angle_to_goal

        # Normalize rotations to [-pi, pi]
        rotation1 = np.arctan2(np.sin(rotation1), np.cos(rotation1))
        rotation2 = np.arctan2(np.sin(rotation2), np.cos(rotation2))

        for k in range(N + 1):
            if k <= rotate1_end:
                # Phase 1: Rotate to face goal
                alpha = k / rotate1_end if rotate1_end > 0 else 0
                X_guess[0, k] = start.x
                X_guess[1, k] = start.y
                X_guess[2, k] = start.theta + alpha * rotation1
                X_guess[3, k] = 0  # v = 0
                X_guess[4, k] = rotation1 / (rotate1_end * self.N / N) if rotate1_end > 0 else 0

            elif k <= straight_end:
                # Phase 2: Drive straight
                alpha = (k - rotate1_end) / (straight_end - rotate1_end)
                X_guess[0, k] = start.x + alpha * dx
                X_guess[1, k] = start.y + alpha * dy
                X_guess[2, k] = angle_to_goal
                X_guess[3, k] = min(self.v_max, distance / ((straight_end - rotate1_end) * self.N / N))
                X_guess[4, k] = 0  # omega = 0

            else:
                # Phase 3: Rotate to final heading
                alpha = (k - straight_end) / (N - straight_end)
                X_guess[0, k] = goal.x
                X_guess[1, k] = goal.y
                X_guess[2, k] = angle_to_goal + alpha * rotation2
                X_guess[3, k] = 0  # v = 0
                X_guess[4, k] = rotation2 / ((N - straight_end) * self.N / N) if (N - straight_end) > 0 else 0

        # Simple control guess (zero accelerations)
        U_guess[:, :] = 0.0

        return X_guess, U_guess

    def _generate_barrier_aware_initial_guess(
        self,
        start: RobotState,
        goal: RobotState,
        field,
        barrier_segments: List[obs.LineSegment],
        obstacle_safety_margin: float,
        obstacle_centers: List[Tuple[float, float]] = None,
        obstacle_radii: List[float] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Generate an initial guess that deliberately routes around the middle barrier
        and router obstacles.

        Strategy:
            - If start and goal are on the same side of the barrier in x, or their straight
              line clearly does not cross the barrier rectangle, fall back to RSR.
            - Otherwise, choose the shortest path via one of the four expanded barrier corners.
            - Additionally check if the straight-line path intersects any router obstacles,
              and if so, route around them.
        """
        # Default empty obstacle lists
        if obstacle_centers is None:
            obstacle_centers = []
        if obstacle_radii is None:
            obstacle_radii = []

        # If no barrier segments are provided, fall back to RSR
        if not barrier_segments:
            return self._generate_rsr_initial_guess(start, goal)

        # Compute barrier axis-aligned bounding box
        xs = []
        ys = []
        for seg in barrier_segments:
            xs.extend([seg.x1, seg.x2])
            ys.extend([seg.y1, seg.y2])
        x_min, x_max = min(xs), max(xs)
        y_min, y_max = min(ys), max(ys)

        start_xy = np.array([start.x, start.y], dtype=float)
        goal_xy = np.array([goal.x, goal.y], dtype=float)

        # Quick check: if both start and goal are entirely to one side of the barrier,
        # or their segment does not overlap the barrier box in x or y, just use RSR.
        if (max(start_xy[0], goal_xy[0]) < x_min) or (min(start_xy[0], goal_xy[0]) > x_max):
            return self._generate_rsr_initial_guess(start, goal)
        if (max(start_xy[1], goal_xy[1]) < y_min) or (min(start_xy[1], goal_xy[1]) > y_max):
            return self._generate_rsr_initial_guess(start, goal)

        clearance = self.robot_radius + obstacle_safety_margin + 0.01

        # Special "up-left-down" corridor: go above the barrier, then horizontally across, then down.
        # This matches the user's mental model and tends to avoid weird local minima.
        # Condition: start near/at/right of barrier, goal to the left of barrier
        if start_xy[0] >= x_min and goal_xy[0] < x_min:
            # Choose a corridor y just above the barrier, clamped inside the field.
            corridor_y = y_max + 2 * clearance
            corridor_y = float(np.clip(corridor_y, clearance, field.height - clearance))

            p0 = start_xy
            p1 = np.array([start_xy[0], corridor_y], dtype=float)  # up
            p2 = np.array([goal_xy[0], corridor_y], dtype=float)   # left
            p3 = goal_xy                                         # down

            segments = [
                (p0, p1),
                (p1, p2),
                (p2, p3),
            ]

            # Compute total path length along this polyline
            seg_lengths = [float(np.linalg.norm(b - a)) for (a, b) in segments]
            total_dist = sum(seg_lengths) if sum(seg_lengths) > 1e-6 else 1.0

            N = self.N
            X_guess = np.zeros((5, N + 1))
            U_guess = np.zeros((2, N))

            # Start / end exactly
            X_guess[0, 0] = start.x
            X_guess[1, 0] = start.y
            X_guess[2, 0] = start.theta
            X_guess[3, 0] = 0.0
            X_guess[4, 0] = 0.0

            X_guess[0, -1] = goal.x
            X_guess[1, -1] = goal.y
            X_guess[2, -1] = goal.theta
            X_guess[3, -1] = 0.0
            X_guess[4, -1] = 0.0

            # Fill intermediate states along the polyline
            cumulative_lengths = np.cumsum([0.0] + seg_lengths)
            for k in range(1, N):
                alpha = k / N
                target_dist = alpha * total_dist

                # Find which segment we are on
                seg_idx = np.searchsorted(cumulative_lengths, target_dist, side="right") - 1
                seg_idx = max(0, min(seg_idx, len(segments) - 1))

                seg_start, seg_end = segments[seg_idx]
                seg_len = seg_lengths[seg_idx]
                dist_into_seg = target_dist - cumulative_lengths[seg_idx]

                if seg_len < 1e-6:
                    pos = seg_start.copy()
                else:
                    frac = dist_into_seg / seg_len
                    pos = seg_start + frac * (seg_end - seg_start)

                X_guess[0, k] = pos[0]
                X_guess[1, k] = pos[1]

                # Shortest-angle interpolation of heading between start and goal
                dtheta = np.arctan2(
                    np.sin(goal.theta - start.theta),
                    np.cos(goal.theta - start.theta),
                )
                X_guess[2, k] = start.theta + alpha * dtheta

                # Forward-biased velocity guess, zero angular velocity
                X_guess[3, k] = 0.6 * self.v_max
                X_guess[4, k] = 0.0

            U_guess[:, :] = 0.0
            return X_guess, U_guess

        # Generic case: use a single via-point around the barrier (corner-like heuristic).
        # Expanded corners around the barrier (Minkowski sum with robot radius + margin)
        corners = [
            np.array([x_min - clearance, y_max + clearance], dtype=float),  # top-left
            np.array([x_max + clearance, y_max + clearance], dtype=float),  # top-right
            np.array([x_min - clearance, y_min - clearance], dtype=float),  # bottom-left
            np.array([x_max + clearance, y_min - clearance], dtype=float),  # bottom-right
        ]

        # Clamp corners into field bounds with some margin
        for c in corners:
            c[0] = float(np.clip(c[0], clearance, field.width - clearance))
            c[1] = float(np.clip(c[1], clearance, field.height - clearance))

        # Choose the corner that minimises:
        #    path length start -> corner -> goal
        #  + small penalty for large initial heading change relative to start heading
        best_corner = None
        best_cost = float("inf")
        heading_bias = 0.2  # m/rad, trade-off factor between distance and rotation
        for c in corners:
            dist_cost = np.linalg.norm(start_xy - c) + np.linalg.norm(c - goal_xy)

            dir_to_corner = np.arctan2(c[1] - start_xy[1], c[0] - start_xy[0])
            dtheta_corner = np.arctan2(
                np.sin(dir_to_corner - start.theta),
                np.cos(dir_to_corner - start.theta),
            )
            heading_cost = heading_bias * abs(dtheta_corner)

            cost = dist_cost + heading_cost
            if cost < best_cost:
                best_cost = cost
                best_corner = c

        via_xy = best_corner

        # Build polyline: start -> via -> goal
        seg1 = via_xy - start_xy
        seg2 = goal_xy - via_xy
        dist1 = float(np.linalg.norm(seg1))
        dist2 = float(np.linalg.norm(seg2))
        total_dist = dist1 + dist2 if (dist1 + dist2) > 1e-6 else 1.0

        N = self.N
        X_guess = np.zeros((5, N + 1))
        U_guess = np.zeros((2, N))

        # Set start and end exactly
        X_guess[0, 0] = start.x
        X_guess[1, 0] = start.y
        X_guess[2, 0] = start.theta
        X_guess[3, 0] = 0.0
        X_guess[4, 0] = 0.0

        X_guess[0, -1] = goal.x
        X_guess[1, -1] = goal.y
        X_guess[2, -1] = goal.theta
        X_guess[3, -1] = 0.0
        X_guess[4, -1] = 0.0

        # Intermediate points along the two segments, with shortest-angle heading interpolation
        for k in range(1, N):
            alpha = k / N
            target_dist = alpha * total_dist

            if target_dist <= dist1 or dist1 < 1e-6:
                # On first leg
                if dist1 < 1e-6:
                    pos = start_xy.copy()
                else:
                    frac = target_dist / max(dist1, 1e-6)
                    pos = start_xy + frac * seg1
            else:
                # On second leg
                remaining = target_dist - dist1
                if dist2 < 1e-6:
                    pos = via_xy.copy()
                else:
                    frac = remaining / max(dist2, 1e-6)
                    pos = via_xy + frac * seg2

            X_guess[0, k] = pos[0]
            X_guess[1, k] = pos[1]

            # Shortest-angle interpolation of heading between start and goal
            dtheta = np.arctan2(
                np.sin(goal.theta - start.theta),
                np.cos(goal.theta - start.theta),
            )
            X_guess[2, k] = start.theta + alpha * dtheta

            # Modest forward velocity guess, zero angular velocity
            X_guess[3, k] = 0.5 * self.v_max
            X_guess[4, k] = 0.0

        # Controls: keep zero accelerations as a neutral guess
        U_guess[:, :] = 0.0

        # ===== Router Obstacle Avoidance =====
        # Check if the initial guess path collides with any router obstacles
        # If so, insert a waypoint to route around them
        if obstacle_centers and obstacle_radii:
            # Check which obstacles are potentially in the way
            path_needs_detour = False
            detour_point = None

            for (ox, oy), r_obs in zip(obstacle_centers, obstacle_radii):
                # Check if obstacle is roughly between start and goal
                # Simple bounding box check
                x_between = min(start.x, goal.x) - r_obs <= ox <= max(start.x, goal.x) + r_obs
                y_between = min(start.y, goal.y) - r_obs <= oy <= max(start.y, goal.y) + r_obs

                if x_between and y_between:
                    # This obstacle might be in the way
                    # Check distance from line segment (start -> goal) to obstacle center
                    dx_line = goal.x - start.x
                    dy_line = goal.y - start.y
                    line_len_sq = dx_line ** 2 + dy_line ** 2

                    if line_len_sq < 1e-9:
                        continue  # start == goal, skip

                    # Project obstacle center onto line
                    t = ((ox - start.x) * dx_line + (oy - start.y) * dy_line) / line_len_sq
                    t_clamped = max(0.0, min(1.0, t))

                    # Closest point on line to obstacle
                    closest_x = start.x + t_clamped * dx_line
                    closest_y = start.y + t_clamped * dy_line

                    # Distance from obstacle center to line
                    dist_to_line = np.sqrt((ox - closest_x)**2 + (oy - closest_y)**2)

                    if dist_to_line < r_obs * 1.2:  # Add 20% margin
                        # Collision! Need to route around this obstacle
                        path_needs_detour = True

                        # Choose detour direction: go above or below obstacle?
                        # Prefer direction that aligns with goal
                        if goal.y > start.y:
                            # Going upward - detour above obstacle
                            detour_y = oy + r_obs * 1.5
                            # Detour x: Keep close to start to go up first, then right
                            # This creates a more "north then east" path
                            detour_x = start.x + 0.15  # Just slightly right of start
                        else:
                            # Going downward - detour below obstacle
                            detour_y = oy - r_obs * 1.5
                            # Similar logic for downward paths
                            detour_x = start.x + 0.15

                        # Clamp to field bounds
                        detour_x = float(np.clip(detour_x, r_obs, field.width - r_obs))
                        detour_y = float(np.clip(detour_y, r_obs, field.height - r_obs))

                        detour_point = np.array([detour_x, detour_y], dtype=float)
                        break  # Use first collision found

            if path_needs_detour and detour_point is not None:
                # Rebuild initial guess with 3-waypoint structure
                # Route: start → detour_point → approach_point (above goal) → goal
                # This helps with final heading alignment

                approach_point = np.array([goal.x, goal.y + 0.10], dtype=float)
                # Clamp approach point to field bounds
                approach_point[1] = float(np.clip(approach_point[1], 0.05, field.height - 0.05))

                # Three segments
                start_xy = np.array([start.x, start.y])
                goal_xy = np.array([goal.x, goal.y])

                segments = [
                    (start_xy, detour_point),
                    (detour_point, approach_point),
                    (approach_point, goal_xy)
                ]
                seg_lengths = [float(np.linalg.norm(b - a)) for (a, b) in segments]
                total_dist = sum(seg_lengths) if sum(seg_lengths) > 1e-6 else 1.0
                cumulative_lengths = np.cumsum([0.0] + seg_lengths)

                # Rebuild X_guess along this path
                for k in range(N + 1):
                    alpha = k / N
                    target_dist = alpha * total_dist

                    # Find which segment we're on
                    seg_idx = np.searchsorted(cumulative_lengths, target_dist, side="right") - 1
                    seg_idx = max(0, min(seg_idx, len(segments) - 1))

                    seg_start, seg_end = segments[seg_idx]
                    seg_len = seg_lengths[seg_idx]
                    dist_into_seg = target_dist - cumulative_lengths[seg_idx]

                    if seg_len < 1e-6:
                        pos = seg_start.copy()
                    else:
                        frac = dist_into_seg / seg_len
                        pos = seg_start + frac * (seg_end - seg_start)

                    X_guess[0, k] = pos[0]
                    X_guess[1, k] = pos[1]

                    # Heading interpolation (already set earlier, just keep it)
                    dtheta = np.arctan2(np.sin(goal.theta - start.theta), np.cos(goal.theta - start.theta))
                    X_guess[2, k] = start.theta + alpha * dtheta

                    # Velocity guess
                    X_guess[3, k] = 0.4 * self.v_max
                    X_guess[4, k] = 0.0

                # Ensure exact endpoints
                X_guess[0, 0] = start.x
                X_guess[1, 0] = start.y
                X_guess[2, 0] = start.theta
                X_guess[3, 0] = 0.0
                X_guess[4, 0] = 0.0

                X_guess[0, -1] = goal.x
                X_guess[1, -1] = goal.y
                X_guess[2, -1] = goal.theta
                X_guess[3, -1] = 0.0
                X_guess[4, -1] = 0.0

        return X_guess, U_guess

    def plan(self,
             start: RobotState,
             goal: RobotState,
             T_guess: float = 5.0,
             use_rsr_guess: bool = True,
             minimize_time: bool = True,
             field=None,
             picked_up_routers: Optional[Set[int]] = None,
             ignore_router_indices: Optional[Set[int]] = None,
             obstacle_safety_margin: float = 0.005,
             use_routers_as_obstacles: bool = True,
             use_barrier_as_obstacle: bool = True,
             enforce_monotone_heading: bool = False,
             ) -> Optional[Trajectory]:
        """
        Plan time-optimal trajectory from start to goal

        Args:
            start: Starting robot state
            goal: Goal robot state
            T_guess: Initial guess for total time (seconds)
            use_rsr_guess: Use RSR heuristic for initial guess
            minimize_time: If True, make time a decision variable (truly optimal)
                          If False, use fixed time (faster solve)
            field: Field image for coordinate conversion
            picked_up_routers: Set of router indices that have been picked up (no longer obstacles)
            ignore_router_indices: Additional router indices to ignore (e.g., target router)
            obstacle_safety_margin: Additional safety margin around obstacles
            use_routers_as_obstacles: Whether to treat routers as obstacles
            use_barrier_as_obstacle: Whether to treat barriers as obstacles
            enforce_monotone_heading: Whether to enforce monotone heading changes

        Returns:
            Trajectory object or None if optimization fails
        """
        # Normalize goal heading to be within ±π of start heading
        # This ensures the optimizer takes the shortest rotational path
        angle_diff = np.arctan2(
            np.sin(goal.theta - start.theta),
            np.cos(goal.theta - start.theta)
        )

        # Special handling for ±180° ambiguity: prefer the direction that aligns
        # better with the spatial direction from start to goal (reduces coupling
        # between translation and rotation)
        if abs(abs(angle_diff) - np.pi) < 0.01:  # Within ~0.5° of ±180°
            # Calculate direction from start to goal
            dx = goal.x - start.x
            dy = goal.y - start.y
            spatial_direction = np.arctan2(dy, dx)

            # Calculate which ±180° choice is closer to the spatial direction
            option1 = start.theta + np.pi
            option2 = start.theta - np.pi

            diff1 = abs(np.arctan2(np.sin(spatial_direction - option1),
                                   np.cos(spatial_direction - option1)))
            diff2 = abs(np.arctan2(np.sin(spatial_direction - option2),
                                   np.cos(spatial_direction - option2)))

            # Choose the option that aligns better with the spatial direction
            angle_diff = np.pi if diff1 < diff2 else -np.pi

        goal_theta_normalized = start.theta + angle_diff
        goal = RobotState(goal.x, goal.y, goal_theta_normalized)

        if self.verbose:
            print(f"\n[TRAJECTORY OPT] Planning from ({start.x:.2f}, {start.y:.2f}, {np.degrees(start.theta):.0f}°) "
                  f"to ({goal.x:.2f}, {goal.y:.2f}, {np.degrees(goal.theta):.0f}°)")
            print(f"  Time minimization: {'ON (variable time)' if minimize_time else 'OFF (fixed time)'}")

        # ===== Obstacle preprocessing (static for the optimization) =====
        obstacle_centers: List[Tuple[float, float]] = []
        obstacle_radii: List[float] = []
        barrier_segments: List[obs.LineSegment] = []

        if field is not None:
            # Routers as circular obstacles
            if use_routers_as_obstacles:
                circles = obs.get_obstacles(field,
                                          picked_up_routers=picked_up_routers,
                                          ignore_router_indices=ignore_router_indices)
                for c in circles:
                    safe_r = c.radius + self.robot_radius + obstacle_safety_margin
                    obstacle_centers.append((c.x, c.y))
                    obstacle_radii.append(safe_r)

            # Middle barrier as exact line segments (use analytic distance, no sampling)
            if use_barrier_as_obstacle:
                barrier_segments = obs.get_barrier_line_segments(field)

        # Create optimization problem
        opti = ca.Opti()

        # ===== Decision variables =====
        # States: [x, y, theta, v, omega]
        X = opti.variable(5, self.N + 1)
        x_pos = X[0, :]
        y_pos = X[1, :]
        theta = X[2, :]
        v = X[3, :]
        omega = X[4, :]

        # Controls: [u_v, u_omega] (accelerations)
        U = opti.variable(2, self.N)
        u_v = U[0, :]
        u_omega = U[1, :]

        # Time step - either fixed or variable
        if minimize_time:
            # Variable time: each segment can have different duration
            dt = opti.variable(self.N)
            # Somewhat tighter bounds to avoid extremely large or tiny segments
            opti.subject_to(opti.bounded(0.02, dt, 0.3))  # Each segment: 20ms to 300ms
            opti.set_initial(dt, T_guess / self.N)

            # Total time
            T_total = ca.sum1(dt)
        else:
            # Fixed time
            dt = T_guess / self.N
            T_total = T_guess

        # ===== Objective: Minimize total time =====
        if minimize_time:
            # Primary objective: minimize total time
            # Secondary objectives: smooth and small control / velocity profiles
            control_effort = ca.sumsqr(u_v) + ca.sumsqr(u_omega)

            # Penalize large angular velocities (prefer shorter net rotations)
            omega_mag = ca.sumsqr(omega)

            # Velocity smoothness (discourage aggressive stop-go behaviour)
            dv = v[1:] - v[:-1]
            domega = omega[1:] - omega[:-1]
            vel_smooth = ca.sumsqr(dv) + ca.sumsqr(domega)

            # Acceleration smoothness (jerk-like term)
            du_v = u_v[1:] - u_v[:-1]
            du_omega = u_omega[1:] - u_omega[:-1]
            acc_smooth = ca.sumsqr(du_v) + ca.sumsqr(du_omega)

            # Penalize backwards motion (v < 0) but allow it if it really helps time
            backward_penalty = ca.sumsqr(ca.fmax(0, -v))

            opti.minimize(
                self.time_weight * T_total
                + self.control_weight * control_effort
                + self.velocity_smooth_weight * vel_smooth
                + self.acceleration_smooth_weight * acc_smooth
                + self.orientation_rate_weight * omega_mag
                + self.backward_weight * backward_penalty
            )
        else:
            # Just minimize control effort (smoothness)
            control_effort = ca.sumsqr(u_v) + ca.sumsqr(u_omega)
            opti.minimize(0.001 * control_effort)

        # ===== Dynamics constraints =====
        for k in range(self.N):
            if minimize_time:
                # Variable dt - need to index it
                dt_k = dt[k]
            else:
                # Fixed dt - scalar
                dt_k = dt

            if self.use_hermite_simpson:
                # Hermite-Simpson collocation for better accuracy
                x_k = X[:, k]
                x_k_plus_1 = X[:, k+1]
                u_k = U[:, k]

                f_k = self._dynamics(x_k, u_k)
                
                # Note: We assume control is constant over the interval, so we use u_k for f_k_plus_1
                f_k_plus_1 = self._dynamics(x_k_plus_1, u_k)

                # Midpoint state approximation
                x_c = 0.5 * (x_k + x_k_plus_1) + (dt_k / 8) * (f_k - f_k_plus_1)
                
                # Dynamics at midpoint
                f_c = self._dynamics(x_c, u_k)

                # Collocation constraint
                opti.subject_to( (x_k_plus_1 - x_k) == (dt_k / 6) * (f_k + 4 * f_c + f_k_plus_1) )

            else:
                # Euler integration (less accurate)
                x_next = X[:, k] + dt_k * self._dynamics(X[:, k], U[:, k])
                opti.subject_to(X[:, k + 1] == x_next)

        # ===== Boundary conditions =====
        # Start
        opti.subject_to(x_pos[0] == start.x)
        opti.subject_to(y_pos[0] == start.y)
        opti.subject_to(theta[0] == start.theta)
        opti.subject_to(v[0] == 0)      # Start from rest
        opti.subject_to(omega[0] == 0)  # No initial rotation

        # Goal
        opti.subject_to(x_pos[-1] == goal.x)
        opti.subject_to(y_pos[-1] == goal.y)
        opti.subject_to(theta[-1] == goal.theta)
        opti.subject_to(v[-1] == 0)      # Stop at goal
        opti.subject_to(omega[-1] == 0)  # No final rotation

        # ===== State and control limits =====
        # Enforce forward-only motion if requested; otherwise allow reversing.
        if self.enforce_forward_motion:
            opti.subject_to(opti.bounded(0, v, self.v_max))
        else:
            opti.subject_to(opti.bounded(-self.v_max, v, self.v_max))
        opti.subject_to(opti.bounded(-self.omega_max, omega, self.omega_max))
        opti.subject_to(opti.bounded(-self.a_max, u_v, self.a_max))
        opti.subject_to(opti.bounded(-self.alpha_max, u_omega, self.alpha_max))

        # ===== Obstacle avoidance constraints =====
        # Routers as circles
        if obstacle_centers:
            for k in range(self.N + 1):
                for (cx, cy), r_safe in zip(obstacle_centers, obstacle_radii):
                    dx = x_pos[k] - cx
                    dy = y_pos[k] - cy
                    opti.subject_to(dx * dx + dy * dy >= r_safe ** 2)

        # Middle barrier line segments – analytic distance from point to segment
        if barrier_segments:
            # For barrier, use only robot_radius without additional margin
            # (inscribed circle is already conservative for edge-on approach)
            r_safe_barrier = self.robot_radius
            r_safe_barrier_sq = r_safe_barrier ** 2

            for seg in barrier_segments:
                # Constant geometry for this segment
                sx1 = seg.x1
                sy1 = seg.y1
                dx_seg = seg.x2 - seg.x1
                dy_seg = seg.y2 - seg.y1
                len_sq = dx_seg * dx_seg + dy_seg * dy_seg

                # Guard against degenerate segments (shouldn't happen, but be safe)
                if len_sq < 1e-9:
                    continue

                for k in range(self.N + 1):
                    px = x_pos[k] - sx1
                    py = y_pos[k] - sy1

                    # Projection factor t onto the infinite line, then clamp to [0,1]
                    t_raw = (px * dx_seg + py * dy_seg) / len_sq
                    t_clamped = ca.fmin(1.0, ca.fmax(0.0, t_raw))

                    # Closest point on the segment to (x_k, y_k)
                    cx = sx1 + t_clamped * dx_seg
                    cy = sy1 + t_clamped * dy_seg

                    ddx = x_pos[k] - cx
                    ddy = y_pos[k] - cy
                    dist_sq = ddx * ddx + ddy * ddy

                    opti.subject_to(dist_sq >= r_safe_barrier_sq)

        # ===== Initial guess =====
        X_guess, U_guess = None, None
        if use_rsr_guess:
            # If we have a barrier, use a barrier-aware heuristic to route around it.
            if field is not None and barrier_segments:
                X_guess, U_guess = self._generate_barrier_aware_initial_guess(
                    start=start,
                    goal=goal,
                    field=field,
                    barrier_segments=barrier_segments,
                    obstacle_safety_margin=obstacle_safety_margin,
                    obstacle_centers=obstacle_centers,
                    obstacle_radii=obstacle_radii,
                )
            else:
                X_guess, U_guess = self._generate_rsr_initial_guess(start, goal)

            opti.set_initial(X, X_guess)
            opti.set_initial(U, U_guess)
        else:
            # Linear interpolation
            for k in range(self.N + 1):
                alpha = k / self.N
                opti.set_initial(x_pos[k], (1 - alpha) * start.x + alpha * goal.x)
                opti.set_initial(y_pos[k], (1 - alpha) * start.y + alpha * goal.y)
                opti.set_initial(theta[k], (1 - alpha) * start.theta + alpha * goal.theta)

        # ===== Solver options =====
        solver_opts = {
            'ipopt.print_level': 0 if not self.verbose else 3,
            'print_time': 0,
            'ipopt.max_iter': 3000,
            'ipopt.tol': 1e-6,
            'ipopt.acceptable_tol': 1e-4,
            'ipopt.acceptable_iter': 15,
        }
        opti.solver('ipopt', solver_opts)

        # ===== Solve =====
        try:
            sol = opti.solve()

            # Extract solution
            states = sol.value(X).T  # Shape (N+1, 5)
            controls = sol.value(U).T  # Shape (N, 2)

            if minimize_time:
                dt_solution = sol.value(dt).reshape(-1)
                total_time = float(sol.value(T_total))
            else:
                dt_solution = np.full(self.N, dt)
                total_time = self.N * dt

            # Create trajectory
            trajectory = Trajectory(
                states=states,
                controls=controls,
                dt=dt_solution,
                total_time=total_time,
            )

            return trajectory

        except RuntimeError as e:
            if self.verbose:
                print(f"  ✗ Optimization failed: {e}")
                # Try to print solver stats if available
                try:
                    stats = opti.stats()
                    status = stats.get('return_status', 'unknown')
                    iter_count = stats.get('iter_count', 'unknown')
                    print(f"    Solver status: {status}, iterations: {iter_count}")
                except Exception:
                    pass
            return None