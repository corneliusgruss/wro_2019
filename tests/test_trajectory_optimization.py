"""
Debug / benchmark script for the block_scan → router_2_1_scan trajectory.

This isolates the long route that interacts with the middle barrier and often
shows odd backward / V-shaped behaviour, so we can inspect time, heading and
velocity profiles in detail.

Run from project root:
    python -m src.navigation.planning.debug_block_scan_to_router_21
"""

import numpy as np

from src.game.field_image import WRO2019FieldImage
from src.game.game_config import GameConfig, get_router_index
from src.game import obstacles as obs
from src.common.robot_state import RobotState
from src.navigation.planning.trajectory_optimization import (
    TimeOptimalDifferentialDrivePlanner,
)


def analyse_turn_direction(states: np.ndarray, dt: np.ndarray) -> None:
    """
    Simple diagnostics about turning / velocity behaviour.
    """
    thetas = states[:, 2]
    vs = states[:, 3]
    omegas = states[:-1, 4]

    net_heading_change = float(
        np.arctan2(
            np.sin(thetas[-1] - thetas[0]),
            np.cos(thetas[-1] - thetas[0]),
        )
    )
    omega_integral = float(np.sum(omegas * dt))

    sign_changes_omega = np.sum(np.sign(omegas[:-1]) * np.sign(omegas[1:]) < 0)
    neg_v_fraction = float(np.mean(vs < 0.0))

    print("\n[ANALYSIS] Turning / velocity behaviour")
    print(f"  Start heading: {np.degrees(thetas[0]):6.1f}°")
    print(f"  Goal  heading: {np.degrees(thetas[-1]):6.1f}°")
    print(f"  Net heading change (wrapped): {np.degrees(net_heading_change):6.1f}°")
    print(f"  ∫ omega dt (deg): {np.degrees(omega_integral):6.1f}°")
    print(f"  Omega sign changes: {sign_changes_omega}")
    print(f"  Fraction of states with v < 0: {neg_v_fraction*100:5.1f}%")


def main():
    field = WRO2019FieldImage()
    cfg = GameConfig(field=field)

    # Start = block_scan waypoint, Goal = router_2_1_scan waypoint
    start_wp = cfg.block_scan
    router_wp = cfg.get_router_waypoint(col=2, row=1)
    goal_wp = router_wp.scan

    start = RobotState(start_wp.x, start_wp.y, start_wp.theta)
    goal = RobotState(goal_wp.x, goal_wp.y, goal_wp.theta)

    print("=" * 80)
    print("block_scan → router_2_1_scan Benchmark Case")
    print("=" * 80)
    print(
        f"Start (block_scan): ({start.x:.3f}, {start.y:.3f}), "
        f"theta={np.degrees(start.theta):.1f}°"
    )
    print(
        f"Goal  (router_2_1_scan): ({goal.x:.3f}, {goal.y:.3f}), "
        f"(theta. {np.degrees(goal_wp.theta):.1f}° mod 360)"
    )

    planner = TimeOptimalDifferentialDrivePlanner(
        v_max=0.47,
        omega_max=7.3,
        a_max=2.0,
        alpha_max=10.0,
        N=50,
        verbose=True,
        use_hermite_simpson=True,
        enforce_forward_motion=True,
        # Using default regularization weights for smooth trajectories
    )

    # Ignore the router at (2,1) as an obstacle to allow approaching its scan pose
    router_idx = get_router_index(2, 1)

    # Build barrier segments once for initial-guess debugging
    barrier_segments = obs.get_barrier_line_segments(field)

    # Rebuild the same initial guess the planner will use (barrier-aware)
    X_init, U_init = planner._generate_barrier_aware_initial_guess(
        start=start,
        goal=goal,
        field=field,
        barrier_segments=barrier_segments,
        obstacle_safety_margin=0.005,  # match planner default
    )

    init_xs = X_init[0, :]
    init_ys = X_init[1, :]
    print("\n[DEBUG] Initial guess stats (block_scan → router_2_1_scan)")
    print(f"  x range: [{init_xs.min():.3f}, {init_xs.max():.3f}] m")
    print(f"  y range: [{init_ys.min():.3f}, {init_ys.max():.3f}] m")

    traj = planner.plan(
        start=start,
        goal=goal,
        T_guess=5.0,
        minimize_time=True,
        use_rsr_guess=True,
        field=field,
        ignore_router_indices={router_idx},
        enforce_monotone_heading=True,
    )

    if traj is None:
        print("\n[RESULT] Optimization FAILED for block_scan → router_2_1_scan case.")
        return

    print("\n[RESULT] Optimization SUCCEEDED")
    print(f"  Total time: {traj.total_time:.3f} s")
    print(f"  dt (min / max): {traj.dt.min():.4f} / {traj.dt.max():.4f} s")
    print(f"  v range: [{traj.states[:, 3].min():.3f}, {traj.states[:, 3].max():.3f}] m/s")
    print(
        f"  omega range: [{traj.states[:, 4].min():.3f}, "
        f"{traj.states[:, 4].max():.3f}] rad/s"
    )

    analyse_turn_direction(traj.states, traj.dt)

    # Optional visualization
    try:
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(10, 5))
        field.visualize(ax)

        # Optimized trajectory
        xs = traj.states[:, 0]
        ys = traj.states[:, 1]
        ax.plot(xs, ys, "b-", label="optimized trajectory", linewidth=2)

        # Initial guess trajectory overlay
        ax.plot(init_xs, init_ys, "r--", label="initial guess", linewidth=1.5)

        ax.plot(start.x, start.y, "go", label="start (block_scan)")
        ax.plot(goal.x, goal.y, "rx", label="goal (router_2_1_scan)")

        ax.legend()
        ax.set_title("block_scan → router_2_1_scan (Initial Guess vs Optimized)")
        plt.tight_layout()
        plt.show()
    except ImportError:
        print("matplotlib not available – skipping visualization.")


if __name__ == "__main__":
    main()


