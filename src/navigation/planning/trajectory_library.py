"""
Trajectory Library for WRO 2019 Game
Pre-computes and stores all necessary trajectories

OPTIMIZED DECISION TREE APPROACH:
- Uses (column, row) router naming: (1,1) = top-left, (2,3) = bottom-right
- Column 2: Scan until 2 blacks picked up, then skip to Column 1
  - Each column has exactly 2 blacks + 1 white (known rule)
  - After picking up 2 blacks, the 3rd MUST be white → skip it!
- Column 1: Adaptive scan order based on white router position:
  - White at (2,1) or (2,2): scan forward (1,1) → (1,2) → (1,3)
  - White at (2,3): scan reverse (1,3) → (1,2) → (1,1)
  This avoids white router obstacle by using free space from picked-up routers
- Only visit 4 routers total (the 4 blacks), skip the 2 whites

FIXED DELIVERY LOGIC:
- 1st black router picked up → RED
- 2nd black router picked up → BLUE
- 3rd black router picked up → GREEN
- 4th black router picked up → YELLOW

GAME FLOW:
1. Start at home, scan blocks to determine district orientations
2. Scan Column 2 until 2 blacks picked up
3. Jump to Column 1 (scan order based on inferred white position)
4. Scan Column 1 until 2 blacks picked up
5. Pickup black routers, deliver immediately to fixed district
6. After 4 deliveries, return home
"""

import numpy as np
import pickle
from typing import Dict, Tuple, Optional, List
from dataclasses import dataclass
import time
import re
import sys
import os

# Ensure src is in path for pickling
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../../')))


from src.common.robot_state import RobotState
from src.game.field_image import WRO2019FieldImage
from src.game import game_config as cfg
from src.navigation.planning.trajectory_optimization import TimeOptimalDifferentialDrivePlanner, Trajectory
from src.navigation.control.tvlqr_controller import compute_trajectory_lqr_gains, TVLQRConfig
from src import config


@dataclass
class WaypointInfo:
    """Information about a waypoint"""
    name: str
    x: float  # meters
    y: float  # meters
    theta: float  # radians

    def to_robot_state(self) -> RobotState:
        return RobotState(self.x, self.y, self.theta)


class WRO2019TrajectoryLibrary:
    """
    Pre-computed trajectory library for WRO 2019 game

    Optimized for smart scanning and immediate pickup-deliver cycles
    """

    def __init__(self, field: WRO2019FieldImage):
        self.field = field
        self.waypoints: Dict[str, WaypointInfo] = {}
        # Key: (start_name, end_name, white_col2_row)
        # white_col2_row is 1, 2, or 3 (row in column 2 with white router), or None if trajectory doesn't depend on it
        self.trajectories: Dict[Tuple[str, str, Optional[int]], Trajectory] = {}

        # Initialize waypoints
        self._initialize_waypoints()

    def _initialize_waypoints(self):
        """Create all waypoints from game config"""

        # Use new GameConfig dataclass-based system
        game_config = cfg.GameConfig(field=self.field)

        # Home / Start position (bottom right corner, facing north)
        home_px, home_py = 6245, 0  # Starting position
        home_x, home_y = self.field.pixels_to_meters(home_px, home_py)
        self.waypoints['home'] = WaypointInfo('home', home_x, home_y, np.pi / 2)

        # Block scan position
        wp = game_config.block_scan
        self.waypoints['block_scan'] = WaypointInfo('block_scan', wp.x, wp.y, wp.theta)

        # Router waypoints with new (col,row) naming
        for router_wp in game_config.router_waypoints:
            router_id = router_wp.index  # e.g., "1_1", "2_3"
            col, row = router_id.split('_')

            # Scan position
            scan = router_wp.scan
            self.waypoints[f'router_{col}_{row}_scan'] = WaypointInfo(
                f'router_{col}_{row}_scan', scan.x, scan.y, scan.theta
            )
            # Pickup position
            pickup = router_wp.pickup
            self.waypoints[f'router_{col}_{row}_pickup'] = WaypointInfo(
                f'router_{col}_{row}_pickup', pickup.x, pickup.y, pickup.theta
            )

        # Placement positions (4 districts)
        for district in cfg.DISTRICTS:
            wp = game_config.placement_waypoints[district]
            self.waypoints[f'placement_{district}'] = WaypointInfo(
                f'placement_{district}', wp.x, wp.y, wp.theta
            )

    def _get_required_trajectory_pairs(self) -> List[Tuple[str, str]]:
        """
        Get ONLY the essential trajectory pairs for OPTIMIZED DECISION TREE LOGIC

        OPTIMIZED FLOW (skip white routers):
        1. Column 2: Scan until 2 blacks picked up, then jump to Column 1
           - Never scan a router we know is white (after 2 blacks picked up)
        2. Transition to column 1 (depends on white router position)
        3. Column 1: Scan until 2 blacks picked up
        4. After 4th delivery (yellow), return home

        DELIVERY ORDER (fixed):
        - 1st black → RED, 2nd black → BLUE, 3rd black → GREEN, 4th black → YELLOW

        Returns:
            List of (start_waypoint_name, end_waypoint_name) tuples
        """
        pairs = []

        # ===== PHASE 1: START (2 trajectories) =====
        pairs.append(('home', 'block_scan'))
        pairs.append(('block_scan', 'router_2_1_scan'))

        # ===== PHASE 2: COLUMN 2 SCANNING (2 trajectories) =====
        pairs.append(('router_2_1_scan', 'router_2_2_scan'))
        pairs.append(('router_2_2_scan', 'router_2_3_scan'))

        # ===== PHASE 3: SCAN → PICKUP for ALL routers (6 trajectories) =====
        for col in [1, 2]:
            for row in [1, 2, 3]:
                pairs.append((f'router_{col}_{row}_scan', f'router_{col}_{row}_pickup'))

        # ===== PHASE 4: COLUMN 2 DELIVERIES (4 trajectories) =====
        # Scenarios:
        # - (2,1) black → RED (1st black)
        # - (2,2) black and (2,1) white → RED (1st black)
        # - (2,2) black and (2,1) black → BLUE (2nd black)
        # - (2,3) black → BLUE (always 2nd black if picked)
        pairs.append(('router_2_1_pickup', 'placement_red'))
        pairs.append(('router_2_2_pickup', 'placement_red'))
        pairs.append(('router_2_2_pickup', 'placement_blue'))
        pairs.append(('router_2_3_pickup', 'placement_blue'))

        # ===== PHASE 5: RETURN from COLUMN 2 deliveries =====
        # After delivering RED (1st black), continue scanning column 2
        pairs.append(('placement_red', 'router_2_2_scan'))    # Delivered (2,1), continue to (2,2)
        pairs.append(('placement_red', 'router_2_3_scan'))    # Delivered (2,2) as 1st, continue to (2,3)
        # After delivering BLUE (2nd black), jump DIRECTLY to Column 1 (skip remaining routers)
        # NOTE: placement_blue → router_2_3_scan is REMOVED (we skip white routers now!)

        # ===== PHASE 6: TRANSITION to COLUMN 1 =====
        # From placement_blue (after picking up 2 blacks from column 2)
        pairs.append(('placement_blue', 'router_1_1_scan'))   # Forward order (white at 2,1 or 2,2)
        pairs.append(('placement_blue', 'router_1_3_scan'))   # Reverse order (white at 2,3)

        # ===== PHASE 7: COLUMN 1 SCANNING =====
        # Forward order scanning
        pairs.append(('router_1_1_scan', 'router_1_2_scan'))  # Continue forward scan
        pairs.append(('router_1_2_scan', 'router_1_3_scan'))  # Continue forward scan
        # Reverse order scanning
        pairs.append(('router_1_3_scan', 'router_1_2_scan'))  # Continue reverse scan
        pairs.append(('router_1_2_scan', 'router_1_1_scan'))  # Continue reverse scan

        # ===== PHASE 8: COLUMN 1 DELIVERIES =====
        # Scenarios:
        # - (1,1) black → GREEN (3rd black) [forward order]
        # - (1,2) black → GREEN or YELLOW depending on previous pickup
        # - (1,3) black → GREEN (3rd black) [reverse order] or YELLOW (4th black)
        pairs.append(('router_1_1_pickup', 'placement_green'))
        pairs.append(('router_1_2_pickup', 'placement_green'))
        pairs.append(('router_1_2_pickup', 'placement_yellow'))
        pairs.append(('router_1_3_pickup', 'placement_green'))
        pairs.append(('router_1_3_pickup', 'placement_yellow'))
        pairs.append(('router_1_1_pickup', 'placement_yellow'))

        # ===== PHASE 9: RETURN from COLUMN 1 deliveries =====
        # After delivering GREEN (3rd black), continue scanning Column 1
        # Forward order returns
        pairs.append(('placement_green', 'router_1_2_scan'))  # Delivered (1,1), continue to (1,2)
        pairs.append(('placement_green', 'router_1_3_scan'))  # Delivered (1,2) as 3rd, continue to (1,3)
        # Reverse order returns
        pairs.append(('placement_green', 'router_1_2_scan'))  # Delivered (1,3) as 3rd, continue to (1,2)
        pairs.append(('placement_green', 'router_1_1_scan'))  # Delivered (1,2) as 3rd (reverse), continue to (1,1)
        # After delivering YELLOW (4th black), we're done with routers
        # NOTE: placement_yellow → router_X_scan is REMOVED (we skip white routers!)

        # ===== PHASE 10: FINAL RETURN HOME =====
        pairs.append(('placement_yellow', 'home'))  # After 4th delivery, return home

        print(f"[LIBRARY] Generated {len(pairs)} essential trajectory pairs")
        return pairs

    def _needs_white_router_variants(self, start_name: str, end_name: str) -> bool:
        """
        Check if this trajectory needs variants for different white router positions.

        Returns True for trajectories after BLUE delivery that navigate around column 2.
        """
        # Transitions from BLUE placement (after 2 blacks from col 2 picked up)
        if start_name == 'placement_blue':
            return True

        # Deliveries to GREEN/YELLOW from column 1 (must avoid white in col 2)
        if 'router_1_' in start_name and ('placement_green' in end_name or 'placement_yellow' in end_name):
            return True

        # Returns from GREEN placement (3 blacks picked up, white still in col 2)
        if start_name == 'placement_green' and 'router_1_' in end_name:
            return True

        return False

    def build_library(self,
                     planner: Optional[TimeOptimalDifferentialDrivePlanner] = None,
                     verbose: bool = True) -> int:
        """
        Pre-compute all required trajectories

        Args:
            planner: Trajectory planner (creates default if None)
            verbose: Print progress

        Returns:
            Number of trajectories computed
        """
        if planner is None:
            planner = TimeOptimalDifferentialDrivePlanner(
                v_max=0.47,
                omega_max=7.3,
                a_max=2.0,
                alpha_max=10.0,
                N=50,
                verbose=verbose
            )

        pairs = self._get_required_trajectory_pairs()

        if verbose:
            print(f"\n[LIBRARY] Building trajectory library")
            print(f"  Total trajectories to compute: {len(pairs)}")
            print(f"  Estimated time: {len(pairs) * 0.5:.0f}-{len(pairs) * 2:.0f} seconds\n")

        total_time = 0
        success_count = 0
        failed_pairs = []

        for i, (start_name, end_name) in enumerate(pairs):
            start_wp = self.waypoints[start_name]
            end_wp = self.waypoints[end_name]

            # Check if this trajectory needs white router variants
            needs_variants = self._needs_white_router_variants(start_name, end_name)

            # Determine which white router positions to compute
            white_positions = [1, 2, 3] if needs_variants else [None]

            for white_col2_row in white_positions:
                # Determine which routers to ignore based on game state
                ignore_indices = self._get_picked_up_routers(start_name, end_name, white_col2_row)

                if verbose:
                    white_str = f" [white@2_{white_col2_row}]" if white_col2_row else ""
                    ignored_str = f" (ignoring {len(ignore_indices)} routers)" if ignore_indices else ""
                    print(f"[{i+1}/{len(pairs)}] {start_name:25s} → {end_name:25s}{white_str}{ignored_str} ... ", end='', flush=True)

                start_time = time.time()

                trajectory = planner.plan(
                    start=start_wp.to_robot_state(),
                    goal=end_wp.to_robot_state(),
                    T_guess=5.0,
                    minimize_time=True,
                    use_rsr_guess=True,
                    field=self.field,
                    ignore_router_indices=ignore_indices,
                )

                elapsed = time.time() - start_time
                total_time += elapsed

                if trajectory is not None:
                    # Compute LQR gains for this trajectory
                    tvlqr_cfg = config.CONTROLLER_CONFIG['tvlqr']
                    lqr_config = TVLQRConfig(
                        Q_diag=np.array(tvlqr_cfg['Q_diag']),
                        R_diag=np.array(tvlqr_cfg['R_diag']),
                        Q_f_diag=np.array(tvlqr_cfg['Q_f_diag']),
                        wheelbase=config.ROBOT_CONFIG['wheel_base'],
                        max_velocity=tvlqr_cfg['v_max'],
                        max_angular_velocity=tvlqr_cfg['omega_max'],
                        max_acceleration=tvlqr_cfg['a_max'],
                        max_angular_acceleration=tvlqr_cfg['alpha_max']
                    )

                    # Compute gains (use variable dt array for accuracy)
                    lqr_gains = compute_trajectory_lqr_gains(
                        trajectory.states,
                        trajectory.controls,
                        trajectory.dt,
                        lqr_config
                    )

                    # Add gains to trajectory
                    trajectory.lqr_gains = lqr_gains

                    self.trajectories[(start_name, end_name, white_col2_row)] = trajectory
                    success_count += 1

                    if verbose:
                        print(f"✓ {trajectory.total_time:.2f}s (computed in {elapsed:.2f}s)")
                else:
                    failed_pairs.append((start_name, end_name, white_col2_row))
                    if verbose:
                        print(f"✗ FAILED (after {elapsed:.2f}s)")

        if verbose:
            total_computed = success_count + len(failed_pairs)
            print(f"\n[LIBRARY] Build complete!")
            print(f"  Base trajectory pairs: {len(pairs)}")
            print(f"  Total trajectories (with variants): {total_computed}")
            print(f"  Success: {success_count}")
            print(f"  Failed: {len(failed_pairs)}")
            print(f"  Total computation time: {total_time:.1f}s")
            print(f"  Average time per trajectory: {total_time/total_computed:.2f}s")

            if failed_pairs:
                print(f"\n  Failed trajectories:")
                for start, end, white_row in failed_pairs:
                    white_str = f" [white@2_{white_row}]" if white_row else ""
                    print(f"    {start} → {end}{white_str}")

        return success_count

    def _get_router_index_from_name(self, waypoint_name: str) -> Optional[int]:
        """Parses a waypoint name to find its associated router index."""
        match = re.search(r'router_(\d+)_(\d+)', waypoint_name)
        if match:
            col, row = int(match.group(1)), int(match.group(2))
            return cfg.get_router_index(col, row)
        return None

    def _get_picked_up_routers(self, start_name: str, end_name: str,
                              white_col2_row: Optional[int] = None) -> set:
        """
        Infer which routers have been picked up by the time this trajectory executes.

        Critical: We ignore picked-up routers but MUST avoid the white router!
        (We only track white router in column 2, as column 1 won't block paths)

        Args:
            start_name: Starting waypoint name
            end_name: Ending waypoint name
            white_col2_row: Row (1, 2, or 3) in column 2 with white router, or None

        Returns:
            Set of router indices (0-5) that should be ignored as obstacles
        """
        # Start with routers at endpoints (always ignore these)
        ignore = set()
        start_router = self._get_router_index_from_name(start_name)
        end_router = self._get_router_index_from_name(end_name)
        if start_router is not None:
            ignore.add(start_router)
        if end_router is not None:
            ignore.add(end_router)

        # White router index in column 2 - NEVER ignore this!
        white_idx = None
        if white_col2_row is not None:
            white_idx = cfg.get_router_index(2, white_col2_row)

        # ===== After BLUE delivery (2 blacks from column 2 picked up) =====
        if start_name == 'placement_blue':
            # White router is the remaining one in column 2
            # Ignore the two picked-up blacks in column 2
            for row in [1, 2, 3]:
                idx = cfg.get_router_index(2, row)
                if idx != white_idx and idx != start_router and idx != end_router:
                    ignore.add(idx)

        # ===== Column 1 pickup/delivery phase =====
        if ('router_1_' in start_name and 'placement_green' in end_name) or \
           ('router_1_' in start_name and 'placement_yellow' in end_name) or \
           start_name == 'placement_green':
            # 2 blacks from column 2 have been picked up
            # Ignore all column 2 routers except white
            for row in [1, 2, 3]:
                idx = cfg.get_router_index(2, row)
                if idx != white_idx and idx != start_router and idx != end_router:
                    ignore.add(idx)

        # ===== After YELLOW delivery (all 4 blacks picked up) =====
        if start_name == 'placement_yellow':
            # All 4 blacks picked up - ignore all routers except white in column 2
            # (Column 1 routers don't need explicit handling - they won't block the path)
            for row in [1, 2, 3]:
                idx = cfg.get_router_index(2, row)
                if idx != white_idx:
                    ignore.add(idx)

        return ignore

    def get_trajectory(self, start_waypoint: str, end_waypoint: str,
                      white_col2_row: Optional[int] = None) -> Optional[Trajectory]:
        """
        Get pre-computed trajectory between two waypoints

        Args:
            start_waypoint: Starting waypoint name
            end_waypoint: Ending waypoint name
            white_col2_row: Row (1, 2, or 3) in column 2 with white router, or None

        Returns:
            Trajectory or None if not found
        """
        # First try with white router specified
        key_with_white = (start_waypoint, end_waypoint, white_col2_row)
        if key_with_white in self.trajectories:
            return self.trajectories[key_with_white]

        # Fall back to trajectory without white router dependency
        key_without_white = (start_waypoint, end_waypoint, None)
        return self.trajectories.get(key_without_white)

    def save(self, filename: str):
        """Save library to file"""
        data = {
            'waypoints': self.waypoints,
            'trajectories': self.trajectories
        }

        with open(filename, 'wb') as f:
            pickle.dump(data, f)

        print(f"[LIBRARY] Saved to {filename}")
        print(f"  Waypoints: {len(self.waypoints)}")
        print(f"  Trajectories: {len(self.trajectories)}")

    @classmethod
    def load(cls, filename: str, field: WRO2019FieldImage) -> 'WRO2019TrajectoryLibrary':
        """Load library from file"""
        import sys
        
        library = cls(field)

        # Handle pickle compatibility: when library was built as __main__,
        # WaypointInfo was pickled as __main__.WaypointInfo
        # Make it available in __main__ namespace for unpickling
        if '__main__' in sys.modules:
            sys.modules['__main__'].WaypointInfo = WaypointInfo

        with open(filename, 'rb') as f:
            data = pickle.load(f)

        library.waypoints = data['waypoints']
        library.trajectories = data['trajectories']

        return library


# ============================================================================
# BUILDING THE LIBRARY
# ============================================================================

if __name__ == "__main__":
    print("=" * 80)
    print("WRO 2019 Trajectory Library Builder")
    print("Decision Tree Logic with Adaptive Column 1 Scanning")
    print("=" * 80)

    # Load field
    field = WRO2019FieldImage()

    # Create library
    library = WRO2019TrajectoryLibrary(field)

    # Build all trajectories
    num_computed = library.build_library(verbose=True)

    # Save library
    library.save('data/wro2019_trajectory_library.pkl')

    print("\n" + "=" * 80)
    print("Library build complete!")
    print("=" * 80)