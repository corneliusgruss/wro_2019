"""
WRO 2019 Game Logic
State machine for executing the complete WRO 2019 Senior challenge

DECISION TREE LOGIC:
- Column 2 (East): Always scan top-to-bottom (2,1) → (2,2) → (2,3)
- Track where white router is found in column 2
- Column 1 (West): Scan order depends on white router position:
  - White at (2,1) or (2,2): scan forward (1,1) → (1,2) → (1,3)
  - White at (2,3): scan reverse (1,3) → (1,2) → (1,1)
  This avoids white router obstacle by using free space from picked-up black routers

FIXED DELIVERY LOGIC:
Delivery destinations follow a fixed pattern based on pickup order:
- 1st black router picked up → RED
- 2nd black router picked up → BLUE
- 3rd black router picked up → GREEN
- 4th black router picked up → YELLOW

Uses (col,row) notation throughout:
- Column 1 (West): (1,1), (1,2), (1,3)
- Column 2 (East): (2,1), (2,2), (2,3)
"""

import numpy as np
import random
from enum import Enum, auto
from typing import Tuple, Optional, Dict, List, Set
from dataclasses import dataclass

from src.game import game_config as cfg
from src.game.field_image import WRO2019FieldImage
from src.config import GAME_TIMING_CONFIG


# ============================================================================
# DECISION TREE ROUTER SCANNING
# ============================================================================

class RouterScanner:
    """
    Optimized router scanning using (column, row) notation

    Strategy:
    1. Column 2 (East): Scan until 2 blacks picked up, then skip to Column 1
       - Each column has exactly 2 blacks + 1 white (known rule)
       - After picking up 2 blacks, the 3rd MUST be white → skip it
    2. Track white router position (inferred or observed)
    3. Column 1 (West): Choose scan order based on white router position:
       - White at (2,1) or (2,2): scan forward (1,1) → (1,2) → (1,3)
       - White at (2,3): scan reverse (1,3) → (1,2) → (1,1)
       This avoids the white router obstacle by using free space from picked-up routers

    Router Layout (using new col,row notation):
        Column 1 (West)     Column 2 (East)
        Row 1 (top):    (1,1)           (2,1)
        Row 2 (middle): (1,2)           (2,2)
        Row 3 (bottom): (1,3)           (2,3)
    """

    def __init__(self, router_colors: List[bool]):
        """
        Args:
            router_colors: List of 6 bools (True=black, False=white)
                          Indexed by cfg.get_router_index(col, row)
        """
        self.router_colors = router_colors
        self.scanned_routers = set()  # Set of (col,row) tuples we've scanned
        self.picked_up_routers_col2 = []  # Track blacks picked up from column 2
        self.picked_up_routers_col1 = []  # Track blacks picked up from column 1
        self.white_router_col2 = None  # Where the white router is in column 2 (observed or inferred)
        self.current_phase = 'column_2'  # 'column_2' or 'column_1'

    def _get_color(self, col: int, row: int) -> bool:
        """Get router color by (col,row) position. Returns True=black, False=white."""
        from src.game.game_config import get_router_index
        idx = get_router_index(col, row)
        return self.router_colors[idx]

    def register_pickup(self, router: Tuple[int, int]):
        """
        Register that a black router was picked up

        Args:
            router: (col,row) tuple of router that was picked up
        """
        col, row = router
        if col == 2:
            self.picked_up_routers_col2.append(router)
            # After picking up 2 blacks from column 2, infer white position
            if len(self.picked_up_routers_col2) == 2 and self.white_router_col2 is None:
                # Find which router in column 2 we haven't picked up
                all_col2 = [(2, 1), (2, 2), (2, 3)]
                remaining = [r for r in all_col2 if r not in self.picked_up_routers_col2]
                if remaining:
                    self.white_router_col2 = remaining[0]
                    print(f"[SCANNER] Inferred white router at {self.white_router_col2} (picked up 2 blacks from column 2)")
        elif col == 1:
            self.picked_up_routers_col1.append(router)

    def get_next_router_to_visit(self, current_router: Optional[Tuple[int, int]] = None) -> Optional[Tuple[int, int]]:
        """
        Get the next router (col,row) to visit using optimized decision tree logic

        Args:
            current_router: Current router (col,row) tuple (None if starting)

        Returns:
            Next router (col,row) tuple to visit, or None if done
        """
        # Start with router (2,1) - top of column 2
        if current_router is None:
            return (2, 1)

        # Mark current as scanned
        self.scanned_routers.add(current_router)
        col, row = current_router

        # Check if current router is white (track for column 1 decision)
        if col == 2 and not self._get_color(col, row):
            self.white_router_col2 = (col, row)
            print(f"[SCANNER] Observed white router at {self.white_router_col2}")

        # ===== COLUMN 2 LOGIC (scan until 2 blacks picked up) =====
        if self.current_phase == 'column_2':
            # Check if we've picked up 2 blacks from column 2
            if len(self.picked_up_routers_col2) >= 2:
                # Done with column 2, jump to column 1
                self.current_phase = 'column_1'
                print(f"[SCANNER] Picked up 2 blacks from column 2, transitioning to column 1")

                # Decision: where to start column 1?
                if self.white_router_col2 in [(2, 1), (2, 2)]:
                    # White router at top/middle - scan column 1 forward
                    print(f"[SCANNER] White at {self.white_router_col2}, scanning column 1 FORWARD: (1,1)→(1,2)→(1,3)")
                    return (1, 1)
                else:
                    # White router at (2,3) - scan column 1 reverse to use free space
                    print(f"[SCANNER] White at {self.white_router_col2}, scanning column 1 REVERSE: (1,3)→(1,2)→(1,1)")
                    return (1, 3)

            # Continue scanning column 2 top-to-bottom
            if current_router == (2, 1):
                return (2, 2)
            elif current_router == (2, 2):
                return (2, 3)
            elif current_router == (2, 3):
                # Shouldn't reach here if logic is correct (should have 2 blacks by now)
                # But handle it anyway
                self.current_phase = 'column_1'
                if self.white_router_col2 in [(2, 1), (2, 2)]:
                    return (1, 1)
                else:
                    return (1, 3)

        # ===== COLUMN 1 LOGIC (scan until 2 blacks picked up) =====
        if self.current_phase == 'column_1':
            # Check if we've picked up 2 blacks from column 1
            if len(self.picked_up_routers_col1) >= 2:
                # All 4 blacks picked up, done!
                print(f"[SCANNER] Picked up 2 blacks from column 1, all routers complete")
                return None

            # Continue scanning based on chosen order
            if self.white_router_col2 in [(2, 1), (2, 2)]:
                # Forward order: (1,1) → (1,2) → (1,3)
                if current_router == (1, 1):
                    return (1, 2)
                elif current_router == (1, 2):
                    return (1, 3)
                elif current_router == (1, 3):
                    return None  # Done (shouldn't reach here)
            else:
                # Reverse order: (1,3) → (1,2) → (1,1)
                if current_router == (1, 3):
                    return (1, 2)
                elif current_router == (1, 2):
                    return (1, 1)
                elif current_router == (1, 1):
                    return None  # Done (shouldn't reach here)

        return None

    def should_pickup_router(self, router: Tuple[int, int]) -> bool:
        """
        Determine if we should pick up this router (is it black?)

        Args:
            router: (col,row) tuple

        Returns:
            True if router is black (should pickup), False if white
        """
        col, row = router
        return self._get_color(col, row)

    def get_visit_sequence(self) -> List[Tuple[int, int]]:
        """
        Get the complete sequence of routers that will be visited

        Returns:
            List of (col,row) tuples in visit order
        """
        sequence = []
        # Create a temporary scanner to not mess with the main one's state
        temp_scanner = RouterScanner(self.router_colors)
        next_router = temp_scanner.get_next_router_to_visit(None)
        while next_router is not None:
            sequence.append(next_router)
            next_router = temp_scanner.get_next_router_to_visit(next_router)
        return sequence


# ============================================================================
# GAME STATES
# ============================================================================

class GameState(Enum):
    """States for the WRO 2019 game state machine"""
    INIT = auto()
    SCAN_BLOCKS = auto()
    NAVIGATE_TO_ROUTER = auto()
    SCAN_ROUTER = auto()
    PICKUP_ROUTER = auto()
    DELIVER_ROUTER = auto()
    PLACE_CABLES = auto()
    RETURN_HOME = auto()
    COMPLETE = auto()


# ============================================================================
# GAME CONFIGURATION
# ============================================================================

@dataclass
class GameConfiguration:
    """Configuration for one WRO 2019 game run"""
    # Router colors: True = black (new), False = white (old)
    router_colors: List[bool]  # 6 routers, indices match obstacles.ROUTER_POSITIONS_PX

    # Block positions: dict mapping block scan position (0-3) to district color
    block_positions: Dict[int, str]  # {0: 'red', 1: 'green', ...}

    # Derived: orientation required for each district
    district_orientations: Dict[str, str]  # {'red': 'east', ...}


def generate_random_configuration() -> GameConfiguration:
    """
    Generate a random valid WRO 2019 game configuration

    Rules:
    - Each column must have exactly 2 black + 1 white router
    - All 4 orientations used exactly once across districts
    - Block positions determine district orientations
    """
    # Generate router colors (2 black, 1 white per column)
    # Column 1: indices 0, 1, 2
    # Column 2: indices 3, 4, 5
    router_colors = [False] * 6

    for col_start in [0, 3]:
        # Randomly pick 2 positions to be black in this column
        black_indices = random.sample([col_start, col_start + 1, col_start + 2], 2)
        for idx in black_indices:
            router_colors[idx] = True

    # Generate random block positions
    # Each block position shows one orientation, all 4 must be used
    orientations = list(cfg.ORIENTATIONS.keys())
    random.shuffle(orientations)

    # Map block positions (0-3) to orientations, then to district colors
    block_to_orientation = {i: orientations[i] for i in range(4)}

    # Shuffle districts
    districts = cfg.DISTRICTS.copy()
    random.shuffle(districts)

    # Assign districts to block positions
    block_positions = {i: districts[i] for i in range(4)}

    # Create district -> orientation mapping
    district_orientations = {}
    for block_pos, district in block_positions.items():
        orientation = block_to_orientation[block_pos]
        district_orientations[district] = orientation

    return GameConfiguration(
        router_colors=router_colors,
        block_positions=block_positions,
        district_orientations=district_orientations
    )


# ============================================================================
# GAME STATE MACHINE
# ============================================================================

class WRO2019Game:
    """WRO 2019 game state machine"""

    def __init__(self, field: WRO2019FieldImage, config: Optional[GameConfiguration] = None):
        """
        Initialize game

        Args:
            field: WRO2019FieldImage instance
            config: Game configuration (if None, generates random)
        """
        self.field = field
        self.game_config = cfg.GameConfig(field=self.field)
        self.config = config if config is not None else generate_random_configuration()

        # Initialize RouterScanner with decision tree logic
        self.scanner = RouterScanner(self.config.router_colors)

        # State tracking (using col,row notation)
        self.state = GameState.INIT
        self.current_router = None  # Current router as (col,row) tuple
        self.current_district = None
        self.routers_delivered = []  # List of ((col,row), district) tuples

        # Router pickup state (game owns this state, not obstacles module)
        self.picked_up_routers: Set[int] = set()

        # Timers
        self.state_timer = 0.0

    def mark_router_picked_up(self, router_index: int):
        """
        Mark a router as picked up (removed from collision map).

        Args:
            router_index: Index of router (0-5) in ROUTER_POSITIONS_PX.

        Raises:
            ValueError: If router_index is out of range.
        """
        from src.game.routers import validate_router_index
        validate_router_index(router_index)
        self.picked_up_routers.add(router_index)

    def is_router_picked_up(self, router_index: int) -> bool:
        """
        Check if a router has been picked up.

        Args:
            router_index: Index of router (0-5) in ROUTER_POSITIONS_PX.

        Returns:
            True if router has been picked up, False otherwise.
        """
        return router_index in self.picked_up_routers

    def get_picked_up_routers(self) -> Set[int]:
        """
        Get the set of picked up router indices.

        Returns:
            Set of router indices that have been picked up.
        """
        return self.picked_up_routers.copy()

    def get_current_target_waypoint_name(self) -> Optional[str]:
        """
        Get the name of the current target waypoint based on the game state.
        Returns None if the robot should wait.
        """
        if self.state == GameState.INIT:
            # The game starts, next goal is to scan blocks.
            return 'block_scan'

        elif self.state == GameState.SCAN_BLOCKS:
            # The robot is currently on its way to, or at, the block scan location.
            return self.game_config.block_scan.name

        elif self.state == GameState.NAVIGATE_TO_ROUTER:
            # The robot needs to go to the next router's scan position.
            if self.current_router is not None:
                col, row = self.current_router
                return f'router_{col}_{row}_scan'
            return None

        elif self.state == GameState.SCAN_ROUTER:
            # The robot is at a scan position and is "scanning". This is a wait state.
            return None

        elif self.state == GameState.PICKUP_ROUTER:
            # This state means the robot needs to move to and then wait at the pickup spot.
            if self.current_router is not None:
                col, row = self.current_router
                return f'router_{col}_{row}_pickup'
            return None

        elif self.state == GameState.DELIVER_ROUTER:
            # The robot has a router and needs to go to a placement zone.
            if self.current_district is not None:
                return f'placement_{self.current_district}'
            return None

        elif self.state in [GameState.PLACE_CABLES, GameState.RETURN_HOME]:
            # After all tasks, return to the home position.
            return 'home'

        elif self.state == GameState.COMPLETE:
            # The game is over.
            return None

        return None

    def update(self, robot_x: float, robot_y: float, robot_theta: float, dt: float) -> GameState:
        """
        Update game state machine

        Args:
            robot_x: Robot x position in meters
            robot_y: Robot y position in meters
            robot_theta: Robot heading in radians
            dt: Time step in seconds

        Returns:
            Current game state
        """
        self.state_timer += dt

        # The check for reaching a target is now handled by the main simulation loop.
        # The game logic's update is called *after* a trajectory is complete (i.e., target is reached)
        # or during a wait state.

        # State transitions
        if self.state == GameState.INIT:
            # The game starts, and the first action is to drive to the block scan area.
            # The game logic starts in INIT, and the simulation will call update once,
            # which transitions it to SCAN_BLOCKS.
            self.state = GameState.SCAN_BLOCKS
            self.state_timer = 0.0
            print(f"[GAME] State: SCAN_BLOCKS")

        elif self.state == GameState.SCAN_BLOCKS:
            # The robot has arrived at the scan location. We now enter a "wait" phase
            # to simulate the scanning action. After the timer expires, we move on.
            if self.state_timer >= GAME_TIMING_CONFIG['scan_color_time']:
                # Finished scanning blocks, start router processing with decision tree
                self.current_router = self.scanner.get_next_router_to_visit(None)
                self.state = GameState.NAVIGATE_TO_ROUTER
                self.state_timer = 0.0
                print(f"[GAME] State: NAVIGATE_TO_ROUTER (router {self.current_router})")

        elif self.state == GameState.NAVIGATE_TO_ROUTER:
            # The robot has arrived at a router scan position. Transition to scanning.
            self.state = GameState.SCAN_ROUTER
            self.state_timer = 0.0
            print(f"[GAME] State: SCAN_ROUTER (router {self.current_router})")

        elif self.state == GameState.SCAN_ROUTER:
            if self.state_timer >= GAME_TIMING_CONFIG['scan_color_time']:
                # Finished scanning. Decide whether to pick up or move on.
                is_black = self.scanner.should_pickup_router(self.current_router)

                if is_black:
                    # Black router - next, we need to move to the pickup position.
                    self.state = GameState.PICKUP_ROUTER
                    self.state_timer = 0.0
                    print(f"[GAME] State: PICKUP_ROUTER (router {self.current_router} is BLACK)")
                else:
                    # White router - skip to the next router.
                    print(f"[GAME] Router {self.current_router} is WHITE - skipping")
                    self._advance_to_next_router()

        elif self.state == GameState.PICKUP_ROUTER:
            # The robot has arrived at the pickup location. Wait for the pickup action.
            if self.state_timer >= GAME_TIMING_CONFIG['pickup_router_time']:
                # Picked up router - remove from obstacle map
                col, row = self.current_router
                router_index = cfg.get_router_index(col, row)
                self.mark_router_picked_up(router_index)
                print(f"[GAME] Picked up router {self.current_router}")

                # Register pickup with scanner (for smart routing)
                self.scanner.register_pickup(self.current_router)

                # Determine which district to deliver to
                self.current_district = self._get_delivery_district()
                print(f"[GAME] Delivering to {self.current_district} district")

                self.state = GameState.DELIVER_ROUTER
                self.state_timer = 0.0
                print(f"[GAME] State: DELIVER_ROUTER")

        elif self.state == GameState.DELIVER_ROUTER:
            # The robot has arrived at a delivery location.
            self.routers_delivered.append(
                (self.current_router, self.current_district)
            )
            print(f"[GAME] Delivered router {self.current_router} to {self.current_district}")

            # Check if all routers delivered
            if len(self.routers_delivered) >= 4:
                # All routers delivered, place cables (simplified to RETURN_HOME)
                self.state = GameState.RETURN_HOME
                self.state_timer = 0.0
                print(f"[GAME] State: RETURN_HOME")
            else:
                # More routers to deliver, find the next one.
                self._advance_to_next_router()

        elif self.state == GameState.PLACE_CABLES:
            # This state is currently skipped and transitions directly to RETURN_HOME
            self.state = GameState.RETURN_HOME
            self.state_timer = 0.0
            print(f"[GAME] State: RETURN_HOME")

        elif self.state == GameState.RETURN_HOME:
            # The robot has arrived at the home position.
            self.state = GameState.COMPLETE
            self.state_timer = 0.0
            print(f"[GAME] State: COMPLETE")
            print(f"[GAME] Mission completed! Delivered {len(self.routers_delivered)} routers")

        elif self.state == GameState.COMPLETE:
            # Stay in complete state
            pass

        return self.state

    def _advance_to_next_router(self):
        """Advance to next router using scanner's decision tree"""
        next_router = self.scanner.get_next_router_to_visit(self.current_router)

        if next_router is not None:
            self.current_router = next_router
            self.state = GameState.NAVIGATE_TO_ROUTER
            self.state_timer = 0.0
            print(f"[GAME] State: NAVIGATE_TO_ROUTER (router {self.current_router})")
        else:
            # No more routers - should not happen if logic is correct
            print("[GAME] ERROR: No more routers but not all delivered!")
            self.state = GameState.PLACE_CABLES
            self.state_timer = 0.0

    def _get_delivery_district(self) -> str:
        """
        Determine which district to deliver current router to using FIXED DELIVERY LOGIC

        FIXED PATTERN based on field positions and scanning order:
        - We scan Column 2 first (routers 5,4,3), then Column 1 (routers 2,1,0)
        - Column 2 (East): 1st black → RED, 2nd black → BLUE
        - Column 1 (West): 1st black → GREEN, 2nd black → YELLOW

        Since RouterScanner processes columns in order (Column 2 then Column 1),
        the delivery order is naturally: RED, BLUE, GREEN, YELLOW
        """
        # Fixed delivery order based on scanning sequence
        # 1st pickup (from Column 2) → RED
        # 2nd pickup (from Column 2) → BLUE
        # 3rd pickup (from Column 1) → GREEN
        # 4th pickup (from Column 1) → YELLOW
        delivery_order = ['red', 'blue', 'green', 'yellow']

        if len(self.routers_delivered) < 4:
            return delivery_order[len(self.routers_delivered)]

        # Fallback (should never reach here)
        return 'red'

    def get_state_name(self) -> str:
        """Get human-readable state name"""
        return self.state.name

    def is_complete(self) -> bool:
        """Check if mission is complete"""
        return self.state == GameState.COMPLETE

    def get_progress_string(self) -> str:
        """Get progress string for display"""
        if self.state == GameState.COMPLETE:
            return f"COMPLETE - {len(self.routers_delivered)}/4 routers delivered"
        elif self.state in [GameState.NAVIGATE_TO_ROUTER, GameState.SCAN_ROUTER,
                           GameState.PICKUP_ROUTER, GameState.DELIVER_ROUTER]:
            return f"{self.state.name} - Router {self.current_router} - {len(self.routers_delivered)}/4 delivered"
        else:
            return f"{self.state.name} - {len(self.routers_delivered)}/4 routers delivered"


# ============================================================================
# TESTING
# ============================================================================

if __name__ == "__main__":
    from src.game.field_image import WRO2019FieldImage

    print("=" * 80)
    print("TESTING DECISION TREE ROUTER SCANNER")
    print("=" * 80)

    # Test configurations with new (col,row) notation
    # Router mapping: (1,1)=idx2, (1,2)=idx1, (1,3)=idx0, (2,1)=idx5, (2,2)=idx4, (2,3)=idx3
    # Rule: Each column must have exactly 2 BLACK + 1 WHITE
    test_configs = [
        # (router_colors, expected_sequence, description)
        # Indices: [0=(1,3), 1=(1,2), 2=(1,1), 3=(2,3), 4=(2,2), 5=(2,1)]

        # White at (2,1) - scan col 1 forward
        ([False, True, True, True, True, False], [(2,1), (2,2), (2,3), (1,1), (1,2), (1,3)],
         "White at (2,1) → Col 1 forward: (1,1)→(1,2)→(1,3)"),

        # White at (2,2) - scan col 1 forward
        ([True, True, False, True, False, True], [(2,1), (2,2), (2,3), (1,1), (1,2), (1,3)],
         "White at (2,2) → Col 1 forward: (1,1)→(1,2)→(1,3)"),

        # White at (2,3) - scan col 1 reverse
        ([False, True, True, False, True, True], [(2,1), (2,2), (2,3), (1,3), (1,2), (1,1)],
         "White at (2,3) → Col 1 reverse: (1,3)→(1,2)→(1,1)"),

        # White at (2,3) with different col 1 colors - scan col 1 reverse
        ([True, False, True, False, True, True], [(2,1), (2,2), (2,3), (1,3), (1,2), (1,1)],
         "White at (2,3) alt → Col 1 reverse: (1,3)→(1,2)→(1,1)"),
    ]

    for i, (colors, expected, desc) in enumerate(test_configs):
        print(f"\nTest {i+1}: {desc}")
        # Map indices to (col,row) for display
        col1_row1 = ['W','B'][colors[cfg.get_router_index(1,1)]]
        col1_row2 = ['W','B'][colors[cfg.get_router_index(1,2)]]
        col1_row3 = ['W','B'][colors[cfg.get_router_index(1,3)]]
        col2_row1 = ['W','B'][colors[cfg.get_router_index(2,1)]]
        col2_row2 = ['W','B'][colors[cfg.get_router_index(2,2)]]
        col2_row3 = ['W','B'][colors[cfg.get_router_index(2,3)]]

        print(f"  Column 1: (1,1)={col1_row1} (1,2)={col1_row2} (1,3)={col1_row3}")
        print(f"  Column 2: (2,1)={col2_row1} (2,2)={col2_row2} (2,3)={col2_row3}")

        scanner = RouterScanner(colors)
        sequence = scanner.get_visit_sequence()

        print(f"  Expected sequence: {expected}")
        print(f"  Actual sequence:   {sequence}")

        if sequence == expected:
            print(f"  ✓ PASS")
        else:
            print(f"  ✗ FAIL - sequences don't match!")

        # Show which routers will be picked up
        pickups = [router for router in sequence if scanner.should_pickup_router(router)]
        print(f"  Routers to pickup: {pickups} (should be exactly 4)")
        assert len(pickups) == 4, f"Should pickup exactly 4 routers, got {len(pickups)}"
    
    print("\n" + "=" * 80)
    print("TESTING GAME CONFIGURATION GENERATION")
    print("=" * 80)
    
    for i in range(3):
        config = generate_random_configuration()
        print(f"\nConfiguration {i+1}:")
        print(f"  Router colors: {['BLACK' if c else 'WHITE' for c in config.router_colors]}")
        print(f"  Block positions: {config.block_positions}")
        print(f"  District orientations: {config.district_orientations}")

        # Verify constraints
        col1_black = sum(config.router_colors[0:3])
        col2_black = sum(config.router_colors[3:6])
        assert col1_black == 2, "Column 1 must have 2 black routers"
        assert col2_black == 2, "Column 2 must have 2 black routers"

        used_orientations = set(config.district_orientations.values())
        assert len(used_orientations) == 4, "All 4 orientations must be used"
        print("  ✓ Configuration valid")
        
        # Test smart scanner with this config
        scanner = RouterScanner(config.router_colors)
        sequence = scanner.get_visit_sequence()
        print(f"  Visit sequence: {sequence} ({len(sequence)} routers)")

    print("\n\nTesting game state machine...")
    field = WRO2019FieldImage()
    game = WRO2019Game(field)

    print(f"Initial state: {game.get_state_name()}")
    print(f"Configuration:")
    print(f"  Router colors: {['BLACK' if c else 'WHITE' for c in game.config.router_colors]}")
    print(f"  District orientations: {game.config.district_orientations}")

    # Simulate a few state updates
    robot_x, robot_y, robot_theta = 0.0, 0.0, 0.0

    for step in range(10):
        target = game.get_current_target_waypoint_name()
        if target:
            print(f"\nStep {step}: State={game.get_state_name()}, Target=({target})")
        else:
            print(f"\nStep {step}: State={game.get_state_name()}, Target=None")

        # Simulate robot moving instantly to target (for testing)
        if target:
            robot_x, robot_y, robot_theta = target

        game.update(robot_x, robot_y, robot_theta, dt=0.1)

    print(f"\nFinal state: {game.get_state_name()}")
    print(f"Progress: {game.get_progress_string()}")
