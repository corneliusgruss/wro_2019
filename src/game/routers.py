"""
Router management for WRO 2019 challenge
Routers are game objects that the robot must scan, pick up, and deliver.
This module contains static router definitions and helper functions.
State management (which routers have been picked up) is handled by WRO2019Game.
"""

from typing import List, Tuple, Set, Optional
from dataclasses import dataclass


# ============================================================================
# ROUTER CONSTANTS
# ============================================================================

# Physical radius of a router (2.5cm)
ROUTER_RADIUS = 0.025

# Router positions in pixels (from field image)
# Indexed 0-5: (0,1,2) are column 1, (3,4,5) are column 2
ROUTER_POSITIONS_PX = [
    (526, 1077),   # Router 0 - Column 1, Row 1
    (526, 1620),   # Router 1 - Column 1, Row 2
    (526, 2160),   # Router 2 - Column 1, Row 3
    (1600, 1077),  # Router 3 - Column 2, Row 1
    (1600, 1620),  # Router 4 - Column 2, Row 2
    (1600, 2160),  # Router 5 - Column 2, Row 3
]


# ============================================================================
# DATA STRUCTURES
# ============================================================================

@dataclass
class Circle:
    """Circular obstacle representation (used for collision detection)"""
    x: float      # center x (meters)
    y: float      # center y (meters)
    radius: float # radius (meters)


# ============================================================================
# HELPER FUNCTIONS
# ============================================================================

def get_router_positions_meters(field) -> List[Tuple[float, float]]:
    """
    Get router positions in meters.

    Args:
        field: WRO2019FieldImage instance for coordinate conversion.

    Returns:
        List of (x, y) tuples in meters.
    """
    return [field.pixels_to_meters(px, py) for px, py in ROUTER_POSITIONS_PX]


def get_router_circles(field, picked_up_routers: Optional[Set[int]] = None) -> List[Circle]:
    """
    Get circular representations of routers for collision detection.
    Only returns routers that have not been picked up.

    Args:
        field: WRO2019FieldImage instance for coordinate conversion.
        picked_up_routers: Set of router indices that have been picked up.

    Returns:
        List of Circle objects representing active (not picked up) routers.
    """
    picked_up_routers = picked_up_routers or set()
    router_positions_m = get_router_positions_meters(field)

    circles = []
    for i, (x, y) in enumerate(router_positions_m):
        if i not in picked_up_routers:
            circles.append(Circle(x, y, ROUTER_RADIUS))

    return circles


def get_active_routers(field,
                      picked_up_routers: Optional[Set[int]] = None,
                      ignore_indices: Optional[Set[int]] = None) -> List[Circle]:
    """
    Get circular representations of active routers for collision detection.
    Excludes both picked-up routers and explicitly ignored routers.

    This is the primary function used by trajectory planners.

    Args:
        field: WRO2019FieldImage instance for coordinate conversion.
        picked_up_routers: Set of router indices that have been picked up.
        ignore_indices: Additional set of router indices to exclude (e.g., target router).

    Returns:
        List of Circle objects representing active routers.
    """
    picked_up_routers = picked_up_routers or set()
    ignore_indices = ignore_indices or set()

    # Combine both sets of routers to ignore
    all_ignored = picked_up_routers | ignore_indices

    router_positions_m = get_router_positions_meters(field)
    circles = []

    for i, (x, y) in enumerate(router_positions_m):
        if i not in all_ignored:
            circles.append(Circle(x, y, ROUTER_RADIUS))

    return circles


def is_near_router(field, x_m: float, y_m: float, robot_radius: float,
                   picked_up_routers: Optional[Set[int]] = None) -> bool:
    """
    Check if a position is too close to any active router.

    Args:
        field: WRO2019FieldImage instance for coordinate conversion.
        x_m: x position in meters.
        y_m: y position in meters.
        robot_radius: robot radius in meters for collision checking.
        picked_up_routers: Set of router indices that have been picked up.

    Returns:
        True if position is too close to any router, False otherwise.
    """
    import numpy as np

    picked_up_routers = picked_up_routers or set()
    min_distance = ROUTER_RADIUS + robot_radius

    for i, (px, py) in enumerate(ROUTER_POSITIONS_PX):
        # Skip routers that have been picked up
        if i in picked_up_routers:
            continue

        # Convert router position to meters
        router_x, router_y = field.pixels_to_meters(px, py)

        # Check distance
        dist = np.sqrt((x_m - router_x)**2 + (y_m - router_y)**2)
        if dist < min_distance:
            return True

    return False


# ============================================================================
# VALIDATION
# ============================================================================

def validate_router_index(router_index: int):
    """
    Validate that a router index is in the valid range.

    Args:
        router_index: Index to validate (0-5).

    Raises:
        ValueError: If index is out of range.
    """
    if not (0 <= router_index < len(ROUTER_POSITIONS_PX)):
        raise ValueError(
            f"Invalid router index: {router_index}. "
            f"Must be in range [0, {len(ROUTER_POSITIONS_PX)-1}]"
        )
