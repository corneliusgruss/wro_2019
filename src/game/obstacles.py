"""
Obstacle management for WRO 2019 field
Handles static obstacles (barriers, cables) and collision detection.
Router definitions moved to routers.py for clean separation.
"""

import numpy as np
from typing import List, Set, Optional, Tuple
from dataclasses import dataclass


# ============================================================================
# OBSTACLE DEFINITIONS
# ============================================================================

@dataclass
class LineSegment:
    """Line segment obstacle (for sharp barrier edges)"""
    x1: float  # start x (meters)
    y1: float  # start y (meters)
    x2: float  # end x (meters)
    y2: float  # end y (meters)

    def length(self) -> float:
        """Get length of line segment"""
        return np.sqrt((self.x2 - self.x1)**2 + (self.y2 - self.y1)**2)


# All dimensions in meters
CABLE_RADIUS = 0.02    # Radius of the cable bundle


# ============================================================================
# STATIC OBSTACLE POSITIONS
# ============================================================================

# Cable positions in pixels (to be added when needed)
CABLE_POSITIONS_PX = [
    # TODO: Add cable positions if needed
]


# ============================================================================
# OBSTACLE QUERIES
# ============================================================================

def get_obstacles(field,
                  picked_up_routers: Optional[Set[int]] = None,
                  ignore_router_indices: Optional[Set[int]] = None):
    """
    Get a list of all active circular obstacles on the field.
    This includes routers that have not been picked up.
    Barriers are handled separately as line segments for precision.

    Args:
        field: WRO2019FieldImage instance for coordinate conversion.
        picked_up_routers: Set of router indices that have been picked up.
        ignore_router_indices: Additional set of router indices to exclude from the obstacle list.

    Returns:
        A list of Circle objects representing obstacles.
    """
    from src.game.routers import get_active_routers

    # Get active routers (excludes picked up routers and ignored routers)
    router_circles = get_active_routers(
        field,
        picked_up_routers=picked_up_routers,
        ignore_indices=ignore_router_indices
    )

    # Barriers are not represented as circles anymore.
    # The trajectory optimizer should use `get_barrier_line_segments()` for sharp edges.

    return router_circles


# ============================================================================
# OBSTACLE CHECKING
# ============================================================================

def is_position_safe(field, x_m: float, y_m: float, robot_radius: float = 0.08,
                    picked_up_routers: Optional[Set[int]] = None) -> bool:
    """
    Check if a position is safe for the robot (no collisions)

    Args:
        field: WRO2019FieldImage instance
        x_m: x position in meters
        y_m: y position in meters
        robot_radius: robot radius in meters for collision checking
        picked_up_routers: Set of router indices that have been picked up

    Returns:
        True if position is safe, False if collision detected
    """
    # Check field boundaries
    if x_m < robot_radius or x_m > field.width - robot_radius:
        return False
    if y_m < robot_radius or y_m > field.height - robot_radius:
        return False

    # Check against barrier line segments
    if _is_near_line_segment_barriers(field, x_m, y_m, robot_radius):
        return False

    # Check against routers
    if _is_near_routers(field, x_m, y_m, robot_radius, picked_up_routers):
        return False

    # Check against cables
    if _is_near_cables(field, x_m, y_m, robot_radius):
        return False

    return True


def _is_near_line_segment_barriers(field, x_m: float, y_m: float, robot_radius: float) -> bool:
    """
    Check if position is too close to any barrier line segment.
    Calculates the minimum distance from a point (robot center) to each line segment.
    """
    segments = get_barrier_line_segments(field)
    robot_pos = np.array([x_m, y_m])
    min_dist_sq = robot_radius**2

    for seg in segments:
        p1 = np.array([seg.x1, seg.y1])
        p2 = np.array([seg.x2, seg.y2])

        line_vec = p2 - p1
        p_vec = robot_pos - p1
        line_len_sq = np.dot(line_vec, line_vec)

        if line_len_sq < 1e-9:  # Segment is a point
            dist_sq = np.dot(p_vec, p_vec)
        else:
            # Project robot_pos onto the line defined by the segment
            # t is the projection factor, clamped to [0, 1] to stay on the segment
            t = max(0, min(1, np.dot(p_vec, line_vec) / line_len_sq))
            
            # Closest point on the segment to the robot's center
            closest_point = p1 + t * line_vec
            
            # Calculate squared distance
            dist_sq = np.dot(robot_pos - closest_point, robot_pos - closest_point)

        if dist_sq < min_dist_sq:
            return True # Collision

    return False # No collision


def _is_near_routers(field, x_m: float, y_m: float, robot_radius: float,
                    picked_up_routers: Optional[Set[int]] = None) -> bool:
    """
    Check if position is too close to any router (skips picked-up routers).

    Args:
        field: WRO2019FieldImage instance for coordinate conversion.
        x_m: x position in meters.
        y_m: y position in meters.
        robot_radius: robot radius in meters for collision checking.
        picked_up_routers: Set of router indices that have been picked up.

    Returns:
        True if position is too close to any router, False otherwise.
    """
    from src.game.routers import is_near_router

    return is_near_router(field, x_m, y_m, robot_radius, picked_up_routers)


def _is_near_cables(field, x_m: float, y_m: float, robot_radius: float) -> bool:
    """Check if position is too close to any cable"""
    if not CABLE_POSITIONS_PX:
        return False  # No cables defined yet

    # Convert cable positions to meters
    cable_positions_m = [
        field.pixels_to_meters(px, py) for px, py in CABLE_POSITIONS_PX
    ]

    # Cable physical size + robot radius
    min_distance = CABLE_RADIUS + robot_radius

    for cable_x, cable_y in cable_positions_m:
        dist = np.sqrt((x_m - cable_x)**2 + (y_m - cable_y)**2)
        if dist < min_distance:
            return True

    return False


# ============================================================================
# HELPER FUNCTIONS
# ============================================================================

def get_cable_positions_meters(field) -> List[Tuple[float, float]]:
    """Get cable positions in meters"""
    return [field.pixels_to_meters(px, py) for px, py in CABLE_POSITIONS_PX]


def get_middle_barrier_rectangle(field):
    """
    Get the middle barrier as a rectangle defined by 4 line segments.
    Provides SHARP EDGES critical for precise navigation.

    Middle barrier (in pixels):
    - Top-left corner: (2880, 2290)
    - Width: 1800 px
    - Height: 1350 px

    Args:
        field: WRO2019FieldImage instance

    Returns:
        List of 4 LineSegment objects forming a rectangle
    """
    # Pixel coordinates
    top_left_px = (2880, 2290)
    width_px = 1800
    height_px = 1350

    # Calculate corners in pixels
    x1_px, y1_px = top_left_px
    x2_px = x1_px + width_px
    y2_px = y1_px - height_px

    # Convert to meters
    x1, y1 = field.pixels_to_meters(x1_px, y1_px)
    x2, y2 = field.pixels_to_meters(x2_px, y2_px)

    # Create 4 line segments (rectangle edges)
    segments = [
        LineSegment(x1, y1, x2, y1),  # Top edge
        LineSegment(x2, y1, x2, y2),  # Right edge
        LineSegment(x2, y2, x1, y2),  # Bottom edge
        LineSegment(x1, y2, x1, y1),  # Left edge
    ]

    return segments


def get_barrier_line_segments(field):
    """
    Get barrier line segments (middle barrier rectangle).
    Provides sharp edges for precise navigation.

    Args:
        field: WRO2019FieldImage instance

    Returns:
        List of LineSegment objects
    """
    return get_middle_barrier_rectangle(field)


# ============================================================================
# TESTING
# ============================================================================

if __name__ == "__main__":
    from field_image import WRO2019FieldImage
    from src.game.routers import get_router_positions_meters
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle
    from matplotlib.lines import Line2D

    print("Loading field...")
    field = WRO2019FieldImage()

    print("\nTesting obstacle detection...")
    test_positions = [
        (0.5, 0.5, "Near router"),
        (0.85, 0.43, "between routers"),
        (0.186, 0.38, "inside router"),
        (1.5, 0.8, "Green district"),
    ]

    # Test with no routers picked up
    picked_up = set()
    for x, y, desc in test_positions:
        safe = is_position_safe(field, x, y, robot_radius=0.08, picked_up_routers=picked_up)
        print(f"{desc:20} ({x:.2f}, {y:.2f}): {'SAFE ✓' if safe else 'BLOCKED ✗'}")

    # Visualize
    print("\nCreating visualization...")
    fig, ax = plt.subplots(figsize=(16, 8))
    field.visualize(ax)

    # Draw middle barrier rectangle (line segments)
    barrier_segments = get_barrier_line_segments(field)
    print(f"\nMiddle Barrier Rectangle ({len(barrier_segments)} line segments):")
    for i, seg in enumerate(barrier_segments):
        print(f"  Segment {i+1}: ({seg.x1:.3f}, {seg.y1:.3f}) → ({seg.x2:.3f}, {seg.y2:.3f})")
        # Draw line segment
        ax.plot([seg.x1, seg.x2], [seg.y1, seg.y2],
               color='red', linewidth=3, alpha=0.8, zorder=15)

    # Draw routers (from routers module)
    router_positions_m = get_router_positions_meters(field)
    for i, (x, y) in enumerate(router_positions_m):
        circle = Circle((x, y), 0.04, color='blue', alpha=0.6, zorder=20)
        ax.add_patch(circle)
        ax.text(x, y + 0.06, f'R{i+1}', ha='center', fontsize=9,
               bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

    # Draw test positions
    for x, y, desc in test_positions:
        safe = is_position_safe(field, x, y, robot_radius=0.08, picked_up_routers=picked_up)
        color = 'green' if safe else 'red'
        marker = 'o' if safe else 'x'
        ax.plot(x, y, marker, color=color, markersize=12,
                markeredgewidth=2, markeredgecolor='white')
        ax.text(x, y - 0.05, desc, ha='center', fontsize=8,
               bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

    # Add legend
    legend_elements = [
        Line2D([0], [0], color='red', linewidth=3, label='Middle Barrier (sharp edges)'),
        Line2D([0], [0], marker='o', color='w', markerfacecolor='blue',
               markersize=10, alpha=0.6, label='Routers'),
    ]
    ax.legend(handles=legend_elements, loc='upper left')

    ax.set_title('WRO 2019 Field - Obstacles with Sharp Middle Barrier')
    plt.tight_layout()
    plt.savefig('obstacles_test.png', dpi=150, bbox_inches='tight')
    print("\nSaved visualization to 'obstacles_test.png'")

    plt.show()
