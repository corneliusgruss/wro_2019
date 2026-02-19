"""
WRO 2019 Game Configuration
Waypoint positions, orientations, and game constants
Uses dataclasses for clean waypoint management
"""

import numpy as np
from typing import List, Dict, Optional, Final
from dataclasses import dataclass, field as dc_field
from src.game.field_image import WRO2019FieldImage


# ============================================================================
# DATACLASS DEFINITIONS
# ============================================================================

@dataclass
class Waypoint:
    """
    Represents a waypoint with position and orientation
    """
    name: str
    x: float  # meters
    y: float  # meters
    theta: float  # radians (heading angle)
    waypoint_type: str = "generic"  # 'scan', 'pickup', 'placement', 'start', etc.
    
    def to_robot_state(self):
        from common.robot_state import RobotState
        return RobotState(self.x, self.y, self.theta)
    
    def __repr__(self):
        return f"Waypoint({self.name}, x={self.x:.3f}m, y={self.y:.3f}m, θ={np.degrees(self.theta):.1f}°)"
    
    def as_tuple(self):
        """Return (x, y, theta) tuple for compatibility"""
        return (self.x, self.y, self.theta)


@dataclass
class RouterWaypoints:
    """Waypoints for a single router: scan and pickup positions"""
    index: str  # Router index as "col_row" (e.g., "1_1", "2_3")
    scan: Waypoint  # Position to scan router color
    pickup: Waypoint  # Position to pick up router

    def __repr__(self):
        return f"RouterWaypoints({self.index})"


@dataclass
class Orientation:
    """Router orientation mapping"""
    name: str
    angle: float  # In radians
    
    def __repr__(self):
        return f"{self.name.capitalize()}({np.degrees(self.angle):.0f}°)"


# ============================================================================
# GAME CONFIGURATION CLASS
# ============================================================================

@dataclass
class GameConfig:
    """
    Complete game configuration with all waypoints
    Initialized from a field instance to convert coordinates
    """
    field: Final[WRO2019FieldImage]
    # Waypoints
    block_scan: Waypoint = None
    router_waypoints: List[RouterWaypoints] = dc_field(default_factory=list)
    placement_waypoints: Dict[str, Waypoint] = dc_field(default_factory=dict)
    
    # Constants
    districts: List[str] = dc_field(default_factory=lambda: ['red', 'green', 'yellow', 'blue'])
    orientations: Dict[str, Orientation] = dc_field(default_factory=dict)
    
    # Processing order for routers (visit order)
    router_processing_order: List[int] = dc_field(default_factory=lambda: [5, 4, 3, 2, 1, 0])
    
    # Block position to orientation mapping (0=north, 1=east, 2=south, 3=west)
    block_position_to_orientation: Dict[int, str] = dc_field(default_factory=lambda: {
        0: 'north',
        1: 'east', 
        2: 'south',
        3: 'west'
    })
    
    def __post_init__(self):
        """Initialize orientations if not provided"""
        if not self.orientations:
            self.orientations = {
                'north': Orientation('north', np.pi / 2),
                'south': Orientation('south', -np.pi / 2),
                'east': Orientation('east', 0.0),
                'west': Orientation('west', np.pi),
            }
        self._initialize_waypoints()

    def _initialize_waypoints(self):
        # Block scan position (near the right wall)
        # Moved slightly left to avoid collision with barrier approximation
        block_scan_px = (6245, 2040)
        block_scan_x, block_scan_y = self.field.pixels_to_meters(*block_scan_px)
        self.block_scan = Waypoint(
            name="block_scan",
            x=block_scan_x,
            y=block_scan_y, 
            theta=np.pi / 2,  # Facing north
            waypoint_type="scan"
        )
        
        # Router waypoints (scan + pickup for each router)
        # NEW NAMING: (column, row) where column 1 is west, column 2 is east
        # row 1 is top (north), row 2 is middle, row 3 is bottom (south)
        router_positions = {
            (1, 1): (526, 2160),   # Column 1, Row 1 (top-left)
            (1, 2): (526, 1620),   # Column 1, Row 2 (middle-left)
            (1, 3): (526, 1077),   # Column 1, Row 3 (bottom-left)
            (2, 1): (1600, 2160),  # Column 2, Row 1 (top-right)
            (2, 2): (1600, 1620),  # Column 2, Row 2 (middle-right)
            (2, 3): (1600, 1077),  # Column 2, Row 3 (bottom-right)
        }

        for (col, row), (router_px, router_py) in router_positions.items():
            router_x, router_y = self.field.pixels_to_meters(router_px, router_py)
            
            # Scan position: east of router, facing south
            scan_x = router_x + 0.075 + 0.04
            scan_y = router_y
            scan_waypoint = Waypoint(
                name=f"router_{col}_{row}_scan",
                x=scan_x,
                y=scan_y,
                theta=-np.pi / 2,  # Facing south
                waypoint_type="scan"
            )

            # Pickup position: directly at router, facing west (towards router)
            pickup_x = router_x + 0.075 + 0.03
            pickup_y = router_y
            pickup_waypoint = Waypoint(
                name=f"router_{col}_{row}_pickup",
                x=pickup_x,
                y=pickup_y,
                theta=np.pi,  # Facing west
                waypoint_type="pickup"
            )

            # Store with tuple key for easy access
            router_key = f"{col}_{row}"  # String key for RouterWaypoints
            self.router_waypoints.append(
                RouterWaypoints(index=router_key, scan=scan_waypoint, pickup=pickup_waypoint)
            )
        
        # Placement waypoints (one per district)
        placement_data = {
            'red': (2620, 2160, 0.0),           # East facing 
            'green': (4550, 2540, -np.pi / 2),   # South facing
            'yellow': (4550, 700, np.pi / 2),  # North facing
            'blue': (2620, 1080, 0.0),          # East facing
        }
        
        for district, (px, py, theta) in placement_data.items():
            place_x, place_y = self.field.pixels_to_meters(px, py)
            self.placement_waypoints[district] = Waypoint(
                name=f"placement_{district}",
                x=place_x,
                y=place_y,
                theta=theta,
                waypoint_type="placement"
            )
    
    def get_router_waypoint(self, col: int, row: int) -> RouterWaypoints:
        """Get waypoints for a specific router by column and row"""
        router_key = f"{col}_{row}"
        for router_wp in self.router_waypoints:
            if router_wp.index == router_key:
                return router_wp
        raise ValueError(f"Router not found at position ({col},{row})")
    
    def get_placement_waypoint(self, district: str) -> Waypoint:
        """Get placement waypoint for a district"""
        if district not in self.placement_waypoints:
            raise ValueError(f"Invalid district: {district}")
        return self.placement_waypoints[district]


# ============================================================================
# LEGACY CONSTANTS (for backward compatibility)
# ============================================================================

# Districts
DISTRICTS = ['red', 'green', 'yellow', 'blue']

# Orientations (legacy)
ORIENTATIONS = {
    'north': Orientation('north', np.pi / 2),
    'south': Orientation('south', -np.pi / 2),
    'east': Orientation('east', 0.0),
    'west': Orientation('west', np.pi),
}

# Block position to orientation mapping (legacy)
BLOCK_POSITION_TO_ORIENTATION = {
    0: 'north',  # Top position
    1: 'east',   # Second from top
    2: 'south',  # Third from top
    3: 'west',   # Bottom position
}


# Helper function to map (column, row) to a unique router index (0-5)
# This mapping must be consistent with ROUTER_POSITIONS_PX in obstacles.py
# (1,1)-(1,3) are indices 0-2 (top to bottom), (2,1)-(2,3) are indices 3-5 (top to bottom)
# NOTE: The list in obstacles.py is ordered bottom-to-top, so we must invert the row index.
def get_router_index(col: int, row: int) -> int:
    """Maps (column, row) to a zero-based router index."""
    if not (1 <= col <= 2 and 1 <= row <= 3):
        raise ValueError(f"Invalid router coordinate: ({col}, {row})")
    # Row 1 -> index 2, Row 2 -> index 1, Row 3 -> index 0
    row_index_inverted = 3 - row
    return (col - 1) * 3 + row_index_inverted


# ============================================================================
# VISUALIZATION HELPERS
# ============================================================================

def draw_waypoint_arrow(ax, waypoint: Waypoint, color='blue', alpha=0.8, 
                        arrow_length=0.06, label_offset=(0.0, -0.08)):
    """
    Draw a waypoint with directional arrow on a matplotlib axis
    
    Args:
        ax: Matplotlib axis
        waypoint: Waypoint to draw
        color: Arrow color
        alpha: Arrow transparency
        arrow_length: Length of arrow in meters
        label_offset: (dx, dy) offset for label text
    """
    from matplotlib.patches import FancyArrow, Circle
    
    x, y, theta = waypoint.x, waypoint.y, waypoint.theta
    
    # Draw small circle at waypoint center
    circle = Circle((x, y), 0.075, color=color, alpha=alpha*0.7, zorder=20, 
                    edgecolor='white', linewidth=1.5)
    ax.add_patch(circle)
    
    # Draw directional arrow
    dx = arrow_length * np.cos(theta)
    dy = arrow_length * np.sin(theta)
    arrow = FancyArrow(x, y, dx, dy, 
                      width=0.015, head_width=0.035, head_length=0.025,
                      color=color, alpha=alpha, zorder=21,
                      edgecolor='white', linewidth=0.5)
    ax.add_patch(arrow)
    
    # Draw label
    label_x = x + label_offset[0]
    label_y = y + label_offset[1]
    ax.text(label_x, label_y, waypoint.name.replace('_', ' ').title(), ha='center', fontsize=8,
           bbox=dict(boxstyle='round,pad=0.3', facecolor='white', 
                    edgecolor=color, alpha=0.9, linewidth=1.5))


# ============================================================================
# TESTING
# ============================================================================

if __name__ == "__main__":
    import matplotlib.pyplot as plt

    print("=" * 60)
    print("WRO 2019 Game Configuration Test")
    print("=" * 60)
    
    print("\n[1/3] Loading field...")
    field = WRO2019FieldImage()
    
    print("\n[2/3] Creating game configuration...")
    config = GameConfig(field=field)
    
    print("\n=== Configuration Summary ===")
    print(f"\nBlock Scan Waypoint:")
    print(f"  {config.block_scan}")
    
    print(f"\nRouter Waypoints ({len(config.router_waypoints)} routers):")
    for router_wp in config.router_waypoints:
        print(f"  Router {router_wp.index}:")
        print(f"    Scan:   {router_wp.scan}")
        print(f"    Pickup: {router_wp.pickup}")
    
    print(f"\nPlacement Waypoints ({len(config.placement_waypoints)} districts):")
    for district in config.districts:
        wp = config.placement_waypoints[district]
        print(f"  {wp}")
    
    print(f"\nProcessing Order: {config.router_processing_order}")
    
    # Visualize
    print("\n[3/3] Creating visualization...")
    fig, ax = plt.subplots(figsize=(18, 9))
    field.visualize(ax)
    
    # Draw block scan waypoint
    draw_waypoint_arrow(ax, config.block_scan, color='cyan', 
                       label_offset=(0.0, 0.09))
    
    # Draw router scan and pickup waypoints
    for router_wp in config.router_waypoints:
        # Scan position (orange)
        draw_waypoint_arrow(ax, router_wp.scan, color='orange', 
                          arrow_length=0.06, label_offset=(0.12, 0.0))
        
        # Pickup position (magenta, slightly offset for visibility)
        draw_waypoint_arrow(ax, router_wp.pickup, color='magenta', 
                          arrow_length=0.05, label_offset=(-0.12, 0.0))
    
    # Draw placement waypoints with district colors
    district_colors = {
        'red': '#E74C3C',      # Bright red
        'green': '#2ECC71',    # Bright green  
        'yellow': '#F39C12',   # Bright yellow/orange
        'blue': '#3498DB'      # Bright blue
    }
    
    # Draw placement waypoints
    for district in config.districts:
        wp = config.placement_waypoints[district]
        color = district_colors[district]
        draw_waypoint_arrow(ax, wp, color=color, arrow_length=0.10,
                          label_offset=(0.0, -0.10))
    
    # Add legend
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor='cyan', edgecolor='white', label='Block Scan'),
        Patch(facecolor='orange', edgecolor='white', label='Router Scan'),
        Patch(facecolor='magenta', edgecolor='white', label='Router Pickup'),
        Patch(facecolor='gray', edgecolor='white', label='District Placement')
    ]
    ax.legend(handles=legend_elements, loc='upper left', fontsize=10,
             framealpha=0.95)
    
    ax.set_title('WRO 2019 Game Configuration - All Waypoints with Directionality', 
                fontsize=14, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig('game_config_test.png', dpi=150, bbox_inches='tight')
    print("\n✓ Visualization saved to 'game_config_test.png'")
    print("\n" + "=" * 60)
    print("Test complete! Check the image for waypoint layout.")
    print("=" * 60)
    
    plt.show()
