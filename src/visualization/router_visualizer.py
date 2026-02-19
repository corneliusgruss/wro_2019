"""
Router Visualizer for matplotlib animations

Efficient visualizer for WRO router/obstacle positions following the
RobotVisualizer pattern - create artists once, update data each frame.

Key Features:
- Manages Circle patches for all routers
- Updates colors/alpha/size based on router state (black/white/picked_up)
- Consistent with industry-standard visualization patterns
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
from typing import List, Dict, Optional


class RouterVisualizer:
    """
    Efficient router visualizer for matplotlib animations.

    Creates Circle patches once and updates their properties each frame,
    avoiding expensive patch recreation.

    Usage:
        # Create visualizer (once)
        viz = RouterVisualizer(ax, num_routers=12)

        # Update each frame (fast!)
        router_states = [
            {'x': 0.5, 'y': 0.5, 'is_black': True, 'is_picked_up': False},
            ...
        ]
        viz.update(router_states)
    """

    def __init__(
        self,
        ax: plt.Axes,
        num_routers: int = 12,
        default_radius: float = 0.04,
        picked_up_radius: float = 0.03,
        zorder: int = 5
    ):
        """
        Initialize router visualizer with matplotlib artists.

        Args:
            ax: Matplotlib axes to draw on
            num_routers: Number of router circles to create
            default_radius: Radius for active routers (meters)
            picked_up_radius: Radius for picked-up routers (meters)
            zorder: Drawing order (higher = on top)
        """
        self.ax = ax
        self.num_routers = num_routers
        self.default_radius = default_radius
        self.picked_up_radius = picked_up_radius
        self.zorder = zorder

        # Create Circle patches (once!)
        self.router_circles = []
        for i in range(num_routers):
            circle = Circle(
                (0, 0),  # Will be updated in update()
                default_radius,
                facecolor='white',
                edgecolor='black',
                linewidth=2,
                alpha=0.8,
                zorder=zorder
            )
            self.ax.add_patch(circle)
            self.router_circles.append(circle)

    def update(self, router_states: List[Dict[str, any]]):
        """
        Update router visualization with new states (efficient - no recreation!).

        Args:
            router_states: List of router state dicts with keys:
                - 'x': float (meters)
                - 'y': float (meters)
                - 'is_black': bool (True = black router, False = white router)
                - 'is_picked_up': bool (True = router has been picked up)
        """
        for i, state in enumerate(router_states):
            if i >= len(self.router_circles):
                break  # Safety check

            circle = self.router_circles[i]

            # Update position
            circle.set_center((state['x'], state['y']))

            # Update appearance based on state
            if state['is_picked_up']:
                # Picked up: gray, transparent, smaller
                circle.set_facecolor('gray')
                circle.set_alpha(0.3)
                circle.set_radius(self.picked_up_radius)
            elif state['is_black']:
                # Black router: black, opaque, normal size
                circle.set_facecolor('black')
                circle.set_alpha(0.8)
                circle.set_radius(self.default_radius)
            else:
                # White router: white, opaque, normal size
                circle.set_facecolor('white')
                circle.set_alpha(0.8)
                circle.set_radius(self.default_radius)

    def set_visibility(self, visible: bool):
        """
        Show/hide all router circles.

        Args:
            visible: True to show, False to hide
        """
        for circle in self.router_circles:
            circle.set_visible(visible)

    def set_zorder(self, zorder: int):
        """
        Change drawing order for all router circles.

        Args:
            zorder: New drawing order (higher = on top)
        """
        self.zorder = zorder
        for circle in self.router_circles:
            circle.set_zorder(zorder)
