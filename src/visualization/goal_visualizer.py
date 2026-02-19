"""
Goal Visualizer for matplotlib animations

Efficient visualizer for current navigation goal (waypoint) following the
RobotVisualizer pattern - create artists once, update data each frame.

Key Features:
- Manages star marker for goal position
- Manages FancyArrow for goal heading
- Updates position/heading without full recreation (where possible)
- Consistent with industry-standard visualization patterns
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrow
from matplotlib.lines import Line2D
from typing import Optional


class GoalVisualizer:
    """
    Efficient goal visualizer for matplotlib animations.

    Creates marker and arrow artists, updating their data each frame.
    Note: FancyArrow must be recreated due to matplotlib limitations,
    but this is still more efficient than clearing the entire axes.

    Usage:
        # Create visualizer (once)
        viz = GoalVisualizer(ax)

        # Update each frame (fast!)
        viz.update(x=1.5, y=0.8, theta=0.785)  # position + heading

        # Clear goal
        viz.clear()
    """

    def __init__(
        self,
        ax: plt.Axes,
        marker: str = '*',
        marker_size: int = 20,
        marker_color: str = 'red',
        arrow_length: float = 0.1,
        arrow_color: str = 'red',
        arrow_alpha: float = 0.6,
        label: str = 'Current Goal',
        zorder: int = 11
    ):
        """
        Initialize goal visualizer with matplotlib artists.

        Args:
            ax: Matplotlib axes to draw on
            marker: Marker style ('*' for star, 'o' for circle, etc.)
            marker_size: Marker size in points
            marker_color: Marker color
            arrow_length: Length of heading arrow (meters)
            arrow_color: Arrow color
            arrow_alpha: Arrow transparency (0=transparent, 1=opaque)
            label: Label for legend
            zorder: Drawing order (higher = on top)
        """
        self.ax = ax
        self.marker = marker
        self.marker_size = marker_size
        self.marker_color = marker_color
        self.arrow_length = arrow_length
        self.arrow_color = arrow_color
        self.arrow_alpha = arrow_alpha
        self.label = label
        self.zorder = zorder

        # Create star marker (once!)
        self.goal_marker, = self.ax.plot(
            [], [],
            marker=marker,
            markersize=marker_size,
            color=marker_color,
            linestyle='',  # No line, just marker
            label=label,
            zorder=zorder
        )

        # FancyArrow (needs recreation on update - matplotlib limitation)
        self.goal_arrow = None

    def update(self, x: Optional[float] = None, y: Optional[float] = None, theta: Optional[float] = None):
        """
        Update goal visualization with new position/heading.

        Args:
            x: Goal x position (meters), or None to hide goal
            y: Goal y position (meters)
            theta: Goal heading (radians)
        """
        if x is None or y is None or theta is None:
            # No goal - clear marker and arrow
            self.clear()
            return

        # Update marker position
        self.goal_marker.set_data([x], [y])

        # Remove old arrow if it exists
        if self.goal_arrow is not None:
            self.goal_arrow.remove()

        # Create new arrow (matplotlib limitation - FancyArrow can't be updated in place)
        dx = self.arrow_length * np.cos(theta)
        dy = self.arrow_length * np.sin(theta)
        self.goal_arrow = FancyArrow(
            x, y, dx, dy,
            width=0.02,
            head_width=0.05,
            head_length=0.04,
            color=self.arrow_color,
            alpha=self.arrow_alpha,
            zorder=self.zorder
        )
        self.ax.add_patch(self.goal_arrow)

    def clear(self):
        """Clear the goal marker and arrow."""
        # Clear marker
        self.goal_marker.set_data([], [])

        # Remove arrow
        if self.goal_arrow is not None:
            self.goal_arrow.remove()
            self.goal_arrow = None

    def set_visibility(self, visible: bool):
        """
        Show/hide the goal marker and arrow.

        Args:
            visible: True to show, False to hide
        """
        self.goal_marker.set_visible(visible)
        if self.goal_arrow is not None:
            self.goal_arrow.set_visible(visible)

    def set_color(self, color: str):
        """
        Change marker and arrow color.

        Args:
            color: New color (matplotlib color string)
        """
        self.marker_color = color
        self.arrow_color = color
        self.goal_marker.set_color(color)
        # Arrow will pick up new color on next update()

    def set_alpha(self, alpha: float):
        """
        Change arrow transparency (marker stays opaque).

        Args:
            alpha: Transparency (0=transparent, 1=opaque)
        """
        self.arrow_alpha = alpha
        # Arrow will pick up new alpha on next update()

    def set_zorder(self, zorder: int):
        """
        Change drawing order.

        Args:
            zorder: New drawing order (higher = on top)
        """
        self.zorder = zorder
        self.goal_marker.set_zorder(zorder)
        if self.goal_arrow is not None:
            self.goal_arrow.set_zorder(zorder)
