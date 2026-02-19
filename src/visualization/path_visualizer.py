"""
Path Visualizer for matplotlib animations

Efficient visualizer for trajectory paths following the RobotVisualizer pattern -
create artists once, update data each frame.

Key Features:
- Manages Line2D artist for planned trajectory
- Updates path data without recreation
- Handles None/empty trajectories gracefully
- Consistent with industry-standard visualization patterns
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from typing import Optional

from src.navigation.planning.trajectory_library import Trajectory


class PathVisualizer:
    """
    Efficient path visualizer for matplotlib animations.

    Creates Line2D artist once and updates its data each frame,
    avoiding expensive line recreation.

    Usage:
        # Create visualizer (once)
        viz = PathVisualizer(ax)

        # Update each frame (fast!)
        viz.update(current_trajectory)

        # Clear path
        viz.clear()
    """

    def __init__(
        self,
        ax: plt.Axes,
        color: str = 'green',
        linestyle: str = '--',
        alpha: float = 0.5,
        linewidth: float = 2,
        label: str = 'Planned Path',
        zorder: int = 4
    ):
        """
        Initialize path visualizer with matplotlib artist.

        Args:
            ax: Matplotlib axes to draw on
            color: Line color
            linestyle: Line style ('--' for dashed, '-' for solid, etc.)
            alpha: Transparency (0=transparent, 1=opaque)
            linewidth: Line width in points
            label: Label for legend
            zorder: Drawing order (higher = on top)
        """
        self.ax = ax
        self.color = color
        self.linestyle = linestyle
        self.alpha = alpha
        self.linewidth = linewidth
        self.label = label
        self.zorder = zorder

        # Create Line2D artist (once!)
        self.path_line, = self.ax.plot(
            [], [],
            color=color,
            linestyle=linestyle,
            alpha=alpha,
            linewidth=linewidth,
            label=label,
            zorder=zorder
        )

    def update(self, trajectory: Optional[Trajectory]):
        """
        Update path visualization with new trajectory (efficient - no recreation!).

        Args:
            trajectory: Trajectory object with states array, or None to clear path
        """
        if trajectory is None or trajectory.states is None or len(trajectory.states) == 0:
            # No trajectory - clear the path
            self.path_line.set_data([], [])
        else:
            # Extract x, y coordinates from trajectory states
            path_x = trajectory.states[:, 0]
            path_y = trajectory.states[:, 1]
            self.path_line.set_data(path_x, path_y)

    def clear(self):
        """Clear the path (remove all data)."""
        self.path_line.set_data([], [])

    def set_visibility(self, visible: bool):
        """
        Show/hide the path line.

        Args:
            visible: True to show, False to hide
        """
        self.path_line.set_visible(visible)

    def set_color(self, color: str):
        """
        Change path color.

        Args:
            color: New color (matplotlib color string)
        """
        self.color = color
        self.path_line.set_color(color)

    def set_alpha(self, alpha: float):
        """
        Change path transparency.

        Args:
            alpha: Transparency (0=transparent, 1=opaque)
        """
        self.alpha = alpha
        self.path_line.set_alpha(alpha)

    def set_zorder(self, zorder: int):
        """
        Change drawing order.

        Args:
            zorder: New drawing order (higher = on top)
        """
        self.zorder = zorder
        self.path_line.set_zorder(zorder)
