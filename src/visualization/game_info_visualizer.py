"""
Game Info Visualizer for matplotlib animations

Efficient visualizer for game state text display following the RobotVisualizer
pattern - create artists once, update data each frame.

Key Features:
- Manages Text artist with bounding box for game state
- Updates text content without recreation (matplotlib Text supports this!)
- Positioned in axes coordinates (top-left corner)
- Consistent with industry-standard visualization patterns
"""

import matplotlib.pyplot as plt
from typing import Optional


class GameInfoVisualizer:
    """
    Efficient game info visualizer for matplotlib animations.

    Creates Text artist once and updates its content each frame,
    avoiding expensive text box recreation.

    Usage:
        # Create visualizer (once)
        viz = GameInfoVisualizer(ax)

        # Update each frame (fast!)
        viz.update(state_name='MOVING', routers_delivered=2, total_routers=4)
    """

    def __init__(
        self,
        ax: plt.Axes,
        position: tuple = (0.02, 0.98),
        fontsize: int = 10,
        bbox_style: str = 'round',
        bbox_facecolor: str = 'white',
        bbox_alpha: float = 0.8,
        verticalalignment: str = 'top',
        zorder: int = 100
    ):
        """
        Initialize game info visualizer with matplotlib artist.

        Args:
            ax: Matplotlib axes to draw on
            position: (x, y) in axes coordinates (0-1, where 0,0 is bottom-left)
            fontsize: Font size in points
            bbox_style: Bounding box style ('round', 'square', etc.)
            bbox_facecolor: Background color of text box
            bbox_alpha: Box transparency (0=transparent, 1=opaque)
            verticalalignment: Vertical text alignment ('top', 'bottom', 'center')
            zorder: Drawing order (higher = on top)
        """
        self.ax = ax
        self.position = position
        self.fontsize = fontsize
        self.bbox_style = bbox_style
        self.bbox_facecolor = bbox_facecolor
        self.bbox_alpha = bbox_alpha
        self.verticalalignment = verticalalignment
        self.zorder = zorder

        # Create Text artist (once!)
        self.info_text = self.ax.text(
            position[0], position[1],
            '',  # Will be updated in update()
            transform=self.ax.transAxes,  # Use axes coordinates (0-1)
            fontsize=fontsize,
            verticalalignment=verticalalignment,
            bbox=dict(
                boxstyle=bbox_style,
                facecolor=bbox_facecolor,
                alpha=bbox_alpha
            ),
            zorder=zorder
        )

    def update(
        self,
        state_name: str,
        routers_delivered: int,
        total_routers: int = 4
    ):
        """
        Update game info text with new state.

        Args:
            state_name: Current game state name (e.g., 'MOVING', 'SCANNING')
            routers_delivered: Number of routers delivered so far
            total_routers: Total number of routers to deliver
        """
        info_str = (
            f'State: {state_name}\n'
            f'Routers: {routers_delivered}/{total_routers} delivered'
        )
        self.info_text.set_text(info_str)

    def set_visibility(self, visible: bool):
        """
        Show/hide the info text box.

        Args:
            visible: True to show, False to hide
        """
        self.info_text.set_visible(visible)

    def set_position(self, x: float, y: float):
        """
        Change text box position.

        Args:
            x: X position in axes coordinates (0-1)
            y: Y position in axes coordinates (0-1)
        """
        self.position = (x, y)
        self.info_text.set_position((x, y))

    def set_fontsize(self, fontsize: int):
        """
        Change font size.

        Args:
            fontsize: New font size in points
        """
        self.fontsize = fontsize
        self.info_text.set_fontsize(fontsize)

    def set_bbox_alpha(self, alpha: float):
        """
        Change box background transparency.

        Args:
            alpha: Transparency (0=transparent, 1=opaque)
        """
        self.bbox_alpha = alpha
        self.info_text.set_bbox(dict(
            boxstyle=self.bbox_style,
            facecolor=self.bbox_facecolor,
            alpha=alpha
        ))

    def set_zorder(self, zorder: int):
        """
        Change drawing order.

        Args:
            zorder: New drawing order (higher = on top)
        """
        self.zorder = zorder
        self.info_text.set_zorder(zorder)
