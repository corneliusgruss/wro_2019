"""
Simple image-based WRO 2019 Field
Uses the PDF-rendered image as a pixel-perfect field representation
"""

import numpy as np
from PIL import Image
import matplotlib.pyplot as plt

class WRO2019FieldImage:
    """
    WRO 2019 field using direct image representation
    Much simpler than extracting vectors - just query pixel colors!
    """
    def __init__(self, image_path="data/WRO2019-RC-Senior-Spielfeldmatte-Druck.png"):
        # Load field image
        try:
            img = Image.open(image_path)
        except FileNotFoundError:
            # If not found, try relative path from project root
            import os
            
            # This is a bit of a hack, but should work for now
            # In a real project, use a config file or package resources
            project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..'))
            image_path_from_root = os.path.join(project_root, image_path)
            
            try:
                img = Image.open(image_path_from_root)
            except FileNotFoundError:
                print(f"ERROR: Could not find field image at '{image_path}' or '{image_path_from_root}'")
                print("Please make sure the field image is in the 'data/' directory.")
                return

        if img.mode == 'RGBA':
            img = img.convert('RGB')  # Convert RGBA to RGB
        self.field_image = np.array(img)  # Shape: (height, width, 3) RGB

        # Field dimensions
        self.width = 2.362  # meters
        self.height = 1.143  # meters

        # Image dimensions
        self.img_height, self.img_width = self.field_image.shape[:2]

        # Conversion factors (meters to pixels)
        self.scale_x = self.img_width / self.width
        self.scale_y = self.img_height / self.height

    def meters_to_pixels(self, x_m, y_m):
        """Convert field coordinates (meters) to image coordinates (pixels)"""
        # Field coords: origin at bottom-left
        # Image coords: origin at top-left
        pixel_x = int(x_m * self.scale_x)
        pixel_y = int(y_m * self.scale_y)

        # Clamp to image bounds
        pixel_x = np.clip(pixel_x, 0, self.img_width - 1)
        pixel_y = np.clip(pixel_y, 0, self.img_height - 1)

        return pixel_x, pixel_y

    def pixels_to_meters(self, pixel_x, pixel_y):
        """Convert image coordinates (pixels) to field coordinates (meters)"""
        x_m = pixel_x / self.scale_x
        y_m = pixel_y / self.scale_y
        return x_m, y_m

    def get_color_at(self, x_m, y_m):
        """
        Get RGB color at position (x, y) in meters
        Returns: (R, G, B) values in range [0, 255]
        """
        pixel_x, pixel_y = self.meters_to_pixels(x_m, y_m)
        return tuple(self.field_image[pixel_y, pixel_x])

    def visualize(self, ax=None, show_grid=True):
        """
        Visualize the field (just show the image)
        """
        if ax is None:
            fig, ax = plt.subplots(figsize=(14, 7))

        # Show the image
        # Need to flip vertically because image origin is top-left,
        # but we want field origin at bottom-left
        ax.imshow(np.flipud(self.field_image),
                 extent=[0, self.width, 0, self.height],
                 aspect='equal',
                 origin='lower')

        ax.set_xlim(0, self.width)
        ax.set_ylim(0, self.height)
        ax.set_xlabel('X (meters)')
        ax.set_ylabel('Y (meters)')
        ax.set_title('WRO 2019 Field - Image-Based Representation')

        return ax

    def visualize_region(self, ax=None, x_range=None, y_range=None, alpha=1.0):
        """
        Visualize the field or a specific region.

        Parameters:
            ax: matplotlib axis (creates new if None)
            x_range: tuple (x_min, x_max) in meters, or None for full width
            y_range: tuple (y_min, y_max) in meters, or None for full height
            alpha: transparency (0.0 to 1.0)

        Returns:
            ax: the matplotlib axis

        Example:
            # Full field
            field.visualize_region(ax)

            # Zoom to bottom-left quadrant
            field.visualize_region(ax, x_range=(0, 1.2), y_range=(0, 0.6))

            # Zoom around a waypoint with transparency
            field.visualize_region(ax, x_range=(0.5, 1.0), y_range=(0.3, 0.8), alpha=0.8)
        """
        if ax is None:
            fig, ax = plt.subplots(figsize=(14, 7))

        # Display the full field image (flipped to match field coordinates)
        # matplotlib will automatically crop to xlim/ylim
        ax.imshow(np.flipud(self.field_image),
                 extent=[0, self.width, 0, self.height],
                 aspect='equal',
                 origin='lower',
                 alpha=alpha)

        # Set view limits (defaults to full field)
        if x_range is None:
            x_range = (0, self.width)
        if y_range is None:
            y_range = (0, self.height)

        ax.set_xlim(x_range[0], x_range[1])
        ax.set_ylim(y_range[0], y_range[1])

        ax.set_xlabel('X (m)')
        ax.set_ylabel('Y (m)')

        return ax

   
    
