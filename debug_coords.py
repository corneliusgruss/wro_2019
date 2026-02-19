from src.game.field_image import WRO2019FieldImage
from src.game.game_config import GameConfig

def debug_coords():
    field = WRO2019FieldImage()
    config = GameConfig(field=field)
    
    print(f"Image Size: {field.img_width}x{field.img_height}")
    print(f"Field Size: {field.width}x{field.height} m")
    print(f"Scale: {field.scale_x:.2f} px/m, {field.scale_y:.2f} px/m")
    
    # Check Block Scan
    # Config says: block_scan_px = (6245, 2040)
    # We expect this to be near the top-right?
    print(f"\nBlock Scan:")
    print(f"  Pixel: (6245, 2040)")
    print(f"  Meter: ({config.block_scan.x:.3f}, {config.block_scan.y:.3f})")
    
    # Check Router 1_1 (Top-Left)
    # Config says: (526, 2160)
    print(f"\nRouter 1_1 (Top-Left):")
    print(f"  Pixel: (526, 2160)")
    r11 = config.get_router_waypoint(1, 1)
    print(f"  Meter: ({r11.pickup.x:.3f}, {r11.pickup.y:.3f})")
    
    # Check Router 1_3 (Bottom-Left)
    # Config says: (526, 1077)
    print(f"\nRouter 1_3 (Bottom-Left):")
    print(f"  Pixel: (526, 1077)")
    r13 = config.get_router_waypoint(1, 3)
    print(f"  Meter: ({r13.pickup.x:.3f}, {r13.pickup.y:.3f})")

if __name__ == "__main__":
    debug_coords()
