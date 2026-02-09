"""
Utility functions for the fusion system.
"""

import cv2
from config import OUTPUT_W, OUTPUT_H, X_MIN, X_MAX, Y_MIN, Y_MAX
from homography import meters_to_pixels


def point_inside_box(px, py, box):
    """
    Check if point is inside bounding box.
    
    Args:
        px, py: Point coordinates
        box: (x1, y1, x2, y2) bounding box
        
    Returns:
        True if point is inside box
    """
    x1, y1, x2, y2 = box
    return x1 <= px <= x2 and y1 <= py <= y2


def mouse_callback(event, x, y, flags, param):
    """
    Handle mouse clicks on image windows.
    
    For Radar window, also displays meter coordinates.
    Prints coordinates to terminal for debugging.
    
    Args:
        event: OpenCV mouse event type
        x, y: Mouse position in pixels
        flags: Mouse button/modifier state
        param: Window name (passed as context)
    """
    if event == cv2.EVENT_LBUTTONDOWN:
        window_name = param
        print(f"\n[{window_name}] Clicked at Pixel: X={x}, Y={y}")

        # Convert pixel coords to meters for Radar window
        if window_name == "Radar":
            meters_x = X_MIN + (x / OUTPUT_W) * (X_MAX - X_MIN)
            meters_y = Y_MAX - (y / OUTPUT_H) * (Y_MAX - Y_MIN)
            print(f"[{window_name}] Meters: X={meters_x:.2f}m, Y={meters_y:.2f}m")
