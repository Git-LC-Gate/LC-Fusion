"""
Homography and coordinate transformation module.
Handles mapping between radar world coordinates and camera pixel coordinates.
"""

import numpy as np
import cv2
from config import RADAR_ZONE_POINTS, CAMERA_ZONE_POLYS, ZONE_PIXEL_OFFSETS, X_MIN, X_MAX, Y_MIN, Y_MAX, OUTPUT_W, OUTPUT_H


def compute_zone_homography(radar_zones, camera_zones):
    """
    Compute planar homography mapping radar meters to camera pixels.
    
    Uses calibration points from corresponding zones in radar and camera space.
    Employs RANSAC to reject outliers and improve robustness.
    
    Args:
        radar_zones: Dict mapping zone names to radar point arrays (meters)
        camera_zones: Dict mapping zone names to camera point arrays (pixels)
        
    Returns:
        3x3 homography matrix H (radar_meters -> camera_pixels)
    """
    radar_pts = []  # Matched radar points (meters)
    camera_pts = []  # Matched camera points (pixels)

    for zone_name in radar_zones:
        if zone_name not in camera_zones:
            continue

        r_pts = radar_zones[zone_name]
        c_pts = np.array(camera_zones[zone_name], dtype=np.float32)

        n = min(len(r_pts), len(c_pts))  # Ensure one-to-one correspondence
        radar_pts.extend(r_pts[:n])
        camera_pts.extend(c_pts[:n])

    radar_pts = np.array(radar_pts, dtype=np.float32)
    camera_pts = np.array(camera_pts, dtype=np.float32)

    # Estimate mapping using RANSAC (5.0 pixel reprojection error threshold)
    H, _ = cv2.findHomography(radar_pts, camera_pts, cv2.RANSAC, 5.0)
    return H


# Compute global homography matrices at module load time
H = compute_zone_homography(RADAR_ZONE_POINTS, CAMERA_ZONE_POLYS)
print("\n HOMOGRAPHY MATRIX \n", H, "\n")

H_inv = np.linalg.inv(H)
print("\n INVERSE HOMOGRAPHY MATRIX \n", H_inv, "\n")


def get_zone_offset(u, v):
    """
    Get per-zone pixel offset for a projected point.
    
    Applies empirical corrections to compensate for systematic misalignment
    between homography projection and actual object locations.
    
    Args:
        u, v: Pixel coordinates
        
    Returns:
        (dx, dy) pixel offset for this zone
    """
    for zone_name, zone_pts in CAMERA_ZONE_POLYS.items():
        zone_array = np.array(zone_pts, dtype=np.float32)
        if cv2.pointPolygonTest(zone_array, (u, v), False) >= 0:
            return ZONE_PIXEL_OFFSETS.get(zone_name, (0, 0))
    return (0, 0)


def radar_to_camera_px(x, y):
    """
    Project radar world coordinates to camera pixel coordinates.
    
    Args:
        x, y: Radar coordinates (meters)
        
    Returns:
        (u, v) tuple of pixel coordinates, or None if projection fails
    """
    pt = np.array([[x, y, 1.0]], dtype=np.float32).T
    proj = H @ pt
    denom = proj[2, 0]
    if denom == 0:
        return None

    u = proj[0, 0] / denom
    v = proj[1, 0] / denom

    # Apply per-zone offset correction
    dx, dy = get_zone_offset(u, v)
    u += dx
    v += dy

    return float(u), float(v)


def camera_px_to_radar(u, v):
    """
    Project camera pixel coordinates back to radar world coordinates.
    
    Args:
        u, v: Pixel coordinates
        
    Returns:
        (x, y) tuple of radar coordinates (meters), or None if projection fails
    """
    pt = np.array([[u, v, 1.0]], dtype=np.float32).T
    proj = H_inv @ pt
    if proj[2, 0] == 0:
        return None
    x = proj[0, 0] / proj[2, 0]
    y = proj[1, 0] / proj[2, 0]
    return x, y


def meters_to_pixels(x, y):
    """
    Convert radar meters to radar visualization grid pixels.
    
    Used for drawing radar points on the radar canvas (not camera-based).
    
    Args:
        x, y: Radar meters
        
    Returns:
        (px, py) pixel coordinates on OUTPUT_W x OUTPUT_H grid
    """
    px = int((x - X_MIN) / (X_MAX - X_MIN) * OUTPUT_W)
    py = int(OUTPUT_H - (y - Y_MIN) / (Y_MAX - Y_MIN) * OUTPUT_H)
    return px, py
