#!/usr/bin/env python3
"""Radar visualization utilities: grid, zones, clustering, and point rendering."""

import numpy as np
import cv2
from sklearn.cluster import DBSCAN
import config
from homography import radar_to_camera_px


def meters_to_pixels(x, y):
    """Convert radar meters to pixel coordinates on visualization canvas."""
    # Scale X coordinate from meter range to pixel width
    px = int((x - config.X_MIN) / (config.X_MAX - config.X_MIN) * config.OUTPUT_W)
    # Invert Y coordinate: higher meters = lower pixels (flip Y axis for display)
    py = int(config.OUTPUT_H - (y - config.Y_MIN) / (config.Y_MAX - config.Y_MIN) * config.OUTPUT_H)
    return px, py


def draw_radar_grid(img):
    """Draw 5-meter gridlines on radar canvas."""
    # Vertical lines at constant X values
    for xm in range(config.X_MIN, config.X_MAX + 1, 5):
        px, _ = meters_to_pixels(xm, 0)
        cv2.line(img, (px, 0), (px, config.OUTPUT_H), (60, 60, 60), 1)
    # Horizontal lines at constant Y values
    for ym in range(config.Y_MIN, config.Y_MAX + 1, 5):
        _, py = meters_to_pixels(0, ym)
        cv2.line(img, (0, py), (config.OUTPUT_W, py), (60, 60, 60), 1)


def is_point_in_zones(x, y):
    """Check if radar point (meters) is within any zone boundary."""
    # Project radar point from meters to camera pixel coordinates
    cam_pt = radar_to_camera_px(x, y)
    if cam_pt is None:
        return False

    u, v = cam_pt

    # Test against all zone polygons with margin tolerance
    for zone_name, zone_pts in config.CAMERA_ZONE_POLYS.items():
        zone_array = np.array(zone_pts, dtype=np.float32)
        # Positive result = inside, negative = outside; margin allows near-edge points
        result = cv2.pointPolygonTest(zone_array, (u, v), True)
        if result >= -config.ZONE_MARGIN_PX:
            return True

    return False


def cluster_radar_points(frame):
    """Cluster radar points with DBSCAN, filter by zone membership."""
    # Extract and filter radar points that fall within defined zones
    pts = []
    for o in frame.get("objects", []):
        x, y = float(o["x"]), float(o["y"])
        if is_point_in_zones(x, y):
            pts.append([x, y])

    # No points in zones - return empty list
    if not pts:
        return []

    arr = np.array(pts)

    # Single point case - treat as noise cluster
    if len(pts) == 1:
        return [(pts[0][0], pts[0][1], -1, [(pts[0][0], pts[0][1])])]

    # Apply DBSCAN to group nearby points into clusters
    clustering = DBSCAN(eps=config.DBSCAN_EPS, min_samples=config.DBSCAN_MIN_SAMPLES).fit(arr)
    labels = clustering.labels_

    # Organize points into clusters by their label ID
    clusters = {}
    for i, (x, y) in enumerate(pts):
        cid = int(labels[i])
        clusters.setdefault(cid, []).append((x, y))

    # Calculate centroid position for each cluster
    centroids = []
    for k, v in clusters.items():
        cx = float(np.mean([p[0] for p in v]))
        cy = float(np.mean([p[1] for p in v]))
        centroids.append((cx, cy, k, v))

    return centroids


def draw_radar_points(img, frame):
    """Draw clustered points as circles with labels (green=cluster, orange=noise)."""
    # Get clusters if DBSCAN is enabled
    pts = cluster_radar_points(frame) if config.USE_DBSCAN else []
    
    for cx, cy, cid, members in pts:
        # Convert cluster centroid from meters to pixel coordinates
        px, py = meters_to_pixels(cx, cy)
        # Only draw if within image bounds
        if 0 <= px < config.OUTPUT_W and 0 <= py < config.OUTPUT_H:
            # Green circle for valid clusters, orange for noise points
            color = (0, 255, 0) if cid != -1 else (0, 165, 255)
            cv2.circle(img, (px, py), 6, color, -1)
            # Create label with cluster ID and coordinates
            label = f"Noise X:{cx:.1f}m Y:{cy:.1f}m" if cid == -1 else f"ID:{cid} X:{cx:.1f}m Y:{cy:.1f}m"
            # Position label within frame bounds
            label_x = min(px + 10, config.OUTPUT_W - 150)
            label_y = max(py - 5, 15)
            cv2.putText(img, label, (label_x, label_y), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1)
