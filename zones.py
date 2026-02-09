"""
Zone management and radar clustering module.
Handles zone detection, point clustering, and zone visualization.
"""

import numpy as np
import cv2
from sklearn.cluster import DBSCAN

from config import CAMERA_ZONE_POLYS, DRAW_ZONE_POLYS, USE_DBSCAN, DBSCAN_EPS, DBSCAN_MIN_SAMPLES, ZONE_MARGIN_PX, OUTPUT_W, OUTPUT_H
from homography import radar_to_camera_px, meters_to_pixels


def is_point_in_zones(x, y):
    """
    Check if radar point is inside any camera zone.
    
    Uses ZONE_MARGIN_PX tolerance to account for rounding errors and
    alignment inaccuracies.
    
    Args:
        x, y: Radar coordinates (meters)
        
    Returns:
        True if point projects inside any zone (with margin)
    """
    cam_pt = radar_to_camera_px(x, y)
    if cam_pt is None:
        return False

    u, v = cam_pt

    # Check against all zones with margin tolerance
    for zone_name, zone_pts in CAMERA_ZONE_POLYS.items():
        zone_array = np.array(zone_pts, dtype=np.float32)
        # pointPolygonTest: >0 inside, 0 on edge, <0 outside
        result = cv2.pointPolygonTest(zone_array, (u, v), True)
        if result >= -ZONE_MARGIN_PX:
            return True

    return False


def cluster_radar_points(frame):
    """
    Cluster radar points using DBSCAN.
    
    Filters points to only include those within camera zones,
    then applies density-based clustering.
    
    Args:
        frame: Radar frame dict with 'objects' list
        
    Returns:
        List of (centroid_x, centroid_y, cluster_id, member_points) tuples
    """
    pts = []
    for o in frame.get("objects", []):
        x, y = float(o["x"]), float(o["y"])
        # Only include points within/near zones
        if is_point_in_zones(x, y):
            pts.append([x, y])

    if not pts:
        return []

    arr = np.array(pts)

    # Handle single point case
    if len(pts) == 1:
        return [(pts[0][0], pts[0][1], -1, [(pts[0][0], pts[0][1])])]

    # Cluster with DBSCAN
    clustering = DBSCAN(eps=DBSCAN_EPS, min_samples=DBSCAN_MIN_SAMPLES).fit(arr)
    labels = clustering.labels_

    # Group points by cluster ID
    clusters = {}
    for i, (x, y) in enumerate(pts):
        cid = int(labels[i])
        clusters.setdefault(cid, []).append((x, y))

    # Compute centroids for each cluster
    centroids = []
    for k, v in clusters.items():
        cx = float(np.mean([p[0] for p in v]))
        cy = float(np.mean([p[1] for p in v]))
        centroids.append((cx, cy, k, v))

    return centroids


def draw_radar_grid(img):
    """
    Draw radar coordinate grid on image.
    
    Args:
        img: OpenCV image to draw on
    """
    from config import X_MIN, X_MAX, Y_MIN, Y_MAX
    
    # Draw vertical lines (constant X)
    for xm in range(X_MIN, X_MAX + 1, 5):
        px, _ = meters_to_pixels(xm, 0)
        cv2.line(img, (px, 0), (px, OUTPUT_H), (60, 60, 60), 1)
    
    # Draw horizontal lines (constant Y)
    for ym in range(Y_MIN, Y_MAX + 1, 5):
        _, py = meters_to_pixels(0, ym)
        cv2.line(img, (0, py), (OUTPUT_W, py), (60, 60, 60), 1)


def draw_radar_points(img, frame):
    """
    Draw clustered radar points on image.
    
    Colored circles for clusters, orange for noise points.
    Includes cluster ID and coordinates as labels.
    
    Args:
        img: OpenCV image to draw on
        frame: Radar frame dict
    """
    pts = cluster_radar_points(frame) if USE_DBSCAN else []
    
    for cx, cy, cid, members in pts:
        px, py = meters_to_pixels(cx, cy)
        
        # Only draw if within image bounds
        if 0 <= px < OUTPUT_W and 0 <= py < OUTPUT_H:
            color = (0, 255, 0) if cid != -1 else (0, 165, 255)  # Green for cluster, orange for noise
            cv2.circle(img, (px, py), 6, color, -1)
            
            # Create label
            if cid == -1:
                label = f"Noise X:{cx:.1f}m Y:{cy:.1f}m"
            else:
                label = f"ID:{cid} X:{cx:.1f}m Y:{cy:.1f}m"
            
            # Position label to stay within bounds
            label_x = min(px + 10, OUTPUT_W - 150)
            label_y = max(py - 5, 15)
            cv2.putText(img, label, (label_x, label_y), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1)


def draw_camera_zones(img):
    """
    Draw zone polygons and labels on image.
    
    Uses DRAW_ZONE_POLYS for visualization (keeps CAMERA_ZONE_POLYS
    dedicated to homography calibration).
    
    Args:
        img: OpenCV image to draw on
    """
    for zone_name, pts in DRAW_ZONE_POLYS.items():
        arr = np.array(pts, dtype=np.int32)
        
        # Draw polygon outline
        cv2.polylines(img, [arr], isClosed=True, color=(255, 255, 0), thickness=2)
        
        # Draw label at centroid
        cx = int(np.mean(arr[:, 0]))
        cy = int(np.mean(arr[:, 1]))
        label = f"{zone_name}"
        
        # Calculate text size for positioning
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
        rx = min(max(cx - tw // 2 - 2, 0), OUTPUT_W - tw - 4)
        ry = min(max(cy - th // 2 - 2, 0), OUTPUT_H - th - 4)
