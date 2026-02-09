"""
Configuration module for camera-radar fusion system.
Contains all constants and settings used across the application.
"""

import numpy as np

# ================ CAMERA & RADAR ENDPOINTS =================
CAMERA_RTSP = "rtsp://admin:iitm%40123@192.168.1.204:554/profile2"  # RTSP stream URL
RADAR_HOST = "192.168.1.101"  # Radar server IP address
RADAR_PORT = 8081  # Radar TCP port

# ================ YOLO MODEL =================
YOLO_MODEL_PATH = "yolo11l.pt"  # Path to YOLO weights file

# ================ RADAR CLUSTERING =================
USE_DBSCAN = True  # Enable DBSCAN clustering of radar points
DBSCAN_EPS = 1.5  # Max distance (meters) between points in same cluster
DBSCAN_MIN_SAMPLES = 1  # Minimum points to form a cluster (1 = single points allowed)
MAX_MATCH_DIST = 1.4  # Max distance (meters) for frame-to-frame object matching

# ================ VIDEO OUTPUT =================
OUTPUT_W = 640  # Output frame width (pixels)
OUTPUT_H = 480  # Output frame height (pixels)

# ================ ZONE GEOMETRY =================
ZONE_MARGIN_PX = 8.0  # Pixel margin for zone containment tolerance
X_MIN, X_MAX = -25, 25  # Radar X range (meters)
Y_MIN, Y_MAX = 0, 45  # Radar Y range (meters)

# ================ ZONE POLYGONS (CAMERA PIXELS) =================
# Polygons defining zones in camera image coordinates for display and zone checking
DRAW_ZONE_POLYS = {
    "CZ1": [(153,470),(347,479),(317,338),(186,337)],
    "CZ2": [(0,0),(0,0),(0,0),(0,0)],
    "IZ1": [(0,0),(0,0),(0,0),(0,0)],
    "IZ2": [(0,0),(0,0),(0,0),(0,0)],
    "TZ1": [(186,337),(317,338),(300,259),(206,256)],
    "TZ2": [(0,0),(0,0),(0,0),(0,0)],
}

# Extended zone polygons for homography calibration (may have additional variants)
CAMERA_ZONE_POLYS = {
    "CZ1": [(153,470),(347,479),(317,338),(186,337)],
    "CZ2": [(0, 0), (0, 0), (0, 0), (0, 0)],
    "IZ1-": [(0, 0), (0, 0), (0, 0), (0, 0)],
    "IZ1--": [(0, 0), (0, 0), (0, 0), (0, 0)],
    "IZ2-": [(0, 0), (0, 0), (0, 0), (0, 0)],
    "IZ2--": [(0, 0), (0, 0), (0, 0), (0, 0)],
    "TZ1": [(186,337),(317,338),(300,259),(206,256)],
    "TZ2": [(0, 0), (0, 0), (0, 0), (0, 0)],
}

# ================ RADAR ZONE CALIBRATION POINTS (METERS) =================
# Ground-truth radar coordinates for homography calibration
# These points correspond to the same physical regions as CAMERA_ZONE_POLYS
RADAR_ZONE_POINTS = {
    "CZ1": np.array([(0.4,2.4),(-1.0,2.3),(-1.0,4.7),(-0.2,4.9)], np.float32),
    "CZ2": np.array([(0, 0), (0, 0), (0, 0), (0, 0)], np.float32),
    "IZ1-": np.array([(0, 0), (0, 0), (0, 0), (0, 0)], np.float32),
    "IZ1--": np.array([(0, 0), (0, 0), (0, 0), (0, 0)], np.float32),
    "IZ2-": np.array([(0, 0), (0, 0), (0, 0), (0, 0)], np.float32),
    "IZ2--": np.array([(0, 0), (0, 0), (0, 0), (0, 0)], np.float32),
    "TZ1": np.array([(-0.2,4.9),(-1.0,4.7),(-1.2,7.0),(-0.2,7.0)], np.float32),
    "TZ2": np.array([(0, 0), (0, 0), (0, 0), (0, 0)], np.float32),
}

# ================ PER-ZONE PIXEL OFFSETS =================
# Empirical pixel corrections to compensate for lens distortion and projection errors
ZONE_PIXEL_OFFSETS = {
    "CZ1": (90, 0),
    "CZ2": (0, 0),
    "IZ1-": (0, 0),
    "IZ1--": (0, 0),
    "IZ2-": (0, 0),
    "IZ2--": (0, 0),
    "TZ1": (65, 0),
    "TZ2": (0, 0),
}
