#!/usr/bin/env python3
"""
Camera-Radar Fusion System
Real-time fusion of camera (YOLO) and radar data with homography projection.

Modules:
  - config: System configuration and constants
  - radar_module: Radar TCP streaming and interpolation
  - homography: Coordinate transformation between radar and camera
  - zones: Zone detection, clustering, and visualization
  - detector: YOLO object detection
  - utils: Utility functions
"""

import cv2
import time
import datetime as dt
import numpy as np

# Import modular components
from config import CAMERA_RTSP, RADAR_HOST, RADAR_PORT, OUTPUT_W, OUTPUT_H, CAMERA_ZONE_POLYS
from radar_module import RadarTCPReader
from homography import H
from zones import cluster_radar_points, draw_radar_grid, draw_radar_points, draw_camera_zones
from detector import init_yolo
from utils import mouse_callback

def main():
    """
    Main fusion system loop.
    
    Orchestrates:
    - RTSP camera frame capture
    - Radar TCP data acquisition
    - YOLO object detection
    - Coordinate transformations via homography
    - Fusion and visualization
    """
    from homography import radar_to_camera_px
    
    yolo = init_yolo()

    # Open RTSP camera stream
    print(f"[CAMERA] Connecting to {CAMERA_RTSP}...")
    cap = cv2.VideoCapture(CAMERA_RTSP)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # Minimize buffering for real-time
    
    if not cap.isOpened():
        print(f"[ERROR] Failed to open camera: {CAMERA_RTSP}")
        return
    
    print("[CAMERA] Connected!")
    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps == 0:
        fps = 30  # Default FPS for RTSP streams
    
    # Start radar TCP reader
    print(f"[RADAR] Starting TCP reader for {RADAR_HOST}:{RADAR_PORT}...")
    radar_reader = RadarTCPReader(RADAR_HOST, RADAR_PORT, buffer_size=100)
    radar_reader.start()
    
    # Wait for first radar frame
    print("[RADAR] Waiting for first radar frame...")
    start_wait = time.time()
    while radar_reader.current_frame is None and time.time() - start_wait < 10:
        time.sleep(0.1)
    
    if radar_reader.current_frame is None:
        print("[WARNING] No radar data received. Continuing anyway...")
    
    frame_idx = 0
    
    # Register mouse callbacks for all windows
    cv2.namedWindow("Camera")
    cv2.namedWindow("Radar")
    cv2.namedWindow("Fusion")
    cv2.setMouseCallback("Camera", mouse_callback, "Camera")
    cv2.setMouseCallback("Radar", mouse_callback, "Radar")

    try:
        while True:
            # Read frame from RTSP
            ok, frame = cap.read()
            if not ok:
                print("[CAMERA] Stream ended or disconnected")
                break
            
            # Get current timestamp (wall clock - RTSP doesn't provide frame timestamps)
            frame_ts = dt.datetime.now()

            # Log frame info
            print(f"Frame {frame_idx}: Camera Time: {frame_ts.strftime('%H:%M:%S.%f')[:-3]}", end=" | ")

            # Get radar frame interpolated to camera timestamp
            if radar_reader.current_frame is not None:
                radar_frame = radar_reader.get_frame_for_time(frame_ts)
                radar_time = radar_frame.get("datetime", frame_ts)
                radar_status = "LIVE"
                print(f"Radar Time: {radar_time.strftime('%H:%M:%S.%f')[:-3]} | {radar_status}")
            else:
                radar_frame = {"objects": [], "datetime": frame_ts}
                radar_time = frame_ts
                radar_status = "WAITING"
                print(f"Radar Time: {radar_time.strftime('%H:%M:%S.%f')[:-3]} | {radar_status}")

            # Prepare view images
            frame = cv2.resize(frame, (OUTPUT_W, OUTPUT_H))
            camera_view = frame.copy()
            fusion_view = frame.copy()
            radar_view = np.zeros_like(frame)

            # Draw radar visualization
            draw_radar_grid(radar_view)
            draw_radar_points(radar_view, radar_frame)

            # YOLO detection
            res = yolo.predict(frame, conf=0.55, verbose=False)[0]
            boxes = res.boxes.xyxy.cpu().numpy().astype(int)
            for b in boxes:
                cv2.rectangle(camera_view, (b[0], b[1]), (b[2], b[3]), (255, 0, 0), 2)
                cv2.rectangle(fusion_view, (b[0], b[1]), (b[2], b[3]), (255, 0, 0), 2)

            # ============ RADAR-TO-CAMERA FUSION PROJECTION ============
            # Project clustered radar detections onto camera frame using homography matrix
            pts = cluster_radar_points(radar_frame)
            for cx_m, cy_m, cid, members in pts:
                # Project each radar point member to camera pixels and average for robustness
                # This averaging in pixel space accounts for slight homography errors
                member_pixels = []
                for mx, my in members:
                    p = radar_to_camera_px(mx, my)
                    if p is not None:
                        member_pixels.append((p[0], p[1]))

                # If we have projected member points, use their mean for better positioning
                if member_pixels:
                    u_f = int(round(np.mean([p[0] for p in member_pixels])))
                    v_f = int(round(np.mean([p[1] for p in member_pixels])))
                else:
                    # Fallback: project cluster centroid directly if individual points failed
                    p = radar_to_camera_px(cx_m, cy_m)
                    if p is None:
                        continue
                    u_f = int(round(p[0]))
                    v_f = int(round(p[1]))

                # Draw red circle at projected radar location if within frame bounds
                if 0 <= u_f < OUTPUT_W and 0 <= v_f < OUTPUT_H:
                    cv2.circle(fusion_view, (u_f, v_f), 6, (0, 0, 255), -1)

            # ============ ZONE POLYGON VISUALIZATION ============
            # Overlay zone boundaries on both camera and fusion views for reference
            draw_camera_zones(camera_view)
            draw_camera_zones(fusion_view)

            # ============ ZONE PRESENCE COUNTING ============
            # Initialize counters to track how many radar detections fall in each zone
            # Separate zone variants (IZ1-, IZ1--) are aggregated into single zone counts
            zone_presence = {zone: 0 for zone in CAMERA_ZONE_POLYS.keys()}
            iz1_count, iz2_count = 0, 0  # Aggregated IZ1 and IZ2 variant counts
            cz1_count, cz2_count = 0, 0  # CZ (corridor zone) counts
            tz1_count, tz2_count = 0, 0  # TZ (transition zone) counts

            # ============ ZONE ASSIGNMENT FOR EACH RADAR CLUSTER ============
            for cx, cy, _, members in pts:
                # Project all member points to camera space and filter valid projections
                member_pixels = [radar_to_camera_px(mx, my) for mx, my in members]
                valid_pixels = [p for p in member_pixels if p is not None]
                
                # Calculate mean position in pixel space from valid projected members
                if valid_pixels:
                    u = int(round(np.mean([p[0] for p in valid_pixels])))
                    v = int(round(np.mean([p[1] for p in valid_pixels])))
                else:
                    # If no valid projections, mark as invalid location
                    u = v = None

                # Check if point is within frame bounds and determine which zone it belongs to
                if u is not None and v is not None and 0 <= u < OUTPUT_W and 0 <= v < OUTPUT_H:
                    # Test point against all zone polygons to find which zone it's in
                    for zone_name, zone_pts in CAMERA_ZONE_POLYS.items():
                        if cv2.pointPolygonTest(np.array(zone_pts, dtype=np.float32), (u, v), False) >= 0:
                            # Aggregate zone variant counts (e.g., IZ1-, IZ1-- both count toward IZ1)
                            if zone_name in ["IZ1-", "IZ1--"]:
                                iz1_count += 1
                            elif zone_name in ["IZ2-", "IZ2--"]:
                                iz2_count += 1
                            elif zone_name == "CZ1":
                                cz1_count += 1
                            elif zone_name == "CZ2":
                                cz2_count += 1
                            elif zone_name == "TZ1":
                                tz1_count += 1
                            elif zone_name == "TZ2":
                                tz2_count += 1
                            else:
                                zone_presence[zone_name] += 1
                            break  # Stop checking remaining zones once match found

            # ============ CONSOLIDATE ZONE COUNTS ============
            # Map variant zone counts to primary zone names for display
            zone_presence["IZ1"], zone_presence["IZ2"] = iz1_count, iz2_count
            zone_presence["CZ1"], zone_presence["CZ2"] = cz1_count, cz2_count
            zone_presence["TZ1"], zone_presence["TZ2"] = tz1_count, tz2_count

            # ============ RENDER ZONE OCCUPANCY ON FUSION VIEW ============
            # Display count of radar detections in each zone on the fusion window
            display_order = ["CZ1", "CZ2", "IZ1", "IZ2", "TZ1", "TZ2"]
            start_x, start_y = 10, 50  # Top-left position for text display

            # Render each zone count label with 20-pixel vertical spacing
            for i, zone in enumerate(display_order):
                presence = zone_presence.get(zone, 0)
                cv2.putText(fusion_view, f"{zone}={presence}", (start_x, start_y + i * 20),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 1)

            # ============ TIMESTAMP ANNOTATIONS FOR SYNCHRONIZATION ============
            # Format and display current camera frame timestamp for reference
            camera_time_str = frame_ts.strftime('%H:%M:%S.%f')[:-3]
            cv2.putText(camera_view, f"Camera Time: {camera_time_str}", (10, 25),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
            cv2.putText(camera_view, f"Frame: {frame_idx}", (10, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
            
            # Display previous radar frame timestamp (n-1) for interpolation reference
            if radar_reader.last_frame is not None:
                last_time_str = radar_reader.last_frame["datetime"].strftime('%H:%M:%S.%f')[:-3]
                cv2.putText(radar_view, f"Radar n-1: {last_time_str}", (10, 25),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 1)
            
            # Display current radar frame timestamp (n) - the newer frame boundary
            if radar_reader.current_frame is not None:
                current_time_str = radar_reader.current_frame["datetime"].strftime('%H:%M:%S.%f')[:-3]
                cv2.putText(radar_view, f"Radar n:   {current_time_str}", (10, 45),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
            
            # Display interpolated radar timestamp and camera frame time on fusion view
            # This helps verify temporal synchronization between camera and radar
            interpolated_time_str = radar_frame.get("datetime", frame_ts).strftime('%H:%M:%S.%f')[:-3]
            cv2.putText(fusion_view, f"Interpolated: {interpolated_time_str}", (10, 25),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
            cv2.putText(fusion_view, f"Camera:       {camera_time_str}", (10, 45),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)


            # Display windows
            cv2.imshow("Camera", camera_view)
            cv2.imshow("Radar", radar_view)
            cv2.imshow("Fusion", fusion_view)

            # Handle keyboard input
            key = cv2.waitKey(1) & 0xFF
            if key == 27 or key == ord("q"):
                break
            
            frame_idx += 1
    finally:
        # Cleanup
        print("[CLEANUP] Stopping radar reader...")
        radar_reader.stop()
        print("[CLEANUP] Releasing camera...")
        cap.release()
        cv2.destroyAllWindows()
        print("[CLEANUP] Done")


if __name__ == "__main__":
    main()