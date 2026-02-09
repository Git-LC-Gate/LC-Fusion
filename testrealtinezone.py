#!/usr/bin/env python3
import cv2
import time
import datetime as dt
import numpy as np

import config
import radar_reader as rr
import fusion_utils as fu
import homography as hg
import yolo_init as yi


def mouse_callback(event, x, y, flags, param):
    if event == cv2.EVENT_LBUTTONDOWN:
        window_name = param
        print(f"\n[{window_name}] Clicked at Pixel: X={x}, Y={y}")
        if window_name == "Radar":
            meters_x = config.X_MIN + (x / config.OUTPUT_W) * (config.X_MAX - config.X_MIN)
            meters_y = config.Y_MAX - (y / config.OUTPUT_H) * (config.Y_MAX - config.Y_MIN)
            print(f"[{window_name}] Meters: X={meters_x:.2f}m, Y={meters_y:.2f}m")


def main():
    yolo = yi.init_yolo(config.YOLO_MODEL_PATH)

    print(f"[CAMERA] Connecting to {config.CAMERA_RTSP}...")
    cap = cv2.VideoCapture(config.CAMERA_RTSP)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    if not cap.isOpened():
        print(f"[ERROR] Failed to open camera: {config.CAMERA_RTSP}")
        return

    print("[CAMERA] Connected!")
    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps == 0:
        fps = 30

    print(f"[RADAR] Starting TCP reader for {config.RADAR_HOST}:{config.RADAR_PORT}...")
    radar_reader = rr.RadarTCPReader(config.RADAR_HOST, config.RADAR_PORT, buffer_size=100)
    radar_reader.start()

    print("[RADAR] Waiting for first radar frame...")
    start_wait = time.time()
    while radar_reader.current_frame is None and time.time() - start_wait < 10:
        time.sleep(0.1)

    if radar_reader.current_frame is None:
        print("[WARNING] No radar data received. Continuing anyway...")

    frame_idx = 0

    cv2.namedWindow("Camera")
    cv2.namedWindow("Radar")
    cv2.namedWindow("Fusion")
    cv2.setMouseCallback("Camera", mouse_callback, "Camera")
    cv2.setMouseCallback("Radar", mouse_callback, "Radar")

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("[CAMERA] Stream ended or disconnected")
                break

            frame_ts = dt.datetime.now()
            print(f"Frame {frame_idx}: Camera Time: {frame_ts.strftime('%H:%M:%S.%f')[:-3]}", end=" | ")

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

            frame = cv2.resize(frame, (config.OUTPUT_W, config.OUTPUT_H))
            camera_view = frame.copy()
            fusion_view = frame.copy()
            radar_view = np.zeros_like(frame)

            fu.draw_radar_grid(radar_view)
            fu.draw_radar_points(radar_view, radar_frame)

            res = yolo.predict(frame, conf=0.25, verbose=False)[0]
            boxes = res.boxes.xyxy.cpu().numpy().astype(int)
            for b in boxes:
                cv2.rectangle(camera_view, (b[0],b[1]), (b[2],b[3]), (255,0,0), 2)
                cv2.rectangle(fusion_view, (b[0],b[1]), (b[2],b[3]), (255,0,0), 2)

            pts = fu.cluster_radar_points(radar_frame)
            for cx_m, cy_m, cid, members in pts:
                member_pixels = []
                for mx, my in members:
                    p = hg.radar_to_camera_px(mx, my)
                    if p is not None:
                        member_pixels.append((p[0], p[1]))

                if member_pixels:
                    u_f = int(round(np.mean([p[0] for p in member_pixels])))
                    v_f = int(round(np.mean([p[1] for p in member_pixels])))
                else:
                    p = hg.radar_to_camera_px(cx_m, cy_m)
                    if p is None:
                        continue
                    u_f = int(round(p[0]))
                    v_f = int(round(p[1]))

                if 0 <= u_f < config.OUTPUT_W and 0 <= v_f < config.OUTPUT_H:
                    cv2.circle(fusion_view, (u_f, v_f), 6, (0, 0, 255), -1)

            hg.draw_camera_zones(camera_view)
            hg.draw_camera_zones(fusion_view)

            zone_presence = {zone: 0 for zone in config.CAMERA_ZONE_POLYS.keys()}
            iz1_count = iz2_count = cz1_count = cz2_count = tz1_count = tz2_count = 0

            for cx, cy, _, members in pts:
                member_pixels = [hg.radar_to_camera_px(mx, my) for mx, my in members]
                valid_pixels = [p for p in member_pixels if p is not None]
                if valid_pixels:
                    u = int(round(np.mean([p[0] for p in valid_pixels])))
                    v = int(round(np.mean([p[1] for p in valid_pixels])))
                else:
                    u = v = None

                if u is not None and v is not None and 0 <= u < config.OUTPUT_W and 0 <= v < config.OUTPUT_H:
                    for zone_name, zone_pts in config.CAMERA_ZONE_POLYS.items():
                        if cv2.pointPolygonTest(np.array(zone_pts, dtype=np.float32), (u, v), False) >= 0:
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
                            break

            zone_presence["IZ1"], zone_presence["IZ2"] = iz1_count, iz2_count
            zone_presence["CZ1"], zone_presence["CZ2"] = cz1_count, cz2_count
            zone_presence["TZ1"], zone_presence["TZ2"] = tz1_count, tz2_count

            display_order = ["CZ1", "CZ2", "IZ1", "IZ2", "TZ1", "TZ2"]
            start_x, start_y = 10, 50
            for i, zone in enumerate(display_order):
                presence = zone_presence.get(zone, 0)
                cv2.putText(fusion_view, f"{zone}={presence}", (start_x, start_y + i * 20),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,0), 1)

            cv2.imshow("Camera", camera_view)
            cv2.imshow("Radar", radar_view)
            cv2.imshow("Fusion", fusion_view)

            key = cv2.waitKey(1) & 0xFF
            if key == 27 or key == ord("q"):
                break

            frame_idx += 1
    finally:
        print("[CLEANUP] Stopping radar reader...")
        radar_reader.stop()
        print("[CLEANUP] Releasing camera...")
        cap.release()
        cv2.destroyAllWindows()
        print("[CLEANUP] Done")
print(cv2.getBuildInformation())


if __name__ == "__main__":
    main()