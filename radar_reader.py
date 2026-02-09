#!/usr/bin/env python3
import socket
import time
import datetime as dt
import threading
from collections import deque
import json
import numpy as np
from pathlib import Path
import sys

from config import MAX_MATCH_DIST

# ensure common module is importable
sys.path.insert(0, str(Path(__file__).parent / 'common'))
from common.parseFrame import parseStandardFrame


class RadarTCPReader:
    """Real-time radar TCP reader that maintains a buffer of recent frames"""
    def __init__(self, host, port, buffer_size=100):
        self.host = host
        self.port = port
        self.buffer = deque(maxlen=buffer_size)
        self.running = False
        self.lock = threading.Lock()
        self.last_frame = None
        self.current_frame = None

    def start(self):
        self.running = True
        self.thread = threading.Thread(target=self._read_loop, daemon=True)
        self.thread.start()

    def stop(self):
        self.running = False

    def _read_loop(self):
        MAGIC_WORD = bytearray(b'\x02\x01\x04\x03\x06\x05\x08\x07')

        while self.running:
            try:
                with socket.create_connection((self.host, self.port), timeout=5.0) as sock:
                    sock.settimeout(1.0)
                    print(f"[RADAR] Connected to {self.host}:{self.port}")
                    buffer = b""

                    while self.running:
                        try:
                            chunk = sock.recv(4096)
                            if not chunk:
                                print("[RADAR] Connection closed")
                                break
                            buffer += chunk

                            # Look for magic word
                            while True:
                                magic_idx = buffer.find(MAGIC_WORD)
                                if magic_idx == -1:
                                    break

                                next_magic = buffer.find(MAGIC_WORD, magic_idx + 1)
                                if next_magic == -1:
                                    break

                                frame_data = buffer[magic_idx:next_magic]
                                buffer = buffer[next_magic:]

                                if len(frame_data) > 8:
                                    self._process_frame(frame_data)
                        except socket.timeout:
                            continue
            except Exception as e:
                print(f"[RADAR] Connection error: {e}")
                time.sleep(2)

    def _process_frame(self, frame_data):
        try:
            parsed = parseStandardFrame(frame_data)
            if not isinstance(parsed, dict) or "pointCloud" not in parsed:
                return

            point_cloud = parsed.get("pointCloud")
            if point_cloud is None or point_cloud.size == 0:
                return

            timestamp = dt.datetime.now()
            objects = []

            for point in point_cloud:
                obj = {
                    "x": float(point[0]),
                    "y": float(point[1]),
                    "z": float(point[2]),
                    "vx": float(point[3]),
                    "snr": float(point[4]) if len(point) > 4 else None,
                    "noise": float(point[5]) if len(point) > 5 else None,
                }
                objects.append(obj)

            if objects:
                frame = {"objects": objects, "datetime": timestamp}
                with self.lock:
                    self.last_frame = self.current_frame
                    self.current_frame = frame
                    self.buffer.append(frame)
        except Exception as e:
            print(f"[RADAR] Frame parsing error: {e}")

    def get_frame_for_time(self, target_time):
        with self.lock:
            if self.current_frame is None:
                return {"objects": [], "datetime": target_time}

            if self.last_frame is None:
                return self.current_frame

            return interpolate_radar_frame(self.last_frame, self.current_frame, target_time)


def load_radar_records(path):
    records = []
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            try:
                d = json.loads(line.strip())
                ts = d.get("timestamp")
                if not ts:
                    continue
                d["datetime"] = dt.datetime.strptime(ts, "%Y-%m-%d %H:%M:%S.%f")
                records.append(d)
            except:
                continue
    records.sort(key=lambda r: r["datetime"])
    print(f"✓ Loaded {len(records)} radar frames")
    return records


def _match_objects_by_proximity(objs1, objs2, max_dist=MAX_MATCH_DIST):
    if not objs1 and not objs2:
        return []
    if not objs1:
        return [(None, o2) for o2 in objs2]
    if not objs2:
        return [(o1, None) for o1 in objs1]

    used2 = set()
    pairs = []

    for o1 in objs1:
        x1, y1 = float(o1.get("x", 0.0)), float(o1.get("y", 0.0))
        best_j = None
        best_d2 = float("inf")
        for j, o2 in enumerate(objs2):
            if j in used2:
                continue
            x2, y2 = float(o2.get("x", 0.0)), float(o2.get("y", 0.0))
            d2 = (x1 - x2) ** 2 + (y1 - y2) ** 2
            if d2 < best_d2:
                best_d2 = d2
                best_j = j
        if best_j is not None and best_d2 <= (max_dist ** 2):
            pairs.append((o1, objs2[best_j]))
            used2.add(best_j)
        else:
            pairs.append((o1, None))

    for j, o2 in enumerate(objs2):
        if j not in used2:
            pairs.append((None, o2))

    return pairs


def interpolate_radar_frame(r1, r2, target_time):
    if r1 is None or r2 is None:
        return r1 or r2

    t1 = r1["datetime"].timestamp()
    t2 = r2["datetime"].timestamp()
    t = target_time.timestamp()

    if t2 == t1:
        return r2

    alpha = (t - t1) / (t2 - t1)
    alpha = max(0.0, min(1.0, alpha))

    objs1 = r1.get("objects", [])
    objs2 = r2.get("objects", [])

    out = {"objects": [], "datetime": target_time}

    pairs = _match_objects_by_proximity(objs1, objs2, max_dist=MAX_MATCH_DIST)

    for o1, o2 in pairs:
        if o1 is not None and o2 is not None:
            x = (1 - alpha) * float(o1["x"]) + alpha * float(o2["x"])
            y = (1 - alpha) * float(o1["y"]) + alpha * float(o2["y"])
            out["objects"].append({"x": x, "y": y})
        else:
            if o1 is not None and alpha < 0.5:
                out["objects"].append({"x": float(o1["x"]), "y": float(o1["y"])})
            elif o2 is not None and alpha >= 0.5:
                out["objects"].append({"x": float(o2["x"]), "y": float(o2["y"])})

    return out
