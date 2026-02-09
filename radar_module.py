"""
Radar data acquisition and processing module.
Handles TCP connection, frame parsing, buffering, and interpolation.
"""

import socket
import threading
import time
import datetime as dt
from collections import deque
import json
import numpy as np

from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).parent / 'common'))
from common.parseFrame import parseStandardFrame

from config import MAX_MATCH_DIST


class RadarTCPReader:
    """Real-time radar TCP reader with frame buffering and interpolation support."""

    def __init__(self, host, port, buffer_size=100):
        """
        Initialize radar TCP reader.
        
        Args:
            host: Radar server IP address
            port: Radar server port
            buffer_size: Maximum frames to buffer
        """
        self.host = host
        self.port = port
        self.buffer = deque(maxlen=buffer_size)
        self.running = False
        self.lock = threading.Lock()
        self.last_frame = None  # Previous frame for interpolation
        self.current_frame = None  # Latest frame received

    def start(self):
        """Start the TCP reader thread."""
        self.running = True
        self.thread = threading.Thread(target=self._read_loop, daemon=True)
        self.thread.start()

    def stop(self):
        """Stop the TCP reader thread."""
        self.running = False

    def _read_loop(self):
        """Main read loop: connects to radar and processes incoming frames."""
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

                            # Extract frames delimited by magic word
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
        """
        Parse binary frame and update internal state.
        
        Args:
            frame_data: Raw binary frame data
        """
        try:
            parsed = parseStandardFrame(frame_data)
            if not isinstance(parsed, dict) or "pointCloud" not in parsed:
                return

            point_cloud = parsed.get("pointCloud")
            if point_cloud is None or point_cloud.size == 0:
                return

            timestamp = dt.datetime.now()
            objects = []

            # Convert point cloud to dictionary format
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
        """
        Get interpolated radar frame for given timestamp.
        
        Args:
            target_time: Desired timestamp
            
        Returns:
            Interpolated radar frame with objects at target time
        """
        with self.lock:
            if self.current_frame is None:
                return {"objects": [], "datetime": target_time}

            if self.last_frame is None:
                return self.current_frame

            return interpolate_radar_frame(self.last_frame, self.current_frame, target_time)


def load_radar_records(path):
    """
    Load radar records from JSON file (legacy/offline support).
    
    Args:
        path: Path to radar JSON file
        
    Returns:
        List of radar frames sorted by timestamp
    """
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
    """
    Match objects between two frames using greedy nearest-neighbor strategy.
    
    Args:
        objs1: Objects from first frame
        objs2: Objects from second frame
        max_dist: Maximum distance (meters) for valid match
        
    Returns:
        List of (obj1, obj2) pairs; unmatched have None for one element
    """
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

    # Add remaining unmatched objects from second frame
    for j, o2 in enumerate(objs2):
        if j not in used2:
            pairs.append((None, o2))

    return pairs


def interpolate_radar_frame(r1, r2, target_time):
    """
    Interpolate radar frame between two temporal samples.
    
    Args:
        r1: Earlier frame
        r2: Later frame
        target_time: Desired interpolation time
        
    Returns:
        Interpolated frame at target_time
    """
    if r1 is None or r2 is None:
        return r1 or r2

    t1 = r1["datetime"].timestamp()
    t2 = r2["datetime"].timestamp()
    t = target_time.timestamp()

    if t2 == t1:
        return r2

    # Calculate interpolation factor (0.0 = at r1, 1.0 = at r2)
    alpha = (t - t1) / (t2 - t1)
    alpha = max(0.0, min(1.0, alpha))

    objs1 = r1.get("objects", [])
    objs2 = r2.get("objects", [])

    out = {"objects": [], "datetime": target_time}

    # Match objects across frames
    pairs = _match_objects_by_proximity(objs1, objs2, max_dist=MAX_MATCH_DIST)

    for o1, o2 in pairs:
        if o1 is not None and o2 is not None:
            # Both frames have object: interpolate position
            x = (1 - alpha) * float(o1["x"]) + alpha * float(o2["x"])
            y = (1 - alpha) * float(o1["y"]) + alpha * float(o2["y"])
            out["objects"].append({"x": x, "y": y})
        else:
            # Only one frame: use if closer to that frame
            if o1 is not None and alpha < 0.5:
                out["objects"].append({"x": float(o1["x"]), "y": float(o1["y"])})
            elif o2 is not None and alpha >= 0.5:
                out["objects"].append({"x": float(o2["x"]), "y": float(o2["y"])})

    return out
