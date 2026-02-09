"""
Standalone radar Ethernet (TCP/Telnet-style) receiver that clusters radar
points with DBSCAN and exposes the results for plotting/logging.

This script reuses the DBSCAN processing logic and integrates with the
existing binary frame parser (parseFrame) to decode TLV-formatted radar data.
"""
from __future__ import annotations

import datetime as dt
import json
import socket
import time
import struct
from pathlib import Path
from typing import Any, Dict, Generator, List, Optional

import numpy as np
from sklearn.cluster import DBSCAN
from shapely.geometry import Point, Polygon

# Import the binary frame parser
from common.parseFrame import parseStandardFrame
from common.tlv_defines import MMWDEMO_OUTPUT_MSG_DETECTED_POINTS, MMWDEMO_OUTPUT_EXT_MSG_DETECTED_POINTS

# Hardcoded runtime configuration
RADAR_HOST = "192.168.1.109"
RADAR_PORT = 8081
ZONE_FILE = Path("zone_JSON") / "Zone_1.5m_Upd.json"
DBSCAN_EPS = 0.9
DBSCAN_MIN_SAMPLES = 2
ENABLE_CLUSTERING = True

# Exposed variable that holds the most recent clustered/zone-segregated payload
clustered_zone_output: List[Dict[str, Any]] = []


def log(message: str) -> None:
    """Print a log message with a system timestamp."""
    stamp = dt.datetime.now().isoformat(timespec="milliseconds")
    print(f"[{stamp}] {message}", flush=True)


def load_zones_from_json(path: Path) -> List[Dict[str, Any]]:
    """
    Load radar zones from a JSON file using polygon points directly.
    
    Supports two formats:
    1. {"zones": [{"name": "...", "points": [[x,y], ...]}, ...]}
    2. {"CZ1": [[x,y], ...], "CZ2": [[x,y], ...], ...}
    
    Zones are stored with their polygon geometry for point-in-polygon checks.
    """
    try:
        with path.open("r", encoding="utf-8") as handle:
            data = json.load(handle)
    except Exception as exc:
        log(f"Warning: failed to load zones: {exc}")
        return []

    converted: List[Dict[str, Any]] = []
    
    # Check if it's the standard format with "zones" key
    if isinstance(data, dict) and "zones" in data:
        zones = data.get("zones", [])
        for zone in zones:
            name = zone.get("name", "")
            points = zone.get("points", [])
            if len(points) < 3:
                continue
            try:
                polygon = Polygon(points)
                converted.append(
                    {
                        "name": name,
                        "points": points,
                        "polygon": polygon,
                    }
                )
            except Exception as exc:
                log(f"Warning: failed to create polygon for zone {name}: {exc}")
                continue
    # Otherwise, treat each key as a zone name with points as value
    elif isinstance(data, dict):
        for zone_name, points in data.items():
            if not isinstance(points, list) or len(points) < 3:
                continue
            try:
                polygon = Polygon(points)
                converted.append(
                    {
                        "name": zone_name,
                        "points": points,
                        "polygon": polygon,
                    }
                )
            except Exception as exc:
                log(f"Warning: failed to create polygon for zone {zone_name}: {exc}")
                continue
    
    log(f"Loaded {len(converted)} zones from {path}")
    return converted


def point_in_zone(x: float, y: float, zones: List[Dict[str, Any]]) -> Optional[str]:
    """
    Check if a point (x, y) is within any zone polygon.
    Returns the zone name if found, None otherwise.
    """
    point = Point(x, y)
    for zone in zones:
        polygon = zone.get("polygon")
        if polygon and polygon.contains(point):
            return zone.get("name")
    return None


def process_binary_frame(
    binary_data: bytes,
    zones: List[Dict[str, Any]],
    dbscan_eps: float = 0.9,
    dbscan_min_samples: int = 2,
    enable_clustering: bool = True,
) -> Dict[str, Any]:
    """Process binary radar frame data with DBSCAN clustering and zone classification."""
    try:
        # Parse the binary TLV frame
        parsed = parseStandardFrame(binary_data)
        if not isinstance(parsed, dict) or "pointCloud" not in parsed:
            return {"timestamp": "", "objects": []}
        
        point_cloud = parsed.get("pointCloud")
        if point_cloud is None or point_cloud.size == 0:
            return {"timestamp": "", "objects": []}
        
        timestamp = parsed.get("frameNum", "")
        
        # Convert point cloud to array format [x, y, z, vx]
        # pointCloud is a numpy array with shape (numPoints, 7)
        # Columns: [X, Y, Z, Doppler, SNR, Noise, TrackIndex]
        input_objects = []
        for point in point_cloud:
            obj = {
                "x": float(point[0]),
                "y": float(point[1]),
                "z": float(point[2]),
                "vx": float(point[3]),  # Doppler/velocity
                "snr": float(point[4]) if len(point) > 4 else None,
                "noise": float(point[5]) if len(point) > 5 else None,
            }
            input_objects.append(obj)
        
        if not input_objects:
            return {"timestamp": str(timestamp) if timestamp else "", "objects": []}
        
        # Rest of processing continues as before
        points = []
        meta: List[Dict[str, Any]] = []
        for obj in input_objects:
            try:
                x = float(obj.get("x", 0.0))
                y = float(obj.get("y", 0.0))
                z = float(obj.get("z", 0.0))
                vx = float(obj.get("vx", 0.0))
            except (TypeError, ValueError):
                continue
            points.append([x, y, z, vx])
            meta.append({"snr": obj.get("snr"), "noise": obj.get("noise")})

        if not points:
            return {"timestamp": str(timestamp) if timestamp else "", "objects": []}

        points_array = np.array(points)
        print(f"DEBUG: points_array shape={points_array.shape}, data=\n{points_array}")
        output_objects: List[Dict[str, Any]] = []
        zone_object_counters: Dict[str, int] = {}

        def _build_object_id(zone_name: Optional[str]) -> str:
            zone_key = zone_name.lower() if zone_name else "obj"
            zone_object_counters.setdefault(zone_key, 0)
            zone_object_counters[zone_key] += 1
            return f"{zone_key}{zone_object_counters[zone_key]}"

        def _append_output_object(
            zone_name: Optional[str],
            x_val: float,
            y_val: float,
            z_val: float,
            vx_val: float,
            count: int,
            extra_meta: Optional[Dict[str, Any]] = None,
        ):
            zone_label = zone_name if zone_name else "UNKNOWN"
            obj_payload = {
                "id": _build_object_id(zone_label),
                "x": x_val,
                "y": y_val,
                "z": z_val,
                "vx": vx_val,
                "zone": zone_label,
                "point_count": count,
            }
            if timestamp:
                obj_payload["timestamp"] = timestamp
            if extra_meta:
                obj_payload.update(extra_meta)
            output_objects.append(obj_payload)

        if enable_clustering:
            coordinates = points_array[:, :2]
            dbscan = DBSCAN(eps=dbscan_eps, min_samples=dbscan_min_samples)
            cluster_labels = dbscan.fit_predict(coordinates)

            unique_clusters = set(cluster_labels)
            unique_clusters.discard(-1)

            for cluster_id in sorted(unique_clusters):
                cluster_mask = cluster_labels == cluster_id
                cluster_points = points_array[cluster_mask]

                first_point = cluster_points[0]
                rep_x = float(first_point[0])
                rep_y = float(first_point[1])
                rep_z = float(first_point[2])
                rep_vx = float(first_point[3])
                point_count = int(len(cluster_points))

                assigned_zone = point_in_zone(rep_x, rep_y, zones)

                extra_meta = {}
                if meta:
                    cluster_meta = [meta[idx] for idx, mask in enumerate(cluster_mask) if mask]
                    if cluster_meta:
                        first_meta = cluster_meta[0]
                        if isinstance(first_meta.get("snr"), (int, float)):
                            extra_meta["snr"] = float(first_meta["snr"])
                        if isinstance(first_meta.get("noise"), (int, float)):
                            extra_meta["noise"] = float(first_meta["noise"])

                _append_output_object(
                    assigned_zone, rep_x, rep_y, rep_z, rep_vx, point_count, extra_meta=extra_meta
                )
        else:
            for idx, point in enumerate(points_array):
                x_val, y_val, z_val, vx_val = point
                assigned_zone = point_in_zone(float(x_val), float(y_val), zones)

                extra_meta = {}
                if idx < len(meta):
                    extra_meta.update({k: v for k, v in meta[idx].items() if k in {"snr", "noise"}})

                _append_output_object(
                    assigned_zone, float(x_val), float(y_val), float(z_val), float(vx_val), 1, extra_meta=extra_meta
                )

        return {"timestamp": str(timestamp) if timestamp else "", "objects": output_objects}
        
    except Exception as exc:
        print(f"DEBUG: Error parsing frame: {exc}")
        return {"timestamp": "", "objects": []}


def radar_tcp_stream(
    host: str,
    port: int,
    reconnect_delay: float = 3.0,
) -> Generator[bytes, None, None]:
    """
    Yield binary frames from the radar TCP endpoint.
    
    Radar frames are separated by a magic word marker.
    """
    MAGIC_WORD = bytearray(b'\x02\x01\x04\x03\x06\x05\x08\x07')
    
    while True:
        try:
            with socket.create_connection((host, port), timeout=5.0) as sock:
                sock.settimeout(1.0)
                log(f"Connected to radar @ {host}:{port}")
                buffer = b""
                while True:
                    try:
                        chunk = sock.recv(4096)
                        if not chunk:
                            log("Radar connection closed by peer")
                            break
                        buffer += chunk
                        
                        # Look for magic word in buffer
                        while True:
                            magic_idx = buffer.find(MAGIC_WORD)
                            if magic_idx == -1:
                                break
                            
                            # Extract frame up to next magic word or keep buffering
                            next_magic = buffer.find(MAGIC_WORD, magic_idx + 1)
                            if next_magic == -1:
                                # Keep buffering for complete frame
                                break
                            
                            # Yield frame (from current magic to next magic)
                            frame = buffer[magic_idx:next_magic]
                            buffer = buffer[next_magic:]
                            if len(frame) > 8:  # Valid frame has more than just magic word
                                yield frame
                    except socket.timeout:
                        continue
        except KeyboardInterrupt:
            log("Interrupted by user, stopping radar stream")
            return
        except Exception as exc:
            log(f"Radar connection error: {exc}")
            time.sleep(reconnect_delay)


def main() -> None:
    global clustered_zone_output
    zones = load_zones_from_json(ZONE_FILE)

    log(f"Starting radar TCP receiver against {RADAR_HOST}:{RADAR_PORT}")
    for binary_frame in radar_tcp_stream(RADAR_HOST, RADAR_PORT):
        processed = process_binary_frame(
            binary_frame,
            zones,
            dbscan_eps=DBSCAN_EPS,
            dbscan_min_samples=DBSCAN_MIN_SAMPLES,
            enable_clustering=ENABLE_CLUSTERING,
        )
        clustered_zone_output = processed.get("objects", [])
        log(f"clustered_zone_output={clustered_zone_output}")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        log("Shutting down")
