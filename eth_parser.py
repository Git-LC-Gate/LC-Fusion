#!/usr/bin/env python3
"""
Ethernet TCP Parser for Radar Data - MULTITHREADED VERSION
===========================================================
This is an optimized version that uses separate threads for:
1. Reading frames from TCP (fast)
2. Parsing frames (slow)
3. Writing to JSON (fast)

This architecture prevents parsing delays from causing frame drops.
"""

import socket
import sys
import os
import pathlib
import json
import struct
import time
from datetime import datetime
import logging
import threading
from queue import Queue, Full
import psutil

# Setup parser library path
current_dir = pathlib.Path(__file__).parent
package_dir = current_dir / 'common'
sys.path.insert(0, str(package_dir))

import parser_lib
import parseFrame

# ============================================================================
# CONFIGURATION
# ============================================================================
TCP_IP = "192.168.1.110"
TCP_PORT = 8081
OUTPUT_DIR = "radar_logs"
PARSER_TYPE = "DoubleCOMPort"
UART_MAGIC_WORD = bytearray(b'\x02\x01\x04\x03\x06\x05\x08\x07')
SOCKET_BUFFER_SIZE = 200 * 1024 * 1024  # 200MB

# Queue sizes - adjust based on your needs
RAW_FRAME_QUEUE_SIZE = 1000  # Queue for raw binary frames
PARSED_FRAME_QUEUE_SIZE = 1000  # Queue for parsed frames

# ============================================================================
# LOGGING
# ============================================================================
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - [%(threadName)s] - %(message)s'
)
logger = logging.getLogger(__name__)

# ============================================================================
# MULTITHREADED TCP CLIENT
# ============================================================================
class MultithreadedRadarTCPClient:
    """
    Multithreaded TCP client with separate threads for:
    - Reading frames from TCP
    - Parsing binary frames
    - Writing JSON to file
    """
    
    def __init__(self, host, port, output_dir, parser_type):
        self.host = host
        self.port = port
        self.output_dir = output_dir
        self.parser_type = parser_type
        self.socket = None
        self.running = False
        
        # Queues for inter-thread communication
        self.raw_frame_queue = Queue(maxsize=RAW_FRAME_QUEUE_SIZE)
        self.parsed_frame_queue = Queue(maxsize=PARSED_FRAME_QUEUE_SIZE)
        
        # Statistics
        self.frames_read = 0
        self.frames_parsed = 0
        self.frames_written = 0
        self.frames_dropped = 0
        
        # Create output directory
        os.makedirs(self.output_dir, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.current_file = os.path.join(self.output_dir, f"radar_data_{timestamp}.json")
        logger.info(f"Output file: {self.current_file}")
        
    def connect(self):
        """Establish TCP connection"""
        try:
            self.socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            self.socket.settimeout(5.0)
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, SOCKET_BUFFER_SIZE)
            self.socket.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            
            logger.info(f"Connecting to {self.host}:{self.port}...")
            self.socket.connect((self.host, self.port))
            logger.info("Connected successfully!")
            return True
        except Exception as e:
            logger.error(f"Connection failed: {e}")
            return False
    
    def disconnect(self):
        """Close TCP connection"""
        if self.socket:
            try:
                self.socket.close()
            except:
                pass
            self.socket = None
    
    def read_bytes(self, num_bytes):
        """Read exact number of bytes from socket"""
        data = bytearray()
        while len(data) < num_bytes:
            chunk = self.socket.recv(num_bytes - len(data))
            if not chunk:
                raise ConnectionError("Connection closed")
            data.extend(chunk)
        return data
    
    def find_magic_word(self):
        """Find magic word in stream"""
        index = 0
        frameData = bytearray(b'')
        
        while True:
            magicByte = self.socket.recv(1)
            if len(magicByte) < 1:
                continue
            
            if magicByte[0] == UART_MAGIC_WORD[index]:
                index += 1
                frameData.append(magicByte[0])
                if index == 8:
                    return frameData
            else:
                if index == 0:
                    continue
                index = 0
                frameData = bytearray(b'')
    
    def read_frame(self):
        """Read complete frame from TCP"""
        frameData = self.find_magic_word()
        versionBytes = self.read_bytes(4)
        frameData += versionBytes
        lengthBytes = self.read_bytes(4)
        frameData += lengthBytes
        frameLength = int.from_bytes(lengthBytes, byteorder='little') - 16
        frameData += self.read_bytes(frameLength)
        return frameData
    
    # ========================================================================
    # THREAD 1: TCP Reader (Fast - just reads and queues)
    # ========================================================================
    def tcp_reader_thread(self):
        """
        Thread that reads frames from TCP as fast as possible
        and queues them for parsing
        """
        logger.info("TCP Reader thread started")
        
        while self.running:
            try:
                # Read frame from TCP
                frameData = self.read_frame()
                self.frames_read += 1
                
                # Try to queue it (non-blocking)
                try:
                    self.raw_frame_queue.put(frameData, block=False)
                except Full:
                    # Queue is full - drop frame
                    self.frames_dropped += 1
                    if self.frames_dropped % 100 == 0:
                        logger.warning(f"Dropped {self.frames_dropped} frames (queue full)")
                
            except ConnectionError:
                logger.error("Connection lost in reader thread")
                break
            except Exception as e:
                logger.error(f"Error in reader thread: {e}")
                continue
        
        logger.info(f"TCP Reader thread stopped. Read {self.frames_read} frames")
    
    # ========================================================================
    # THREAD 2: Parser (Slow - processes frames)
    # ========================================================================
    def parser_thread(self):
        """
        Thread that parses raw frames from queue
        This is the slow operation that was causing bottleneck
        """
        logger.info("Parser thread started")
        
        while self.running or not self.raw_frame_queue.empty():
            try:
                # Get raw frame from queue (with timeout)
                frameData = self.raw_frame_queue.get(timeout=1.0)
                
                # Parse the frame
                parsed_data = parser_lib.parse_frame(frameData, self.parser_type)
                
                if parsed_data and parsed_data.get('error', 0) == 0:
                    # Format as JSON
                    json_output = self.format_json_output(parsed_data)
                    
                    # Queue for writing
                    self.parsed_frame_queue.put(json_output, block=True)
                    self.frames_parsed += 1
                
            except Exception as e:
                if "Empty" not in str(e):  # Ignore queue empty timeout
                    logger.error(f"Error in parser thread: {e}")
                continue
        
        logger.info(f"Parser thread stopped. Parsed {self.frames_parsed} frames")
    
    # ========================================================================
    # THREAD 3: File Writer (Fast - just writes JSON)
    # ========================================================================
    def writer_thread(self):
        """
        Thread that writes parsed JSON to file
        """
        logger.info("Writer thread started")
        
        with open(self.current_file, 'a') as f:
            while self.running or not self.parsed_frame_queue.empty():
                try:
                    # Get parsed JSON from queue
                    json_line = self.parsed_frame_queue.get(timeout=1.0)
                    
                    # Write to file
                    f.write(json_line + '\n')
                    self.frames_written += 1
                    
                    # Log progress
                    if self.frames_written % 100 == 0:
                        f.flush()
                        os.fsync(f.fileno())  # Force OS to write to disk
                        logger.info(f"Written {self.frames_written} frames | "
                                  f"Read: {self.frames_read} | "
                                  f"Parsed: {self.frames_parsed} | "
                                  f"Dropped: {self.frames_dropped}")
                    
                except Exception as e:
                    if "Empty" not in str(e):
                        logger.error(f"Error in writer thread: {e}")
                    continue
        
        logger.info(f"Writer thread stopped. Wrote {self.frames_written} frames")
    
    def format_json_output(self, parsed_data):
        """Format parsed data as JSON"""
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
        objects = []
        
        if 'pointCloud' in parsed_data and 'numDetectedPoints' in parsed_data:
            num_points = parsed_data['numDetectedPoints']
            point_cloud = parsed_data['pointCloud']
            
            for i in range(num_points):
                obj = {
                    "x": round(float(point_cloud[i, 0]), 3),
                    "y": round(float(point_cloud[i, 1]), 3),
                    "z": round(float(point_cloud[i, 2]), 3),
                    "vx": round(float(point_cloud[i, 3]), 3),
                    "snr": round(float(point_cloud[i, 4]), 1),
                    "noise": round(float(point_cloud[i, 5]), 1)
                }
                objects.append(obj)
        
        output = {"timestamp": timestamp, "objects": objects}
        return json.dumps(output, separators=(',', ':'))
    
    def start(self):
        """Start all threads and run"""
        if not self.connect():
            return
        
        self.running = True
        
        # Start all three threads
        reader = threading.Thread(target=self.tcp_reader_thread, name="TCPReader", daemon=True)
        parser = threading.Thread(target=self.parser_thread, name="Parser", daemon=True)
        writer = threading.Thread(target=self.writer_thread, name="Writer", daemon=True)
        
        reader.start()
        parser.start()
        writer.start()
        
        try:
            # Wait for user interrupt
            while self.running:
                # Monitor memory usage
                mem = psutil.virtual_memory()
                if mem.percent > 90:
                    logger.critical(f"Memory usage critical ({mem.percent}%)! Shutting down to prevent crash.")
                    self.running = False
                    break
                time.sleep(1)
        except KeyboardInterrupt:
            logger.info("Shutting down...")
            self.running = False
        
        # Wait for threads to finish
        logger.info("Waiting for threads to finish...")
        reader.join(timeout=5)
        parser.join(timeout=10)
        writer.join(timeout=10)
        
        self.disconnect()
        
        # Final statistics
        logger.info("=" * 60)
        logger.info("FINAL STATISTICS:")
        logger.info(f"  Frames Read:    {self.frames_read}")
        logger.info(f"  Frames Parsed:  {self.frames_parsed}")
        logger.info(f"  Frames Written: {self.frames_written}")
        logger.info(f"  Frames Dropped: {self.frames_dropped}")
        logger.info(f"  Success Rate:   {(self.frames_written/self.frames_read*100) if self.frames_read > 0 else 0:.1f}%")
        logger.info("=" * 60)

# ============================================================================
# MAIN
# ============================================================================
def main():
    logger.info("=" * 60)
    logger.info("Multithreaded Radar Ethernet TCP Parser")
    logger.info("=" * 60)
    logger.info(f"TCP Server: {TCP_IP}:{TCP_PORT}")
    logger.info(f"Output Directory: {OUTPUT_DIR}")
    logger.info(f"Parser Type: {PARSER_TYPE}")
    logger.info(f"Queue Sizes: Raw={RAW_FRAME_QUEUE_SIZE}, Parsed={PARSED_FRAME_QUEUE_SIZE}")
    logger.info("=" * 60)
    
    client = MultithreadedRadarTCPClient(TCP_IP, TCP_PORT, OUTPUT_DIR, PARSER_TYPE)
    client.start()

if __name__ == "__main__":
    main()