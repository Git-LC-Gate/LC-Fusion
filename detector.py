"""
Object detection module using YOLO.
"""

from ultralytics import YOLO
from config import YOLO_MODEL_PATH


def init_yolo():
    """
    Initialize and return YOLO detector.
    
    Returns:
        YOLO model instance loaded with configured weights
    """
    return YOLO(YOLO_MODEL_PATH)
