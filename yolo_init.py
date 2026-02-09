#!/usr/bin/env python3
from ultralytics import YOLO


def init_yolo(model_path):
    return YOLO(model_path)
