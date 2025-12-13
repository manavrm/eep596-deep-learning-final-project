"""
Handles YOLO detection and SAM segmentation for bird identification
"""

import os
import torch
import numpy as np
import cv2
from ultralytics import YOLO, SAM
import subprocess
from typing import List, Dict, Tuple, Optional


class BirdDetector:
    """Handles bird detection using YOLO and SAM models"""
    
    def __init__(self, yolo_model_path, sam_model_path):
        self.device = 0 if torch.cuda.is_available() else "cpu"
        self.yolo_model = self._load_yolo_model(yolo_model_path)
        self.sam_model = self._load_sam_model(sam_model_path)
        print(f"Models loaded successfully on device: {self.device}")
    
    def _load_yolo_model(self, model_path):

        if not os.path.exists(model_path):
            print(f"📥 Downloading YOLO model to {model_path}...")
            os.makedirs(os.path.dirname(model_path), exist_ok=True)
            
            from config import YOLO_DOWNLOAD_URL
            try:
                subprocess.run(
                    ["wget", "-O", model_path, YOLO_DOWNLOAD_URL],
                    check=True, 
                    capture_output=True
                )
                print("✅ YOLO model downloaded successfully")
            except subprocess.CalledProcessError as e:
                print(f"❌ Failed to download YOLO model: {e}")
                raise
        
        return YOLO(model_path)
    
    def _load_sam_model(self, model_path):
        return SAM(model_path)
    
    def detect_birds_yolo(self, frame, confidence=0.08, iou=0.4, max_det=100):
        results = self.yolo_model.predict(
            source=frame,
            device=self.device,
            conf=confidence,
            iou=iou,
            max_det=max_det,
            verbose=False
        )[0]
        return results
    
    def filter_bird_detections(self, yolo_results, min_confidence=0.05):

        bird_boxes = []
        bird_confidences = []
        
        if yolo_results and yolo_results.boxes is not None:
            for box in yolo_results.boxes:
                try:
                    cls_id = int(box.cls)
                    confidence = float(box.conf.item()) if hasattr(box.conf, 'item') else float(box.conf)
                    class_name = self.yolo_model.names[cls_id]
                    
                    if class_name == 'bird' and confidence >= min_confidence:
                        bird_boxes.append(box.xyxy[0].cpu().numpy().tolist())
                        bird_confidences.append(confidence)
                except Exception as e:
                    continue
        
        return bird_boxes, bird_confidences
    
    def segment_birds_sam(self, frame, bird_boxes):
        if not bird_boxes:
            return None
        
        try:
            sam_result = self.sam_model.predict(
                source=frame, 
                bboxes=bird_boxes, 
                device=self.device, 
                verbose=False
            )[0]
            return sam_result
        except Exception as e:
            print(f"SAM segmentation error: {e}")
            return None