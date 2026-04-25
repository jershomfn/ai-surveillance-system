#!/usr/bin/env python3

import cv2
import numpy as np
import torch
from ultralytics import YOLO
from collections import deque, defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import List, Tuple, Dict, Optional
import sys
import time
import winsound
import threading
from pathlib import Path
import math

@dataclass
class Vehicle:
    track_id: int
    centroids: deque = field(default_factory=lambda: deque(maxlen=30))
    bboxes: deque = field(default_factory=lambda: deque(maxlen=30))
    velocities: deque = field(default_factory=lambda: deque(maxlen=30))
    optical_flows: deque = field(default_factory=lambda: deque(maxlen=30))
    last_seen: int = 0
    age: int = 0

@dataclass
class FireRegion:
    region_id: int
    persistence_count: int
    bbox: Tuple[int, int, int, int]
    last_seen: int
    alert_sent: bool

@dataclass
class CollisionEvent:
    vehicle_ids: Tuple[int, int]
    collision_point: Tuple[float, float]
    severity: float
    timestamp: datetime
    persistence_time: float = 1.5

@dataclass
class VehiclePairHistory:
    pair_key: Tuple[int, int]
    iou_history: deque = field(default_factory=lambda: deque(maxlen=5))
    distance_history: deque = field(default_factory=lambda: deque(maxlen=5))
    last_update: int = 0

@dataclass
class PanicEvent:
    timestamp: datetime
    motion_level: float
    variance_level: float
    num_persons: int
    severity: float
    persistence_time: float = 1.5

class VehicleDetector:
    def __init__(self, target_width: int = 640):
        self.model = YOLO('yolov8s.pt')
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.model.to(self.device)
        self.vehicle_classes = {2, 3, 5, 7}
        self.person_class = 0
        self.target_width = target_width
        self.scale_factor = 1.0
    
    def detect(self, frame: np.ndarray) -> Tuple[List[Tuple[Tuple[int, int, int, int], float]], int, np.ndarray]:
        h, w = frame.shape[:2]
        
        if w != self.target_width:
            self.scale_factor = w / self.target_width
            resized = cv2.resize(frame, (self.target_width, int(h * self.target_width / w)))
        else:
            self.scale_factor = 1.0
            resized = frame
        
        results = self.model(resized, conf=0.45, verbose=False, device=self.device)
        
        vehicles = []
        person_count = 0
        
        for result in results:
            if result.boxes is not None:
                for box in result.boxes:
                    class_id = int(box.cls[0].item())
                    
                    if class_id in self.vehicle_classes:
                        confidence = float(box.conf[0].item())
                        x1, y1, x2, y2 = [int(v * self.scale_factor) for v in box.xyxy[0]]
                        vehicles.append(((x1, y1, x2, y2), confidence))
                    elif class_id == self.person_class:
                        person_count += 1
        
        return vehicles, person_count, resized

class TrackingManager:
    def __init__(self):
        self.vehicles: Dict[int, Vehicle] = {}
        self.next_id = 1
        self.frame_count = 0
    
    def _iou(self, box1: Tuple, box2: Tuple) -> float:
        x1a, y1a, x2a, y2a = box1
        x1b, y1b, x2b, y2b = box2
        
        xi1, yi1 = max(x1a, x1b), max(y1a, y1b)
        xi2, yi2 = min(x2a, x2b), min(y2a, y2b)
        
        inter = max(0, xi2 - xi1) * max(0, yi2 - yi1)
        area_a = (x2a - x1a) * (y2a - y1a)
        area_b = (x2b - x1b) * (y2b - y1b)
        union = area_a + area_b - inter
        
        return inter / union if union > 0 else 0.0
    
    def _centroid(self, bbox: Tuple) -> Tuple[float, float]:
        x1, y1, x2, y2 = bbox
        return ((x1 + x2) / 2.0, (y1 + y2) / 2.0)
    
    def _velocity(self, curr: Tuple[float, float], prev: Tuple[float, float]) -> float:
        dx, dy = curr[0] - prev[0], curr[1] - prev[1]
        return np.sqrt(dx*dx + dy*dy)
    
    def update(self, detections: List[Tuple[Tuple, float]]) -> Dict[int, Vehicle]:
        self.frame_count += 1
        matched = set()
        
        for bbox, conf in detections:
            best_iou, best_id = 0.0, None
            
            for vid, vehicle in self.vehicles.items():
                if vid in matched or len(vehicle.bboxes) == 0:
                    continue
                iou = self._iou(bbox, vehicle.bboxes[-1])
                if iou > best_iou and iou > 0.3:
                    best_iou, best_id = iou, vid
            
            centroid = self._centroid(bbox)
            
            if best_id is not None:
                v = self.vehicles[best_id]
                v.bboxes.append(bbox)
                v.centroids.append(centroid)
                v.last_seen = self.frame_count
                v.age += 1
                matched.add(best_id)
                
                if len(v.centroids) >= 2:
                    vel = self._velocity(centroid, v.centroids[-2])
                    v.velocities.append(vel)
            else:
                new_vehicle = Vehicle(
                    track_id=self.next_id,
                    centroids=deque([centroid], maxlen=30),
                    bboxes=deque([bbox], maxlen=30),
                    velocities=deque(maxlen=30),
                    optical_flows=deque(maxlen=30),
                    last_seen=self.frame_count
                )
                self.vehicles[self.next_id] = new_vehicle
                self.next_id += 1
        
        dead = [vid for vid, v in self.vehicles.items() if self.frame_count - v.last_seen > 30]
        for vid in dead:
            del self.vehicles[vid]
        
        return self.vehicles
    
    def get_active(self) -> Dict[int, Vehicle]:
        return {vid: v for vid, v in self.vehicles.items() if self.frame_count - v.last_seen <= 2}

class OpticalFlowAnalyzer:
    def __init__(self):
        self.prev_gray = None
        self.flow = None
    
    def compute(self, frame: np.ndarray) -> Optional[np.ndarray]:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        if self.prev_gray is None:
            self.prev_gray = gray
            return None
        
        self.flow = cv2.calcOpticalFlowFarneback(
            self.prev_gray, gray, None,
            pyr_scale=0.5, levels=3, winsize=15,
            iterations=3, poly_n=5, poly_sigma=1.2,
            flags=cv2.OPTFLOW_FARNEBACK_GAUSSIAN
        )
        
        self.prev_gray = gray.copy()
        return self.flow
    
    def get_region_flow(self, bbox: Tuple[int, int, int, int]) -> float:
        if self.flow is None:
            return 0.0
        
        x1, y1, x2, y2 = bbox
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(self.flow.shape[1], x2), min(self.flow.shape[0], y2)
        
        if x2 <= x1 or y2 <= y1:
            return 0.0
        
        region = self.flow[y1:y2, x1:x2]
        magnitudes = np.sqrt(region[..., 0]**2 + region[..., 1]**2)
        return float(np.mean(magnitudes))
    
    def get_global_motion(self) -> Tuple[float, float]:
        if self.flow is None:
            return 0.0, 0.0
        
        magnitudes = np.sqrt(self.flow[..., 0]**2 + self.flow[..., 1]**2)
        mean_motion = float(np.mean(magnitudes))
        var_motion = float(np.var(magnitudes))
        return mean_motion, var_motion

class CollisionDetector:
    def __init__(self):
        self.distance_threshold = 180.0
        self.iou_threshold = 0.1
        self.velocity_drop_threshold = 0.85
        self.direction_change_threshold = 15.0
        self.min_signals_required = 2
        
        self.pair_histories: Dict[Tuple[int, int], VehiclePairHistory] = {}
        self.active_collisions: Dict[Tuple[int, int], CollisionEvent] = {}
    
    def _iou_boxes(self, box1: Tuple, box2: Tuple) -> float:
        x1a, y1a, x2a, y2a = box1
        x1b, y1b, x2b, y2b = box2
        
        xi1, yi1 = max(x1a, x1b), max(y1a, y1b)
        xi2, yi2 = min(x2a, x2b), min(y2a, y2b)
        
        inter = max(0, xi2 - xi1) * max(0, yi2 - yi1)
        area_a = (x2a - x1a) * (y2a - y1a)
        area_b = (x2b - x1b) * (y2b - y1b)
        union = area_a + area_b - inter
        
        return inter / union if union > 0 else 0.0
    
    def _edge_distance(self, box1: Tuple, box2: Tuple) -> float:
        x1a, y1a, x2a, y2a = box1
        x1b, y1b, x2b, y2b = box2
        
        dx = 0
        if x2a < x1b:
            dx = x1b - x2a
        elif x2b < x1a:
            dx = x1a - x2b
        
        dy = 0
        if y2a < y1b:
            dy = y1b - y2a
        elif y2b < y1a:
            dy = y1a - y2b
        
        return np.sqrt(dx*dx + dy*dy)
    
    def _calculate_direction_change(self, centroid_history: deque, window_size: int = 3) -> float:
        if len(centroid_history) < window_size + 1:
            return 0.0
        
        centroids = list(centroid_history)
        recent_centroids = centroids[-window_size:]
        oldest_centroid = centroids[-(window_size + 1)]
        
        dx_recent = recent_centroids[-1][0] - oldest_centroid[0]
        dy_recent = recent_centroids[-1][1] - oldest_centroid[1]
        
        dx_old = recent_centroids[0][0] - oldest_centroid[0]
        dy_old = recent_centroids[0][1] - oldest_centroid[1]
        
        angle_recent = math.atan2(dy_recent, dx_recent) * 180.0 / math.pi
        angle_old = math.atan2(dy_old, dx_old) * 180.0 / math.pi
        
        angle_diff = abs(angle_recent - angle_old)
        if angle_diff > 180:
            angle_diff = 360 - angle_diff
        
        return angle_diff
    
    def _check_iou_spike(self, iou_history: deque) -> Tuple[bool, float]:
        if len(iou_history) < 3:
            return False, 0.0
        
        iou_values = list(iou_history)
        max_iou = max(iou_values)
        
        if max_iou < self.iou_threshold:
            return False, 0.0
        
        earliest_iou = iou_values[0] if len(iou_values) > 0 else 0.0
        
        is_spike = max_iou >= self.iou_threshold and earliest_iou < self.iou_threshold * 0.5
        confidence = min(1.0, max_iou / (self.iou_threshold * 2.0))
        
        return is_spike, confidence
    
    def _check_distance_condition(self, distance: float) -> Tuple[bool, float]:
        is_close = distance <= self.distance_threshold
        confidence = max(0.0, 1.0 - (distance / self.distance_threshold)) if is_close else 0.0
        return is_close, confidence
    
    def _check_velocity_drop_condition(self, vel1: float, baseline_vel1: float, vel2: float, baseline_vel2: float) -> Tuple[bool, float]:
        if baseline_vel1 < 0.5:
            baseline_vel1 = 0.5
        if baseline_vel2 < 0.5:
            baseline_vel2 = 0.5
        
        ratio1 = vel1 / baseline_vel1
        ratio2 = vel2 / baseline_vel2
        
        has_drop = ratio1 <= self.velocity_drop_threshold or ratio2 <= self.velocity_drop_threshold
        confidence = min(1.0, 1.0 - max(ratio1, ratio2)) if has_drop else 0.0
        
        return has_drop, confidence
    
    def _check_direction_change_condition(self, centroid_history1: deque, centroid_history2: deque) -> Tuple[bool, float]:
        change1 = self._calculate_direction_change(centroid_history1)
        change2 = self._calculate_direction_change(centroid_history2)
        
        has_change = change1 >= self.direction_change_threshold or change2 >= self.direction_change_threshold
        confidence = min(1.0, max(change1, change2) / (self.direction_change_threshold * 2.0))
        
        return has_change, confidence
    
    def detect(self, vehicles: Dict[int, Vehicle], flow_analyzer: OpticalFlowAnalyzer, frame_count: int) -> Optional[CollisionEvent]:
        vlist = list(vehicles.items())
        
        expired_collisions = []
        for pair_key, collision in self.active_collisions.items():
            if (datetime.now() - collision.timestamp).total_seconds() > collision.persistence_time:
                expired_collisions.append(pair_key)
        
        for pair_key in expired_collisions:
            del self.active_collisions[pair_key]
        
        for i in range(len(vlist)):
            for j in range(i + 1, len(vlist)):
                vid1, v1 = vlist[i]
                vid2, v2 = vlist[j]
                
                if len(v1.bboxes) == 0 or len(v2.bboxes) == 0:
                    continue
                
                pair_key = tuple(sorted([vid1, vid2]))
                
                if pair_key in self.active_collisions:
                    return self.active_collisions[pair_key]
                
                if pair_key not in self.pair_histories:
                    self.pair_histories[pair_key] = VehiclePairHistory(pair_key=pair_key)
                
                history = self.pair_histories[pair_key]
                
                current_iou = self._iou_boxes(v1.bboxes[-1], v2.bboxes[-1])
                current_distance = self._edge_distance(v1.bboxes[-1], v2.bboxes[-1])
                
                history.iou_history.append(current_iou)
                history.distance_history.append(current_distance)
                history.last_update = frame_count
                
                iou_spike_check, iou_spike_conf = self._check_iou_spike(history.iou_history)
                distance_check, distance_conf = self._check_distance_condition(current_distance)
                
                velocity_check = False
                velocity_conf = 0.0
                
                if len(v1.velocities) >= 2 and len(v2.velocities) >= 2:
                    baseline_vel1 = np.mean(list(v1.velocities)[-4:-1]) if len(v1.velocities) >= 4 else np.mean(list(v1.velocities)[:-1])
                    baseline_vel2 = np.mean(list(v2.velocities)[-4:-1]) if len(v2.velocities) >= 4 else np.mean(list(v2.velocities)[:-1])
                    
                    velocity_check, velocity_conf = self._check_velocity_drop_condition(
                        list(v1.velocities)[-1], baseline_vel1,
                        list(v2.velocities)[-1], baseline_vel2
                    )
                
                direction_check, direction_conf = self._check_direction_change_condition(v1.centroids, v2.centroids)
                
                signals = [iou_spike_check, distance_check, velocity_check, direction_check]
                conditions_met = sum(signals)
                
                if conditions_met >= self.min_signals_required and iou_spike_check:
                    cx1 = (v1.bboxes[-1][0] + v1.bboxes[-1][2]) / 2.0
                    cy1 = (v1.bboxes[-1][1] + v1.bboxes[-1][3]) / 2.0
                    cx2 = (v2.bboxes[-1][0] + v2.bboxes[-1][2]) / 2.0
                    cy2 = (v2.bboxes[-1][1] + v2.bboxes[-1][3]) / 2.0
                    
                    collision_point = ((cx1 + cx2) / 2.0, (cy1 + cy2) / 2.0)
                    
                    confidences = [iou_spike_conf, distance_conf, velocity_conf, direction_conf]
                    severity = sum(confidences) / len([c for c in confidences if c > 0])
                    
                    collision = CollisionEvent(
                        vehicle_ids=pair_key,
                        collision_point=collision_point,
                        severity=min(1.0, severity),
                        timestamp=datetime.now(),
                        persistence_time=1.5
                    )
                    
                    self.active_collisions[pair_key] = collision
                    return collision
        
        return None

class FireDetector:
    def __init__(self):
        self.fire_model = YOLO('yolov8_fire.pt')
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.fire_model.to(self.device)
        self.conf_threshold = 0.45
        
        self.fire_regions: Dict[int, FireRegion] = {}
        self.next_region_id = 1
        self.min_persistence = 5
        self.frame_count = 0
        self.scale_factor = 1.0
    
    def _iou(self, box1: Tuple, box2: Tuple) -> float:
        x1a, y1a, x2a, y2a = box1
        x1b, y1b, x2b, y2b = box2
        
        xi1, yi1 = max(x1a, x1b), max(y1a, y1b)
        xi2, yi2 = min(x2a, x2b), min(y2a, y2b)
        
        inter = max(0, xi2 - xi1) * max(0, yi2 - yi1)
        area_a = (x2a - x1a) * (y2a - y1a)
        area_b = (x2b - x1b) * (y2b - y1b)
        union = area_a + area_b - inter
        
        return inter / union if union > 0 else 0.0
    
    def detect(self, frame: np.ndarray, scale_factor: float) -> Tuple[List[Tuple[int, int, int, int]], bool]:
        self.frame_count += 1
        self.scale_factor = scale_factor
        
        results = self.fire_model(frame, conf=self.conf_threshold, verbose=False, device=self.device)
        
        candidate_boxes = []
        
        for result in results:
            if result.boxes is not None:
                for box in result.boxes:
                    confidence = float(box.conf[0].item())
                    if confidence < self.conf_threshold:
                        continue
                    
                    x1, y1, x2, y2 = [int(v) for v in box.xyxy[0]]
                    candidate_boxes.append((x1, y1, x2, y2))
        
        matched_ids = set()
        new_regions = {}
        
        for bbox in candidate_boxes:
            best_iou, best_id = 0.0, None
            
            for region_id, region in self.fire_regions.items():
                if region_id in matched_ids:
                    continue
                
                iou = self._iou(bbox, region.bbox)
                if iou > best_iou and iou > 0.2:
                    best_iou, best_id = iou, region_id
            
            if best_id is not None:
                region = self.fire_regions[best_id]
                region.bbox = bbox
                region.persistence_count += 1
                region.last_seen = self.frame_count
                matched_ids.add(best_id)
                new_regions[best_id] = region
            else:
                new_region = FireRegion(
                    region_id=self.next_region_id,
                    persistence_count=1,
                    bbox=bbox,
                    last_seen=self.frame_count,
                    alert_sent=False
                )
                new_regions[self.next_region_id] = new_region
                self.next_region_id += 1
        
        self.fire_regions = new_regions
        
        active_fire_boxes = []
        new_alert = False
        
        for region_id, region in self.fire_regions.items():
            if region.persistence_count >= self.min_persistence and not region.alert_sent:
                new_alert = True
                region.alert_sent = True
            
            if region.persistence_count >= self.min_persistence:
                x1, y1, x2, y2 = region.bbox
                scaled_bbox = (
                    int(x1 * self.scale_factor),
                    int(y1 * self.scale_factor),
                    int(x2 * self.scale_factor),
                    int(y2 * self.scale_factor)
                )
                active_fire_boxes.append(scaled_bbox)
        
        return active_fire_boxes, new_alert

class PanicDetector:
    def __init__(self, history_size: int = 10):
        self.minimum_people = 3
        self.motion_spike_factor = 1.4
        self.variance_spike_factor = 1.3
        self.motion_threshold = 8.0
        self.variance_threshold = 6.0
        
        self.motion_history: deque = deque(maxlen=history_size)
        self.variance_history: deque = deque(maxlen=history_size)
        
        self.active_panic: Optional[PanicEvent] = None
    
    def _calculate_motion_spike(self, current_motion: float, motion_history: deque) -> Tuple[bool, float]:
        if len(motion_history) < 3:
            return False, 0.0
        
        avg_motion = np.mean(motion_history)
        
        spike_ratio = current_motion / (avg_motion + 1e-6)
        is_spike = spike_ratio >= self.motion_spike_factor
        confidence = min(1.0, (spike_ratio - 1.0) / (self.motion_spike_factor - 1.0 + 1e-6))
        
        return is_spike, confidence
    
    def _calculate_variance_spike(self, current_variance: float, variance_history: deque) -> Tuple[bool, float]:
        if len(variance_history) < 3:
            return False, 0.0
        
        avg_variance = np.mean(variance_history)
        
        spike_ratio = current_variance / (avg_variance + 1e-6)
        is_spike = spike_ratio >= self.variance_spike_factor
        confidence = min(1.0, (spike_ratio - 1.0) / (self.variance_spike_factor - 1.0 + 1e-6))
        
        return is_spike, confidence
    
    def detect(self, num_persons: int, flow_analyzer: OpticalFlowAnalyzer) -> Tuple[bool, Optional[PanicEvent]]:
        motion, variance = flow_analyzer.get_global_motion()
        
        self.motion_history.append(motion)
        self.variance_history.append(variance)
        
        if self.active_panic and (datetime.now() - self.active_panic.timestamp).total_seconds() > self.active_panic.persistence_time:
            self.active_panic = None
        
        if self.active_panic:
            return True, self.active_panic
        
        if num_persons < self.minimum_people:
            return False, None
        
        if motion < self.motion_threshold or variance < self.variance_threshold:
            return False, None
        
        motion_spike, motion_conf = self._calculate_motion_spike(motion, self.motion_history)
        variance_spike, variance_conf = self._calculate_variance_spike(variance, self.variance_history)
        
        if motion_spike and variance_spike:
            severity = (motion_conf + variance_conf) / 2.0
            
            panic_event = PanicEvent(
                timestamp=datetime.now(),
                motion_level=motion,
                variance_level=variance,
                num_persons=num_persons,
                severity=min(1.0, severity),
                persistence_time=1.5
            )
            
            self.active_panic = panic_event
            return True, panic_event
        
        return False, None

class AlarmManager:
    def __init__(self):
        self.last_alarm = datetime.min
        self.alarm_file = 'alarm.wav'
        self.alarm_thread = None
    
    def trigger(self):
        now = datetime.now()
        
        if (now - self.last_alarm).total_seconds() < 1.5:
            return
        
        self.last_alarm = now
        
        if self.alarm_thread is None or not self.alarm_thread.is_alive():
            self.alarm_thread = threading.Thread(target=self._play, daemon=True)
            self.alarm_thread.start()
    
    def _play(self):
        try:
            if Path(self.alarm_file).exists():
                winsound.PlaySound(self.alarm_file, winsound.SND_FILENAME | winsound.SND_ASYNC)
        except Exception:
            pass

class SmartSurveillanceNet:
    def __init__(self):
        self.detector = VehicleDetector(target_width=640)
        self.tracker = TrackingManager()
        self.flow_analyzer = OpticalFlowAnalyzer()
        self.collision_detector = CollisionDetector()
        self.fire_detector = FireDetector()
        self.panic_detector = PanicDetector(history_size=10)
        self.alarm_manager = AlarmManager()
        
        self.collision_count = 0
        self.fire_count = 0
        self.panic_count = 0
        self.frame_count = 0
        self.fps_history = deque(maxlen=30)
        self.current_collision = None
        self.current_panic = None
    
    def process_frame(self, frame: np.ndarray) -> Tuple[np.ndarray, Dict]:
        self.frame_count += 1
        
        vehicles, num_persons, resized_frame = self.detector.detect(frame)
        flow = self.flow_analyzer.compute(resized_frame)
        vehicles_dict = self.tracker.update(vehicles)
        
        for vid, vehicle in vehicles_dict.items():
            if len(vehicle.bboxes) > 0 and flow is not None:
                bbox = vehicle.bboxes[-1]
                scaled_bbox = (
                    int(bbox[0] / self.detector.scale_factor),
                    int(bbox[1] / self.detector.scale_factor),
                    int(bbox[2] / self.detector.scale_factor),
                    int(bbox[3] / self.detector.scale_factor)
                )
                flow_mag = self.flow_analyzer.get_region_flow(scaled_bbox)
                vehicle.optical_flows.append(flow_mag)
        
        collision = self.collision_detector.detect(self.tracker.get_active(), self.flow_analyzer, self.frame_count)
        if collision:
            self.collision_count += 1
            self.current_collision = collision
            self.alarm_manager.trigger()
        elif self.current_collision and (datetime.now() - self.current_collision.timestamp).total_seconds() > self.current_collision.persistence_time:
            self.current_collision = None
        
        fire_boxes, fire_alert = self.fire_detector.detect(resized_frame, self.detector.scale_factor)
        if fire_alert:
            self.fire_count += 1
            self.alarm_manager.trigger()
        
        is_panic, panic_event = self.panic_detector.detect(num_persons, self.flow_analyzer)
        if is_panic:
            if panic_event and not self.current_panic:
                self.panic_count += 1
                self.current_panic = panic_event
                self.alarm_manager.trigger()
            elif panic_event:
                self.current_panic = panic_event
        
        annotated = self._annotate(frame, vehicles_dict, self.current_collision, fire_boxes, self.current_panic)
        
        return annotated, {
            'vehicles': len(vehicles_dict),
            'collisions': self.collision_count,
            'fires': self.fire_count,
            'panics': self.panic_count
        }
    
    def _annotate(self, frame: np.ndarray, vehicles: Dict, collision, fire_boxes: List, panic: Optional[PanicEvent]) -> np.ndarray:
        h, w = frame.shape[:2]
        annotated = frame.copy()
        
        for vid, vehicle in vehicles.items():
            if len(vehicle.bboxes) == 0:
                continue
            
            x1, y1, x2, y2 = vehicle.bboxes[-1]
            is_collision = collision and vid in collision.vehicle_ids
            color = (0, 0, 255) if is_collision else (0, 255, 0)
            
            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
            cv2.putText(annotated, f"ID:{vid}", (x1, y1-5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        
        if collision:
            cx, cy = [int(v) for v in collision.collision_point]
            cv2.circle(annotated, (cx, cy), 50, (0, 0, 255), 3)
            cv2.putText(annotated, "COLLISION!", (cx-80, cy-60), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 3)
        
        for x1, y1, x2, y2 in fire_boxes:
            cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 165, 255), 2)
            cv2.putText(annotated, "FIRE", (x1, y1-5), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 165, 255), 2)
        
        if panic:
            cv2.putText(annotated, "PANIC DETECTED!", (20, 100), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 165, 255), 3)
            cv2.putText(annotated, f"Motion: {panic.motion_level:.1f} Variance: {panic.variance_level:.1f}", (20, 140), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 165, 255), 2)
        
        cv2.putText(annotated, f"Frame: {self.frame_count}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(annotated, f"Vehicles: {len(vehicles)}", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(annotated, f"Collisions: {self.collision_count}", (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(annotated, f"Fires: {self.fire_count}", (10, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(annotated, f"Panics: {self.panic_count}", (10, 150), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        if len(self.fps_history) > 0:
            avg_fps = np.mean(self.fps_history)
            cv2.putText(annotated, f"FPS: {avg_fps:.1f}", (w-150, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        
        return annotated

def main():
    source = sys.argv[1] if len(sys.argv) > 1 else 0
    is_file = isinstance(source, str) and source != '0'
    
    cap = cv2.VideoCapture(source)
    
    if not cap.isOpened():
        print(f"Error: Cannot open {source}")
        sys.exit(1)
    
    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps == 0 or fps > 120:
        fps = 30.0
    
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter('output_smartsurveillance.mp4', fourcc, fps, (width, height))
    
    system = SmartSurveillanceNet()
    
    print("SmartSurveil-Net started")
    print(f"Device: {'CUDA' if torch.cuda.is_available() else 'CPU'}")
    print(f"Source: {'File' if is_file else 'Webcam'}")
    
    frame_times = deque(maxlen=30)
    
    try:
        while True:
            start = time.perf_counter()
            
            ret, frame = cap.read()
            
            if not ret:
                if is_file:
                    break
                else:
                    time.sleep(0.01)
                    continue
            
            annotated, events = system.process_frame(frame)
            
            elapsed = time.perf_counter() - start
            if elapsed > 0:
                frame_fps = 1.0 / elapsed
                frame_times.append(frame_fps)
                system.fps_history.append(frame_fps)
            
            if system.frame_count % 30 == 0:
                avg_fps = np.mean(frame_times) if len(frame_times) > 0 else 0
                print(f"Frame {system.frame_count}: FPS={avg_fps:.1f}, "
                      f"Vehicles={events['vehicles']}, "
                      f"Collisions={events['collisions']}, "
                      f"Fires={events['fires']}, "
                      f"Panics={events['panics']}")
            
            out.write(annotated)
            cv2.imshow('SmartSurveil-Net', annotated)
            
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
    
    except KeyboardInterrupt:
        print("Interrupted")
    
    finally:
        cap.release()
        out.release()
        cv2.destroyAllWindows()
        
        print(f"\nTotal Frames: {system.frame_count}")
        print(f"Collisions: {system.collision_count}")
        print(f"Fires: {system.fire_count}")
        print(f"Panics: {system.panic_count}")
        print("Output: output_smartsurveillance.mp4")

if __name__ == '__main__':
    main()