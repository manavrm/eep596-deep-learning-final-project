"""
Bird Tracker Module
Handles multi-bird tracking with validation system for chimney entry detection
"""

import numpy as np
import math
from typing import Dict, List, Tuple, Optional, Set
import cv2

class BirdTracker:
    
    def __init__(self, roi_polygon, validation_enabled=True, config=None):
        """
        Initialize the bird tracker
        """
        # Core tracking data
        self.bird_tracks = {}
        self.next_track_id = 1
        self.birds_entered_roi = set()
        self.roi_polygon = roi_polygon
        self.frame_count = 0

        if config is None:
            from config import (
                TRACK_RECOVERY_ENABLED, MAX_FRAMES_TO_RECOVER, RECOVERY_DISTANCE_THRESHOLD,
                MAX_DISTANCE_FOR_MATCHING, MIN_TRACK_LENGTH, ROI_ENTRY_THRESHOLD,
                TRACKING_ZONE_RADIUS, VALIDATION_DELAY_FRAMES, FRAMES_TO_DISAPPEAR_THRESHOLD,
                MOVEMENT_AWAY_THRESHOLD, FAR_FROM_CHIMNEY_THRESHOLD, HORIZONTAL_MOVEMENT_RATIO,
                SIGNIFICANT_HORIZONTAL_MOVEMENT, CLOSE_TO_ROI_THRESHOLD, MIN_CLOSE_POSITIONS,
                REASONABLE_TRACK_MIN_LENGTH, REASONABLE_TRACK_MAX_LENGTH, AVG_DISTANCE_THRESHOLD,
                DEBUG_MODE
            )
            config = locals()
        
        # Apply configuration
        self.yolo_confidence = config.get('YOLO_CONFIDENCE', 0.08)
        self.roi_entry_threshold = config.get('ROI_ENTRY_THRESHOLD', 0.5)
        self.tracking_zone_radius = config.get('TRACKING_ZONE_RADIUS', 250)
        self.min_track_length = config.get('MIN_TRACK_LENGTH', 2)
        self.max_distance_for_matching = config.get('MAX_DISTANCE_FOR_MATCHING', 60)
        
        # Recovery configuration
        self.track_recovery_enabled = config.get('TRACK_RECOVERY_ENABLED', True)
        self.max_frames_to_recover = config.get('MAX_FRAMES_TO_RECOVER', 5)
        self.recovery_distance_threshold = config.get('RECOVERY_DISTANCE_THRESHOLD', 80)
        self.recovery_confidence_threshold = config.get('RECOVERY_CONFIDENCE_THRESHOLD', 0.5)

        self.recently_lost_tracks = {}
        self.recovery_stats = {'recoveries_attempted': 0, 'recoveries_successful': 0}
        
        # Post-entry validation configuration
        self.validation_enabled = validation_enabled
        self.pending_validation_birds = {}
        self.validation_stats = {'validated_real': 0, 'rejected_false': 0}
        self.validation_delay_frames = config.get('VALIDATION_DELAY_FRAMES', 8)

        self.frames_to_disappear_threshold = config.get('FRAMES_TO_DISAPPEAR_THRESHOLD', 2)
        self.movement_away_threshold = config.get('MOVEMENT_AWAY_THRESHOLD', 20)
        self.far_from_chimney_threshold = config.get('FAR_FROM_CHIMNEY_THRESHOLD', 120)
        self.horizontal_movement_ratio = config.get('HORIZONTAL_MOVEMENT_RATIO', 1.5)
        self.significant_horizontal_movement = config.get('SIGNIFICANT_HORIZONTAL_MOVEMENT', 30)
        self.close_to_roi_threshold = config.get('CLOSE_TO_ROI_THRESHOLD', 80)
        self.min_close_positions = config.get('MIN_CLOSE_POSITIONS', 2)
        self.reasonable_track_min_length = config.get('REASONABLE_TRACK_MIN_LENGTH', 2)
        self.reasonable_track_max_length = config.get('REASONABLE_TRACK_MAX_LENGTH', 15)
        self.avg_distance_threshold = config.get('AVG_DISTANCE_THRESHOLD', 100)
        
        self.debug_mode = config.get('DEBUG_MODE', False)
        
        # ROI bounds calculation
        self.roi_min_x, self.roi_min_y = np.min(self.roi_polygon, axis=0)
        self.roi_max_x, self.roi_max_y = np.max(self.roi_polygon, axis=0)
        self.roi_center = ((self.roi_min_x + self.roi_max_x) // 2,
                          (self.roi_min_y + self.roi_max_y) // 2)
        
        if self.debug_mode:
            self._print_initialization_info()
    
    def _print_initialization_info(self):
        print(f"Bird Tracker initialized:")
        print(f"   YOLO confidence: {self.yolo_confidence}")
        print(f"   ROI rectangle: ({self.roi_min_x},{self.roi_min_y}) to ({self.roi_max_x},{self.roi_max_y})")
        print(f"   Tracking zone: {self.tracking_zone_radius}px radius")
        print(f"   Track Recovery: {'ENABLED' if self.track_recovery_enabled else 'DISABLED'}")
        print(f"   Post-Entry Validation: {'ENABLED' if self.validation_enabled else 'DISABLED'}")
        
    def get_mask_centroid(self, mask):
        """Calculate centroid of segmentation mask"""
        y_coords, x_coords = np.where(mask > 0)
        if len(x_coords) == 0:
            return None
        return (int(np.mean(x_coords)), int(np.mean(y_coords)))
    
    def calculate_distance(self, point1, point2):
        """Calculate Euclidean distance between two points"""
        return math.sqrt((point1[0] - point2[0])**2 + (point1[1] - point2[1])**2)
    
    def is_point_in_roi_rectangle(self, point):
        """Check if point is inside rectangle ROI"""
        x, y = point
        return (self.roi_min_x <= x <= self.roi_max_x and 
                self.roi_min_y <= y <= self.roi_max_y)
    
    def is_in_tracking_zone(self, centroid):
        """Check if bird is within tracking zone"""
        distance_to_center = self.calculate_distance(centroid, self.roi_center)
        return distance_to_center <= self.tracking_zone_radius
    
    def simple_roi_detection(self, bird_mask):
        mask = bird_mask.astype(bool)
        if mask.ndim != 2:
            mask = mask.squeeze()
        if mask.size == 0 or mask.sum() == 0:
            return False, 0.0

        h, w = mask.shape[:2]

        # Build ROI mask in the SAME pixel space as the bird mask
        roi_mask = np.zeros((h, w), dtype=np.uint8)
        cv2.fillPoly(roi_mask, [self.roi_polygon.astype(np.int32)], 1)

        bird_pixels = int(mask.sum())
        inside_pixels = int((mask & (roi_mask.astype(bool))).sum())

        roi_conf = inside_pixels / max(bird_pixels, 1)

        # Typical thresholds are small (0.02–0.15) depending on ROI size.
        in_roi = roi_conf >= self.roi_entry_threshold
        return in_roi, float(roi_conf)

    # def simple_roi_detection(self, bird_mask):

    #     try:
    #         y_coords, x_coords = np.where(bird_mask > 0)
    #         if len(x_coords) == 0:
    #             return False, 0.0
            
    #         # Check if any pixels overlap with ROI rectangle
    #         roi_pixels = 0
    #         for i in range(0, len(x_coords), 2):
    #             x, y = x_coords[i], y_coords[i]
    #             if self.is_point_in_roi_rectangle((x, y)):
    #                 roi_pixels += 1
            
    #         if roi_pixels > 0:
    #             return True, 1.0
            
    #         # Check centroid with small buffer
    #         centroid_x = int(np.mean(x_coords))
    #         centroid_y = int(np.mean(y_coords))
            
    #         buffer = 5
    #         for dx in range(-buffer, buffer + 1):
    #             for dy in range(-buffer, buffer + 1):
    #                 test_point = (centroid_x + dx, centroid_y + dy)
    #                 if self.is_point_in_roi_rectangle(test_point):
    #                     return True, 0.8
            
    #         return False, 0.0
            
    #     except Exception as e:
    #         if self.debug_mode:
    #             print(f"ROI detection error: {e}")
    #         return False, 0.0
    
    def get_sam2_mask_id(self, mask, mask_index=None):
        if mask_index is not None:
            return f"sam2_mask_{mask_index}"
        return None
    
    def validate_entry_by_behavior(self, bird_id, entry_frame):

        # Priority 1: Check if bird disappeared quickly
        if self.bird_track_ended_soon_after(bird_id, entry_frame):
            if self.debug_mode:
                print(f"Bird #{bird_id} disappeared quickly after entry - REAL ENTRY")
            return True
        
        # Priority 2: Check if bird stayed near chimney
        if self.bird_stayed_near_chimney(bird_id, entry_frame):
            if self.debug_mode:
                print(f"Bird #{bird_id} stayed near chimney - REAL ENTRY")
            return True
        
        # Priority 3: Check if bird moved away
        if self.bird_continued_moving_away(bird_id, entry_frame):
            if self.debug_mode:
                print(f"Bird #{bird_id} moved away from chimney - FALSE POSITIVE")
            return False
        
        # Final validation based on track characteristics
        track_data = self._get_track_data(bird_id)
        if track_data:
            centroid_history = track_data.get('centroid_history', [])
            if self._is_reasonable_track(centroid_history):
                if self.debug_mode:
                    print(f"Bird #{bird_id} has reasonable track - keeping count")
                return True
        
        if self.debug_mode:
            track_info = f"len={len(track_data.get('centroid_history', []))}" if track_data else "no_data"
            print(f"Bird #{bird_id} insufficient evidence for real entry ({track_info}) - REJECTED")
        return False
    
    def bird_track_ended_soon_after(self, bird_id, entry_frame):
        if bird_id not in self.bird_tracks and bird_id not in self.recently_lost_tracks:
            return True
        
        if bird_id in self.recently_lost_tracks:
            lost_info = self.recently_lost_tracks[bird_id]
            last_seen = lost_info['lost_frame'] - 1
            frames_since_entry = last_seen - entry_frame
            return frames_since_entry <= self.frames_to_disappear_threshold
        
        return False
    
    def bird_continued_moving_away(self, bird_id, entry_frame):

        track_data = self._get_track_data(bird_id)
        if not track_data:
            return False
        
        centroid_history = track_data.get('centroid_history', [])

        positions_after_entry = []
        entry_position = None
        if len(centroid_history) >= 2:
            for i in range(max(0, len(centroid_history) - 6), len(centroid_history)):
                pos = centroid_history[i]
                if i == len(centroid_history) - 6 + 1:
                    entry_position = pos
                elif entry_position:
                    positions_after_entry.append(pos)
        if len(positions_after_entry) >= 1 and entry_position:
            end_pos = positions_after_entry[-1]
            entry_distance = self.calculate_distance(entry_position, self.roi_center)
            end_distance = self.calculate_distance(end_pos, self.roi_center)

            if (end_distance > entry_distance + self.movement_away_threshold and
                end_distance > self.far_from_chimney_threshold):
                return True

            horizontal_movement = abs(end_pos[0] - entry_position[0])
            vertical_movement = abs(end_pos[1] - entry_position[1])
            if (horizontal_movement > vertical_movement * self.horizontal_movement_ratio and
                horizontal_movement > self.significant_horizontal_movement):
                return True

        return False
    
    def bird_stayed_near_chimney(self, bird_id, entry_frame):

        track_data = self._get_track_data(bird_id)
        if not track_data:
            return False
        
        centroid_history = track_data.get('centroid_history', [])
        
        if len(centroid_history) >= 3:
            recent_positions = centroid_history[-3:]
            close_to_roi_count = sum(
                1 for pos in recent_positions 
                if self.calculate_distance(pos, self.roi_center) <= self.close_to_roi_threshold
            )
            return close_to_roi_count >= self.min_close_positions
        
        return False
    
    def _get_track_data(self, bird_id):
        
        if bird_id in self.bird_tracks:
            return self.bird_tracks[bird_id]
        elif bird_id in self.recently_lost_tracks:
            return self.recently_lost_tracks[bird_id].get('track_data')
        return None
    
    def _is_reasonable_track(self, centroid_history):
        
        track_len = len(centroid_history)
        if (self.reasonable_track_min_length <= track_len <= self.reasonable_track_max_length):
            # Check average distance to ROI
            positions_to_check = centroid_history[-5:]
            avg_distance = sum(
                self.calculate_distance(pos, self.roi_center)
                for pos in positions_to_check
            ) / len(positions_to_check)
            return avg_distance <= self.avg_distance_threshold
        return False
    
    def process_pending_validations(self):

        birds_to_validate = [
            bird_id for bird_id, info in self.pending_validation_birds.items()
            if self.frame_count >= info['validation_frame']
        ]
        
        for bird_id in birds_to_validate:
            validation_info = self.pending_validation_birds[bird_id]
            entry_frame = validation_info['entry_frame']
            
            if self.validate_entry_by_behavior(bird_id, entry_frame):
                self.birds_entered_roi.add(bird_id)
                self.validation_stats['validated_real'] += 1
                if self.debug_mode:
                    print(f"Bird #{bird_id} VALIDATED - added to final count")
            else:
                self.validation_stats['rejected_false'] += 1
                if self.debug_mode:
                    print(f"Bird #{bird_id} REJECTED - removed from count")
            
            del self.pending_validation_birds[bird_id]
    
    def attempt_track_recovery(self, unmatched_detections):

        if not self.track_recovery_enabled or not self.recently_lost_tracks:
            return unmatched_detections, []
        
        still_unmatched = []
        recovered_tracks = []

        for detection in unmatched_detections:
            detection_centroid = detection['centroid']
            best_recovery_score = 0.0
            best_recovery_track_id = None

            for lost_track_id, lost_info in self.recently_lost_tracks.items():
                frames_since_lost = self.frame_count - lost_info['lost_frame']

                if frames_since_lost > self.max_frames_to_recover:
                    continue

                predicted_pos = self.predict_next_position(lost_info['track_data'])
                if predicted_pos:
                    distance = self.calculate_distance(detection_centroid, predicted_pos)

                    if distance <= self.recovery_distance_threshold:
                        score = 1.0 - (distance / self.recovery_distance_threshold)
                        score *= (1.0 - (frames_since_lost / self.max_frames_to_recover))

                        if score > best_recovery_score and score >= self.recovery_confidence_threshold:
                            best_recovery_score = score
                            best_recovery_track_id = lost_track_id

            if best_recovery_track_id is not None:
                # Recover the track
                lost_info = self.recently_lost_tracks[best_recovery_track_id]
                recovered_track_data = lost_info['track_data'].copy()

                recovered_track_data['centroid_history'].append(detection_centroid)
                recovered_track_data['last_seen'] = self.frame_count
                recovered_track_data['sam2_mask_id'] = detection.get('sam2_mask_id')

                self.bird_tracks[best_recovery_track_id] = recovered_track_data
                del self.recently_lost_tracks[best_recovery_track_id]

                self.recovery_stats['recoveries_attempted'] += 1
                self.recovery_stats['recoveries_successful'] += 1

                recovered_tracks.append({
                    'track_id': best_recovery_track_id,
                    'detection': detection
                })

                if self.debug_mode:
                    gap_frames = self.frame_count - lost_info['lost_frame']
                    print(f"RECOVERED Track #{best_recovery_track_id} after {gap_frames} frames")
            else:
                still_unmatched.append(detection)

        return still_unmatched, recovered_tracks
    
    def predict_next_position(self, track_data):

        centroid_history = track_data.get('centroid_history', [])
        
        if len(centroid_history) < 2:
            return centroid_history[-1] if centroid_history else None
        
        # Linear prediction from last 2 positions
        last_pos = centroid_history[-1]
        prev_pos = centroid_history[-2]
        
        vx = last_pos[0] - prev_pos[0]
        vy = last_pos[1] - prev_pos[1]
        
        predicted_pos = (int(last_pos[0] + vx), int(last_pos[1] + vy))
        return predicted_pos
    
    def update_recently_lost_tracks(self):

        tracks_to_move = []
        for track_id, track_data in self.bird_tracks.items():
            frames_since_seen = self.frame_count - track_data['last_seen']
            if frames_since_seen >= 2:
                tracks_to_move.append(track_id)

        for track_id in tracks_to_move:
            if track_id not in self.recently_lost_tracks:
                self.recently_lost_tracks[track_id] = {
                    'track_data': self.bird_tracks[track_id].copy(),
                    'lost_frame': self.bird_tracks[track_id]['last_seen'] + 1
                }
            del self.bird_tracks[track_id]

        # Clean up old tracks
        old_tracks = []
        for track_id, lost_info in self.recently_lost_tracks.items():
            frames_since_lost = self.frame_count - lost_info['lost_frame']
            if frames_since_lost > self.max_frames_to_recover:
                old_tracks.append(track_id)

        for track_id in old_tracks:
            del self.recently_lost_tracks[track_id]
    
    def update_tracks(self, bird_detections):

        self.frame_count += 1
        
        # Process pending validations
        if self.validation_enabled:
            self.process_pending_validations()

        # Filter detections to tracking zone
        zone_detections = []
        birds_in_roi_this_frame = 0

        for i, detection in enumerate(bird_detections):
            mask = detection['mask']
            confidence = float(detection['confidence'])
            sam2_mask_id = detection.get('sam2_mask_id', self.get_sam2_mask_id(mask, mask_index=i))
            centroid = self.get_mask_centroid(mask)

            if centroid: # and self.is_in_tracking_zone(centroid):
                in_roi, roi_confidence = self.simple_roi_detection(mask)
                if in_roi:
                    birds_in_roi_this_frame += 1

                zone_detections.append({
                    'centroid': centroid,
                    'mask': mask,
                    'confidence': confidence,
                    'roi_confidence': roi_confidence,
                    'in_roi': in_roi,
                    'sam2_mask_id': sam2_mask_id
                })
        
        # Track matching
        matched_tracks = set()
        unmatched_detections = []
        
        for curr_data in zone_detections:
            curr_centroid = curr_data['centroid']
            sam2_mask_id = curr_data['sam2_mask_id']
            best_match_id = None
            best_score = 0.0
            
            # Try SAM2 ID matching first
            for track_id, track_data in self.bird_tracks.items():
                if track_id in matched_tracks:
                    continue
                
                if (track_data.get('sam2_mask_id') == sam2_mask_id and
                    sam2_mask_id is not None):
                    best_match_id = track_id
                    best_score = 1.0
                    break
            
            # Distance matching as fallback
            if best_match_id is None:
                for track_id, track_data in self.bird_tracks.items():
                    if track_id in matched_tracks:
                        continue
                    
                    last_centroid = track_data['centroid_history'][-1]
                    distance = self.calculate_distance(curr_centroid, last_centroid)
                    
                    if distance <= self.max_distance_for_matching:
                        score = 1.0 - (distance / self.max_distance_for_matching)
                        if score > best_score:
                            best_score = score
                            best_match_id = track_id
            
            if best_match_id is not None and best_score > 0.3:
                # Update existing track
                matched_tracks.add(best_match_id)
                track_data = self.bird_tracks[best_match_id]
                track_data['centroid_history'].append(curr_centroid)
                track_data['last_seen'] = self.frame_count
                track_data['sam2_mask_id'] = sam2_mask_id
                
                # Check for ROI entry
                if not track_data.get('entered_roi', False) and best_match_id not in self.pending_validation_birds:
                    roi_entered = (curr_data['in_roi'] and
                                  curr_data['roi_confidence'] >= self.roi_entry_threshold and
                                  len(track_data['centroid_history']) >= self.min_track_length)
                    
                    if roi_entered:
                        track_data['entered_roi'] = True
                        track_data['entry_location'] = curr_centroid
                        track_data['entry_frame'] = self.frame_count
                        
                        if self.validation_enabled:
                            # Add to pending validation
                            self.pending_validation_birds[best_match_id] = {
                                'entry_frame': self.frame_count,
                                'validation_frame': self.frame_count + self.validation_delay_frames
                            }
                            if self.debug_mode:
                                print(f"Bird #{best_match_id} entered ROI at frame {self.frame_count} - PENDING VALIDATION")
                        else:
                            # Immediate counting
                            self.birds_entered_roi.add(best_match_id)
                            print(f"Bird #{best_match_id} entered ROI at frame {self.frame_count}")
            else:
                unmatched_detections.append(curr_data)
        
        # Track recovery
        still_unmatched, recovered_tracks = self.attempt_track_recovery(unmatched_detections)
        
        # Process recovered tracks for ROI entry
        for recovery_info in recovered_tracks:
            track_id = recovery_info['track_id']
            detection = recovery_info['detection']
            track_data = self.bird_tracks[track_id]
            
            if not track_data.get('entered_roi', False) and track_id not in self.pending_validation_birds:
                roi_entered = (detection['in_roi'] and
                              detection['roi_confidence'] >= self.roi_entry_threshold and
                              len(track_data['centroid_history']) >= self.min_track_length)
                
                if roi_entered:
                    track_data['entered_roi'] = True
                    track_data['entry_location'] = detection['centroid']
                    track_data['entry_frame'] = self.frame_count
                    
                    if self.validation_enabled:
                        self.pending_validation_birds[track_id] = {
                            'entry_frame': self.frame_count,
                            'validation_frame': self.frame_count + self.validation_delay_frames
                        }
                        print(f"RECOVERED Bird #{track_id} entered ROI at frame {self.frame_count} - PENDING VALIDATION")
                    else:
                        self.birds_entered_roi.add(track_id)
                        print(f"RECOVERED Bird #{track_id} entered ROI at frame {self.frame_count}")
        
        # Create new tracks
        for new_data in still_unmatched:
            track_id = self.next_track_id

            self.bird_tracks[track_id] = {
                'centroid_history': [new_data['centroid']],
                'entered_roi': False,
                'last_seen': self.frame_count,
                'sam2_mask_id': new_data['sam2_mask_id']
            }

            if (new_data['in_roi'] and
                new_data['roi_confidence'] >= self.roi_entry_threshold and
                self.min_track_length <= 1):

                self.bird_tracks[track_id]['entered_roi'] = True
                self.bird_tracks[track_id]['entry_location'] = new_data['centroid']
                self.bird_tracks[track_id]['entry_frame'] = self.frame_count

                if self.validation_enabled:
                    # Add to pending validation
                    self.pending_validation_birds[track_id] = {
                        'entry_frame': self.frame_count,
                        'validation_frame': self.frame_count + self.validation_delay_frames
                    }
                    print(f"NEW Bird #{track_id} entered ROI at frame {self.frame_count} - PENDING VALIDATION")
                else:
                    # Original immediate counting
                    self.birds_entered_roi.add(track_id)
                    print(f"NEW Bird #{track_id} entered ROI at frame {self.frame_count}")

            self.next_track_id += 1

        if birds_in_roi_this_frame > 0 or len(zone_detections) > 0:
            active_tracks = len(self.bird_tracks)
            lost_tracks = len(self.recently_lost_tracks)
            confirmed_birds = len(self.birds_entered_roi)
            pending_birds = len(self.pending_validation_birds)

            print(f"Frame {self.frame_count}: {len(zone_detections)} detections, "
                  f"{birds_in_roi_this_frame} in ROI, {active_tracks} active, "
                  f"{lost_tracks} lost, {confirmed_birds} confirmed, {pending_birds} pending validation")
            
        self.update_recently_lost_tracks()
    
    def process_end_of_video(self):

        print(f"\nEnd-of-video processing - checking {len(self.bird_tracks)} tracks...")
        
        # Process remaining pending validations
        if self.validation_enabled and self.pending_validation_birds:
            print(f"Processing {len(self.pending_validation_birds)} pending validations...")

            # Force validation of all pending birds
            for bird_id, validation_info in list(self.pending_validation_birds.items()):
                entry_frame = validation_info['entry_frame']
                if self.validate_entry_by_behavior(bird_id, entry_frame):
                    self.birds_entered_roi.add(bird_id)
                    self.validation_stats['validated_real'] += 1
                    print(f"FINAL: Bird #{bird_id} validated and counted")
                else:
                    self.validation_stats['rejected_false'] += 1
                    print(f"FINAL: Bird #{bird_id} rejected as false positive")
                
                del self.pending_validation_birds[bird_id]
        
        # Check remaining unvalidated tracks
        final_counts_added = 0
        for track_id, track_data in self.bird_tracks.items():
            if not track_data.get('entered_roi', False) and track_id not in self.birds_entered_roi:
                # Check recent frames for ROI presence
                recent_frames = min(3, len(track_data['centroid_history']))
                for i in range(-recent_frames, 0):
                    if abs(i) <= len(track_data['centroid_history']):
                        centroid_idx = len(track_data['centroid_history']) + i
                        if centroid_idx >= 0:
                            centroid = track_data['centroid_history'][centroid_idx]
                            if self.is_point_in_roi_rectangle(centroid):
                                roi_hits += 1
                
                if roi_hits >= 1:
                    track_data['entered_roi'] = True
                    track_data['entry_location'] = track_data['centroid_history'][-1]
                    track_data['entry_frame'] = self.frame_count
                    
                    if self.validation_enabled:
                        if self.validate_entry_by_behavior(track_id, self.frame_count):
                            self.birds_entered_roi.add(track_id)
                            final_counts_added += 1
                            print(f"FINAL: Bird #{track_id} counted (was in ROI {roi_hits}/{recent_frames} recent frames) - VALIDATED")
                        else:
                            print(f"FINAL: Bird #{track_id} rejected (was in ROI {roi_hits}/{recent_frames} recent frames) - FAILED VALIDATION")
                    else:
                        self.birds_entered_roi.add(track_id)
                        final_counts_added += 1
                        print(f"FINAL: Bird #{track_id} counted (was in ROI {roi_hits}/{recent_frames} recent frames)")
        
        if final_counts_added > 0:
            print(f"Added {final_counts_added} birds from end-of-video processing")
            
        
        # Display validation statistics
        if self.validation_enabled:
            total_validated = self.validation_stats['validated_real']
            total_rejected = self.validation_stats['rejected_false']
            total_processed = total_validated + total_rejected
            
            print(f"\nVALIDATION SUMMARY:")
            print(f"   Total birds processed: {total_processed}")
            print(f"   Validated as real: {total_validated}")
            print(f"   Rejected as false: {total_rejected}")
            if total_processed > 0:
                rejection_rate = (total_rejected / total_processed) * 100
                print(f"   False positive rejection rate: {rejection_rate:.1f}%")
        
        return final_counts_added
    
    def get_count(self):
        return len(self.birds_entered_roi)
    
    def get_tracking_info(self):
        info = {
            'total_birds_entered': len(self.birds_entered_roi),
            'active_tracks': len(self.bird_tracks),
            'recently_lost_tracks': len(self.recently_lost_tracks),
            'confirmed_entries': list(self.birds_entered_roi),
            'recovery_stats': self.recovery_stats.copy()
        }
        
        if self.validation_enabled:
            info['pending_validation'] = len(self.pending_validation_birds)
            info['validation_stats'] = self.validation_stats.copy()
        
        return info