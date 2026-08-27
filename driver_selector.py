import math

import config as conf


class DriverSelector:
    def __init__(self):
        self.last_driver_id = None
        
        # Pull 2D driver region ratios from config (supports RHD/LHD changes)
        self.target_x_ratio = getattr(conf, "DRIVER_REGION_X_RATIO", 0.25)
        self.target_y_ratio = getattr(conf, "DRIVER_REGION_Y_RATIO", 0.45)
        
        # Professional hysteresis: New face must beat old face by this margin to trigger a switch
        self.switch_threshold = getattr(conf, "DRIVER_SWITCH_THRESHOLD", 0.1)
        self.driver_missing_frames = 0
        self.driver_max_missing_frames = getattr(
            conf, "DRIVER_MAX_MISSING_FRAMES", 10
        )
        
        # Edge margin for visibility scoring (pixels)
        self.edge_margin = 15

    def select_driver(self, tracked_faces, width, height):
        """
        Selects the driver strictly based on 2D spatial position, relative scale, 
        tracking history, and detection confidence. ZERO downstream dependencies.
        """
        if not tracked_faces:
            self.driver_missing_frames += 1

            if self.driver_missing_frames <= self.driver_max_missing_frames:
                return None, []

            self.last_driver_id = None
            self.driver_missing_frames = 0
            return None, []
        # Handle dict or list input safely
        faces_list = tracked_faces.values() if isinstance(tracked_faces, dict) else tracked_faces
        if not faces_list:
            self.driver_missing_frames += 1

            if self.driver_missing_frames <= self.driver_max_missing_frames:
                return None, []
            self.last_driver_id = None
            self.driver_missing_frames = 0
            return None, []
        self.driver_missing_frames = 0  
            
        # Dynamically find the maximum face area in the current frame for relative scaling
        max_area = max([(f.get("area") or ((f["bbox"][2] - f["bbox"][0]) * (f["bbox"][3] - f["bbox"][1]))) for f in faces_list])
        max_area = max(max_area, 1.0) # Prevent division by zero
        
        best_score = -1.0
        best_face = None
        
        current_driver_face = None
        current_driver_score = -1.0
        
        for face in faces_list:
            x1, y1, x2, y2 = face["bbox"]
            cx, cy = face["center"]
            face_id = face.get("track_id", face.get("id"))
            
            # --- 1. Position Score (2D Euclidean Distance to Target Region) ---
            dx = (cx / width) - self.target_x_ratio
            dy = (cy / height) - self.target_y_ratio
            dist = math.hypot(dx, dy)
            # dist of 0 = 1.0 score, dist of 0.5 = 0.0 score
            position_score = max(0.0, 1.0 - (dist * 2.0))
            
            # --- 2. Area Score (Relative to largest face) ---
            area = face.get("area") or ((x2 - x1) * (y2 - y1))
            norm_area = area / max_area
            
            # --- 3. Tracking History Score (Penalize flickering tracks) ---
            missed_frames = face.get("missed_frames", 0)
            max_missing = getattr(conf, "TRACKING_MAX_MISSING", 10.0)
            history_score = max(0.0, 1.0 - (missed_frames / max_missing))
            
            # --- 4. Detection Confidence Score ---
            conf_score = face.get("confidence", 0.0)
            
            # --- 5. Visibility Score (Edge Penalty) ---
            visibility_score = 1.0
            if (x1 < self.edge_margin or y1 < self.edge_margin or 
                x2 > (width - self.edge_margin) or y2 > (height - self.edge_margin)):
                visibility_score = 0.5  # Heavy penalty for faces leaving the frame boundary
                
            # --- Weighted Total (40/30/20/10) ---
            base_score = (position_score * 0.4) + (norm_area * 0.3) + (history_score * 0.2) + (conf_score * 0.1)
            total_score = base_score * visibility_score
            
            # Group debug metrics cleanly inside the face object
            face["driver_metrics"] = {
                "position": position_score,
                "area": norm_area,
                "history": history_score,
                "confidence": conf_score,
                "visibility": visibility_score,
                "total_score": total_score
            }
            
            if total_score > best_score:
                best_score = total_score
                best_face = face
                
            # Track the old driver's current score for hysteresis logic
            if face_id == self.last_driver_id:
                current_driver_face = face
                current_driver_score = total_score

        # --- 6. Hysteresis (Switch Threshold) ---
        # If the previous driver is still in frame, the new face must beat them by the margin
        if current_driver_face is not None and best_face is not current_driver_face:  # noqa: SIM102
            if best_score < (current_driver_score + self.switch_threshold):
                best_face = current_driver_face  # Reject the switch; maintain stability

        # --- Finalize Selection ---
        if best_face is not None:
            self.last_driver_id = best_face.get("track_id", best_face.get("id"))
        
        if best_face:
            # Expose the final confidence globally for the Dashboard
            best_face["driver_confidence"] = best_face["driver_metrics"]["total_score"]
            # Distance is pre-calculated by the Tracker/SCRFD, but we ensure it exists
            if "distance" not in best_face:
                best_face["distance"] = -1.0 # Fallback if upstream failed to attach distance
        driver_id = (
            best_face.get("track_id", best_face.get("id"))
            if best_face
            else None
        )
        passengers = [f for f in faces_list if f.get("track_id", f.get("id")) != driver_id]
        
        return best_face, passengers