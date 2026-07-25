import config

class FaceTracker:
    def __init__(self):
        self.tracked_faces = {}
        self.next_id = 1

    def update(self, detected_faces):
        current_tracked = []
        claimed_ids = set()
        
        for face in detected_faces:
            x1, y1, x2, y2 = face["bbox"]
            cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
            
            best_distance = float("inf")
            matched_id = None
            
            # FIX 1: Match to the closest available track, not just the first one
            for tid, tface in self.tracked_faces.items():
                if tid in claimed_ids:
                    continue  # Skip tracks that have already been assigned this frame
                    
                tcx, tcy = tface["center"]
                dist = ((cx - tcx) ** 2 + (cy - tcy) ** 2) ** 0.5

                if dist < config.TRACKING_DISTANCE and dist < best_distance:
                    best_distance = dist
                    matched_id = tid
            
            if matched_id:
                claimed_ids.add(matched_id)
                prev_bbox = self.tracked_faces[matched_id]["bbox"]
                
                # Apply EMA smoothing
                smooth_x1 = int(config.BBOX_EMA_ALPHA * x1 + (1 - config.BBOX_EMA_ALPHA) * prev_bbox[0])
                smooth_y1 = int(config.BBOX_EMA_ALPHA * y1 + (1 - config.BBOX_EMA_ALPHA) * prev_bbox[1])
                smooth_x2 = int(config.BBOX_EMA_ALPHA * x2 + (1 - config.BBOX_EMA_ALPHA) * prev_bbox[2])
                smooth_y2 = int(config.BBOX_EMA_ALPHA * y2 + (1 - config.BBOX_EMA_ALPHA) * prev_bbox[3])
                
                face["bbox"] = [smooth_x1, smooth_y1, smooth_x2, smooth_y2]
                face["track_id"] = matched_id
            else:
                # First observation
                face["bbox"] = [x1, y1, x2, y2]
                face["track_id"] = self.next_id
                claimed_ids.add(self.next_id)
                self.next_id += 1
            
            # FIX 2: Recompute center and physical distance using the final smoothed box
            final_x1, final_y1, final_x2, final_y2 = face["bbox"]
            face["center"] = ((final_x1 + final_x2) / 2, (final_y1 + final_y2) / 2)
            
            width = final_x2 - final_x1
            height = final_y2 - final_y1
            face_size = (width * height) ** 0.5
            
            face["distance"] = (
                config.CAMERA_FOCAL_LENGTH * config.AVERAGE_FACE_WIDTH_CM
            ) / (face_size + 1e-6)
            
            # Reset missed frames for active tracks
            face["missed_frames"] = 0
            
            self.tracked_faces[face["track_id"]] = face
            current_tracked.append(face)
            
        # FIX 3: Increment missed frames and purge stale tracks
        stale_ids = []
        for tid, tface in self.tracked_faces.items():
            if tid not in claimed_ids:
                tface["missed_frames"] = tface.get("missed_frames", 0) + 1
                if tface["missed_frames"] >= config.TRACKING_MAX_MISSING:
                    stale_ids.append(tid)
                    
        for tid in stale_ids:
            del self.tracked_faces[tid]
            
        return current_tracked