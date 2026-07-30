import config as conf
import numpy as np
from scipy.optimize import linear_sum_assignment


class FaceTracker:
    def __init__(self):
        self.tracks = {}
        self.next_id = 1
        self.frame_count = 0
        
        # EMA alpha: 1.0 = trust new detection completely, 0.0 = trust history completely
        self.ema_alpha = getattr(conf, "TRACKER_EMA_ALPHA", 0.7)
        self.max_missing = getattr(conf, "TRACKING_MAX_MISSING", 10)
        self.iou_thresh = getattr(conf, "TRACKER_IOU_THRESH", 0.3)
        self.min_confidence = getattr(conf, "FACE_CONFIDENCE", 0.5)
        self.min_face_size = getattr(conf, "MIN_FACE_SIZE", 35)
        self.max_aspect_ratio = getattr(conf, "MAX_FACE_ASPECT_RATIO", 3.0)
        self.max_faces = getattr(conf, "MAX_FACES", 5)

        # A track must accumulate this many hits before it is "confirmed"
        # and exposed to the rest of the pipeline. This is the main defense
        # against single-frame false positives.
        self.min_hits_to_confirm = getattr(conf, "MIN_HITS_TO_CONFIRM", 3)
        
        # Camera intrinsics for distance estimation
        self.focal_length = getattr(conf, "CAMERA_FOCAL_LENGTH", 500.0) 
        self.known_face_width_cm = getattr(conf, "KNOWN_FACE_WIDTH_CM", 14.0)

    def _compute_iou(self, boxA, boxB):
        xA = max(boxA[0], boxB[0])
        yA = max(boxA[1], boxB[1])
        xB = min(boxA[2], boxB[2])
        yB = min(boxA[3], boxB[3])

        interArea = max(0, xB - xA) * max(0, yB - yA)
        if interArea == 0:
            return 0.0

        boxAArea = (boxA[2] - boxA[0]) * (boxA[3] - boxA[1])
        boxBArea = (boxB[2] - boxB[0]) * (boxB[3] - boxB[1])
        
        return interArea / float(boxAArea + boxBArea - interArea)

    def _validate_detection(self, face):
        """Filters out ghost detections, negative boxes, and crazy aspect ratios."""
        if face.get("confidence", 0.0) < self.min_confidence:
            return False
            
        x1, y1, x2, y2 = face["bbox"]
        w, h = x2 - x1, y2 - y1
        
        if w <= 0 or h <= 0:
            return False

        # Reject anything too small to be a real, usable face detection
        # (distant background faces, noise blobs, partial detections).
        if w < self.min_face_size or h < self.min_face_size:
            return False

        # Reject extreme aspect ratios (e.g., squashed or stretched boxes)
        if (w / h) > self.max_aspect_ratio or (h / w) > self.max_aspect_ratio:  # noqa: SIM103
            return False
            
        return True

    def _derive_metrics(self, float_box):
        """Derives clean, stable metrics from a smoothed float bounding box."""
        w = float_box[2] - float_box[0]
        h = float_box[3] - float_box[1]
        
        cx = float_box[0] + (w / 2.0)
        cy = float_box[1] + (h / 2.0)
        
        area = w * h
        distance = (self.known_face_width_cm * self.focal_length) / w if w > 0 else -1.0
        
        return (cx, cy), area, distance

    def update(self, detected_faces):
        self.frame_count += 1
        
        # 1. Filter Valid Detections
        valid_dets = [f for f in detected_faces if self._validate_detection(f)]
        det_boxes = [f["bbox"] for f in valid_dets]
        
        # 2. Predict Next State for Existing Tracks (Constant Velocity Model)
        track_ids = list(self.tracks.keys())
        pred_boxes = []
        
        for tid in track_ids:
            trk = self.tracks[tid]
            vx, vy = trk["velocity"]
            # Apply velocity to predict where the box should be in this frame
            px1 = trk["_float_bbox"][0] + vx
            py1 = trk["_float_bbox"][1] + vy
            px2 = trk["_float_bbox"][2] + vx
            py2 = trk["_float_bbox"][3] + vy
            pred_boxes.append([px1, py1, px2, py2])

        # 3. Build Cost Matrix for Hungarian Matching (1.0 - IoU)
        num_tracks = len(track_ids)
        num_dets = len(valid_dets)
        cost_matrix = np.ones((num_tracks, num_dets))
        
        for i, pbox in enumerate(pred_boxes):
            for j, dbox in enumerate(det_boxes):
                iou = self._compute_iou(pbox, dbox)
                cost_matrix[i, j] = 1.0 - iou

        # 4. Hungarian Assignment
        matched_trk_indices = set()
        matched_det_indices = set()
        
        if num_tracks > 0 and num_dets > 0:
            row_ind, col_ind = linear_sum_assignment(cost_matrix)
            
            for r, c in zip(row_ind, col_ind):
                # Ensure the match meets our minimum IoU requirement
                if cost_matrix[r, c] <= (1.0 - self.iou_thresh):
                    matched_trk_indices.add(r)
                    matched_det_indices.add(c)
                    
                    tid = track_ids[r]
                    det = valid_dets[c]
                    trk = self.tracks[tid]
                    
                    # Apply EMA to BBox and Confidence
                    old_f_box = trk["_float_bbox"]
                    new_f_box = [
                        (self.ema_alpha * det["bbox"][k]) + ((1 - self.ema_alpha) * old_f_box[k])
                        for k in range(4)
                    ]
                    
                    old_conf = trk["confidence"]
                    new_conf = (self.ema_alpha * det.get("confidence", 1.0)) + ((1 - self.ema_alpha) * old_conf)
                    
                    # Calculate new center and velocity
                    new_center, new_area, new_dist = self._derive_metrics(new_f_box)
                    old_center = trk["center"]
                    
                    vx = new_center[0] - old_center[0]
                    vy = new_center[1] - old_center[1]
                    
                    new_hits = trk["hits"] + 1

                    # Update Track State
                    trk.update({
                        "_float_bbox": new_f_box,
                        "bbox": [int(x) for x in new_f_box], # Expose clean ints to OpenCV
                        "confidence": new_conf,
                        "center": new_center,
                        "area": new_area,
                        "distance": new_dist,
                        "velocity": (vx, vy),
                        "age": trk["age"] + 1,
                        "hits": new_hits,
                        "missed_frames": 0,
                        "last_seen_frame": self.frame_count,
                        "active": True,
                        # Once confirmed, a track stays confirmed through brief
                        # coasting (missed frames) rather than flickering.
                        "confirmed": trk.get("confirmed", False) or new_hits >= self.min_hits_to_confirm
                    })

        # 5. Handle Unmatched Detections (Create New Tracks)
        for j, det in enumerate(valid_dets):
            if j not in matched_det_indices:
                f_box = [float(x) for x in det["bbox"]]
                center, area, dist = self._derive_metrics(f_box)
                
                self.tracks[self.next_id] = {
                    "track_id": self.next_id,
                    "_float_bbox": f_box,
                    "bbox": [int(x) for x in f_box],
                    "confidence": det.get("confidence", 1.0),
                    "center": center,
                    "area": area,
                    "distance": dist,
                    "velocity": (0.0, 0.0), # No velocity on frame 1
                    "age": 1,
                    "hits": 1,
                    "missed_frames": 0,
                    "last_seen_frame": self.frame_count,
                    "active": True,
                    "confirmed": self.min_hits_to_confirm <= 1
                }
                self.next_id += 1

        # 6. Handle Unmatched (Pre-existing) Tracks: Coast and Decay
        # NOTE: only tracks that existed *before* this frame's detections can
        # be "unmatched" and need coasting. Tracks created moments ago in
        # step 5 are handled separately below.
        for i, tid in enumerate(track_ids):
            if i not in matched_trk_indices:
                trk = self.tracks[tid]
                trk["missed_frames"] += 1
                trk["active"] = False
                trk["age"] += 1
                
                # Coasting: apply velocity to float box when unseen
                vx, vy = trk["velocity"]
                trk["_float_bbox"][0] += vx
                trk["_float_bbox"][1] += vy
                trk["_float_bbox"][2] += vx
                trk["_float_bbox"][3] += vy
                
                # Re-derive metrics from coasted box
                new_center, new_area, new_dist = self._derive_metrics(trk["_float_bbox"])
                trk["center"] = new_center
                trk["area"] = new_area
                trk["distance"] = new_dist
                trk["bbox"] = [int(x) for x in trk["_float_bbox"]]

        # 7. Prune dead tracks and finalize.
        # CRITICAL: this must iterate over ALL currently-known tracks
        # (matched, coasted, AND brand-new from step 5). The previous
        # implementation rebuilt self.tracks from only `track_ids` (captured
        # at the very start of this call, before step 5 ran), which silently
        # deleted every newly-created track before it was ever returned -
        # meaning update() could never actually surface a new face.
        self.tracks = {
            tid: trk for tid, trk in self.tracks.items()
            if trk["missed_frames"] <= self.max_missing
        }

        # Only expose CONFIRMED tracks downstream - this is what actually
        # filters one-frame false positives out of driver selection, the
        # occupant manager, and the dashboard, while still letting them
        # accumulate hits internally in case they turn out to be real.
        confirmed = [t for t in self.tracks.values() if t.get("confirmed")]

        # A vehicle cabin only has so many seats; cap to the configured
        # maximum and keep the strongest detections if there's ever a glut.
        if len(confirmed) > self.max_faces:
            confirmed.sort(key=lambda t: t["confidence"], reverse=True)
            confirmed = confirmed[:self.max_faces]

        return confirmed