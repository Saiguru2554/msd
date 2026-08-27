import math
import time

import config as conf
import cv2
import numpy as np

# 3D Model Points for solvePnP moved outside class to avoid recreation overhead
MODEL_POINTS = np.array([
    (0.0, 0.0, 0.0),             # Nose tip
    (0.0, -330.0, -65.0),        # Chin
    (-225.0, 170.0, -135.0),     # Left eye corner
    (225.0, 170.0, -135.0),      # Right eye corner
    (-150.0, -150.0, -125.0),    # Left mouth
    (150.0, -150.0, -125.0)      # Right mouth
], dtype=np.float64)


class OccupantManager:
    def __init__(self):
        # Strict Config Mapping (No getattr silent fallbacks)
        self.min_confidence = conf.MIN_CONFIDENCE
        self.hand_face_ratio = conf.HAND_FACE_DISTANCE_RATIO
        self.phone_hand_ratio = conf.PHONE_HAND_DISTANCE_RATIO
        self.wheel_roi = conf.STEERING_WHEEL_ROI
        self.ema_alpha = conf.HEADPOSE_SMOOTHING_ALPHA
        
        # Sanity Checks (Fail-fast at initialization)
        assert len(self.wheel_roi) == 4, "STEERING_WHEEL_ROI must be a tuple/list of 4 normalized coordinates."
        assert self.hand_face_ratio > 0, "HAND_FACE_DISTANCE_RATIO must be positive."
        assert self.phone_hand_ratio > 0, "PHONE_HAND_DISTANCE_RATIO must be positive."
        assert 0.0 < self.ema_alpha <= 1.0, "HEADPOSE_SMOOTHING_ALPHA must be between 0.0 and 1.0"

        self.camera_matrix = None
        self.dist_coeffs = np.zeros((4, 1))
        self.events = []
        self.frame_number = 0
        self.prev_geometry = {
            "ear": 0.0,
            "mar": 0.0,
            "yaw": 0.0,
            "pitch": 0.0,
            "roll": 0.0,

            "raw_ear": 0.0,
            "raw_mar": 0.0,
            "raw_yaw": 0.0,
            "raw_pitch": 0.0,
            "raw_roll": 0.0,

            "gaze": "CENTER",
            "quality": 0.0,
            "head_pose_valid": False,

            "rvec": None,
            "tvec": None,
        }
        
        


    def _get_default_state(self, faces, hands, phones,timestamp):
        """Returns a populated but zeroed/safe state if no driver exists."""

        return {
            "timestamp": timestamp,
            "driver": None,
            "driver_id": None,
            "driver_visible": False,
            "driver_confidence": 0.0,
            "driver_distance": -1.0,
            "driver_bbox": [0, 0, 0, 0],
            "driver_face_width": 0.0,
            "driver_face_height": 0.0,
            "driver_score": 0.0,

            "occupant_count": len(faces) if faces is not None else 0,
            "passenger_count": max(0, len(faces) - 1) if faces is not None else 0,
            "passengers": faces if faces is not None else [],

            "driver_hands": [],
            "passenger_hands": [],
            
            # --- FIXED: Added missing wheel state keys ---
            "hands_on_wheel": False,
            "hands_inside_roi": 0,
            "driver_hands_detected": 0,
            
            "hand_count": len(hands) if hands is not None else 0,

            "driver_phone": False,
            "driver_phones": [],
            "passenger_phones": [],
            "phone_count": len(phones) if phones is not None else 0,

            "landmarks": None,
            "image_points": None,
            "landmarks_valid": False,
            
            # Geometry
            "geometry_quality": 0.0,
            "head_pose_valid": False,
            # Smoothed Geometry
            "ear": 0.0,
            "mar": 0.0,
            "yaw": 0.0,
            "pitch": 0.0,
            "roll": 0.0,
            # Raw Geometry
            "raw_ear": 0.0,
            "raw_mar": 0.0,
            "raw_yaw": 0.0,
            "raw_pitch": 0.0,
            "raw_roll": 0.0,
            "gaze": "CENTER",
            # Pose
            "rvec": None,
            "tvec": None,
            
            "timestamp": timestamp,
            "frame_number": getattr(self, "frame_number", 0),
            
            "events": [],
            
            # --- FIXED: Added missing debug dictionary ---
            "association_debug": {}
        }

    # ==========================================
    # MATH HELPERS
    # ==========================================
    @staticmethod
    def _get_center(bbox):
        x1, y1, x2, y2 = bbox
        return (x1 + x2) / 2.0, (y1 + y2) / 2.0

    @staticmethod
    def _calc_dist(p1, p2):
        return math.hypot(p1[0] - p2[0], p1[1] - p2[1])

    @staticmethod
    def _get_id(entity):
        """Helper to safely extract the entity ID across all tracker formats."""
        if entity is None: 
            return None
        return entity.get("track_id", entity.get("id"))

    # ==========================================
    # ASSOCIATION LAYER
    # ==========================================
    def _associate_hands(self, driver_face, passengers, hands):
        driver_hands = []
        passenger_hands = []
        hand_to_face = {}
        
        if not hands:
            return driver_hands, passenger_hands, hand_to_face
            
        driver_id = self._get_id(driver_face)
        all_faces = [driver_face] if driver_face else []
        all_faces.extend(passengers)
        
        # Track assignments to enforce limits (Max 2 hands per face)
        face_hand_count = {self._get_id(f): 0 for f in all_faces}
        
        # Sort hands by confidence to ensure we assign the most certain detections first
        sorted_hands = sorted(enumerate(hands), key=lambda x: x[1].get("confidence", 1.0), reverse=True)
        
        for original_idx, hand in sorted_hands:
            if hand.get("confidence", 1.0) < self.min_confidence:
                continue
                
            hc = self._get_center(hand["bbox"])
            best_dist = float('inf')
            best_face = None
            
            for face in all_faces:
                if not face.get("active", True):
                    continue
                if face.get("confidence", 1.0) < self.min_confidence:
                    continue
                    
                fc = self._get_center(face["bbox"])
                x1, y1, x2, y2 = face["bbox"]
                
                # Bounding Box Expansion ROI
                margin_w = (x2 - x1) * self.hand_face_ratio
                margin_h = (y2 - y1) * self.hand_face_ratio
                
                exp_x1 = x1 - margin_w
                exp_y1 = y1 - margin_h
                exp_x2 = x2 + margin_w
                exp_y2 = y2 + margin_h
                
                # Point-in-Rectangle Guard
                if not (exp_x1 <= hc[0] <= exp_x2 and exp_y1 <= hc[1] <= exp_y2):
                    continue
                
                dist = self._calc_dist(hc, fc)
                if dist < best_dist:
                    best_dist = dist
                    best_face = face
                    
            if best_face:
                best_id = self._get_id(best_face)
                
                if face_hand_count[best_id] >= 2:
                    continue
                    
                face_hand_count[best_id] += 1
                
                hand["associated_face_id"] = best_id
                hand["association_distance"] = best_dist
                hand["association_type"] = "HAND"
                
                hand_to_face[original_idx] = best_face
                
                if best_id == driver_id:
                    driver_hands.append(hand)
                else:
                    passenger_hands.append(hand)
                    
        return driver_hands, passenger_hands, hand_to_face

    def _associate_phones(self, phones, hands, hand_to_face, driver_face):
        driver_phones = []
        passenger_phones = []
        
        if not phones:
            return driver_phones, passenger_phones
            
        driver_id = self._get_id(driver_face)
        hand_phone_count = {}
        
        sorted_phones = sorted(phones, key=lambda x: x.get("confidence", 1.0), reverse=True)
        
        for phone in sorted_phones:
            if phone.get("confidence", 1.0) < self.min_confidence:
                continue
                
            pc = self._get_center(phone["bbox"])
            best_dist = float('inf')
            best_h_idx = None
            best_threshold = 0.0
            
            for h_idx, owner_face in hand_to_face.items():
                hand = hands[h_idx]
                hc = self._get_center(hand["bbox"])
                
                hx1, hy1, hx2, hy2 = hand["bbox"]
                hand_scale = max(hx2 - hx1, hy2 - hy1)
                
                threshold = self.phone_hand_ratio * hand_scale
                
                dist = self._calc_dist(pc, hc)
                if dist < best_dist and dist < threshold:
                    best_dist = dist
                    best_h_idx = h_idx
                    best_threshold = threshold
                    
            if best_h_idx is not None:
                # Cap phone assignments per hand (Max 1 phone per hand)
                if hand_phone_count.get(best_h_idx, 0) >= 1:
                    continue
                    
                hand_phone_count[best_h_idx] = 1
                owner_face = hand_to_face[best_h_idx]
                owner_id = self._get_id(owner_face)
                
                phone["associated_face_id"] = owner_id
                phone["associated_hand_idx"] = best_h_idx
                phone["association_distance"] = best_dist
                phone["association_threshold"] = best_threshold
                phone["association_type"] = "PHONE"
                
                if owner_id == driver_id:
                    driver_phones.append(phone)
                else:
                    passenger_phones.append(phone)
                    
        return driver_phones, passenger_phones

    def _associate_entities(self, driver_face, passengers, hands, phones):
        """Master orchestrator for all object-to-face associations."""
        d_hands, p_hands, hand_to_face = self._associate_hands(driver_face, passengers, hands)
        d_phones, p_phones = self._associate_phones(phones, hands, hand_to_face, driver_face)
        
        total_hands = len(hands) if hands else 0
        mapped_hands = len(d_hands) + len(p_hands)
        
        total_phones = len(phones) if phones else 0
        mapped_phones = len(d_phones) + len(p_phones)
        
        association_debug = {
            "hands_mapped": mapped_hands,
            "unmapped_hands": total_hands - mapped_hands,
            "phones_mapped": mapped_phones,
            "unmapped_phones": total_phones - mapped_phones,
            "hand_to_face_map": {str(k): self._get_id(v) for k, v in hand_to_face.items()}
        }
        
        return d_hands, p_hands, d_phones, p_phones, association_debug

    # ==========================================
    # CABIN STATE CHECKS
    # ==========================================
    def _check_hands_on_wheel(self, driver_hands, frame_shape):
        """
        Evaluates driver hands against the steering wheel ROI.
        Returns a dictionary designed to be directly unpacked into the occupant state.
        """
        if not driver_hands:
            return {
                "hands_on_wheel": False,
                "hands_inside_roi": 0,
                "driver_hands_detected": 0
            }

        h, w = frame_shape[:2]
        wx1, wy1 = int(self.wheel_roi[0] * w), int(self.wheel_roi[1] * h)
        wx2, wy2 = int(self.wheel_roi[2] * w), int(self.wheel_roi[3] * h)
        
        hands_inside_roi = 0
        
        for hand in driver_hands:
            cx, cy = self._get_center(hand["bbox"])
            
            # Check ROI intersection
            if wx1 <= cx <= wx2 and wy1 <= cy <= wy2:
                hands_inside_roi += 1
                hand["on_wheel"] = True 
            else:
                hand["on_wheel"] = False
                
        return {
            "hands_on_wheel": hands_inside_roi > 0,
            "hands_inside_roi": hands_inside_roi,
            "driver_hands_detected": len(driver_hands)
        }


    # ==========================================
    # GEOMETRY LAYER
    # ==========================================
    def _calculate_ear(self, left_eye, right_eye):
        """
        Calculates the average Eye Aspect Ratio (EAR).
        Robust against single-eye occlusion (head turns).
        """
        def eye_aspect_ratio(eye):
            if eye is None or len(eye) != 6:
                return None
            h = self._calc_dist(eye[0], eye[3])
            if h <= 1e-6:
                return None
            v1 = self._calc_dist(eye[1], eye[5])
            v2 = self._calc_dist(eye[2], eye[4])
            return (v1 + v2) / (2.0 * h)

        left = eye_aspect_ratio(left_eye)
        right = eye_aspect_ratio(right_eye)

        # Average the valid eyes. If one is occluded, use the other.
        valid_ears = [e for e in (left, right) if e is not None]
        
        if not valid_ears:
            return 0.0

        return sum(valid_ears) / len(valid_ears)

    def _calculate_mar(self, mouth):
        """
        Calculates Mouth Aspect Ratio (MAR).
        """
        if mouth is None or len(mouth) != 8:
            return 0.0

        h = self._calc_dist(mouth[0], mouth[4])
        if h <= 1e-6:
            return 0.0

        v1 = self._calc_dist(mouth[1], mouth[7])
        v2 = self._calc_dist(mouth[2], mouth[6])
        v3 = self._calc_dist(mouth[3], mouth[5])

        return (v1 + v2 + v3) / (3.0 * h)

    def _estimate_head_pose(self, image_points, frame_shape):
        """
        Estimates yaw, pitch and roll using solvePnP.
        Includes robust NumPy shape validation.
        """
        if image_points is None:
            return None
            
        image_points = np.asarray(image_points, dtype=np.float64)
        
        # Safely catch malformed landmark arrays before solvePnP
        if image_points.shape != (6, 2):
            return None

        h, w = frame_shape[:2]

        if (
            self.camera_matrix is None
            or self.camera_matrix[0, 2] != w / 2
            or self.camera_matrix[1, 2] != h / 2
        ):
            focal = float(w)
            self.camera_matrix = np.array(
                [
                    [focal, 0.0, w / 2],
                    [0.0, focal, h / 2],
                    [0.0, 0.0, 1.0],
                ],
                dtype=np.float64,
            )

        success, rvec, tvec = cv2.solvePnP(
            MODEL_POINTS,
            image_points,
            self.camera_matrix,
            self.dist_coeffs,
            flags=cv2.SOLVEPNP_ITERATIVE,
        )

        if not success:
            return None

        rotation_matrix, _ = cv2.Rodrigues(rvec)
        pose_matrix = cv2.hconcat((rotation_matrix, tvec))
        _, _, _, _, _, _, euler = cv2.decomposeProjectionMatrix(pose_matrix)

        pitch = float(np.clip(euler[0][0], -90.0, 90.0))
        yaw = float(np.clip(euler[1][0], -90.0, 90.0))
        roll = float(np.clip(euler[2][0], -90.0, 90.0))

        return {
            "yaw": yaw,
            "pitch": pitch,
            "roll": roll,
            "rvec": rvec,
            "tvec": tvec,
            "valid": True,
        }

    def _estimate_gaze(self, left_eye, right_eye, iris_left, iris_right):
        """
        Coarse gaze estimation using iris center.
        """
        def ratio(eye, iris):
            if eye is None or iris is None:
                return None
            if len(eye) < 4 or len(iris) == 0:
                return None

            left_corner = eye[0][0]
            right_corner = eye[3][0]
            width = right_corner - left_corner

            if abs(width) <= 1e-6:
                return None

            iris_center = sum(p[0] for p in iris) / len(iris)
            return (iris_center - left_corner) / width

        left_ratio = ratio(left_eye, iris_left)
        right_ratio = ratio(right_eye, iris_right)

        valid = [r for r in (left_ratio, right_ratio) if r is not None]

        if not valid:
            return "CENTER"

        avg = sum(valid) / len(valid)

        if avg < 0.40:
            return "LEFT"
        if avg > 0.60:
            return "RIGHT"

        return "CENTER"

    def _compute_geometry(self, driver_face, frame_shape):
        """
        Computes smoothed geometry for the current driver.
        """
        if not driver_face.get("landmarks_valid", False):
            return {
                "raw_ear": 0.0,
                "raw_mar": 0.0,
                "raw_yaw": 0.0,
                "raw_pitch": 0.0,
                "raw_roll": 0.0,
                "ear": 0.0,
                "mar": 0.0,
                "yaw": 0.0,
                "pitch": 0.0,
                "roll": 0.0,
                "gaze": "UNKNOWN",
                "quality": 0.0,
                "head_pose_valid": False,
                "rvec": None,
                "tvec": None,
        }

        raw_ear = self._calculate_ear(driver_face.get("left_eye"), driver_face.get("right_eye"))
        raw_mar = self._calculate_mar(driver_face.get("mouth"))
        
        pose = self._estimate_head_pose(driver_face.get("image_points"), frame_shape)

        if pose is None:
            raw_yaw = 0.0
            raw_pitch = 0.0
            raw_roll = 0.0
            rvec = None
            tvec = None
            head_pose_valid = False
        else:
            raw_yaw = pose["yaw"]
            raw_pitch = pose["pitch"]
            raw_roll = pose["roll"]
            rvec = pose["rvec"]
            tvec = pose["tvec"]
            head_pose_valid = True

        gaze = self._estimate_gaze(
            driver_face.get("left_eye"),
            driver_face.get("right_eye"),
            driver_face.get("iris_left"),
            driver_face.get("iris_right"),
        )

        a = self.ema_alpha

        # EMA Reset: Snap to raw if the previous frame was invalid/untracked
        if self.prev_geometry.get("quality", 0.0) == 0.0:
            ear = raw_ear
            mar = raw_mar
            yaw = raw_yaw
            pitch = raw_pitch
            roll = raw_roll
        else:
            ear = raw_ear
            mar = raw_mar
            yaw = a * raw_yaw + (1.0 - a) * self.prev_geometry["yaw"]
            pitch = a * raw_pitch + (1.0 - a) * self.prev_geometry["pitch"]
            roll = a * raw_roll + (1.0 - a) * self.prev_geometry["roll"]

        # Quality blends tracker confidence with pose success
        base_confidence = driver_face.get("confidence", 0.0)
        quality = base_confidence if head_pose_valid else (base_confidence * 0.5)

        geo = {
            "raw_ear": raw_ear,
            "raw_mar": raw_mar,
            "raw_yaw": raw_yaw,
            "raw_pitch": raw_pitch,
            "raw_roll": raw_roll,
            
            "ear": ear,
            "mar": mar,
            "yaw": yaw,
            "pitch": pitch,
            "roll": roll,
            
            "gaze": gaze,
            "quality": quality,
            "head_pose_valid": head_pose_valid,
            
            "rvec": rvec,
            "tvec": tvec,
        }

        self.prev_geometry = geo.copy()
        return geo

    def process(self, faces, driver_face, hands, phones, frame_shape, timestamp):
        """
        Main entry point for the OccupantManager. 
        Acts as a central telemetry bus, broadcasting a rich state object 
        for downstream modules (Behaviour Engine, Dashboard, CSV Logger).
        """
        self.frame_number += 1
        faces = faces or []
        hands = hands or []
        phones = phones or []
        # Driver selection 
    
        if driver_face is None:
            # Fallback must also populate the rich default state
            return self._get_default_state(faces, hands, phones, timestamp)

        # Standardized ID retrieval & Calibration check
        driver_id = self._get_id(driver_face)
        passengers = [
            f for f in faces
            if self._get_id(f) != driver_id
        ]

        # Pre-extract driver metadata to avoid repeated lookups
        driver_bbox = driver_face.get("bbox", [0, 0, 0, 0])
        driver_width = driver_bbox[2] - driver_bbox[0]
        driver_height = driver_bbox[3] - driver_bbox[1]
        driver_confidence = driver_face.get("confidence", 0.0)
        driver_score = driver_face.get("score", driver_confidence)
        driver_distance = driver_face.get("distance", -1.0)

        # Unified Association Layer
        (
            d_hands,
            p_hands,
            d_phones,
            p_phones,
            association_debug,
        ) = self._associate_entities(
            driver_face,
            passengers,
            hands,
            phones,
        )

        # Geometry computation
        geo = self._compute_geometry(driver_face, frame_shape)


        # Hands-on-wheel evaluation
        wheel_state = self._check_hands_on_wheel(d_hands, frame_shape)


        # Clear events after capturing them for this frame's payload
        current_events = self.events.copy()
        self.events.clear()

        # The massive ROS-style telemetry payload
        return {
            # Temporal
            "timestamp": driver_face.get("timestamp", timestamp),
            "frame_number": self.frame_number,
            
            # Entities (For Dashboard & Visualization)
            "driver": driver_face,
            "passengers": passengers,
            "driver_hands": d_hands,
            "driver_phones": d_phones,
            "passenger_hands": p_hands,
            "passenger_phones": p_phones,

            # Counts
            "occupant_count": len(faces),
            "passenger_count": len(passengers),
            "hand_count": len(hands),
            "phone_count": len(phones),
            
            # Behaviour Engine Flags
            "driver_visible": driver_face.get("active", True) ,
            "landmarks_valid": driver_face.get("landmarks_valid", False),
            "driver_phone": bool(d_phones),
            
            # Driver Metadata
            "driver_id": driver_id,
            "driver_bbox": driver_bbox,
            "driver_face_width": driver_width,
            "driver_face_height": driver_height,
            "driver_distance": driver_distance,
            "driver_confidence": driver_confidence,
            "driver_score": driver_score,
            
            # Quality metrics
            "geometry_quality": geo["quality"],
            "head_pose_valid": geo.get("head_pose_valid", False),
            
            # Smoothed Geometry
            "ear": geo["ear"],
            "mar": geo["mar"],
            "yaw": geo["yaw"],
            "pitch": geo["pitch"],
            "roll": geo["roll"],
            
            # Raw Geometry (For CSV/Debugging)
            "raw_ear": geo.get("raw_ear", 0.0),
            "raw_mar": geo.get("raw_mar", 0.0),
            "raw_yaw": geo.get("raw_yaw", 0.0),
            "raw_pitch": geo.get("raw_pitch", 0.0),
            "raw_roll": geo.get("raw_roll", 0.0),
            "gaze": geo.get("gaze", "UNKNOWN"),
            
            
            
            # Wheel State (hands_on_wheel, hands_inside_roi, driver_hands_detected)
            **wheel_state,
            
            
            # Events & Debug
            "events": current_events,
            "association_debug": association_debug,
            
            # Landmarks / 3D (For Visualizers)
            "landmarks": driver_face.get("landmarks"),
            "image_points": driver_face.get("image_points"),
            "rvec": geo.get("rvec"),
            "tvec": geo.get("tvec"),
        }