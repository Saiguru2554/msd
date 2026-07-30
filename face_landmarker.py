import time

import config as conf
import cv2
import mediapipe as mp
import numpy as np

from mediapipe.tasks import python
from mediapipe.tasks.python import vision

class FaceLandmarker:
    # --- MediaPipe Standard Indices ---
    # Left/Right refers to the image side (Left Eye = Subject's Right Eye if unmirrored)
    LEFT_EYE_IDXS = [33, 160, 158, 133, 153, 144]  # noqa: RUF012
    RIGHT_EYE_IDXS = [362, 385, 387, 263, 373, 380]  # noqa: RUF012
    MOUTH_IDXS = [78, 81, 13, 311, 308, 402, 14, 178]  # noqa: RUF012
    
    # Points required for cv2.solvePnP (Head Pose)
    NOSE_TIP_IDX = 1
    CHIN_IDX = 152
    MOUTH_LEFT_IDX = 61
    MOUTH_RIGHT_IDX = 291
    LEFT_EYE_CORNER_IDX = 33
    RIGHT_EYE_CORNER_IDX = 263
    POSE_IDXS = [NOSE_TIP_IDX, CHIN_IDX, LEFT_EYE_CORNER_IDX, RIGHT_EYE_CORNER_IDX, MOUTH_LEFT_IDX, MOUTH_RIGHT_IDX]  # noqa: RUF012
    
    # Iris points (Requires refine_landmarks=True)
    LEFT_IRIS_IDXS = [468, 469, 470, 471, 472]  # noqa: RUF012
    RIGHT_IRIS_IDXS = [473, 474, 475, 476, 477]  # noqa: RUF012

    def __init__(self, model_path=None):
        model_path = model_path or str(conf.FACE_MODEL)
        base_options = python.BaseOptions(
            model_asset_path=str(model_path)
        )

        options = vision.FaceLandmarkerOptions(
            base_options=base_options,
            running_mode=vision.RunningMode.IMAGE,
            num_faces=1,
            output_face_blendshapes=False,
            output_facial_transformation_matrixes=True
        )

        self.face_landmarker = vision.FaceLandmarker.create_from_options(options)
        
        # ADAS standard padding to give MediaPipe contextual background
        self.crop_padding_ratio = getattr(conf, "FACE_CROP_PADDING", 1.25)

    def process(self, frame, bbox):
        """
        Extracts a perfect square crop (padded if on borders), runs MediaPipe, 
        and extracts highly structured, domain-agnostic landmark subsets.
        """
        current_time = time.time()
        
        x1, y1, x2, y2 = bbox
        box_w = x2 - x1
        box_h = y2 - y1
        
        if box_w <= 0 or box_h <= 0:
            return {"landmarks_valid": False, "timestamp": current_time}
            
        cx, cy = x1 + (box_w / 2.0), y1 + (box_h / 2.0)
        
        # 1. Calculate Perfect Square Mathematical Bounds
        size = int(max(box_w, box_h) * self.crop_padding_ratio)
        half_size = size // 2
        
        math_x1 = int(cx - half_size)
        math_y1 = int(cy - half_size)
        math_x2 = math_x1 + size
        math_y2 = math_y1 + size
        
        # 2. Handle Borders via Padding (Do NOT squash the aspect ratio)
        h_frame, w_frame = frame.shape[:2]
        
        valid_x1 = max(0, math_x1)
        valid_y1 = max(0, math_y1)
        valid_x2 = min(w_frame, math_x2)
        valid_y2 = min(h_frame, math_y2)
        
        roi = frame[valid_y1:valid_y2, valid_x1:valid_x2]
        
        pad_top = valid_y1 - math_y1
        pad_bottom = math_y2 - valid_y2
        pad_left = valid_x1 - math_x1
        pad_right = math_x2 - valid_x2
        
        # Create a perfect size x size square, filling out-of-bounds area with black
        square_crop = cv2.copyMakeBorder(
            roi, pad_top, pad_bottom, pad_left, pad_right, 
            cv2.BORDER_CONSTANT, value=[0, 0, 0]
        )
        
        # 3. Process the Square Crop
        rgb_crop = cv2.cvtColor(square_crop, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb_crop
        )
        results = self.face_landmarker.detect(mp_image)
        
        if not results.face_landmarks:
            return {"landmarks_valid": False, "timestamp": current_time}
            
        mesh = results.face_landmarks[0]
        
        # 4. Remap Coordinates
        global_landmarks = []
        for lm in mesh:
            # Because our crop is a perfect square originating at math_x1/math_y1,
            # mapping back to global space is a direct linear translation.
            gx = math_x1 + (lm.x * size)
            gy = math_y1 + (lm.y * size)
            gz = lm.z * size # Scale depth relative to face size
            global_landmarks.append((gx, gy, gz))
            
        # 5. Extract Subsets for Downstream Modules
        left_eye_pts = [global_landmarks[i] for i in self.LEFT_EYE_IDXS]
        right_eye_pts = [global_landmarks[i] for i in self.RIGHT_EYE_IDXS]
        mouth_pts = [global_landmarks[i] for i in self.MOUTH_IDXS]
        
        # Image points for solvePnP (Strictly 2D: x, y only)
        image_points = np.array([
            global_landmarks[i][:2] for i in self.POSE_IDXS
        ], dtype="double")
        
        # Iris points (Handle gracefully if model version doesn't support them)
        try:
            iris_left = [global_landmarks[i] for i in self.LEFT_IRIS_IDXS]
            iris_right = [global_landmarks[i] for i in self.RIGHT_IRIS_IDXS]
        except IndexError:
            iris_left, iris_right = [], []
            
        # 6. Return Structured ADAS Payload
        return {
            "landmarks_valid": True,
            "timestamp": current_time,
            
            # Quality & Meta
            "face_size": size,
            "crop_bbox": [math_x1, math_y1, math_x2, math_y2],
            
            # Core Subsets for EAR/MAR
            "left_eye": left_eye_pts,
            "right_eye": right_eye_pts,
            "mouth": mouth_pts,
            
            # Gaze tracking
            "iris_left": iris_left,
            "iris_right": iris_right,
            
            # Head Pose tracking
            "image_points": image_points,
            "nose_tip": global_landmarks[self.NOSE_TIP_IDX],
            "chin": global_landmarks[self.CHIN_IDX],
            "left_eye_corner": global_landmarks[self.LEFT_EYE_CORNER_IDX],
            "right_eye_corner": global_landmarks[self.RIGHT_EYE_CORNER_IDX],
            "mouth_left": global_landmarks[self.MOUTH_LEFT_IDX],
            "mouth_right": global_landmarks[self.MOUTH_RIGHT_IDX],
            
            # Fallback for unforeseen calculations
            "landmarks": global_landmarks 
        }

    def close(self):
        self.face_landmarker.close()