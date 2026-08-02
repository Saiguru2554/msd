import time

import config as conf
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python
from mediapipe.tasks.python import vision


class HandTracker:
    def __init__(self, model_path=None, max_hands=None):
        # Dynamically load the absolute path from our centralized config
        if model_path is None:
            model_path = str(conf.HAND_MODEL)
        else:
            model_path = str(model_path)

        # A cabin realistically holds ~4 occupants x 2 hands. Capping this
        # (was hardcoded to 20) cuts compute and reduces low-quality/ghost
        # hand detections in a cluttered scene.
        if max_hands is None:
            max_hands = getattr(conf, "MAX_HANDS", 8)

        det_conf = getattr(conf, "HAND_DETECTION_CONFIDENCE", 0.5)
        presence_conf = getattr(conf, "HAND_PRESENCE_CONFIDENCE", 0.5)
        track_conf = getattr(conf, "HAND_TRACKING_CONFIDENCE", 0.5)

        base_options = python.BaseOptions(model_asset_path=model_path)
        options = vision.HandLandmarkerOptions(
            base_options=base_options,
            running_mode=vision.RunningMode.VIDEO,
            num_hands=max_hands,
            min_hand_detection_confidence=det_conf,
            min_hand_presence_confidence=presence_conf,
            min_tracking_confidence=track_conf
        )
        
        self.detector = vision.HandLandmarker.create_from_options(options)
        self.start_time = time.time()
        self._last_timestamp_ms = -1

    def process(self, rgb_frame, width, height):
        # detect_for_video requires strictly increasing timestamps; guard
        # against any clock jitter producing a duplicate/decreasing value,
        # which would otherwise raise inside MediaPipe and drop the frame.
        timestamp_ms = int((time.time() - self.start_time) * 1000)
        if timestamp_ms <= self._last_timestamp_ms:
            timestamp_ms = self._last_timestamp_ms + 1
        self._last_timestamp_ms = timestamp_ms

        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb_frame
        )
        
        result = self.detector.detect_for_video(mp_image, timestamp_ms)
        hands = []

        if not result.hand_landmarks:
            return hands

        for i, landmarks in enumerate(result.hand_landmarks):
            xs = []
            ys = []
            points = []

            for lm in landmarks:
                x = int(lm.x * width)
                y = int(lm.y * height)
                
                points.append((x, y))
                xs.append(x)
                ys.append(y)

            center_x = int(sum(xs) / len(xs))
            center_y = int(sum(ys) / len(ys))
            
            handedness = "Unknown"
            if (result.handedness and 
                i < len(result.handedness) and 
                len(result.handedness[i]) > 0):
                handedness = result.handedness[i][0].category_name

            confidence = 0.0
            if (result.handedness and 
                i < len(result.handedness) and 
                len(result.handedness[i]) > 0):
                confidence = result.handedness[i][0].score

            hands.append({
                "id": i,
                "handedness": handedness,
                "confidence": confidence,
                "center": (center_x, center_y),
                "wrist": points[0],
                "index_tip": points[8],
                "thumb_tip": points[4],
                "middle_tip": points[12],
                "bbox": (
                    min(xs),
                    min(ys),
                    max(xs),
                    max(ys)
                ),
                "landmarks": points,
                "landmarks_np": np.array(points, dtype=np.float32)
            })

        return hands

    def close(self):
        self.detector.close()