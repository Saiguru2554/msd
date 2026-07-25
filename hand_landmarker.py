import time

import mediapipe as mp
import numpy as np
from mediapipe.tasks import python
from mediapipe.tasks.python import vision


class HandTracker:

    def __init__(
        self,
        model_path="models/hand/hand_landmarker.task",
        max_hands=20
    ):

        base_options = python.BaseOptions(
            model_asset_path=model_path
        )

        options = vision.HandLandmarkerOptions(

            base_options=base_options,

            running_mode=vision.RunningMode.VIDEO,

            num_hands=max_hands,

            min_hand_detection_confidence=0.5,

            min_hand_presence_confidence=0.5,

            min_tracking_confidence=0.5

        )

        self.detector = vision.HandLandmarker.create_from_options(
            options
        )

        self.start_time = time.time()

    def process(
        self,
        rgb_frame,
        width,
        height
    ):

        timestamp_ms = int(
            (time.time() - self.start_time) * 1000
        )

        mp_image = mp.Image(

            image_format=mp.ImageFormat.SRGB,

            data=rgb_frame

        )

        result = self.detector.detect_for_video(

            mp_image,

            timestamp_ms

        )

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

            if (
                result.handedness and
                i < len(result.handedness) and
                len(result.handedness[i]) > 0
            ):

                handedness = result.handedness[i][0].category_name

            hands.append({

                "id": i,

                "handedness": handedness,

                "confidence": (
                    result.handedness[i][0].score
                    if (
                        result.handedness and
                        i < len(result.handedness) and
                        len(result.handedness[i]) > 0
                    )
                    else 0.0
                ),

                "center": (
                    center_x,
                    center_y
                ),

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

                "landmarks_np": np.array(
                    points,
                    dtype=np.float32
                )

            })

        return hands

    def close(self):

        self.detector.close()