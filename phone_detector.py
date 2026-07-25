# phone_detector.py
import math

import config
from ultralytics import YOLO


class PhoneDetector:

    PHONE_CLASS_ID = 67

    def __init__(
        self,
        model_path="yolo11n.pt",
        conf=0.35
    ):

        self.model = YOLO(str(config.YOLO_MODEL))
        self.conf = conf

    def process(self, frame):

        results = self.model(
            frame,
            conf=self.conf,
            verbose=False
        )

        phones = []

        for result in results:

            if result.boxes is None:
                continue

            for box in result.boxes:

                cls = int(box.cls.item())

                if cls != self.PHONE_CLASS_ID:
                    continue

                x1, y1, x2, y2 = map(
                    int,
                    box.xyxy[0]
                )

                cx = (x1 + x2) // 2
                cy = (y1 + y2) // 2

                phones.append({

                    "center": (cx, cy),

                    "bbox": (
                        x1,
                        y1,
                        x2,
                        y2
                    ),

                    "confidence": float(
                        box.conf.item()
                    )

                })

        return phones

    @staticmethod
    def distance(p1, p2):

        return math.hypot(
            p1[0] - p2[0],
            p1[1] - p2[1]
        )

    def driver_using_phone(
        self,
        driver,
        driver_hands,
        phones,
        hand_threshold=140,
        face_threshold=180
    ):

        if driver is None:
            return False

        face_center = driver["center"]

        for phone in phones:

            phone_center = phone["center"]

            if self.distance(
                face_center,
                phone_center
            ) < face_threshold:

                return True

            for hand in driver_hands:

                if self.distance(
                    hand["center"],
                    phone_center
                ) < hand_threshold:

                    return True

        return False