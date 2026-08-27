import config as conf
from ultralytics import YOLO


class PhoneDetector:
    # COCO dataset class ID for 'cell phone'
    PHONE_CLASS_ID = 67

    def __init__(self, model_path=None, conf_thresh=None):
        # Dynamically load paths and thresholds from the config
        if model_path is None:
            model_path = str(conf.YOLO_MODEL)
        else:
            model_path = str(model_path)
            
        if conf_thresh is None:
            self.conf_thresh = getattr(conf, "PHONE_CONFIDENCE", 0.35)
        else:
            self.conf_thresh = conf_thresh

        self.model = YOLO(model_path)

    def process(self, frame):
        """
        Runs YOLO inference to detect cell phones in the frame.
        Returns a list of dictionaries containing bounding boxes and confidences.
        """
        results = self.model(
            frame,
            conf=self.conf_thresh,
            imgsz=640,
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

                x1, y1, x2, y2 = map(int, box.xyxy[0])
                cx = (x1 + x2) // 2
                cy = (y1 + y2) // 2

                phones.append({
                    "center": (cx, cy),
                    "bbox": (x1, y1, x2, y2),
                    "confidence": float(box.conf.item())
                })

        return phones