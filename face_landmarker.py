import time
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import cv2

LEFT_EYE = [33, 160, 158, 133, 153, 144]
RIGHT_EYE = [362, 385, 387, 263, 373, 380]
MOUTH = [13, 14, 78, 308]
HEAD_POSE = {
    "nose": 1,
    "chin": 152,
    "left_eye": 33,
    "right_eye": 263,
    "left_mouth": 61,
    "right_mouth": 291
}

class FaceLandmarker:
    def __init__(self, model_path="models/face_landmarker.task"):
        base_options = python.BaseOptions(model_asset_path=model_path)
        options = vision.FaceLandmarkerOptions(
            base_options=base_options,
            running_mode=vision.RunningMode.VIDEO,
            num_faces=1,
            min_face_detection_confidence=0.5,
            min_face_presence_confidence=0.5,
            min_tracking_confidence=0.5,
            output_face_blendshapes=False,
            output_facial_transformation_matrixes=False
        )
        self.detector = vision.FaceLandmarker.create_from_options(options)
        self.start_time = time.time()

    def process(self, frame, bbox):
        h, w = frame.shape[:2]
        x1, y1, x2, y2 = bbox

        # Crop face with a small padding for higher precision
        pad_x = int((x2 - x1) * 0.15)
        pad_y = int((y2 - y1) * 0.15)
        cx1, cy1 = max(0, x1 - pad_x), max(0, y1 - pad_y)
        cx2, cy2 = min(w, x2 + pad_x), min(h, y2 + pad_y)

        face_crop = frame[cy1:cy2, cx1:cx2]
        if face_crop.size == 0:
            return None

        rgb_crop = cv2.cvtColor(face_crop, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_crop)
        
        timestamp_ms = int((time.time() - self.start_time) * 1000)
        result = self.detector.detect_for_video(mp_image, timestamp_ms)

        if not result.face_landmarks:
            return None

        crop_h, crop_w = face_crop.shape[:2]
        face = result.face_landmarks[0]

        left_eye = [(int(face[i].x * crop_w) + cx1, int(face[i].y * crop_h) + cy1) for i in LEFT_EYE]
        right_eye = [(int(face[i].x * crop_w) + cx1, int(face[i].y * crop_h) + cy1) for i in RIGHT_EYE]
        mouth = [(int(face[i].x * crop_w) + cx1, int(face[i].y * crop_h) + cy1) for i in MOUTH]

        image_points = []
        head_points = {}
        for key, index in HEAD_POSE.items():
            px = int(face[index].x * crop_w) + cx1
            py = int(face[index].y * crop_h) + cy1
            head_points[key] = (px, py)
            image_points.append([px, py])

        return {
            "left_eye": left_eye,
            "right_eye": right_eye,
            "mouth": mouth,
            "head_points": head_points,
            "image_points": image_points,
            "landmarks": face
        }

    def close(self):
        self.detector.close()