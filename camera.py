import cv2


class VideoStream:

    def __init__(self, camera_id=0):

        self.cap = cv2.VideoCapture(camera_id)

        if not self.cap.isOpened():
            raise RuntimeError("Unable to access webcam.")

    def get_frame(self):

        ret, frame = self.cap.read()

        if not ret:
            return None

        frame = cv2.flip(frame, 1)

        return frame

    def release(self):

        if self.cap.isOpened():
            self.cap.release()