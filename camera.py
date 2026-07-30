import time

import config as conf
import cv2


class VideoStream:
    """
    Thin wrapper around cv2.VideoCapture, hardened for a long-running
    monitoring loop: applies the configured resolution (previously ignored),
    minimizes frame-buffer lag, and tells the caller whether a dropped frame
    is a transient hiccup or a real disconnect.
    """

    def __init__(self, camera_id=0):
        self.cap = cv2.VideoCapture(camera_id)

        if not self.cap.isOpened():
            raise RuntimeError(f"Unable to access camera source: {camera_id}")

        width = getattr(conf, "CAMERA_WIDTH", 1280)
        height = getattr(conf, "CAMERA_HEIGHT", 720)
        target_fps = getattr(conf, "CAMERA_TARGET_FPS", 30)
        buffer_size = getattr(conf, "CAMERA_BUFFER_SIZE", 1)

        # NOTE: these are *requests*. Not every camera/driver honors them, so
        # we read back what was actually applied rather than assuming success.
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self.cap.set(cv2.CAP_PROP_FPS, target_fps)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, buffer_size)

        self.actual_width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.actual_height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.actual_fps = self.cap.get(cv2.CAP_PROP_FPS)

        if self.actual_width != width or self.actual_height != height:
            print(
                f"[Camera] Warning: requested {width}x{height}, "
                f"device gave {self.actual_width}x{self.actual_height}"
            )

        self.consecutive_failures = 0
        self.max_consecutive_failures = getattr(
            conf, "CAMERA_MAX_CONSECUTIVE_FAILURES", 30
        )

    def get_frame(self):
        """
        Returns a frame, or None only after sustained failure (real
        disconnect). A single dropped read is treated as a transient glitch
        and retried so it never brings down the main loop.
        """
        ret, frame = self.cap.read()

        if not ret or frame is None:
            self.consecutive_failures += 1
            if self.consecutive_failures >= self.max_consecutive_failures:
                print(
                    f"[Camera] {self.consecutive_failures} consecutive failed "
                    f"reads - treating camera as disconnected."
                )
                return None
            # Transient glitch: brief backoff, let the caller just try again
            # next loop iteration rather than tearing down the whole system.
            time.sleep(0.005)
            return "RETRY"

        self.consecutive_failures = 0
        frame = cv2.flip(frame, 1)
        return frame

    def release(self):
        if self.cap.isOpened():
            self.cap.release()
