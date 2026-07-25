import math


class GazeEstimator:

    def __init__(self):

        self.previous_horizontal = 0.5
        self.previous_vertical = 0.5

    def _distance(self, p1, p2):

        return math.hypot(
            p1[0] - p2[0],
            p1[1] - p2[1]
        )

    def estimate(self, driver):

        left_eye = driver["left_eye"]
        right_eye = driver["right_eye"]

        left_center = (
            sum(p[0] for p in left_eye) / len(left_eye),
            sum(p[1] for p in left_eye) / len(left_eye)
        )

        right_center = (
            sum(p[0] for p in right_eye) / len(right_eye),
            sum(p[1] for p in right_eye) / len(right_eye)
        )

        left_width = self._distance(
            left_eye[0],
            left_eye[3]
        )

        right_width = self._distance(
            right_eye[0],
            right_eye[3]
        )

        horizontal = (
            (left_center[0] / max(left_width, 1))
            +
            (right_center[0] / max(right_width, 1))
        ) / 2

        vertical = (
            left_center[1]
            +
            right_center[1]
        ) / 2

        self.previous_horizontal = (
            0.8 * self.previous_horizontal
            +
            0.2 * horizontal
        )

        self.previous_vertical = (
            0.8 * self.previous_vertical
            +
            0.2 * vertical
        )

        if self.previous_horizontal < 0.40:
            return "LEFT"

        if self.previous_horizontal > 0.60:
            return "RIGHT"

        return "CENTER"