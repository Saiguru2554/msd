import math

import config


class DriverSelector:
    def __init__(self):
        self.driver_id = None
        self.driver_center = None

    def _distance(self, p1, p2):
        return math.hypot(
            p1[0] - p2[0],
            p1[1] - p2[1]
        )

    def select(
        self,
        faces,
        hands,
        frame_shape
    ):

        if not faces:
            self.driver_id = None
            self.driver_center = None
            return None, []

        height, width = frame_shape[:2]
        max_area = max(
            max(face["area"], 1)
            for face in faces
        )
        best_face = None
        best_score = -1.0

        for face in faces:

            score = 0.0
            center = face["center"]
            area = max(face["area"], 1)
            x1, y1, x2, y2 = face["bbox"]
            face_area_score = area / max_area
            score += face_area_score * 40.0
            relative_distance = (
                1.0 /
                math.sqrt(area)
            )
            distance_score = area / max_area
            score += distance_score * 30.0
            nearby_hands = 0
            hand_threshold = getattr(config, 'HAND_FACE_DISTANCE', 180)
            for hand in hands:

                if self._distance(
                    center,
                    hand["center"]
                ) < hand_threshold:

                    nearby_hands += 1

            hand_score = min(
                nearby_hands,
                2
            ) / 2.0
            score += hand_score * 20.0
            if (

                self.driver_id is not None
                and
                face["track_id"] == self.driver_id

            ):
                score += 10.0
            visibility = 1.0
            margin = 20
            if x1 < margin:
                visibility -= 0.15

            if y1 < margin:
                visibility -= 0.15

            if x2 > width - margin:
                visibility -= 0.15

            if y2 > height - margin:
                visibility -= 0.15

            visibility = max(
                visibility,
                0.4
            )

            score *= visibility

            face["driver_score"] = round(
                score,
                2
            )

            face["relative_distance"] = round(
                relative_distance,
                4
            )

            face["visible"] = visibility

            if score > best_score:

                best_score = score

                best_face = face

        passengers = []

        if best_face is not None:

            self.driver_id = best_face["track_id"]
            self.driver_center = best_face["center"]
            for face in faces:
                if (

                    face["track_id"]

                    !=
                    best_face["track_id"]

                ):

                    passengers.append(face)
        return best_face, passengers