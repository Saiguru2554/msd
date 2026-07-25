import cv2
from scrfd_detector import SCRFD

detector = SCRFD("models/face/scrfd_2.5g_bnkps.onnx")
detector.prepare()

cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()

    if not ret:
        break

    faces = detector.detect(frame)

    print("Faces:", len(faces))

    for face in faces:

        x1, y1, x2, y2 = face["bbox"]

        cv2.rectangle(
            frame,
            (x1, y1),
            (x2, y2),
            (0, 255, 0),
            2
        )

        cv2.circle(
            frame,
            face["center"],
            4,
            (0, 0, 255),
            -1
        )

        if face["keypoints"] is not None:

            for point in face["keypoints"]:

                cv2.circle(
                    frame,
                    (int(point[0]), int(point[1])),
                    2,
                    (255, 0, 0),
                    -1
                )

        cv2.putText(
            frame,
            f'{face["confidence"]:.2f}',
            (x1, y1 - 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0),
            2
        )

        cv2.putText(
            frame,
            f'{face["distance"]:.1f} cm',
            (x1, y1 - 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 255),
            2
        )

    cv2.imshow("SCRFD Test", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()