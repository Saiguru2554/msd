import config
import cv2
from behaviour import BehaviourEngine
from camera import VideoStream
from dashboard import Dashboard
from driver_selector import DriverSelector
from face_landmarker import FaceLandmarker
from hand_landmarker import HandTracker
from occupant_manager import OccupantManager
from phone_detector import PhoneDetector
from scrfd_detector import SCRFD
from tracker import FaceTracker


def main():
    # 1. Initialize components using correct config path mappings
    camera = VideoStream(config.CAMERA_SOURCE)
    
    face_detector = SCRFD(model_file=config.SCRFD_MODEL)
    tracker = FaceTracker()
    driver_selector = DriverSelector()
    face_landmarker = FaceLandmarker(model_path=str(config.FACE_MODEL))
    hand_tracker = HandTracker()
    phone_detector = PhoneDetector()
    occupant_manager = OccupantManager()
    behaviour_engine = BehaviourEngine()
    dashboard = Dashboard()

    while True:
        frame = camera.get_frame()
        if frame is None:
            break

        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        height, width = frame.shape[:2]

        detected_faces = face_detector.detect(frame, thresh=config.FACE_CONFIDENCE)

        tracked_faces = tracker.update(detected_faces)

        hands = hand_tracker.process(rgb_frame, width, height)
        phones = phone_detector.process(frame)

        driver_face, _passenger_list = driver_selector.select(tracked_faces, hands, frame.shape)
        driver_id = driver_face.get("track_id") if driver_face is not None else (driver_face.get("id") if driver_face else None)

        for face in tracked_faces:
            current_id = face.get("track_id", face.get("id"))
            if driver_id is not None and current_id == driver_id:
                landmark_data = face_landmarker.process(frame, face["bbox"])
                if landmark_data:
                    face.update(landmark_data)
                break

        occupant_state = occupant_manager.process(
            faces=tracked_faces, 
            hands=hands, 
            phones=phones,
            frame_shape=frame.shape
        )
        
        behaviour_state = behaviour_engine.evaluate(occupant_state)
    
        output_frame = dashboard.draw(
            frame, 
            occupant_state, 
            behaviour_state, 
            behaviour_engine.blink_count
        )
        
        cv2.imshow(config.WINDOW_NAME, output_frame)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    camera.release()
    cv2.destroyAllWindows()
    face_landmarker.close()

if __name__ == "__main__":
    main()