import csv
import os
import time
import traceback

import config as conf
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
    # --- 1. Explicit Initialization ---
    camera = VideoStream(conf.CAMERA_SOURCE)
    
    # Passing explicit paths from config guarantees no hardcoded path failures
    face_detector = SCRFD(model_file=conf.SCRFD_MODEL)
    tracker = FaceTracker()
    driver_selector = DriverSelector()
    face_landmarker = FaceLandmarker(model_path=conf.FACE_MODEL)
    hand_tracker = HandTracker(model_path=conf.HAND_MODEL, max_hands=getattr(conf, "MAX_HANDS", 8))
    phone_detector = PhoneDetector(model_path=conf.YOLO_MODEL)
    
    occupant_manager = OccupantManager()
    behaviour_engine = BehaviourEngine()
    dashboard = Dashboard()

    # --- Frame-skip state for the expensive YOLO phone stage ---
    # Phone-in-hand state doesn't change as fast as eyes/head pose, so we
    # reuse the last result between detections. This is the single biggest
    # speed lever in the pipeline since YOLO/torch is the heaviest stage.
    phone_detect_every_n = max(1, getattr(conf, "PHONE_DETECT_EVERY_N_FRAMES", 1))
    last_phones = []

    hand_detect_every_n = max(1, getattr(conf, "HAND_DETECT_EVERY_N_FRAMES", 1))
    last_hands = []

    # --- 2. Profiling & State Variables ---
    frame_count = 0
    fps_start_time = time.perf_counter()
    current_fps = 0.0
    
    # UI Toggles
    show_debug = True

    # --- 3. CSV Logger Setup ---
    os.makedirs("logs", exist_ok=True)
    log_file = open(f"logs/telemetry_{int(time.time())}.csv", mode="w", newline="")
    csv_writer = csv.writer(log_file)
    csv_writer.writerow([
        "Frame", "FPS", "Driver_ID", "State", "EAR", "MAR", "Yaw", 
        "Blinks", "Total_MS"
    ])

    print("Pipeline initialized. Press 'q' to quit, '1' to toggle debug view.")

    while True:
        frame_start_t = time.perf_counter()
        
        frame = camera.get_frame()
        if frame is None:
            # Sustained failure - camera is genuinely gone. Stop cleanly.
            print("[Main] Camera disconnected. Shutting down.")
            break
        if isinstance(frame, str) and frame == "RETRY":
            # Transient single-frame glitch - skip this iteration only,
            # never crash or exit the monitoring loop over one bad read.
            continue

        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        height, width = frame.shape[:2]

        # Initialize timings for this frame
        scrfd_ms = tracker_ms = selector_ms = landmark_ms = 0.0
        hand_ms = phone_ms = occupant_ms = logic_ms = dashboard_ms = 0.0

        # --- Stage 1: Face Detection ---
        try:
            t0 = time.perf_counter()
            detected_faces = face_detector.detect(frame, thresh=conf.FACE_CONFIDENCE)
            scrfd_ms = (time.perf_counter() - t0) * 1000
        except Exception as e:
            print(f"[ERROR] SCRFD failed: {e}")
            detected_faces = []

        # --- Stage 2: Tracking ---
        try:
            t0 = time.perf_counter()
            tracked_faces = tracker.update(detected_faces)
            tracker_ms = (time.perf_counter() - t0) * 1000
        except Exception as e:
            print(f"[ERROR] Tracker failed: {e}")
            tracked_faces = {}

        # --- Stage 3: Driver Selection ---
        try:
            t0 = time.perf_counter()
            driver_face, passengers = driver_selector.select_driver(tracked_faces, frame.shape[1],frame.shape[0])
            driver_id = driver_face.get("track_id") if driver_face else None
            selector_ms = (time.perf_counter() - t0) * 1000
        except Exception as e:
            print(f"[ERROR] Driver Selection failed: {e}")
            driver_face = None
            driver_id = None

        # --- Stage 4: Peripherals (Landmarks, Hands, Phones) ---
        try:
            if driver_face:
                t0 = time.perf_counter()
                landmark_data = face_landmarker.process(frame, driver_face["bbox"])
                landmark_ms = (time.perf_counter() - t0) * 1000
                
                if landmark_data:
                    driver_face.update(landmark_data)
                    driver_face["landmarks_valid"] = True
                else:
                    driver_face["landmarks_valid"] = False
        except Exception as e:
            traceback.print_exc()
            print(f"[ERROR] Landmarker failed: {e}")
            if driver_face:
                driver_face["landmarks_valid"] = False

        if frame_count % hand_detect_every_n == 0:
            try:
                t0 = time.perf_counter()
                last_hands = hand_tracker.process(rgb_frame, width, height)
                hand_ms = (time.perf_counter() - t0) * 1000
            except Exception as e:
                print(f"[ERROR] Hand Tracker failed: {e}")
                last_hands = []
        hands = last_hands

        if frame_count % phone_detect_every_n == 0:
            try:
                t0 = time.perf_counter()
                last_phones = phone_detector.process(frame)
                phone_ms = (time.perf_counter() - t0) * 1000
            except Exception as e:
                print(f"[ERROR] Phone Detector failed: {e}")
                last_phones = []
        phones = last_phones

        # --- Stage 5: Occupant Data Fusion ---
        try:
            t0 = time.perf_counter()
            occupant_state = occupant_manager.process(
                faces=tracked_faces,
                driver_face=driver_face, 
                hands=hands, 
                phones=phones,
                frame_shape=frame.shape,
                timestamp=time.time()
            )
            # Ensure landmarks_valid bubbles up to the state
            occupant_ms = (time.perf_counter() - t0) * 1000
        except Exception as e:
            print(f"[ERROR] Occupant Manager failed: {e}")
            occupant_state = {}

        # --- Stage 6: Behaviour Engine ---
        try:
            t0 = time.perf_counter()
            behaviour_state = behaviour_engine.evaluate(occupant_state)
            logic_ms = (time.perf_counter() - t0) * 1000
        except Exception as e:
            print(f"[ERROR] Behaviour Engine failed: {e}")
            behaviour_state = {
                "alert_level": "NORMAL",
                "primary_state": "NONE",
                "reason": "Behaviour engine error",
                "states": {},
                "counters": {"blink_count": 0},
                "events": [],
                "metrics": {}
            }

        # --- Stage 7: Telemetry & Logging ---
        total_ms = (time.perf_counter() - frame_start_t) * 1000
        frame_count += 1
        
        if frame_count % 10 == 0:
            elapsed = time.perf_counter() - fps_start_time
            current_fps = 10.0 / elapsed if elapsed > 0 else 0.0
            fps_start_time = time.perf_counter()

        blink_count = behaviour_state.get("counters", {}).get("blink_count", 0)

        perf_stats = {
            "fps": current_fps,
            "total_ms": total_ms,
            "scrfd_ms": scrfd_ms,
            "tracker_ms": tracker_ms,
            "selector_ms": selector_ms,
            "landmark_ms": landmark_ms,
            "hand_ms": hand_ms,
            "phone_ms": phone_ms,
            "occupant_ms": occupant_ms,
            "logic_ms": logic_ms,
            "dashboard_ms": dashboard_ms,
            "blink_count": blink_count,
            "show_debug": show_debug
        }

        # Write offline telemetry
        csv_writer.writerow([
            frame_count, 
            round(current_fps, 1),
            driver_id, 
            behaviour_state.get("alert_level", "UNKNOWN"),
            round(occupant_state.get("raw_ear", 0.0), 3),
            round(occupant_state.get("raw_mar", 0.0), 3),
            round(occupant_state.get("yaw", 0.0), 1),
            blink_count,
            round(total_ms, 1)
        ])

        # --- Stage 8: Dashboard Render ---
        try:
            t0 = time.perf_counter()
            output_frame = dashboard.draw(
                frame, 
                occupant_state, 
                behaviour_state,  # Passing the FULL state, not just the string
                perf_stats
            )
            dashboard_ms = (time.perf_counter() - t0) * 1000
            perf_stats["dashboard_ms"] = dashboard_ms # Update post-render
        except Exception as e:
            traceback.print_exc()
            #print(f"[ERROR] Dashboard failed: {e}")
            output_frame = frame

        cv2.imshow(conf.WINDOW_NAME, output_frame)

        # --- Keyboard Inputs ---
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('1'):
            show_debug = not show_debug

    # --- Cleanup ---
    camera.release()
    log_file.close()
    cv2.destroyAllWindows()
    
    # Safely close AI models
    if hasattr(face_landmarker, 'close'): face_landmarker.close()
    if hasattr(hand_tracker, 'close'): hand_tracker.close()
    if hasattr(phone_detector, 'close'): phone_detector.close()

if __name__ == "__main__":
    main()