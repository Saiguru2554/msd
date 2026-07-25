import time

import config
import cv2


class Dashboard:

    def __init__(self):
        self.prev_time = time.time()
        self.fps = 0.0
        self.font = getattr(config, 'FONT', cv2.FONT_HERSHEY_SIMPLEX)
        self.status_font = getattr(config, 'STATUS_FONT', cv2.FONT_HERSHEY_DUPLEX)
        self.status_colors = getattr(config, 'STATUS_COLORS', {
            "SAFE": (0, 255, 0),
            "PHONE USAGE": (0, 165, 255),
            "LOOKING AWAY": (0, 255, 255),
            "YAWNING": (255, 255, 0),
            "DROWSY": (0, 0, 255),
            "DRIVER ABSENT": (255, 0, 255)
        })

    def draw(self, frame, occupant_state, behaviour_state, blink_count):
        # Calculate real-time FPS
        curr_time = time.time()
        time_diff = curr_time - self.prev_time
        if time_diff > 0:
            self.fps = 1.0 / time_diff
        self.prev_time = curr_time

        _h, w = frame.shape[:2]

        # 1. Draw Driver & Passenger Bounding Boxes
        driver = occupant_state.get("driver")
        passengers = occupant_state.get("passengers", [])

        if driver:
            x1, y1, x2, y2 = map(int, driver["bbox"])
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            tid = driver.get("track_id", driver.get("id", "N/A"))
            cv2.putText(frame, f"DRIVER [ID: {tid}]", (x1, max(20, y1 - 10)), self.font, 0.6, (0, 255, 0), 2)

        for p in passengers:
            px1, py1, px2, py2 = map(int, p["bbox"])
            cv2.rectangle(frame, (px1, py1), (px2, py2), (255, 0, 0), 2)
            pid = p.get("track_id", p.get("id", "N/A"))
            cv2.putText(frame, f"Passenger [ID: {pid}]", (px1, max(20, py1 - 10)), self.font, 0.5, (255, 0, 0), 1)

        # 2. Draw Hand and Phone Overlays
        for hand in occupant_state.get("driver_hands", []):
            hx, hy = map(int, hand["center"])
            cv2.circle(frame, (hx, hy), 6, (0, 255, 255), -1)

        for phone in occupant_state.get("driver_phones", []) + occupant_state.get("passenger_phones", []):
            phx1, phy1, phx2, phy2 = map(int, phone["bbox"])
            cv2.rectangle(frame, (phx1, phy1), (phx2, phy2), (0, 165, 255), 2)
            cv2.putText(frame, "Phone", (phx1, max(15, phy1 - 5)), self.font, 0.5, (0, 165, 255), 1)

        # 3. Draw Top Status Banner
        status_color = self.status_colors.get(behaviour_state, (0, 255, 0))
        cv2.rectangle(frame, (0, 0), (w, 55), (30, 30, 30), -1)
        cv2.putText(frame, f"STATUS: {behaviour_state}", (20, 38), self.status_font, 0.75, status_color, 2)
        
        # Display FPS on the top right banner
        cv2.putText(frame, f"FPS: {self.fps:.1f}", (w - 140, 38), self.font, 0.7, (0, 255, 0), 2)

        # 4. Draw Telemetry HUD Panel (EAR, MAR, Head Pose, Blinks, Occupants)
        hud_lines = [
            f"Occupants: {occupant_state.get('occupant_count', 0)}",
            f"Blinks: {blink_count}",
            f"EAR: {occupant_state.get('ear', 0.0):.3f}",
            f"MAR: {occupant_state.get('mar', 0.0):.3f}",
            f"Pitch: {occupant_state.get('pitch', 0.0):.1f}",
            f"Yaw: {occupant_state.get('yaw', 0.0):.1f}",
            f"Roll: {occupant_state.get('roll', 0.0):.1f}"
        ]

        start_y = 85
        for line in hud_lines:
            cv2.putText(frame, line, (20, start_y), self.font, 0.55, (255, 255, 255), 2)
            start_y += 22

        return frame