import time

import config as conf
import cv2


class Dashboard:
    def __init__(self):
        self.prev_time = time.time()
        self.fps = 0.0
        self.font = getattr(conf, 'FONT', cv2.FONT_HERSHEY_SIMPLEX)
        self.status_font = getattr(conf, 'STATUS_FONT', cv2.FONT_HERSHEY_DUPLEX)
        
        # Standardized naming to match the new config exactly
        self.status_colors = getattr(conf, 'STATUS_COLORS', {
            "SAFE": (0, 255, 0),
            "PHONE": (0, 165, 255),
            "LOOKING_AWAY": (0, 255, 255),
            "YAWNING": (255, 255, 0),
            "DROWSY": (0, 0, 255),
            "NO_DRIVER": (255, 0, 255)
        })

    def draw(self, frame, occupant_state, behaviour_state, perf_stats):
        # Calculate real-time FPS
        curr_time = time.time()
        time_diff = curr_time - self.prev_time
        if time_diff > 0:
            self.fps = 1.0 / time_diff
        self.prev_time = curr_time

        _h, w = frame.shape[:2]

        # Safely handle None dictionaries if modules return nothing
        if occupant_state is None:
            occupant_state = {}
        if perf_stats is None:
            perf_stats = {}
        if behaviour_state is None:
            behaviour_state = {}

        alert_level = behaviour_state.get("alert_level", "NORMAL")
        states = behaviour_state.get("states", {})
        counters = behaviour_state.get("counters", {})
        events = behaviour_state.get("events", [])

        # 1. Draw Driver & Passenger Bounding Boxes
        driver = occupant_state.get("driver")
        passengers = occupant_state.get("passengers", [])
        driver_phones = occupant_state.get("driver_phones", [])

        passenger_phones = occupant_state.get("passenger_phones", [])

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

        for phone in driver_phones + passenger_phones:
            phx1, phy1, phx2, phy2 = map(int, phone["bbox"])
            cv2.rectangle(frame, (phx1, phy1), (phx2, phy2), (0, 165, 255), 2)
            cv2.putText(frame, "Phone", (phx1, max(15, phy1 - 5)), self.font, 0.5, (0, 165, 255), 1)

        # 3. Draw Top Status Banner
        status_color = self.status_colors.get(alert_level, (0, 255, 0))
        cv2.rectangle(frame, (0, 0), (w, 55), (30, 30, 30), -1)
        cv2.putText(frame, f"STATUS: {alert_level}", (20, 38), self.status_font, 0.75, status_color, 2)
        
        # Display FPS on the top right banner
        cv2.putText(frame, f"FPS: {self.fps:.1f}", (w - 140, 38), self.font, 0.7, (0, 255, 0), 2)

        # 4. Draw Telemetry HUD Panel (EAR, MAR, Head Pose, Blinks, Occupants)
        hud_lines = [
            f"Occupants: {occupant_state.get('occupant_count', 0)}",
            f"Driver ID: {occupant_state.get('driver_id','-')}",
            f"Alert: {alert_level}",
            f"Blinks: {counters.get('blink_count', 0)}",
            f"EAR: {occupant_state.get('raw_ear', 0.0):.3f}",
            f"MAR: {occupant_state.get('raw_mar', 0.0):.3f}",
            f"Pitch: {occupant_state.get('pitch', 0.0):.1f}",
            f"Yaw: {occupant_state.get('yaw', 0.0):.1f}",
            f"Roll: {occupant_state.get('roll', 0.0):.1f}",
            f"Phones in cabin: {occupant_state.get('phone_count', 0)}",
            f"Hands in cabin: {occupant_state.get('hand_count', 0)}",
        ]

        start_y = 85
        for line in hud_lines:
            cv2.putText(frame, line, (20, start_y), self.font, 0.55, (255, 255, 255), 2)
            start_y += 22

        # 5. Performance overlay (top-right) - this data was already being
        # computed upstream (perf_stats) but was previously discarded here,
        # making it impossible to verify the pipeline's real-world speed or
        # spot which stage is the bottleneck.
        fps_reported = perf_stats.get("fps", 0.0)
        total_ms = perf_stats.get("total_ms", 0.0)

        stage_costs = {
            "SCRFD": perf_stats.get("scrfd_ms", 0.0),
            "Track": perf_stats.get("tracker_ms", 0.0),
            "Select": perf_stats.get("selector_ms", 0.0),
            "FaceLM": perf_stats.get("landmark_ms", 0.0),
            "Hand": perf_stats.get("hand_ms", 0.0),
            "Phone": perf_stats.get("phone_ms", 0.0),
            "Occ": perf_stats.get("occupant_ms", 0.0),
            "Logic": perf_stats.get("logic_ms", 0.0),
            "Draw": perf_stats.get("dashboard_ms", 0.0),
        }
        bottleneck_name, bottleneck_ms = max(stage_costs.items(), key=lambda kv: kv[1]) if stage_costs else ("-", 0.0)

        perf_lines = [
            f"FPS: {fps_reported:.1f}  ({total_ms:.1f} ms/frame)",
            f"Bottleneck: {bottleneck_name} ({bottleneck_ms:.1f} ms)",
        ]

        py = 65
        for line in perf_lines:
            (tw, _), _ = cv2.getTextSize(line, self.font, 0.5, 1)
            cv2.putText(frame, line, (w - tw - 15, py), self.font, 0.5, (0, 255, 0), 1)
            py += 20

        return frame