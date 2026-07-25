import config


class BehaviourEngine:

    def __init__(self):
        self.eye_closed_frames = 0
        self.blink_count = 0
        
        # Smoothers (EMA)
        self.smoothed_ear = 0.3
        self.smoothed_mar = 0.15
        self.smoothed_pitch = 0.0
        self.smoothed_yaw = 0.0
        self.smoothed_roll = 0.0
        
        self.ear_alpha = getattr(config, 'EAR_EMA_ALPHA', 0.35)
        self.mar_alpha = getattr(config, 'MAR_EMA_ALPHA', 0.35)
        self.pitch_alpha = getattr(config, 'PITCH_EMA_ALPHA', 0.30)
        self.yaw_alpha = getattr(config, 'YAW_EMA_ALPHA', 0.30)
        self.roll_alpha = getattr(config, 'ROLL_EMA_ALPHA', 0.30)
        
        # Hysteresis & Cooldown
        self.blink_cooldown = 0
        self.missed_landmark_frames = 0
        
        # State frame trackers
        self.yawn_frames = 0
        self.drowsy_frames = 0
        self.phone_frames = 0
        self.look_away_frames = 0

    def evaluate(self, occupant_state):
        driver = occupant_state.get("driver")
        
        # Priority: Driver Absent Check
        if driver is None:
            self.eye_closed_frames = 0
            self.drowsy_frames = 0
            self.yawn_frames = 0
            self.phone_frames = 0
            self.look_away_frames = 0
            occupant_state["active_behaviors"] = ["DRIVER ABSENT"]
            occupant_state["blink_count"] = self.blink_count
            return "DRIVER ABSENT"

        raw_ear = occupant_state.get("ear", 0.0)
        raw_mar = occupant_state.get("mar", 0.0)
        raw_pitch = occupant_state.get("pitch", 0.0)
        raw_yaw = occupant_state.get("yaw", 0.0)
        raw_roll = occupant_state.get("roll", 0.0)
        
        # State persistence across missed landmark frames
        if raw_ear == 0.0:
            self.missed_landmark_frames += 1
            if self.missed_landmark_frames > getattr(config, 'MAX_MISSED_FRAMES', 3):
                self.eye_closed_frames = 0
            return "SAFE"

        self.missed_landmark_frames = 0

        # Apply EMA Smoothing to all continuous metrics using config factors
        self.smoothed_ear = (self.ear_alpha * raw_ear) + ((1.0 - self.ear_alpha) * self.smoothed_ear)
        self.smoothed_mar = (self.mar_alpha * raw_mar) + ((1.0 - self.mar_alpha) * self.smoothed_mar)
        self.smoothed_pitch = (self.pitch_alpha * raw_pitch) + ((1.0 - self.pitch_alpha) * self.smoothed_pitch)
        self.smoothed_yaw = (self.yaw_alpha * raw_yaw) + ((1.0 - self.yaw_alpha) * self.smoothed_yaw)
        self.smoothed_roll = (self.roll_alpha * raw_roll) + ((1.0 - self.roll_alpha) * self.smoothed_roll)

        # Inject smoothed metrics back into state dictionary
        occupant_state["ear"] = self.smoothed_ear
        occupant_state["mar"] = self.smoothed_mar
        occupant_state["pitch"] = self.smoothed_pitch
        occupant_state["yaw"] = self.smoothed_yaw
        occupant_state["roll"] = self.smoothed_roll

        # Blink Logic with Cooldown and Minimum Frame thresholds
        if self.blink_cooldown > 0:
            self.blink_cooldown -= 1

        ear_thresh = getattr(config, 'EAR_THRESHOLD', 0.23)
        drowsy_limit = getattr(config, 'DROWSY_FRAME_LIMIT', 10)
        min_blink = getattr(config, 'MIN_BLINK_FRAMES', 2)

        if self.smoothed_ear < ear_thresh:
            self.eye_closed_frames += 1
        else:
            if min_blink <= self.eye_closed_frames < drowsy_limit:  # noqa: SIM102
                if self.blink_cooldown == 0:
                    self.blink_count += 1
                    self.blink_cooldown = getattr(config, 'BLINK_COOLDOWN_FRAMES', 8)
            self.eye_closed_frames = 0

        # Drowsiness check
        if self.eye_closed_frames >= drowsy_limit:
            self.drowsy_frames += 1
        else:
            self.drowsy_frames = max(0, self.drowsy_frames - 1)

        # Yawning check
        mar_thresh = getattr(config, 'MAR_THRESHOLD', 0.60)
        yawn_limit = getattr(config, 'YAWN_FRAME_LIMIT', 6)
        if self.smoothed_mar > mar_thresh:
            self.yawn_frames += 1
        else:
            self.yawn_frames = max(0, self.yawn_frames - 1)

        # Phone distraction check with Hysteresis
        phone_detected_flag = occupant_state.get("driver_phone", False)
        phone_limit = getattr(config, 'PHONE_FRAME_LIMIT', 5)
        if phone_detected_flag:
            self.phone_frames = min(20, self.phone_frames + 1)
        else:
            self.phone_frames = max(0, self.phone_frames - 1)

        # Looking Away check
        yaw_thresh = getattr(config, 'HEAD_YAW_THRESHOLD', 20)
        look_away_limit = getattr(config, 'LOOK_AWAY_FRAME_LIMIT', 5)
        if abs(self.smoothed_yaw) > yaw_thresh:
            self.look_away_frames += 1
        else:
            self.look_away_frames = max(0, self.look_away_frames - 1)

        # Strict Priority Hierarchy Evaluation
        is_drowsy = self.drowsy_frames >= drowsy_limit
        is_phone = self.phone_frames >= phone_limit
        is_yawning = self.yawn_frames >= yawn_limit
        is_looking_away = self.look_away_frames >= look_away_limit

        behaviors = []
        if is_drowsy:
            behaviors.append("DROWSY")
        if is_phone:
            behaviors.append("PHONE USAGE")
        if is_yawning:
            behaviors.append("YAWNING")
        if is_looking_away:
            behaviors.append("LOOKING AWAY")

        occupant_state["active_behaviors"] = behaviors if behaviors else ["SAFE"]
        occupant_state["blink_count"] = self.blink_count

        # Return top priority string for dashboard/status evaluation
        if is_drowsy:
            return "DROWSY"
        elif is_phone:
            return "PHONE USAGE"
        elif is_yawning:
            return "YAWNING"
        elif is_looking_away:
            return "LOOKING AWAY"
        else:
            return "SAFE"