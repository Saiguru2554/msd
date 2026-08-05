import time

import config as conf


class BehaviourEngine:
    def __init__(self):
        # Configurable Absolute Thresholds (No baselines used)
        self.ear_thresh = getattr(conf, "EAR_THRESH", 0.22)
        self.mar_thresh = getattr(conf, "MAR_THRESH", 0.50)
        self.yaw_thresh = getattr(conf, "YAW_THRESH", 25.0)
        self.pitch_thresh = getattr(conf, "PITCH_THRESH", 20.0)
        self.min_geometry_quality = getattr(conf, "BEHAVIOUR_MIN_QUALITY", 0.6)
        self.ear_thresh=conf.EAR_THRESH
        self.max_open_ear= 0.0
        # Temporal Windows (Frames)
        self.microsleep_frames = getattr(conf, "MICROSLEEP_FRAMES", 15)
        self.yawn_frames_thresh = getattr(conf, "YAWN_FRAMES", 15)
        self.looking_away_frames_thresh = getattr(conf, "LOOKING_AWAY_FRAMES", 25)
        self.phone_frames_thresh = getattr(conf, "PHONE_FRAMES", 10)
        self.hands_off_frames_thresh = getattr(conf, "HANDS_OFF_FRAMES", 15)
        
        # Time-based configs
        self.long_blink_duration = getattr(conf, "LONG_BLINK_DURATION", 0.4) # seconds
        self.max_cooldown = getattr(conf, "BEHAVIOUR_COOLDOWN_FRAMES", 90)
        
        self.previous_alert = "NORMAL"
        self.reset_fsm()

    def reset_fsm(self):
        """Full reset of states, counters, timers, and events."""
        self.counters = {
            "eye_closed_frames": 0,
            "blink_count": 0,
            "yawn_frames": 0,
            "looking_away_frames": 0,
            "phone_frames": 0,
            "hands_off_frames": 0
        }
        
        self.states = {
            "drowsy": False,
            "yawning": False,
            "looking_away": False,
            "using_phone": False,
            "hands_off_wheel": False,
            "blinking": False,
            "long_blink": False
        }
        
        self.timers = {
            "blink_start": 0.0,
            "last_blink_duration": 0.0,
            "state_start_times": {},
            "state_durations": {}
        }
        
        self.cooldowns = {
            "yawn": 0,
            "drowsy": 0,
            "phone": 0
        }
        
        self.events = []

    def _tick_cooldowns(self):
        for k in self.cooldowns:
            if self.cooldowns[k] > 0:
                self.cooldowns[k] -= 1
                
    def _update_state_duration(self, state_name, is_active, current_time):
        """Tracks how long a state has been continuously active."""
        if is_active:
            if state_name not in self.timers["state_start_times"]:
                self.timers["state_start_times"][state_name] = current_time
                self.events.append(f"{state_name.upper()}_STARTED")
            self.timers["state_durations"][state_name] = current_time - self.timers["state_start_times"][state_name]
        else:
            if state_name in self.timers["state_start_times"]:
                self.events.append(f"{state_name.upper()}_ENDED")
                del self.timers["state_start_times"][state_name]
            self.timers["state_durations"][state_name] = 0.0

    def _detect_blinks(self, ear, current_time):
        self.states["long_blink"] = False
        
        # 1. Blink Detection
        if ear > 0 and ear < self.ear_thresh:
            self.counters["eye_closed_frames"] += 1
            if not self.states["blinking"]:
                self.states["blinking"] = True
                self.timers["blink_start"] = current_time
        else:
            if self.states["blinking"]:
                duration = current_time - self.timers["blink_start"]
                if duration >= 0.05:
                    self.counters["blink_count"] += 1

                
                if duration >= self.long_blink_duration:
                    self.states["long_blink"] = True
                    self.events.append("LONG_BLINK_DETECTED")
                else:
                    self.events.append("BLINK")
                    
                self.states["blinking"] = False
            self.counters["eye_closed_frames"] = 0
            
        # 2. Microsleep / Drowsy FSM
        if self.counters["eye_closed_frames"] >= self.microsleep_frames:
            self.states["drowsy"] = True
        elif self.counters["eye_closed_frames"] <= 2 :
            self.states["drowsy"] = False
            
        self._update_state_duration("drowsy", self.states["drowsy"], current_time)

    def _detect_yawning(self, mar, current_time):
        if mar > self.mar_thresh:
            self.counters["yawn_frames"] += 1
            if self.counters["yawn_frames"] >= self.yawn_frames_thresh:  # noqa: SIM102
                if not self.states["yawning"]:
                    self.states["yawning"] = True
                    if self.cooldowns["yawn"] == 0:
                        self.events.append("YAWN_DETECTED")
                        self.cooldowns["yawn"] = self.max_cooldown
        else:
            self.counters["yawn_frames"] = max(0, self.counters["yawn_frames"] - 2)
            if self.counters["yawn_frames"] == 0:
                self.states["yawning"] = False
                
        self._update_state_duration("yawning", self.states["yawning"], current_time)

    def _detect_distraction(self, yaw, pitch, gaze, current_time):
        is_looking_away = (
            abs(yaw) > self.yaw_thresh or 
            gaze in ("LEFT", "RIGHT", "UP", "DOWN")
        )
        
        if is_looking_away:
            self.counters["looking_away_frames"] += 1
        else:
            self.counters["looking_away_frames"] = max(0, self.counters["looking_away_frames"] - 3)
            
        self.states["looking_away"] = self.counters["looking_away_frames"] >= self.looking_away_frames_thresh
        self._update_state_duration("looking_away", self.states["looking_away"], current_time)

    def _detect_phone(self, driver_phone, current_time):
        if driver_phone:
            self.counters["phone_frames"] += 1
        else:
            self.counters["phone_frames"] = max(0, self.counters["phone_frames"] - 1)
            
        self.states["using_phone"] = self.counters["phone_frames"] >= self.phone_frames_thresh
        self._update_state_duration("using_phone", self.states["using_phone"], current_time)

    def _detect_hands(self, hands_on_wheel, current_time):
        if self.states.get("using_phone", False):
            self.counters["hands_off_frames"] = 0
            self.states["hands_off_wheel"] = False
            self._update_state_duration("hands_off_wheel", False, current_time)
            return
        
        if not hands_on_wheel:
            self.counters["hands_off_frames"] += 1
        else:
            self.counters["hands_off_frames"] = max(0, self.counters["hands_off_frames"] - 2)
            
        self.states["hands_off_wheel"] = self.counters["hands_off_frames"] >= self.hands_off_frames_thresh
        
        # We track duration and append events for analytics, but this doesn't become a master state.
        self._update_state_duration("hands_off_wheel", self.states["hands_off_wheel"], current_time)

    def _resolve_master_state(self):
        """Determines strict priority order and generates human-readable reasoning."""
        alert = "NORMAL"
        primary = "NORMAL"
        reason = "Driver attentive"

        # Hierarchical Prioritization (NO_DRIVER is handled higher up in evaluate)
        if self.states["drowsy"]:
            alert = "DROWSINESS"
            primary = "DROWSY"
            reason = f"Eyes continuously closed for {self.timers['state_durations'].get('drowsy', 0.0):.1f}s"
        elif self.states["using_phone"]:
            alert = "PHONE_USAGE"
            primary = "PHONE"
            reason = f"Phone usage detected for {self.timers['state_durations'].get('using_phone', 0.0):.1f}s"
        elif self.states["looking_away"]:
            alert = "LOOKING_AWAY"
            primary = "DISTRACTED"
            reason = f"Gaze diverted for {self.timers['state_durations'].get('looking_away', 0.0):.1f}s"
        elif self.states["yawning"]:
            alert = "YAWNING"
            primary = "YAWNING"
            reason = f"Yawning for {self.timers['state_durations'].get('yawning', 0.0):.1f}s"
            
        return alert, primary, reason

    def _validate_inputs(self, occupant_state):
        """Checks for valid driver and tracking quality before evaluation. Returns (is_valid, alert, primary, reason)"""
        if not occupant_state.get("driver_visible"):
            self.reset_fsm()
            return False, "NO_DRIVER", "NONE", "Driver not found"
            
        if occupant_state.get("geometry_quality", 0.0) < self.min_geometry_quality:
            return False, self.previous_alert, self.previous_alert, "Low geometry confidence"
            
        if not occupant_state.get("landmarks_valid", True):
            return False, self.previous_alert, self.previous_alert, "Landmark tracking interrupted"
            
        return True, None, None, None

    def evaluate(self, occupant_state):
        self.events.clear() # Clear events from previous frame
        self._tick_cooldowns()
        
        current_time = occupant_state.get("timestamp", time.time())
        
        # 1. Validate Inputs
        is_valid, alert_level, primary_state, reason = self._validate_inputs(occupant_state)
        if not is_valid:
            return self._build_return_payload(alert_level, primary_state, reason, occupant_state)

        # 2. Evaluate FSMs (Consuming clean keys with no spaces)
        self._detect_blinks(occupant_state.get("ear", 0.0), current_time)
        self._detect_yawning(occupant_state.get("mar", 0.0), current_time)
        
        if occupant_state.get("head_pose_valid", False):
            self._detect_distraction(
                occupant_state.get("yaw", 0.0), 
                occupant_state.get("pitch", 0.0), 
                occupant_state.get("gaze", "CENTER"), 
                current_time
            )
            
        self._detect_phone(occupant_state.get("driver_phone", False), current_time)
        self._detect_hands(occupant_state.get("hands_on_wheel", True), current_time)
        
        # 3. Resolve Final State Priority
        alert_level, primary_state, reason = self._resolve_master_state()
        
        # Track transitions
        if alert_level != self.previous_alert:
            self.events.append(f"ALERT_CHANGED_{self.previous_alert}_TO_{alert_level}")
        self.previous_alert = alert_level
        
        return self._build_return_payload(alert_level, primary_state, reason, occupant_state)

    def _build_return_payload(self, alert_level, primary_state, reason, occupant_state):
        """Constructs the dictionary exactly as requested by the upstream dashboard."""
        return {
            "alert_level": alert_level,
            "previous_alert": self.previous_alert,
            "primary_state": primary_state,
            "reason": reason,
            
            "states": self.states.copy(),
            "counters": self.counters.copy(),
            "timers": self.timers.copy(),
            "events": self.events.copy(),
            
            # Forwarded Telemetry (Aggregated for Dashboard and Analytics)
            "metrics": {
                "raw_ear": occupant_state.get("raw_ear", 0.0),
                "ear": occupant_state.get("ear", 0.0),
                "raw_mar": occupant_state.get("raw_mar", 0.0),
                "mar": occupant_state.get("mar", 0.0),
                "yaw": occupant_state.get("yaw", 0.0),
                "pitch": occupant_state.get("pitch", 0.0),
                "roll": occupant_state.get("roll", 0.0),
                "gaze": occupant_state.get("gaze", "CENTER"),
                "geometry_quality": occupant_state.get("geometry_quality", 0.0),
                "driver_confidence": occupant_state.get("driver_confidence", 0.0),
                # Environmental context
                "occupant_count": occupant_state.get("occupant_count", 0),
                "hand_count": occupant_state.get("hand_count", 0),
                "phone_count": occupant_state.get("phone_count", 0),
                "driver_hands_detected": len(occupant_state.get("driver_hands", [])),
                "passenger_hands_detected": len(occupant_state.get("passenger_hands", [])),
                "timestamp": occupant_state.get("timestamp", time.time())
            }
        }