import time

import config as conf


class BehaviourEngine:
    def __init__(self):
        # Configurable Thresholds
        self.ear_drop_thresh = getattr(conf, "EAR_DROP_THRESH", -0.10)
        self.mar_spike_thresh = getattr(conf, "MAR_SPIKE_THRESH", 0.30)
        self.yaw_thresh = getattr(conf, "YAW_THRESH", 25.0)
        self.pitch_thresh = getattr(conf, "PITCH_THRESH", 20.0)
        
        # Temporal Windows (Frames)
        self.microsleep_frames = getattr(conf, "MICROSLEEP_FRAMES", 15)
        self.yawn_frames_thresh = getattr(conf, "YAWN_FRAMES", 20)
        self.distraction_frames = getattr(conf, "DISTRACTION_FRAMES", 60)
        self.phone_frames = getattr(conf, "PHONE_FRAMES", 10)
        self.hands_off_frames = getattr(conf, "HANDS_OFF_FRAMES", 15)
        
        # Time-based configs
        self.long_blink_duration = getattr(conf, "LONG_BLINK_DURATION", 0.4) # seconds
        self.max_cooldown = getattr(conf, "BEHAVIOUR_COOLDOWN_FRAMES", 90)
        
        self.previous_alert = "NORMAL"
        self.reset_fsm()

    def reset_fsm(self):
        """Full reset of states, counters, timers, and events."""
        self.counters = {
            "eye_closed_frames": 0,
            "yawn_frames": 0,
            "head_turned_frames": 0,
            "phone_held_frames": 0,
            "hands_off_frames": 0,
            "blink_count": 0
        }
        
        self.states = {
            "drowsy": False,
            "yawning": False,
            "distracted": False,
            "using_phone": False,
            "hands_off_wheel": False,
            "is_blinking": False,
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

    def _evaluate_drowsiness_and_blinks(self, delta_ear, current_time):
        self.states["long_blink"] = False
        
        # 1. Blink Detection
        if delta_ear < self.ear_drop_thresh:
            self.counters["eye_closed_frames"] += 1
            if not self.states["is_blinking"]:
                self.states["is_blinking"] = True
                self.timers["blink_start"] = current_time
        else:
            if self.states["is_blinking"]:
                # Blink ended, calculate duration
                duration = current_time - self.timers["blink_start"]
                self.timers["last_blink_duration"] = duration
                self.counters["blink_count"] += 1
                
                if duration >= self.long_blink_duration:
                    self.states["long_blink"] = True
                    self.events.append("LONG_BLINK_DETECTED")
                    
                self.states["is_blinking"] = False
                
            # Decay counter smoothly
            self.counters["eye_closed_frames"] = max(0, self.counters["eye_closed_frames"] - 2)
            
        # 2. Microsleep / Drowsy FSM
        was_drowsy = self.states["drowsy"]  # noqa: F841
        
        if self.counters["eye_closed_frames"] >= self.microsleep_frames:
            self.states["drowsy"] = True
        elif self.counters["eye_closed_frames"] == 0:
            self.states["drowsy"] = False
            
        self._update_state_duration("drowsy", self.states["drowsy"], current_time)

    def _evaluate_yawn(self, delta_mar, current_time):
        if delta_mar > self.mar_spike_thresh:
            self.counters["yawn_frames"] += 1
            if self.counters["yawn_frames"] >= self.yawn_frames_thresh:
                self.states["yawning"] = True
                
                # Fire event only if cooldown has passed
                if self.cooldowns["yawn"] == 0:
                    self.events.append("YAWN_DETECTED")
                    self.cooldowns["yawn"] = self.max_cooldown
        else:
            self.counters["yawn_frames"] = max(0, self.counters["yawn_frames"] - 2)
            if self.counters["yawn_frames"] == 0:
                self.states["yawning"] = False
                
        self._update_state_duration("yawning", self.states["yawning"], current_time)

    def _evaluate_distraction(self, delta_yaw, delta_pitch, gaze, current_time):
        is_looking_away = (
            abs(delta_yaw) > self.yaw_thresh or 
            abs(delta_pitch) > self.pitch_thresh or
            gaze != "CENTER"
        )
        
        if is_looking_away:
            self.counters["head_turned_frames"] += 1
        else:
            self.counters["head_turned_frames"] = max(0, self.counters["head_turned_frames"] - 3)
            
        self.states["distracted"] = self.counters["head_turned_frames"] >= self.distraction_frames
        self._update_state_duration("distracted", self.states["distracted"], current_time)

    def _evaluate_phone_and_hands(self, phone_held, hands_on_wheel, current_time):
        # Phone logic with smoothing
        if phone_held:
            self.counters["phone_held_frames"] += 1
        else:
            self.counters["phone_held_frames"] = max(0, self.counters["phone_held_frames"] - 1)
            
        self.states["using_phone"] = self.counters["phone_held_frames"] >= self.phone_frames
        self._update_state_duration("using_phone", self.states["using_phone"], current_time)
        
        # Hands off wheel with smoothing
        if not hands_on_wheel:
            self.counters["hands_off_frames"] += 1
        else:
            self.counters["hands_off_frames"] = max(0, self.counters["hands_off_frames"] - 2)
            
        self.states["hands_off_wheel"] = self.counters["hands_off_frames"] >= self.hands_off_frames
        self._update_state_duration("hands_off_wheel", self.states["hands_off_wheel"], current_time)

    def _resolve_master_state(self):
        """Determines priority, sets standard alerts, and generates human-readable reasoning."""
        alert = "NORMAL"
        primary = "NONE"
        reason = "Driver attentive"

        # Hierarchical Prioritization
        if self.states["using_phone"]:
            alert = "PHONE USAGE"
            primary = "PHONE"
            reason = f"Phone usage detected for {self.timers['state_durations'].get('using_phone', 0.0):.1f}s"
        elif self.states["drowsy"]:
            alert = "DROWSINESS"
            primary = "DROWSY"
            reason = f"Eyes continuously closed for {self.timers['state_durations'].get('drowsy', 0.0):.1f}s"
        elif self.states["distracted"]:
            alert = "LOOKING AWAY"
            primary = "DISTRACTED"
            reason = f"Gaze diverted for {self.timers['state_durations'].get('distracted', 0.0):.1f}s"
        elif self.states["yawning"]:
            alert = "YAWNING"
            primary = "YAWNING"
            reason = "Yawn event in progress"
        elif self.states["hands_off_wheel"]:
            alert = "NOTICE"
            primary = "HANDS_OFF"
            reason = "Hands not detected on steering wheel"
            
        return alert, primary, reason

    def evaluate(self, occupant_state):
        self.events.clear() # Clear events from previous frame
        self._tick_cooldowns()
        
        current_time = occupant_state.get("timestamp", time.time())
        
        # 1. Handle Invalid/Missing States safely
        if not occupant_state.get("driver_visible"):
            self.reset_fsm()
            return self._build_return_payload("NO_DRIVER", "NONE", "Driver not found", occupant_state)
            
        if not occupant_state.get("is_calibrated"):
            status = occupant_state.get("calib_status", "WAITING")
            pct = occupant_state.get("calibration_progress", 0.0) * 100
            reason = f"Calibrating baselines: {pct:.0f}%"
            return self._build_return_payload(status, "CALIBRATING", reason, occupant_state)
            
        if not occupant_state.get("landmarks_valid"):
            # Hold previous state smoothly instead of instantly dropping
            return self._build_return_payload(self.previous_alert, "TRACKING_LOST", "Landmark tracking interrupted", occupant_state)

        # 2. Evaluate FSMs
        self._evaluate_drowsiness_and_blinks(occupant_state.get("delta_ear", 0.0), current_time)
        self._evaluate_yawn(occupant_state.get("delta_mar", 0.0), current_time)
        self._evaluate_distraction(
            occupant_state.get("delta_yaw", 0.0), 
            occupant_state.get("delta_pitch", 0.0), 
            occupant_state.get("gaze", "CENTER"), 
            current_time
        )
        self._evaluate_phone_and_hands(
            occupant_state.get("driver_phone", False), 
            occupant_state.get("hands_on_wheel", True), 
            current_time
        )
        
        # 3. Resolve Final State Priority
        alert_level, primary_state, reason = self._resolve_master_state()
        
        # Track transitions
        if alert_level != self.previous_alert:
            self.events.append(f"ALERT_CHANGED_{self.previous_alert}_TO_{alert_level}")
        self.previous_alert = alert_level
        
        return self._build_return_payload(alert_level, primary_state, reason, occupant_state)

    def _build_return_payload(self, alert_level, primary_state, reason, occupant_state):
        """Constructs the rich, scaled dictionary exactly as requested by upstream dashboard."""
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
                "delta_ear": occupant_state.get("delta_ear", 0.0),
                "raw_mar": occupant_state.get("raw_mar", 0.0),
                "delta_mar": occupant_state.get("delta_mar", 0.0),
                "yaw": occupant_state.get("yaw", 0.0),
                "pitch": occupant_state.get("pitch", 0.0),
                "roll": occupant_state.get("roll", 0.0),
                "gaze": occupant_state.get("gaze", "CENTER"),
                "geometry_quality": occupant_state.get("geometry_quality", 0.0),
                "driver_confidence": occupant_state.get("driver_confidence", 0.0),
                "calibration_progress": occupant_state.get("calibration_progress", 0.0),
                "calib_status": occupant_state.get("calib_status", "WAITING"),
                
                # Environmental context
                "occupant_count": occupant_state.get("occupant_count", 0),
                "hand_count": occupant_state.get("hand_count", 0),
                "phone_count": occupant_state.get("phone_count", 0),
                "driver_hands_detected": len(occupant_state.get("driver_hands", [])),
                "passenger_hands_detected": len(occupant_state.get("passenger_hands", {})),
                "timestamp": occupant_state.get("timestamp", time.time())
            }
        }