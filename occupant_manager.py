import numpy as np
from geometry import calculate_ear, calculate_mar, calculate_head_pose


class OccupantManager:

    def __init__(self):
        # We no longer initialize DriverSelector here. main.py handles it.
        pass

    def associate_hands(self, driver, hands):
        driver_hands = []
        passenger_hands = {}
        hand_owner = {}
        
        if not driver:
            return driver_hands, passenger_hands, hand_owner
            
        dx1, dy1, dx2, dy2 = driver["bbox"]
        d_center = np.array([(dx1 + dx2) / 2, (dy1 + dy2) / 2])
        
        for hand in hands:
            hx, hy = hand["center"]
            h_pt = np.array([hx, hy])
            dist = np.linalg.norm(h_pt - d_center)
            
            # Distance threshold for hand belonging to driver
            if dist < 180:
                driver_hands.append(hand)
                hand_owner[id(hand)] = "driver"
            else:
                passenger_hands[id(hand)] = hand
                hand_owner[id(hand)] = "passenger"
                
        return driver_hands, passenger_hands, hand_owner

    def associate_phones(self, phones, hands, hand_owner, driver):
        driver_phone = False
        driver_phones = []
        passenger_phones = []
        
        if not driver:
            return driver_phone, driver_phones, passenger_phones
            
        dx1, dy1, dx2, dy2 = driver["bbox"]
        d_center = np.array([(dx1 + dx2) / 2, (dy1 + dy2) / 2])
        
        for phone in phones:
            px1, py1, px2, py2 = phone["bbox"]
            p_center = np.array([(px1 + px2) / 2, (py1 + py2) / 2])
            
            dist_to_face = np.linalg.norm(p_center - d_center)
            
            near_driver_hand = False
            for hand in hands:
                if hand_owner.get(id(hand)) == "driver":
                    hx, hy = hand["center"]
                    if np.linalg.norm(p_center - np.array([hx, hy])) < 130:
                        near_driver_hand = True
                        break
                        
            if dist_to_face < 130 or near_driver_hand:
                driver_phone = True
                driver_phones.append(phone)
            else:
                passenger_phones.append(phone)
                
        return driver_phone, driver_phones, passenger_phones

    def process(self, faces, hands, phones, frame_shape):
        """
        Consumes pre-processed faces, hands, and phones. 
        Calculates driver telemetry without running duplicate ML inferences.
        """
        driver = None
        passengers = []

        # Identify driver based on which face main.py enriched with landmarks
        for face in faces:
            # If main.py ran the landmarker on this face, it will have 'image_points' or 'left_eye'
            if "image_points" in face or "left_eye" in face:
                driver = face
            else:
                passengers.append(face)

        # Build the baseline state dict
        result = {
            "occupant_count": len(faces),
            "hand_count": len(hands),
            "phone_count": len(phones),
            "driver": driver,
            "passengers": passengers,
            "driver_hands": [],
            "passenger_hands": {},
            "driver_phone": False,
            "driver_phones": [],
            "passenger_phones": [],
            "ear": 0.0,
            "mar": 0.0,
            "pitch": 0.0,
            "yaw": 0.0,
            "roll": 0.0,
        }

        if driver is None:
            return result

        # 1. Associate Hands and Phones
        driver_hands, passenger_hands, hand_owner = self.associate_hands(driver, hands)
        driver_phone, driver_phones, passenger_phones = self.associate_phones(phones, hands, hand_owner, driver)

        result.update({
            "driver_hands": driver_hands,
            "passenger_hands": passenger_hands,
            "driver_phone": driver_phone,
            "driver_phones": driver_phones,
            "passenger_phones": passenger_phones
        })

        # 2. Compute Geometrics (EAR, MAR, Pose) from pre-existing landmarks
        left_eye = driver.get("left_eye")
        right_eye = driver.get("right_eye")
        mouth = driver.get("mouth")
        image_points = driver.get("image_points")

        if left_eye is not None and right_eye is not None:
            result["ear"] = (calculate_ear(left_eye) + calculate_ear(right_eye)) / 2.0

        if mouth is not None:
            result["mar"] = calculate_mar(mouth)

        if image_points is not None:
            try:
                pitch, yaw, roll = calculate_head_pose(image_points, frame_shape)
                result["pitch"] = pitch
                result["yaw"] = yaw
                result["roll"] = roll
            except (ValueError, TypeError, ZeroDivisionError):
                pass # Defaults to 0.0

        return result