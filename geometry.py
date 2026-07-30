import math
import cv2
import numpy as np


def calculate_distance(p1, p2):
    """Calculates Euclidean distance between two 2D points."""
    return math.hypot(p1[0] - p2[0], p1[1] - p2[1])


def calculate_ear(eye_points):
    """
    Computes Eye Aspect Ratio (EAR) using the standard 6 landmark points.
    """
    if not eye_points or len(eye_points) < 6:
        return 0.0
    
    p1 = eye_points[0]  # Left corner
    p4 = eye_points[3]  # Right corner
    p2 = eye_points[1]  # Upper eyelid point 1
    p3 = eye_points[2]  # Upper eyelid point 2
    p5 = eye_points[5]  # Lower eyelid point 2
    p6 = eye_points[4]  # Lower eyelid point 1

    vertical_1 = calculate_distance(p2, p6)
    vertical_2 = calculate_distance(p3, p5)
    horizontal = calculate_distance(p1, p4)

    if horizontal == 0:
        return 0.0

    return (vertical_1 + vertical_2) / (2.0 * horizontal)


def calculate_mar(mouth_points):
    """
    Computes Mouth Aspect Ratio (MAR) robustly using 4 key points,
    independent of raw indexing order by sorting spatial coordinates.
    """
    if not mouth_points or len(mouth_points) < 4:
        return 0.0
        
    pts = np.array(mouth_points, dtype=np.float64)
    
    # Sort by X to find left and right mouth corners
    pts_sorted_x = pts[np.argsort(pts[:, 0])]
    left_corner = pts_sorted_x[0]   # Minimum X
    right_corner = pts_sorted_x[-1] # Maximum X
    
    # Sort by Y to find top and bottom lips
    pts_sorted_y = pts[np.argsort(pts[:, 1])]
    top_lip = pts_sorted_y[0]       # Minimum Y (highest point on face)
    bottom_lip = pts_sorted_y[-1]   # Maximum Y (lowest point on face)

    vertical = calculate_distance(top_lip, bottom_lip)
    horizontal = calculate_distance(left_corner, right_corner)

    if horizontal == 0:
        return 0.0

    return vertical / horizontal


def calculate_head_pose(image_points, frame_shape):
    """
    Estimates 3D head pose (Pitch, Yaw, Roll) using a generic 3D facial model
    and the solvePnP algorithm.
    """
    if not image_points or len(image_points) < 6:
        return 0.0, 0.0, 0.0
        
    image_points_np = np.array(image_points, dtype="double")
    
    # Generic 3D facial model coordinates
    model_points = np.array([
        (0.0, 0.0, 0.0),             # Nose tip
        (0.0, -330.0, -65.0),        # Chin
        (-225.0, 170.0, -135.0),     # Left eye corner
        (225.0, 170.0, -135.0),      # Right eye corner
        (-150.0, -150.0, -125.0),    # Left mouth corner
        (150.0, -150.0, -125.0)      # Right mouth corner
    ])
    
    h, w = frame_shape[:2]
    focal_length = w
    center = (w / 2, h / 2)
    
    # Approximate camera matrix based on frame dimensions
    camera_matrix = np.array(
        [[focal_length, 0, center[0]],
         [0, focal_length, center[1]],
         [0, 0, 1]], dtype="double"
    )
    dist_coeffs = np.zeros((4, 1))
    
    success, rotation_vector, _translation_vector = cv2.solvePnP(
        model_points, image_points_np, camera_matrix, dist_coeffs, flags=cv2.SOLVEPNP_ITERATIVE
    )
    
    if not success:
        return 0.0, 0.0, 0.0
        
    rmat, _ = cv2.Rodrigues(rotation_vector)
    angles, _, _, _, _, _ = cv2.RQDecomp3x3(rmat)
    
    # Return Pitch, Yaw, Roll in degrees
    return angles[0], angles[1], angles[2]