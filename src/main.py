import cv2
import numpy as np
from hand_tracker import HandTracker
from geometry import calculate_distance, calculate_angle
from overlay import overlay_transparent

# Load ring image (must have alpha channel)
ring_img = cv2.imread("../assets/ring.png", cv2.IMREAD_UNCHANGED)

tracker = HandTracker()
cap = cv2.VideoCapture(0)

# --- Smoothing variables ---
prev_cx, prev_cy = 0, 0
alpha = 0.7  # smoothing factor

while True:
    success, frame = cap.read()
    if not success:
        break

    # p1 = MCP (13), p2 = PIP (14)
    p1, p2 = tracker.get_ring_finger_points(frame)

    if p1 and p2:

        # Debug points
        cv2.circle(frame, p1, 6, (0, 255, 0), -1)  # MCP
        cv2.circle(frame, p2, 6, (0, 0, 255), -1)  # PIP

        # -------- Midpoint between MCP and PIP --------
        cx = int((p1[0] + p2[0]) / 2)
        cy = int((p1[1] + p2[1]) / 2)

        # -------- Smooth movement --------
        if prev_cx != 0:
            cx = int(alpha * prev_cx + (1 - alpha) * cx)
            cy = int(alpha * prev_cy + (1 - alpha) * cy)

        prev_cx, prev_cy = cx, cy

        # -------- Finger thickness estimate --------
        dist = calculate_distance(p1, p2)

        size = max(18, min(int(dist * 0.85), 55))
        if size <= 0:
            continue

        # -------- Perpendicular rotation --------
        angle = calculate_angle(p1, p2) + 90

        # -------- Perspective Elliptical Squash --------
        tilt_factor = abs(np.cos(np.radians(angle)))
        ellipse_height = int(size * tilt_factor)

        ring_resized = cv2.resize(
            ring_img,
            (size, max(ellipse_height, 8))
        )

        # -------- Rotate ring --------
        M = cv2.getRotationMatrix2D(
            (size // 2, max(ellipse_height, 8) // 2),
            angle,
            1
        )

        ring_rotated = cv2.warpAffine(
            ring_resized,
            M,
            (size, max(ellipse_height, 8)),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_TRANSPARENT
        )

        # -------- Overlay ring --------
        frame = overlay_transparent(
            frame,
            ring_rotated,
            cx - size // 2,
            cy - max(ellipse_height, 8) // 2
        )

    cv2.imshow("Ring AR Model", frame)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()
