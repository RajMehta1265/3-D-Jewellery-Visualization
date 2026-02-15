import cv2
import numpy as np

def overlay_transparent(background, overlay, x, y):
    h, w = overlay.shape[:2]

    if x < 0 or y < 0:
        return background

    if y + h > background.shape[0] or x + w > background.shape[1]:
        return background

    overlay_rgb = overlay[:, :, :3]
    
    # Check if overlay has alpha channel
    if overlay.shape[2] == 4:
        mask = overlay[:, :, 3:] / 255.0
    else:
        # If no alpha channel, create a fully opaque mask
        mask = np.ones((h, w, 1))

    background[y:y+h, x:x+w] = (
        (1 - mask) * background[y:y+h, x:x+w] +
        mask * overlay_rgb
    )

    return background
