import cv2
import mediapipe as mp

class HandTracker:
    def __init__(self):
        BaseOptions = mp.tasks.BaseOptions
        HandLandmarker = mp.tasks.vision.HandLandmarker
        HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
        VisionRunningMode = mp.tasks.vision.RunningMode

        options = HandLandmarkerOptions(
            base_options=BaseOptions(
                model_asset_path="../assets/hand_landmarker.task"
            ),
            running_mode=VisionRunningMode.VIDEO,
            num_hands=1
        )

        self.landmarker = HandLandmarker.create_from_options(options)
        self.timestamp = 0

    def get_ring_finger_points(self, frame):
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb_frame
        )

        result = self.landmarker.detect_for_video(mp_image, self.timestamp)
        self.timestamp += 1

        if result.hand_landmarks:
            hand = result.hand_landmarks[0]
            h, w, _ = frame.shape

            lm13 = hand[13]
            lm14 = hand[14]

            p1 = (int(lm13.x * w), int(lm13.y * h))
            p2 = (int(lm14.x * w), int(lm14.y * h))

            return p1, p2

        return None, None
