import cv2
import os
import numpy as np
import mediapipe as mp

from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# Path to the model
MODEL_PATH = "hand_landmarker.task"

# Create HandLandmarker
BaseOptions = mp.tasks.BaseOptions
HandLandmarker = vision.HandLandmarker
HandLandmarkerOptions = vision.HandLandmarkerOptions
VisionRunningMode = vision.RunningMode

options = HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=MODEL_PATH),
    running_mode=VisionRunningMode.VIDEO,
    num_hands=1,
)

landmarker = HandLandmarker.create_from_options(options)

# Paths
# New (Windows absolute paths)
DATASET_PATH = r"C:\Users\nagah\OneDrive\Desktop\Project\datasets"
SAVE_PATH = r"C:\Users\nagah\OneDrive\Desktop\Project\processed_data"
MODEL_PATH = r"C:\Users\nagah\OneDrive\Desktop\Project\hand_landmarker.task"
SEQUENCE_LENGTH = 30
os.makedirs(SAVE_PATH, exist_ok=True)

def extract_keypoints_from_result(result):
    # result.hand_landmarks is a list of lists (each hand)
    if result.hand_landmarks:
        pts = []
        for lm in result.hand_landmarks[0]:
            pts.extend([lm.x, lm.y, lm.z])
        return np.array(pts, dtype=np.float32)
    else:
        return np.zeros(63, dtype=np.float32)

# Loop through dataset
actions = [d for d in os.listdir(DATASET_PATH) if os.path.isdir(os.path.join(DATASET_PATH, d))]

for action in actions:
    action_path = os.path.join(DATASET_PATH, action)
    save_action_path = os.path.join(SAVE_PATH, action)
    os.makedirs(save_action_path, exist_ok=True)

    for video_file in os.listdir(action_path):
        video_path = os.path.join(action_path, video_file)
        cap = cv2.VideoCapture(video_path)
        frames = []

        frame_idx = 0
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            # Convert frame to mp.Image
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            result = landmarker.detect_for_video(mp_image, frame_idx)
            frame_idx += int(cap.get(cv2.CAP_PROP_FPS))  # approximate time

            keypoints = extract_keypoints_from_result(result)
            frames.append(keypoints)

            if len(frames) >= SEQUENCE_LENGTH:
                break

        cap.release()

        # Pad or truncate to SEQUENCE_LENGTH
        if len(frames) < SEQUENCE_LENGTH:
            frames += [np.zeros(63, dtype=np.float32)] * (SEQUENCE_LENGTH - len(frames))
        else:
            frames = frames[:SEQUENCE_LENGTH]

        np.save(os.path.join(save_action_path, os.path.splitext(video_file)[0] + ".npy"), np.array(frames))

landmarker.close()

print("✅ Preprocessing complete!")
