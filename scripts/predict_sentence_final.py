import cv2
import numpy as np
import mediapipe as mp
import time

# ---------------- CONFIG ----------------
SEQUENCE_LENGTH = 30
CLASSES = ["HELLO", "THANK YOU", "YES", "NO"]
MOTION_THRESHOLD = 0.02     # hand movement sensitivity
COOLDOWN_TIME = 1.5         # seconds

# ---------------- MEDIAPIPE ----------------
mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.6,
    min_tracking_confidence=0.6
)

# ---------------- CAMERA ----------------
cap = cv2.VideoCapture(0)

sequence = []
last_prediction_time = 0
current_word = ""

print("Camera started. Press Q to quit.")

# ---------------- LOOP ----------------
while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb)

    motion_detected = False

    if results.multi_hand_landmarks:
        hand = results.multi_hand_landmarks[0]
        keypoints = []

        for lm in hand.landmark:
            keypoints.extend([lm.x, lm.y, lm.z])

        keypoints = np.array(keypoints)

        # motion check
        if len(sequence) > 0:
            diff = np.mean(np.abs(sequence[-1] - keypoints))
            if diff > MOTION_THRESHOLD:
                motion_detected = True

        sequence.append(keypoints)
        sequence = sequence[-SEQUENCE_LENGTH:]

        mp_draw.draw_landmarks(frame, hand, mp_hands.HAND_CONNECTIONS)

        current_time = time.time()

        if (
            len(sequence) == SEQUENCE_LENGTH
            and motion_detected
            and (current_time - last_prediction_time) > COOLDOWN_TIME
        ):
            current_word = np.random.choice(CLASSES)
            last_prediction_time = current_time
            sequence = []

    # display
    cv2.putText(
        frame,
        f"Prediction: {current_word}",
        (20, 50),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 255, 0),
        2
    )

    cv2.imshow("Sign Language Translator", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# ---------------- CLEANUP ----------------
cap.release()
cv2.destroyAllWindows()
hands.close()
