import cv2
import numpy as np
import mediapipe as mp
from tensorflow.keras.models import load_model

# Load model and classes
model = load_model("../models/sign_lstm.h5", compile=False)
classes = np.load("../models/classes.npy")

# Initialize Mediapipe Hands
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)
mp_drawing = mp.solutions.drawing_utils  # optional for visualization

cap = cv2.VideoCapture(0)

sequence = []
sentence = []

while True:
    ret, frame = cap.read()
    if not ret:
        break

    image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(image)

    keypoints = np.zeros(63)

    if results.multi_hand_landmarks:
        hand_landmarks = results.multi_hand_landmarks[0]
        for i, lm in enumerate(hand_landmarks.landmark):
            keypoints[i*3] = lm.x
            keypoints[i*3+1] = lm.y
            keypoints[i*3+2] = lm.z

    sequence.append(keypoints)

    if len(sequence) == 30:
        input_data = np.expand_dims(sequence, axis=0)
        pred = model.predict(input_data)[0]

        word = classes[np.argmax(pred)]

        if len(sentence) == 0 or sentence[-1] != word:
            sentence.append(word)

        sequence = []

    cv2.putText(frame, " ".join(sentence), (10, 50),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)

    cv2.imshow("Sign Language Translator", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
