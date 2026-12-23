
import cv2
import numpy as np
import mediapipe as mp
import joblib
from collections import deque, Counter

# Load V1 model
model = joblib.load("asl_landmark_model.pkl")

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

predictions = deque(maxlen=10)

cap = cv2.VideoCapture(0)

with mp_hands.Hands(
    max_num_hands=1,
    min_detection_confidence=0.6,
    min_tracking_confidence=0.6
) as hands:

    while cap.isOpened():

        success, frame = cap.read()

        if not success:
            break

        frame = cv2.flip(frame, 1)

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(rgb)

        label = "Show your hand"
        confidence = 0

        if results.multi_hand_landmarks:

            hand = results.multi_hand_landmarks[0]

            points = np.array([
                [lm.x, lm.y, lm.z]
                for lm in hand.landmark
            ], dtype=np.float32)

            points -= points[0]

            scale = np.max(np.abs(points[:, :2]))

            if scale > 1e-6:
                points /= scale

                features = points.flatten().reshape(1, -1)

                probabilities = model.predict_proba(features)[0]

                best_index = np.argmax(probabilities)

                current_label = model.classes_[best_index]
                confidence = probabilities[best_index] * 100

                predictions.append(current_label)

                label = Counter(predictions).most_common(1)[0][0]

            mp_draw.draw_landmarks(
                frame, hand, mp_hands.HAND_CONNECTIONS
            )

        else:
            predictions.clear()

        cv2.putText(
            frame,
            f"Prediction: {label}",
            (20, 45),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 0),
            2
        )

        cv2.putText(
            frame,
            f"Confidence: {confidence:.1f}%",
            (20, 85),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 255),
            2
        )

        cv2.imshow("ConnectSign AI - ASL Test", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

cap.release()
cv2.destroyAllWindows()
