
import cv2
import mediapipe as mp
import numpy as np
import os

# =====================================
# SETTINGS
# =====================================

SEQUENCE_LENGTH = 30
DATA_PATH = "jz_sequences.npz"

# =====================================
# MEDIAPIPE SETUP
# =====================================

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    model_complexity=0,
    min_detection_confidence=0.6,
    min_tracking_confidence=0.6
)

# =====================================
# LOAD EXISTING DATA
# =====================================

sequences = []
labels = []

if os.path.exists(DATA_PATH):
    saved = np.load(DATA_PATH, allow_pickle=True)

    sequences = list(saved["X"])
    labels = list(saved["y"])

    print("\nExisting data loaded!")
    print("J samples:", labels.count("J"))
    print("Z samples:", labels.count("Z"))
    print("OTHER samples:", labels.count("OTHER"))

else:
    print("No previous dataset found. Starting fresh.")

# =====================================
# LANDMARK EXTRACTION
# =====================================

def extract_landmarks(hand_landmarks):

    points = np.array(
        [
            [lm.x, lm.y, lm.z]
            for lm in hand_landmarks.landmark
        ],
        dtype=np.float32
    )

    points = points - points[0]

    scale = np.max(np.abs(points[:, :2]))

    if scale < 1e-6:
        return None

    points = points / scale

    return points.flatten()


# =====================================
# CAMERA
# =====================================

cap = cv2.VideoCapture(0)

cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

selected_label = None
recording = False
current_sequence = []

message = "Press J, Z or O to select a category"

print("\n================================")
print("CONNECTSIGN AI - J/Z COLLECTOR")
print("================================")
print("J = Select J")
print("Z = Select Z")
print("O = Select OTHER")
print("SPACE = Record sequence")
print("Q = Save and quit")

# =====================================
# MAIN LOOP
# =====================================

try:

    while cap.isOpened():

        success, frame = cap.read()

        if not success:
            print("Camera frame could not be read.")
            break

        frame = cv2.flip(frame, 1)

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        results = hands.process(rgb)

        landmarks = None

        if results.multi_hand_landmarks:

            hand = results.multi_hand_landmarks[0]

            landmarks = extract_landmarks(hand)

            mp_draw.draw_landmarks(
                frame,
                hand,
                mp_hands.HAND_CONNECTIONS
            )

        # =================================
        # RECORDING
        # =================================

        if recording:

            if landmarks is not None:

                current_sequence.append(landmarks)

                message = (
                    f"Recording {selected_label}: "
                    f"{len(current_sequence)}/{SEQUENCE_LENGTH}"
                )

            else:

                recording = False
                current_sequence = []

                message = "Hand lost! Sequence discarded."

            if len(current_sequence) == SEQUENCE_LENGTH:

                sequences.append(
                    np.array(current_sequence, dtype=np.float32)
                )

                labels.append(selected_label)

                recording = False
                current_sequence = []

                count = labels.count(selected_label)

                message = (
                    f"Saved {selected_label}! Total: {count}"
                )

                print(message)

        # =================================
        # DISPLAY
        # =================================

        cv2.rectangle(
            frame,
            (0, 0),
            (640, 135),
            (35, 30, 55),
            -1
        )

        cv2.putText(
            frame,
            "ConnectSign AI - J/Z Collector",
            (15, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2
        )

        cv2.putText(
            frame,
            message,
            (15, 65),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (220, 190, 255),
            2
        )

        j_count = labels.count("J")
        z_count = labels.count("Z")
        other_count = labels.count("OTHER")

        cv2.putText(
            frame,
            f"J: {j_count}  Z: {z_count}  OTHER: {other_count}",
            (15, 100),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            2
        )

        cv2.imshow("J and Z Data Collection", frame)

        # =================================
        # KEYBOARD CONTROLS
        # =================================

        key = cv2.waitKey(1) & 0xFF

        if key == ord("j"):

            selected_label = "J"
            message = "J selected - Show the J movement"

        elif key == ord("z"):

            selected_label = "Z"
            message = "Z selected - Show the Z movement"

        elif key == ord("o"):

            selected_label = "OTHER"
            message = "OTHER selected - Show another hand sign"

        elif key == ord(" ") and not recording:

            if selected_label is None:

                message = "Select J, Z or OTHER first!"

            elif landmarks is None:

                message = "Show your hand to the camera!"

            else:

                recording = True
                current_sequence = []

                message = "Recording started!"

        elif key == ord("q"):

            break

finally:

    cap.release()
    cv2.destroyAllWindows()
    hands.close()

    # =================================
    # SAVE DATA
    # =================================

    if sequences:

        np.savez_compressed(
            DATA_PATH,
            X=np.array(sequences, dtype=np.float32),
            y=np.array(labels)
        )

        print("\n================================")
        print("DATA SAVED SUCCESSFULLY!")
        print("================================")

        print("Total sequences:", len(sequences))
        print("J samples:", labels.count("J"))
        print("Z samples:", labels.count("Z"))
        print("OTHER samples:", labels.count("OTHER"))

    else:

        print("No sequences collected.")
