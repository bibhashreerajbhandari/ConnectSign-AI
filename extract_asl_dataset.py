
import cv2
import csv
import numpy as np
import mediapipe as mp

from pathlib import Path

# =====================================
# SETTINGS
# =====================================

TRAIN_DIR = Path("dataset/asl/Train")
TEST_DIR = Path("dataset/asl/Test")

TRAIN_CSV = "asl_landmarks_train.csv"
TEST_CSV = "asl_landmarks_test.csv"

LETTERS = [
    letter for letter in "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    if letter != "J"
]

mp_hands = mp.solutions.hands

# =====================================
# LANDMARK EXTRACTION
# =====================================

def extract_landmarks(hand_landmarks):

    points = np.array([
        [lm.x, lm.y, lm.z]
        for lm in hand_landmarks.landmark
    ], dtype=np.float32)

    points -= points[0]

    scale = np.max(np.abs(points[:, :2]))

    if scale < 1e-6:
        return None

    points /= scale

    return points.flatten()


def process_dataset(folder, output_csv):

    total = 0
    detected = 0
    failed = 0

    with open(output_csv, "w", newline="") as file:

        writer = csv.writer(file)

        writer.writerow(
            ["label"] + [f"f{i}" for i in range(63)]
        )

        with mp_hands.Hands(
            static_image_mode=True,
            max_num_hands=1,
            model_complexity=1,
            min_detection_confidence=0.5
        ) as hands:

            for letter in LETTERS:

                class_folder = folder / letter

                if not class_folder.exists():
                    print("Missing:", class_folder)
                    continue

                class_count = 0

                for image_path in class_folder.iterdir():

                    if image_path.suffix.lower() not in [
                        ".jpg", ".jpeg", ".png"
                    ]:
                        continue

                    total += 1

                    image = cv2.imread(str(image_path))

                    if image is None:
                        failed += 1
                        continue

                    rgb = cv2.cvtColor(
                        image, cv2.COLOR_BGR2RGB
                    )

                    results = hands.process(rgb)

                    if not results.multi_hand_landmarks:
                        failed += 1
                        continue

                    features = extract_landmarks(
                        results.multi_hand_landmarks[0]
                    )

                    if features is None:
                        failed += 1
                        continue

                    writer.writerow(
                        [letter] + features.tolist()
                    )

                    detected += 1
                    class_count += 1

                print(
                    f"{letter}: {class_count} valid images"
                )

    print("\n========== SUMMARY ==========")
    print("Images processed:", total)
    print("Hands detected:", detected)
    print("Failed images:", failed)
    print(
        "Detection rate:",
        round(detected / total * 100, 2) if total else 0,
        "%"
    )


# =====================================
# PROCESS TRAINING AND TESTING
# =====================================

print("Processing ASL training images...")
process_dataset(TRAIN_DIR, TRAIN_CSV)

print("\nProcessing ASL testing images...")
process_dataset(TEST_DIR, TEST_CSV)

print("\nLandmark extraction completed!")
