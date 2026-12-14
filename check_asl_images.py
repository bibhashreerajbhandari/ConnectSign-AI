
import cv2
from pathlib import Path
import random

random.seed(42)

train_dir = Path("dataset/asl/Train")
test_dir = Path("dataset/asl/Test")

classes = ["A", "B", "C", "D", "L", "U", "Y", "W"]

cell_w, cell_h = 160, 160
columns = 8
rows = len(classes) * 2

sheet = 255 * (cv2.UMat(
    rows * cell_h, columns * cell_w, cv2.CV_8UC3
).get())

for row, letter in enumerate(classes):

    for section, folder in enumerate([train_dir, test_dir]):

        class_dir = folder / letter

        if not class_dir.exists():
            continue

        files = [
            p for p in class_dir.iterdir()
            if p.suffix.lower() in [".jpg", ".jpeg", ".png"]
        ]

        selected = random.sample(files, min(4, len(files)))

        for i, path in enumerate(selected):

            img = cv2.imread(str(path))

            if img is None:
                continue

            img = cv2.resize(img, (cell_w, cell_h))

            x = i * cell_w
            y = (row * 2 + section) * cell_h

            sheet[y:y+cell_h, x:x+cell_w] = img

            cv2.putText(
                sheet,
                f"{letter} {'TRAIN' if section == 0 else 'TEST'}",
                (x + 5, y + 18),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (0, 0, 255),
                1
            )

cv2.imwrite("asl_dataset_check.jpg", sheet)

print("Saved asl_dataset_check.jpg")
