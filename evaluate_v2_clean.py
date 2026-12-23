
import numpy as np
import tensorflow as tf
from pathlib import Path

# Load the already-trained model
MODEL_PATH = "alphabet_model_v2_best.keras"

print("Loading trained V2 model...")
model = tf.keras.models.load_model(MODEL_PATH)

IMG_SIZE = model.input_shape[1]

DATASETS = {
    "ISL": "dataset/isl/Testing",
    "ASL": "dataset/asl/Test"
}


train_classes = set()
test_classes = set()

for prefix, train_folder, test_folder in [
    ("ISL", "dataset/isl/Training", "dataset/isl/Testing"),
    ("ASL", "dataset/asl/Train", "dataset/asl/Test")
]:
    for folder_path, destination in [
        (train_folder, train_classes),
        (test_folder, test_classes)
    ]:
        for class_folder in Path(folder_path).iterdir():
            if not class_folder.is_dir():
                continue

            letter = class_folder.name.upper()

            if len(letter) == 1 and letter in "ABCDEFGHIJKLMNOPQRSTUVWXYZ":
                destination.add(f"{prefix}_{letter}")

classes = sorted(train_classes & test_classes)

print("Classes reconstructed:", len(classes))
print(classes)

if len(classes) != model.output_shape[-1]:
    raise ValueError(
        f"Label count {len(classes)} does not match "
        f"model outputs {model.output_shape[-1]}"
    )


np.save("alphabet_labels_v2.npy", np.array(classes))
print("V2 labels saved:", len(classes))

correct = 0
total = 0
isl_correct = 0
isl_total = 0

for prefix, folder_path in DATASETS.items():
    folder = Path(folder_path)

    print(f"\nEvaluating {prefix}...")

    for class_folder in sorted(folder.iterdir()):
        if not class_folder.is_dir():
            continue

        letter = class_folder.name.upper()

        if len(letter) != 1 or letter not in "ABCDEFGHIJKLMNOPQRSTUVWXYZ":
            continue

        label = f"{prefix}_{letter}"

        if label not in classes:
            continue

        class_id = classes.index(label)
        class_correct = 0
        class_total = 0

        for path in class_folder.iterdir():
            if path.suffix.lower() not in [".jpg", ".jpeg", ".png"]:
                continue

            try:
                raw = tf.io.read_file(str(path))
                image = tf.io.decode_image(
                    raw, channels=3, expand_animations=False
                )
                image = tf.image.resize(image, [IMG_SIZE, IMG_SIZE])
                image = tf.cast(image, tf.float32).numpy()

                image = np.expand_dims(image, axis=0)

                prediction = model.predict(image, verbose=0)[0]
                predicted_id = int(np.argmax(prediction))

                class_total += 1
                total += 1

                if prefix == "ISL":
                    isl_total += 1

                if predicted_id == class_id:
                    class_correct += 1
                    correct += 1

                    if prefix == "ISL":
                        isl_correct += 1

            except Exception:
                print("Skipped invalid image:", path)

        accuracy = (
            class_correct / class_total * 100
            if class_total else 0
        )

        print(
            f"{label}: {class_correct}/{class_total} "
            f"({accuracy:.2f}%)"
        )

print("\n========== FINAL RESULTS ==========")

print(
    "Overall accuracy:",
    round(correct / total * 100, 2) if total else 0,
    "%"
)

print(
    "ISL accuracy:",
    round(isl_correct / isl_total * 100, 2) if isl_total else 0,
    "%"
)

print("Valid images evaluated:", total)
print("Evaluation complete.")
