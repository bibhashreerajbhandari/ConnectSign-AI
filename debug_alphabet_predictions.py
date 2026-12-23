
import os
from pathlib import Path
from collections import Counter

import numpy as np
import tensorflow as tf

# Load the exact model and its matching labels
model = tf.keras.models.load_model("alphabet_model_best.keras")
labels = np.load("alphabet_labels.npy", allow_pickle=True)

IMG_SIZE = model.input_shape[1]

print("Model input:", model.input_shape)
print("Number of labels:", len(labels))
print("Number of outputs:", model.output_shape[-1])


def load_image(path):
    image = tf.io.read_file(str(path))
    image = tf.io.decode_image(
        image,
        channels=3,
        expand_animations=False
    )
    image = tf.image.resize(image, [IMG_SIZE, IMG_SIZE])
    image = tf.cast(image, tf.float32) / 255.0
    return image.numpy()


def inspect_class(language, letter, split):

    folder = Path("dataset") / language.lower() / split / letter

    if not folder.exists():
        print("Missing folder:", folder)
        return

    files = sorted([
        p for p in folder.iterdir()
        if p.suffix.lower() in [".jpg", ".jpeg", ".png"]
    ])

    if not files:
        print("No images found:", folder)
        return

    files = files[:30]

    actual_label = f"{language}_{letter}"

    print(f"\n{'=' * 45}")
    print(f"ACTUAL: {actual_label} | {split}")
    print(f"Images checked: {len(files)}")
    print("=" * 45)

    batch = []

    valid_files = []

    for path in files:
        try:
            batch.append(load_image(path))
            valid_files.append(path)
        except Exception as e:
            print("Skipped:", path.name, e)

    if not batch:
        return

    predictions = model.predict(
        np.array(batch),
        verbose=0
    )

    predicted_labels = []

    for path, prediction in zip(valid_files, predictions):

        top_indices = np.argsort(prediction)[::-1][:3]

        predicted = str(labels[top_indices[0]])
        confidence = prediction[top_indices[0]] * 100

        predicted_labels.append(predicted)

        top3 = [
            f"{labels[i]} ({prediction[i] * 100:.1f}%)"
            for i in top_indices
        ]

        print(
            f"{path.name}: {predicted} "
            f"{confidence:.1f}% | "
            f"Top 3: {', '.join(top3)}"
        )

    print("\nPREDICTION SUMMARY:")
    for label, count in Counter(predicted_labels).most_common():
        print(f"{label}: {count}/{len(predicted_labels)}")


# Test both training and testing images
for letter in ["A", "B", "R"]:

    inspect_class("ISL", letter, "Training")
    inspect_class("ISL", letter, "Testing")

print("\nDiagnostic completed.")
