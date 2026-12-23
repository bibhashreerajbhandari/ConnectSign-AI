
import os
import numpy as np
import tensorflow as tf

from pathlib import Path
from PIL import Image

IMG_SIZE = 64
BATCH_SIZE = 32

DATASETS = {
    "ISL": {
        "train": "dataset/isl/Training",
        "test": "dataset/isl/Testing"
    },
    "ASL": {
        "train": "dataset/asl/Train",
        "test": "dataset/asl/Test"
    }
}

# Recreate the same alphabetical class ordering
classes = []

for language, paths in DATASETS.items():
    train_folder = Path(paths["train"])
    test_folder = Path(paths["test"])

    train_classes = {
        p.name.upper() for p in train_folder.iterdir()
        if p.is_dir() and len(p.name) == 1
    }

    test_classes = {
        p.name.upper() for p in test_folder.iterdir()
        if p.is_dir() and len(p.name) == 1
    }

    for letter in sorted(train_classes & test_classes):
        classes.append(f"{language}_{letter}")

classes = sorted(classes)

# Load best checkpoint from completed training
model = tf.keras.models.load_model("alphabet_model_best.keras")

print("Model output classes:", model.output_shape[-1])
print("Available labels:", len(classes))

if model.output_shape[-1] != len(classes):
    raise ValueError("Model and label count do not match.")

# Collect only valid test images
image_paths = []
image_labels = []
invalid_files = []

for label_id, label in enumerate(classes):

    language, letter = label.split("_")

    folder = Path(DATASETS[language]["test"]) / letter

    for path in folder.iterdir():

        if path.suffix.lower() not in [".jpg", ".jpeg", ".png"]:
            continue

        try:
            with Image.open(path) as img:
                img.verify()

            image_paths.append(str(path))
            image_labels.append(label_id)

        except Exception:
            invalid_files.append(str(path))

print("\nValid test images:", len(image_paths))
print("Invalid files skipped:", len(invalid_files))

for path in invalid_files[:10]:
    print("Skipped:", path)

def load_image(path, label):

    image = tf.io.read_file(path)
    image = tf.io.decode_image(
        image,
        channels=3,
        expand_animations=False
    )

    image = tf.image.resize(image, [IMG_SIZE, IMG_SIZE])
    image = tf.cast(image, tf.float32) / 255.0
    image.set_shape([IMG_SIZE, IMG_SIZE, 3])

    return image, label

dataset = tf.data.Dataset.from_tensor_slices(
    (image_paths, image_labels)
)

dataset = dataset.map(
    load_image,
    num_parallel_calls=tf.data.AUTOTUNE
)

dataset = dataset.batch(BATCH_SIZE).prefetch(
    tf.data.AUTOTUNE
)

loss, accuracy = model.evaluate(dataset)

print("\n========== TEST RESULTS ==========")
print("Test Loss:", round(float(loss), 4))
print("Test Accuracy:", round(float(accuracy) * 100, 2), "%")
print("=================================")

np.save("alphabet_labels.npy", np.array(classes))

print("Labels saved successfully!")
