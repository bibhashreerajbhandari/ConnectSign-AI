
import numpy as np
import tensorflow as tf

from pathlib import Path
from collections import defaultdict
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight

# =====================================
# CONFIGURATION
# =====================================

IMG_SIZE = 160
BATCH_SIZE = 32
INITIAL_EPOCHS = 15
FINE_TUNE_EPOCHS = 15
SEED = 42

DATASETS = {
    "ISL": {
        "train": "dataset/isl/Training",
        "test": "dataset/isl/Testing",
    },
    "ASL": {
        "train": "dataset/asl/Train",
        "test": "dataset/asl/Test",
    }
}

# =====================================
# LOAD IMAGE PATHS
# =====================================

images = defaultdict(list)
test_images = defaultdict(list)

def collect_images(folder, prefix, destination):
    folder = Path(folder)

    if not folder.exists():
        raise FileNotFoundError(f"Missing folder: {folder}")

    for class_folder in sorted(folder.iterdir()):
        if not class_folder.is_dir():
            continue

        letter = class_folder.name.upper()

        if len(letter) != 1 or letter not in "ABCDEFGHIJKLMNOPQRSTUVWXYZ":
            continue

        label = f"{prefix}_{letter}"

        for path in class_folder.iterdir():
            if path.suffix.lower() in [".jpg", ".jpeg", ".png"]:
                destination[label].append(str(path))

for language, paths in DATASETS.items():
    print(f"Loading {language}...")

    collect_images(paths["train"], language, images)
    collect_images(paths["test"], language, test_images)

classes = sorted(set(images) & set(test_images))

if not classes:
    raise ValueError("No matching training/testing classes found.")

print("\nClasses:", len(classes))

for label in classes:
    print(label, len(images[label]), "training |",
          len(test_images[label]), "testing")

# =====================================
# SPLIT DATA
# =====================================

class_to_id = {label: i for i, label in enumerate(classes)}

train_paths, train_labels = [], []
val_paths, val_labels = [], []
test_paths, test_labels = [], []

for label in classes:
    train, val = train_test_split(
        images[label],
        test_size=0.15,
        random_state=SEED
    )

    class_id = class_to_id[label]

    train_paths.extend(train)
    train_labels.extend([class_id] * len(train))

    val_paths.extend(val)
    val_labels.extend([class_id] * len(val))

    test_paths.extend(test_images[label])
    test_labels.extend([class_id] * len(test_images[label]))

# =====================================
# IMAGE PIPELINE
# =====================================

def load_image(path, label):
    image = tf.io.read_file(path)

    image = tf.io.decode_image(
        image,
        channels=3,
        expand_animations=False
    )

    image = tf.image.resize(image, [IMG_SIZE, IMG_SIZE])
    image = tf.cast(image, tf.float32)

    image.set_shape([IMG_SIZE, IMG_SIZE, 3])

    return image, label

def make_dataset(paths, labels, training=False):
    ds = tf.data.Dataset.from_tensor_slices(
        (paths, labels)
    )

    if training:
        ds = ds.shuffle(
            len(paths),
            seed=SEED,
            reshuffle_each_iteration=True
        )

    ds = ds.map(
        load_image,
        num_parallel_calls=tf.data.AUTOTUNE
    )

    ds = ds.batch(BATCH_SIZE)
    ds = ds.prefetch(tf.data.AUTOTUNE)

    return ds

train_ds = make_dataset(train_paths, train_labels, True)
val_ds = make_dataset(val_paths, val_labels)
test_ds = make_dataset(test_paths, test_labels)

# =====================================
# CLASS WEIGHTS
# =====================================

weights = compute_class_weight(
    class_weight="balanced",
    classes=np.arange(len(classes)),
    y=np.array(train_labels)
)

class_weights = {
    i: float(weight)
    for i, weight in enumerate(weights)
}

# =====================================
# DATA AUGMENTATION
# =====================================

augmentation = tf.keras.Sequential([
    tf.keras.layers.RandomRotation(0.04),
    tf.keras.layers.RandomZoom(0.12),
    tf.keras.layers.RandomTranslation(0.08, 0.08),
    tf.keras.layers.RandomContrast(0.15),
], name="augmentation")

# =====================================
# MOBILENETV2 MODEL
# =====================================

base_model = tf.keras.applications.MobileNetV2(
    input_shape=(IMG_SIZE, IMG_SIZE, 3),
    include_top=False,
    weights="imagenet"
)

base_model.trainable = False

inputs = tf.keras.Input(shape=(IMG_SIZE, IMG_SIZE, 3))

x = augmentation(inputs)

x = tf.keras.applications.mobilenet_v2.preprocess_input(x)

x = base_model(x, training=False)

x = tf.keras.layers.GlobalAveragePooling2D()(x)

x = tf.keras.layers.Dropout(0.35)(x)

x = tf.keras.layers.Dense(
    256,
    activation="relu"
)(x)

x = tf.keras.layers.Dropout(0.3)(x)

outputs = tf.keras.layers.Dense(
    len(classes),
    activation="softmax"
)(x)

model = tf.keras.Model(inputs, outputs)

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()

# =====================================
# CALLBACKS
# =====================================

callbacks = [
    tf.keras.callbacks.ModelCheckpoint(
        "alphabet_model_v2_best.keras",
        monitor="val_loss",
        save_best_only=True
    ),

    tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=5,
        restore_best_weights=True
    ),

    tf.keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.3,
        patience=2,
        min_lr=1e-7
    )
]

# =====================================
# INITIAL TRAINING
# =====================================

print("\nSTAGE 1: Training classifier...")

model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=INITIAL_EPOCHS,
    class_weight=class_weights,
    callbacks=callbacks
)

# =====================================
# FINE TUNING
# =====================================

print("\nSTAGE 2: Fine-tuning MobileNetV2...")

base_model.trainable = True

# Keep most pretrained layers frozen
for layer in base_model.layers[:-30]:
    layer.trainable = False

# Keep Batch Normalization layers frozen
for layer in base_model.layers:
    if isinstance(layer, tf.keras.layers.BatchNormalization):
        layer.trainable = False

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=FINE_TUNE_EPOCHS,
    class_weight=class_weights,
    callbacks=callbacks
)

# =====================================
# LOAD BEST MODEL
# =====================================

model = tf.keras.models.load_model(
    "alphabet_model_v2_best.keras"
)

# =====================================
# TEST EVALUATION
# =====================================

print("\nOVERALL TEST RESULTS")

loss, accuracy = model.evaluate(test_ds)

print("Test loss:", loss)
print("Test accuracy:", round(accuracy * 100, 2), "%")

# =====================================
# ISL-ONLY EVALUATION
# =====================================

isl_test_paths = []
isl_test_labels = []

for path, label in zip(test_paths, test_labels):
    if classes[label].startswith("ISL_"):
        isl_test_paths.append(path)
        isl_test_labels.append(label)

isl_test_ds = make_dataset(
    isl_test_paths,
    isl_test_labels
)

print("\nISL TEST RESULTS")

isl_loss, isl_accuracy = model.evaluate(isl_test_ds)

print("ISL accuracy:", round(isl_accuracy * 100, 2), "%")

# =====================================
# SAVE V2 LABELS
# =====================================

np.save(
    "alphabet_labels_v2.npy",
    np.array(classes)
)

print("\nV2 MODEL AND LABELS SAVED!")
