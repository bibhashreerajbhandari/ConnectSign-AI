
import os
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, confusion_matrix

# ==============================
# CONFIGURATION
# ==============================

DATA_PATH = "jz_sequences.npz"

MODEL_PATH = "jz_sequence_model.keras"
LABELS_PATH = "jz_labels.npy"

EPOCHS = 40
BATCH_SIZE = 8
SEED = 42

tf.keras.utils.set_random_seed(SEED)

# ==============================
# LOAD DATASET
# ==============================

print("\nLoading J/Z dataset...")

if not os.path.exists(DATA_PATH):
    raise FileNotFoundError(
        f"{DATA_PATH} not found. Run collect_jz_sequences.py first."
    )

data = np.load(DATA_PATH, allow_pickle=True)

X = np.asarray(data["X"], dtype=np.float32)
y = np.asarray(data["y"]).astype(str)

print("Dataset shape:", X.shape)
print("Labels:", np.unique(y, return_counts=True))

# Check dataset dimensions
if X.ndim != 3 or X.shape[1:] != (30, 63):
    raise ValueError(
        f"Expected X shape (samples, 30, 63), but got {X.shape}"
    )

# ==============================
# ENCODE LABELS
# ==============================

encoder = LabelEncoder()
y_encoded = encoder.fit_transform(y)

print("\nClass mapping:")

for index, label in enumerate(encoder.classes_):
    print(index, "=", label)

if len(encoder.classes_) < 2:
    raise ValueError("At least two classes are required.")

np.save(LABELS_PATH, encoder.classes_)

# ==============================
# TRAIN / TEST SPLIT
# ==============================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y_encoded,
    test_size=0.20,
    random_state=SEED,
    stratify=y_encoded
)

print("\nTraining samples:", len(X_train))
print("Testing samples:", len(X_test))

# ==============================
# BUILD LSTM MODEL
# ==============================

model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(30, 63)),

    tf.keras.layers.LSTM(64, return_sequences=True),
    tf.keras.layers.Dropout(0.3),

    tf.keras.layers.LSTM(32),
    tf.keras.layers.Dropout(0.3),

    tf.keras.layers.Dense(32, activation="relu"),

    tf.keras.layers.Dense(
        len(encoder.classes_),
        activation="softmax"
    )
])

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()

# ==============================
# CALLBACKS
# ==============================

callbacks = [
    tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=7,
        restore_best_weights=True
    ),

    tf.keras.callbacks.ModelCheckpoint(
        MODEL_PATH,
        monitor="val_loss",
        save_best_only=True
    )
]

# ==============================
# TRAIN MODEL
# ==============================

print("\nStarting J/Z model training...\n")

history = model.fit(
    X_train,
    y_train,
    validation_split=0.20,
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    callbacks=callbacks,
    verbose=1
)

# ==============================
# EVALUATE MODEL
# ==============================

print("\nEvaluating model...")

test_loss, test_accuracy = model.evaluate(
    X_test,
    y_test,
    verbose=0
)

print("\n==============================")
print("J/Z MODEL RESULTS")
print("==============================")

print(f"Test Accuracy: {test_accuracy * 100:.2f}%")
print(f"Test Loss: {test_loss:.4f}")

# ==============================
# CLASSIFICATION REPORT
# ==============================

predictions = model.predict(X_test, verbose=0)
predicted_classes = np.argmax(predictions, axis=1)

print("\nClassification Report:\n")

print(
    classification_report(
        y_test,
        predicted_classes,
        labels=np.arange(len(encoder.classes_)),
        target_names=encoder.classes_,
        zero_division=0
    )
)

print("\nConfusion Matrix:\n")

print(
    confusion_matrix(
        y_test,
        predicted_classes,
        labels=np.arange(len(encoder.classes_))
    )
)

# ==============================
# TRAINING GRAPHS
# ==============================

plt.figure(figsize=(10, 4))

plt.subplot(1, 2, 1)
plt.plot(history.history["accuracy"], label="Training Accuracy")
plt.plot(history.history["val_accuracy"], label="Validation Accuracy")
plt.title("Model Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(history.history["loss"], label="Training Loss")
plt.plot(history.history["val_loss"], label="Validation Loss")
plt.title("Model Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()

plt.tight_layout()
plt.show()

# ==============================
# SAVE FINAL MODEL
# ==============================

model.save(MODEL_PATH)

print("\n==============================")
print("TRAINING COMPLETED!")
print("==============================")
print("Model saved:", MODEL_PATH)
print("Labels saved:", LABELS_PATH)
