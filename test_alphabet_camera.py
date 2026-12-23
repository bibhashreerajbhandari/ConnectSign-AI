
import cv2
import numpy as np
import tensorflow as tf

# =====================================
# SETTINGS
# =====================================

MODEL_PATH = "alphabet_model_v2_best.keras"
LABEL_PATH = "alphabet_labels_v2.npy"

IMG_SIZE = 160
CONFIDENCE_THRESHOLD = 60

# =====================================
# LOAD MODEL
# =====================================

print("Loading ConnectSign V2 model...")

model = tf.keras.models.load_model(MODEL_PATH)

labels = np.load(
    LABEL_PATH,
    allow_pickle=True
).tolist()

print("Model loaded!")
print("Total classes:", len(labels))

if len(labels) != model.output_shape[-1]:
    raise ValueError("Model and labels do not match!")

# =====================================
# SELECT ASL CLASSES ONLY
# =====================================

asl_indices = [
    i for i, label in enumerate(labels)
    if str(label).startswith("ASL_")
]

if not asl_indices:
    raise ValueError("No ASL classes found!")

print("ASL classes:", len(asl_indices))
print("Available:", [labels[i] for i in asl_indices])

# =====================================
# START CAMERA
# =====================================

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    raise RuntimeError("Could not open webcam!")

print("ASL camera started. Press Q to quit.")

# =====================================
# CAMERA LOOP
# =====================================

while True:

    success, raw_frame = cap.read()

    if not success:
        print("Camera frame error.")
        break

    # =================================
    # PREPROCESSING
    # =================================

    rgb = cv2.cvtColor(
        raw_frame,
        cv2.COLOR_BGR2RGB
    )

    resized = cv2.resize(
        rgb,
        (IMG_SIZE, IMG_SIZE)
    )

    image = resized.astype(np.float32)

    image = tf.keras.applications.mobilenet_v2.preprocess_input(
        image
    )

    image = np.expand_dims(image, axis=0)

    # =================================
    # PREDICTION
    # =================================

    predictions = model.predict(
        image,
        verbose=0
    )[0]

    # ASL predictions only
    asl_scores = predictions[asl_indices]

    top_positions = np.argsort(
        asl_scores
    )[::-1][:3]

    best_position = top_positions[0]
    best_index = asl_indices[best_position]

    predicted_label = labels[best_index]

    confidence = float(
        predictions[best_index]
    ) * 100

    # =================================
    # DISPLAY
    # =================================

    frame = cv2.flip(raw_frame, 1)

    if confidence >= CONFIDENCE_THRESHOLD:
        display_text = f"{predicted_label}: {confidence:.1f}%"
        color = (0, 255, 0)
    else:
        display_text = "Uncertain - Try Again"
        color = (0, 165, 255)

    cv2.rectangle(
        frame,
        (10, 10),
        (550, 150),
        (35, 35, 45),
        -1
    )

    cv2.putText(
        frame,
        "CONNECTSIGN AI - ASL",
        (25, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 255),
        2
    )

    cv2.putText(
        frame,
        display_text,
        (25, 70),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        color,
        2
    )

    for rank, position in enumerate(top_positions):

        index = asl_indices[position]

        label = labels[index]
        score = predictions[index] * 100

        text = f"{rank + 1}. {label}: {score:.2f}%"

        cv2.putText(
            frame,
            text,
            (25, 100 + rank * 22),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            1
        )

    cv2.imshow(
        "ConnectSign AI - ASL Recognition",
        frame
    )

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

# =====================================
# CLEANUP
# =====================================

cap.release()
cv2.destroyAllWindows()

print("ASL camera closed.")
