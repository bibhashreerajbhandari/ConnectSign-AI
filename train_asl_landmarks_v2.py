
import pandas as pd
import numpy as np
import joblib

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.metrics import confusion_matrix

print("Loading existing landmark CSV files...")

train_df = pd.read_csv("asl_landmarks_train.csv")
test_df = pd.read_csv("asl_landmarks_test.csv")


# Normalize landmarks
def normalize_landmarks(data):

    points = data.reshape(-1, 21, 3).copy()

    # Move wrist to origin
    points -= points[:, 0:1, :]

    # Normalize hand scale
    scale = np.max(
        np.abs(points[:, :, :2]),
        axis=(1, 2),
        keepdims=True
    )

    scale[scale < 1e-6] = 1

    points[:, :, :2] /= scale

    # Rotation normalization:
    # Align wrist-to-middle-finger-base direction
    for i in range(len(points)):

        wrist = points[i, 0, :2]
        middle_base = points[i, 9, :2]

        angle = np.arctan2(
            middle_base[1] - wrist[1],
            middle_base[0] - wrist[0]
        )

        rotation = np.pi / 2 - angle

        cos_a = np.cos(rotation)
        sin_a = np.sin(rotation)

        matrix = np.array([
            [cos_a, -sin_a],
            [sin_a, cos_a]
        ])

        points[i, :, :2] = points[i, :, :2] @ matrix.T

    return points.reshape(-1, 63)


# Prepare features
X_train_raw = train_df.drop(columns=["label"]).values
X_test_raw = test_df.drop(columns=["label"]).values

X_train = normalize_landmarks(X_train_raw)
X_test = normalize_landmarks(X_test_raw)

y_train = train_df["label"].values
y_test = test_df["label"].values

print("Training samples:", len(X_train))
print("Testing samples:", len(X_test))

# Train model
model = RandomForestClassifier(
    n_estimators=300,
    min_samples_leaf=2,
    max_features="sqrt",
    class_weight="balanced",
    n_jobs=-1,
    random_state=42
)

print("\nTraining improved ASL model...")

model.fit(X_train, y_train)

predictions = model.predict(X_test)

print("\nTEST ACCURACY:")
print(round(accuracy_score(y_test, predictions) * 100, 2), "%")

print("\nCLASSIFICATION REPORT:")
print(classification_report(
    y_test,
    predictions,
    zero_division=0
))

print("\nCONFUSION MATRIX:")
print(confusion_matrix(
    y_test,
    predictions,
    labels=sorted(set(y_test))
))

# Save model
joblib.dump(model, "asl_landmark_model_v2.pkl")

print("\nSaved asl_landmark_model_v2.pkl")
