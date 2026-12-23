
import pandas as pd
import joblib

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.metrics import confusion_matrix

# Load datasets
print("Loading landmark datasets...")

train_df = pd.read_csv("asl_landmarks_train.csv")
test_df = pd.read_csv("asl_landmarks_test.csv")

X_train = train_df.drop(columns=["label"])
y_train = train_df["label"]

X_test = test_df.drop(columns=["label"])
y_test = test_df["label"]

print("Training samples:", len(X_train))
print("Testing samples:", len(X_test))
print("Classes:", sorted(y_train.unique()))

# Train Random Forest
model = RandomForestClassifier(
    n_estimators=200,
    min_samples_leaf=2,
    class_weight="balanced",
    n_jobs=-1,
    random_state=42
)

print("\nTraining ASL landmark model...")

model.fit(X_train, y_train)

print("\nTraining completed!")

# Evaluate
predictions = model.predict(X_test)

print("\nTEST ACCURACY:")
print(round(accuracy_score(y_test, predictions) * 100, 2), "%")

print("\nCLASSIFICATION REPORT:")
print(classification_report(
    y_test, predictions, zero_division=0
))

print("\nCONFUSION MATRIX:")
print(confusion_matrix(
    y_test,
    predictions,
    labels=sorted(y_test.unique())
))

# Save model
joblib.dump(model, "asl_landmark_model.pkl")

print("\nSaved: asl_landmark_model.pkl")
