
import os

datasets = {
    "ISL": "dataset/isl/Training",
    "ASL": "dataset/asl/Train"
}

for name, path in datasets.items():

    print("\n==============================")
    print(name, "DATASET")
    print("==============================")

    if not os.path.exists(path):
        print("Dataset path not found:", path)
        continue

    classes = sorted([
        folder for folder in os.listdir(path)
        if os.path.isdir(os.path.join(path, folder))
    ])

    print("Total classes:", len(classes))

    total_images = 0

    for letter in classes:
        folder_path = os.path.join(path, letter)

        images = [
            f for f in os.listdir(folder_path)
            if f.lower().endswith((".jpg", ".jpeg", ".png"))
        ]

        total_images += len(images)

        print(f"{letter}: {len(images)} images")

    print("TOTAL IMAGES:", total_images)
