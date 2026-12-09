from pathlib import Path
from ultralytics import YOLO

# ---------------------------------------------------------
# 1. MODEL PATH
# ---------------------------------------------------------
MODEL_PATH = r".\runs\classify\runs\classify\results\mango_ripeness_test\weights\best.pt"

# ---------------------------------------------------------
# 2. DATASET PATH
# ---------------------------------------------------------
DATASET_ROOT = Path(
    r".\datasets\ripeness\ripeness classification"
)

# ---------------------------------------------------------
# 3. LOAD MODEL
# ---------------------------------------------------------
print("=" * 70)
print("LOADING MANGO RIPENESS CLASSIFICATION MODEL")
print("=" * 70)

model = YOLO(MODEL_PATH)

print("Model loaded successfully.")
print("Classes:", model.names)

# ---------------------------------------------------------
# 4. RIPENESS CLASSES
# ---------------------------------------------------------
classes = [
    "Stage_0 (Unripe)",
    "Stage_1(Early Ripe)",
    "Stage_2 (Partially Ripe)",
    "Stage_3 (Ripe)"
]

# ---------------------------------------------------------
# 5. TEST ONE IMAGE FROM EACH CLASS
# ---------------------------------------------------------
print()
print("=" * 70)
print("RIPENESS CLASSIFICATION TEST")
print("=" * 70)

for class_name in classes:

    class_folder = DATASET_ROOT / class_name

    print()
    print("-" * 70)
    print("Actual class:", class_name)

    # Find images
    image_files = []

    for extension in [
        "*.jpg",
        "*.jpeg",
        "*.png",
        "*.bmp",
        "*.webp"
    ]:
        image_files.extend(class_folder.rglob(extension))

    # Check whether image exists
    if not image_files:
        print("No image found in this class.")
        continue

    # Select first image
    image_path = image_files[0]

    print("Testing image:", image_path.name)

    # -----------------------------------------------------
    # 6. PREDICT
    # -----------------------------------------------------
    results = model.predict(
        source=str(image_path),
        imgsz=224,
        verbose=False
    )

    result = results[0]

    # -----------------------------------------------------
    # 7. GET PREDICTION
    # -----------------------------------------------------
    predicted_index = int(result.probs.top1)

    predicted_class = model.names[predicted_index]

    confidence = float(result.probs.top1conf)

    # -----------------------------------------------------
    # 8. DISPLAY RESULT
    # -----------------------------------------------------
    print("Predicted class:", predicted_class)
    print("Confidence:", f"{confidence:.2f}")

# ---------------------------------------------------------
# 9. COMPLETE
# ---------------------------------------------------------
print()
print("=" * 70)
print("RIPENESS CLASSIFICATION TEST COMPLETE")
print("=" * 70)