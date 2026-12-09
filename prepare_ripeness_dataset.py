from pathlib import Path
import random
import shutil

# ==========================================
# PATHS
# ==========================================

SOURCE_DIR = Path(
    r"./datasets/ripeness/ripeness classification"
)

OUTPUT_DIR = Path(
    r"./datasets/ripeness_yolo"
)

TRAIN_RATIO = 0.80
SEED = 42

random.seed(SEED)

# ==========================================
# CLASS FOLDERS
# ==========================================

classes = [
    "Stage_0 (Unripe)",
    "Stage_1(Early Ripe)",
    "Stage_2 (Partially Ripe)",
    "Stage_3 (Ripe)",
]

# ==========================================
# IMAGE EXTENSIONS
# ==========================================

IMAGE_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".webp"
}

# ==========================================
# CREATE OUTPUT DIRECTORIES
# ==========================================

for split in ["train", "val"]:
    for class_name in classes:
        (OUTPUT_DIR / split / class_name).mkdir(
            parents=True,
            exist_ok=True
        )

# ==========================================
# SPLIT DATASET
# ==========================================

print("=" * 60)
print("PREPARING RIPENESS DATASET")
print("=" * 60)

total_train = 0
total_val = 0

for class_name in classes:

    source_class = SOURCE_DIR / class_name

    images = [
        f for f in source_class.rglob("*")
        if f.is_file()
        and f.suffix.lower() in IMAGE_EXTENSIONS
    ]

    random.shuffle(images)

    split_index = int(len(images) * TRAIN_RATIO)

    train_images = images[:split_index]
    val_images = images[split_index:]

    # Copy training images
    for image in train_images:
        shutil.copy2(
            image,
            OUTPUT_DIR / "train" / class_name / image.name
        )

    # Copy validation images
    for image in val_images:
        shutil.copy2(
            image,
            OUTPUT_DIR / "val" / class_name / image.name
        )

    total_train += len(train_images)
    total_val += len(val_images)

    print()
    print(class_name)
    print(f"  Total      : {len(images)}")
    print(f"  Training   : {len(train_images)}")
    print(f"  Validation : {len(val_images)}")

# ==========================================
# SUMMARY
# ==========================================

print()
print("=" * 60)
print("DATASET PREPARATION COMPLETE")
print("=" * 60)

print(f"Training images   : {total_train}")
print(f"Validation images : {total_val}")
print(f"Total images      : {total_train + total_val}")

print()
print(f"Saved to: {OUTPUT_DIR}")