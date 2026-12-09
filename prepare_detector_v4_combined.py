from pathlib import Path
import shutil
import random

# ============================================================
# PATHS
# ============================================================

GENERAL = Path(r".\datasets\mango_detector")
ORCHARD = Path(r".\datasets\mango_orchad_v4")
OUTPUT = Path(r".\datasets\mango_detector_v4_combined")

# Repeat orchard training images to give them more influence.
# Validation and test images are NOT repeated.
ORCHARD_TRAIN_REPEAT = 5

# ============================================================
# CLEAN OUTPUT
# ============================================================

if OUTPUT.exists():
    print(f"Removing existing dataset: {OUTPUT}")
    shutil.rmtree(OUTPUT)

for split in ["train", "valid", "test"]:
    (OUTPUT / split / "images").mkdir(parents=True, exist_ok=True)
    (OUTPUT / split / "labels").mkdir(parents=True, exist_ok=True)

# ============================================================
# COPY FUNCTION
# ============================================================

def copy_split(source_root, output_root, split, repeat=1, prefix=""):
    source_images = source_root / split / "images"
    source_labels = source_root / split / "labels"

    images = sorted(source_images.iterdir())
    copied = 0

    for image in images:
        if not image.is_file():
            continue

        label = source_labels / f"{image.stem}.txt"

        if not label.exists():
            print(f"WARNING: Missing label for {image.name}")
            continue

        for i in range(repeat):
            if repeat == 1:
                new_stem = f"{prefix}{image.stem}"
            else:
                new_stem = f"{prefix}{image.stem}_rep{i+1}"

            new_image = output_root / split / "images" / f"{new_stem}{image.suffix}"
            new_label = output_root / split / "labels" / f"{new_stem}.txt"

            shutil.copy2(image, new_image)
            shutil.copy2(label, new_label)

            copied += 1

    return copied


# ============================================================
# COPY GENERAL DATASET
# ============================================================

print("\n========== COPYING GENERAL DATASET ==========")

general_counts = {}

for split in ["train", "valid", "test"]:
    count = copy_split(
        GENERAL,
        OUTPUT,
        split,
        repeat=1,
        prefix="general_"
    )

    general_counts[split] = count
    print(f"{split}: {count}")


# ============================================================
# COPY ORCHARD DATASET
# ============================================================

print("\n========== COPYING ORCHARD DATASET ==========")

orchard_counts = {}

for split in ["train", "valid", "test"]:

    repeat = ORCHARD_TRAIN_REPEAT if split == "train" else 1

    count = copy_split(
        ORCHARD,
        OUTPUT,
        split,
        repeat=repeat,
        prefix="orchard_"
    )

    orchard_counts[split] = count

    print(f"{split}: {count} "
          f"(repeat={repeat})")


# ============================================================
# CREATE YAML
# ============================================================

yaml_content = """train: ./train/images
val: ./valid/images
test: ./test/images

nc: 1
names: ['Mango']
"""

yaml_path = OUTPUT / "data.yaml"
yaml_path.write_text(yaml_content)

# ============================================================
# FINAL COUNTS
# ============================================================

print("\n========== FINAL DATASET ==========")

total_images = 0
total_labels = 0

for split in ["train", "valid", "test"]:

    image_count = len(list((OUTPUT / split / "images").iterdir()))
    label_count = len(list((OUTPUT / split / "labels").iterdir()))

    total_images += image_count
    total_labels += label_count

    print(
        f"{split}: "
        f"{image_count} images | "
        f"{label_count} labels"
    )

print("-----------------------------------")
print(f"Total images : {total_images}")
print(f"Total labels : {total_labels}")
print(f"YAML         : {yaml_path}")
print("===================================")