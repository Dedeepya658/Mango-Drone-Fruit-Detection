from pathlib import Path
import shutil


# ============================================================
# SOURCE DATASETS
# ============================================================

BASE_DATASET = Path(
    "./datasets/mango_detector"
)

ORCHARD_DATASET = Path(
    "./datasets/orchard_yolo"
)

# ============================================================
# NEW DATASET
# ============================================================

OUTPUT_DATASET = Path(
    "./datasets/mango_detector_v2"
)


# ============================================================
# CREATE DIRECTORIES
# ============================================================

for split in ["train", "valid", "test"]:

    (OUTPUT_DATASET / split / "images").mkdir(
        parents=True,
        exist_ok=True
    )

    (OUTPUT_DATASET / split / "labels").mkdir(
        parents=True,
        exist_ok=True
    )


# ============================================================
# COPY FUNCTION
# ============================================================

def copy_dataset(
    source,
    destination,
    prefix
):

    images = list(
        (source / "images").glob("*")
    )

    labels = list(
        (source / "labels").glob("*.txt")
    )

    copied_images = 0
    copied_labels = 0

    for image in images:

        if image.suffix.lower() not in [
            ".jpg",
            ".jpeg",
            ".png"
        ]:
            continue

        new_name = (
            prefix
            + "_"
            + image.name
        )

        shutil.copy2(
            image,
            destination / "images" / new_name
        )

        copied_images += 1

    for label in labels:

        new_name = (
            prefix
            + "_"
            + label.name
        )

        shutil.copy2(
            label,
            destination / "labels" / new_name
        )

        copied_labels += 1

    return copied_images, copied_labels


# ============================================================
# COPY EXISTING MANGO DATASET
# ============================================================

print("=" * 70)
print("PREPARING MANGO DETECTOR V2")
print("=" * 70)

print()
print("Copying existing mango detector dataset...")


total_images = 0
total_labels = 0


for split in [
    "train",
    "valid",
    "test"
]:

    images, labels = copy_dataset(
        BASE_DATASET / split,
        OUTPUT_DATASET / split,
        "general"
    )

    print(
        f"{split}: "
        f"{images} images, "
        f"{labels} labels"
    )

    total_images += images
    total_labels += labels


# ============================================================
# COPY ORCHARD DATASET
# ============================================================

print()
print("Copying orchard-domain dataset...")


for split in [
    "train",
    "valid",
    "test"
]:

    images, labels = copy_dataset(
        ORCHARD_DATASET / split,
        OUTPUT_DATASET / split,
        "orchard"
    )

    print(
        f"{split}: "
        f"{images} images, "
        f"{labels} labels"
    )

    total_images += images
    total_labels += labels


# ============================================================
# CREATE DATA YAML
# ============================================================

yaml_content = """train: ./train/images
val: ./valid/images
test: ./test/images

nc: 1
names: ['Mango']
"""


yaml_path = (
    OUTPUT_DATASET /
    "data.yaml"
)


with open(
    yaml_path,
    "w",
    encoding="utf-8"
) as file:

    file.write(
        yaml_content
    )


# ============================================================
# VERIFY
# ============================================================

print()
print("=" * 70)
print("DATASET V2 CREATED")
print("=" * 70)

for split in [
    "train",
    "valid",
    "test"
]:

    image_count = len(
        list(
            (
                OUTPUT_DATASET
                / split
                / "images"
            ).glob("*")
        )
    )

    label_count = len(
        list(
            (
                OUTPUT_DATASET
                / split
                / "labels"
            ).glob("*.txt")
        )
    )

    print(
        f"{split}: "
        f"{image_count} images | "
        f"{label_count} labels"
    )

print()
print(
    f"Total images: {total_images}"
)

print(
    f"Total labels: {total_labels}"
)

print()
print(
    f"YAML: {yaml_path}"
)