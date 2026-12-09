from pathlib import Path
import shutil


# ============================================================
# SOURCE DATASETS
# ============================================================

GENERAL = Path("./datasets/mango_detector")

ORCHARD = Path("./datasets/mango_orchad_v3")

OUTPUT = Path("./datasets/mango_detector_v4")


# ============================================================
# IMAGE EXTENSIONS
# ============================================================

IMAGE_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".webp"
}


# ============================================================
# CREATE OUTPUT DIRECTORIES
# ============================================================

for split in ["train", "valid", "test"]:

    (OUTPUT / split / "images").mkdir(
        parents=True,
        exist_ok=True
    )

    (OUTPUT / split / "labels").mkdir(
        parents=True,
        exist_ok=True
    )


# ============================================================
# COPY DATASET
# ============================================================

def copy_dataset(
    source_root,
    prefix,
    orchard_repeats=1
):

    total_images = 0
    total_labels = 0

    for split in ["train", "valid", "test"]:

        source_images = (
            source_root /
            split /
            "images"
        )

        source_labels = (
            source_root /
            split /
            "labels"
        )

        output_images = (
            OUTPUT /
            split /
            "images"
        )

        output_labels = (
            OUTPUT /
            split /
            "labels"
        )

        if not source_images.exists():

            print(
                f"WARNING: Missing {source_images}"
            )

            continue

        image_files = [
            p
            for p in source_images.iterdir()
            if p.is_file()
            and p.suffix.lower()
            in IMAGE_EXTENSIONS
        ]

        print(
            f"\n{prefix.upper()} {split}: "
            f"{len(image_files)} images"
        )

        for image_file in image_files:

            label_file = (
                source_labels /
                f"{image_file.stem}.txt"
            )

            if not label_file.exists():

                print(
                    f"WARNING: Missing label: "
                    f"{label_file.name}"
                )

                continue

            for repeat in range(
                orchard_repeats
            ):

                if orchard_repeats > 1:

                    new_stem = (
                        f"{prefix}_"
                        f"{repeat + 1}_"
                        f"{image_file.stem}"
                    )

                else:

                    new_stem = (
                        f"{prefix}_"
                        f"{image_file.stem}"
                    )

                new_image = (
                    output_images /
                    f"{new_stem}"
                    f"{image_file.suffix.lower()}"
                )

                new_label = (
                    output_labels /
                    f"{new_stem}.txt"
                )

                shutil.copy2(
                    image_file,
                    new_image
                )

                shutil.copy2(
                    label_file,
                    new_label
                )

                total_images += 1
                total_labels += 1

    return total_images, total_labels


# ============================================================
# COPY GENERAL DATASET
# ============================================================

print("\n========================================")
print("COPYING GENERAL MANGO DATASET")
print("========================================")

general_images, general_labels = copy_dataset(
    GENERAL,
    "general",
    orchard_repeats=1
)


# ============================================================
# COPY ORCHARD DATASET
# ============================================================

print("\n========================================")
print("COPYING ORCHARD DATASET")
print("========================================")

# Repeat orchard training images 5 times.
#
# This gives the orchard examples more influence during
# fine-tuning without throwing away the general dataset.
#
# Validation and test images are copied only once.

orchard_images = 0
orchard_labels = 0

for split in ["train", "valid", "test"]:

    repeats = 5 if split == "train" else 1

    img_count, label_count = copy_dataset(
        ORCHARD,
        "orchard",
        orchard_repeats=repeats
    )

    orchard_images += img_count
    orchard_labels += label_count


# ============================================================
# CREATE DATA YAML
# ============================================================

yaml_text = """train: ./train/images
val: ./valid/images
test: ./test/images

nc: 1
names: ['Mango']
"""

yaml_path = OUTPUT / "data.yaml"

yaml_path.write_text(
    yaml_text,
    encoding="utf-8"
)


# ============================================================
# FINAL COUNTS
# ============================================================

print("\n========================================")
print("V4 DATASET CREATED")
print("========================================")

for split in ["train", "valid", "test"]:

    image_count = len([
        p
        for p in (
            OUTPUT /
            split /
            "images"
        ).iterdir()
        if p.is_file()
        and p.suffix.lower()
        in IMAGE_EXTENSIONS
    ])

    label_count = len([
        p
        for p in (
            OUTPUT /
            split /
            "labels"
        ).iterdir()
        if p.is_file()
        and p.suffix.lower() == ".txt"
    ])

    print(
        f"{split}: "
        f"{image_count} images | "
        f"{label_count} labels"
    )


print("\nYAML:")
print(yaml_path)

print("\nV4 dataset is ready.")