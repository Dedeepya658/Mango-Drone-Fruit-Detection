import cv2
from pathlib import Path


# ============================================================
# PATHS
# ============================================================

DATASET_DIR = Path(
    "./datasets/orchard_yolo"
)

OUTPUT_DIR = Path(
    "./datasets/orchard_ripeness_manual"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ============================================================
# RIPENESS FOLDERS
# ============================================================

STAGE_DIRS = {
    "0": OUTPUT_DIR / "Stage_0",
    "1": OUTPUT_DIR / "Stage_1",
    "2": OUTPUT_DIR / "Stage_2",
    "3": OUTPUT_DIR / "Stage_3"
}

for directory in STAGE_DIRS.values():
    directory.mkdir(
        parents=True,
        exist_ok=True
    )


# ============================================================
# SETTINGS
# ============================================================

# Increase this if mango crops are too small.
CROP_SCALE = 4.0

IMAGE_EXTENSIONS = [
    ".jpg",
    ".jpeg",
    ".png"
]


# ============================================================
# FIND ALL ORCHARD IMAGES
# ============================================================

image_label_pairs = []

for split in ["train", "valid", "test"]:

    image_dir = DATASET_DIR / split / "images"
    label_dir = DATASET_DIR / split / "labels"

    if not image_dir.exists():
        continue

    for image_path in sorted(image_dir.iterdir()):

        if image_path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue

        label_path = (
            label_dir
            / f"{image_path.stem}.txt"
        )

        if label_path.exists():
            image_label_pairs.append(
                (
                    image_path,
                    label_path
                )
            )


# ============================================================
# CHECK DATASET
# ============================================================

print("=" * 65)
print("ORCHARD RIPENESS LABELING TOOL")
print("=" * 65)

print(
    f"Annotated orchard images found : "
    f"{len(image_label_pairs)}"
)

print()
print("Keyboard controls:")
print()
print("  0 = Stage 0 - Unripe")
print("  1 = Stage 1 - Early Ripe")
print("  2 = Stage 2 - Partially Ripe")
print("  3 = Stage 3 - Ripe")
print("  S = Skip this mango")
print("  Q = Quit")
print()
print("Look at the actual mango crop before choosing.")
print("=" * 65)


# ============================================================
# LABELING
# ============================================================

total_mangoes = 0
labeled_mangoes = 0
skipped_mangoes = 0


for image_number, (
    image_path,
    label_path
) in enumerate(
    image_label_pairs,
    start=1
):

    image = cv2.imread(
        str(image_path)
    )

    if image is None:
        continue

    height, width = image.shape[:2]


    # --------------------------------------------------------
    # READ YOLO LABELS
    # --------------------------------------------------------

    with open(
        label_path,
        "r",
        encoding="utf-8"
    ) as file:

        labels = [
            line.strip()
            for line in file
            if line.strip()
        ]


    # --------------------------------------------------------
    # PROCESS EACH MANGO
    # --------------------------------------------------------

    for mango_index, line in enumerate(
        labels,
        start=1
    ):

        parts = line.split()

        if len(parts) != 5:
            continue

        class_id = int(parts[0])

        x_center = float(parts[1])
        y_center = float(parts[2])
        box_width = float(parts[3])
        box_height = float(parts[4])


        # ----------------------------------------------------
        # CONVERT YOLO COORDINATES TO PIXELS
        # ----------------------------------------------------

        center_x = int(
            x_center * width
        )

        center_y = int(
            y_center * height
        )

        box_w = int(
            box_width * width
        )

        box_h = int(
            box_height * height
        )


        # ----------------------------------------------------
        # EXPAND CROP
        # ----------------------------------------------------

        crop_w = max(
            int(box_w * CROP_SCALE),
            80
        )

        crop_h = max(
            int(box_h * CROP_SCALE),
            80
        )

        x1 = max(
            center_x - crop_w // 2,
            0
        )

        y1 = max(
            center_y - crop_h // 2,
            0
        )

        x2 = min(
            center_x + crop_w // 2,
            width
        )

        y2 = min(
            center_y + crop_h // 2,
            height
        )


        crop = image[
            y1:y2,
            x1:x2
        ]


        if crop.size == 0:
            continue


        # ----------------------------------------------------
        # RESIZE CROP FOR EASIER LABELING
        # ----------------------------------------------------

        display_size = 500

        crop_display = cv2.resize(
            crop,
            (
                display_size,
                display_size
            ),
            interpolation=cv2.INTER_CUBIC
        )


        # ----------------------------------------------------
        # ADD INFORMATION TO DISPLAY
        # ----------------------------------------------------

        display = crop_display.copy()

        total_mangoes += 1

        text1 = (
            f"Image {image_number}/"
            f"{len(image_label_pairs)}"
        )

        text2 = (
            f"Mango {mango_index} | "
            f"Total labeled: {labeled_mangoes}"
        )

        cv2.putText(
            display,
            text1,
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2
        )

        cv2.putText(
            display,
            text2,
            (10, 60),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            2
        )


        # ----------------------------------------------------
        # SHOW CROP
        # ----------------------------------------------------

        window_title = (
            "Mango Ripeness Labeler"
        )

        cv2.imshow(
            window_title,
            display
        )


        print()
        print(
            f"Image: {image_path.name}"
        )

        print(
            f"Mango: {mango_index}"
        )

        print(
            "Choose: "
            "0=Unripe | "
            "1=Early Ripe | "
            "2=Partially Ripe | "
            "3=Ripe | "
            "S=Skip | "
            "Q=Quit"
        )


        # ----------------------------------------------------
        # WAIT FOR KEY
        # ----------------------------------------------------

        key = cv2.waitKey(0) & 0xFF


        # ----------------------------------------------------
        # QUIT
        # ----------------------------------------------------

        if key == ord("q"):

            cv2.destroyAllWindows()

            print()
            print("=" * 65)
            print("LABELING STOPPED")
            print("=" * 65)

            print(
                f"Mangoes labeled : "
                f"{labeled_mangoes}"
            )

            print(
                f"Mangoes skipped : "
                f"{skipped_mangoes}"
            )

            print(
                f"Saved in        : "
                f"{OUTPUT_DIR}"
            )

            exit()


        # ----------------------------------------------------
        # SKIP
        # ----------------------------------------------------

        if key == ord("s"):

            skipped_mangoes += 1

            print(
                "Skipped."
            )

            continue


        # ----------------------------------------------------
        # STAGE 0
        # ----------------------------------------------------

        if key == ord("0"):

            stage_dir = STAGE_DIRS["0"]


        # ----------------------------------------------------
        # STAGE 1
        # ----------------------------------------------------

        elif key == ord("1"):

            stage_dir = STAGE_DIRS["1"]


        # ----------------------------------------------------
        # STAGE 2
        # ----------------------------------------------------

        elif key == ord("2"):

            stage_dir = STAGE_DIRS["2"]


        # ----------------------------------------------------
        # STAGE 3
        # ----------------------------------------------------

        elif key == ord("3"):

            stage_dir = STAGE_DIRS["3"]


        else:

            print(
                "Invalid key. "
                "Use 0, 1, 2, 3, S or Q."
            )

            continue


        # ----------------------------------------------------
        # SAVE CROP
        # ----------------------------------------------------

        output_filename = (
            f"{image_path.stem}"
            f"_mango_{mango_index}.jpg"
        )

        output_path = (
            stage_dir
            / output_filename
        )

        cv2.imwrite(
            str(output_path),
            crop
        )

        labeled_mangoes += 1

        print(
            f"Saved as: {stage_dir.name}"
        )


# ============================================================
# FINISHED
# ============================================================

cv2.destroyAllWindows()


print()
print("=" * 65)
print("LABELING COMPLETE")
print("=" * 65)

print(
    f"Total mangoes processed : "
    f"{total_mangoes}"
)

print(
    f"Mangoes labeled         : "
    f"{labeled_mangoes}"
)

print(
    f"Mangoes skipped         : "
    f"{skipped_mangoes}"
)

print()
print("Dataset created at:")

print(
    OUTPUT_DIR
)

print()
print("Folders:")
print("  Stage_0")
print("  Stage_1")
print("  Stage_2")
print("  Stage_3")