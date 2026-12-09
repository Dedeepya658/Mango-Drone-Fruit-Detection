from ultralytics import YOLO
import cv2
import csv
from pathlib import Path


# ==========================================
# MODEL PATHS
# ==========================================

DETECTOR_MODEL = "./runs/detect/results/mango_detector/mango_unified_test/weights/best.pt"

RIPENESS_MODEL = "./runs/classify/results/ripeness/mango_ripeness_test/weights/best.pt"

ORCHARD_DIR = Path("./datasets/orchard/Tree")

OUTPUT_DIR = Path("./results/batch_inference")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

CSV_PATH = OUTPUT_DIR / "mango_predictions.csv"


# ==========================================
# RIPENESS CLASSES
# ==========================================

RIPENESS_CLASSES = {
    0: "Stage 0 - Unripe",
    1: "Stage 1 - Early Ripe",
    2: "Stage 2 - Partially Ripe",
    3: "Stage 3 - Ripe"
}


# ==========================================
# LOAD MODELS
# ==========================================

print("Loading mango detector...")
detector = YOLO(DETECTOR_MODEL)

print("Loading ripeness classifier...")
classifier = YOLO(RIPENESS_MODEL)

print("Models loaded successfully.")
print()


# ==========================================
# GET ALL ORCHARD IMAGES
# ==========================================

image_files = sorted(
    list(ORCHARD_DIR.glob("*.jpg")) +
    list(ORCHARD_DIR.glob("*.jpeg")) +
    list(ORCHARD_DIR.glob("*.png"))
)

print(f"Found {len(image_files)} orchard images.")
print()


# ==========================================
# CREATE CSV
# ==========================================

CSV_PATH.parent.mkdir(parents=True, exist_ok=True)

with open(CSV_PATH, "w", newline="", encoding="utf-8") as csv_file:

    writer = csv.writer(csv_file)

    writer.writerow([
        "image",
        "mango_id",
        "x_center",
        "y_center",
        "width",
        "height",
        "detection_confidence",
        "ripeness_stage",
        "ripeness_confidence"
    ])


    # ======================================
    # PROCESS ALL 200 IMAGES
    # ======================================

    total_mangoes = 0

    for image_number, image_path in enumerate(image_files, start=1):

        print(
            f"[{image_number}/{len(image_files)}] "
            f"{image_path.name}"
        )

        image = cv2.imread(str(image_path))

        if image is None:
            print("  Could not read image.")
            continue

        image_height, image_width = image.shape[:2]

        # ----------------------------------
        # DETECT MANGOES
        # ----------------------------------

        detection_results = detector.predict(
            source=image,
            imgsz=640,
            conf=0.25,
            verbose=False
        )

        detection_result = detection_results[0]

        mango_id = 0

        # ----------------------------------
        # PROCESS EACH MANGO
        # ----------------------------------

        for box in detection_result.boxes:

            x1, y1, x2, y2 = (
                box.xyxy[0]
                .cpu()
                .numpy()
                .astype(int)
            )

            detection_confidence = float(box.conf[0])

            # Keep coordinates inside image
            x1 = max(0, min(x1, image_width - 1))
            y1 = max(0, min(y1, image_height - 1))
            x2 = max(0, min(x2, image_width - 1))
            y2 = max(0, min(y2, image_height - 1))

            if x2 <= x1 or y2 <= y1:
                continue

            # --------------------------------
            # CROP MANGO
            # --------------------------------

            mango_crop = image[y1:y2, x1:x2]

            if mango_crop.size == 0:
                continue

            # --------------------------------
            # RIPENESS CLASSIFICATION
            # --------------------------------

            classification_results = classifier.predict(
                source=mango_crop,
                imgsz=224,
                verbose=False
            )

            classification_result = classification_results[0]

            class_id = int(
                classification_result.probs.top1
            )

            ripeness_confidence = float(
                classification_result.probs.top1conf
            )

            ripeness_stage = RIPENESS_CLASSES[class_id]

            # --------------------------------
            # NORMALIZED LOCATION
            # --------------------------------

            x_center = ((x1 + x2) / 2) / image_width
            y_center = ((y1 + y2) / 2) / image_height

            width = (x2 - x1) / image_width
            height = (y2 - y1) / image_height

            mango_id += 1
            total_mangoes += 1

            # --------------------------------
            # WRITE CSV
            # --------------------------------

            writer.writerow([
                image_path.name,
                mango_id,
                round(x_center, 4),
                round(y_center, 4),
                round(width, 4),
                round(height, 4),
                round(detection_confidence, 4),
                ripeness_stage,
                round(ripeness_confidence, 4)
            ])

            # --------------------------------
            # DRAW RESULT
            # --------------------------------

            label = (
                f"M{mango_id} | "
                f"{ripeness_stage} | "
                f"{ripeness_confidence:.2f}"
            )

            cv2.rectangle(
                image,
                (x1, y1),
                (x2, y2),
                (0, 255, 0),
                2
            )

            cv2.putText(
                image,
                label,
                (x1, max(y1 - 8, 20)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (0, 255, 0),
                1
            )

        # ----------------------------------
        # SAVE ANNOTATED IMAGE
        # ----------------------------------

        output_image = OUTPUT_DIR / image_path.name

        cv2.imwrite(
            str(output_image),
            image
        )


# ==========================================
# FINAL SUMMARY
# ==========================================

print()
print("=" * 50)
print("BATCH INFERENCE COMPLETE")
print("=" * 50)

print(f"Images processed : {len(image_files)}")
print(f"Mangoes detected : {total_mangoes}")
print(f"CSV saved        : {CSV_PATH}")
print(f"Images saved     : {OUTPUT_DIR}")