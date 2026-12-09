from ultralytics import YOLO
import cv2
from pathlib import Path


# =========================================================
# MODEL PATHS
# =========================================================

DETECTOR_MODEL = (
    r".\runs\detect\results\mango_detector"
    r"\mango_unified_test\weights\best.pt"
)

RIPENESS_MODEL = (
    r".\runs\classify\runs\classify\results"
    r"\mango_ripeness_test\weights\best.pt"
)


# =========================================================
# INPUT IMAGE
# =========================================================

IMAGE_PATH = (
    r".\datasets\orchard\Tree\Tree2 (7).jpg"
)


# =========================================================
# OUTPUT
# =========================================================

OUTPUT_DIR = Path(
    r".\results\integration"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

OUTPUT_IMAGE = (
    OUTPUT_DIR / "integrated_result.jpg"
)


# =========================================================
# RIPENESS CLASS NAMES
# =========================================================

RIPENESS_CLASSES = {
    0: "Stage 0 - Unripe",
    1: "Stage 1 - Early Ripe",
    2: "Stage 2 - Partially Ripe",
    3: "Stage 3 - Ripe"
}


# =========================================================
# LOAD MODELS
# =========================================================

print("=" * 70)
print("MANGO DETECTION + RIPENESS CLASSIFICATION")
print("=" * 70)

print()
print("Loading mango detector...")

detector = YOLO(
    DETECTOR_MODEL
)

print("Mango detector loaded.")

print()
print("Loading ripeness classifier...")

classifier = YOLO(
    RIPENESS_MODEL
)

print("Ripeness classifier loaded.")


# =========================================================
# LOAD IMAGE
# =========================================================

image = cv2.imread(
    IMAGE_PATH
)

if image is None:
    raise FileNotFoundError(
        f"Could not load image: {IMAGE_PATH}"
    )

height, width = image.shape[:2]

print()
print(f"Image size: {width} x {height}")
print(f"Processing: {IMAGE_PATH}")


# =========================================================
# MANGO DETECTION
# =========================================================

print()
print("Running mango detection...")

detection_results = detector.predict(
    source=image,
    imgsz=1280,
    conf=0.10,
    iou=0.50,
    verbose=False
)

result = detection_results[0]

print(
    f"Mango detections: {len(result.boxes)}"
)


# =========================================================
# PROCESS EACH DETECTED MANGO
# =========================================================

mango_count = 0

stage_counts = {
    "Stage 0 - Unripe": 0,
    "Stage 1 - Early Ripe": 0,
    "Stage 2 - Partially Ripe": 0,
    "Stage 3 - Ripe": 0
}


for box in result.boxes:

    # -----------------------------------------------------
    # GET BOUNDING BOX
    # -----------------------------------------------------

    x1, y1, x2, y2 = (
        box.xyxy[0]
        .cpu()
        .numpy()
        .astype(int)
    )

    detection_confidence = float(
        box.conf[0]
    )

    # -----------------------------------------------------
    # KEEP COORDINATES INSIDE IMAGE
    # -----------------------------------------------------

    x1 = max(
        0,
        min(x1, width - 1)
    )

    y1 = max(
        0,
        min(y1, height - 1)
    )

    x2 = max(
        0,
        min(x2, width - 1)
    )

    y2 = max(
        0,
        min(y2, height - 1)
    )

    if x2 <= x1 or y2 <= y1:
        continue


    # -----------------------------------------------------
    # CROP MANGO
    # -----------------------------------------------------

    mango_crop = image[
        y1:y2,
        x1:x2
    ]

    if mango_crop.size == 0:
        continue


    # -----------------------------------------------------
    # RIPENESS CLASSIFICATION
    # -----------------------------------------------------

    classification_results = classifier.predict(
        source=mango_crop,
        imgsz=224,
        verbose=False
    )

    classification = (
        classification_results[0]
    )

    class_id = int(
        classification.probs.top1
    )

    ripeness_confidence = float(
        classification.probs.top1conf
    )

    ripeness_stage = RIPENESS_CLASSES[
        class_id
    ]

    mango_count += 1

    stage_counts[
        ripeness_stage
    ] += 1


    # -----------------------------------------------------
    # HARVEST DECISION
    # -----------------------------------------------------

    if class_id == 3:

        harvest_status = "HARVEST"

    else:

        harvest_status = "NOT READY"


    # -----------------------------------------------------
    # PRINT RESULT
    # -----------------------------------------------------

    print(
        f"Mango {mango_count}: "
        f"{ripeness_stage} | "
        f"{harvest_status} | "
        f"Ripeness: {ripeness_confidence:.2f} | "
        f"Detection: {detection_confidence:.2f}"
    )


    # -----------------------------------------------------
    # DRAW BOUNDING BOX
    # -----------------------------------------------------

    cv2.rectangle(
        image,
        (x1, y1),
        (x2, y2),
        (0, 255, 0),
        3
    )


    # -----------------------------------------------------
    # DRAW SIMPLE LABEL
    # -----------------------------------------------------

    label = (
        f"M{mango_count} | "
        f"{ripeness_stage} | "
        f"{ripeness_confidence:.2f}"
    )

    # Make label background
    (text_width, text_height), baseline = (
        cv2.getTextSize(
            label,
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            2
        )
    )

    label_y = max(
        y1 - 10,
        text_height + 10
    )

    cv2.rectangle(
        image,
        (
            x1,
            label_y - text_height - 10
        ),
        (
            x1 + text_width + 10,
            label_y + baseline
        ),
        (0, 0, 0),
        -1
    )

    cv2.putText(
        image,
        label,
        (
            x1 + 5,
            label_y - 5
        ),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        2
    )


# =========================================================
# SAVE IMAGE
# =========================================================

cv2.imwrite(
    str(OUTPUT_IMAGE),
    image
)


# =========================================================
# SUMMARY
# =========================================================

print()
print("=" * 70)
print("INTEGRATION SUMMARY")
print("=" * 70)

print(
    f"Total mangoes detected : {mango_count}"
)

print()
print("Ripeness distribution:")

for stage, count in stage_counts.items():

    print(
        f"{stage}: {count}"
    )

print()
print(
    f"Ripe / harvest targets : "
    f"{stage_counts['Stage 3 - Ripe']}"
)

print(
    f"Not ready              : "
    f"{mango_count - stage_counts['Stage 3 - Ripe']}"
)

print()
print(
    f"Output saved to: {OUTPUT_IMAGE}"
)

print("=" * 70)
