from pathlib import Path
from ultralytics import YOLO
import cv2


# ============================================================
# CONFIGURATION
# ============================================================

DETECTOR_MODEL = (
    r".\runs\detect\results\mango_detector"
    r"\mango_unified_test\weights\best.pt"
)

RIPENESS_MODEL = (
    r".\runs\classify\runs\classify\results\mango_ripeness_test"
    r"\weights\best.pt"
)

IMAGE_PATH = r".\datasets\orchard\Tree\Tree2 (7).jpg"

OUTPUT_DIR = Path(r".\results\harvest_planning")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_IMAGE = OUTPUT_DIR / "harvest_plan.jpg"


# ============================================================
# RIPENESS CLASSES
# ============================================================

RIPENESS_CLASSES = {
    0: "Stage 0 - Unripe",
    1: "Stage 1 - Early Ripe",
    2: "Stage 2 - Partially Ripe",
    3: "Stage 3 - Ripe",
}


# ============================================================
# HARVEST RULE
# ============================================================

HARVEST_STAGE = 3


# ============================================================
# LOAD MODELS
# ============================================================

print("=" * 70)
print("MANGO HARVEST PLANNING")
print("=" * 70)

print("\nLoading mango detector...")
detector = YOLO(DETECTOR_MODEL)
print("Mango detector loaded.")

print("\nLoading ripeness classifier...")
classifier = YOLO(RIPENESS_MODEL)
print("Ripeness classifier loaded.")


# ============================================================
# LOAD IMAGE
# ============================================================

image = cv2.imread(IMAGE_PATH)

if image is None:
    raise FileNotFoundError(
        f"Could not load image: {IMAGE_PATH}"
    )

height, width = image.shape[:2]

print(f"\nImage size: {width} x {height}")
print(f"Processing: {IMAGE_PATH}")


# ============================================================
# MANGO DETECTION
# ============================================================

print("\nRunning mango detection...")

results = detector.predict(
    source=image,
    imgsz=1280,
    conf=0.25,
    iou=0.50,
    verbose=False
)

result = results[0]

print(f"Mango detections: {len(result.boxes)}")


# ============================================================
# HARVEST PLAN
# ============================================================

harvest_targets = []
not_ready = []

mango_id = 0


for box in result.boxes:

    x1, y1, x2, y2 = (
        box.xyxy[0]
        .cpu()
        .numpy()
        .astype(int)
    )

    detection_confidence = float(box.conf[0])

    # Keep coordinates inside image
    x1 = max(0, min(x1, width - 1))
    y1 = max(0, min(y1, height - 1))
    x2 = max(0, min(x2, width - 1))
    y2 = max(0, min(y2, height - 1))

    if x2 <= x1 or y2 <= y1:
        continue

    # --------------------------------------------------------
    # CROP MANGO
    # --------------------------------------------------------

    mango_crop = image[y1:y2, x1:x2]

    if mango_crop.size == 0:
        continue

    # --------------------------------------------------------
    # RIPENESS CLASSIFICATION
    # --------------------------------------------------------

    classification_results = classifier.predict(
        source=mango_crop,
        imgsz=224,
        verbose=False
    )

    classification = classification_results[0]

    class_id = int(classification.probs.top1)
    ripeness_confidence = float(
        classification.probs.top1conf
    )

    ripeness = RIPENESS_CLASSES[class_id]

    mango_id += 1

    # --------------------------------------------------------
    # CENTER LOCATION
    # --------------------------------------------------------

    center_x = int((x1 + x2) / 2)
    center_y = int((y1 + y2) / 2)

    # --------------------------------------------------------
    # HARVEST DECISION
    # --------------------------------------------------------

    if class_id == HARVEST_STAGE:

        decision = "HARVEST"
        priority = "HIGH"

        harvest_targets.append({
            "id": mango_id,
            "ripeness": ripeness,
            "ripeness_confidence": ripeness_confidence,
            "detection_confidence": detection_confidence,
            "bbox": (x1, y1, x2, y2),
            "center": (center_x, center_y),
            "priority": priority
        })

    else:

        decision = "NOT READY"
        priority = "LOW"

        not_ready.append(mango_id)

    # --------------------------------------------------------
    # PRINT RESULT
    # --------------------------------------------------------

    print(
        f"Mango {mango_id}: "
        f"{ripeness} | "
        f"{decision} | "
        f"Priority: {priority} | "
        f"Location: ({center_x}, {center_y})"
    )

    # --------------------------------------------------------
    # DRAW BOX
    # --------------------------------------------------------

    if decision == "HARVEST":

        box_color = (0, 255, 0)
        label = f"Mango {mango_id} | HARVEST"

    else:

        box_color = (0, 165, 255)
        label = f"Mango {mango_id} | {ripeness}"

    cv2.rectangle(
        image,
        (x1, y1),
        (x2, y2),
        box_color,
        3
    )

    # Label background
    text_y = max(y1 - 10, 25)

    cv2.putText(
        image,
        label,
        (x1, text_y),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        box_color,
        2
    )


# ============================================================
# HARVEST ORDER
# ============================================================

# Highest ripeness confidence first
harvest_targets.sort(
    key=lambda x: x["ripeness_confidence"],
    reverse=True
)


# ============================================================
# PRINT HARVEST PLAN
# ============================================================

print("\n" + "=" * 70)
print("HARVEST PLAN")
print("=" * 70)

print(
    f"Total mangoes detected : "
    f"{mango_id}"
)

print(
    f"Harvest targets        : "
    f"{len(harvest_targets)}"
)

print(
    f"Not ready              : "
    f"{len(not_ready)}"
)


print("\nHarvest order:")

if len(harvest_targets) == 0:

    print("No ripe mangoes available for harvesting.")

else:

    for order, mango in enumerate(
        harvest_targets,
        start=1
    ):

        print(
            f"\nPriority {order}"
        )

        print(
            f"  Mango ID           : "
            f"{mango['id']}"
        )

        print(
            f"  Ripeness           : "
            f"{mango['ripeness']}"
        )

        print(
            f"  Ripeness confidence: "
            f"{mango['ripeness_confidence']:.2f}"
        )

        print(
            f"  Detection confidence: "
            f"{mango['detection_confidence']:.2f}"
        )

        print(
            f"  Center location    : "
            f"{mango['center']}"
        )

        print(
            f"  Action             : "
            f"HARVEST"
        )


# ============================================================
# SAVE OUTPUT IMAGE
# ============================================================

cv2.imwrite(
    str(OUTPUT_IMAGE),
    image
)

print("\n" + "=" * 70)
print("HARVEST PLANNING COMPLETE")
print("=" * 70)

print(
    f"Output saved to: {OUTPUT_IMAGE}"
)