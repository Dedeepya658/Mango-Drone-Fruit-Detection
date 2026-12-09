from ultralytics import YOLO
import cv2
import numpy as np
from pathlib import Path


# ============================================================
# MODEL PATHS
# ============================================================

DETECTOR_MODEL = (
    r"./runs/detect/results/mango_detector"
    r"/mango_unified_test/weights/best.pt"
)

RIPENESS_MODEL = (
    r"./runs/classify/results/ripeness"
    r"/mango_ripeness_test/weights/best.pt"
)

IMAGE_PATH = r"./datasets/orchard/Tree/Tree2 (7).jpg"

OUTPUT_DIR = Path("./results/integration")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_PATH = OUTPUT_DIR / "tiled_integrated_result.jpg"


# ============================================================
# SETTINGS
# ============================================================

DETECTION_CONF = 0.15
NMS_IOU = 0.45

# Tile overlap
OVERLAP = 0.20

# Detection image size
DETECT_IMGSZ = 960

# Classification image size
CLASSIFY_IMGSZ = 224


# ============================================================
# RIPENESS CLASSES
# ============================================================

RIPENESS_CLASSES = {
    0: "Unripe",
    1: "Early Ripe",
    2: "Partially Ripe",
    3: "Ripe",
}


# ============================================================
# LOAD MODELS
# ============================================================

print("=" * 60)
print("MANGO DETECTION + RIPENESS ANALYSIS")
print("=" * 60)

print("Loading mango detector...")
detector = YOLO(DETECTOR_MODEL)

print("Loading ripeness classifier...")
classifier = YOLO(RIPENESS_MODEL)

print("Models loaded successfully.")


# ============================================================
# LOAD IMAGE
# ============================================================

image = cv2.imread(IMAGE_PATH)

if image is None:
    raise FileNotFoundError(
        f"Could not load image: {IMAGE_PATH}"
    )

original = image.copy()

height, width = image.shape[:2]

print(f"Image size: {width} x {height}")


# ============================================================
# CREATE 2x2 TILES
# ============================================================

half_w = width // 2
half_h = height // 2

tile_w = int(half_w * (1 + OVERLAP))
tile_h = int(half_h * (1 + OVERLAP))

tile_positions = [
    (0, 0),
    (max(0, width - tile_w), 0),
    (0, max(0, height - tile_h)),
    (
        max(0, width - tile_w),
        max(0, height - tile_h)
    ),
]


# ============================================================
# DETECT MANGOES IN EACH TILE
# ============================================================

all_boxes = []
all_scores = []

print()
print("Running tiled detection...")

for tile_number, (tx, ty) in enumerate(tile_positions, start=1):

    x_end = min(width, tx + tile_w)
    y_end = min(height, ty + tile_h)

    tile = original[ty:y_end, tx:x_end]

    print(
        f"Tile {tile_number}: "
        f"x={tx}:{x_end}, y={ty}:{y_end}"
    )

    results = detector.predict(
        source=tile,
        imgsz=DETECT_IMGSZ,
        conf=DETECTION_CONF,
        iou=NMS_IOU,
        verbose=False
    )

    result = results[0]

    for box in result.boxes:

        coords = (
            box.xyxy[0]
            .cpu()
            .numpy()
            .astype(int)
        )

        x1, y1, x2, y2 = coords

        confidence = float(box.conf[0])

        # Convert tile coordinates
        # into original image coordinates
        x1 += tx
        x2 += tx
        y1 += ty
        y2 += ty

        # Keep inside original image
        x1 = max(0, min(x1, width - 1))
        y1 = max(0, min(y1, height - 1))
        x2 = max(0, min(x2, width - 1))
        y2 = max(0, min(y2, height - 1))

        if x2 <= x1 or y2 <= y1:
            continue

        all_boxes.append(
            [x1, y1, x2, y2]
        )

        all_scores.append(confidence)


print()
print(f"Raw tiled detections: {len(all_boxes)}")


# ============================================================
# GLOBAL NMS
# ============================================================

if len(all_boxes) == 0:
    print("No mangoes detected.")
    raise SystemExit


# Convert xyxy -> xywh
nms_boxes = []

for x1, y1, x2, y2 in all_boxes:

    nms_boxes.append(
        [
            int(x1),
            int(y1),
            int(x2 - x1),
            int(y2 - y1)
        ]
    )


indices = cv2.dnn.NMSBoxes(
    nms_boxes,
    all_scores,
    DETECTION_CONF,
    NMS_IOU
)


if len(indices) == 0:
    print("No detections remained after NMS.")
    raise SystemExit


indices = np.array(indices).reshape(-1)

final_boxes = [
    all_boxes[int(i)]
    for i in indices
]

final_scores = [
    all_scores[int(i)]
    for i in indices
]


print(
    f"Final detections after duplicate removal: "
    f"{len(final_boxes)}"
)


# ============================================================
# LABEL COLLISION HANDLING
# ============================================================

occupied_label_boxes = []


def rectangles_overlap(a, b, padding=5):

    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b

    return not (
        ax2 + padding < bx1
        or bx2 + padding < ax1
        or ay2 + padding < by1
        or by2 + padding < ay1
    )


def find_label_position(
    x1,
    y1,
    x2,
    y2,
    label_width,
    label_height
):

    candidates = [

        # Above
        (
            x1,
            y1 - label_height - 5
        ),

        # Below
        (
            x1,
            y2 + 5
        ),

        # Right
        (
            x2 + 5,
            y1
        ),

        # Left
        (
            x1 - label_width - 5,
            y1
        ),

        # Above-right
        (
            x2 - label_width,
            y1 - label_height - 5
        ),

        # Below-right
        (
            x2 - label_width,
            y2 + 5
        ),
    ]

    for px, py in candidates:

        px = max(
            0,
            min(px, width - label_width - 1)
        )

        py = max(
            label_height + 1,
            min(py, height - 1)
        )

        rect = (
            px,
            py - label_height,
            px + label_width,
            py
        )

        collision = False

        for occupied in occupied_label_boxes:

            if rectangles_overlap(
                rect,
                occupied,
                padding=3
            ):
                collision = True
                break

        if not collision:

            occupied_label_boxes.append(rect)

            return px, py

    # Fallback
    px = max(0, min(x1, width - label_width - 1))
    py = max(label_height + 1, y1)

    rect = (
        px,
        py - label_height,
        px + label_width,
        py
    )

    occupied_label_boxes.append(rect)

    return px, py


# ============================================================
# PROCESS EACH FINAL MANGO
# ============================================================

harvest_count = 0
wait_count = 0

results_data = []

print()
print("=" * 60)
print("RIPENESS ANALYSIS")
print("=" * 60)


for mango_number, (
    box,
    detection_conf
) in enumerate(
    zip(final_boxes, final_scores),
    start=1
):

    x1, y1, x2, y2 = box

    # --------------------------------------------------------
    # Crop mango
    # --------------------------------------------------------

    mango_crop = original[
        y1:y2,
        x1:x2
    ]

    if mango_crop.size == 0:
        continue

    # --------------------------------------------------------
    # Ripeness classification
    # --------------------------------------------------------

    classification_results = classifier.predict(
        source=mango_crop,
        imgsz=CLASSIFY_IMGSZ,
        verbose=False
    )

    classification = classification_results[0]

    class_id = int(
        classification.probs.top1
    )

    ripeness_conf = float(
        classification.probs.top1conf
    )

    ripeness = RIPENESS_CLASSES.get(
        class_id,
        "Unknown"
    )

    # --------------------------------------------------------
    # Harvest decision
    # --------------------------------------------------------

    if class_id == 3:

        decision = "HARVEST"
        harvest_count += 1

    else:

        decision = "WAIT"
        wait_count += 1

    # --------------------------------------------------------
    # Store result
    # --------------------------------------------------------

    results_data.append(
        {
            "number": mango_number,
            "box": (x1, y1, x2, y2),
            "detection_conf": detection_conf,
            "ripeness": ripeness,
            "ripeness_conf": ripeness_conf,
            "decision": decision,
        }
    )

    print(
        f"Mango {mango_number}: "
        f"{ripeness} | "
        f"{decision} | "
        f"ripeness={ripeness_conf:.2f} | "
        f"detection={detection_conf:.2f}"
    )


# ============================================================
# DRAW RESULTS
# ============================================================

output = original.copy()


for item in results_data:

    x1, y1, x2, y2 = item["box"]

    decision = item["decision"]
    ripeness = item["ripeness"]
    ripeness_conf = item["ripeness_conf"]

    # --------------------------------------------------------
    # Box color
    # --------------------------------------------------------

    if decision == "HARVEST":

        box_color = (0, 255, 0)

    else:

        box_color = (0, 165, 255)

    # --------------------------------------------------------
    # Draw bounding box
    # --------------------------------------------------------

    cv2.rectangle(
        output,
        (x1, y1),
        (x2, y2),
        box_color,
        3
    )

    # --------------------------------------------------------
    # Compact label
    # --------------------------------------------------------

    label = (
        f"{decision} | "
        f"{ripeness} "
        f"{ripeness_conf:.2f}"
    )

    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.48
    thickness = 2

    (
        label_width,
        label_height
    ), baseline = cv2.getTextSize(
        label,
        font,
        font_scale,
        thickness
    )

    # --------------------------------------------------------
    # Find non-colliding position
    # --------------------------------------------------------

    text_x, text_y = find_label_position(
        x1,
        y1,
        x2,
        y2,
        label_width + 8,
        label_height + baseline + 8
    )

    # --------------------------------------------------------
    # Background rectangle
    # --------------------------------------------------------

    bg_x1 = text_x - 4
    bg_y1 = text_y - label_height - 5

    bg_x2 = text_x + label_width + 4
    bg_y2 = text_y + baseline + 3

    cv2.rectangle(
        output,
        (bg_x1, bg_y1),
        (bg_x2, bg_y2),
        (0, 0, 0),
        -1
    )

    # --------------------------------------------------------
    # Text
    # --------------------------------------------------------

    cv2.putText(
        output,
        label,
        (text_x, text_y),
        font,
        font_scale,
        box_color,
        thickness,
        cv2.LINE_AA
    )


# ============================================================
# SUMMARY
# ============================================================

summary = (
    f"Detected: {len(results_data)} | "
    f"Harvest: {harvest_count} | "
    f"Wait: {wait_count}"
)

cv2.rectangle(
    output,
    (10, 10),
    (650, 55),
    (0, 0, 0),
    -1
)

cv2.putText(
    output,
    summary,
    (20, 42),
    cv2.FONT_HERSHEY_SIMPLEX,
    0.8,
    (255, 255, 255),
    2,
    cv2.LINE_AA
)


# ============================================================
# SAVE
# ============================================================

cv2.imwrite(
    str(OUTPUT_PATH),
    output
)


print()
print("=" * 60)
print("FINAL RESULT")
print("=" * 60)
print(f"Total mangoes detected : {len(results_data)}")
print(f"Harvest candidates     : {harvest_count}")
print(f"Waiting / not ready    : {wait_count}")
print()
print(f"Result saved to:")
print(OUTPUT_PATH)