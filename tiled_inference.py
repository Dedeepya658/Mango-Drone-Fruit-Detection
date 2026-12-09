from ultralytics import YOLO
import cv2
import numpy as np
from pathlib import Path
import supervision as sv


# ============================================================
# PATHS
# ============================================================

MODEL_PATH = r"./runs/detect/results/mango_detector/mango_unified_test/weights/best.pt"

IMAGE_PATH = r"./datasets/orchard/Tree/Tree2 (7).jpg"

OUTPUT_DIR = Path("./results/tiled_detection")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_PATH = OUTPUT_DIR / "tiled_result.jpg"


# ============================================================
# SETTINGS
# ============================================================

TILE_SIZE = 640
OVERLAP = 0.30

CONFIDENCE = 0.20
IOU_THRESHOLD = 0.50

IMAGE_SIZE = 640


# ============================================================
# LOAD MODEL
# ============================================================

print("Loading mango detector...")

model = YOLO(MODEL_PATH)

print("Model loaded successfully.")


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
# CALCULATE TILE STEP
# ============================================================

step = int(TILE_SIZE * (1 - OVERLAP))

print(f"Tile size: {TILE_SIZE}")
print(f"Overlap: {OVERLAP}")
print(f"Step: {step}")


# ============================================================
# STORE DETECTIONS
# ============================================================

all_xyxy = []
all_confidence = []
all_class_id = []


# ============================================================
# TILE DETECTION
# ============================================================

tile_number = 0

for y in range(0, height, step):

    for x in range(0, width, step):

        x2 = min(x + TILE_SIZE, width)
        y2 = min(y + TILE_SIZE, height)

        tile = image[y:y2, x:x2]

        if tile.size == 0:
            continue

        tile_number += 1

        print(
            f"Processing tile {tile_number}: "
            f"x={x}:{x2}, y={y}:{y2}"
        )

        results = model.predict(
            source=tile,
            imgsz=IMAGE_SIZE,
            conf=CONFIDENCE,
            iou=IOU_THRESHOLD,
            verbose=False
        )

        result = results[0]

        if result.boxes is None:
            continue

        for box in result.boxes:

            tx1, ty1, tx2, ty2 = (
                box.xyxy[0]
                .cpu()
                .numpy()
            )

            confidence = float(
                box.conf[0]
            )

            class_id = int(
                box.cls[0]
            )

            # Convert tile coordinates
            # to original image coordinates

            ox1 = tx1 + x
            oy1 = ty1 + y
            ox2 = tx2 + x
            oy2 = ty2 + y

            all_xyxy.append(
                [ox1, oy1, ox2, oy2]
            )

            all_confidence.append(
                confidence
            )

            all_class_id.append(
                class_id
            )


# ============================================================
# CHECK DETECTIONS
# ============================================================

print()
print(f"Raw detections from tiles: {len(all_xyxy)}")


if len(all_xyxy) == 0:

    print("No mangoes detected.")

    cv2.imwrite(
        str(OUTPUT_PATH),
        original
    )

    raise SystemExit


# ============================================================
# MERGE DUPLICATE DETECTIONS
# ============================================================

detections = sv.Detections(
    xyxy=np.array(all_xyxy, dtype=np.float32),
    confidence=np.array(all_confidence, dtype=np.float32),
    class_id=np.array(all_class_id, dtype=np.float32)
)


# Non-Maximum Suppression
#
# This removes duplicate detections caused
# by overlapping tiles.

detections = detections.with_nms(
    class_agnostic=True,
    threshold=0.50
)


print(
    f"Detections after duplicate removal: "
    f"{len(detections)}"
)


# ============================================================
# DRAW RESULTS
# ============================================================

output = original.copy()

for i in range(len(detections)):

    x1, y1, x2, y2 = (
        detections.xyxy[i]
        .astype(int)
    )

    confidence = float(
        detections.confidence[i]
    )

    # Keep coordinates inside image

    x1 = max(0, min(x1, width - 1))
    y1 = max(0, min(y1, height - 1))

    x2 = max(0, min(x2, width - 1))
    y2 = max(0, min(y2, height - 1))

    # Draw bounding box

    cv2.rectangle(
        output,
        (x1, y1),
        (x2, y2),
        (0, 255, 0),
        2
    )

    # Simple label

    label = f"Mango {confidence:.2f}"

    # Label background

    (tw, th), _ = cv2.getTextSize(
        label,
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        2
    )

    label_y = max(y1 - 8, th + 5)

    cv2.rectangle(
        output,
        (x1, label_y - th - 5),
        (x1 + tw + 6, label_y + 2),
        (0, 255, 0),
        -1
    )

    cv2.putText(
        output,
        label,
        (x1 + 3, label_y - 2),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (0, 0, 0),
        2
    )


# ============================================================
# SAVE
# ============================================================

cv2.imwrite(
    str(OUTPUT_PATH),
    output
)

print()
print(
    f"Final mango detections: "
    f"{len(detections)}"
)

print(
    f"Result saved to: {OUTPUT_PATH}"
)
