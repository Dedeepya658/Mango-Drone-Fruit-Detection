from pathlib import Path
import cv2
import random

DATASET = Path("datasets/detection/train")
IMAGE_DIR = DATASET / "images"
LABEL_DIR = DATASET / "labels"

OUTPUT_DIR = Path("results/annotation_check")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

CLASS_NAMES = {
    0: "raw_mango",
    1: "ripe_mango"
}

images = list(IMAGE_DIR.glob("*.jpg"))

random.seed(42)
samples = random.sample(images, min(10, len(images)))

for image_path in samples:
    image = cv2.imread(str(image_path))

    if image is None:
        continue

    h, w = image.shape[:2]

    label_path = LABEL_DIR / f"{image_path.stem}.txt"

    if not label_path.exists():
        continue

    with open(label_path, "r") as f:
        lines = f.readlines()

    for line in lines:
        parts = line.strip().split()

        if len(parts) != 5:
            continue

        class_id, x, y, bw, bh = map(float, parts)

        class_id = int(class_id)

        x1 = int((x - bw / 2) * w)
        y1 = int((y - bh / 2) * h)
        x2 = int((x + bw / 2) * w)
        y2 = int((y + bh / 2) * h)

        cv2.rectangle(
            image,
            (x1, y1),
            (x2, y2),
            (255, 255, 255),
            2
        )

        label = CLASS_NAMES.get(class_id, str(class_id))

        cv2.putText(
            image,
            label,
            (x1, max(y1 - 10, 20)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            2
        )

    output_path = OUTPUT_DIR / image_path.name
    cv2.imwrite(str(output_path), image)

print(f"Created {len(samples)} annotation previews.")
print(f"Open: {OUTPUT_DIR}")