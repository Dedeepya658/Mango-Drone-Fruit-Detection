import math
import json
from pathlib import Path

import cv2
import numpy as np
import streamlit as st
from ultralytics import YOLO


st.set_page_config(
    page_title="AI Mango Drone Harvest System",
    page_icon="🚁",
    layout="wide"
)

# ============================================================
# MODEL PATHS
# ============================================================

DETECTOR_MODEL_PATH = Path("./runs/detect/colab_v8s/weights/best.pt")

RIPENESS_MODEL_PATH = Path(
    "./runs/classify/runs/classify/"
    "results/mango_ripeness_test/weights/best.pt"
)

SEGMENTATION_MODEL_PATH = Path(
    "./runs/segment/mango_seg_49/weights/best.pt"
)

OUTPUT_DIR = Path("./results/uploaded_orchard")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

RIPENESS_LABELS = {
    0: "Stage 0 - Unripe",
    1: "Stage 1 - Early Ripe",
    2: "Stage 2 - Partially Ripe",
    3: "Stage 3 - Ripe"
}

SHORT_STAGE = {
    "Stage 0 - Unripe": "S0",
    "Stage 1 - Early Ripe": "S1",
    "Stage 2 - Partially Ripe": "S2",
    "Stage 3 - Ripe": "S3"
}

# BGR colours used when drawing each ripeness stage.
STAGE_COLORS = {
    "Stage 0 - Unripe": (0, 160, 0),
    "Stage 1 - Early Ripe": (0, 200, 200),
    "Stage 2 - Partially Ripe": (0, 140, 255),
    "Stage 3 - Ripe": (0, 0, 255)
}


# ============================================================
# SETTINGS (fixed values tuned for orchard images; the sidebar
# controls were removed to keep the interface simple)
# ============================================================

CONF = 0.10                 # detector confidence threshold
USE_TILING = False          # tiled detection (only for tiny, far-away mangoes)
MULTI_SCALE = True          # run detector at 3 image sizes
IMGSZ = 960                 # used only if MULTI_SCALE is False
MAX_BOX_PERCENT = 5         # ignore boxes bigger than 5% of the image
MIN_BOX_PERCENT = 0.40      # ignore boxes smaller than 0.4% of the image
MIN_RIPENESS_CONF = 0.55    # classifier must be at least this sure
SCORE_THRESHOLD = 0.60      # harvest score needed to pick a mango
HARVEST_STAGE_2 = False     # only Stage 3 (Ripe) mangoes are harvested
DRONE_SPEED = 100.0         # simulated drone speed (pixels per second)
HARVEST_TIME = 10.0         # simulated time to pick one mango (seconds)

# Leaf rejection: real mango crops are brighter and have more bright,
# colourful pixels than dark leaf patches.
MIN_CROP_BRIGHTNESS = 100
MIN_BRIGHT_FRACTION = 0.15


# ============================================================
# LOAD MODELS
# ============================================================

@st.cache_resource
def load_models():
    detector = YOLO(str(DETECTOR_MODEL_PATH))
    ripeness_model = YOLO(str(RIPENESS_MODEL_PATH))

    segmenter = None
    if SEGMENTATION_MODEL_PATH.exists():
        segmenter = YOLO(str(SEGMENTATION_MODEL_PATH))

    return detector, ripeness_model, segmenter


# ============================================================
# HARVEST SCORE
# ============================================================

def calculate_harvest_score(ripeness_confidence, detection_confidence):
    score = ripeness_confidence * 0.7 + detection_confidence * 0.3

    if score >= 0.75:
        priority = "HIGH"
    elif score >= 0.50:
        priority = "MEDIUM"
    else:
        priority = "LOW"

    return score, priority


# ============================================================
# DETECTION HELPERS
# ============================================================

def run_model(model, image, offset_x, offset_y, conf, imgsz):
    """Run YOLO on an image (or tile) and return boxes in full-image coordinates."""

    results = model.predict(
        source=image,
        imgsz=imgsz,
        conf=conf,
        iou=0.45,
        max_det=300,
        verbose=False,
        device="cpu"
    )

    result = results[0]
    found = []

    if result.boxes is None or len(result.boxes) == 0:
        return found

    for index, box in enumerate(result.boxes):
        x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().tolist()

        item = {
            "box": [x1 + offset_x, y1 + offset_y, x2 + offset_x, y2 + offset_y],
            "confidence": float(box.conf[0].cpu().item())
        }

        if result.masks is not None and index < len(result.masks.xy):
            polygon = result.masks.xy[index]
            if polygon is not None and len(polygon) >= 3:
                item["mask_polygon"] = [
                    [float(p[0]) + offset_x, float(p[1]) + offset_y]
                    for p in polygon
                ]

        found.append(item)

    return found


def box_area(box):
    return max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])


def box_iou(a, b):
    ix1 = max(a[0], b[0])
    iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2])
    iy2 = min(a[3], b[3])

    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    union = box_area(a) + box_area(b) - inter

    return inter / union if union > 0 else 0.0


def inside_fraction(small, big):
    """How much of `small` lies inside `big` (0 to 1)."""
    ix1 = max(small[0], big[0])
    iy1 = max(small[1], big[1])
    ix2 = min(small[2], big[2])
    iy2 = min(small[3], big[3])

    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area = box_area(small)

    return inter / area if area > 0 else 0.0


def merge_detections(items, iou_threshold=0.5):
    """Non-maximum suppression across all tiles / the full image."""
    items = sorted(items, key=lambda d: d["confidence"], reverse=True)
    kept = []

    for item in items:
        if all(box_iou(item["box"], k["box"]) < iou_threshold for k in kept):
            kept.append(item)

    return kept


def remove_cluster_boxes(items, width, height, max_percent, min_percent,
                         rejected=None):
    """Remove too-big / too-small / odd-shaped boxes and big boxes that
    just contain smaller mangoes."""
    image_area = width * height
    max_area = image_area * max_percent / 100.0
    min_area = image_area * min_percent / 100.0

    def plausible(d):
        x1, y1, x2, y2 = d["box"]
        w = max(1.0, x2 - x1)
        h = max(1.0, y2 - y1)
        aspect = w / h
        area = w * h

        # Mangoes cut off by the image edge look smaller and thinner,
        # so be more forgiving with them.
        edge = 4
        on_edge = (
            x1 <= edge or y1 <= edge
            or x2 >= width - edge or y2 >= height - edge
        )

        if on_edge:
            return (
                0.4 * min_area <= area <= max_area
                and 0.25 <= aspect <= 4.0
            )

        # Mangoes are roughly oval: not extreme slivers.
        return min_area <= area <= max_area and 0.4 <= aspect <= 2.5

    def reject(d, reason):
        if rejected is not None:
            rejected.append({
                "box": d["box"], "confidence": d["confidence"],
                "reason": reason
            })

    kept = []
    for d in items:
        if plausible(d):
            kept.append(d)
        else:
            reject(d, "size/shape")
    items = kept

    # Low-confidence large boxes are almost always leaf/grass patches.
    kept = []
    for d in items:
        if d["confidence"] < 0.45 and box_area(d["box"]) > 0.03 * image_area:
            reject(d, "large + low confidence")
        else:
            kept.append(d)
    items = kept

    # Adaptive size filter: mangoes in one photo are similar in size, so
    # a box much larger than the typical one covers a cluster or background.
    if len(items) >= 4:
        areas = sorted(box_area(d["box"]) for d in items)
        median_area = areas[len(areas) // 2]
        kept = []
        for d in items:
            if box_area(d["box"]) <= 3.0 * median_area:
                kept.append(d)
            else:
                reject(d, "much bigger than typical mango")
        items = kept

    cleaned = []

    for item in items:
        contains_other = False

        for other in items:
            if other is item:
                continue

            if (
                box_area(item["box"]) > 2.5 * box_area(other["box"])
                and inside_fraction(other["box"], item["box"]) >= 0.9
            ):
                contains_other = True
                break

        if not contains_other:
            cleaned.append(item)
        else:
            reject(item, "box contains smaller mangoes")

    return cleaned


# ============================================================
# MANGO DETECTION
# ============================================================

def detect_mangoes(image, detector, segmenter, conf, imgsz, use_tiling,
                   max_percent, min_percent, multi_scale=False):
    height, width = image.shape[:2]

    model = segmenter if segmenter is not None else detector

    scales = [640, 960, 1280] if multi_scale else [imgsz]

    all_items = []
    flipped = cv2.flip(image, 1)

    for scale in scales:
        all_items += run_model(model, image, 0, 0, conf, scale)

        # Second look at a mirrored copy: finds mangoes the first pass missed.
        for item in run_model(model, flipped, 0, 0, conf, scale):
            x1, y1, x2, y2 = item["box"]
            item["box"] = [width - x2, y1, width - x1, y2]
            if "mask_polygon" in item:
                item["mask_polygon"] = [
                    [width - px, py] for px, py in item["mask_polygon"]
                ]
            all_items.append(item)

    if use_tiling:
        overlap = 0.25
        tile_w = int(width / (2 - overlap))
        tile_h = int(height / (2 - overlap))

        xs = [0, width - tile_w]
        ys = [0, height - tile_h]

        for ty in ys:
            for tx in xs:
                tile = image[ty:ty + tile_h, tx:tx + tile_w]
                all_items += run_model(model, tile, tx, ty, conf, imgsz)

    merged = merge_detections(all_items, iou_threshold=0.35)
    rejected = []
    merged = remove_cluster_boxes(
        merged, width, height, max_percent, min_percent, rejected
    )

    detections = []

    for item in merged:
        x1, y1, x2, y2 = [int(round(v)) for v in item["box"]]

        x1 = max(0, min(x1, width - 1))
        y1 = max(0, min(y1, height - 1))
        x2 = max(0, min(x2, width))
        y2 = max(0, min(y2, height))

        if x2 <= x1 or y2 <= y1:
            continue

        entry = {
            "box": [x1, y1, x2, y2],
            "confidence": item["confidence"]
        }

        if "mask_polygon" in item:
            entry["mask_polygon"] = item["mask_polygon"]

        detections.append(entry)

    detections.sort(key=lambda d: (d["box"][1], d["box"][0]))

    return detections, rejected


# ============================================================
# DRONE ROUTE
# ============================================================

def create_drone_route(harvest_targets, width, height):
    if not harvest_targets:
        return [], 0.0

    start_x = width / 2
    start_y = height - 20

    remaining = harvest_targets.copy()
    current_x, current_y = start_x, start_y

    route = []
    total_distance = 0.0

    while remaining:
        closest = min(
            remaining,
            key=lambda t: math.hypot(t["x"] - current_x, t["y"] - current_y)
        )

        distance = math.hypot(closest["x"] - current_x, closest["y"] - current_y)
        total_distance += distance

        route.append({
            **closest,
            "sequence": len(route) + 1,
            "distance_from_previous": distance
        })

        current_x, current_y = closest["x"], closest["y"]
        remaining.remove(closest)

    total_distance += math.hypot(start_x - current_x, start_y - current_y)

    return route, total_distance


# ============================================================
# DRAWING
# ============================================================

def draw_label(image, text, x1, y1, color):
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.55
    thickness = 2

    (tw, th), baseline = cv2.getTextSize(text, font, scale, thickness)
    pad = 5

    box_h = max(th + baseline + pad * 2, 25)
    top = y1 - box_h

    # If there is no room above the box, put the label inside it.
    if top < 0:
        top = y1
        bottom = y1 + box_h
        text_y = y1 + box_h - pad - baseline
    else:
        bottom = y1
        text_y = y1 - pad - baseline

    right = min(image.shape[1], x1 + tw + pad * 2)

    cv2.rectangle(image, (x1, top), (right, bottom), color, -1)
    cv2.putText(
        image, text, (x1 + pad, text_y),
        font, scale, (255, 255, 255), thickness, cv2.LINE_AA
    )


def draw_results(image, detections, route):
    output = image.copy()
    height, width = output.shape[:2]

    harvest_ids = {t["id"] for t in route}

    for d in detections:
        x1, y1, x2, y2 = d["x1"], d["y1"], d["x2"], d["y2"]
        stage = d["ripeness_stage"]
        color = STAGE_COLORS.get(stage, (200, 200, 200))
        is_harvest = d["id"] in harvest_ids

        polygon = d.get("mask_polygon")
        if polygon:
            points = np.array(polygon, dtype=np.int32).reshape((-1, 1, 2))
            overlay = output.copy()
            cv2.fillPoly(overlay, [points], color)
            output = cv2.addWeighted(overlay, 0.28, output, 0.72, 0)
            cv2.polylines(output, [points], True, color, 2)

        cv2.rectangle(output, (x1, y1), (x2, y2), color, 4 if is_harvest else 2)

        label = f"M{d['id']} {SHORT_STAGE.get(stage, '?')}"
        if is_harvest:
            label += " HARVEST"

        draw_label(output, label, x1, y1, color)

    start_x = int(width / 2)
    start_y = height - 30

    cv2.circle(output, (start_x, start_y), 18, (255, 0, 0), -1)
    cv2.putText(
        output, "DRONE START",
        (max(10, start_x - 65), max(25, start_y - 28)),
        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 0, 0), 2, cv2.LINE_AA
    )

    prev_x, prev_y = start_x, start_y

    for target in route:
        x, y = int(target["x"]), int(target["y"])

        cv2.arrowedLine(
            output, (prev_x, prev_y), (x, y),
            (255, 0, 255), 3, tipLength=0.05
        )

        cv2.circle(output, (x, y), 20, (0, 0, 255), -1)
        cv2.putText(
            output, str(target["sequence"]), (x - 7, y + 7),
            cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2, cv2.LINE_AA
        )

        prev_x, prev_y = x, y

    if route:
        cv2.line(output, (prev_x, prev_y), (start_x, start_y), (0, 165, 255), 3)

    return output


# ============================================================
# HEADER
# ============================================================

st.title("🚁 AI-Based Autonomous Drone Harvest System")

st.write(
    "AI-powered mango detection, ripeness assessment, "
    "harvest planning and autonomous drone simulation."
)

st.divider()

if not DETECTOR_MODEL_PATH.exists():
    st.error(f"Detector model not found:\n\n{DETECTOR_MODEL_PATH}")
    st.stop()

if not RIPENESS_MODEL_PATH.exists():
    st.error(f"Ripeness model not found:\n\n{RIPENESS_MODEL_PATH}")
    st.stop()


# ============================================================
# UPLOAD
# ============================================================

st.subheader("📷 Upload Orchard Image")

uploaded_file = st.file_uploader(
    "Choose an orchard image",
    type=["jpg", "jpeg", "png"],
    key="orchard_image_uploader"
)

if uploaded_file is not None:
    st.session_state["orchard_image_bytes"] = uploaded_file.getvalue()
    st.session_state["orchard_image_name"] = uploaded_file.name

image_bytes = st.session_state.get("orchard_image_bytes")

if image_bytes is None:
    st.info("Upload an orchard image to begin.")
    st.stop()

image = cv2.imdecode(
    np.frombuffer(image_bytes, dtype=np.uint8),
    cv2.IMREAD_COLOR
)

if image is None:
    st.error("Unable to decode this image. Please upload a valid JPG or PNG.")
    st.stop()

height, width = image.shape[:2]

st.subheader("Uploaded Orchard Image")
st.image(cv2.cvtColor(image, cv2.COLOR_BGR2RGB), use_container_width=True)


# ============================================================
# LOAD MODELS
# ============================================================

with st.spinner("Loading AI models..."):
    try:
        detector, ripeness_model, segmenter = load_models()
    except Exception as exc:
        st.error(f"Could not load the AI models: {exc}")
        st.stop()

if segmenter is not None:
    st.success("Segmentation model loaded. Mango masks will be displayed.")


# ============================================================
# DETECTION
# ============================================================

st.subheader("🔍 AI Analysis")

try:
    with st.spinner("Detecting mangoes..."):
        detected_boxes, rejected_boxes = detect_mangoes(
            image, detector, segmenter,
            CONF, IMGSZ, USE_TILING, MAX_BOX_PERCENT, MIN_BOX_PERCENT,
            MULTI_SCALE
        )
except Exception as exc:
    st.error(f"Mango detection failed: {exc}")
    st.stop()

if not detected_boxes:
    st.warning(
        "No mangoes were detected. Try lowering the detection confidence "
        "or increasing the maximum box size in the sidebar."
    )
    st.stop()

st.success(f"Detection completed. Found {len(detected_boxes)} candidate mangoes.")


# ============================================================
# CLASSIFY RIPENESS
# ============================================================

detections = []
PAD = 0.08  # 8% padding around each crop

with st.spinner("Classifying mango ripeness..."):
    for index, item in enumerate(detected_boxes, start=1):
        x1, y1, x2, y2 = item["box"]

        pad_x = int((x2 - x1) * PAD)
        pad_y = int((y2 - y1) * PAD)

        cx1 = max(0, x1 - pad_x)
        cy1 = max(0, y1 - pad_y)
        cx2 = min(width, x2 + pad_x)
        cy2 = min(height, y2 + pad_y)

        crop = image[cy1:cy2, cx1:cx2]

        if crop.size == 0:
            continue

        # Leaf check: look at the central part of the box. Leaf patches are
        # dark with few bright, colourful pixels; mangoes are not.
        ch, cw = crop.shape[:2]
        centre = crop[int(0.2 * ch):int(0.8 * ch), int(0.2 * cw):int(0.8 * cw)]

        if centre.size > 0:
            hsv = cv2.cvtColor(centre, cv2.COLOR_BGR2HSV)
            value = hsv[..., 2].astype(np.float32)
            saturation = hsv[..., 1].astype(np.float32)

            mean_brightness = float(value.mean())
            bright_fraction = float(
                ((value > 140) & (saturation > 60)).mean()
            )

            if (
                mean_brightness < MIN_CROP_BRIGHTNESS
                and bright_fraction < MIN_BRIGHT_FRACTION
            ):
                rejected_boxes.append({
                    "box": item["box"], "confidence": item["confidence"],
                    "reason": "looks like leaves (dark, little fruit colour)"
                })
                continue

        try:
            result = ripeness_model.predict(
                source=crop, imgsz=224, device="cpu", verbose=False
            )[0]

            probs = result.probs
            if probs is None:
                continue

            top_class = int(probs.top1)
            ripeness_confidence = float(probs.top1conf)
            ripeness_stage = RIPENESS_LABELS.get(top_class, "Unknown")

        except Exception as exc:
            st.warning(f"Could not classify mango {index}: {exc}")
            continue

        # Unsure classification usually means the box is not a real mango.
        if (
            ripeness_confidence < MIN_RIPENESS_CONF
            and item["confidence"] < 0.50
        ):
            rejected_boxes.append({
                "box": item["box"], "confidence": item["confidence"],
                "reason": f"ripeness unsure ({ripeness_confidence:.2f})"
            })
            continue

        detections.append({
            "id": index,
            "x1": x1, "y1": y1, "x2": x2, "y2": y2,
            "x": (x1 + x2) / 2,
            "y": (y1 + y2) / 2,
            "ripeness_stage": ripeness_stage,
            "ripeness_confidence": ripeness_confidence,
            "detection_confidence": item["confidence"],
            "mask_polygon": item.get("mask_polygon")
        })

if not detections:
    st.warning("Mangoes were detected, but none could be classified.")
    st.stop()

stage_counts = {name: 0 for name in RIPENESS_LABELS.values()}

for d in detections:
    if d["ripeness_stage"] in stage_counts:
        stage_counts[d["ripeness_stage"]] += 1


# ============================================================
# HARVEST PLANNING
# ============================================================

harvest_stages = {"Stage 3 - Ripe"}
if HARVEST_STAGE_2:
    harvest_stages.add("Stage 2 - Partially Ripe")

harvest_candidates = []
harvest_targets = []

for d in detections:
    if d["ripeness_stage"] not in harvest_stages:
        continue

    score, priority = calculate_harvest_score(
        d["ripeness_confidence"], d["detection_confidence"]
    )

    decision = "HARVEST" if score >= SCORE_THRESHOLD else "WAIT"

    target = {
        **d,
        "harvest_score": score,
        "priority": priority,
        "decision": decision
    }

    harvest_candidates.append(target)

    if decision == "HARVEST":
        harvest_targets.append(target)

route, total_distance = create_drone_route(harvest_targets, width, height)

annotated_image = draw_results(image, detections, route)

total_mangoes = len(detections)
harvestable = len(route)
not_ready = total_mangoes - harvestable
high_priority = sum(1 for t in route if t["priority"] == "HIGH")

travel_time = total_distance / DRONE_SPEED
harvest_time = harvestable * HARVEST_TIME
total_time = travel_time + harvest_time


# ============================================================
# SAVE OUTPUTS
# ============================================================

output_image_path = OUTPUT_DIR / "latest_result.jpg"
if not cv2.imwrite(str(output_image_path), annotated_image):
    st.warning("Could not save the annotated image.")


def clean(obj):
    """Make results JSON-safe (drops the heavy mask polygons)."""
    if isinstance(obj, dict):
        return {k: clean(v) for k, v in obj.items() if k != "mask_polygon"}
    if isinstance(obj, list):
        return [clean(v) for v in obj]
    return obj


output_json_path = OUTPUT_DIR / "latest_result.json"

output_data = {
    "image": st.session_state.get("orchard_image_name", "uploaded_orchard_image"),
    "image_size": {"width": width, "height": height},
    "total_mangoes": total_mangoes,
    "harvestable_mangoes": harvestable,
    "not_ready": not_ready,
    "ripeness_distribution": stage_counts,
    "all_detections": clean(detections),
    "harvest_candidates": clean(harvest_candidates),
    "route": clean(route),
    "mission": {
        "total_distance_pixels": total_distance,
        "travel_time_seconds": travel_time,
        "harvest_time_seconds": harvest_time,
        "total_mission_time_seconds": total_time
    }
}

with open(output_json_path, "w", encoding="utf-8") as f:
    json.dump(output_data, f, indent=4)


# ============================================================
# RESULTS
# ============================================================

st.success("Analysis completed successfully!")

st.subheader("📊 Analysis Results")

c1, c2, c3, c4 = st.columns(4)
c1.metric("Mangoes Detected", total_mangoes)
c2.metric("Harvestable", harvestable)
c3.metric("Not Ready", not_ready)
c4.metric("High Priority", high_priority)

st.subheader("🥭 Ripeness Distribution")

st.bar_chart(
    {
        "Ripeness Stage": list(stage_counts.keys()),
        "Mangoes": list(stage_counts.values())
    },
    x="Ripeness Stage",
    y="Mangoes"
)

st.subheader("🎯 Detection + Harvest Route")

st.caption(
    "Box colours: green = Stage 0, yellow = Stage 1, orange = Stage 2, "
    "red = Stage 3. Thick box + number = selected for harvest."
)

st.image(cv2.cvtColor(annotated_image, cv2.COLOR_BGR2RGB), use_container_width=True)



# ============================================================
# TABLES
# ============================================================

def table_rows(targets, with_sequence=False):
    rows = []
    for t in targets:
        row = {}
        if with_sequence:
            row["Sequence"] = t["sequence"]
        row.update({
            "Mango": f"M{t['id']}",
            "Ripeness": t["ripeness_stage"],
            "Ripeness Confidence": round(t["ripeness_confidence"], 3),
            "Detection Confidence": round(t["detection_confidence"], 3),
            "Harvest Score": round(t["harvest_score"], 3),
            "Priority": t["priority"],
            "Decision": t["decision"]
        })
        rows.append(row)
    return rows


st.subheader("🚁 Harvest Targets")

if route:
    st.dataframe(
        table_rows(route, with_sequence=True),
        use_container_width=True,
        hide_index=True
    )
else:
    st.info(
        "No mangoes currently meet the harvest threshold. "
        "Try lowering the harvest score threshold in the sidebar."
    )

with st.expander("View ripe candidates that were not selected"):
    waiting = [t for t in harvest_candidates if t["decision"] == "WAIT"]

    if waiting:
        st.dataframe(table_rows(waiting), use_container_width=True, hide_index=True)
    else:
        st.write("No ripe mangoes are waiting.")

with st.expander("View all detected mangoes"):
    st.dataframe(
        [
            {
                "Mango": f"M{d['id']}",
                "Ripeness": d["ripeness_stage"],
                "Ripeness Confidence": round(d["ripeness_confidence"], 3),
                "Detection Confidence": round(d["detection_confidence"], 3)
            }
            for d in detections
        ],
        use_container_width=True,
        hide_index=True
    )


# ============================================================
# DRONE MISSION
# ============================================================

st.subheader("🚁 Autonomous Drone Mission")

m1, m2, m3 = st.columns(3)
m1.metric("Route Distance", f"{total_distance:.1f} px")
m2.metric("Travel Time", f"{travel_time:.1f} sec")
m3.metric("Total Mission Time", f"{total_time:.1f} sec")

if route:
    st.write("Mission sequence:")
    for t in route:
        st.write(
            f"**{t['sequence']}.** Mango {t['id']} → {t['ripeness_stage']} → "
            f"{t['priority']} priority → **{t['decision']}**"
        )
else:
    st.info("No drone harvest mission was generated.")


# ============================================================
# DOWNLOADS
# ============================================================

st.subheader("📥 Download Results")

with open(output_image_path, "rb") as f:
    st.download_button(
        "Download Annotated Image", f.read(),
        file_name="mango_drone_result.jpg", mime="image/jpeg"
    )

with open(output_json_path, "rb") as f:
    st.download_button(
        "Download Analysis JSON", f.read(),
        file_name="mango_drone_analysis.json", mime="application/json"
    )

st.divider()

st.caption(
    "AI-Based Autonomous Drone Simulation "
    "for Ripened Mango Detection and Harvest Planning"
)