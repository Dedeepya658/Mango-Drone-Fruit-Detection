import csv
import math
from pathlib import Path


# ==========================================
# INPUT / OUTPUT
# ==========================================

INPUT_CSV = Path(
    "./results/harvest_planning/harvest_targets.csv"
)

OUTPUT_DIR = Path(
    "./results/drone_path_planning"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

OUTPUT_CSV = OUTPUT_DIR / "drone_routes.csv"


# ==========================================
# DISTANCE FUNCTION
# ==========================================

def distance(point1, point2):
    """Calculate Euclidean distance between two points."""

    dx = point1[0] - point2[0]
    dy = point1[1] - point2[1]

    return math.sqrt(dx * dx + dy * dy)


# ==========================================
# READ HARVEST TARGETS
# ==========================================

with open(
    INPUT_CSV,
    "r",
    encoding="utf-8"
) as file:

    reader = csv.DictReader(file)

    targets = [
        row for row in reader
        if row["harvest_status"] == "HARVEST"
    ]


# ==========================================
# GROUP TARGETS BY IMAGE
# ==========================================

images = {}

for row in targets:

    image_name = row["image"]

    if image_name not in images:
        images[image_name] = []

    images[image_name].append(row)


# ==========================================
# PLAN DRONE ROUTE
# ==========================================

route_rows = []

total_distance = 0.0


for image_name, mangoes in images.items():

    # --------------------------------------
    # Starting position
    # --------------------------------------

    current_position = (0.5, 0.5)

    remaining = mangoes.copy()

    route_order = 1

    image_distance = 0.0


    # --------------------------------------
    # Nearest-neighbor path planning
    # --------------------------------------

    while remaining:

        nearest = min(
            remaining,
            key=lambda mango: distance(
                current_position,
                (
                    float(mango["x_center"]),
                    float(mango["y_center"])
                )
            )
        )

        next_position = (
            float(nearest["x_center"]),
            float(nearest["y_center"])
        )

        travel_distance = distance(
            current_position,
            next_position
        )

        image_distance += travel_distance

        route_rows.append({
            "image": image_name,
            "route_order": route_order,
            "mango_id": nearest["mango_id"],
            "x_center": nearest["x_center"],
            "y_center": nearest["y_center"],
            "ripeness_stage": nearest["ripeness_stage"],
            "ripeness_confidence": nearest["ripeness_confidence"],
            "priority_score": nearest["priority_score"],
            "travel_distance": round(
                travel_distance,
                4
            )
        })

        current_position = next_position

        remaining.remove(nearest)

        route_order += 1


    total_distance += image_distance


# ==========================================
# SAVE DRONE ROUTE
# ==========================================

fieldnames = [
    "image",
    "route_order",
    "mango_id",
    "x_center",
    "y_center",
    "ripeness_stage",
    "ripeness_confidence",
    "priority_score",
    "travel_distance"
]


with open(
    OUTPUT_CSV,
    "w",
    newline="",
    encoding="utf-8"
) as file:

    writer = csv.DictWriter(
        file,
        fieldnames=fieldnames
    )

    writer.writeheader()

    writer.writerows(route_rows)


# ==========================================
# SUMMARY
# ==========================================

print("=" * 60)
print("DRONE PATH PLANNING")
print("=" * 60)

print(
    f"Harvest targets       : {len(targets)}"
)

print(
    f"Images with targets   : {len(images)}"
)

print(
    f"Route points          : {len(route_rows)}"
)

print(
    f"Total normalized path : {total_distance:.4f}"
)

print()

print("Sample drone routes:")
print()


# Show first 10 route points

for row in route_rows[:10]:

    print(
        f"{row['image']} | "
        f"Point {row['route_order']} | "
        f"Mango {row['mango_id']} | "
        f"({row['x_center']}, "
        f"{row['y_center']}) | "
        f"{row['ripeness_stage']}"
    )


print()
print(
    f"Saved to: {OUTPUT_CSV}"
)