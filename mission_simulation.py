import json
import math
from pathlib import Path

import cv2


# =========================================================
# INPUTS
# =========================================================

HARVEST_PLAN = Path(
    r".\results\harvest_planning\harvest_plan.json"
)

ORIGINAL_IMAGE = Path(
    r".\datasets\orchard\Tree\Tree2 (7).jpg"
)


# =========================================================
# OUTPUT
# =========================================================

OUTPUT_DIR = Path(
    r".\results\mission_simulation"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

OUTPUT_IMAGE = OUTPUT_DIR / "mission_route.jpg"
OUTPUT_JSON = OUTPUT_DIR / "mission_plan.json"


# =========================================================
# SETTINGS
# =========================================================

# Approximate drone speed for simulation
DRONE_SPEED = 2.0

# Estimated time spent at each mango for harvesting
HARVEST_TIME = 10.0


# =========================================================
# LOAD HARVEST PLAN
# =========================================================

print("=" * 70)
print("AUTONOMOUS DRONE MISSION SIMULATION")
print("=" * 70)

print()
print("Loading harvest plan...")

if not HARVEST_PLAN.exists():
    raise FileNotFoundError(
        f"Harvest plan not found:\n{HARVEST_PLAN}"
    )

with open(
    HARVEST_PLAN,
    "r",
    encoding="utf-8"
) as file:
    plan = json.load(file)

print("Harvest plan loaded.")


# =========================================================
# LOAD IMAGE
# =========================================================

print()
print("Loading orchard image...")

image = cv2.imread(
    str(ORIGINAL_IMAGE)
)

if image is None:
    raise FileNotFoundError(
        f"Could not load image:\n{ORIGINAL_IMAGE}"
    )

height, width = image.shape[:2]

print(
    f"Image size: {width} x {height}"
)


# =========================================================
# EXTRACT HARVEST TARGETS
# =========================================================

targets = []


# IMPORTANT:
# harvest_plan.json currently contains a LIST directly.
#
# Example:
# [
#     {
#         "target_id": 11,
#         "center": {
#             "x": 994,
#             "y": 1715
#         }
#     }
# ]
#
# Therefore we must handle both:
# 1. A direct list
# 2. A dictionary containing targets

if isinstance(plan, list):

    # harvest_plan.json directly contains a list of targets
    possible_targets = plan

elif isinstance(plan, dict):

    # The harvest planning script may store targets
    # under different possible keys.
    possible_targets = (
        plan.get("targets")
        or plan.get("harvest_targets")
        or plan.get("harvest_plan")
        or []
    )

else:

    possible_targets = []


print()
print(
    f"Harvest targets found in JSON: "
    f"{len(possible_targets)}"
)


# =========================================================
# NORMALIZE TARGET DATA
# =========================================================

for index, target in enumerate(
    possible_targets,
    start=1
):

    if not isinstance(target, dict):
        continue

    center_x = None
    center_y = None

    # -----------------------------------------------------
    # CHECK FOR CENTER COORDINATES
    # -----------------------------------------------------

    center = target.get("center")

    if (
        isinstance(center, dict)
        and "x" in center
        and "y" in center
    ):

        center_x = float(center["x"])
        center_y = float(center["y"])

    else:

        # -------------------------------------------------
        # CHECK FOR BOUNDING BOX
        # -------------------------------------------------

        bbox = (
            target.get("bbox")
            or target.get("bounding_box")
            or target.get("box")
        )

        if bbox and len(bbox) == 4:

            x1, y1, x2, y2 = bbox

            center_x = (
                float(x1) + float(x2)
            ) / 2

            center_y = (
                float(y1) + float(y2)
            ) / 2

        else:

            # ---------------------------------------------
            # CHECK FOR DIRECT X/Y
            # ---------------------------------------------

            center_x = target.get(
                "center_x",
                target.get("x")
            )

            center_y = target.get(
                "center_y",
                target.get("y")
            )

            if (
                center_x is None
                or center_y is None
            ):
                continue

            center_x = float(center_x)
            center_y = float(center_y)

    # -----------------------------------------------------
    # CHECK THAT COORDINATES ARE VALID
    # -----------------------------------------------------

    if (
        center_x < 0
        or center_x > width
        or center_y < 0
        or center_y > height
    ):
        print(
            f"Warning: Target {index} has coordinates "
            f"outside image boundaries: "
            f"({center_x}, {center_y})"
        )
        continue

    # -----------------------------------------------------
    # ADD TARGET
    # -----------------------------------------------------

    targets.append(
        {
            "id": target.get(
                "target_id",
                index
            ),

            "x": center_x,

            "y": center_y,

            "stage": target.get(
                "ripeness_stage",
                "Stage 3 - Ripe"
            ),

            "priority": target.get(
                "priority",
                "MEDIUM"
            ),

            "score": float(
                target.get(
                    "harvest_score",
                    0.0
                )
            )
        }
    )


# =========================================================
# DISPLAY TARGET INFORMATION
# =========================================================

print()
print(
    f"Valid harvest targets: {len(targets)}"
)

for target in targets:

    print(
        f"Target {target['id']} | "
        f"Stage: {target['stage']} | "
        f"Priority: {target['priority']} | "
        f"Score: {target['score']:.2f} | "
        f"Position: "
        f"({target['x']:.0f}, {target['y']:.0f})"
    )


# =========================================================
# FALLBACK
# =========================================================

if len(targets) == 0:

    print()
    print("WARNING:")
    print(
        "No target coordinates were found in "
        "harvest_plan.json."
    )

    print()
    print(
        "The harvest planner must provide "
        "bounding-box or center coordinates "
        "for mission simulation."
    )

    print()
    print("Mission simulation stopped.")

    raise SystemExit


# =========================================================
# DRONE START POSITION
# =========================================================

# Start at the bottom-center of the orchard image.

start_x = width / 2
start_y = height


print()
print(
    f"Drone start position: "
    f"({start_x:.0f}, {start_y:.0f})"
)


# =========================================================
# ROUTE OPTIMIZATION
# =========================================================

# Simple nearest-neighbor route planning.

remaining = targets.copy()

current_x = start_x
current_y = start_y

route = []

total_distance = 0.0


while remaining:

    # Find closest remaining target

    closest = min(
        remaining,
        key=lambda target: math.sqrt(
            (
                target["x"] - current_x
            ) ** 2
            +
            (
                target["y"] - current_y
            ) ** 2
        )
    )

    # Calculate distance to target

    distance = math.sqrt(
        (
            closest["x"] - current_x
        ) ** 2
        +
        (
            closest["y"] - current_y
        ) ** 2
    )

    total_distance += distance

    # Add target to route

    route.append(
        {
            "sequence": len(route) + 1,

            "target_id": closest["id"],

            "x": closest["x"],

            "y": closest["y"],

            "stage": closest["stage"],

            "priority": closest["priority"],

            "score": closest["score"],

            "distance_from_previous": round(
                distance,
                2
            )
        }
    )

    # Move drone to target

    current_x = closest["x"]
    current_y = closest["y"]

    # Remove target from remaining list

    remaining.remove(
        closest
    )


# =========================================================
# RETURN TO START
# =========================================================

return_distance = math.sqrt(
    (
        start_x - current_x
    ) ** 2
    +
    (
        start_y - current_y
    ) ** 2
)

total_distance += return_distance


# =========================================================
# ESTIMATE MISSION TIME
# =========================================================

travel_time = (
    total_distance / DRONE_SPEED
)

harvest_time = (
    len(route) * HARVEST_TIME
)

total_time = (
    travel_time +
    harvest_time
)


# =========================================================
# PRINT ROUTE
# =========================================================

print()
print("=" * 70)
print("OPTIMIZED DRONE ROUTE")
print("=" * 70)

print()

for target in route:

    print(
        f"{target['sequence']}. "
        f"Target {target['target_id']} -> "
        f"({target['x']:.0f}, "
        f"{target['y']:.0f}) | "
        f"{target['stage']} | "
        f"{target['priority']} | "
        f"Distance: "
        f"{target['distance_from_previous']:.2f} px"
    )

print()
print(
    f"Return distance: "
    f"{return_distance:.2f} pixels"
)


# =========================================================
# DRAW MISSION ROUTE
# =========================================================

# Starting position

cv2.circle(
    image,
    (
        int(start_x),
        int(start_y)
    ),
    25,
    (255, 0, 0),
    -1
)

cv2.putText(
    image,
    "DRONE START",
    (
        int(start_x) - 100,
        int(start_y) - 35
    ),
    cv2.FONT_HERSHEY_SIMPLEX,
    1.0,
    (255, 0, 0),
    3
)


# =========================================================
# DRAW ROUTE
# =========================================================

previous_x = start_x
previous_y = start_y


for target in route:

    x = int(target["x"])
    y = int(target["y"])

    # Draw flight path

    cv2.line(
        image,
        (
            int(previous_x),
            int(previous_y)
        ),
        (
            x,
            y
        ),
        (255, 0, 0),
        6
    )

    # Target point

    cv2.circle(
        image,
        (x, y),
        22,
        (0, 0, 255),
        -1
    )

    # Target number

    label = str(
        target["sequence"]
    )

    cv2.putText(
        image,
        label,
        (
            x - 10,
            y + 10
        ),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        (255, 255, 255),
        3
    )

    # Stage label

    stage = target["stage"]

    cv2.putText(
        image,
        stage,
        (
            x + 30,
            y
        ),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (0, 0, 255),
        2
    )

    previous_x = x
    previous_y = y


# =========================================================
# RETURN ROUTE
# =========================================================

if route:

    cv2.line(
        image,
        (
            int(previous_x),
            int(previous_y)
        ),
        (
            int(start_x),
            int(start_y)
        ),
        (0, 165, 255),
        5
    )


# =========================================================
# INFORMATION PANEL
# =========================================================

panel_height = 230

panel = image[
    0:panel_height,
    0:width
]

overlay = panel.copy()

cv2.rectangle(
    overlay,
    (0, 0),
    (
        width,
        panel_height
    ),
    (0, 0, 0),
    -1
)

image[
    0:panel_height,
    0:width
] = cv2.addWeighted(
    overlay,
    0.70,
    panel,
    0.30,
    0
)


# =========================================================
# DISPLAY INFORMATION
# =========================================================

info = [

    "AUTONOMOUS DRONE HARVEST MISSION",

    f"Harvest Targets: {len(route)}",

    f"Flight Distance: "
    f"{total_distance:.1f} pixels",

    f"Estimated Travel Time: "
    f"{travel_time:.1f} sec",

    f"Estimated Harvest Time: "
    f"{harvest_time:.1f} sec",

    f"Total Mission Time: "
    f"{total_time:.1f} sec"
]


for i, text in enumerate(info):

    cv2.putText(
        image,
        text,
        (
            30,
            40 + i * 32
        ),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.85,
        (255, 255, 255),
        2
    )


# =========================================================
# SAVE IMAGE
# =========================================================

success = cv2.imwrite(
    str(OUTPUT_IMAGE),
    image
)

if not success:

    raise RuntimeError(
        f"Could not save mission route image:\n"
        f"{OUTPUT_IMAGE}"
    )


# =========================================================
# SAVE MISSION DATA
# =========================================================

mission_data = {

    "mission": {

        "start_position": {

            "x": round(
                start_x,
                2
            ),

            "y": round(
                start_y,
                2
            )
        },

        "number_of_targets": len(route),

        "total_distance_pixels": round(
            total_distance,
            2
        ),

        "drone_speed_pixels_per_second":
            DRONE_SPEED,

        "travel_time_seconds": round(
            travel_time,
            2
        ),

        "harvest_time_seconds": round(
            harvest_time,
            2
        ),

        "total_mission_time_seconds": round(
            total_time,
            2
        )
    },

    "route": route
}


with open(
    OUTPUT_JSON,
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        mission_data,
        file,
        indent=4
    )


# =========================================================
# FINAL OUTPUT
# =========================================================

print()
print("=" * 70)
print("MISSION SIMULATION COMPLETE")
print("=" * 70)

print()

print(
    f"Harvest targets      : "
    f"{len(route)}"
)

print(
    f"Total flight distance: "
    f"{total_distance:.2f} pixels"
)

print(
    f"Estimated travel time: "
    f"{travel_time:.2f} seconds"
)

print(
    f"Estimated harvest time: "
    f"{harvest_time:.2f} seconds"
)

print(
    f"Total mission time   : "
    f"{total_time:.2f} seconds"
)

print()

print(
    "Route image saved to:"
)

print(
    OUTPUT_IMAGE
)

print()

print(
    "Mission data saved to:"
)

print(
    OUTPUT_JSON
)

print()
print("=" * 70)