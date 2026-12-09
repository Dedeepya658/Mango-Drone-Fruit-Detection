import json
import math
from pathlib import Path

import cv2
import matplotlib.pyplot as plt


# ============================================================
# PATHS
# ============================================================

MISSION_PLAN = Path(
    "./results/mission_simulation/mission_plan.json"
)

IMAGE_PATH = Path(
    "./datasets/orchard/Tree/Tree2 (7).jpg"
)

OUTPUT_DIR = Path(
    "./results/drone_simulation"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ============================================================
# OUTPUT
# ============================================================

OUTPUT_IMAGE = (
    OUTPUT_DIR
    / "drone_harvest_simulation.png"
)


# ============================================================
# LOAD MISSION PLAN
# ============================================================

print("=" * 70)
print("AI-BASED AUTONOMOUS DRONE HARVEST SIMULATION")
print("=" * 70)

print()
print("Loading mission plan...")

if not MISSION_PLAN.exists():

    raise FileNotFoundError(
        f"Mission plan not found:\n{MISSION_PLAN}"
    )

with open(
    MISSION_PLAN,
    "r",
    encoding="utf-8"
) as file:

    mission_data = json.load(file)

print("Mission plan loaded.")


# ============================================================
# LOAD ORCHARD IMAGE
# ============================================================

print()
print("Loading orchard image...")

image = cv2.imread(
    str(IMAGE_PATH)
)

if image is None:

    raise FileNotFoundError(
        f"Orchard image not found:\n{IMAGE_PATH}"
    )

image = cv2.cvtColor(
    image,
    cv2.COLOR_BGR2RGB
)

height, width, _ = image.shape


print(
    f"Image size : {width} x {height}"
)


# ============================================================
# READ MISSION DATA
# ============================================================

mission = mission_data.get(
    "mission",
    {}
)

route = mission_data.get(
    "route",
    []
)

if not route:

    raise ValueError(
        "No route targets were found in mission_plan.json."
    )


# ============================================================
# DRONE START POSITION
# ============================================================

start_position = mission.get(
    "start_position",
    {
        "x": width / 2,
        "y": height
    }
)

start_x = float(
    start_position["x"]
)

start_y = float(
    start_position["y"]
)


# ============================================================
# PRINT SUMMARY
# ============================================================

print()
print(
    f"Harvest targets : {len(route)}"
)

print(
    f"Drone start     : "
    f"({start_x:.0f}, {start_y:.0f})"
)

print()

for target in route:

    print(
        f"Step {target['sequence']} | "
        f"Target {target['target_id']} | "
        f"{target['stage']} | "
        f"{target['priority']} | "
        f"Position: "
        f"({target['x']:.0f}, "
        f"{target['y']:.0f})"
    )


# ============================================================
# CALCULATE TOTAL ROUTE
# ============================================================

total_distance = 0.0

previous_x = start_x
previous_y = start_y


for target in route:

    x = float(
        target["x"]
    )

    y = float(
        target["y"]
    )

    distance = math.sqrt(
        (x - previous_x) ** 2
        +
        (y - previous_y) ** 2
    )

    total_distance += distance

    previous_x = x
    previous_y = y


# Return to starting point

return_distance = math.sqrt(
    (start_x - previous_x) ** 2
    +
    (start_y - previous_y) ** 2
)

total_distance += return_distance


# ============================================================
# CREATE FIGURE
# ============================================================

fig, ax = plt.subplots(
    figsize=(14, 10)
)

ax.imshow(image)


# ============================================================
# DRAW DRONE START
# ============================================================

ax.scatter(
    start_x,
    start_y,
    marker="*",
    s=500,
    edgecolors="black",
    linewidths=2,
    zorder=12
)

ax.annotate(
    "DRONE START",
    xy=(
        start_x,
        start_y
    ),
    xytext=(
        25,
        -60
    ),
    textcoords="offset points",
    fontsize=12,
    fontweight="bold",
    bbox=dict(
        boxstyle="round,pad=0.35",
        fc="white",
        ec="black"
    ),
    arrowprops=dict(
        arrowstyle="->",
        linewidth=1.5
    ),
    zorder=13
)


# ============================================================
# DRAW HARVEST TARGETS
# ============================================================

for target in route:

    x = float(
        target["x"]
    )

    y = float(
        target["y"]
    )

    sequence = target[
        "sequence"
    ]

    stage = target[
        "stage"
    ]

    priority = target[
        "priority"
    ]

    # Target marker

    ax.scatter(
        x,
        y,
        marker="o",
        s=250,
        edgecolors="black",
        linewidths=2.5,
        zorder=10
    )

    # Target number

    ax.annotate(
        str(sequence),
        xy=(
            x,
            y
        ),
        xytext=(
            -7,
            -7
        ),
        textcoords="offset points",
        fontsize=11,
        fontweight="bold",
        zorder=11
    )

    # Target information

    label = (
        f"TARGET {sequence}\n"
        f"{stage}\n"
        f"Priority: {priority}"
    )

    ax.annotate(
        label,
        xy=(
            x,
            y
        ),
        xytext=(
            25,
            -45
        ),
        textcoords="offset points",
        fontsize=9,
        fontweight="bold",
        bbox=dict(
            boxstyle="round,pad=0.3",
            fc="white",
            ec="black",
            alpha=0.9
        ),
        arrowprops=dict(
            arrowstyle="->",
            linewidth=1
        ),
        zorder=12
    )


# ============================================================
# DRAW DRONE FLIGHT ROUTE
# ============================================================

previous_x = start_x
previous_y = start_y


for step, target in enumerate(
    route,
    start=1
):

    x = float(
        target["x"]
    )

    y = float(
        target["y"]
    )

    # Flight path

    ax.annotate(
        "",
        xy=(
            x,
            y
        ),
        xytext=(
            previous_x,
            previous_y
        ),
        arrowprops=dict(
            arrowstyle="->",
            linewidth=3
        ),
        zorder=5
    )

    # Step indicator

    ax.annotate(
        f"STEP {step}",
        xy=(
            x,
            y
        ),
        xytext=(
            20,
            20
        ),
        textcoords="offset points",
        fontsize=9,
        fontweight="bold",
        bbox=dict(
            boxstyle="round,pad=0.25",
            fc="white",
            ec="black"
        ),
        zorder=11
    )

    previous_x = x
    previous_y = y


# ============================================================
# RETURN TO START
# ============================================================

if route:

    ax.annotate(
        "",
        xy=(
            start_x,
            start_y
        ),
        xytext=(
            previous_x,
            previous_y
        ),
        arrowprops=dict(
            arrowstyle="->",
            linewidth=2.5
        ),
        zorder=5
    )

    ax.annotate(
        "RETURN TO START",
        xy=(
            start_x,
            start_y
        ),
        xytext=(
            30,
            30
        ),
        textcoords="offset points",
        fontsize=9,
        fontweight="bold",
        bbox=dict(
            boxstyle="round,pad=0.25",
            fc="white",
            ec="black"
        ),
        zorder=11
    )


# ============================================================
# INFORMATION PANEL
# ============================================================

mission_time = mission.get(
    "total_mission_time_seconds",
    0
)

travel_time = mission.get(
    "travel_time_seconds",
    0
)

harvest_time = mission.get(
    "harvest_time_seconds",
    0
)


information = (
    f"Harvest Targets : {len(route)}\n"
    f"Flight Distance : {total_distance:.2f} pixels\n"
    f"Travel Time     : {travel_time:.2f} sec\n"
    f"Harvest Time    : {harvest_time:.2f} sec\n"
    f"Total Mission   : {mission_time:.2f} sec"
)


ax.text(
    0.02,
    0.02,
    information,
    transform=ax.transAxes,
    fontsize=11,
    fontweight="bold",
    verticalalignment="bottom",
    bbox=dict(
        boxstyle="round,pad=0.5",
        fc="white",
        ec="black",
        alpha=0.9
    ),
    zorder=20
)


# ============================================================
# TITLE
# ============================================================

ax.set_title(
    "AI-Based Autonomous Drone Harvest Simulation\n"
    "Mango Orchard Mission",
    fontsize=20,
    fontweight="bold",
    pad=20
)

ax.set_xlabel(
    "Image X Coordinate",
    fontsize=12
)

ax.set_ylabel(
    "Image Y Coordinate",
    fontsize=12
)


# ============================================================
# LEGEND
# ============================================================

ax.scatter(
    [],
    [],
    marker="*",
    s=300,
    edgecolors="black",
    label="Drone Start"
)

ax.scatter(
    [],
    [],
    marker="o",
    s=180,
    edgecolors="black",
    label="Harvest Target"
)

ax.legend(
    loc="upper right",
    fontsize=10
)


# ============================================================
# GRID
# ============================================================

ax.grid(
    True,
    alpha=0.25,
    linestyle="--"
)


# ============================================================
# SAVE
# ============================================================

plt.tight_layout()

plt.savefig(
    OUTPUT_IMAGE,
    dpi=200,
    bbox_inches="tight"
)

plt.show()


# ============================================================
# COMPLETE
# ============================================================

print()
print("=" * 70)
print("DRONE SIMULATION COMPLETE")
print("=" * 70)

print()

print(
    f"Harvest targets      : {len(route)}"
)

print(
    f"Total flight distance: "
    f"{total_distance:.2f} pixels"
)

print(
    f"Travel time          : "
    f"{travel_time:.2f} seconds"
)

print(
    f"Harvest time         : "
    f"{harvest_time:.2f} seconds"
)

print(
    f"Total mission time   : "
    f"{mission_time:.2f} seconds"
)

print()

print(
    "Simulation saved to:"
)

print(
    OUTPUT_IMAGE
)

print()
print("=" * 70)