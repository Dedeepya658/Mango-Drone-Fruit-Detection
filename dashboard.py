import csv
import json
import base64
from pathlib import Path


# ============================================================
# PATHS
# ============================================================

PREDICTIONS_CSV = Path(
    "./results/batch_inference/mango_predictions.csv"
)

HARVEST_PLAN_JSON = Path(
    "./results/harvest_planning/harvest_plan.json"
)

MISSION_PLAN_JSON = Path(
    "./results/mission_simulation/mission_plan.json"
)

INTEGRATED_IMAGE = Path(
    "./results/integration/integrated_result.jpg"
)

DRONE_IMAGE = Path(
    "./results/drone_simulation/drone_harvest_simulation.png"
)

SELECTED_IMAGE = "Tree2 (7).jpg"

OUTPUT_DIR = Path(
    "./results/dashboard"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

OUTPUT_HTML = (
    OUTPUT_DIR /
    "harvest_dashboard.html"
)


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def load_json(path):

    if not path.exists():

        print(
            f"WARNING: File not found: {path}"
        )

        return None

    with open(
        path,
        "r",
        encoding="utf-8"
    ) as file:

        return json.load(file)


def image_to_base64(path):

    if not path.exists():

        return ""

    with open(
        path,
        "rb"
    ) as file:

        encoded = base64.b64encode(
            file.read()
        ).decode("utf-8")

    suffix = path.suffix.lower()

    if suffix in [".jpg", ".jpeg"]:
        mime = "image/jpeg"

    elif suffix == ".png":
        mime = "image/png"

    else:
        mime = "image/jpeg"

    return (
        f"data:{mime};base64,{encoded}"
    )


# ============================================================
# LOAD DATA
# ============================================================

print("=" * 70)
print("HARVEST ANALYTICS DASHBOARD")
print("=" * 70)

print()
print("Loading project results...")


# ------------------------------------------------------------
# Predictions
# ------------------------------------------------------------

all_predictions = []

if PREDICTIONS_CSV.exists():

    with open(
        PREDICTIONS_CSV,
        "r",
        encoding="utf-8"
    ) as file:

        reader = csv.DictReader(file)

        for row in reader:

            if row.get("image") == SELECTED_IMAGE:

                all_predictions.append(row)


# ------------------------------------------------------------
# Harvest plan
# ------------------------------------------------------------

harvest_plan = load_json(
    HARVEST_PLAN_JSON
)

if harvest_plan is None:
    harvest_plan = []


# ------------------------------------------------------------
# Mission plan
# ------------------------------------------------------------

mission_data = load_json(
    MISSION_PLAN_JSON
)

if mission_data is None:
    mission_data = {}


mission = mission_data.get(
    "mission",
    {}
)

route = mission_data.get(
    "route",
    []
)


# ============================================================
# CALCULATE RIPENESS DISTRIBUTION
# ============================================================

stage_counts = {
    "Stage 0 - Unripe": 0,
    "Stage 1 - Early Ripe": 0,
    "Stage 2 - Partially Ripe": 0,
    "Stage 3 - Ripe": 0
}


for row in all_predictions:

    stage = row.get(
        "ripeness_stage",
        ""
    )

    if stage in stage_counts:

        stage_counts[stage] += 1


# ============================================================
# FALLBACK USING HARVEST PLAN
# ============================================================

if not all_predictions:

    for target in harvest_plan:

        stage = target.get(
            "ripeness_stage",
            ""
        )

        if stage in stage_counts:

            stage_counts[stage] += 1


# ============================================================
# STATISTICS
# ============================================================

total_mangoes = len(
    all_predictions
)

harvestable_mangoes = len(
    harvest_plan
)

not_ready = max(
    0,
    total_mangoes -
    harvestable_mangoes
)


# If batch predictions are unavailable,
# use route information.

if total_mangoes == 0:

    total_mangoes = (
        sum(stage_counts.values())
    )

    not_ready = max(
        0,
        total_mangoes -
        harvestable_mangoes
    )


ripe_count = stage_counts[
    "Stage 3 - Ripe"
]


# ============================================================
# MISSION STATISTICS
# ============================================================

number_of_targets = mission.get(
    "number_of_targets",
    len(route)
)

flight_distance = mission.get(
    "total_distance_pixels",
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

total_mission_time = mission.get(
    "total_mission_time_seconds",
    0
)


# ============================================================
# PRIORITY COUNTS
# ============================================================

priority_counts = {
    "HIGH": 0,
    "MEDIUM": 0,
    "LOW": 0
}


for target in harvest_plan:

    priority = target.get(
        "priority",
        "MEDIUM"
    )

    if priority in priority_counts:

        priority_counts[priority] += 1


# ============================================================
# IMAGES
# ============================================================

integrated_image_base64 = image_to_base64(
    INTEGRATED_IMAGE
)

drone_image_base64 = image_to_base64(
    DRONE_IMAGE
)


# ============================================================
# TARGET TABLE
# ============================================================

target_rows = ""

for target in harvest_plan:

    target_id = target.get(
        "target_id",
        "-"
    )

    stage = target.get(
        "ripeness_stage",
        "-"
    )

    ripeness_conf = float(
        target.get(
            "ripeness_confidence",
            0
        )
    )

    detection_conf = float(
        target.get(
            "detection_confidence",
            0
        )
    )

    score = float(
        target.get(
            "harvest_score",
            0
        )
    )

    priority = target.get(
        "priority",
        "-"
    )

    decision = target.get(
        "decision",
        "-"
    )

    center = target.get(
        "center",
        {}
    )

    x = center.get(
        "x",
        "-"
    )

    y = center.get(
        "y",
        "-"
    )

    if priority == "HIGH":

        priority_class = "high"

    elif priority == "MEDIUM":

        priority_class = "medium"

    else:

        priority_class = "low"

    target_rows += f"""
    <tr>
        <td>{target_id}</td>
        <td>{stage}</td>
        <td>{ripeness_conf:.2f}</td>
        <td>{detection_conf:.2f}</td>
        <td>{score:.2f}</td>
        <td>
            <span class="priority {priority_class}">
                {priority}
            </span>
        </td>
        <td>{decision}</td>
        <td>({x}, {y})</td>
    </tr>
    """


if not target_rows:

    target_rows = """
    <tr>
        <td colspan="8">
            No harvest targets available.
        </td>
    </tr>
    """


# ============================================================
# HTML
# ============================================================

html = f"""
<!DOCTYPE html>

<html lang="en">

<head>

<meta charset="UTF-8">

<meta name="viewport"
      content="width=device-width, initial-scale=1.0">

<title>
AI-Based Autonomous Drone Harvest Dashboard
</title>

<style>

* {{
    box-sizing: border-box;
}}

body {{

    margin: 0;

    font-family:
        Arial,
        Helvetica,
        sans-serif;

    background:
        #f4f6f8;

    color:
        #1f2937;
}}

.header {{

    background:
        #111827;

    color:
        white;

    padding:
        28px 40px;

    text-align:
        center;
}}

.header h1 {{

    margin:
        0 0 8px 0;

    font-size:
        30px;
}}

.header p {{

    margin:
        0;

    color:
        #d1d5db;

    font-size:
        15px;
}}

.container {{

    max-width:
        1400px;

    margin:
        auto;

    padding:
        30px;
}}

.section-title {{

    font-size:
        21px;

    margin:
        30px 0 15px 0;
}}

.cards {{

    display:
        grid;

    grid-template-columns:
        repeat(4, 1fr);

    gap:
        18px;
}}

.card {{

    background:
        white;

    border-radius:
        12px;

    padding:
        22px;

    box-shadow:
        0 2px 8px
        rgba(0,0,0,0.08);
}}

.card-title {{

    font-size:
        14px;

    color:
        #6b7280;

    margin-bottom:
        10px;
}}

.card-value {{

    font-size:
        32px;

    font-weight:
        bold;
}}

.card-subtitle {{

    margin-top:
        6px;

    font-size:
        13px;

    color:
        #6b7280;
}}

.grid-2 {{

    display:
        grid;

    grid-template-columns:
        1fr 1fr;

    gap:
        20px;
}}

.panel {{

    background:
        white;

    border-radius:
        12px;

    padding:
        22px;

    box-shadow:
        0 2px 8px
        rgba(0,0,0,0.08);
}}

.bar-row {{

    display:
        flex;

    align-items:
        center;

    margin:
        14px 0;
}}

.bar-label {{

    width:
        180px;

    font-size:
        14px;
}}

.bar-container {{

    flex:
        1;

    height:
        24px;

    background:
        #e5e7eb;

    border-radius:
        12px;

    overflow:
        hidden;
}}

.bar {{

    height:
        100%;

    background:
        #2563eb;

    border-radius:
        12px;

    min-width:
        2px;
}}

.bar-value {{

    width:
        40px;

    text-align:
        right;

    font-weight:
        bold;
}}

.mission-grid {{

    display:
        grid;

    grid-template-columns:
        repeat(3, 1fr);

    gap:
        15px;
}}

.mission-item {{

    padding:
        18px;

    background:
        #f9fafb;

    border-radius:
        8px;

    text-align:
        center;
}}

.mission-value {{

    font-size:
        24px;

    font-weight:
        bold;
}}

.mission-label {{

    font-size:
        13px;

    color:
        #6b7280;

    margin-top:
        5px;
}}

.images {{

    display:
        grid;

    grid-template-columns:
        1fr 1fr;

    gap:
        20px;
}}

.image-panel img {{

    width:
        100%;

    max-height:
        600px;

    object-fit:
        contain;

    border-radius:
        8px;

    background:
        #111827;
}}

.image-caption {{

    margin-top:
        12px;

    font-weight:
        bold;

    text-align:
        center;
}}

table {{

    width:
        100%;

    border-collapse:
        collapse;

    background:
        white;
}}

th,
td {{

    padding:
        13px;

    border-bottom:
        1px solid #e5e7eb;

    text-align:
        center;

    font-size:
        14px;
}}

th {{

    background:
        #111827;

    color:
        white;
}}

.priority {{

    display:
        inline-block;

    padding:
        5px 10px;

    border-radius:
        15px;

    font-size:
        12px;

    font-weight:
        bold;
}}

.high {{

    background:
        #fee2e2;

    color:
        #991b1b;
}}

.medium {{

    background:
        #fef3c7;

    color:
        #92400e;
}}

.low {{

    background:
        #dcfce7;

    color:
        #166534;
}}

.status-box {{

    padding:
        18px;

    border-radius:
        10px;

    background:
        #ecfdf5;

    border:
        1px solid #a7f3d0;

    color:
        #065f46;

    font-weight:
        bold;

    margin-bottom:
        20px;
}}

.footer {{

    text-align:
        center;

    padding:
        30px;

    color:
        #6b7280;

    font-size:
        13px;
}}

@media(max-width: 900px) {{

    .cards,
    .grid-2,
    .images {{

        grid-template-columns:
            1fr;
    }}

    .mission-grid {{

        grid-template-columns:
            repeat(2, 1fr);
    }}

}}

@media(max-width: 600px) {{

    .container {{

        padding:
            15px;
    }}

    .cards,
    .mission-grid {{

        grid-template-columns:
            1fr;
    }}

    .bar-label {{

        width:
            120px;
    }}

    table {{

        font-size:
            11px;
    }}

}}

</style>

</head>


<body>


<div class="header">

    <h1>
        AI-Based Autonomous Drone Harvest System
    </h1>

    <p>
        Intelligent Mango Detection, Ripeness Assessment,
        Harvest Planning and Drone Mission Simulation
    </p>

</div>


<div class="container">


<div class="status-box">

    ✓ AI pipeline completed successfully —
    Detection → Ripeness Classification →
    Harvest Planning → Mission Planning →
    Drone Simulation

</div>


<!-- =====================================================
     OVERVIEW
====================================================== -->

<h2 class="section-title">
    System Overview
</h2>


<div class="cards">


<div class="card">

    <div class="card-title">
        TOTAL MANGOES DETECTED
    </div>

    <div class="card-value">
        {total_mangoes}
    </div>

    <div class="card-subtitle">
        Orchard image: {SELECTED_IMAGE}
    </div>

</div>


<div class="card">

    <div class="card-title">
        HARVESTABLE MANGOES
    </div>

    <div class="card-value">
        {harvestable_mangoes}
    </div>

    <div class="card-subtitle">
        Ripe targets selected
    </div>

</div>


<div class="card">

    <div class="card-title">
        NOT READY
    </div>

    <div class="card-value">
        {not_ready}
    </div>

    <div class="card-subtitle">
        Mangoes excluded from harvest
    </div>

</div>


<div class="card">

    <div class="card-title">
        HIGH PRIORITY
    </div>

    <div class="card-value">
        {priority_counts["HIGH"]}
    </div>

    <div class="card-subtitle">
        Harvest targets
    </div>

</div>


</div>


<!-- =====================================================
     RIPENESS
====================================================== -->

<h2 class="section-title">
    Ripeness Distribution
</h2>


<div class="panel">


<div class="bar-row">

    <div class="bar-label">
        Stage 0 - Unripe
    </div>

    <div class="bar-container">

        <div
            class="bar"
            style="width:
            {
                (stage_counts["Stage 0 - Unripe"]
                / max(1, total_mangoes)) * 100
            }%">
        </div>

    </div>

    <div class="bar-value">
        {stage_counts["Stage 0 - Unripe"]}
    </div>

</div>


<div class="bar-row">

    <div class="bar-label">
        Stage 1 - Early Ripe
    </div>

    <div class="bar-container">

        <div
            class="bar"
            style="width:
            {
                (stage_counts["Stage 1 - Early Ripe"]
                / max(1, total_mangoes)) * 100
            }%">
        </div>

    </div>

    <div class="bar-value">
        {stage_counts["Stage 1 - Early Ripe"]}
    </div>

</div>


<div class="bar-row">

    <div class="bar-label">
        Stage 2 - Partially Ripe
    </div>

    <div class="bar-container">

        <div
            class="bar"
            style="width:
            {
                (stage_counts["Stage 2 - Partially Ripe"]
                / max(1, total_mangoes)) * 100
            }%">
        </div>

    </div>

    <div class="bar-value">
        {stage_counts["Stage 2 - Partially Ripe"]}
    </div>

</div>


<div class="bar-row">

    <div class="bar-label">
        Stage 3 - Ripe
    </div>

    <div class="bar-container">

        <div
            class="bar"
            style="width:
            {
                (stage_counts["Stage 3 - Ripe"]
                / max(1, total_mangoes)) * 100
            }%">
        </div>

    </div>

    <div class="bar-value">
        {stage_counts["Stage 3 - Ripe"]}
    </div>

</div>


</div>


<!-- =====================================================
     MISSION
====================================================== -->

<h2 class="section-title">
    Autonomous Drone Mission
</h2>


<div class="panel">


<div class="mission-grid">


<div class="mission-item">

    <div class="mission-value">
        {number_of_targets}
    </div>

    <div class="mission-label">
        Harvest Targets
    </div>

</div>


<div class="mission-item">

    <div class="mission-value">
        {flight_distance:.1f}
    </div>

    <div class="mission-label">
        Flight Distance (pixels)
    </div>

</div>


<div class="mission-item">

    <div class="mission-value">
        {travel_time:.1f}s
    </div>

    <div class="mission-label">
        Travel Time
    </div>

</div>


<div class="mission-item">

    <div class="mission-value">
        {harvest_time:.1f}s
    </div>

    <div class="mission-label">
        Harvest Time
    </div>

</div>


<div class="mission-item">

    <div class="mission-value">
        {total_mission_time:.1f}s
    </div>

    <div class="mission-label">
        Total Mission Time
    </div>

</div>


<div class="mission-item">

    <div class="mission-value">
        {priority_counts["HIGH"]}
    </div>

    <div class="mission-label">
        High Priority Targets
    </div>

</div>


</div>


</div>


<!-- =====================================================
     VISUAL RESULTS
====================================================== -->

<h2 class="section-title">
    AI and Drone Simulation Results
</h2>


<div class="images">


<div class="panel image-panel">

    <img
        src="{integrated_image_base64}"
        alt="Integrated mango detection and ripeness result"
    >

    <div class="image-caption">
        Mango Detection + Ripeness Classification
    </div>

</div>


<div class="panel image-panel">

    <img
        src="{drone_image_base64}"
        alt="Autonomous drone harvest simulation"
    >

    <div class="image-caption">
        Autonomous Drone Harvest Route
    </div>

</div>


</div>


<!-- =====================================================
     HARVEST TARGET TABLE
====================================================== -->

<h2 class="section-title">
    Harvest Target Details
</h2>


<div class="panel">

<table>

<thead>

<tr>

    <th>Target</th>
    <th>Ripeness Stage</th>
    <th>Ripeness Confidence</th>
    <th>Detection Confidence</th>
    <th>Harvest Score</th>
    <th>Priority</th>
    <th>Decision</th>
    <th>Coordinates</th>

</tr>

</thead>


<tbody>

{target_rows}

</tbody>

</table>

</div>


</div>


<div class="footer">

    AI-Based Autonomous Drone Simulation
    for Ripened Fruit Detection

    <br>

    Mango Orchard Decision Support System

</div>


</body>

</html>
"""


# ============================================================
# SAVE DASHBOARD
# ============================================================

with open(
    OUTPUT_HTML,
    "w",
    encoding="utf-8"
) as file:

    file.write(html)


# ============================================================
# FINAL OUTPUT
# ============================================================

print()
print("=" * 70)
print("DASHBOARD GENERATED SUCCESSFULLY")
print("=" * 70)

print()

print(
    f"Selected image       : {SELECTED_IMAGE}"
)

print(
    f"Total mangoes        : {total_mangoes}"
)

print(
    f"Harvestable mangoes  : {harvestable_mangoes}"
)

print(
    f"Not ready            : {not_ready}"
)

print(
    f"High priority        : {priority_counts['HIGH']}"
)

print(
    f"Mission targets      : {number_of_targets}"
)

print()

print(
    "Dashboard saved to:"
)

print(
    OUTPUT_HTML
)

print()
print("=" * 70)