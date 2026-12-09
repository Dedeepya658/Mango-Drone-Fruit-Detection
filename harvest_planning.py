from pathlib import Path
import json

print("=" * 70)
print("INTELLIGENT HARVEST PLANNING")
print("=" * 70)


# =========================================================
# CONFIGURATION
# =========================================================

OUTPUT_DIR = Path(
    r".\results\harvest_planning"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# =========================================================
# HARVEST TARGETS
# =========================================================
# These values come from the current integration result.
#
# Mango 11 was identified as:
# Stage 3 - Ripe
# Ripeness confidence: 0.91
# Detection confidence: 0.48
# Center: (994, 1715)
# Decision: HARVEST
#
# Later, these values can be connected directly to the
# detection + ripeness pipeline.


harvest_targets = [

    {
        "id": 11,

        "ripeness_stage":
            "Stage 3 - Ripe",

        "ripeness_confidence":
            0.91,

        "detection_confidence":
            0.48,

        "center":
            {
                "x": 994,
                "y": 1715
            },

        "decision":
            "HARVEST"
    }

]


# =========================================================
# PRIORITY CALCULATION
# =========================================================

def calculate_priority(target):

    ripeness = target[
        "ripeness_confidence"
    ]

    detection = target[
        "detection_confidence"
    ]

    score = (
        ripeness * 0.7
        +
        detection * 0.3
    )

    if score >= 0.75:

        priority = "HIGH"

    elif score >= 0.50:

        priority = "MEDIUM"

    else:

        priority = "LOW"

    return round(score, 2), priority


# =========================================================
# GENERATE HARVEST PLAN
# =========================================================

harvest_plan = []


for target in harvest_targets:

    score, priority = (
        calculate_priority(target)
    )

    planned_target = {

        "target_id":
            target["id"],

        "ripeness_stage":
            target["ripeness_stage"],

        "ripeness_confidence":
            target["ripeness_confidence"],

        "detection_confidence":
            target["detection_confidence"],

        "center":
            {
                "x": target["center"]["x"],
                "y": target["center"]["y"]
            },

        "harvest_score":
            score,

        "priority":
            priority,

        "decision":
            target["decision"]
    }

    harvest_plan.append(
        planned_target
    )


# =========================================================
# SORT TARGETS
# =========================================================

harvest_plan.sort(
    key=lambda x: x["harvest_score"],
    reverse=True
)


# =========================================================
# DISPLAY HARVEST PLAN
# =========================================================

print()
print("HARVEST TARGETS")
print("-" * 70)


for target in harvest_plan:

    print()

    print(
        f"Target {target['target_id']}"
    )

    print(
        f"  Ripeness           : "
        f"{target['ripeness_stage']}"
    )

    print(
        f"  Ripeness confidence: "
        f"{target['ripeness_confidence']:.2f}"
    )

    print(
        f"  Detection confidence: "
        f"{target['detection_confidence']:.2f}"
    )

    print(
        f"  Center location    : "
        f"({target['center']['x']}, "
        f"{target['center']['y']})"
    )

    print(
        f"  Priority           : "
        f"{target['priority']}"
    )

    print(
        f"  Harvest score      : "
        f"{target['harvest_score']:.2f}"
    )

    print(
        f"  Action             : "
        f"{target['decision']}"
    )


# =========================================================
# SUMMARY
# =========================================================

print()
print("=" * 70)
print("HARVEST PLAN SUMMARY")
print("=" * 70)

print(
    f"Total harvest targets : "
    f"{len(harvest_plan)}"
)

high = sum(
    1
    for x in harvest_plan
    if x["priority"] == "HIGH"
)

medium = sum(
    1
    for x in harvest_plan
    if x["priority"] == "MEDIUM"
)

low = sum(
    1
    for x in harvest_plan
    if x["priority"] == "LOW"
)

print(
    f"High priority         : {high}"
)

print(
    f"Medium priority       : {medium}"
)

print(
    f"Low priority          : {low}"
)


# =========================================================
# SAVE JSON
# =========================================================

json_file = (
    OUTPUT_DIR /
    "harvest_plan.json"
)


with open(
    json_file,
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        harvest_plan,
        f,
        indent=4
    )


print()
print(
    "Harvest plan saved to:"
)

print(
    json_file
)

print()
print("=" * 70)
print("HARVEST PLANNING COMPLETE")
print("=" * 70)