from pathlib import Path
from collections import Counter

root = Path(r".\datasets\mango_orchad_v4")

class_counts = Counter()
empty_labels = []
bad_labels = []
label_files = list(root.glob("**/labels/*.txt"))

for label_file in label_files:
    text = label_file.read_text().strip()

    if not text:
        empty_labels.append(str(label_file))
        continue

    for line in text.splitlines():
        parts = line.split()

        if len(parts) != 5:
            bad_labels.append(str(label_file))
            continue

        try:
            cls = int(parts[0])
            values = [float(x) for x in parts[1:]]

            if cls != 0:
                bad_labels.append(str(label_file))

            if any(v < 0 or v > 1 for v in values):
                bad_labels.append(str(label_file))

            if values[2] <= 0 or values[3] <= 0:
                bad_labels.append(str(label_file))

            class_counts[cls] += 1

        except Exception:
            bad_labels.append(str(label_file))

print()
print("========== ORCHARD V4 ANNOTATION CHECK ==========")
print("Class counts:", class_counts)
print("Empty labels:", len(empty_labels))
print("Bad labels:", len(bad_labels))
print("Total label files:", len(label_files))

if empty_labels:
    print()
    print("Empty label files:")
    for x in empty_labels:
        print(x)

if bad_labels:
    print()
    print("Bad label files:")
    for x in sorted(set(bad_labels)):
        print(x)

print("==================================================")