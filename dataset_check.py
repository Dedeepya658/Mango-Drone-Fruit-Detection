from pathlib import Path

BASE = Path("datasets")

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG"}


def count_images(folder):
    if not folder.exists():
        return 0

    return sum(
        1
        for file in folder.rglob("*")
        if file.is_file() and file.suffix in IMAGE_EXTENSIONS
    )


def show_dataset(name, path):
    print("\n" + "=" * 50)
    print(name)
    print("=" * 50)
    print("Path:", path)
    print("Exists:", path.exists())
    print("Images:", count_images(path))


show_dataset("MANGO DETECTION", BASE / "detection")
show_dataset("MANGO RIPENESS", BASE / "ripeness")
show_dataset("ORCHARD", BASE / "orchard")

print("\nDataset inspection completed.")