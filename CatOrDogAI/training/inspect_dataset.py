
from pathlib import Path
from PIL import Image

# Locate the dataset folder
project_path = Path(__file__).resolve().parent.parent
dataset_path = project_path / "dataset"

categories = ["cats", "dogs"]
splits = ["train", "test"]

valid_extensions = {".jpg", ".jpeg", ".png"}

for split in splits:
    print(f"\n========== {split.upper()} DATASET ==========")

    for category in categories:
        folder = dataset_path / split / category

        if not folder.exists():
            print(f"Missing folder: {folder}")
            continue

        valid_count = 0
        invalid_count = 0

        for file in folder.iterdir():

            if file.suffix.lower() not in valid_extensions:
                continue

            try:
                with Image.open(file) as img:
                    img.verify()

                valid_count += 1

            except Exception:
                invalid_count += 1

        print(f"\n{category.upper()}")
        print(f"Valid images: {valid_count}")
        print(f"Invalid images: {invalid_count}")

print("\nDataset inspection complete!")

