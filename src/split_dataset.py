import shutil
import random
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

TRAIN_RATIO = 0.7
VAL_RATIO = 0.15
TEST_RATIO = 0.15

random.seed(42)


def copy_images(image_paths, destination_folder):
    destination_folder.mkdir(parents=True, exist_ok=True)

    for image_path in image_paths:
        shutil.copy2(image_path, destination_folder / image_path.name)


for species_folder in RAW_DIR.iterdir():
    if not species_folder.is_dir():
        continue

    species = species_folder.name
    image_paths = list(species_folder.glob("*"))
    random.shuffle(image_paths)

    total = len(image_paths)
    train_end = int(total * TRAIN_RATIO)
    val_end = train_end + int(total * VAL_RATIO)

    train_images = image_paths[:train_end]
    val_images = image_paths[train_end:val_end]
    test_images = image_paths[val_end:]

    copy_images(train_images, PROCESSED_DIR / "train" / species)
    copy_images(val_images, PROCESSED_DIR / "val" / species)
    copy_images(test_images, PROCESSED_DIR / "test" / species)

    print(f"{species}: train={len(train_images)}, val={len(val_images)}, test={len(test_images)}")

print("Dataset split complete.")