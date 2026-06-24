import shutil
import random
from pathlib import Path

# Makes paths work no matter where you run the script from
PROJECT_ROOT = Path(__file__).resolve().parents[1]

CROPS_DIR = PROJECT_ROOT / "data" / "crops"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed_crops"

TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15

random.seed(42)


def get_image_files(folder):
    image_extensions = ["*.jpg", "*.jpeg", "*.png"]

    image_paths = []
    for ext in image_extensions:
        image_paths.extend(folder.glob(ext))

    return image_paths


def copy_images(image_paths, destination_folder):
    destination_folder.mkdir(parents=True, exist_ok=True)

    for image_path in image_paths:
        shutil.copy2(image_path, destination_folder / image_path.name)


# Check if crops folder exists
if not CROPS_DIR.exists():
    raise FileNotFoundError(f"Crops folder not found: {CROPS_DIR}")


# Remove old processed_crops folder so the split is clean
if PROCESSED_DIR.exists():
    shutil.rmtree(PROCESSED_DIR)


print("Splitting cropped dataset...\n")

for species_folder in CROPS_DIR.iterdir():
    if not species_folder.is_dir():
        continue

    species = species_folder.name
    image_paths = get_image_files(species_folder)

    if len(image_paths) == 0:
        print(f"Skipping {species}: no images found")
        continue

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

    print(
        f"{species}: total={total}, "
        f"train={len(train_images)}, "
        f"val={len(val_images)}, "
        f"test={len(test_images)}"
    )


print("\nCropped dataset split complete.")
print(f"Saved to: {PROCESSED_DIR}")