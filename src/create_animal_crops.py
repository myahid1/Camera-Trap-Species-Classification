import json
from collections import defaultdict
from pathlib import Path

from PIL import Image, ImageOps


PROJECT_ROOT = Path(__file__).resolve().parents[1]

LABELS_PATH = PROJECT_ROOT / "data" / "metadata" / "caltech_images_20210113.json"
BBOX_PATH = PROJECT_ROOT / "data" / "metadata" / "caltech_bboxes_20200316.json"

RAW_DIR = PROJECT_ROOT / "data" / "raw"
CROPS_DIR = PROJECT_ROOT / "data" / "crops"

SELECTED_SPECIES = [
    "deer",
    "coyote",
    "raccoon",
    "rabbit",
    "bird",
    "skunk",
    "cat",
    "rodent",
]

PADDING = 0.15
MIN_CROP_SIZE = 40


def safe_filename(file_name):
    return file_name.replace("/", "_").replace("\\", "_")


def load_json(path):
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def convert_bbox_to_pixels(bbox, image_width, image_height):
    x, y, w, h = bbox

    # Some datasets use normalised 0-1 boxes, some use pixel boxes.
    # This handles both.
    if max(bbox) <= 1.0:
        x = x * image_width
        y = y * image_height
        w = w * image_width
        h = h * image_height

    return x, y, w, h


def add_padding(x, y, w, h, image_width, image_height, padding=PADDING):
    pad_x = w * padding
    pad_y = h * padding

    left = max(0, int(x - pad_x))
    top = max(0, int(y - pad_y))
    right = min(image_width, int(x + w + pad_x))
    bottom = min(image_height, int(y + h + pad_y))

    return left, top, right, bottom


# Load metadata
labels_data = load_json(LABELS_PATH)
bbox_data = load_json(BBOX_PATH)

# Label metadata lookups
label_categories = {str(cat["id"]): cat["name"] for cat in labels_data["categories"]}
label_images = {str(img["id"]): img for img in labels_data["images"]}

# Map each image file_name to species
file_name_to_species = {}

for ann in labels_data["annotations"]:
    image_id = str(ann["image_id"])
    category_id = str(ann["category_id"])

    species = label_categories.get(category_id)

    if species in SELECTED_SPECIES:
        image_info = label_images.get(image_id)

        if image_info is not None:
            file_name = image_info["file_name"]
            file_name_to_species[file_name] = species


# Bbox metadata lookups
bbox_images = {str(img["id"]): img for img in bbox_data["images"]}

# Group bboxes by file name
file_name_to_bboxes = defaultdict(list)

for ann in bbox_data["annotations"]:
    image_id = str(ann["image_id"])
    image_info = bbox_images.get(image_id)

    if image_info is None:
        continue

    file_name = image_info["file_name"]
    bbox = ann.get("bbox")

    if bbox is not None:
        file_name_to_bboxes[file_name].append(bbox)


total_crops = 0
skipped_no_raw_image = 0
skipped_no_bbox = 0

for file_name, species in file_name_to_species.items():
    safe_name = safe_filename(file_name)

    raw_image_path = RAW_DIR / species / safe_name

    if not raw_image_path.exists():
        skipped_no_raw_image += 1
        continue

    bboxes = file_name_to_bboxes.get(file_name, [])

    if len(bboxes) == 0:
        skipped_no_bbox += 1
        continue

    image = Image.open(raw_image_path)
    image = ImageOps.exif_transpose(image)

    image_width, image_height = image.size

    for i, bbox in enumerate(bboxes):
        x, y, w, h = convert_bbox_to_pixels(bbox, image_width, image_height)

        left, top, right, bottom = add_padding(
            x, y, w, h, image_width, image_height
        )

        crop_width = right - left
        crop_height = bottom - top

        if crop_width < MIN_CROP_SIZE or crop_height < MIN_CROP_SIZE:
            continue

        crop = image.crop((left, top, right, bottom))

        output_folder = CROPS_DIR / species
        output_folder.mkdir(parents=True, exist_ok=True)

        output_name = f"{Path(safe_name).stem}_crop_{i}.jpg"
        output_path = output_folder / output_name

        crop.save(output_path, quality=95)

        total_crops += 1

print("\nCropping complete.")
print(f"Total crops created: {total_crops}")
print(f"Skipped because raw image not downloaded: {skipped_no_raw_image}")
print(f"Skipped because no bbox found: {skipped_no_bbox}")

print("\nCrop counts by species:")
for species in SELECTED_SPECIES:
    species_folder = CROPS_DIR / species
    count = len(list(species_folder.glob("*"))) if species_folder.exists() else 0
    print(f"{species}: {count}")