import json
import random
import urllib.request
from collections import defaultdict
from pathlib import Path

# This makes paths work even if you run the script from another folder
PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Your extracted metadata file
METADATA_PATH = PROJECT_ROOT / "data" / "metadata" / "caltech_images_20210113.json"

# Where downloaded images will be saved
OUTPUT_DIR = PROJECT_ROOT / "data" / "raw"

# Image base URL from LILA
BASE_URL = "https://lilawildlife.blob.core.windows.net/lila-wildlife/caltech-unzipped/cct_images"

SELECTED_SPECIES = [
    "deer",
    "coyote",
    "raccoon",
    "rabbit",
    "bird",
    "skunk",
    "cat",
    "rodent"
]

IMAGES_PER_CLASS = 300
random.seed(42)


def download_file(url, output_path):
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if output_path.exists():
        print(f"Already exists: {output_path}")
        return

    try:
        urllib.request.urlretrieve(url, output_path)
        print(f"Downloaded: {output_path}")
    except Exception as e:
        print(f"Failed: {url}")
        print(f"Error: {e}")


# Check that metadata file exists
if not METADATA_PATH.exists():
    raise FileNotFoundError(
        f"Metadata file not found at: {METADATA_PATH}\n"
        "Check that caltech_images_20210113.json is inside data/metadata/"
    )


# Load metadata
with open(METADATA_PATH, "r", encoding="utf-8") as f:
    data = json.load(f)


# Create lookup dictionaries
categories = {str(cat["id"]): cat["name"] for cat in data["categories"]}
images = {str(img["id"]): img for img in data["images"]}

species_to_images = defaultdict(list)
seen_images = defaultdict(set)


# Group images by species
for ann in data["annotations"]:
    category_id = str(ann["category_id"])
    image_id = str(ann["image_id"])

    category_name = categories.get(category_id)

    if category_name in SELECTED_SPECIES and image_id in images:
        image_info = images[image_id]

        # Avoid duplicate images in the same species folder
        if image_id not in seen_images[category_name]:
            species_to_images[category_name].append(image_info)
            seen_images[category_name].add(image_id)


# Show available categories
print("\nAvailable categories in dataset:")
for category in sorted(set(categories.values())):
    print(f"- {category}")


# Download selected images
for species in SELECTED_SPECIES:
    image_list = species_to_images[species]
    random.shuffle(image_list)

    selected_images = image_list[:IMAGES_PER_CLASS]

    print(f"\n{species}: found {len(image_list)} images")
    print(f"{species}: downloading {len(selected_images)} images")

    if len(selected_images) == 0:
        print(f"No images found for species: {species}")
        continue

    for img in selected_images:
        file_name = img["file_name"]

        image_url = f"{BASE_URL}/{file_name}"

        # Convert paths like folder/image.jpg into safe filenames
        safe_name = file_name.replace("/", "_").replace("\\", "_")

        output_path = OUTPUT_DIR / species / safe_name

        download_file(image_url, output_path)


print("\nDone downloading selected species images.")