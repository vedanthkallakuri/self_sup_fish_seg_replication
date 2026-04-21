import os
import random
import json
from tqdm import tqdm
from PIL import Image
import numpy as np
import pycocotools.mask as maskUtils
from skimage import measure

# Paths
DEEPFISH_JSON = "datasets/DeepFish/Segmentation/train_rs.json"
SEAGRASS_PATH = "datasets/YoutubeVos/train"
OUTPUT_ANNOTATION_DIR = "/home/vkallaku/queensland/datasets/Experiment/withVOS"
os.makedirs(OUTPUT_ANNOTATION_DIR, exist_ok=True)

# Load base DeepFish COCO JSON
with open(DEEPFISH_JSON) as f:
    deepfish_coco = json.load(f)

# Index current max IDs to avoid conflicts
max_image_id = max(img["id"] for img in deepfish_coco["images"])
max_ann_id = max(ann["id"] for ann in deepfish_coco["annotations"])

# Load Seagrass image-mask pairs
def load_dataset(dataset_path):
    image_dir = os.path.join(dataset_path, "images")
    mask_dir = os.path.join(dataset_path, "mva_pseudolabels_first_50_thresh")
    entries = []
    for fname in os.listdir(image_dir):
        if fname.endswith(".jpg"):
            base = os.path.splitext(fname)[0]
            img_path = os.path.join(image_dir, base + ".jpg")
            mask_path = os.path.join(mask_dir, base + ".png")
            if os.path.exists(mask_path):
                entries.append((img_path, mask_path, base))
    return sorted(entries)

def binary_mask_to_annotations(binary_mask, image_id, category_id, starting_ann_id):
    labeled_mask = measure.label(binary_mask)
    annotations = []
    ann_id = starting_ann_id

    for region_label in np.unique(labeled_mask):
        if region_label == 0:
            continue  # skip background

        instance_mask = (labeled_mask == region_label).astype(np.uint8)
        pos = np.where(instance_mask)
        xmin = int(np.min(pos[1]))
        xmax = int(np.max(pos[1]))
        ymin = int(np.min(pos[0]))
        ymax = int(np.max(pos[0]))
        width = xmax - xmin
        height = ymax - ymin
        area = int(np.sum(instance_mask))

        rle = maskUtils.encode(np.asfortranarray(instance_mask))
        rle["counts"] = rle["counts"].decode("ascii")

        annotation = {
            "id": ann_id,
            "image_id": image_id,
            "category_id": category_id,
            "segmentation": rle,
            "bbox": [xmin, ymin, width, height],
            "area": area,
            "iscrowd": 0
        }
        annotations.append(annotation)
        ann_id += 1

    return annotations

# Load Seagrass entries
seagrass_entries = load_dataset(SEAGRASS_PATH)
random.shuffle(seagrass_entries)

# Define cumulative split sizes
# seagrass_splits = [1500, 2250, 3000, 3750]
seagrass_splits = [400]

for split in seagrass_splits:
    print(f"\nProcessing Seagrass split: {split}")
    subset = seagrass_entries[:split]

    # Copy DeepFish base COCO
    merged_coco = {
        "images": deepfish_coco["images"].copy(),
        "annotations": deepfish_coco["annotations"].copy(),
        "categories": deepfish_coco["categories"]
    }

    image_id = max_image_id + 1
    ann_id = max_ann_id + 1

    for img_path, mask_path, base in tqdm(subset, desc=f"Adding {split} Seagrass"):
        img = Image.open(img_path)
        width, height = img.size

        merged_coco["images"].append({
            "id": image_id,
            "file_name": os.path.relpath(img_path),
            "width": width,
            "height": height,
        })

        mask = Image.open(mask_path).convert("L")
        binary_mask = np.array(mask) > 127

        ann = binary_mask_to_annotations(binary_mask, image_id, 1, ann_id)
        if ann:
            merged_coco["annotations"].extend(ann)
            ann_id += len(ann)

        image_id += 1

    out_path = os.path.join(OUTPUT_ANNOTATION_DIR, f"DeepFish_Seagrass_{split}.json")
    with open(out_path, "w") as f:
        json.dump(merged_coco, f, indent=4)

    print(f"Saved merged COCO JSON: {out_path}")