import os
import json
import cv2
import random
import numpy as np
from pathlib import Path
from pycocotools import mask as maskUtils

# Paths (update these)
IMAGE_DIR = "datasets/Combined/test/images/deepfish"
COCO_ANN_PATH = "datasets/DeepFish/Segmentation/test_rs.json"
OUTPUT_DIR = "datasets/Combined/test/visualized_bboxes"
NUM_SAMPLES = None  # Set to None to use all images

os.makedirs(OUTPUT_DIR, exist_ok=True)

def draw_annotations_on_image(image_path, annotations, image_id, category_id_map):
    image = cv2.imread(str(image_path))
    if image is None:
        print(f"Warning: Could not read {image_path}")
        return None

    for ann in annotations:
        if ann['image_id'] != image_id:
            continue

        # --- Draw Segmentation Mask ---
        if 'segmentation' in ann:
            if isinstance(ann['segmentation'], dict):  # RLE
                rle = ann['segmentation']
                if isinstance(rle['counts'], list):
                    rle = maskUtils.frPyObjects(rle, ann['segmentation']['size'][0], ann['segmentation']['size'][1])
                mask = maskUtils.decode(rle)
            else:  # Polygon
                mask = np.zeros(image.shape[:2], dtype=np.uint8)
                for seg in ann['segmentation']:
                    pts = np.array(seg, dtype=np.int32).reshape(-1, 2)
                    cv2.fillPoly(mask, [pts], color=1)
            color = (0, 255, 0)  # Green
            image[mask == 1] = image[mask == 1] * 0.5 + np.array(color) * 0.5

        # --- Draw Bounding Box ---
        x, y, w, h = map(int, ann['bbox'])
        area = int(ann['area'])
        cat_id = ann['category_id']
        cat_name = category_id_map.get(cat_id, "Unknown")

        cv2.rectangle(image, (x, y), (x + w, y + h), (0, 0, 255), 2)

        # Label
        label = f"{cat_name}, area={area}"
        (text_width, text_height), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(image, (x, y - text_height - baseline - 4), (x + text_width, y), (0, 0, 255), cv2.FILLED)
        cv2.putText(image, label, (x, y - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

    return image

def main():
    with open(COCO_ANN_PATH, 'r') as f:
        coco = json.load(f)

    image_id_map = {img['id']: img['file_name'] for img in coco['images']}
    category_id_map = {cat['id']: cat['name'] for cat in coco.get('categories', [])}

    image_ids = list(image_id_map.keys())
    if NUM_SAMPLES is not None:
        image_ids = random.sample(image_ids, min(NUM_SAMPLES, len(image_ids)))

    for image_id in image_ids:
        file_name = image_id_map[image_id]
        image_path = Path(file_name)

        if not image_path.exists():
            print(f"Image not found: {image_path}")
            continue

        img_with_ann = draw_annotations_on_image(image_path, coco['annotations'], image_id, category_id_map)
        if img_with_ann is None:
            continue

        out_path = Path(OUTPUT_DIR) / image_path.name
        cv2.imwrite(str(out_path), img_with_ann)
        print(f"Saved {out_path}")

if __name__ == "__main__":
    main()