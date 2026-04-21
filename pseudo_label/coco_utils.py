import os
import cv2
import json
import random
import pandas as pd
import numpy as np
from pathlib import Path
from collections import defaultdict
from pycocotools import mask as maskUtils
from PIL import Image
from skimage import measure

def sort_coco_sizes(coco_ann_path):
    ''' Sorts COCO annotations by size categories based on area thresholds.
    Args:
        coco_ann_path (str): Path to the COCO annotation file.
    Returns:
        None: Prints sorted annotations to the console.
    '''
    
    SMALL_AREA = 32 ** 2      # 1024
    LARGE_AREA = 96 ** 2      # 9216

    with open(coco_ann_path, 'r') as f:
        coco = json.load(f)

    image_id_to_filename = {img['id']: img['file_name'] for img in coco['images']}

    size_buckets = {
        'small': [],
        'medium': [],
        'large': []
    }

    for ann in coco['annotations']:
        area = ann['area']
        image_id = ann['image_id']
        file_name = image_id_to_filename.get(image_id)

        if file_name is None:
            continue

        entry = (file_name, area)

        if area < SMALL_AREA:
            size_buckets['small'].append(entry)
        elif area < LARGE_AREA:
            size_buckets['medium'].append(entry)
        else:
            size_buckets['large'].append(entry)

    # Print results
    for size in ['small', 'medium', 'large']:
        print(f"\n--- {size.upper()} ({len(size_buckets[size])} annotations) ---")
        for fname, area in sorted(size_buckets[size]):
            print(f"{fname} - area: {area}")


def visualize_coco_annotations(
    image_dir,
    coco_ann_path,
    output_dir,
    num_samples=None
):
    ''' Visualizes COCO annotations on images.
    Args:
        image_dir (str): Directory containing images.
        coco_ann_path (str): Path to the COCO annotation file.
        output_dir (str): Directory to save annotated images.
        num_samples (int, optional): Number of images to sample. If None, all images are processed.
    Returns:
        None: Saves annotated images to the output directory.
    '''
    
    os.makedirs(output_dir, exist_ok=True)

    with open(coco_ann_path, 'r') as f:
        coco = json.load(f)

    image_id_map = {img['id']: img['file_name'] for img in coco['images']}
    category_id_map = {cat['id']: cat['name'] for cat in coco.get('categories', [])}

    image_ids = list(image_id_map.keys())
    if num_samples is not None:
        from random import sample
        image_ids = sample(image_ids, min(num_samples, len(image_ids)))

    for image_id in image_ids:
        file_name = image_id_map[image_id]
        image_path = Path(image_dir) / file_name

        if not image_path.exists():
            print(f"Image not found: {image_path}")
            continue

        image = cv2.imread(str(image_path))
        if image is None:
            print(f"Warning: Could not read {image_path}")
            continue

        for ann in coco['annotations']:
            if ann['image_id'] != image_id:
                continue

            # Draw segmentation mask
            if 'segmentation' in ann:
                if isinstance(ann['segmentation'], dict):  # RLE
                    rle = ann['segmentation']
                    if isinstance(rle['counts'], list):
                        rle = maskUtils.frPyObjects(rle, rle['size'][0], rle['size'][1])
                    mask = maskUtils.decode(rle)
                else:  # Polygon
                    mask = np.zeros(image.shape[:2], dtype=np.uint8)
                    for seg in ann['segmentation']:
                        pts = np.array(seg, dtype=np.int32).reshape(-1, 2)
                        cv2.fillPoly(mask, [pts], color=1)
                color = (0, 255, 0)
                image[mask == 1] = image[mask == 1] * 0.5 + np.array(color) * 0.5

            # Draw bounding box
            x, y, w, h = map(int, ann['bbox'])
            # area = int(ann['area'])
            cat_id = ann['category_id']
            cat_name = category_id_map.get(cat_id, "Unknown")

            cv2.rectangle(image, (x, y), (x + w, y + h), (0, 0, 255), 2)

            label = f"{cat_name}"
            (text_width, text_height), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            cv2.rectangle(image, (x, y - text_height - baseline - 4), (x + text_width, y), (0, 0, 255), cv2.FILLED)
            cv2.putText(image, label, (x, y - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

        out_path = Path(output_dir) / image_path.name
        cv2.imwrite(str(out_path), image)
        print(f"Saved {out_path}")


def binary_mask_to_annotations(binary_mask, image_id, category_id, starting_ann_id, min_area=25):
    labeled_mask = measure.label(binary_mask)
    annotations = []
    ann_id = starting_ann_id

    for region_label in np.unique(labeled_mask):
        if region_label == 0:
            continue  # skip background

        instance_mask = (labeled_mask == region_label).astype(np.uint8)
        area = int(np.sum(instance_mask))

        if area < min_area:
            continue  # skip small/noisy regions

        pos = np.where(instance_mask)
        xmin = int(np.min(pos[1]))
        xmax = int(np.max(pos[1]))
        ymin = int(np.min(pos[0]))
        ymax = int(np.max(pos[0]))
        width = xmax - xmin
        height = ymax - ymin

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

def generate_coco_from_masks(rgb_img_dir, mask_dir, output_json_path, category_id=1, category_name="fish"):
    coco = {"images": [], "annotations": [], "categories": [{"id": category_id, "name": category_name}]}
    ann_id = 1

    for img_id, fname in enumerate(sorted(os.listdir(mask_dir)), 1):
        if not fname.lower().endswith(('.jpg', '.png')):
            continue

        base = os.path.splitext(fname)[0]
        img_path = os.path.join(rgb_img_dir, base + '.jpg')
        if not os.path.exists(img_path):
            continue

        img = Image.open(img_path)
        w, h = img.size
        mask = np.array(Image.open(os.path.join(mask_dir, fname)).convert("L"))
        binary_mask = (mask > 128).astype(np.uint8)

        image_entry = {
            "id": img_id,
            "file_name": os.path.relpath(img_path),
            "width": w,
            "height": h
        }
        coco["images"].append(image_entry)

        annotations = binary_mask_to_annotations(binary_mask, img_id, category_id, ann_id)
        coco["annotations"].extend(annotations)
        ann_id += len(annotations)

    with open(output_json_path, "w") as f:
        json.dump(coco, f, indent=2)

    print(f"Saved {len(coco['images'])} images and {len(coco['annotations'])} annotations to {output_json_path}")

def generate_coco_from_masks_csv(csv_path, rgb_img_dir, mask_root_dir, output_json_path, category_id=1, category_name="fish"):
    coco = {"images": [], "annotations": [], "categories": [{"id": category_id, "name": category_name}]}
    ann_id = 1

    df = pd.read_csv(csv_path)
    for img_id, row in enumerate(df.itertuples(index=False), 1):
        fname = row.ID if isinstance(row, tuple) else row[0]
        fname = fname.strip()

        # Determine subfolder
        # subfolder = "empty" if ("NF" in fname or "no_fish" in fname) else "valid"
        # mask_path = os.path.join(mask_root_dir, subfolder, fname + ".png")
        mask_path = os.path.join(mask_root_dir, fname + ".png")

        if not os.path.exists(mask_path):
            print(f"Skipping missing mask: {mask_path}")
            continue

        base = os.path.splitext(fname)[0]
        # img_path = os.path.join(rgb_img_dir, subfolder, base + ".jpg")
        img_path = os.path.join(rgb_img_dir, base + ".jpg")

        if not os.path.exists(img_path):
            print(f"Skipping missing image: {img_path}")
            continue

        img = Image.open(img_path)
        w, h = img.size
        mask = np.array(Image.open(mask_path).convert("L"))
        binary_mask = (mask > 128).astype(np.uint8)

        image_entry = {
            "id": img_id,
            "file_name": os.path.relpath(img_path),
            "width": w,
            "height": h
        }
        coco["images"].append(image_entry)

        annotations = binary_mask_to_annotations(binary_mask, img_id, category_id, ann_id)
        coco["annotations"].extend(annotations)
        ann_id += len(annotations)

    with open(output_json_path, "w") as f:
        json.dump(coco, f, indent=2)

    print(f"Saved {len(coco['images'])} images and {len(coco['annotations'])} annotations to {output_json_path}")


generate_coco_from_masks_csv(
    "datasets/DeepFish/Segmentation/train.csv",
    "datasets/DeepFish/Segmentation/images",
    "datasets/DeepFish/Segmentation/pseudolabels",
    "datasets/DeepFish/Segmentation/train.json",
)

generate_coco_from_masks_csv(
    "datasets/DeepFish/Segmentation/test.csv",
    "datasets/DeepFish/Segmentation/images",
    "datasets/DeepFish/Segmentation/masks",
    "datasets/DeepFish/Segmentation/test.json",
)

# visualize_coco_annotations("", "solov2_fish/deepfish_v1_final_epoch_30/predictions.json", "datasets/DeepFish/predictions_visualize")

# sort_coco_sizes("datasets/DeepFish/Segmentation/test_rs.json")
# sort_coco_sizes("datasets/DeepFish/Segmentation/train_rs.json")
# sort_coco_sizes("datasets/DeepFish/Segmentation/all.json")

