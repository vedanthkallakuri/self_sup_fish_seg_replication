import os
import sys
import cv2
import json
import shutil
import numpy as np
from tqdm import tqdm
from PIL import Image
from glob import glob
from pycocotools.coco import COCO
from pycocotools import mask as maskUtils
root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if root not in sys.path:
    sys.path.append(root)
from pseudo_label.generate_pseudolabels_utils import overlay_mask_on_image


RGB_IMG_DIR = "datasets/Combined/test/images/yvos"
MASK_DIR = "datasets/Combined/test/masks/yvos"
OUTPUT_DIR = "mask_debug_vis"
OUTPUT_JSON_PATH = "datasets/Combined/test/annotations_yvos.json"
COCO_ANN_PATH = "datasets/Combined/train/annotations.json"

#### COUNT NUMBER OF FILES IN A FOLDER ####
def count_files(folder):
    # Allowed image extensions
    image_exts = ('.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.gif')
    count = sum(1 for f in os.listdir(folder) if f.lower().endswith(image_exts))
    print(f"Number of images in '{folder}': {count}")

#### CREATE COCO ANNOTATIONS FILE FROM PNG BINARY (0/255) MASKS ####
def masks_to_coco(
    rgb_img_dir=RGB_IMG_DIR,
    mask_dir=MASK_DIR,
    output_json_path=OUTPUT_JSON_PATH
):
    coco = {
        "images": [],
        "annotations": [],
        "categories": [{"id": 1, "name": "fish"}],
    }
    ann_id = 1
    for img_id, img_fname in enumerate(sorted(os.listdir(mask_dir)), start=1):
        if not img_fname.lower().endswith((".jpg",".png")): continue
        img_fname_jpg = os.path.splitext(img_fname)[0] + '.jpg'
        img = Image.open(os.path.join(rgb_img_dir, img_fname_jpg))
        w, h = img.size
        
        coco["images"].append({
            "id": img_id,
            "file_name": img_fname_jpg,
            "width": w,
            "height": h,
        })

        mask_fname = img_fname.rsplit(".",1)[0] + ".png"
        mask = np.array(Image.open(os.path.join(mask_dir, mask_fname)).convert("L"))
        binary = (mask > 128).astype(np.uint8)
        rle = maskUtils.encode(np.asfortranarray(binary))
        rle["counts"] = rle["counts"].decode("ascii")

        # Compute bbox and area from RLE
        area = maskUtils.area(rle)
        bbox = maskUtils.toBbox(rle).tolist()

        # Add annotation
        coco["annotations"].append({
            "id": ann_id,
            "image_id": img_id,
            "category_id": 1,
            "segmentation": rle,
            "area": float(area),
            "bbox": bbox,
            "iscrowd": 0,
        })
        
        ann_id += 1

    with open(output_json_path, "w") as f:
        json.dump(coco, f, indent=2)

    print(f"Wrote {len(coco['images'])} images and {len(coco['annotations'])} annotations to", output_json_path)

#### DRAW MASKS FROM COCO ANNOTATIONS JSON AND OVERLAY OVER RGB IMAGES FOR VISUALIZATION ####
def draw_coco_masks(
    coco_ann_path=COCO_ANN_PATH, 
    rgb_img_dir=RGB_IMG_DIR, 
    output_dir=OUTPUT_DIR,
    num_images=10,
    color=(0, 255, 0)
):
    os.makedirs(output_dir, exist_ok=True)
    coco = COCO(coco_ann_path)
    img_ids = coco.getImgIds()

    for img_id in img_ids[:num_images]:
        img_info = coco.loadImgs(img_id)[0]
        file_path = os.path.join(rgb_img_dir, img_info['file_name'])
        img = cv2.imread(file_path)
        
        if img is None:
            print(f"Failed to load: {file_path}")
            continue
        
        ann_ids = coco.getAnnIds(imgIds=img_id)
        anns = coco.loadAnns(ann_ids)
        overlay = img.copy()
        
        for ann in anns:
            segm = ann.get('segmentation', None)
            
            # Polygon mask
            if isinstance(segm, list):
                for polygon in segm:
                    pts = np.array(polygon).reshape(-1, 2).astype(np.int32)
                    cv2.polylines(overlay, [pts], isClosed=True, color=color, thickness=2)
                    cv2.fillPoly(overlay, [pts], color=(0, 255, 0, 50))

            # RLE Mask
            elif isinstance(segm, dict):
                mask = maskUtils.decode(segm)
                overlay[mask == 1] = (0, 255, 0)

            else:
                print(f"Unknown segmentation type for ann_id {ann['id']}")
                continue

        out_path = os.path.join(output_dir, img_info['file_name'])
        cv2.imwrite(out_path, overlay)
        print(f"Saved: {out_path}")

#### COPY AND SAVE IMAGES WHICH CORRESPOND TO SPECIFIC MASKS IN GIVEN PATH ####
def save_image_from_mask_name(
    rgb_img_dir=RGB_IMG_DIR,
    mask_dir=MASK_DIR,
    output_dir = OUTPUT_DIR
):
    os.makedirs(output_dir, exist_ok=True)
    mask_filenames = set(os.listdir(mask_dir))
    for fname in os.listdir(rgb_img_dir):
        if os.path.splitext(fname)[0] + '.png' in mask_filenames:
            src = os.path.join(rgb_img_dir, fname)
            dst = os.path.join(output_dir, fname)
            shutil.copy2(src, dst)
            print(f"Copied {fname}")
            
            
####

def save_image_from_mask_name(
    rgb_img_dir=RGB_IMG_DIR,
    mask_dir=MASK_DIR,
    output_dir = OUTPUT_DIR
):
    os.makedirs(output_dir, exist_ok=True)
    mask_filenames = set(os.listdir(mask_dir))
    for fname in os.listdir(rgb_img_dir):
        if os.path.splitext(fname)[0] + '.png' in mask_filenames:
            src = os.path.join(rgb_img_dir, fname)
            dst = os.path.join(output_dir, fname)
            shutil.copy2(src, dst)
            print(f"Copied {fname}")
            

def save_mask_from_image_name(
    rgb_img_dir=RGB_IMG_DIR,
    mask_dir=MASK_DIR,
    output_dir=OUTPUT_DIR
):
    os.makedirs(output_dir, exist_ok=True)
    image_filenames = set(os.listdir(rgb_img_dir))

    for fname in os.listdir(mask_dir):
        base_name = os.path.splitext(fname)[0] + '.jpg'  # or .jpeg, .png depending on image format
        if base_name in image_filenames:
            src = os.path.join(mask_dir, fname)
            dst = os.path.join(output_dir, fname)
            shutil.copy2(src, dst)
            print(f"Copied {fname}")


#### RESIZE MASKS TO THEIR CORRESPONDING RGB IMAGE DIMENSIONS ####
def resize_mask_to_image(
    rgb_img_dir=RGB_IMG_DIR,
    mask_dir=MASK_DIR,
    output_dir=OUTPUT_DIR
):
    os.makedirs(output_dir, exist_ok=True)
    
    mask_filenames = os.listdir(mask_dir)
    for mask_filename in tqdm(mask_filenames, desc="Processing masks"):
        mask_path = os.path.join(mask_dir, mask_filename)
        image_path = os.path.join(rgb_img_dir, mask_filename)
        
        if not os.path.exists(image_path):
            print(f"Skipping {mask_filename}: corresponding image not found.")
            continue

        img = cv2.imread(image_path)
        mask = cv2.imread(mask_path, cv2.IMREAD_UNCHANGED)  # Preserve mask channels

        if img is None or mask is None:
            print(f"Skipping {mask_filename}: failed to read file.")
            continue

        # Resize mask to match image dimensions
        resized_mask = cv2.resize(mask, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)

        # Save the resized mask
        output_path = os.path.join(output_dir, mask_filename)
        cv2.imwrite(output_path, resized_mask)

        print(f"Resized and saved mask: {output_path}")
    
#### COMPARE AND SAVE TWO DIFFERENT MASKS OVERLAYED ON THE RGB IMAGE ####
MASK_A_DIR = 'datasets/Combined/train/masks'
MASK_A_EXT = '.png'
MASK_B_DIR = 'datasets/Combined/train/final_pseudolabels'
MASK_B_EXT = '.png'
RGB_IMAGE_DIR = 'datasets/Combined/train/images'
RGB_IMAGE_EXT = '.jpg'
OUTPUT_MASK_DIR = 'test/ground_truth_compare'

def compare_masks(
    mask_a_dir=MASK_A_DIR,
    mask_a_ext=MASK_A_EXT,
    mask_b_dir=MASK_B_DIR,
    mask_b_ext=MASK_B_EXT,
    rgb_image_dir=RGB_IMAGE_DIR,
    rgb_image_ext=RGB_IMAGE_EXT,
    output_mask_dir=OUTPUT_MASK_DIR,
    mask_a_title="Ground truth",
    mask_b_title="Prediction"
):
    os.makedirs(output_mask_dir, exist_ok=True)
    
    # Get first set of mask basepaths
    filenames = sorted([os.path.basename(f) for f in glob(os.path.join(mask_a_dir, '*'))])

    for fname in tqdm(filenames):
        mask_a_path = os.path.join(mask_a_dir, os.path.splitext(fname)[0] + mask_a_ext)
        mask_b_path = os.path.join(mask_b_dir, os.path.splitext(fname)[0] + mask_b_ext)
        rgb_path = os.path.join(rgb_image_dir, os.path.splitext(fname)[0] + rgb_image_ext)

        mask_a = cv2.imread(mask_a_path, cv2.IMREAD_GRAYSCALE)
        mask_b = cv2.imread(mask_b_path, cv2.IMREAD_GRAYSCALE)
        
        # Obtain 0/1 binary masks
        _, mask_a = cv2.threshold(mask_a, thresh=0, maxval=255, type=cv2.THRESH_BINARY)
        _, mask_b = cv2.threshold(mask_b, thresh=0, maxval=255, type=cv2.THRESH_BINARY)
        
        rgb    = cv2.imread(rgb_path, cv2.IMREAD_COLOR)

        if mask_a is None or mask_b is None or rgb is None:
            print(f"Skipping {fname}: missing file")
            continue
        
        # Resize mask_b to the size of mask_a
        mask_b = cv2.resize(mask_b, (mask_a.shape[1], mask_a.shape[0]), interpolation=cv2.INTER_NEAREST)

        # Overlay masks onto rgb images        
        overlay_a = overlay_mask_on_image(rgb, mask_a)
        overlay_b = overlay_mask_on_image(rgb, mask_b)

        # Add text to mask overlayed images
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 1.0
        thickness = 2
        color = (255, 255, 255)
        cv2.putText(overlay_a, mask_a_title, (10, 40), font, font_scale, color, thickness, cv2.LINE_AA)
        cv2.putText(overlay_b, mask_b_title, (10, 40), font, font_scale, color, thickness, cv2.LINE_AA)

        # Concatenate horizontally
        comparison = np.concatenate((overlay_a, overlay_b), axis=1)

        # Save result
        cv2.imwrite(os.path.join(output_mask_dir, fname), comparison)

    print(f"Saved comparisons to {output_mask_dir}")
    
def save_unmatched_files(source_folder, reference_folder, output_folder):
    os.makedirs(output_folder, exist_ok=True)

    source_files = set(os.listdir(source_folder))
    reference_files = set(os.listdir(reference_folder))

    unmatched_files = source_files - reference_files

    for fname in unmatched_files:
        src_path = os.path.join(source_folder, fname)
        dst_path = os.path.join(output_folder, fname)
        shutil.copy2(src_path, dst_path)
        print(f"Saved unmatched file: {fname}")

count_files("datasets/Combined/train/deepfish_pseudolabels")
# masks_to_coco(
#     rgb_img_dir="datasets/DeepFish/Combined/train/images",
#     mask_dir="datasets/DeepFish/Combined/train/masks",
#     output_json_path="datasets/DeepFish/Combined/annotations_deepfish_train.json"
# )


import os
import cv2
import numpy as np

images_dir = 'datasets/Combined/test/images'
masks_dir = 'datasets/Combined/test/masks'
output_dir = 'test/overlay_gt/test'
os.makedirs(output_dir, exist_ok=True)

for img_file in os.listdir(images_dir):
    if not img_file.lower().endswith(('.png', '.jpg', '.jpeg')):
        continue

    img_path = os.path.join(images_dir, img_file)
    img = cv2.imread(img_path)
    if img is None:
        print(f"Could not load image {img_file}")
        continue

    prefix = os.path.splitext(img_file)[0]
    mask_files = [f for f in os.listdir(masks_dir) if f.startswith(prefix) and f.lower().endswith(('.png', '.jpg'))]

    overlay = img.copy()
    red_color = (0, 0, 255)  # BGR red

    for mask_file in mask_files:
        mask_path = os.path.join(masks_dir, mask_file)
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)

        if mask is None:
            print(f"Could not load mask {mask_file}")
            continue

        # Create red color mask
        color_mask = np.zeros_like(img, dtype=np.uint8)
        color_mask[mask > 127] = red_color

        alpha = 0.5  # transparency
        overlay = cv2.addWeighted(overlay, 1.0, color_mask, alpha, 0)

    out_path = os.path.join(output_dir, img_file)
    cv2.imwrite(out_path, overlay)
    print(f"Saved overlay image to {out_path}")
