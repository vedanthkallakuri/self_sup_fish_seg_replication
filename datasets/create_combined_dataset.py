import os
import re
import random
import shutil

datasets = ["deepfish", "seagrass", "youtube-vos"]


dataset = datasets[2]

pattern_deepfish = re.compile(r"^(.+)_f0*\d+\.(jpg|png)$")
pattern_seagrass = re.compile(r"(.+)_\d{6}\.jpg")
pattern_yvos = re.compile(r"^(.*)_(\d{5})\.jpg$")

if dataset == "deepfish":
    image_dir = "datasets/DeepFish/Segmentation/images/valid"
    mask_dir = "datasets/DeepFish/Segmentation/masks/valid"
    pattern = pattern_deepfish
    
elif dataset == "seagrass":
    image_dir = "datasets/Seagrass/images"
    mask_dir = "datasets/Seagrass/masks"
    pattern = pattern_seagrass
    
elif dataset == "youtube-vos":
    image_dir = "datasets/Youtube_VOS/images"
    mask_dir = "datasets/Youtube_VOS/masks_all"
    pattern = pattern_yvos

IMAGE_ROOT = image_dir
MASK_ROOT = mask_dir
OUT_ROOT       = "datasets/Combined"
TRAIN_IMG_DIR  = os.path.join(OUT_ROOT, "train/images")
TRAIN_MASK_DIR = os.path.join(OUT_ROOT, "train/masks")
TEST_IMG_DIR   = os.path.join(OUT_ROOT, "test/images")
TEST_MASK_DIR  = os.path.join(OUT_ROOT, "test/masks")

for d in (TRAIN_IMG_DIR, TRAIN_MASK_DIR, TEST_IMG_DIR, TEST_MASK_DIR):
    os.makedirs(d, exist_ok=True)

video_to_files = {}

for fname in os.listdir(IMAGE_ROOT):
    m = pattern.match(fname)
    if not m:
        continue
    vid = m.group(1)
    video_to_files.setdefault(vid, []).append(fname)

all_vids = list(video_to_files.keys())
random.shuffle(all_vids)
half = len(all_vids) // 2
train_vids = set(all_vids[:half])
test_vids  = set(all_vids[half:])

def copy_split(vid_set, dst_img_dir, dst_mask_dir):
    for vid in vid_set:
        for fname in video_to_files[vid]:
            src_img  = os.path.join(IMAGE_ROOT, fname)
            base, _   = os.path.splitext(fname)
            mask_name = base + ".png"
            src_mask  = os.path.join(MASK_ROOT, mask_name)

            dst_img  = os.path.join(dst_img_dir, fname)
            dst_mask = os.path.join(dst_mask_dir, mask_name)

            if os.path.exists(src_mask):
                shutil.copy2(src_img, dst_img)
                shutil.copy2(src_mask, dst_mask)
            else:
                print(f"[NO COPY] missing mask for {fname}")

copy_split(train_vids, TRAIN_IMG_DIR, TRAIN_MASK_DIR)
copy_split(test_vids,  TEST_IMG_DIR,  TEST_MASK_DIR)

print(f"Training on {len(train_vids)} videos, Testing on {len(test_vids)} videos")
print(f"Train images: {len(os.listdir(TRAIN_IMG_DIR))}, Train masks: {len(os.listdir(TRAIN_MASK_DIR))}")
print(f"Test  images: {len(os.listdir(TEST_IMG_DIR))},  Test masks: {len(os.listdir(TEST_MASK_DIR))}")

