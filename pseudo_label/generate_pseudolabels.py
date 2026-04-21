import os
import sys
import cv2
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import numpy as np
from PIL import Image
from tqdm import tqdm
from itertools import product
from multiprocessing import Pool, cpu_count
from datasets.combined import CombinedDataset
from pseudo_label.generate_pseudolabels_utils import get_bgs_masks, get_refined_mask, overlay_mask_on_image
from concurrent.futures import ThreadPoolExecutor, as_completed

DATASET_ROOT = "datasets/PaperReplication"
SAVE_MASKS = "datasets/Combined/train/best_config_masks/masks"
SAVE_OVERLAYS = "datasets/Combined/train/best_config_masks/compare"
os.makedirs(SAVE_MASKS, exist_ok=True)
os.makedirs(SAVE_OVERLAYS, exist_ok=True)

# Global dataset variable (shared across workers)
dataset = None

cfg = {True, 45, True, 45, 20}

def iou_mask(a, b):
    a_bin = (a > 0).astype(np.uint8)
    b_bin = (b > 0).astype(np.uint8)
    inter = np.logical_and(a_bin, b_bin).sum()
    union = np.logical_or(a_bin, b_bin).sum()
    return 1.0 if union == 0 and inter == 0 else inter / union

def init_dataset():
    global dataset
    dataset = CombinedDataset(root=DATASET_ROOT, split="train", bg_skip=5, bg_frames=10)

def process_sample(index):
    global dataset
    try:
        sample = dataset[index]
        if sample is None:
            return None

        f1_name, f2_name, f1, f2, m1, m2, bg = sample
        base_name = os.path.splitext(os.path.basename(f1_name))[0]
        save_mask_path = os.path.join(SAVE_MASKS, f"{base_name}.png")
        save_overlay_path = os.path.join(SAVE_OVERLAYS, f"{base_name}.png")
        pseudo_path = os.path.join(DATASET_ROOT, "train", "pseudolabels_bgs_flow", f"{base_name}.png")

        if os.path.exists(save_mask_path) and os.path.exists(save_overlay_path):
            return None

        adj_vib, vib_amt, adj_shad, bright_amt, thresh = cfg
        
        mask1 = get_bgs_masks(f1, bg, adj_vib, vib_amt, adj_shad, bright_amt, thresh)
        mask2 = get_bgs_masks(f2, bg, adj_vib, vib_amt, adj_shad, bright_amt, thresh)
        refined = get_refined_mask(f1, f2, mask1, mask2, bg).astype(np.uint8)


        cv2.imwrite(save_mask_path, refined)
        
        ### Overlay pseudolables for visulaization ####
        # f1_bgr = cv2.cvtColor(f1, cv2.COLOR_RGB2BGR)
        # overlay_best = overlay_mask_on_image(f1_bgr.copy(), refined, color=(0, 0, 255), alpha=0.4)
        # cv2.putText(overlay_best, "REFINED", (700, 60), cv2.FONT_HERSHEY_SIMPLEX,
        #             1.2, (0, 0, 0), 3, lineType=cv2.LINE_AA)

        # # Overlay ground truth mask
        # m1 = ((m1 > 0).astype(np.uint8)) * 255
        # overlay_gt = overlay_mask_on_image(f1_bgr.copy(), m1, color=(0, 0, 255), alpha=0.4)
        # cv2.putText(overlay_gt, "GROUND TRUTH", (700, 60), cv2.FONT_HERSHEY_SIMPLEX,
        #             1.2, (0, 0, 0), 3, lineType=cv2.LINE_AA)

        # # Overlay pseudo label mask if available
        # if os.path.exists(pseudo_path):
        #     pseudo_mask = np.array(Image.open(pseudo_path).convert("L"))
        #     overlay_pseudo = overlay_mask_on_image(f1_bgr.copy(), pseudo_mask, color=(0, 0, 255), alpha=0.4)
        #     cv2.putText(overlay_pseudo, "PSEUDO", (700, 60), cv2.FONT_HERSHEY_SIMPLEX,
        #                 1.2, (0, 0, 0), 3, lineType=cv2.LINE_AA)
        #     side_by_side = np.concatenate((overlay_best, overlay_pseudo, overlay_gt), axis=1)
        # else:
        #     side_by_side = np.concatenate((overlay_best, overlay_gt), axis=1)

    
    except Exception as e:
        return f"Error at index {index}: {e}"

if __name__ == "__main__":
    init_dataset()
                
    for idx in tqdm(range(len(dataset))):
        result = process_sample(idx)
        if result:
            print(result)

