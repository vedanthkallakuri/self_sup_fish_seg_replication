import torch
import numpy as np
import os
import gc
import cv2
from glob import glob
from tqdm import tqdm

# Paths
image_root = "datasets/YoutubeVos/train/images"  # <-- adjust this if needed
ckpt_dir = "pseudo_label/weights/pseudolabels_youtubevos_first_50"
gt_root = "datasets/YoutubeVos/train/masks"
out_dir = "datasets/YoutubeVos/train/mva_pseudolabels_first_50_thresh_conservative"
viz_out_dir = os.path.join(out_dir, "viz")
comp_dir1 = "datasets/YoutubeVos/train/masks"  # <-- Replace with actual path
comp_dir2 = "datasets/YoutubeVos/train/mva_pseudolabels_first_50_thresh"  # <-- Replace with actual path

os.makedirs(out_dir, exist_ok=True)
os.makedirs(viz_out_dir, exist_ok=True)

thresholds = np.arange(0.01, 0.96, 0.01)
ckpt_paths = sorted(glob(os.path.join(ckpt_dir, "model_epoch_*.pth")))

print(f"Found {len(ckpt_paths)} checkpoints.")

# Cache GT masks
gt_cache = {}
image_names = set()

for path in glob(os.path.join(gt_root, "*.jpg")):
    name = os.path.splitext(os.path.basename(path))[0]
    image_names.add(name)
    gt_mask = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    gt_cache[name] = (gt_mask > 0).astype(np.uint8)

best_results = {
    name: {"iou": -1, "binary": None, "ckpt": None, "thresh": None}
    for name in image_names
}

for ckpt_idx, ckpt_path in tqdm(enumerate(ckpt_paths), total=len(ckpt_paths), desc="Checkpoints"):
    print(f"🔍 Processing checkpoint: {ckpt_path}")
    checkpoint = torch.load(ckpt_path, map_location="cpu")
    mva = checkpoint['mva']

    for name, soft_mask in mva.items():
        base_name = os.path.splitext(name)[0]
        if base_name not in gt_cache:
            continue

        gt_mask = gt_cache[base_name]
        gt_h, gt_w = gt_mask.shape

        soft_np = soft_mask.squeeze(0).cpu().numpy()
        soft_resized = cv2.resize(soft_np, (gt_w, gt_h), interpolation=cv2.INTER_LINEAR)

        for t in thresholds:
            binary_mask = (soft_resized >= t).astype(np.uint8)

            pred_fg = binary_mask
            pred_bg = 1 - binary_mask
            gt_fg = gt_mask
            gt_bg = 1 - gt_mask

            inter_fg = np.logical_and(pred_fg, gt_fg).sum()
            union_fg = np.logical_or(pred_fg, gt_fg).sum()
            iou_fg = inter_fg / union_fg if union_fg > 0 else 1.0

            inter_bg = np.logical_and(pred_bg, gt_bg).sum()
            union_bg = np.logical_or(pred_bg, gt_bg).sum()
            iou_bg = inter_bg / union_bg if union_bg > 0 else 1.0

            miou = 0.50 * iou_fg + 0.50 * iou_bg

            if miou > best_results[base_name]["iou"]:
                best_results[base_name] = {
                    "iou": miou,
                    "binary": binary_mask,
                    "ckpt": ckpt_idx,
                    "thresh": t
                }

    del checkpoint
    del mva
    gc.collect()
# Helper to overlay mask on the original image
def overlay_on_image(image, mask, color=(255, 234, 0), alpha=0.7):
    overlay = image.copy()
    overlay[mask > 0] = color
    return cv2.addWeighted(image, 1 - alpha, overlay, alpha, 0)

# Save best masks and visualizations
for base_name, result in best_results.items():
    save_path = os.path.join(out_dir, base_name + ".png")
    viz_path = os.path.join(viz_out_dir, base_name + ".jpg")

    if result["binary"] is not None:
        # Save binary mask
        cv2.imwrite(save_path, result["binary"] * 255)

        # Load original image
        rgb_path = os.path.join(image_root, base_name + ".jpg")
        if not os.path.exists(rgb_path):
            print(f"⚠️ RGB image not found for {base_name}, skipping viz")
            continue
        rgb = cv2.imread(rgb_path)

        # Resize mask to match image (in case it doesn't match already)
        binary_mask = cv2.resize(result["binary"].astype(np.uint8), (rgb.shape[1], rgb.shape[0]))

        # Overlay predicted mask
        overlayed = overlay_on_image(rgb, binary_mask)

        # # Save
        # cv2.imwrite(viz_path, overlayed)
        
        # Load comparison masks
        comp1_path = os.path.join(comp_dir1, base_name + ".jpg")
        comp2_path = os.path.join(comp_dir2, base_name + ".png")

        # Load and resize GT + comparison masks
        gt_mask = gt_cache[base_name]
        gt_mask_resized = cv2.resize(gt_mask, (rgb.shape[1], rgb.shape[0]))
        comp1_mask = cv2.imread(comp1_path, cv2.IMREAD_GRAYSCALE) if os.path.exists(comp1_path) else None
        comp2_mask = cv2.imread(comp2_path, cv2.IMREAD_GRAYSCALE) if os.path.exists(comp2_path) else None

        comp1_overlay = overlay_on_image(rgb, cv2.resize(comp1_mask, (rgb.shape[1], rgb.shape[0])) > 0) if comp1_mask is not None else np.zeros_like(rgb)
        comp2_overlay = overlay_on_image(rgb, cv2.resize(comp2_mask, (rgb.shape[1], rgb.shape[0])) > 0) if comp2_mask is not None else np.zeros_like(rgb)
        gt_overlay = overlay_on_image(rgb, gt_mask_resized)
        best_overlay = overlay_on_image(rgb, binary_mask)

        # Stack comparison images
        comparison = cv2.hconcat([
            gt_overlay, comp2_overlay, best_overlay
        ])

        # Save comparison image
        comp_viz_path = os.path.join(viz_out_dir, base_name + "_comparison.jpg")
        cv2.imwrite(comp_viz_path, comparison)

        print(f"✅ Saved {base_name} | Best IoU: {result['iou']:.3f} @ t={result['thresh']:.2f}")
    else:
        print(f"❌ No valid mask found for {base_name}")