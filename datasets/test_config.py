import os
import cv2
import sys
import numpy as np
from mmengine.config import Config
from mmengine.registry import build_from_cfg
from mmdet.registry import DATASETS
from mmdet.utils import register_all_modules

# Register everything MMDet needs
register_all_modules(init_default_scope=True)

# Load your config
cfg = Config.fromfile('mmdetection/configs/solov2/solov2-light_r50_fpn_ms-3x_coco_experiment.py')

# Build validation dataset

val_dataset_cfg = cfg.val_dataloader.dataset
val_ds = build_from_cfg(val_dataset_cfg, DATASETS)

print(f"Validation set size: {len(val_ds)}")
print("Sample keys:", val_ds[0].keys())

sample = val_ds[0]
print(sample['data_samples'])
print(sample['inputs'].shape)  # e.g., image tensor

sample = val_ds[0]['data_samples']
print(sample.gt_instances.labels)  # tensor([0])
print(sample.gt_instances.masks)   # BitmapMasks object

train_dataset_cfg = cfg.train_dataloader.dataset
train_ds = build_from_cfg(train_dataset_cfg, DATASETS)

# Output folder
os.makedirs("train_samples/images", exist_ok=True)
os.makedirs("train_samples/masks", exist_ok=True)

for i in range(300):
    sample = train_ds[i]
    img_tensor = sample['inputs']  # (3, H, W)
    img_np = img_tensor.numpy().transpose(1, 2, 0)  # (H, W, 3)

    # Convert to uint8 image (assume normalized)
    if img_np.max() <= 1.0:
        img_np = (img_np * 255).clip(0, 255).astype(np.uint8)
    else:
        img_np = img_np.clip(0, 255).astype(np.uint8)

    # Save image
    out_img_path = f"train_samples/images/sample_{i}.png"
    cv2.imwrite(out_img_path, cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR))

    # Extract masks from BitmapMasks
    masks = sample['data_samples'].gt_instances.masks  # BitmapMasks object

    # masks.masks is a boolean ndarray of shape (num_instances, H, W)
    masks_np = masks.masks  # numpy array: bool dtype

    # Combine all instance masks into one
    combined_mask = np.any(masks_np, axis=0).astype(np.uint8) * 255
    mask_path = f"train_samples/masks/sample_{i}_mask.png"
    cv2.imwrite(mask_path, combined_mask)

    print(f"Saved {out_img_path} with {masks_np.shape[0]} masks")


os.makedirs("test_samples/images", exist_ok=True)
os.makedirs("test_samples/masks", exist_ok=True)

for i in range(120):
    sample = val_ds[i]
    img_tensor = sample['inputs']  # (3, H, W)
    img_np = img_tensor.numpy().transpose(1, 2, 0)

    if img_np.max() <= 1.0:
        img_np = (img_np * 255).clip(0, 255).astype(np.uint8)
    else:
        img_np = img_np.clip(0, 255).astype(np.uint8)

    out_img_path = f"test_samples/images/sample_{i}.png"
    cv2.imwrite(out_img_path, cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR))

    masks = sample['data_samples'].gt_instances.masks  # BitmapMasks
    if masks is not None:
        masks_np = masks.masks
        combined_mask = np.any(masks_np, axis=0).astype(np.uint8) * 255
        mask_path = f"test_samples/masks/sample_{i}_mask.png"
        cv2.imwrite(mask_path, combined_mask)

    print(f"Saved test sample {i} with {masks_np.shape[0]} masks")
