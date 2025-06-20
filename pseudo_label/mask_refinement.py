import os
import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import cv2
import torch
import random
import numpy as np
from PIL import Image
from tqdm import tqdm
import torch.nn as nn
from torch.utils.data import Subset
from torch.utils.data import DataLoader
from datasets.combined import CombinedDataset
from mask_refinement_utils import SoftFbetaLoss, CRF
from torchvision.models.segmentation import deeplabv3_resnet101
from torchvision.models.segmentation import DeepLabV3_ResNet101_Weights

weights = DeepLabV3_ResNet101_Weights.DEFAULT
model = deeplabv3_resnet101(weights=weights)
model.classifier[4] = nn.Conv2d(256, 2, kernel_size=1)
model.aux_classifier[4] = nn.Conv2d(256, 2, kernel_size=1)
model = model.to('cuda' if torch.cuda.is_available() else 'cpu')

dataset = CombinedDataset(root="datasets/Combined", split="train", pseudolabels=True)
# indices = random.sample(range(len(dataset)), 10)
# small_dataset = Subset(dataset, indices)
loader = DataLoader(dataset, batch_size=6, shuffle=True, num_workers=8, pin_memory=True, drop_last=True)

criterion = SoftFbetaLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)

MVA_SAVE_DIR = "datasets/Combined/train/mva"
RGB_DIR = "datasets/Combined/train/images"
os.makedirs(MVA_SAVE_DIR, exist_ok=True)

N = len(dataset)
print(N)
device = "cuda" if torch.cuda.is_available() else "cpu"
alpha = 0.5
mva = {}

num_epochs = 50
for epoch in range(num_epochs):
    model.train()
    running_loss = 0.0
    for batch, (names, images, masks) in enumerate(tqdm(loader, desc=f"Epoch {epoch+1}/{num_epochs}")):
        images = images.to('cuda')
        masks = masks.to('cuda').float()

        # Forward
        outputs = model(images)['out']
        preds = torch.argmax(outputs, dim=1)
        y_pred = preds.view(-1).cpu().numpy()
        y_true = masks.view(-1).cpu().numpy().astype(int)
        
        loss = criterion(outputs, masks.long())

        for i in range(len(images)):
            image_i = images[i].cpu()
            mask_i = masks[i].cpu()
            output_i = outputs[i].cpu()
            
            name = names[i]
            
            refined = CRF(image_i, output_i, 1)
            refined_np = refined.astype(np.uint8) * 255
            Image.fromarray(refined_np).save(f"test/refined_crf.png")
            refined_tensor = torch.from_numpy(refined).unsqueeze(0).to(device).float()
            mva[name] = (1 - alpha) * refined_tensor + alpha * mva.get(name, refined_tensor)

        # Backward
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * images.size(0)
        
    for name, mask in mva.items():
        if name is None:
            print(f"Skipping mask {name}: no save_path recorded")
            continue
        
        mask_t = mask.squeeze(0).cpu().numpy()

        mva_save_path = os.path.join(MVA_SAVE_DIR, os.path.splitext(name)[0] + '.png')
        rgb_img_path = os.path.join(RGB_DIR, name)
        rgb_img = cv2.imread(rgb_img_path)
        
        if rgb_img is None:
            print(f"Warning: could not load {rgb_img_path}, skipping")
            continue

        orig_h, orig_w = rgb_img.shape[:2]

        disp = (mask_t * 255).clip(0,255).astype(np.uint8)
        bin_mask = (mask_t >= 0.5).astype(np.uint8) * 255
        
        if (bin_mask.shape[1], bin_mask.shape[0]) != (orig_w, orig_h):
            bin_resized  = cv2.resize(bin_mask, (orig_w, orig_h), interpolation=cv2.INTER_NEAREST)
        else:
            bin_resized  = bin_mask
            
        cv2.imwrite(mva_save_path, bin_resized)

    
    epoch_loss = running_loss / len(dataset)
    print(f"Epoch {epoch+1:02d}/{num_epochs} — Loss: {epoch_loss:.4f}")

    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'mva': mva,
        'loss': running_loss
    }
    torch.save(checkpoint, f"pseudo_label/weights/second_50/model_epoch_{epoch+1:02d}.pth")
    
    # torch.save(model.state_dict(), f"pseudo_label/weights/second_50/model_epoch_{epoch+1:02d}.pth")
