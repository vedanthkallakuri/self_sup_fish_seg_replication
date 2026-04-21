import os
import re
import numpy as np
from PIL import Image
from torchvision import transforms
from torch.utils.data import Dataset


class CombinedDataset(Dataset):
    
    def __init__(self, root, split="train", pseudolabels=False, bg_skip=3, bg_frames=10):
        self.root = root
        self.split = split
        self.pseudolabels = pseudolabels
        self.bg_skip = bg_skip
        self.bg_frames = bg_frames
        self._bg_cache = {}

        default_image_transform = transforms.Compose([
            transforms.Resize((520, 960)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225]),
        ])

        default_mask_transform = transforms.Compose([
            transforms.Resize((520, 960)),
            transforms.ToTensor(),
            transforms.Lambda(lambda x: x.long()),
        ])

        self.image_transform = default_image_transform
        self.mask_transform = default_mask_transform

        self.video_to_frames = {}
        
        pattern_deepfish  = re.compile(r"^(.+)_f0*(\d+)\.(?:jpg|png)$")
        pattern_seagrass  = re.compile(r"^(.+)_(\d{6})\.jpg$")
        pattern_yvos      = re.compile(r"^(.+)_(\d{5})\.jpg$")
        self.patterns = [pattern_deepfish, pattern_seagrass, pattern_yvos]
        
        for fname in os.listdir(os.path.join(root, split, "images")):
            parsed = self._parse(fname)
            if not parsed:
                continue
            vid, frame = parsed
            self.video_to_frames.setdefault(vid, []).append((frame, fname))
        for vid in self.video_to_frames:
            self.video_to_frames[vid].sort(key=lambda x: x[0])
            self.video_to_frames[vid] = [f for _, f in self.video_to_frames[vid]]
        
        self.samples = []
        for vid, frames in self.video_to_frames.items():
            for i in range(len(frames)-1):
                self.samples.append((vid, frames[i], frames[i+1]))
    
    def __len__(self):
        return len(self.samples)

    def get_background(self, vid):
        if vid in self._bg_cache:
            return self._bg_cache[vid]
        
        frames = self.video_to_frames[vid]
        total = len(frames)

        if total <= 10:
            indices = list(range(total))  # Use all frames
        else:
            bg_frames = min(20, total // 2)
            bg_skip = max(1, total // (bg_frames + 1))
            indices = [i * bg_skip for i in range(bg_frames)]
            indices = [i for i in indices if i < total]

        paths = [frames[i] for i in indices]

        arrs = [
            np.array(
                Image.open(os.path.join(self.root, self.split, "images", p)).convert('RGB')
            )
            for p in paths
        ]

        median = np.median(np.stack(arrs, 0), axis=0).astype(np.uint8)
        self._bg_cache[vid] = median
        return median



    def _parse(self, fname):
        for pattern in self.patterns:
            m = pattern.match(fname)
            if m:
                return m.group(1), int(m.group(2))
        return None
    
    def __getitem__(self, idx):
        vid, f1_name, f2_name = self.samples[idx]

        mask_ext = ".png"
        
        if self.pseudolabels:
            if self.split == "test":
                f1 = Image.open(os.path.join(self.root, self.split, "images", f1_name)).convert('RGB')
                m1_path = os.path.join(self.root, self.split, "masks", os.path.splitext(f1_name)[0] + ".png")
                m1 = Image.open(m1_path).convert('L')
                m1_tensor = self.mask_transform(m1)
                f1_tensor = self.image_transform(f1)
                return f1_name, f1_tensor, m1_tensor
            else:
                f1 = Image.open(os.path.join(self.root, self.split, "images", f1_name)).convert('RGB')
                m1_path = os.path.join(self.root, self.split, "pseudolabels", os.path.splitext(f1_name)[0] + ".png")
                m1 = Image.open(m1_path).convert('L')
                m1_tensor = self.mask_transform(m1)
                f1_tensor = self.image_transform(f1)
                return f1_name, f1_tensor, m1_tensor
            
        else:
            f1 = Image.open(os.path.join(self.root, self.split, "images", f1_name)).convert('RGB')
            f2 = Image.open(os.path.join(self.root, self.split, "images", f2_name)).convert('RGB')
            m1_path = os.path.join(self.root, self.split, "masks", f1_name.replace(".jpg", mask_ext))
            m2_path = os.path.join(self.root, self.split, "masks", f2_name.replace(".jpg", mask_ext))
            m1 = Image.open(m1_path).convert('L')
            m2 = Image.open(m2_path).convert('L')
            bg = self.get_background(vid)
            return f1_name, f2_name, np.array(f1), np.array(f2), np.array(m1), np.array(m2), bg