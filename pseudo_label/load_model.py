import torch
import torch.nn as nn
from PIL import Image
import numpy as np
from torchvision import transforms
from torchvision.models.segmentation import deeplabv3_resnet101, DeepLabV3_ResNet101_Weights

# 1) Define the model exactly as in training
weights = DeepLabV3_ResNet101_Weights.DEFAULT
model = deeplabv3_resnet101(weights=weights)
# replace classifier for 2 classes
model.classifier[4]     = nn.Conv2d(256, 2, kernel_size=1)
model.aux_classifier[4] = nn.Conv2d(256, 2, kernel_size=1)

# 2) Load your checkpoint
checkpoint_path = "pseudo_label/weights/model_epoch_50.pth"
state = torch.load(checkpoint_path, map_location="cpu")
model.load_state_dict(state)

# 3) Switch to eval mode
model.eval()
model.to("cuda" if torch.cuda.is_available() else "cpu")

# 4) Prepare your preprocessing (same as training)
preprocess = transforms.Compose([
    transforms.Resize((520, 960)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
])

def predict_mask(image_path, save_path=None):
    # load image
    img = Image.open(image_path).convert("RGB")
    x = preprocess(img).unsqueeze(0)                   # [1,3,H,W]
    device = next(model.parameters()).device
    x = x.to(device)

    # 5) Forward pass
    with torch.no_grad():
        out = model(x)["out"]                          # [1,2,H,W]
        pred = out.argmax(dim=1).squeeze(0).cpu().numpy()  # [H,W] ints {0,1}

    # optionally save as PNG
    if save_path:
        mask = (pred * 255).astype(np.uint8)           # 0 or 255
        Image.fromarray(mask).save(save_path)

    return pred  # as NumPy array of 0/1

# Usage example:
mask_array = predict_mask(
    "datasets/DeepFish/Localization/images/valid/7463_F3_f000190.jpg",
    save_path="test/refined_mask_pred.png"
)
print("Predicted mask shape:", mask_array.shape)
