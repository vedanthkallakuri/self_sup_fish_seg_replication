import cv2
import torch
import numpy as np
from PIL import Image
from torchvision import transforms
from torchvision.transforms import functional
from torchvision.utils import flow_to_image
from torchvision.models.optical_flow import raft_small

# The background-subtraction step (get_bgs_masks and its helpers) is based on
# code the paper's authors shared privately, so it is not published here.
# It is loaded from a local, git-ignored module when that module is present.
try:
    from pseudo_label._authors_bgs import (  # noqa: F401
        get_bgs_masks,
        overlay_mask_on_image,
        preprocess_frame,
        morph_it,
    )
except ImportError:
    def _missing(*args, **kwargs):
        raise NotImplementedError(
            "Background subtraction is not included in the public release: it is based on "
            "code shared privately by the paper's authors. Provide your own implementation "
            "in pseudo_label/_authors_bgs.py (get_bgs_masks, overlay_mask_on_image, "
            "preprocess_frame, morph_it)."
        )
    get_bgs_masks = overlay_mask_on_image = preprocess_frame = morph_it = _missing


#### OPTICAL FLOW STEPS ####

def to_tensor(image):
    image = Image.fromarray(image)
    transform = transforms.Compose([
        # transforms.Resize(size=(520, 960)),
        transforms.ToTensor(),
        transforms.Normalize(mean=0.5, std=0.5),
    ])
    batch = transform(image).unsqueeze(0)
    return batch

def optical_flow(image_1, image_2):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = raft_small(pretrained=True, progress=False).to(device).eval()
    
    tensor_1 = to_tensor(image_1).to(device)
    tensor_2 = to_tensor(image_2).to(device)
    
    with torch.no_grad():
        flow = model(tensor_1, tensor_2)[-1]
        flow_img = flow_to_image(flow)[0]
        
    flow_img = functional.to_pil_image(flow_img.to("cpu"))
    

    return flow, flow_img

def get_refined_mask(frame_1, frame_2, mask_1, mask_2, background):
    normalized_mask_1 = ((mask_1 > 0).astype(np.uint8))[:, :, np.newaxis]  # now values are 0 or 1
    normalized_mask_2 = ((mask_2 > 0).astype(np.uint8))[:, :, np.newaxis]  # now values are 0 or 1

    warped_1 = frame_1 * normalized_mask_1 + (1 - normalized_mask_1) * background
    warped_2 = frame_2 * normalized_mask_2 + (1 - normalized_mask_2) * background
    
    # warped_1 = cv2.convertScaleAbs(warped_1, alpha=1.2, beta=0)
    # warped_2 = cv2.convertScaleAbs(warped_2, alpha=1.2, beta=0)
    
    warped_1_bgr = cv2.cvtColor(warped_1, cv2.COLOR_RGB2BGR)
    cv2.imwrite('test/warped.jpg', warped_1_bgr)
    
    flow, flow_img = optical_flow(warped_1, warped_2)
    flow_nobs, flow_img_nobs = optical_flow(frame_1, frame_2)
    
    flow_img = np.array(flow_img)
    flow_img_nobs = np.array(flow_img_nobs)
    
    
    # Stack horizontally
    height = min(flow_img.shape[0], flow_img.shape[0])
    frame_1 = cv2.resize(frame_1, (int(frame_1.shape[1] * height / frame_1.shape[0]), height))
    flow_img = cv2.resize(flow_img, (int(flow_img.shape[1] * height / flow_img.shape[0]), height))
    flow_img_nobs = cv2.resize(flow_img_nobs, (int(flow_img_nobs.shape[1] * height / flow_img_nobs.shape[0]), height))

    flow_compare = np.hstack((frame_1, flow_img, flow_img_nobs))
    flow_compare_bgr = cv2.cvtColor(flow_compare, cv2.COLOR_RGB2BGR)
    cv2.imwrite('test/compare_flow.jpg', flow_compare_bgr)
    
    
    flow_np = flow.detach().cpu().numpy().squeeze(0).transpose(1, 2, 0)
    magnitude = np.sqrt(flow_np[..., 0]**2 + flow_np[..., 1]**2).astype(np.uint8)
    magnitude_thresh = magnitude > 0.5
    refined_mask_1 = ((mask_1 > 0) & magnitude_thresh) * 255

    mask_1_overlayed = overlay_mask_on_image(frame_1, mask_1,
                                            color=(0, 0, 255), alpha=0.3)  # Red overlay
    refined_mask_1_overlayed = overlay_mask_on_image(frame_1, refined_mask_1,
                                            color=(0, 0, 255), alpha=0.3)  # Red overlay
    
    # Stack horizontally
    height = min(mask_1_overlayed.shape[0], mask_1_overlayed.shape[0])
    mask_1_overlayed = cv2.resize(mask_1_overlayed, (int(mask_1_overlayed.shape[1] * height / mask_1_overlayed.shape[0]), height))
    refined_mask_1_overlayed = cv2.resize(refined_mask_1_overlayed, (int(refined_mask_1_overlayed.shape[1] * height / refined_mask_1_overlayed.shape[0]), height))

    mask_1_compare = np.hstack((mask_1_overlayed, refined_mask_1_overlayed))
    mask_1_compare_bgr = cv2.cvtColor(mask_1_compare, cv2.COLOR_RGB2BGR)
    cv2.imwrite('test/compare_mask_1.jpg', mask_1_compare_bgr)
    
    return refined_mask_1