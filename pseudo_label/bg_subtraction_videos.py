import os
import cv2
import re
import numpy as np
from PIL import Image
from tqdm import tqdm

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


# Copy just the functions you need from generate_pseudolabels_utils
from pseudo_label.generate_pseudolabels_utils import (
    get_bgs_masks,
    overlay_mask_on_image,
    preprocess_frame
)


def compute_median_from_video(video_path, num_frames=50, skip=1):
    """
    Compute median background frame from a video file.
    """
    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    # Sample frames evenly
    indices = list(range(0, total_frames, skip))[:num_frames]
    
    frames = []
    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame = cap.read()
        if ret:
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frames.append(frame_rgb)
    cap.release()
    
    if not frames:
        return None
    
    stacked = np.stack(frames, axis=0)
    median = np.median(stacked, axis=0).astype(np.uint8)
    return median  # RGB


def process_video_bgs(video_path, output_path, num_bg_frames=50, threshold=20):
    """
    Process a video with background subtraction.
    Each output frame = original frame with background replaced by median,
    only where foreground (fish) was detected.
    
    video_path: input .mp4
    output_path: output .mp4
    """
    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    print(f"Video: {os.path.basename(video_path)} | {total_frames} frames | {W}x{H} @ {fps:.1f}fps")
    
    # Step 1: Compute median background
    print("Computing median background...")
    background = compute_median_from_video(video_path, num_frames=num_bg_frames)
    if background is None:
        print(f"Failed to compute background for {video_path}")
        return
    
    # Step 2: Setup writer
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    writer = cv2.VideoWriter(
        output_path,
        cv2.VideoWriter_fourcc(*'mp4v'),
        fps,
        (W, H)
    )
    
    # Step 3: Process each frame
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    for frame_idx in tqdm(range(total_frames), desc=os.path.basename(video_path)):
        ret, frame_bgr = cap.read()
        if not ret:
            break
        
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        
        # Get foreground mask via background subtraction
        mask = get_bgs_masks(
            frame_rgb,
            background,
            adjust_vibrance=False,
            vibrance_amount=30,
            adjust_shadows=False,
            brighten_amount=30,
            threshold=threshold
        )  # [H, W] binary mask, 255 where foreground
        
        # Warp: keep foreground pixels from original, replace background with median
        norm_mask = ((mask > 0).astype(np.uint8))[:, :, np.newaxis]  # [H, W, 1]
        warped = frame_rgb * norm_mask + (1 - norm_mask) * background
        warped = warped.astype(np.uint8)
        
        warped_bgr = cv2.cvtColor(warped, cv2.COLOR_RGB2BGR)
        writer.write(warped_bgr)
    
    cap.release()
    writer.release()
    print(f"Saved to {output_path}")


def process_all_videos(input_dir, output_dir, num_bg_frames=50, threshold=25):
    videos = [
        os.path.join(input_dir, f)
        for f in os.listdir(input_dir)
        if f.endswith(".mp4")
    ]
    print(f"Found {len(videos)} videos")
    
    for video_path in videos:
        video_name = os.path.splitext(os.path.basename(video_path))[0]
        output_path = os.path.join(output_dir, f"{video_name}_bgs.mp4")
        
        if os.path.exists(output_path):
            print(f"Skipping {video_name} (already processed)")
            continue
        
        process_video_bgs(video_path, output_path, num_bg_frames, threshold)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_dir", type=str, default="/home/vkallaku/co-tracker/DeepFishVideos/train", help="Directory of input .mp4 files")
    parser.add_argument("--output_dir", type=str, default="/home/vkallaku/co-tracker/DeepFishVideos/bg_sub_train", help="Directory to save output videos")
    parser.add_argument("--num_bg_frames", type=int, default=50, help="Frames to use for median background")
    parser.add_argument("--threshold", type=int, default=25, help="BGS threshold")
    args = parser.parse_args()
    
    process_all_videos(args.input_dir, args.output_dir, args.num_bg_frames, args.threshold)