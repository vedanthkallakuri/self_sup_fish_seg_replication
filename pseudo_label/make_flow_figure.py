"""
Paper-style optical-flow figure (cf. Saleh et al. 2022, DeepFish flow figure).

Each row: original frame | RAFT flow without background subtraction |
RAFT flow with background subtraction | final mask overlay.

"With background subtraction" means both frames of the flow pair are first
warped so every pixel outside the background-subtraction mask is replaced by
the video's median background; RAFT then only sees motion from the fish.
The final mask is the bg-sub mask kept where that flow is moving.

Usage:
    python pseudo_label/make_flow_figure.py --out docs/figures/ours_deepfish_flow.png \
        --row VIDEO.mp4:FRAME_INDEX [--row VIDEO2.mp4:FRAME_INDEX ...]
"""
import argparse
import glob
import os
import sys

import cv2
import numpy as np
import torch
from torchvision.models.optical_flow import raft_small, Raft_Small_Weights
from torchvision.utils import flow_to_image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pseudo_label.generate_pseudolabels_utils import get_bgs_masks  # noqa: E402

TILE_W, TILE_H = 480, 270
OVERLAY_RGB = (190, 40, 230)  # magenta, close to the paper's overlay colour


def read_rgb_frames(path):
    """Frames of a video file, or of an image sequence given as a glob such as dir/clip_f*.jpg."""
    if any(ch in path for ch in "*?["):
        files = sorted(glob.glob(path))
        if not files:
            raise SystemExit(f"No frames match {path}")
        return [cv2.cvtColor(cv2.imread(f), cv2.COLOR_BGR2RGB) for f in files]
    cap = cv2.VideoCapture(path)
    frames = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
    cap.release()
    if not frames:
        raise SystemExit(f"Could not read frames from {path}")
    return frames


def crop_bottom(frames, frac):
    if frac <= 0:
        return frames
    h = frames[0].shape[0]
    return [f[: int(h * (1 - frac))] for f in frames]


class Flow:
    def __init__(self, device):
        self.device = device
        weights = Raft_Small_Weights.DEFAULT
        self.model = raft_small(weights=weights).to(device).eval()
        self.tf = weights.transforms()

    @torch.no_grad()
    def __call__(self, a, b):
        h, w = a.shape[:2]
        H, W = (h // 8) * 8, (w // 8) * 8
        ta = torch.from_numpy(cv2.resize(a, (W, H))).permute(2, 0, 1)[None]
        tb = torch.from_numpy(cv2.resize(b, (W, H))).permute(2, 0, 1)[None]
        ta, tb = self.tf(ta, tb)
        flow = self.model(ta.to(self.device), tb.to(self.device))[-1]
        return flow  # [1, 2, H, W]


def flow_rgb(flow, size):
    img = flow_to_image(flow)[0].permute(1, 2, 0).cpu().numpy()
    return cv2.resize(img, size)


def overlay(rgb, mask, alpha=0.6):
    out = rgb.copy()
    m = mask > 0
    out[m] = (out[m] * (1 - alpha) + np.array(OVERLAY_RGB) * alpha).astype(np.uint8)
    return out


def make_row(flow_net, video, idx, gap, bg_frames, bgs_thresh, flow_thresh, crop):
    frames = crop_bottom(read_rgb_frames(video), crop)
    j = idx + gap if idx + gap < len(frames) else idx - gap
    f1, f2 = frames[idx], frames[j]
    # Median background from up to bg_frames frames spread evenly over the clip.
    step = max(1, len(frames) // bg_frames)
    background = np.median(np.stack(frames[::step][:bg_frames]), axis=0).astype(np.uint8)

    m1 = get_bgs_masks(f1, background, adjust_vibrance=False, adjust_shadows=False, threshold=bgs_thresh)
    m2 = get_bgs_masks(f2, background, adjust_vibrance=False, adjust_shadows=False, threshold=bgs_thresh)

    def warp(f, m):
        k = (m > 0)[:, :, None]
        return (f * k + background * (1 - k)).astype(np.uint8)

    flow_raw = flow_net(f1, f2)
    flow_bgs = flow_net(warp(f1, m1), warp(f2, m2))

    h, w = f1.shape[:2]
    mag = flow_bgs[0].norm(dim=0).cpu().numpy()
    mag = cv2.resize(mag, (w, h))
    final = ((m1 > 0) & (mag > flow_thresh)).astype(np.uint8) * 255

    size = (TILE_W, TILE_H)
    tiles = [
        cv2.resize(f1, size),
        flow_rgb(flow_raw, size),
        flow_rgb(flow_bgs, size),
        overlay(cv2.resize(f1, size), cv2.resize(final, size, interpolation=cv2.INTER_NEAREST)),
    ]
    return np.hstack(tiles)


def header(labels):
    bar = np.full((40, TILE_W * len(labels), 3), 255, np.uint8)
    for i, text in enumerate(labels):
        (tw, _), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)
        cv2.putText(bar, text, (i * TILE_W + (TILE_W - tw) // 2, 27),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1, cv2.LINE_AA)
    return bar


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--row", action="append", required=True, help="VIDEO:FRAME_INDEX")
    p.add_argument("--out", required=True)
    p.add_argument("--gap", type=int, default=3, help="frame offset of the flow pair")
    p.add_argument("--bg-frames", type=int, default=150)
    p.add_argument("--bgs-thresh", type=int, default=20)
    p.add_argument("--flow-thresh", type=float, default=1.0, help="flow magnitude (px) kept in the final mask")
    p.add_argument("--crop-bottom", type=float, default=0.0, help="fraction of frame height to crop (e.g. watermarks)")
    a = p.parse_args()

    os.makedirs("test", exist_ok=True)  # get_bgs_masks writes debug images there
    net = Flow("cuda" if torch.cuda.is_available() else "cpu")
    rows = []
    for spec in a.row:
        video, idx = spec.rsplit(":", 1)
        print("row:", video, idx, flush=True)
        rows.append(make_row(net, video, int(idx), a.gap, a.bg_frames, a.bgs_thresh, a.flow_thresh, a.crop_bottom))
    grid = np.vstack([header(["Original", "Flow w/o background subtraction",
                              "Flow with background subtraction", "Mask overlay"])] + rows)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    cv2.imwrite(a.out, cv2.cvtColor(grid, cv2.COLOR_RGB2BGR))
    print("wrote", a.out, grid.shape)


if __name__ == "__main__":
    main()
