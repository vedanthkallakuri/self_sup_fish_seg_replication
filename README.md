# queensland_replication
This project is an implementation of [How to Track and Segment Fish without Human Annotations: A Self-Supervised Deep Learning Approach](https://arxiv.org/abs/2208.10662)  by Saleh, et al. The original paper details the workings of the pipeline, but doesn't have any published code. I implemented the pipeline to use a basline model for future weak/unsupervised fish explorations, and obtained COCO AP/AR results close to the paper's reported results.

## Results

Self-supervised instance segmentation on DeepFish (COCO mask AP, %). SOLOv2 (ResNet-50 FPN) is trained only on
pseudo-labels produced by the background subtraction + RAFT optical flow pipeline, and evaluated on ground-truth masks.

| DeepFish segmentation | AP | AP<sub>50</sub> | AP<sub>75</sub> | AP<sub>M</sub> | AP<sub>L</sub> |
|---|---|---|---|---|---|
| Paper, self-supervised (Saleh et al., Table 1) | – | 75.0 | 24.4 | 31.2 | 43.8 |
| Ours, video-disjoint split (`train_rs` / `test_rs`) | 49.2 | 92.3 | 47.0 | 46.2 | 57.2 |
| Ours, frame-level split (`train` / `test`) | 43.9 | 83.1 | 45.6 | 34.5 | 68.6 |

AP<sub>M</sub> and AP<sub>L</sub> are AP on medium and large objects. The paper does not report overall AP.

**Why our numbers deviate from the paper's.** The exact train/test split used in the paper is not known. The paper
trains on a combination of DeepFish, Seagrass, YouTube-VOS and the Mediterranean Fish Species dataset, and evaluates
on "the other 50%" of DeepFish, Seagrass and YouTube-VOS without publishing which frames or videos that is. We
matched it as closely as we could by combining DeepFish, Seagrass and YouTube-VOS, but the exact train/test split was
estimated through trial and error, so the numbers above are not a like-for-like comparison with the paper's.

### Qualitative: optical flow on DeepFish

The same DeepFish frames shown in the paper's DeepFish optical flow figure, run through our pipeline. Columns, from
left: the original frame, the paper's optical flow with background subtraction, our RAFT optical flow with background
subtraction, and our final pseudo-label mask overlay.

![DeepFish optical flow: paper vs ours](docs/figures/deepfish_flow_comparison.jpg)

Our flow recovers the same fish silhouettes in the same places as the paper's. Flow colours encode motion direction,
so they differ where the frame pair used for the flow differs. Paper flow panels are reproduced from
[arXiv:2208.10662](https://arxiv.org/abs/2208.10662). Our panels are generated with
[`pseudo_label/make_flow_figure.py`](pseudo_label/make_flow_figure.py).
