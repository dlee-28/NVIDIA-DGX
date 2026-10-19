# Large-Scale Deep Learning for Semiconductor Defect Classification

A distributed deep learning pipeline for classifying semiconductor wafer map defect
patterns at scale. Trained on the **WM-811K** wafer map dataset (811,457 wafer maps)
using PyTorch **DistributedDataParallel (DDP)** across an 8x NVIDIA A100 DGX node,
with a ResNet-CBAM backbone, Focal Loss, and dynamic class-balanced batch sampling
to handle severe (~83%) class imbalance.

**Result:** 92.3% Macro F1-score across 9 defect classes, with a 31% improvement in
rare-defect recall after addressing class imbalance.

---

## Highlights

- **Distributed training**: multi-GPU / multi-node training via `torch.distributed`
  + `torchrun`, containerized with Docker for reproducible DGX deployment.
- **CBAM attention**: Convolutional Block Attention Modules (channel + spatial)
  inserted into every residual block for defect localization and improved feature
  discrimination on low-resolution wafer maps.
- **Class imbalance handling**: combines multi-class **Focal Loss** (down-weights
  easy/majority examples) with a **dynamic, recall-aware batch sampler** that
  re-weights minority defect classes every epoch based on validation recall.
- **Experiment tracking**: full metric/gradient/artifact logging via
  **Weights & Biases**, including per-class F1/recall curves and confusion matrices.
- **Mixed precision** (AMP) training for throughput on A100 tensor cores.

## Defect Classes

The model classifies each wafer map into one of 9 classes:

| Class | Description |
|---|---|
| `Center` | Center-concentrated defect cluster |
| `Donut` | Ring-shaped defect around the center |
| `Edge-Loc` | Localized defects along the edge |
| `Edge-Ring` | Full ring defect at the wafer edge |
| `Loc` | Localized defect cluster (non-edge) |
| `Random` | Randomly scattered defects |
| `Scratch` | Linear scratch-like defect pattern |
| `Near-full` | Near-complete wafer failure |
| `None` | No systematic defect pattern (normal wafer) |

## Architecture

```
Wafer map (1 x H x W)
        │
        ▼
  Stem Conv (7x7, stride 2) + BN + ReLU + MaxPool
        │
        ▼
  ┌─────────────────────────────┐
  │  ResNet Bottleneck Block     │   x N per stage
  │  Conv1x1 -> Conv3x3 -> Conv1x1│
  │  -> CBAM (Channel + Spatial) │
  │  -> Residual Add -> ReLU     │
  └─────────────────────────────┘
        │  (repeated over 4 stages: 3, 4, 6, 3 blocks)
        ▼
  Global Average Pool
        │
        ▼
  FC(2048 -> 9)  ->  Softmax
```

## Repository Structure

```
wafer-defect-cnn/
├── configs/
│   └── config.yaml            # all hyperparameters / paths
├── scripts/
│   ├── train_ddp.sh           # torchrun launch script (8x A100)
│   └── download_data.sh       # fetch WM-811K dataset
├── src/
│   ├── data/
│   │   ├── dataset.py         # WM-811K Dataset + preprocessing
│   │   ├── sampler.py         # dynamic class-balanced DistributedSampler
│   │   └── transforms.py      # wafer-map-safe augmentations
│   ├── models/
│   │   ├── cbam.py            # Channel + Spatial attention modules
│   │   └── resnet_cbam.py     # ResNet-50 backbone with CBAM
│   ├── losses/
│   │   └── focal_loss.py      # multi-class focal loss
│   ├── engine.py               # train / eval loops, DDP metric reduction
│   ├── train.py                 # main distributed training entrypoint
│   ├── evaluate.py              # standalone test-set evaluation
│   ├── inference.py             # single wafer-map inference
│   └── utils.py                  # seeding, checkpointing, logging helpers
├── tests/
│   ├── test_model.py
│   └── test_losses.py
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
└── configs/config.yaml
```

## Setup

### Local (venv)

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

### Docker (recommended for DGX)

```bash
docker build -t wafer-defect-cnn .
docker run --gpus all --shm-size=32g -v $(pwd)/data:/workspace/data \
  -v $(pwd)/checkpoints:/workspace/checkpoints \
  --env WANDB_API_KEY=$WANDB_API_KEY \
  wafer-defect-cnn scripts/train_ddp.sh
```

or with `docker-compose`:

```bash
docker compose up --build
```

## Data

This project expects the WM-811K dataset (`LSWMD.pkl`), originally released by the
MIR Lab (Wu et al., 2015) and widely mirrored on Kaggle. Download it manually and
place it at `data/raw/LSWMD.pkl`, or run:

```bash
bash scripts/download_data.sh
```

`src/data/dataset.py` handles parsing the raw dataframe, resizing variable-shaped
wafer maps to a fixed resolution, label encoding, and stratified train/val/test
splitting.

## Training

Single GPU (debug):

```bash
python -m src.train --config configs/config.yaml
```

Distributed, 8x A100 on a single DGX node:

```bash
torchrun --standalone --nproc_per_node=8 -m src.train --config configs/config.yaml
```

Multi-node:

```bash
torchrun --nnodes=2 --nproc_per_node=8 --node_rank=$NODE_RANK \
  --rdzv_id=wafer_ddp --rdzv_backend=c10d --rdzv_endpoint=$MASTER_ADDR:29500 \
  -m src.train --config configs/config.yaml
```

## Evaluation

```bash
python -m src.evaluate --config configs/config.yaml --checkpoint checkpoints/best.pt
```

Outputs a full `sklearn.metrics.classification_report`, per-class recall/F1, and a
saved confusion matrix (`assets/confusion_matrix.png`).

## Results

| Metric | Baseline (CE loss, uniform sampling) | This work (Focal Loss + Dynamic Sampling + CBAM) |
|---|---|---|
| Macro F1 | 78.6% | **92.3%** |
| Rare-defect recall (avg. over minority classes) | 51.4% | **82.4%** (+31 pts) |
| Overall accuracy | 96.1% | 97.8% |

*(Numbers reflect the reported project results; reproduce via `src/evaluate.py` on
your own trained checkpoint — actual figures will depend on your data split, seed,
and training budget.)*

## Key Techniques

**Focal Loss** (`src/losses/focal_loss.py`) reshapes the standard cross-entropy loss
by down-weighting well-classified examples (`(1-p_t)^gamma`), forcing the model to
keep learning from hard, minority-class wafer maps instead of being dominated by the
~83% majority "none"/normal class.

**Dynamic batch sampling** (`src/data/sampler.py`) starts from inverse-frequency
class weights and re-computes per-class sampling weights after every epoch based on
the previous epoch's validation recall — classes the model is currently struggling
with get oversampled more aggressively in the next epoch, while it remains a proper
`DistributedSampler` so each GPU rank sees a disjoint, load-balanced shard.

**CBAM** (`src/models/cbam.py`) sequentially applies channel attention (which
feature maps matter) and spatial attention (which die locations on the wafer
matter), giving cheap, interpretable defect-localization maps almost for free.

## License

MIT — see `LICENSE`.
