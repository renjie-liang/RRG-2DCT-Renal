# Stage 1: Clinical Feature Detection

This module implements the first stage of the two-stage framework: detecting 8 clinical features from 2D renal CT images using fine-tuned ResNet/ViT/CLIP models.

## Features Detected

1. **Position** - Kidney location (left/right)
2. **Size_cm** - Lesion size in centimeters (regression)
3. **Exophytic** - Exophytic growth pattern
4. **Attenuation** - Attenuation characteristics
5. **Enhancement** - Enhancement pattern
6. **Cyst** - Presence of cyst
7. **Mass** - Presence of mass
8. **Tumor** - Presence of tumor

## Quick Start

### Training a Feature Detector

```bash
# Train Position detector
python train.py configs/train_resnet_Position.yaml

# Train Size detector
python train.py configs/train_resnet_Size.yaml

# Train other features
python train.py configs/train_resnet_Enhancement.yaml
```

### Inference

```bash
# Run inference with trained model
python infer.py saves/Position_0.7132/config.yaml
python infer.py saves/Enhancement_0.8859/config.yaml
```

## Model Architecture

- **Base Models**: ResNet (18/34/50/101), ViT, CLIP
- **Input**: Single-channel 2D CT slices (512×512)
- **Task-Specific Heads**: Binary classification, multi-class classification, or regression
- **Training**: Transfer learning from ImageNet pretrained weights

## Configuration

Each feature has its own YAML configuration file in `configs/`:

- Model architecture (ResNet18/34/50/101)
- Learning rate, batch size, epochs
- Data augmentation (HU value clipping, normalization)
- Task-specific parameters

## Directory Structure

```
.
├── src/                    # Core modules
│   ├── model.py            # MultiTaskResNet/ViT/CLIP
│   ├── dataset.py          # CT image dataset loader
│   ├── config.py           # Config management
│   ├── metrics.py          # Evaluation metrics
│   └── utils.py            # Utilities
├── configs/                # Training configurations
├── scripts/
│   ├── train_specific/     # Feature-specific training scripts
│   ├── data/               # Data generation scripts
│   └── analysis/           # Analysis tools
├── train.py                # Main training script
└── infer.py                # Main inference script
```

## Output Format

Predictions are saved as JSON files:

```json
{
  "patient_id": {
    "Predict_Position": "left",
    "Predict_Size_cm": 2.5,
    "Predict_Enhancement": 0.95
  }
}
```

These predictions are then assembled and used as input for Stage 2 (Report Generation).
