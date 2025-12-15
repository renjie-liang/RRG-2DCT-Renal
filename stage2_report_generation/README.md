# Stage 2: Report Generation

This module implements the second stage of the two-stage framework: generating radiology reports from CT images and detected clinical features using fine-tuned multi-modal LLMs.

## Overview

Stage 2 takes the clinical features detected by Stage 1 and combines them with CT images to generate comprehensive radiology reports using fine-tuned vision-language models.

## Supported Models

- **Qwen2.5-VL** (7B, 32B)
- **Llama3** (11B, 90B)

## Training Modalities

1. **Multi-modal** - Image + detected features
2. **Image-only** - CT images without features
3. **Feature-only** - Features without images

## Quick Start

### Data Preparation

```bash
# Build multi-modal training dataset
python scripts/data_preparation/build_train_dataset.py

# Build image-only dataset
python scripts/data_preparation/build_train_dataset_only_image.py

# Build feature-only dataset
python scripts/data_preparation/build_train_dataset_only_feature.py
```

### Training

```bash
cd LLaMA-Factory

# Train Qwen2.5-32B with multi-modal data
python ./src/train.py 2DCT_ReportGeneration_FineTune/configs/qwen25_32b/fold0_sft.yaml

# Train with image-only
python ./src/train.py 2DCT_ReportGeneration_FineTune/configs/qwen25_32b_only_image/fold0_sft.yaml
```

### Evaluation

```bash
# Evaluate generated reports
python scripts/evaluate_report_generation.py qwen25_32b
python scripts/evaluate_report_generation.py qwen25_32b_onlyimage
```

## Workflow

1. **Assemble Predictions** - Combine Stage 1 outputs
   ```bash
   python scripts/assemble_feature_predictions.py
   ```

2. **Prepare Datasets** - Create training/validation sets

3. **Fine-tune LLM** - Train vision-language model

4. **Generate Reports** - Inference on test set

5. **Evaluate** - Extract features from reports and compute metrics

## Directory Structure

```
.
├── src/
│   ├── utils.py            # Data I/O utilities
│   └── evaluation/         # Report evaluation
│       ├── extract.py      # Feature extraction from text
│       ├── evaluate.py     # Metric computation
│       └── metrics.py      # Performance metrics
├── scripts/
│   ├── data_preparation/   # Dataset builders
│   ├── assemble_feature_predictions.py
│   ├── evaluate_report_generation.py
│   └── convert_to_excel.py
└── LLaMA-Factory/          # LLM fine-tuning framework
    └── 2DCT_ReportGeneration_FineTune/
        ├── configs/        # Model-specific configs
        └── dataset_info.json
```

## Evaluation Metrics

- **Accuracy, Precision, Recall, F1-Score** (classification features)
- **MSE** (regression features like Size)

## 5-Fold Cross-Validation

The framework supports 5-fold cross-validation for robust evaluation:
- `fold0_sft.yaml` through `fold4_sft.yaml`
