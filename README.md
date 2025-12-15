# RRG-2DCT-Renal: Renal CT Report Generation

> **A Clinically Informed Two-Stage Framework for Renal CT Report Generation**

A multi-modal AI system for automated radiology report generation from renal CT scans. This framework implements a clinically-informed two-stage approach combining feature detection with fine-tuned multi-modal LLMs. This is a **preliminary study** using 2D CT slices as a foundational investigation for future 3D volumetric analysis. The methodology and findings from this work establish the groundwork for more comprehensive 3D renal CT report generation systems.

## System Architecture

```
Stage 1: Clinical Feature Detection
    CT Images → Feature Detection Models → Clinical Features
    (Position, Size, Exophytic, Attenuation, Enhancement, Cyst, Mass, Tumor)

Stage 2: Report Generation
    CT Images + Clinical Features → Fine-tuned Multi-modal LLM → Radiology Reports
```

## Quick Start

### Installation

```bash
# Clone repository
git clone https://github.com/renjie-liang/RRG-2DCT-Renal.git
cd RRG-2DCT-Renal

# Create environment
conda env create -f environment.yml
conda activate renal-ct

```


### Stage 1: Feature Detection Training

```bash
cd stage1_feature_detection

# Train individual feature detectors
python train.py configs/train_resnet_Position.yaml
python train.py configs/train_resnet_Size.yaml
python train.py configs/train_resnet_Enhancement.yaml
# ... (8 features total)
```

### Stage 2: Report Generation Training

```bash
cd stage2_report_generation/LLaMA-Factory

# Train with multi-modal data (fold 0)
python ./src/train.py 2DCT_ReportGeneration_FineTune/configs/qwen25_32b/fold0_sft.yaml
```
Available configurations: `qwen25_32b/`, `qwen25_7b/`, `llama3_90b/`, `llama3_11b/`, and variants (`*_only_image/`, `*_only_feature/`, `*_zero/`).

### Evaluation

```bash
# Evaluate report generation
python stage2_report_generation/scripts/evaluate_report_generation.py qwen25_32b
```

The evaluation pipeline extracts clinical features from generated reports and computes metrics (Accuracy, Precision, Recall, F1-Score, MSE).

## Data and Compliance

This project uses de-identified renal CT imaging data in compliance with HIPAA regulations and IRB protocols. Raw patient data and protected health information (PHI) are not included in this repository. The research follows community standards including DICOM, RadLex, and RSNA guidelines for medical imaging data management.



## Acknowledgments

Built on [LLaMA-Factory](https://github.com/hiyouga/LLaMA-Factory). Designed for HIPAA-compliant medical imaging research.
