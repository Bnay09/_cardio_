# CARDIO: ECG Arrhythmia Classification

## Overview

CARDIO is a research project for ECG heartbeat classification using
machine learning and deep learning, with an emphasis on record-wise
evaluation and computational efficiency for potential edge deployment.

The project uses the MIT-BIH Arrhythmia Database and evaluates
heartbeat classification from raw ECG waveform segments.

## Research Objectives

- Classify normal and abnormal heartbeats.
- Compare classical machine-learning and deep-learning approaches.
- Evaluate minority-class detection under imbalanced data.
- Preserve record-wise separation between training, validation, and testing.
- Measure predictive performance, model complexity, and CPU inference time.

## Dataset and Input

- Dataset: MIT-BIH Arrhythmia Database.
- Sampling frequency: 360 Hz.
- ECG leads: MLII and V1 for the two-lead experiments.
- Input window: 0.9 seconds per heartbeat.
- Samples per lead: 324.
- Two-lead input shape: `(2, 324)`.

The dataset is not included in this repository. Obtain it from its
official source and follow its applicable terms of use.

## Classification Tasks

### Binary classification

- N: Normal beats
- S+V: Combined supraventricular and ventricular ectopic beats

### Three-class classification

- N: Normal beats
- S: Supraventricular ectopic beats
- V: Ventricular ectopic beats

## Models

The research code includes experiments with classical machine-learning
and deep-learning models. These include:

- RBF Support Vector Machine (SVM)
- Random Forest
- Multilayer Perceptron (MLP)
- 1D CNN
- BiLSTM
- CNN-BiLSTM
- InceptionTime
- ResNet-based 1D ECG classification

The availability and configuration of individual experiments should be
checked in the `experiments/` directory.

## Evaluation

Evaluation may include:

- Accuracy
- Macro-F1
- Per-class sensitivity / recall
- Specificity
- Confusion matrices
- Model parameter count and checkpoint size
- CPU inference time per beat

Accuracy is considered alongside Macro-F1 and class-wise metrics because
heartbeat datasets can be substantially imbalanced.

## Repository Structure

```text
CARDIO/
├── config.py
├── experiments/
├── models/
├── src/
├── requirements.txt
├── README.md
└── .gitignore
```

Experiment outputs, datasets, and trained model checkpoints are kept
outside version control by default.

## Setup

Create and activate a virtual environment from the project root.

### Windows PowerShell

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Run an experiment using the command and configuration documented in
its corresponding script.

## Reproducibility Notes

- Use record-wise train, validation, and test separation.
- Fit preprocessing and normalization using training data only.
- Report class-wise metrics in addition to overall accuracy.
- Record the random seeds, data split, model configuration, and software
  environment for each experiment.
- Treat results as comparable only when their data splits and evaluation
  protocols are consistent.

## Research Status

This repository is intended for research and experimentation. Reported
performance should be interpreted in the context of the dataset,
class imbalance, record-wise split, and evaluation protocol. The models
are not intended for clinical diagnosis without further validation.
