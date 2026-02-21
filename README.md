# 🫘 Dry Bean Classification with AWS SageMaker

A complete end-to-end machine learning pipeline for classifying dry bean varieties using a **Random Forest** model trained and optimized on **AWS SageMaker**. This tutorial covers data ingestion, local testing, cloud training, Spot Instance usage, and automated hyperparameter tuning.

---

## 📌 Table of Contents

- [Overview](#overview)
- [Dataset](#dataset)
- [Project Workflow](#project-workflow)
- [Tech Stack](#tech-stack)
- [Prerequisites](#prerequisites)
- [Project Structure](#project-structure)
- [Setup & Usage](#setup--usage)
- [Model Performance](#model-performance)
- [Hyperparameter Tuning](#hyperparameter-tuning)
- [Cost Optimization with Spot Instances](#cost-optimization-with-spot-instances)
- [Results](#results)

---

## Overview

This project demonstrates how to build and deploy a multi-class bean variety classifier using the UCI Dry Bean Dataset. The pipeline is fully hosted on AWS, leveraging:

- **Amazon S3** for dataset storage
- **AWS SageMaker** for managed cloud training
- **SageMaker Hyperparameter Tuner** for automated model optimization
- **Managed Spot Training** for significant cost savings (~74%)

---

## Dataset

**Dry Bean Dataset** — sourced from the UCI Machine Learning Repository.

| Property | Details |
|---|---|
| Records | 13,611 |
| Features | 16 numerical shape/geometry features |
| Target | `Class` — bean variety (e.g., SEKER, BARBUNYA, etc.) |
| Format | `.xlsx` → converted to `.csv` |

**Features include:** `Area`, `Perimeter`, `MajorAxisLength`, `MinorAxisLength`, `AspectRation`, `Eccentricity`, `ConvexArea`, `EquivDiameter`, `Extent`, `Solidity`, `roundness`, `Compactness`, `ShapeFactor1`, `ShapeFactor2`, `ShapeFactor3`, `ShapeFactor4`

---

## Project Workflow

```
Raw Data (.xlsx)
      │
      ▼
Convert to CSV & Upload to S3
      │
      ▼
Exploratory Data Analysis (EDA)
      │
      ▼
Write Training Script (script.py)
      │
      ▼
Local Test (script.py via CLI)
      │
      ▼
SageMaker Training Job (On-Demand)
      │
      ▼
SageMaker Training Job (Spot Instances)
      │
      ▼
Hyperparameter Tuning (HyperparameterTuner)
      │
      ▼
Best Estimator → Model Artifacts on S3
```

---

## Tech Stack

- **Python 3.10**
- **Pandas** — data loading and preprocessing
- **Scikit-learn** — Random Forest classifier, train/test split, balanced accuracy
- **Joblib** — model serialization
- **Boto3** — AWS SDK for Python
- **AWS SageMaker Python SDK** — managed training, SKLearn estimator, hyperparameter tuning
- **Amazon S3** — data and model artifact storage
- **Jupyter Notebook** — interactive development environment (Amazon SageMaker Studio)

---

## Prerequisites

Before running this project, ensure you have the following:

- An **AWS account** with appropriate IAM permissions for SageMaker and S3
- An **S3 bucket** for storing data and model artifacts
- A **SageMaker execution role** with `AmazonSageMakerFullAccess` and `AmazonS3FullAccess`
- This notebook is intended to be run inside a **SageMaker Notebook Instance** or **SageMaker Studio**

### Python Dependencies

```bash
pip install boto3 sagemaker pandas numpy scikit-learn openpyxl joblib
```

---

## Project Structure

```
├── dry-bean-sagemaker.ipynb          # Main notebook (this file)
├── script.py               # SageMaker training entry point
├── data/
│   ├── Dry_Bean_Dataset.xlsx   # Raw dataset
│   └── dry_bean.csv            # Processed dataset (auto-generated)
└── README.md
```

### `script.py` — Training Entry Point

The training script accepts the following CLI arguments:

| Argument | Default | Description |
|---|---|---|
| `--n-estimators` | `100` | Number of trees in the Random Forest |
| `--min-samples-leaf` | `2` | Minimum samples required at a leaf node |
| `--model-dir` | `os.environ['SM_MODEL_DIR']` | Directory to save the trained model |
| `--train` | `os.environ['SM_CHANNEL_TRAIN']` | Path to training data |
| `--test` | `os.environ['SM_CHANNEL_TEST']` | Path to test data |

---

## Setup & Usage

### 1. Clone the Repository

```bash
git clone https://github.com/amna-arshad7/aws-sagemaker-rf-pipeline.git
cd dry-bean-sagemaker
```

### 2. Configure AWS Credentials

Make sure your SageMaker notebook instance has the correct IAM role attached, or configure credentials locally:

```bash
aws configure
```

### 3. Update S3 Bucket Name

In `dry-bean-sagemaker.ipynb`, update the bucket configuration:

```python
BUCKET_URI  = "s3://your-bucket-name"
BUCKET_NAME = "your-bucket-name"
```

### 4. Run the Notebook

Open `dry-bean-sagemaker.ipynb` in SageMaker Studio or a SageMaker Notebook Instance and run all cells in order.

### 5. (Optional) Test the Training Script Locally

```bash
python script.py \
  --n-estimators 100 \
  --min-samples-leaf 2 \
  --model-dir ./ \
  --train ./ \
  --test ./
```

---

## Model Performance

The Random Forest classifier was evaluated using **Balanced Accuracy** to account for class imbalance.

| Split | Balanced Accuracy |
|---|---|
| Train | **1.000** (100%) |
| Test | **0.998** (99.8%) |

> Results from the on-demand SageMaker training job with `n-estimators=100` and `min-samples-leaf=3`.

---

## Hyperparameter Tuning

Automated hyperparameter optimization was performed using **SageMaker HyperparameterTuner**.

| Setting | Value |
|---|---|
| Objective Metric | `balanced-accuracy` (Maximize) |
| Metric Source | Regex extracted from training logs |
| `n-estimators` search range | Integer: 20 – 100 |
| `min-samples-leaf` search range | Integer: 2 – 6 |
| Total Jobs | 10 |
| Parallel Jobs | 2 |

```python
Optimizer = sagemaker.tuner.HyperparameterTuner(
    estimator=sklearn_estimator,
    hyperparameter_ranges=hyperparameter_ranges,
    objective_type="Maximize",
    objective_metric_name="balanced-accuracy",
    max_jobs=10,
    max_parallel_jobs=2,
)
```

The best estimator was retrieved with:

```python
best_estimator = Optimizer.best_estimator()
```

---

## Cost Optimization with Spot Instances

The notebook demonstrates **SageMaker Managed Spot Training**, which uses spare AWS compute capacity at a fraction of the on-demand price.

```python
spot_sklearn_estimator = SKLearn(
    ...
    use_spot_instances=True,
    max_wait=7200,
    max_run=3600,
)
```

**Savings achieved: 74.3%** (Billable seconds: 19 vs. 74 with on-demand)

---

## Results

| Training Mode | Billable Seconds | Test Accuracy |
|---|---|---|
| On-Demand | 74s | 99.8% |
| Spot Instances | 19s (**74.3% cheaper**) | 99.9% |
| Hyperparameter Tuned | — | Best of 10 jobs |

---

## License

This project is licensed under the [MIT License](LICENSE).

---

## Acknowledgements

- Dataset: [UCI Machine Learning Repository — Dry Bean Dataset](https://archive.ics.uci.edu/ml/datasets/Dry+Bean+Dataset)
- AWS SageMaker Documentation: https://docs.aws.amazon.com/sagemaker/
