# Pneumonia Detection from Chest X-Rays – ResNet18 from Scratch vs Transfer Learning 

This project implements a deep learning pipeline for binary classification of chest X-ray images to detect pneumonia. The workflow compares a ResNet-18 model trained from scratch against a pretrained ResNet-18 fine-tuned via transfer learning.

The project evaluates classification performance using overall accuracy and per-class accuracy, while also analyzing convergence behavior through training and validation loss curves. 

The goal is to analyze the impact of transfer learning on convergence speed and classification performance under class imbalance.

| Model | Overall Accuracy | Normal Accuracy | Pneumonia Accuracy |
|-------|------------------|----------------|--------------------|
| Scratch | 83.0% | 55.6% | 99.5% |
| Transfer Learning | 84.9% | 60.3% | 99.7% |

Transfer learning improved minority class (Normal) performance by ~5%, demonstrating better generalization under class imbalance.

> **Evidence class.** These values are as reported from the original run. The run outputs and logs are not stored in this repository, so the values have not been independently recomputed. The accompanying report `Pneumonia_Detection.pdf` also states, without naming the setting, an "Overall Accuracy: 80.13%" (Normal 47.44%, Pneumonia 99.74%). That figure does not match either row above, and the discrepancy is unresolved. The dataset is class-imbalanced, which explains the high Pneumonia accuracy across both models and the comparatively lower performance on the Normal class.

## The workflow includes:  
- Download and prepare the Chest X-Ray Pneumonia dataset from Kaggle.
- Apply data preprocessing and augmentation using torchvision transforms.

Train two models:
- ResNet-18 trained from scratch
- Pretrained ResNet-18 (ImageNet weights) fine-tuned on the dataset
- Track training and validation loss for 15 epochs
- Compute overall classification accuracy
- Compute per-class accuracy (Normal vs Pneumonia)
- Compare convergence behavior between scratch and pretrained models

## Dataset 

The dataset used is from Kaggle: Paul Mooney / Chest X-Ray Pneumonia

- Labeled chest X-ray images
- Two classes: Normal and Pneumonia
- Pre-split into training, validation, and test sets
- Download handled programmatically using the Kaggle API


## Setup

You can install dependencies using either **conda** or **pip**:

### Option 1: Conda (recommended for GPU support)

```bash
conda env create -f environment.yml
conda activate pneumonia_detection
```
### Option 2: pip (CPU-only or lightweight setup)

```bash
pip install -r requirements.txt
```

### Configuration

Kaggle Authentication

This project requires Kaggle API credentials to download the dataset.  
Open `pneumonia_detection.py` and replace:  

```python
KAGGLE_USERNAME = "YOUR_USERNAME"
KAGGLE_KEY = "YOUR_KAGGLE_KEY"
```

## Usage  
Run the main script `pneumonia_detection.py` to:
- Download and extract the dataset
- Initialize the ResNet-18 model
- Train the model for 15 epochs
- Plot training and validation loss curves using Matplotlib
- Evaluate performance on the test set

The script outputs:
- Epoch-by-epoch training and validation loss
- Final overall accuracy
- Per-class accuracy (Normal, Pneumonia)  

## Output
   
Loss curves:
- Training vs Validation Loss (Scratch)
- Training vs Validation Loss (Pretrained)

Classification Results:
- Overall Accuracy
- Normal Class Accuracy
- Pneumonia Class Accuracy

Comparative analysis demonstrating the impact of transfer learning on convergence speed and generalization performance.

---

## Repository Contents

| File | Description |
|------|-------------|
| `pneumonia_detection.py` | Training and evaluation script. It was written for Google Colab: it contains `!` shell commands and uses `/content/` paths. |
| `Pneumonia_Detection.pdf` | Project report (2 pages). |
| `figures/scratch_loss.png`, `figures/pretrained_loss.png` | Training and validation loss curves. |
| `requirements.txt`, `environment.yml` | Pinned dependencies. |
| `CITATION.cff` | Citation metadata. |
| `LICENSE` | MIT License. |

![Loss curves, trained from scratch](figures/scratch_loss.png)
![Loss curves, transfer learning](figures/pretrained_loss.png)

