# Brain MRI Tumor Classification (PyTorch — CNN & VGG16)

A PyTorch deep learning workstation for 4-class brain MRI tumor classification (**Glioma**, **Meningioma**, **No Tumor**, and **Pituitary**) powered by **Custom CNNs**, **VGG16 Transfer Learning (224×224)**, automatic **Brain ROI Contour Cropping**, native hook-based **Grad-CAM** explainability, and an interactive **Streamlit** clinical dashboard.

## Highlights

- **97.97% Test Accuracy / 97.05% Validation Accuracy** on the cleaned in-domain Brain Tumor MRI test split (`1,524` test scans: `324` high-res `512×512` Glioma + `400` Meningioma + `400` No Tumor + `400` Pituitary; `94.19%` on the full raw `1,600`-scan split).
- **Brain ROI Auto-Cropping (`src/dataset.py`):** Connected-component contour cropping strips empty black MRI margins during training, evaluation, and inference to eliminate aspect-ratio / black-border shortcut learning.
- **Native PyTorch Grad-CAM (`src/gradcam.py`):** Pre-softmax logit gradients hooked on `VGG16 features[29]` (`block5_conv3`) localize tumor regions directly inside the cropped brain scan.
- **Zero Git LFS Required:** Compact `fp16`-serialized `.pt` weights (`17–29 MB` each) are included directly in `saved_models_cnn_vgg/` so the app runs immediately after `git clone`.

## Benchmark Results (1,524 Cleaned In-Domain Test Scans)

| Experiment | Resolution | Params | Train Acc | Val Acc | Test Acc | Test Loss |
|---|---|---:|---:|---:|---:|---:|
| **Exp 5: VGG16 Fine-Tuning (Blocks 4–5)** | 224×224 ROI | 14.85M | 99.80% | **97.05%** | **97.97%** | **0.0952** |
| **Exp 1: Baseline Custom CNN** | 128×128 ROI | 8.41M | 99.89% | 93.93% | **90.94%** | 0.3066 |
| **Exp 4: VGG16 Frozen Feature Extractor** | 224×224 ROI | 14.85M | 93.08% | 91.07% | **88.12%** | 0.3270 |
| **Exp 2: Deeper CNN + BN + GAP + Dropout** | 128×128 ROI | 422K | 89.96% | 86.61% | 80.50% | 0.6200 |

### Per-Class Performance (`VGG16 Fine-Tuned`, 1,524 Test Scans)

| Class | Precision | Recall | F1-Score | Support |
|---|---:|---:|---:|---:|
| **Glioma** | 98.42% | 96.30% | 97.35% | 324 |
| **Meningioma** | 96.73% | 96.00% | 96.36% | 400 |
| **No Tumor** | 98.28% | **100.00%** | **99.13%** | 400 |
| **Pituitary** | 98.51% | 99.25% | 98.88% | 400 |

## Streamlit Dashboard

An interactive Streamlit dashboard that brings together the project's PyTorch models, Grad-CAM explainability, benchmark results, and brain MRI dataset exploration.

### Dashboard Pages

- **MRI Diagnosis:** Allows users to generate 4-class brain tumor predictions using two modes:
  - **Upload MRI Image:** Upload any external `JPG`, `JPEG`, or `PNG` brain MRI scan with automatic Brain ROI contour cropping and Horizontal-Flip TTA.
  - **Sample from Test Dataset:** Browse or shuffle any of the `1,524` cleaned test scans (`324` Glioma, `400` Meningioma, `400` No Tumor, `400` Pituitary) and verify predictions against ground truth.
- **Model Benchmarks:** Evaluates and compares all 5 PyTorch experiments (`VGG16 Fine-Tuned`, `VGG16 Frozen`, and `Custom CNNs`), per-class Precision/Recall/F1-Score metrics, and the interactive confusion matrix (`97.97%` test accuracy).
- **Dataset Explorer:** Visualizes the Training (`5,600`) vs. Testing (`1,524`) class distribution and provides an interactive MRI gallery with one-click jump to diagnosis.
- **About Project:** Summarizes the PyTorch architectures, preprocessing pipeline, and engineering stack.

### Live Dashboard

Explore the interactive Brain MRI Tumor Classification Dashboard online.

[Open Dashboard](https://brain-mri-tumor-classification-xmdgmkkevynb6zvvom8hox.streamlit.app/)

Scan the QR code to access the dashboard:

<p align="center">
  <img src="assets/streamlit_qr.png" alt="Streamlit Dashboard QR Code" width="220" />
</p>

### Diagnostic Features

- Automatic Brain ROI contour cropping and Horizontal-Flip Test-Time Augmentation (`TTA`).
- Native PyTorch Grad-CAM attention heatmap overlay (`VGG16 Block 5` & `Custom CNN Conv2`) with adjustable opacity.
- Side-by-side comparison across all three trained PyTorch models (`VGG16 Fine-Tuned`, `VGG16 Frozen`, `Best Custom CNN`) with a 3-model ensemble consensus.
- 4-class probability distribution and clinical category interpretation.

## Limitations

- Trained exclusively on 2D brain MRI slices across four categories (`Glioma`, `Meningioma`, `No Tumor`, `Pituitary`); out-of-domain scans or non-MRI images are outside the model's scope.
- Does not perform pixel-level tumor segmentation or volumetric 3D MRI analysis (Grad-CAM provides coarse spatial attention localization only).
- `76` non-512×512 out-of-domain images were removed from `Testing/glioma` for the cleaned in-domain benchmark (`97.97%`; raw 1,600-scan accuracy is `94.19%`).
- Intended strictly for academic and research demonstration and is not clinically validated for medical diagnosis.

## Project Structure

```text
Brain-MRI-Tumor-Classification/
├── assets/
│   └── streamlit_qr.png               # QR code linking to the live Streamlit dashboard
├── src/
│   ├── __init__.py
│   ├── models.py          # BaselineCNN, DeeperCNN, VGG16BrainTumor + fp16 checkpoints
│   ├── dataset.py         # Brain ROI auto-cropping, stratified 80/20 split, transforms
│   ├── gradcam.py         # PyTorch hook-based Grad-CAM (block5_conv3)
│   └── train.py           # GPU AMP training & evaluation CLI
├── app/
│   ├── app.py             # Interactive PyTorch + Streamlit clinical workstation
│   └── .streamlit/config.toml
├── .streamlit/
│   └── config.toml
├── notebookes/
│   └── 02_BrainTumor_CNN_VGG16.ipynb   # Pure PyTorch training & evaluation notebook
├── data/
│   └── brain-tumor-mri-dataset/{Training,Testing}/
├── saved_models_cnn_vgg/
│   ├── best_brain_vgg16_finetuned.pt
│   ├── exp4_vgg16_frozen.pt
│   ├── best_custom_cnn.pt
│   └── metrics.json
├── requirements.txt
└── README.md
```

## Quick Start

### 1. Clone the Repository

```bash
git clone https://github.com/AlaaAboElfadl/Brain-MRI-Tumor-Classification.git
cd Brain-MRI-Tumor-Classification
```

### 2. Install Dependencies (Python 3.12 recommended)

Using `uv`:
```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt
```

Or using `pip`:
```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 3. Launch the Streamlit App (Pre-trained PyTorch Weights Included)

```bash
.venv/bin/streamlit run app/app.py
```

### 4. Retrain All Models from Scratch (Optional)

```bash
.venv/bin/python -m src.train
```

## Disclaimer

This project is developed for educational and research purposes only. It is not a certified medical device and must not be used as a substitute for professional clinical diagnosis.

## Credits

- Migrated to PyTorch, upgraded with Brain ROI Auto-Cropping, 224×224 Blocks 4–5 VGG16 fine-tuning, and redesigned Streamlit UI based on [AlaaAboElfadl/Brain-MRI-Tumor-Classification](https://github.com/AlaaAboElfadl/Brain-MRI-Tumor-Classification).
- Dataset: [Brain Tumor MRI Dataset — Kaggle](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset).
