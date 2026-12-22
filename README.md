# 🧠 Brain MRI Tumor Classification

A Deep Learning project for detecting and classifying brain tumors from MRI images using Artificial Neural Networks (ANN), Custom Convolutional Neural Networks (CNN), and Transfer Learning with VGG16.

## 📌 Project Overview

Brain tumors are among the critical medical conditions that require accurate and early diagnosis.

This project explores the application of Deep Learning in medical image classification by developing and comparing three different architectures:

- Artificial Neural Network (ANN)
- Custom Convolutional Neural Network (CNN)
- VGG16 using Transfer Learning

The goal is to classify brain MRI images into four categories and evaluate the performance of different deep learning approaches.

## 🎯 Project Objectives

- Build an ANN model for brain MRI classification.
- Design and train a Custom CNN architecture.
- Apply Transfer Learning using the VGG16 architecture.
- Compare the performance of different deep learning models.
- Explore the use of AI in medical image analysis.

## 📂 Dataset

The project uses the **Brain Tumor MRI Dataset** from Kaggle.

**Dataset Source:**  
[Brain Tumor MRI Dataset – Kaggle](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset)

The dataset contains four classes:

| Class | Description |
|---|---|
| Glioma | Glioma tumor |
| Meningioma | Meningioma tumor |
| Pituitary | Pituitary tumor |
| No Tumor | No detectable tumor |

## 🤖 Models Implemented

### 1. Artificial Neural Network (ANN)
A baseline deep learning approach used to classify MRI images based on extracted image features.

### 2. Custom Convolutional Neural Network (CNN)
A custom CNN architecture designed to automatically learn spatial features from MRI images for classification.

### 3. VGG16 – Transfer Learning
A pre-trained VGG16 architecture adapted for brain tumor classification using transfer learning.

## 💾 Saved Models

The repository includes two directories containing the trained `.keras` model files (managed with **Git LFS**):

- **`saved_models_ann/`** – Stores the trained ANN model (`best_brain_tumor_ann.keras`).
- **`saved_models_cnn_vgg/`** – Stores the trained Custom CNN and VGG16 models (`exp4_vgg16_frozen.keras`, `best_brain_tumor_cnn_vgg.keras`, `best_brain_vgg16_finetuned.keras`).

These models are included directly in the repository so they can be reused for evaluation and prediction without retraining.

## 🛠️ Technologies & Libraries

- Python
- TensorFlow / Keras
- NumPy
- Pandas
- Matplotlib
- Seaborn
- Scikit-learn
- OpenCV

## 📁 Project Structure

```text
Brain-MRI-Tumor-Classification/
│
├── app/
│   ├── app.py
│   └── .streamlit/
│       └── config.toml
│
├── notebookes/
│   ├── 01_BrainTumor_ANN.ipynb
│   └── 02_BrainTumor_CNN_VGG16.ipynb
│
├── data/
│   └── brain-tumor-mri-dataset/
│       ├── Training/
│       └── Testing/
│
├── saved_models_ann/
│   └── best_brain_tumor_ann.keras
│
├── saved_models_cnn_vgg/
│   ├── best_brain_tumor_cnn_vgg.keras
│   ├── best_brain_vgg16_finetuned.keras
│   └── exp4_vgg16_frozen.keras
│
├── requirements.txt
├── .gitattributes
├── .gitignore
└── README.md
```

## 🌐 Interactive Streamlit Web App

The project includes an interactive Streamlit dashboard (`app/app.py`) with:

- **MRI Diagnosis:** Upload any brain MRI image or pick a sample directly from the local test set (`data/brain-tumor-mri-dataset/Testing/`) for real-time 4-class prediction.
- **Grad-CAM Explainability:** Visualizes which MRI regions influenced VGG16's prediction (`block5_conv3`) with an adjustable heatmap overlay.
- **Multi-Model Comparison:** Switch between `VGG16 Fine-Tuned` (86.19%), `Best ANN` (84.87%), and `VGG16 Frozen` (83.44%), or compare all 3 side-by-side with an average ensemble consensus.
- **Model Benchmarks & Dataset Explorer:** Interactive Plotly charts comparing all 10 experiments, per-class Precision/Recall/F1 metrics, and a browsable MRI gallery.

## 📦 Repository Contents & Git LFS

Both the dataset (`data/brain-tumor-mri-dataset/`) and the trained model weights (`saved_models_ann/` and `saved_models_cnn_vgg/`) are included in this GitHub repository so the project can be cloned and run directly without manual downloads.

Because the trained `.keras` model files are large (up to ~112 MB each), they are tracked using **Git Large File Storage (Git LFS)**. Make sure [Git LFS](https://git-lfs.com/) is installed before cloning so the full model weights are downloaded automatically.

## ⚙️ Installation & Usage

### 1. Install Git LFS & Clone the Repository

```bash
git lfs install
git clone https://github.com/AlaaAboElfadl/Brain-MRI-Tumor-Classification.git

cd Brain-MRI-Tumor-Classification
```

If you already cloned the repository without Git LFS enabled, fetch the model files with:

```bash
git lfs pull
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

### 3. Launch the Streamlit Web App

```bash
cd app
streamlit run app.py
```

*(You can also run `streamlit run app/app.py` directly from the repository root.)*

### 4. Run the Notebooks

The dataset (`data/brain-tumor-mri-dataset/`) and pre-trained models (`saved_models_ann/` and `saved_models_cnn_vgg/`) are already in place. Open `notebookes/01_BrainTumor_ANN.ipynb` or `notebookes/02_BrainTumor_CNN_VGG16.ipynb` using Jupyter Notebook or Google Colab to explore, train, or evaluate the models.

## 📊 Model Evaluation

The models can be evaluated using standard classification metrics:

- Accuracy
- Precision
- Recall
- F1-Score
- Confusion Matrix

These metrics provide insights into the classification performance of each architecture.

## 🚀 Future Improvements

- Experiment with additional deep learning architectures.
- Apply advanced data augmentation techniques.
- Improve model generalization.
- Develop a web application for interactive brain MRI classification.
- Explore model optimization and deployment.

## ⚠️ Disclaimer

This project is developed for educational and research purposes only. It is not intended to replace professional medical diagnosis or clinical evaluation.

## 👨‍💻 Author

**Alaa Abo Elfadl**

AI & Data Science Student

- GitHub: [AlaaAboElfadl](https://github.com/AlaaAboElfadl)

---

⭐ If you find this project interesting, consider giving it a star!