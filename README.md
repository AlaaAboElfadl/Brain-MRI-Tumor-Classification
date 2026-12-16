# Computer Vision Section Tasks — ANN vs CNN & VGG16 (Two Separate Projects)

هذا المجلد يحتوي على **مشروعين منفصلين بالكامل** (لشخصين مختلفين)، وكل مشروع يتكون من **ملفين Notebook (`.ipynb`)** باستخدام **TensorFlow / Keras** للتشغيل محلياً (Local).

---

## هيكل المشروع (Folder Structure)

```text
Task for Section/
├── requirements.txt
├── README.md
├── Person1_BrainTumor/
│   ├── 01_BrainTumor_ANN.ipynb
│   └── 02_BrainTumor_CNN_VGG16.ipynb
└── Person2_IntelScenes/
    ├── 01_IntelScenes_ANN.ipynb
    └── 02_IntelScenes_CNN_VGG16.ipynb
```

---

## 1. تجهيز البيئة محلياً (Local Setup)

> **ملاحظة مهمة لمستخدمي Windows:**
> تم فحص البيئة وظهر أن لديك **Python 3.11** (و `tensorflow` و `kagglehub` و `jupyter` غير مثبتة بعد في البيئة الافتراضية). يُفضّل إنشاء Virtual Environment وتثبيت المكتبات بداخلها:

افتح PowerShell داخل مجلد المشروع ونفّذ الأوامر التالية:

```powershell
# 1) إنشاء بيئة افتراضية (اختياري لكنه الأفضل)
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2) تحديث pip وتثبيت المكتبات المطلوبة
python -m pip install --upgrade pip
pip install -r requirements.txt

# 3) تشغيل Jupyter Notebook (أو افتح الملفات مباشرة من VS Code واختار كيرنل .venv)
jupyter notebook
```

> **ملاحظة عن كارت الشاشة (GPU) على Windows:**
> - على Windows مباشرةً، إصدارات TensorFlow 2.11+ تعمل على **CPU** تلقائياً.
> - كل نوتبوك فيه متغير `FAST_MODE = False` في أعلى الملف؛ لو جهازك بطيء أثناء التجربة الأولية تقدر تغيره إلى `True` لتجربة الكود بسرعة (Epochs أقل)، وبعدين ترجعه `False` للتدريب الكامل وأفضل نتائج.
> - لو عندك WSL2 مع CUDA أو جهاز فيه GPU مدعوم، النوتبوك يفعّل `memory_growth` تلقائياً لاستغلال الـ GPU بأمان.

---

## 2. تحميل الداتاسيت (طريقتان — أوتوماتيك أو يدوي)

كل نوتبوك مبرمج بحيث:
1. يبحث أولاً عن الداتاسيت محلياً داخل مجلد `data/`.
2. إذا لم يجدها، يقوم تلقائياً بتحميلها من Kaggle باستخدام مكتبة `kagglehub` (لا تحتاج `kaggle.json` للبيانات العامة، فقط اتصال إنترنت).

### أو التحميل اليدوي من Kaggle (لو حابب تنزلهم بنفسك):
- **مشروع الشخص الأول (Brain Tumor MRI):**
  - الرابط: `https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset`
  - فك الضغط داخل: `Person1_BrainTumor/data/brain-tumor-mri-dataset/` (بحيث يحتوي على `Training/` و `Testing/`).

- **مشروع الشخص الثاني (Intel Image Classification):**
  - الرابط: `https://www.kaggle.com/datasets/puneet6060/intel-image-classification`
  - فك الضغط داخل: `Person2_IntelScenes/data/intel-image-classification/` (بحيث يحتوي على `seg_train/` و `seg_test/`).

---

## 3. ملخص التجارب داخل كل مشروع

### الشخص الأول — Brain Tumor MRI (4 Classes: Glioma, Meningioma, No Tumor, Pituitary)
1. **`01_BrainTumor_ANN.ipynb`** (صور Grayscale `64×64`):
   - **Exp 1:** Baseline Shallow ANN (`Dense 128`)
   - **Exp 2:** Deeper ANN (`512 → 256 → 128`)
   - **Exp 3:** Regularized ANN (`BatchNormalization + Dropout`)
   - **Exp 4:** Weight Decay (`L2`) + `ReduceLROnPlateau` + `EarlyStopping`
   - **Exp 5:** Optimizer Comparison (`RMSprop`) + Balanced `class_weight`
2. **`02_BrainTumor_CNN_VGG16.ipynb`** (صور `128×128×3`):
   - **Exp 1:** Baseline Custom CNN (2 Conv Blocks)
   - **Exp 2:** Deeper VGG-Style Custom CNN (`BatchNorm + GlobalAveragePooling2D + Dropout`)
   - **Exp 3:** Custom CNN + Medical-Safe Data Augmentation
   - **Exp 4:** Transfer Learning — `VGG16` (Feature Extraction, Frozen Base)
   - **Exp 5:** `VGG16` Fine-Tuning (Unfreezing `block5` with LR `1e-5`)

### الشخص الثاني — Intel Image Classification (6 Classes: Buildings, Forest, Glacier, Mountain, Sea, Street)
1. **`01_IntelScenes_ANN.ipynb`** (صور RGB `64×64×3`):
   - **Exp 1:** Baseline MLP with `SGD + Momentum`
   - **Exp 2:** Deeper Pyramid MLP (`512 → 256 → 128`) with `Adam`
   - **Exp 3:** `LeakyReLU` + `BatchNormalization`
   - **Exp 4:** `Dropout` + `L2 Regularization` + `Label Smoothing`
   - **Exp 5:** Tuned ANN + Mild Data Augmentation + LR Scheduling
2. **`02_IntelScenes_CNN_VGG16.ipynb`** (صور RGB `150×150×3`):
   - **Exp 1:** Baseline 3-Block Custom CNN
   - **Exp 2:** Paired-Conv CNN + `BatchNorm` + `SpatialDropout2D` + `GAP`
   - **Exp 3:** Custom CNN + Scene Data Augmentation + `Label Smoothing`
   - **Exp 4:** Transfer Learning — `VGG16` (Frozen ImageNet Backbone)
   - **Exp 5:** `VGG16` Fine-Tuning (Unfreezing `block4` & `block5` top layers with LR `1e-5`)
