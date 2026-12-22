from __future__ import annotations

import json
import os
import random
import re
import tempfile
import zipfile
from pathlib import Path
from typing import Any

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import matplotlib.cm as mpl_cm
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from PIL import Image

# ---------------------------------------------------------------------------
# Page configuration
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Brain MRI Tumor Classification",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Project constants & metadata
# ---------------------------------------------------------------------------
_SCRIPT_DIR = Path(__file__).resolve().parent
BASE_DIR = (
    _SCRIPT_DIR
    if (_SCRIPT_DIR / "saved_models_cnn_vgg").is_dir()
    else _SCRIPT_DIR.parent
)
DATA_DIR = BASE_DIR / "data" / "brain-tumor-mri-dataset"
TRAIN_DIR = DATA_DIR / "Training"
TEST_DIR = DATA_DIR / "Testing"

CLASS_NAMES = ["glioma", "meningioma", "notumor", "pituitary"]

CLASS_INFO: dict[str, dict[str, str]] = {
    "glioma": {
        "label": "Glioma Tumor",
        "color": "#f43f5e",
        "bg": "rgba(244, 63, 94, 0.14)",
        "badge": "Tumor Detected",
        "summary": (
            "Gliomas originate in the glial cells that surround and support neurons "
            "in the brain and spinal cord. They vary in grade and require specialist "
            "neuroradiology review."
        ),
    },
    "meningioma": {
        "label": "Meningioma Tumor",
        "color": "#f59e0b",
        "bg": "rgba(245, 158, 11, 0.14)",
        "badge": "Tumor Detected",
        "summary": (
            "Meningiomas arise from the meninges—the protective membranes surrounding "
            "the brain and spinal cord. Most meningiomas are slow-growing and benign."
        ),
    },
    "notumor": {
        "label": "No Tumor",
        "color": "#10b981",
        "bg": "rgba(16, 185, 129, 0.14)",
        "badge": "Normal Scan",
        "summary": (
            "No signs of glioma, meningioma, or pituitary tumor were detected by the "
            "model in this MRI slice."
        ),
    },
    "pituitary": {
        "label": "Pituitary Tumor",
        "color": "#a855f7",
        "bg": "rgba(168, 85, 247, 0.14)",
        "badge": "Tumor Detected",
        "summary": (
            "Pituitary tumors develop in the pituitary gland at the base of the brain. "
            "They are commonly benign adenomas that can influence hormone regulation."
        ),
    },
}

MODEL_REGISTRY: dict[str, dict[str, Any]] = {
    "vgg16_finetuned": {
        "name": "VGG16 Fine-Tuned (Best Overall)",
        "short_name": "VGG16 Fine-Tuned",
        "path": BASE_DIR / "saved_models_cnn_vgg" / "best_brain_tumor_cnn_vgg.keras",
        "input_size": (128, 128),
        "color_mode": "RGB",
        "preprocess": "vgg16",
        "gradcam": True,
        "test_acc": 86.19,
        "val_acc": 92.50,
        "params": "14.85M",
        "notebook": "02_BrainTumor_CNN_VGG16.ipynb (Exp 5)",
        "description": (
            "Pre-trained VGG16 backbone with Block 5 unfrozen and fine-tuned at "
            "Adam(1e-5) + GlobalAveragePooling2D + BatchNorm + Dense(256) + Dropout(0.5)."
        ),
    },
    "ann_best": {
        "name": "Best ANN — RMSprop + Class Weights",
        "short_name": "Best ANN",
        "path": BASE_DIR / "saved_models_ann" / "best_brain_tumor_ann.keras",
        "input_size": (64, 64),
        "color_mode": "L",
        "preprocess": "builtin_rescale",
        "gradcam": False,
        "test_acc": 84.87,
        "val_acc": 90.54,
        "params": "2.27M",
        "notebook": "01_BrainTumor_ANN.ipynb (Exp 5)",
        "description": (
            "Deep MLP (512-256-128) on 64×64 grayscale MRIs with built-in rescaling, "
            "L2 regularization, BatchNorm, Dropout, RMSprop, and balanced class weights."
        ),
    },
    "vgg16_frozen": {
        "name": "VGG16 Frozen Feature Extractor",
        "short_name": "VGG16 Frozen",
        "path": BASE_DIR / "saved_models_cnn_vgg" / "exp4_vgg16_frozen.keras",
        "input_size": (128, 128),
        "color_mode": "RGB",
        "preprocess": "vgg16",
        "gradcam": True,
        "test_acc": 83.44,
        "val_acc": 89.46,
        "params": "14.85M",
        "notebook": "02_BrainTumor_CNN_VGG16.ipynb (Exp 4)",
        "description": (
            "Frozen ImageNet VGG16 convolutional base paired with a custom trainable "
            "classification head trained with data augmentation."
        ),
    },
}

EXPERIMENTS_DATA = pd.DataFrame(
    [
        # Notebook 2 — CNN & VGG16
        {
            "Family": "VGG16 Transfer Learning",
            "Experiment": "VGG16 Fine-Tuning (Block 5)",
            "Params": 14_849_092,
            "Epochs": 5,
            "Train Acc (%)": 97.41,
            "Val Acc (%)": 92.50,
            "Test Acc (%)": 86.19,
            "Test Loss": 0.8857,
        },
        {
            "Family": "Custom CNN",
            "Experiment": "Baseline Custom CNN",
            "Params": 8_408_644,
            "Epochs": 7,
            "Train Acc (%)": 97.41,
            "Val Acc (%)": 91.34,
            "Test Acc (%)": 83.88,
            "Test Loss": 0.9234,
        },
        {
            "Family": "VGG16 Transfer Learning",
            "Experiment": "VGG16 Feature Extraction (Frozen)",
            "Params": 14_849_092,
            "Epochs": 6,
            "Train Acc (%)": 92.66,
            "Val Acc (%)": 89.46,
            "Test Acc (%)": 83.44,
            "Test Loss": 0.7772,
        },
        {
            "Family": "Custom CNN",
            "Experiment": "Deeper CNN + BN + GAP + Dropout",
            "Params": 423_268,
            "Epochs": 14,
            "Train Acc (%)": 90.13,
            "Val Acc (%)": 90.54,
            "Test Acc (%)": 79.25,
            "Test Loss": 0.7246,
        },
        {
            "Family": "Custom CNN",
            "Experiment": "Deeper CNN + Data Augmentation",
            "Params": 423_268,
            "Epochs": 10,
            "Train Acc (%)": 80.56,
            "Val Acc (%)": 82.77,
            "Test Acc (%)": 72.00,
            "Test Loss": 0.8647,
        },
        # Notebook 1 — ANN
        {
            "Family": "ANN",
            "Experiment": "ANN Exp 5: RMSprop + Class Weights",
            "Params": 2_265_092,
            "Epochs": 19,
            "Train Acc (%)": 99.42,
            "Val Acc (%)": 90.54,
            "Test Acc (%)": 84.87,
            "Test Loss": 1.0680,
        },
        {
            "Family": "ANN",
            "Experiment": "ANN Exp 4: BN + Dropout + L2 + LR Sched",
            "Params": 2_265_092,
            "Epochs": 14,
            "Train Acc (%)": 98.30,
            "Val Acc (%)": 88.75,
            "Test Acc (%)": 82.19,
            "Test Loss": 0.9985,
        },
        {
            "Family": "ANN",
            "Experiment": "ANN Exp 2: Deeper ANN (512-256-128)",
            "Params": 2_262_404,
            "Epochs": 20,
            "Train Acc (%)": 96.34,
            "Val Acc (%)": 86.96,
            "Test Acc (%)": 79.94,
            "Test Loss": 1.4804,
        },
        {
            "Family": "ANN",
            "Experiment": "ANN Exp 1: Baseline Shallow ANN",
            "Params": 524_932,
            "Epochs": 20,
            "Train Acc (%)": 98.97,
            "Val Acc (%)": 88.21,
            "Test Acc (%)": 79.62,
            "Test Loss": 1.2054,
        },
        {
            "Family": "ANN",
            "Experiment": "ANN Exp 3: Deeper ANN + BN + Dropout",
            "Params": 2_265_092,
            "Epochs": 20,
            "Train Acc (%)": 90.92,
            "Val Acc (%)": 80.27,
            "Test Acc (%)": 72.25,
            "Test Loss": 1.2861,
        },
    ]
)

PER_CLASS_METRICS = pd.DataFrame(
    [
        # VGG16 Fine-Tuned (86.19% overall)
        {"Model": "VGG16 Fine-Tuned", "Class": "Glioma", "Precision": 95.49, "Recall": 68.75, "F1-Score": 79.94},
        {"Model": "VGG16 Fine-Tuned", "Class": "Meningioma", "Precision": 85.40, "Recall": 77.50, "F1-Score": 81.26},
        {"Model": "VGG16 Fine-Tuned", "Class": "No Tumor", "Precision": 80.32, "Recall": 100.00, "F1-Score": 89.09},
        {"Model": "VGG16 Fine-Tuned", "Class": "Pituitary", "Precision": 87.36, "Recall": 98.50, "F1-Score": 92.60},
        # Best ANN (84.88% overall)
        {"Model": "Best ANN", "Class": "Glioma", "Precision": 78.27, "Recall": 74.75, "F1-Score": 76.47},
        {"Model": "Best ANN", "Class": "Meningioma", "Precision": 84.20, "Recall": 73.25, "F1-Score": 78.34},
        {"Model": "Best ANN", "Class": "No Tumor", "Precision": 85.40, "Recall": 98.00, "F1-Score": 91.27},
        {"Model": "Best ANN", "Class": "Pituitary", "Precision": 91.00, "Recall": 93.50, "F1-Score": 92.23},
    ]
)

# ---------------------------------------------------------------------------
# Custom styling
# ---------------------------------------------------------------------------
st.markdown(
    """
    <style>
    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2.5rem;
    }
    .hero-card {
        background: linear-gradient(135deg, rgba(14, 165, 233, 0.16), rgba(99, 102, 241, 0.14));
        border: 1px solid rgba(56, 189, 248, 0.28);
        border-radius: 16px;
        padding: 1.4rem 1.75rem;
        margin-bottom: 1.25rem;
    }
    .hero-title {
        font-size: 1.95rem;
        font-weight: 750;
        margin: 0 0 0.3rem 0;
        color: #f8fafc;
        letter-spacing: -0.02em;
    }
    .hero-subtitle {
        font-size: 0.98rem;
        color: #cbd5e1;
        margin: 0;
    }
    .diagnosis-card {
        border-radius: 14px;
        padding: 1.25rem 1.4rem;
        margin-bottom: 1rem;
    }
    .diagnosis-badge {
        display: inline-block;
        padding: 0.22rem 0.65rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        margin-bottom: 0.5rem;
    }
    .diagnosis-label {
        font-size: 1.65rem;
        font-weight: 800;
        margin: 0.1rem 0 0.35rem 0;
        color: #f8fafc;
    }
    .diagnosis-conf {
        font-size: 1.05rem;
        font-weight: 600;
        margin-bottom: 0.55rem;
    }
    .diagnosis-desc {
        font-size: 0.9rem;
        color: #cbd5e1;
        line-height: 1.5;
        margin: 0;
    }
    .info-pill {
        background: rgba(30, 41, 59, 0.8);
        border: 1px solid rgba(148, 163, 184, 0.22);
        border-radius: 12px;
        padding: 0.85rem 1rem;
        margin-bottom: 0.75rem;
    }
    .disclaimer-box {
        background: rgba(245, 158, 11, 0.10);
        border-left: 4px solid #f59e0b;
        border-radius: 8px;
        padding: 0.85rem 1rem;
        font-size: 0.88rem;
        color: #fde68a;
        margin-top: 1rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# TensorFlow / Keras loading & inference helpers
# ---------------------------------------------------------------------------
def _strip_unsupported_keys(obj: Any, keys_to_remove: set[str]) -> Any:
    """Recursively remove newer Keras serialization keys for backward compatibility."""
    if isinstance(obj, dict):
        return {
            k: _strip_unsupported_keys(v, keys_to_remove)
            for k, v in obj.items()
            if k not in keys_to_remove
        }
    if isinstance(obj, list):
        return [_strip_unsupported_keys(item, keys_to_remove) for item in obj]
    return obj


def _is_git_lfs_pointer(file_path: Path) -> bool:
    try:
        if file_path.stat().st_size > 1024:
            return False
        head = file_path.read_text(encoding="utf-8", errors="ignore")
        return head.startswith("version https://git-lfs.github.com/spec/v1")
    except OSError:
        return False


def _extract_unsupported_keys(err_msg: str) -> set[str]:
    """Extract unrecognized/unexpected keyword argument names from Keras errors."""
    found: set[str] = set()
    # Pattern 1: unexpected keyword argument 'foo'
    for m in re.findall(r"unexpected keyword argument ['\"]([a-zA-Z0-9_]+)['\"]", err_msg):
        found.add(m)
    # Pattern 2: Unrecognized keyword arguments passed to Layer: {'a': ..., 'b': ...}
    for block in re.findall(r"Unrecognized keyword arguments[^:]*:\s*\{([^}]+)\}", err_msg):
        for m in re.findall(r"['\"]([a-zA-Z0-9_]+)['\"]\s*:", block):
            found.add(m)
    return found


@st.cache_resource(show_spinner="Loading deep learning model...")
def load_keras_model(model_key: str):
    """Load a saved .keras model with automatic compatibility across Keras 3 versions."""
    from tensorflow import keras

    spec = MODEL_REGISTRY[model_key]
    model_path: Path = spec["path"]

    if not model_path.exists():
        raise FileNotFoundError(f"Model file not found: {model_path}")

    if _is_git_lfs_pointer(model_path):
        raise RuntimeError(
            f"'{model_path.name}' is a Git LFS pointer file. "
            "Run `git lfs pull` in the project directory to download the actual model weights."
        )

    try:
        return keras.models.load_model(model_path, compile=False)
    except Exception as exc:
        err_msg = str(exc)
        unsupported_keys = {
            "quantization_config",
            "input_axes",
            "output_axes",
            "renorm",
            "renorm_clipping",
            "renorm_momentum",
        }
        detected = _extract_unsupported_keys(err_msg)
        compat_markers = (
            "Unrecognized keyword arguments",
            "unexpected keyword argument",
            "quantization_config",
            "input_axes",
            "output_axes",
            "renorm",
        )
        if not detected and not any(marker in err_msg for marker in compat_markers):
            raise
        unsupported_keys.update(detected)

        # Newer Keras 3.x releases serialize extra keys that older Keras 3.x runtimes
        # reject. Strip unsupported keys in a temporary .keras archive and retry.
        last_err: Exception = exc
        for _ in range(6):
            try:
                with tempfile.TemporaryDirectory() as tmpdir:
                    patched_path = Path(tmpdir) / model_path.name
                    with zipfile.ZipFile(model_path, "r") as zin, zipfile.ZipFile(
                        patched_path, "w", compression=zipfile.ZIP_STORED
                    ) as zout:
                        for item in zin.infolist():
                            data = zin.read(item.filename)
                            if item.filename == "config.json":
                                cfg = json.loads(data.decode("utf-8"))
                                cfg = _strip_unsupported_keys(cfg, unsupported_keys)
                                data = json.dumps(cfg).encode("utf-8")
                            zout.writestr(item, data)
                    return keras.models.load_model(patched_path, compile=False)
            except Exception as retry_err:
                last_err = retry_err
                new_keys = _extract_unsupported_keys(str(retry_err)) - unsupported_keys
                if not new_keys:
                    raise
                unsupported_keys.update(new_keys)
        raise last_err


def preprocess_image(image: Image.Image, model_key: str) -> np.ndarray:
    """Apply the exact preprocessing pipeline used during training."""
    from tensorflow.keras.applications.vgg16 import preprocess_input as vgg16_preprocess

    spec = MODEL_REGISTRY[model_key]
    img_resized = image.convert(spec["color_mode"]).resize(
        spec["input_size"], Image.Resampling.BILINEAR
    )
    arr = np.asarray(img_resized, dtype=np.float32)

    if spec["color_mode"] == "L":
        arr = arr[..., np.newaxis]

    batch = np.expand_dims(arr, axis=0)

    if spec["preprocess"] == "vgg16":
        batch = vgg16_preprocess(batch)

    return batch


def predict_image(image: Image.Image, model_key: str) -> tuple[np.ndarray, np.ndarray]:
    """Return (probabilities_vector, preprocessed_batch) for a single MRI image."""
    model = load_keras_model(model_key)
    batch = preprocess_image(image, model_key)
    probs = model.predict(batch, verbose=0)[0].astype(np.float64)
    return probs, batch


@st.cache_resource(show_spinner=False)
def get_vgg_gradcam_parts(model_key: str):
    """Cache the VGG16 sub-model and tail layers to avoid graph buildup in cloud RAM."""
    from tensorflow import keras

    model = load_keras_model(model_key)
    vgg_layer = model.get_layer("vgg16")
    last_conv = vgg_layer.get_layer("block5_conv3")
    vgg_extractor = keras.Model(
        inputs=vgg_layer.input, outputs=[last_conv.output, vgg_layer.output]
    )
    tail_layers = [
        layer
        for layer in model.layers
        if layer.name not in (model.layers[0].name, "vgg16")
    ]
    return vgg_extractor, tail_layers


def compute_gradcam_overlay(
    image: Image.Image,
    model_key: str,
    batch: np.ndarray,
    class_idx: int,
    alpha: float = 0.42,
) -> Image.Image | None:
    """Compute a Grad-CAM heatmap overlay for VGG16-based models."""
    spec = MODEL_REGISTRY[model_key]
    if not spec["gradcam"]:
        return None

    import tensorflow as tf

    vgg_extractor, tail_layers = get_vgg_gradcam_parts(model_key)

    img_tensor = tf.convert_to_tensor(batch, dtype=tf.float32)
    with tf.GradientTape() as tape:
        conv_out, vgg_out = vgg_extractor(img_tensor, training=False)
        tape.watch(conv_out)
        x = vgg_out
        for layer in tail_layers[:-1]:
            x = layer(x, training=False)
        last_layer = tail_layers[-1]
        # Compute pre-softmax logits so 100%-confidence predictions do not suffer
        # from softmax gradient saturation (which would otherwise zero out Grad-CAM).
        if hasattr(last_layer, "kernel") and last_layer.kernel is not None:
            logits = tf.matmul(x, last_layer.kernel)
            if getattr(last_layer, "bias", None) is not None:
                logits = logits + last_layer.bias
            class_score = logits[:, class_idx]
        else:
            class_score = last_layer(x, training=False)[:, class_idx]

    grads = tape.gradient(class_score, conv_out)
    if grads is None:
        return None

    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    heatmap = tf.reduce_sum(conv_out[0] * pooled_grads, axis=-1)
    heatmap = tf.maximum(heatmap, 0.0)
    max_val = float(tf.reduce_max(heatmap))
    if max_val > 1e-8:
        heatmap = heatmap / max_val
    heatmap_np = heatmap.numpy()

    orig_rgb = image.convert("RGB")
    heatmap_img = Image.fromarray(np.uint8(255 * heatmap_np)).resize(
        orig_rgb.size, Image.Resampling.BICUBIC
    )
    heatmap_norm = np.asarray(heatmap_img, dtype=np.float32) / 255.0
    colored_rgba = mpl_cm.get_cmap("turbo")(heatmap_norm)
    colored_rgb = (colored_rgba[..., :3] * 255).astype(np.float32)

    orig_np = np.asarray(orig_rgb, dtype=np.float32)
    blended = np.clip((1.0 - alpha) * orig_np + alpha * colored_rgb, 0, 255).astype(
        np.uint8
    )
    return Image.fromarray(blended)


# ---------------------------------------------------------------------------
# Dataset helpers
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def list_dataset_images(split: str) -> dict[str, list[Path]]:
    split_dir = TRAIN_DIR if split == "Training" else TEST_DIR
    result: dict[str, list[Path]] = {cls: [] for cls in CLASS_NAMES}
    if not split_dir.is_dir():
        return result
    for cls in CLASS_NAMES:
        cls_dir = split_dir / cls
        if cls_dir.is_dir():
            result[cls] = sorted(
                [
                    p
                    for p in cls_dir.iterdir()
                    if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
                ]
            )
    return result


def build_probability_chart(probs: np.ndarray) -> go.Figure:
    labels = [CLASS_INFO[c]["label"] for c in CLASS_NAMES]
    colors = [CLASS_INFO[c]["color"] for c in CLASS_NAMES]
    pcts = [float(p * 100.0) for p in probs]

    df = pd.DataFrame({"Class": labels, "Confidence (%)": pcts, "Color": colors}).sort_values(
        "Confidence (%)", ascending=True
    )

    fig = go.Figure(
        go.Bar(
            x=df["Confidence (%)"],
            y=df["Class"],
            orientation="h",
            marker=dict(color=df["Color"], line=dict(width=0)),
            text=[f"{v:.2f}%" for v in df["Confidence (%)"]],
            textposition="outside",
            cliponaxis=False,
        )
    )
    fig.update_layout(
        height=245,
        margin=dict(l=10, r=55, t=12, b=10),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        xaxis=dict(
            range=[0, 108],
            title="Confidence (%)",
            gridcolor="rgba(148,163,184,0.16)",
            zeroline=False,
        ),
        yaxis=dict(title="", tickfont=dict(size=13)),
        font=dict(color="#e2e8f0"),
    )
    return fig


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("## 🧠 Model Settings")

    available_keys = list(MODEL_REGISTRY.keys())
    selected_model_key = st.selectbox(
        "Active Classification Model",
        options=available_keys,
        format_func=lambda k: MODEL_REGISTRY[k]["name"],
        index=0,
    )

    active_spec = MODEL_REGISTRY[selected_model_key]
    st.markdown(
        f"""
        <div class="info-pill">
            <div style="font-size:0.8rem;color:#94a3b8;margin-bottom:0.35rem;">ACTIVE MODEL DETAILS</div>
            <div style="font-size:0.88rem;line-height:1.55;">
                <b>Test Accuracy:</b> {active_spec['test_acc']:.2f}%<br/>
                <b>Val Accuracy:</b> {active_spec['val_acc']:.2f}%<br/>
                <b>Input:</b> {active_spec['input_size'][0]}×{active_spec['input_size'][1]} ({active_spec['color_mode']})<br/>
                <b>Parameters:</b> {active_spec['params']}<br/>
                <b>Source:</b> {active_spec['notebook']}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.divider()
    st.markdown("### Visual & Analysis Options")

    compare_all_models = st.toggle(
        "Compare all 3 models side-by-side",
        value=False,
        help="Run VGG16 Fine-Tuned, Best ANN, and VGG16 Frozen simultaneously on the MRI scan.",
    )

    show_gradcam = st.toggle(
        "Show Grad-CAM attention heatmap",
        value=True,
        disabled=not active_spec["gradcam"],
        help="Highlights which MRI regions influenced VGG16's decision (available for VGG16 models).",
    )

    gradcam_alpha = 0.42
    if active_spec["gradcam"] and show_gradcam:
        gradcam_alpha = st.slider(
            "Heatmap opacity",
            min_value=0.15,
            max_value=0.75,
            value=0.42,
            step=0.05,
        )

    st.divider()
    st.caption(
        "Built with TensorFlow/Keras, Plotly & Streamlit.\n"
        "Author: Alaa Abo Elfadl"
    )

# ---------------------------------------------------------------------------
# Hero header
# ---------------------------------------------------------------------------
st.markdown(
    """
    <div class="hero-card">
        <div class="hero-title">🧠 Brain MRI Tumor Classification</div>
        <p class="hero-subtitle">
            Interactive deep learning diagnostic explorer powered by <b>VGG16 Transfer Learning</b>
            and <b>Artificial Neural Networks (ANN)</b> trained on 7,200 brain MRI scans across 4 classes.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Main navigation tabs
# ---------------------------------------------------------------------------
tab_predict, tab_benchmarks, tab_dataset, tab_about = st.tabs(
    [
        "🔬 MRI Diagnosis",
        "📊 Model Benchmarks",
        "📂 Dataset Explorer",
        "ℹ️ About Project",
    ]
)

# ===========================================================================
# TAB 1 — MRI DIAGNOSIS
# ===========================================================================
with tab_predict:
    test_images_map = list_dataset_images("Testing")
    has_local_test_data = any(len(v) > 0 for v in test_images_map.values())

    input_options = ["Upload MRI Image"]
    if has_local_test_data:
        input_options.append("Sample from Test Dataset")

    # Handle jump from Dataset Explorer
    if "explorer_selected_path" in st.session_state:
        default_source_idx = 1 if has_local_test_data else 0
    else:
        default_source_idx = 0

    source_mode = st.radio(
        "Choose MRI Image Source",
        options=input_options,
        index=default_source_idx,
        horizontal=True,
    )

    input_image: Image.Image | None = None
    image_caption = ""
    ground_truth_class: str | None = None

    if source_mode == "Upload MRI Image":
        st.session_state.pop("explorer_selected_path", None)
        uploaded_file = st.file_uploader(
            "Upload a Brain MRI scan (JPG, JPEG, PNG)",
            type=["jpg", "jpeg", "png"],
            help="Any standard grayscale or RGB brain MRI image.",
        )
        if uploaded_file is not None:
            input_image = Image.open(uploaded_file)
            image_caption = f"Uploaded: {uploaded_file.name}"
    else:
        explorer_path_str = st.session_state.get("explorer_selected_path")
        col_cls, col_idx, col_rand = st.columns([2, 3, 1.4])

        default_cls = "glioma"
        if explorer_path_str:
            p_exp = Path(explorer_path_str)
            if p_exp.parent.name in CLASS_NAMES:
                default_cls = p_exp.parent.name

        with col_cls:
            sample_class = st.selectbox(
                "True Class (Test Set)",
                options=CLASS_NAMES,
                index=CLASS_NAMES.index(default_cls),
                format_func=lambda c: f"{CLASS_INFO[c]['label']} ({len(test_images_map[c])})",
            )

        cls_files = test_images_map.get(sample_class, [])
        if cls_files:
            state_idx_key = f"sample_idx_{sample_class}"
            if state_idx_key not in st.session_state:
                st.session_state[state_idx_key] = 0

            if explorer_path_str:
                p_exp = Path(explorer_path_str)
                if p_exp in cls_files:
                    st.session_state[state_idx_key] = cls_files.index(p_exp)
                st.session_state.pop("explorer_selected_path", None)

            with col_rand:
                st.write("")
                st.write("")
                if st.button("🎲 Random", use_container_width=True):
                    st.session_state[state_idx_key] = random.randint(0, len(cls_files) - 1)

            with col_idx:
                selected_idx = st.slider(
                    "Select Test MRI Index",
                    min_value=0,
                    max_value=len(cls_files) - 1,
                    value=int(st.session_state[state_idx_key]),
                )
                st.session_state[state_idx_key] = selected_idx

            sample_path = cls_files[selected_idx]
            input_image = Image.open(sample_path)
            image_caption = f"{sample_path.name} — True label: {CLASS_INFO[sample_class]['label']}"
            ground_truth_class = sample_class

    if input_image is None:
        st.info(
            "👆 Upload a brain MRI image above or switch to **Sample from Test Dataset** "
            "to run live predictions and Grad-CAM attention visualization."
        )
    else:
        try:
            with st.spinner(f"Running inference with {active_spec['short_name']}..."):
                probs, batch = predict_image(input_image, selected_model_key)

            pred_idx = int(np.argmax(probs))
            pred_class = CLASS_NAMES[pred_idx]
            pred_conf = float(probs[pred_idx] * 100.0)
            info = CLASS_INFO[pred_class]

            gradcam_img = None
            if active_spec["gradcam"] and show_gradcam:
                with st.spinner("Generating Grad-CAM attention heatmap..."):
                    gradcam_img = compute_gradcam_overlay(
                        input_image,
                        selected_model_key,
                        batch,
                        pred_idx,
                        alpha=gradcam_alpha,
                    )

            col_visual, col_result = st.columns([1.15, 1.0], gap="large")

            with col_visual:
                if gradcam_img is not None:
                    img_c1, img_c2 = st.columns(2)
                    with img_c1:
                        st.image(
                            input_image,
                            caption="Original MRI Scan",
                            use_container_width=True,
                        )
                    with img_c2:
                        st.image(
                            gradcam_img,
                            caption="Grad-CAM Focus (VGG16 Block 5)",
                            use_container_width=True,
                        )
                    st.markdown(
                        """
                        <div style="display:flex;align-items:center;gap:10px;margin:0.2rem 0 0.75rem 0;
                                    font-size:0.8rem;color:#cbd5e1;">
                            <span>Low focus</span>
                            <div style="flex:1;height:10px;border-radius:999px;
                                        background:linear-gradient(90deg,#30123b,#4662d7,#36aaf9,#1ae4b6,#72fe5e,#c8ef34,#faba39,#f66b19,#cb2a04,#7a0403);">
                            </div>
                            <span>High focus (model attention)</span>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                else:
                    st.image(
                        input_image,
                        caption=image_caption,
                        use_container_width=True,
                    )

                if ground_truth_class is not None:
                    if ground_truth_class == pred_class:
                        st.success(
                            f"✅ Prediction matches ground truth (**{CLASS_INFO[ground_truth_class]['label']}**)."
                        )
                    else:
                        st.error(
                            f"❌ Ground truth is **{CLASS_INFO[ground_truth_class]['label']}**, "
                            f"but {active_spec['short_name']} predicted **{info['label']}**."
                        )

            with col_result:
                st.markdown(
                    f"""
                    <div class="diagnosis-card" style="background:{info['bg']}; border: 1px solid {info['color']}55;">
                        <span class="diagnosis-badge" style="background:{info['color']}33; color:{info['color']};">
                            {info['badge']}
                        </span>
                        <div class="diagnosis-label">{info['label']}</div>
                        <div class="diagnosis-conf" style="color:{info['color']};">
                            Confidence: {pred_conf:.2f}% &nbsp;·&nbsp; Model: {active_spec['short_name']}
                        </div>
                        <p class="diagnosis-desc">{info['summary']}</p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                st.markdown("#### Class Probability Distribution")
                st.plotly_chart(
                    build_probability_chart(probs),
                    use_container_width=True,
                    config={"displayModeBar": False},
                )

            # Optional side-by-side comparison of all 3 saved models
            if compare_all_models:
                st.divider()
                st.markdown("### ⚖️ Side-by-Side Comparison Across All 3 Saved Models")

                rows = []
                chart_rows = []
                all_probs_list = []

                with st.spinner("Running all 3 saved models on this MRI scan..."):
                    for key, spec in MODEL_REGISTRY.items():
                        p_vec, _ = predict_image(input_image, key)
                        all_probs_list.append(p_vec)
                        top_i = int(np.argmax(p_vec))
                        top_c = CLASS_NAMES[top_i]
                        rows.append(
                            {
                                "Model": spec["short_name"],
                                "Predicted Class": CLASS_INFO[top_c]["label"],
                                "Confidence (%)": round(float(p_vec[top_i] * 100.0), 2),
                                "Glioma (%)": round(float(p_vec[0] * 100.0), 2),
                                "Meningioma (%)": round(float(p_vec[1] * 100.0), 2),
                                "No Tumor (%)": round(float(p_vec[2] * 100.0), 2),
                                "Pituitary (%)": round(float(p_vec[3] * 100.0), 2),
                            }
                        )
                        for ci, cname in enumerate(CLASS_NAMES):
                            chart_rows.append(
                                {
                                    "Model": spec["short_name"],
                                    "Class": CLASS_INFO[cname]["label"],
                                    "Confidence (%)": float(p_vec[ci] * 100.0),
                                }
                            )

                avg_probs = np.mean(all_probs_list, axis=0)
                ens_idx = int(np.argmax(avg_probs))
                ens_class = CLASS_NAMES[ens_idx]
                ens_conf = float(avg_probs[ens_idx] * 100.0)

                st.info(
                    f"🤝 **3-Model Average Ensemble Consensus:** "
                    f"**{CLASS_INFO[ens_class]['label']}** ({ens_conf:.2f}% average confidence)"
                )

                comp_table_df = pd.DataFrame(rows)
                st.dataframe(comp_table_df, use_container_width=True, hide_index=True)

                fig_comp = px.bar(
                    pd.DataFrame(chart_rows),
                    x="Class",
                    y="Confidence (%)",
                    color="Model",
                    barmode="group",
                    text_auto=".1f",
                    color_discrete_sequence=["#38bdf8", "#a855f7", "#10b981"],
                )
                fig_comp.update_layout(
                    height=330,
                    margin=dict(l=10, r=10, t=20, b=10),
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)",
                    yaxis=dict(range=[0, 108], gridcolor="rgba(148,163,184,0.16)"),
                    font=dict(color="#e2e8f0"),
                    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
                )
                st.plotly_chart(fig_comp, use_container_width=True)

        except Exception as err:
            st.error(f"Could not run inference: {err}")

    st.markdown(
        """
        <div class="disclaimer-box">
            <b>⚠️ Medical Disclaimer:</b> This application is intended solely for educational and research purposes.
            It is not a certified medical device and must not be used as a substitute for professional clinical diagnosis.
        </div>
        """,
        unsafe_allow_html=True,
    )

# ===========================================================================
# TAB 2 — MODEL BENCHMARKS
# ===========================================================================
with tab_benchmarks:
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Best Overall (VGG16 FT)", "86.19%", "+1.32% vs ANN")
    k2.metric("Best ANN (Exp 5)", "84.87%", "64×64 Grayscale")
    k3.metric("Total Dataset Scans", "7,200", "5,600 Train / 1,600 Test")
    k4.metric("Tumor Classes", "4", "Balanced (1,800 each)")

    st.divider()

    st.markdown("### 🏆 All 10 Experiments — Train vs Validation vs Test Accuracy")
    family_filter = st.multiselect(
        "Filter by Architecture Family",
        options=["VGG16 Transfer Learning", "Custom CNN", "ANN"],
        default=["VGG16 Transfer Learning", "Custom CNN", "ANN"],
    )

    filtered_df = EXPERIMENTS_DATA[EXPERIMENTS_DATA["Family"].isin(family_filter)].sort_values(
        "Test Acc (%)", ascending=False
    )

    if not filtered_df.empty:
        melted = filtered_df.melt(
            id_vars=["Experiment", "Family"],
            value_vars=["Train Acc (%)", "Val Acc (%)", "Test Acc (%)"],
            var_name="Split",
            value_name="Accuracy (%)",
        )
        fig_exp = px.bar(
            melted,
            x="Experiment",
            y="Accuracy (%)",
            color="Split",
            barmode="group",
            text_auto=".1f",
            color_discrete_map={
                "Train Acc (%)": "#64748b",
                "Val Acc (%)": "#38bdf8",
                "Test Acc (%)": "#10b981",
            },
        )
        fig_exp.update_layout(
            height=430,
            margin=dict(l=10, r=10, t=20, b=10),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            xaxis=dict(tickangle=-22, title=""),
            yaxis=dict(range=[0, 108], gridcolor="rgba(148,163,184,0.16)"),
            font=dict(color="#e2e8f0"),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        )
        st.plotly_chart(fig_exp, use_container_width=True)

        st.dataframe(
            filtered_df.reset_index(drop=True),
            use_container_width=True,
            hide_index=True,
        )

    st.divider()
    st.markdown("### 🎯 Per-Class Test Performance (1,600 Test Scans — 400 per Class)")

    metric_choice = st.radio(
        "Select Classification Metric",
        options=["F1-Score", "Precision", "Recall"],
        horizontal=True,
    )

    fig_cls = px.bar(
        PER_CLASS_METRICS,
        x="Class",
        y=metric_choice,
        color="Model",
        barmode="group",
        text_auto=".2f",
        color_discrete_map={"VGG16 Fine-Tuned": "#38bdf8", "Best ANN": "#a855f7"},
    )
    fig_cls.update_layout(
        height=350,
        margin=dict(l=10, r=10, t=20, b=10),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        yaxis=dict(range=[0, 108], title=f"{metric_choice} (%)", gridcolor="rgba(148,163,184,0.16)"),
        font=dict(color="#e2e8f0"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    st.plotly_chart(fig_cls, use_container_width=True)

    st.dataframe(PER_CLASS_METRICS, use_container_width=True, hide_index=True)

# ===========================================================================
# TAB 3 — DATASET EXPLORER
# ===========================================================================
with tab_dataset:
    train_map = list_dataset_images("Training")
    test_map = list_dataset_images("Testing")
    total_local = sum(len(v) for v in train_map.values()) + sum(len(v) for v in test_map.values())

    if total_local == 0:
        st.warning(
            "Local dataset folder `data/brain-tumor-mri-dataset/` was not found. "
            "Showing reference dataset summary (5,600 training + 1,600 testing scans)."
        )
        dist_df = pd.DataFrame(
            [
                {"Class": CLASS_INFO[c]["label"], "Training": 1400, "Testing": 400}
                for c in CLASS_NAMES
            ]
        )
    else:
        dist_df = pd.DataFrame(
            [
                {
                    "Class": CLASS_INFO[c]["label"],
                    "Training": len(train_map[c]),
                    "Testing": len(test_map[c]),
                }
                for c in CLASS_NAMES
            ]
        )

    dist_melted = dist_df.melt(
        id_vars="Class", value_vars=["Training", "Testing"], var_name="Split", value_name="Images"
    )
    fig_dist = px.bar(
        dist_melted,
        x="Class",
        y="Images",
        color="Split",
        barmode="group",
        text_auto=True,
        color_discrete_map={"Training": "#38bdf8", "Testing": "#818cf8"},
    )
    fig_dist.update_layout(
        height=310,
        margin=dict(l=10, r=10, t=20, b=10),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        yaxis=dict(gridcolor="rgba(148,163,184,0.16)"),
        font=dict(color="#e2e8f0"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    st.plotly_chart(fig_dist, use_container_width=True)

    if total_local > 0:
        st.divider()
        st.markdown("### 🖼️ Sample MRI Gallery")
        g_col1, g_col2, g_col3, g_col4 = st.columns([1.4, 1.8, 1.2, 1.2])
        with g_col1:
            gallery_split = st.selectbox("Split", ["Testing", "Training"])
        with g_col2:
            gallery_class = st.selectbox(
                "Class",
                options=CLASS_NAMES,
                format_func=lambda c: CLASS_INFO[c]["label"],
            )
        with g_col3:
            gallery_count = st.selectbox("Images to show", [4, 8], index=0)
        with g_col4:
            st.write("")
            st.write("")
            if st.button("🔀 Shuffle Gallery", use_container_width=True):
                st.session_state["gallery_seed"] = random.randint(1, 1_000_000)

        seed_val = st.session_state.get("gallery_seed", 42)
        active_map = train_map if gallery_split == "Training" else test_map
        files = active_map.get(gallery_class, [])

        if files:
            rng = random.Random(seed_val)
            chosen = rng.sample(files, k=min(gallery_count, len(files)))
            cols = st.columns(4)
            for idx, img_path in enumerate(chosen):
                with cols[idx % 4]:
                    st.image(
                        Image.open(img_path),
                        caption=img_path.name,
                        use_container_width=True,
                    )
                    if gallery_split == "Testing":
                        if st.button(
                            "🔬 Diagnose",
                            key=f"diag_{img_path.name}_{idx}",
                            use_container_width=True,
                        ):
                            st.session_state["explorer_selected_path"] = str(img_path)
                            st.toast(
                                f"Loaded {img_path.name} — switch to the 🔬 MRI Diagnosis tab!",
                                icon="🧠",
                            )

# ===========================================================================
# TAB 4 — ABOUT PROJECT
# ===========================================================================
with tab_about:
    st.markdown("### 📌 Project Overview")
    st.write(
        "This project investigates deep learning approaches for multi-class brain tumor "
        "classification from MRI scans using the Kaggle **Brain Tumor MRI Dataset** "
        "(7,200 images across 4 balanced classes: Glioma, Meningioma, Pituitary, and No Tumor)."
    )

    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown(
            """
            #### 🧪 Architectures Evaluated
            1. **Artificial Neural Networks (ANN)** (`01_BrainTumor_ANN.ipynb`)
               - Input: `64×64` Grayscale, normalized via built-in `Rescaling(1/255)`
               - 5 progressive experiments from Shallow ANN (`79.62%`) to Deep Regularized ANN with RMSprop & Class Weights (`84.87%`)
            2. **Custom Convolutional Neural Networks** (`02_BrainTumor_CNN_VGG16.ipynb`)
               - Input: `128×128` RGB, `Rescaling(1/255)`
               - Baseline CNN (`83.88%`), Deeper CNN + BN + GAP (`79.25%`), and Medical Data Augmentation (`72.00%`)
            3. **VGG16 Transfer Learning** (`02_BrainTumor_CNN_VGG16.ipynb`)
               - Input: `128×128` RGB + `vgg16.preprocess_input`
               - Frozen Feature Extractor (`83.44%`) → Unfrozen Block 5 Fine-Tuning (**`86.19%`**, `100%` recall on No Tumor, `98.5%` recall on Pituitary)
            """
        )

    with col_b:
        st.markdown(
            """
            #### 🛠️ Tech Stack & Reproducibility
            - **Deep Learning:** TensorFlow / Keras 3
            - **Web Interface:** Streamlit + Plotly Interactive Charts
            - **Explainability:** Grad-CAM on `VGG16 / block5_conv3`
            - **Large Model Hosting:** Git LFS (`.keras` weights included in repo)
            - **Dataset Source:** [Brain Tumor MRI Dataset – Kaggle](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset)
            - **Repository:** [AlaaAboElfadl/Brain-MRI-Tumor-Classification](https://github.com/AlaaAboElfadl/Brain-MRI-Tumor-Classification)
            """
        )
