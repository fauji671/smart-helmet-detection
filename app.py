"""
Smart Helmet Detection System — Streamlit App
Deploy on Streamlit Cloud with Google Drive model download
"""

import streamlit as st
import numpy as np
import cv2
import os
import time
import tempfile
import gdown
from PIL import Image

# ─────────────────────────────────────────
#  PAGE CONFIG
# ─────────────────────────────────────────
st.set_page_config(
    page_title="Smart Helmet Detection",
    page_icon="🪖",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────
#  CUSTOM CSS
# ─────────────────────────────────────────
st.markdown("""
<style>
    .main-title {
        font-size: 2.5rem; font-weight: 800;
        background: linear-gradient(90deg, #1a73e8, #34a853);
        -webkit-background-clip: text; -webkit-text-fill-color: transparent;
        text-align: center; margin-bottom: 0.2rem;
    }
    .sub-title {
        text-align: center; color: #666; font-size: 1rem; margin-bottom: 2rem;
    }
    .metric-card {
        background: #f8f9fa; border-radius: 12px;
        padding: 1rem; text-align: center;
        border-left: 4px solid #1a73e8;
    }
    .metric-value { font-size: 2rem; font-weight: 700; color: #1a73e8; }
    .metric-label { font-size: 0.85rem; color: #555; }
    .helmet-badge {
        display: inline-block; padding: 0.3rem 0.8rem;
        border-radius: 20px; font-weight: 600; font-size: 0.9rem;
    }
    .badge-green { background: #e6f4ea; color: #137333; }
    .badge-red   { background: #fce8e6; color: #c5221f; }
    .stAlert { border-radius: 10px; }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────
#  GOOGLE DRIVE MODEL DOWNLOAD
#  ⚠️  APNE DRIVE FILE IDs YAHAN REPLACE KARO
# ─────────────────────────────────────────
MODELS_DIR = "./models"

# Yeh IDs aapko Google Drive se milenge (neeche instructions hain)
GDRIVE_IDS = {
    "yolo.pt":               "YOUR_YOLO_PT_FILE_ID",
    "resnet.keras":          "YOUR_RESNET_KERAS_FILE_ID",
    "mobilenet.keras":       "YOUR_MOBILENET_KERAS_FILE_ID",
    "resnet_threshold.npy":  "YOUR_RESNET_THRESH_FILE_ID",
    "mobile_threshold.npy":  "YOUR_MOBILE_THRESH_FILE_ID",
}

def download_models():
    """Google Drive se models download karo agar local nahi hain."""
    os.makedirs(MODELS_DIR, exist_ok=True)
    all_valid = True

    for filename, file_id in GDRIVE_IDS.items():
        dest = os.path.join(MODELS_DIR, filename)
        if os.path.exists(dest):
            continue  # already downloaded
        if file_id.startswith("YOUR_"):
            all_valid = False
            continue
        try:
            url = f"https://drive.google.com/uc?id={file_id}"
            gdown.download(url, dest, quiet=False)
        except Exception as e:
            st.warning(f"Download failed for {filename}: {e}")
            all_valid = False

    return all_valid

# ─────────────────────────────────────────
#  LOAD MODELS (cached)
# ─────────────────────────────────────────
@st.cache_resource(show_spinner="🔄 Models load ho rahi hain...")
def load_models():
    """Models download + load karo."""
    download_models()
    models = {}

    try:
        from ultralytics import YOLO
        yolo_path = os.path.join(MODELS_DIR, "yolo.pt")
        if os.path.exists(yolo_path):
            models["yolo"] = YOLO(yolo_path)
    except Exception as e:
        st.warning(f"YOLOv8 load failed: {e}")

    try:
        import tensorflow as tf
        resnet_path = os.path.join(MODELS_DIR, "resnet.keras")
        mobile_path = os.path.join(MODELS_DIR, "mobilenet.keras")
        if os.path.exists(resnet_path):
            models["resnet"]    = tf.keras.models.load_model(resnet_path)
        if os.path.exists(mobile_path):
            models["mobilenet"] = tf.keras.models.load_model(mobile_path)

        rt = os.path.join(MODELS_DIR, "resnet_threshold.npy")
        mt = os.path.join(MODELS_DIR, "mobile_threshold.npy")
        models["resnet_thresh"] = float(np.load(rt)) if os.path.exists(rt) else 0.5
        models["mobile_thresh"] = float(np.load(mt)) if os.path.exists(mt) else 0.5
    except Exception as e:
        st.warning(f"Classifier load failed: {e}")

    return models

# ─────────────────────────────────────────
#  INFERENCE HELPERS
# ─────────────────────────────────────────
def preprocess_crop(crop_bgr):
    crop = cv2.resize(crop_bgr, (224, 224))
    crop = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB).astype("float32") / 255.0
    return np.expand_dims(crop, axis=0)

def run_detection(image_bgr, models, classifier_name="resnet",
                  conf_thresh=0.40, head_ratio=0.50):
    if "yolo" not in models:
        return image_bgr, {"total": 0, "helmet": 0, "no_helmet": 0,
                           "inference_ms": 0, "detections": []}

    yolo      = models["yolo"]
    clf       = models.get(classifier_name)
    threshold = models.get(f"{classifier_name}_thresh", 0.5)

    annotated = image_bgr.copy()
    stats     = {"total": 0, "helmet": 0, "no_helmet": 0, "detections": []}

    t0      = time.time()
    results = yolo(image_bgr, conf=conf_thresh, verbose=False)
    stats["inference_ms"] = round((time.time() - t0) * 1000, 1)

    for r in results:
        for box in r.boxes:
            cls_name = yolo.names[int(box.cls[0])].lower()
            if cls_name not in ["person", "rider", "with helmet", "without helmet"]:
                continue

            stats["total"] += 1
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            x1 = max(0, x1); y1 = max(0, y1)
            x2 = min(annotated.shape[1], x2)
            y2 = min(annotated.shape[0], y2)

            head_y2 = min(y1 + int((y2 - y1) * head_ratio), annotated.shape[0])
            crop = annotated[y1:head_y2, x1:x2]

            if crop.size == 0 or (x2 - x1) < 15 or (head_y2 - y1) < 15:
                continue

            if clf is not None:
                prob  = float(clf.predict(preprocess_crop(crop), verbose=0)[0][0])
                label = "No Helmet" if prob >= threshold else "Helmet"
                conf  = prob if label == "No Helmet" else (1 - prob)
            else:
                label, conf = "Unknown", 0.0

            color = (0, 200, 0) if label == "Helmet" else (0, 0, 220)
            if label == "Helmet":   stats["helmet"]    += 1
            else:                   stats["no_helmet"] += 1

            stats["detections"].append({"label": label, "confidence": round(conf, 3)})

            cv2.rectangle(annotated, (x1, y1), (x2, head_y2), color, 2)
            txt = f"{label} {conf:.2f}"
            (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
            cv2.rectangle(annotated, (x1, y1-th-8), (x1+tw+4, y1), color, -1)
            cv2.putText(annotated, txt, (x1+2, y1-4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)

    return annotated, stats

# ─────────────────────────────────────────
#  SIDEBAR
# ─────────────────────────────────────────
with st.sidebar:
    st.image("https://img.icons8.com/emoji/96/helmet.png", width=80)
    st.title("⚙️ Settings")

    st.subheader("🤖 Classifier Model")
    classifier_choice = st.selectbox(
        "Select classifier",
        ["ResNet50", "MobileNetV2"],
        help="Both use YOLOv8 for detection; this controls helmet classification."
    )
    clf_key = "resnet" if classifier_choice == "ResNet50" else "mobilenet"

    st.subheader("🎚️ Detection Settings")
    conf_thresh = st.slider("YOLO Confidence Threshold", 0.10, 0.90, 0.40, 0.05)
    head_ratio  = st.slider("Head Region Ratio", 0.20, 0.80, 0.50, 0.05,
                            help="Top X% of detected person box used as head crop.")

    st.divider()
    st.subheader("📊 Model Info")
    st.markdown("""
| Model | Type | Params |
|---|---|---|
| YOLOv8n | Detection | 3.2M |
| ResNet50 | Classifier | 25.6M |
| MobileNetV2 | Classifier | 3.4M |
""")
    st.divider()
    st.caption("Deep Learning Lab Project\nSmart Helmet Detection System")

# ─────────────────────────────────────────
#  MAIN PAGE
# ─────────────────────────────────────────
st.markdown('<h1 class="main-title">🪖 Smart Helmet Detection System</h1>', unsafe_allow_html=True)
st.markdown('<p class="sub-title">YOLOv8 + ResNet50 / MobileNetV2 — Deep Learning Pipeline</p>', unsafe_allow_html=True)

models = load_models()

models_loaded = len(models) > 1
if not models_loaded:
    st.warning("""
    ⚠️ **Models not found.** Karo yeh steps:
    1. Colab notebook run karo models train karne ke liye
    2. `3_models/` folder Google Drive pe upload karo
    3. `app.py` mein `GDRIVE_IDS` mein apne File IDs dalo
    4. App redeploy karo

    *App abhi Demo Mode mein chal raha hai.*
    """)

tab1, tab2, tab3 = st.tabs(["🖼️ Image Detection", "📊 Model Comparison", "ℹ️ About"])

# ───────────── TAB 1: IMAGE DETECTION ─────────────
with tab1:
    st.subheader("Upload an Image for Helmet Detection")
    col_upload, col_result = st.columns([1, 1], gap="large")

    with col_upload:
        uploaded = st.file_uploader(
            "Choose an image",
            type=["jpg", "jpeg", "png", "webp"],
            help="Upload a photo of riders/motorcyclists"
        )
        use_sample = st.button("🎲 Use Sample Image", use_container_width=True)

        if uploaded or use_sample:
            if use_sample:
                sample = np.zeros((480, 640, 3), dtype=np.uint8)
                sample[:] = (200, 210, 220)
                cv2.putText(sample, "Sample Image", (180, 220),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.5, (80, 80, 80), 3)
                cv2.putText(sample, "(Upload your own image)", (130, 270),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (120, 120, 120), 2)
                img_bgr = sample
                img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
            else:
                file_bytes = np.asarray(bytearray(uploaded.read()), dtype=np.uint8)
                img_bgr    = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
                img_rgb    = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

            st.image(img_rgb, caption="Input Image", use_column_width=True)
            detect_btn = st.button("🔍 Detect Helmets", type="primary", use_container_width=True)

            if detect_btn:
                with st.spinner(f"Running YOLOv8 + {classifier_choice}..."):
                    t_start = time.time()
                    result_bgr, stats = run_detection(
                        img_bgr, models, clf_key, conf_thresh, head_ratio)
                    elapsed = round((time.time() - t_start) * 1000, 1)

                result_rgb = cv2.cvtColor(result_bgr, cv2.COLOR_BGR2RGB)

                with col_result:
                    st.subheader("Detection Result")
                    st.image(result_rgb, caption=f"Result — {classifier_choice}", use_column_width=True)
                    with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as tmp:
                        cv2.imwrite(tmp.name, result_bgr)
                        with open(tmp.name, "rb") as f:
                            st.download_button("⬇️ Download Result", f,
                                               file_name="helmet_detection_result.jpg",
                                               mime="image/jpeg",
                                               use_container_width=True)

                st.divider()
                m1, m2, m3, m4 = st.columns(4)
                with m1:
                    st.markdown(f"""
                    <div class="metric-card">
                        <div class="metric-value">{stats['total']}</div>
                        <div class="metric-label">Riders Detected</div>
                    </div>""", unsafe_allow_html=True)
                with m2:
                    st.markdown(f"""
                    <div class="metric-card" style="border-color:#34a853">
                        <div class="metric-value" style="color:#34a853">{stats['helmet']}</div>
                        <div class="metric-label">✅ With Helmet</div>
                    </div>""", unsafe_allow_html=True)
                with m3:
                    st.markdown(f"""
                    <div class="metric-card" style="border-color:#ea4335">
                        <div class="metric-value" style="color:#ea4335">{stats['no_helmet']}</div>
                        <div class="metric-label">❌ No Helmet</div>
                    </div>""", unsafe_allow_html=True)
                with m4:
                    st.markdown(f"""
                    <div class="metric-card" style="border-color:#fbbc04">
                        <div class="metric-value" style="color:#fbbc04">{elapsed}ms</div>
                        <div class="metric-label">⏱️ Total Time</div>
                    </div>""", unsafe_allow_html=True)

                if stats["total"] > 0:
                    st.divider()
                    compliance = stats["helmet"] / stats["total"] * 100
                    st.subheader("🛡️ Helmet Compliance")
                    st.progress(compliance / 100)
                    if compliance == 100:
                        st.success("✅ 100% compliance — All riders wearing helmets!")
                    elif compliance >= 50:
                        st.warning(f"⚠️ {compliance:.0f}% compliance — Some riders without helmets.")
                    else:
                        st.error(f"🚨 {compliance:.0f}% compliance — Most riders NOT wearing helmets!")

                    if stats["detections"]:
                        st.divider()
                        st.subheader("📋 Per-Detection Details")
                        for i, det in enumerate(stats["detections"]):
                            badge = "badge-green" if det["label"] == "Helmet" else "badge-red"
                            icon  = "✅" if det["label"] == "Helmet" else "❌"
                            st.markdown(
                                f"**Rider {i+1}:** "
                                f'<span class="helmet-badge {badge}">{icon} {det["label"]}</span>'
                                f" — Confidence: **{det['confidence']:.1%}**",
                                unsafe_allow_html=True
                            )

# ───────────── TAB 2: MODEL COMPARISON ─────────────
with tab2:
    st.subheader("📊 Model Performance Comparison")
    st.info("Yeh results Colab training ke baad real values se replace karo.")

    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown("### 🔵 ResNet50")
        st.markdown("""
| Metric | Value |
|---|---|
| Accuracy | *After training* |
| F1 Score (Macro) | *After training* |
| ROC-AUC | *After training* |
| Params | 25.6M |
| Training Time | ~30-40 min |
| Speed | Moderate |
""")
    with col_b:
        st.markdown("### 🟢 MobileNetV2")
        st.markdown("""
| Metric | Value |
|---|---|
| Accuracy | *After training* |
| F1 Score (Macro) | *After training* |
| ROC-AUC | *After training* |
| Params | 3.4M |
| Training Time | ~20-25 min |
| Speed | Fast |
""")

    st.divider()
    st.markdown("### 🏗️ Full Pipeline")
    st.markdown("""
| Model | Role | Dataset | Task |
|---|---|---|---|
| **YOLOv8n** | Detector | Roboflow Bike Helmets | Locate riders in image |
| **ResNet50** | Classifier | andrewmvd/helmet-detection | Helmet / No Helmet |
| **MobileNetV2** | Classifier | andrewmvd/helmet-detection | Helmet / No Helmet |
""")
    st.divider()
    st.markdown("### 🔍 Architecture Overview")
    st.code("""
Input Image
     │
     ▼
┌─────────────┐
│   YOLOv8n   │  ← Detects rider bounding boxes
└──────┬──────┘
       │ Crop head region (top 50%)
       ▼
┌──────────────────────────────┐
│  ResNet50 / MobileNetV2      │  ← Classifies: Helmet or No Helmet
│  (Transfer Learning)         │
└──────┬───────────────────────┘
       │
       ▼
  Final Output:
  - Annotated image
  - Helmet count
  - Compliance %
    """, language="text")

# ───────────── TAB 3: ABOUT ─────────────
with tab3:
    st.subheader("ℹ️ About This Project")
    st.markdown("""
## 🪖 Smart Helmet Detection System

**Deep Learning Lab Project**

### 📌 Objective
Automatically detect motorcycle riders in images and classify whether they are wearing helmets using a two-stage deep learning pipeline.

### 🧠 Models Used

**1. YOLOv8n (Object Detection)**
- Task: Detect all riders/persons in the image
- Architecture: CSPDarknet + PANet + Detection Head
- Dataset: Roboflow Bike Helmet Detection dataset
- Output: Bounding boxes around each rider

**2. ResNet50 (Transfer Learning)**
- Task: Binary classification — Helmet vs No Helmet
- Architecture: ResNet50 backbone + custom head with L2 regularization
- Training: Two-phase (frozen → fine-tuning top 50 layers)
- Dataset: andrewmvd/helmet-detection (Kaggle, Pascal VOC format)

**3. MobileNetV2 (Transfer Learning)**
- Task: Binary classification — Helmet vs No Helmet
- Architecture: MobileNetV2 backbone + custom head
- Training: Two-phase (frozen → fine-tuning top 30 layers)
- Advantage: Lightweight, faster inference, fewer parameters

### 🔄 Pipeline
```
Image → YOLOv8 Detection → Head Crop → Classifier → Result
```

### 📊 Evaluation Metrics
- Accuracy, Precision, Recall, F1 Score, ROC-AUC
- Optimal threshold search (0.2–0.8 range)
- Class-weighted training to handle imbalance
- Confusion matrix visualization

### 🛠️ Tech Stack
- TensorFlow / Keras
- Ultralytics YOLOv8
- OpenCV
- Streamlit
- Scikit-learn
- Google Colab (Training)
""")
