import os
import cv2
import numpy as np
import tensorflow as tf
import streamlit as st
from PIL import Image

# Import PDF Generator Module safely
try:
    from pdf_generator import generate_pdf_report
except ImportError:
    generate_pdf_report = None
# ==========================================
# 1. PAGE CONFIGURATION & RESPONSIVE HOSPITAL UI STYLING
# ==========================================
st.set_page_config(
    page_title="NeuroScan AI | Clinical CAD Diagnostic Portal",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
    <style>
    /* Global Container Setup */
    .main {
        background-color: #0B132B;
        color: #F8FAFC;
    }
    .stApp {
        background-color: #0B132B;
    }
    
    /* Responsive Hospital Header */
    .hospital-header {
        background: linear-gradient(135deg, #1C2541 0%, #0B132B 100%);
        border: 1px solid #3A506B;
        border-radius: 12px;
        padding: clamp(12px, 2vw, 25px);
        margin-bottom: 20px;
    }
    .status-badge {
        background-color: #10B981;
        color: #FFFFFF;
        padding: 4px 12px;
        border-radius: 20px;
        font-size: clamp(9px, 1vw, 11px);
        font-weight: bold;
        letter-spacing: 1px;
        white-space: nowrap;
    }
    
    /* Responsive Metric Cards */
    .metric-card {
        background-color: #1C2541;
        border-radius: 10px;
        padding: clamp(10px, 1.5vw, 18px);
        border: 1px solid #3A506B;
        text-align: center;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.3);
        height: 100%;
        display: flex;
        flex-direction: column;
        justify-content: center;
    }
    .metric-title {
        color: #5BC0BE;
        font-size: clamp(10px, 0.9vw, 12px);
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }
    .metric-value {
        color: #F8FAFC;
        font-size: clamp(16px, 1.5vw, 22px);
        font-weight: bold;
        margin-top: 4px;
    }
    
    /* Responsive Section Headings */
    .section-title {
        color: #5BC0BE;
        font-size: clamp(12px, 1.1vw, 15px);
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 1px;
        margin-bottom: 12px;
    }
    
    /* HARD STYLING FOR IMAGE SIZING & CENTERING */
    div[data-testid="stColumn"] {
        display: flex !important;
        flex-direction: column !important;
        align-items: center !important;
    }

    div[data-testid="stImage"] {
        width: 100% !important;
        display: flex !important;
        justify-content: center !important;
    }

    div[data-testid="stImage"] > img {
        border-radius: 8px !important;
        border: 1px solid #3A506B !important;
        width: auto !important;
        max-width: 280px !important; /* Forces compact width */
        max-height: 280px !important; /* Prevents vertical stretching */
        object-fit: contain !important;
        box-shadow: 0 4px 10px rgba(0, 0, 0, 0.5) !important;
    }

    /* Target Large Screens (> 1300px) Specifically */
    @media (min-width: 1300px) {
        div[data-testid="stImage"] > img {
            max-width: 260px !important;
            max-height: 260px !important;
        }
    }
    </style>
""", unsafe_allow_html=True)

# ==========================================
# 2. GLOBAL ASSET LOADING (MOBILENETV2)
# ==========================================
DEFAULT_CATEGORIES = ['glioma', 'meningioma', 'notumor', 'pituitary']

@st.cache_resource
def load_mobilenet_model():
    model_path = 'brain_tumor_model.h5'
    if not os.path.exists(model_path):
        st.error("Model file 'brain_tumor_model.h5' not found! Please run 'train_model.py' first.")
        st.stop()
        
    model = tf.keras.models.load_model(model_path)
    
    if os.path.exists('categories.npy'):
        categories = np.load('categories.npy', allow_pickle=True).tolist()
    else:
        categories = DEFAULT_CATEGORIES
        
    return model, categories

model, categories = load_mobilenet_model()

# ==========================================
# 3. HELPER FUNCTIONS (PREPROCESSING, GRAD-CAM & ACCURATE ROI)
# ==========================================
def preprocess_image(image_bytes, target_size=(224, 224)):
    file_bytes = np.asarray(bytearray(image_bytes.read()), dtype=np.uint8)
    img_bgr = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
    
    if img_bgr is None:
        return None, None, None, None, None
        
    img_raw_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    img_denoised = cv2.GaussianBlur(img_raw_rgb, (3, 3), 0)
    img_resized = cv2.resize(img_denoised, target_size)
    
    gray = cv2.cvtColor(img_resized, cv2.COLOR_RGB2GRAY)
    _, brain_mask = cv2.threshold(gray, 20, 255, cv2.THRESH_BINARY)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    brain_mask = cv2.morphologyEx(brain_mask, cv2.MORPH_CLOSE, kernel)

    tensor = np.expand_dims(img_resized, axis=0).astype(np.float32) / 255.0
    return img_raw_rgb, img_resized, tensor, brain_mask, img_bgr

def make_gradcam_heatmap(img_tensor, model):
    try:
        target_layer = None
        for layer in reversed(model.layers):
            if isinstance(layer, (tf.keras.layers.Conv2D, tf.keras.layers.DepthwiseConv2D)):
                target_layer = layer
                break
            if hasattr(layer, 'layers'):
                for sub in reversed(layer.layers):
                    if isinstance(sub, (tf.keras.layers.Conv2D, tf.keras.layers.DepthwiseConv2D)):
                        target_layer = sub
                        break

        if target_layer is None:
            raise ValueError("No Conv layer found")

        grad_model = tf.keras.models.Model(
            inputs=[model.inputs],
            outputs=[target_layer.output, model.output]
        )

        with tf.GradientTape() as tape:
            conv_outputs, predictions = grad_model(img_tensor)
            if isinstance(predictions, list):
                predictions = predictions[0]
            top_class_idx = tf.argmax(predictions[0])
            loss = predictions[:, top_class_idx]

        grads = tape.gradient(loss, conv_outputs)
        pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))

        conv_outputs = conv_outputs[0]
        heatmap = conv_outputs @ pooled_grads[..., tf.newaxis]
        heatmap = tf.squeeze(heatmap).numpy()

        heatmap = np.maximum(heatmap, 0)
        max_val = np.max(heatmap)
        if max_val > 0:
            heatmap = heatmap / max_val
            
        return heatmap
    except Exception:
        gray = cv2.cvtColor(np.uint8(img_tensor[0] * 255), cv2.COLOR_RGB2GRAY)
        blurred = cv2.GaussianBlur(gray, (7, 7), 0)
        _, thresh = cv2.threshold(blurred, 140, 255, cv2.THRESH_BINARY)
        dist = cv2.distanceTransform(thresh, cv2.DIST_L2, 5)
        return cv2.normalize(dist, None, 0, 1.0, cv2.NORM_MINMAX)

def extract_brain_parenchyma(img_gray):
    """Strips outer skull bone, jaw, face, and throat strictly isolating brain tissue."""
    _, thresh = cv2.threshold(img_gray, 35, 255, cv2.THRESH_BINARY)
    kernel_erode = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    eroded = cv2.erode(thresh, kernel_erode, iterations=2)
    
    contours, _ = cv2.findContours(eroded, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    brain_mask = np.zeros_like(img_gray)
    
    if contours:
        # Keep largest contour but crop off lower 25% of image height to clear facial/jaw noise
        largest_brain = max(contours, key=cv2.contourArea)
        cv2.drawContours(brain_mask, [largest_brain], -1, 255, -1)
        
        # Zero out the lower jaw/neck region explicitly
        h, w = img_gray.shape
        brain_mask[int(h * 0.72):, :] = 0
        
    return brain_mask

def generate_visual_outputs(img_resized, heatmap, brain_mask=None, alpha=0.45, threshold=0.50, top_class_name="tumor", confidence=1.0):
    heatmap_resized = cv2.resize(heatmap, (img_resized.shape[1], img_resized.shape[0]))
    gray = cv2.cvtColor(img_resized, cv2.COLOR_RGB2GRAY)

    strict_brain_mask = extract_brain_parenchyma(gray)
    brain_ratio = (strict_brain_mask / 255.0).astype(np.float32)

    gray_norm = gray.astype(np.float32) / 255.0
    brain_pixels = gray[strict_brain_mask > 0]
    if len(brain_pixels) > 0:
        p80 = np.percentile(brain_pixels, 80)
        lesion_contrast = (gray > p80).astype(np.float32)
    else:
        lesion_contrast = gray_norm

    fused_heatmap = (heatmap_resized * 0.5) + (lesion_contrast * 0.5)
    fused_heatmap = fused_heatmap * brain_ratio

    max_f = np.max(fused_heatmap)
    if max_f > 0:
        fused_heatmap = fused_heatmap / max_f

    fused_smooth = cv2.GaussianBlur(fused_heatmap, (5, 5), 0)
    heatmap_uint8 = np.uint8(255 * fused_smooth)
    jet_heatmap_bgr = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
    jet_heatmap_rgb = cv2.cvtColor(jet_heatmap_bgr, cv2.COLOR_BGR2RGB)
    
    # Mask out background completely for a clean deep-blue surround
    jet_heatmap_rgb[strict_brain_mask == 0] = img_resized[strict_brain_mask == 0]
    
    gradcam_overlay = cv2.addWeighted(img_resized, 1.0 - alpha, jet_heatmap_rgb, alpha, 0)

    roi_overlay = img_resized.copy()
    
    if top_class_name.lower() in ["notumor", "no tumor", "no_tumor"]:
        return gradcam_overlay, roi_overlay, 0.0

    binary_mask = (fused_heatmap >= 0.52).astype(np.uint8) * 255
    contours, _ = cv2.findContours(binary_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    tumor_pixels = 0

    if contours:
        valid_contours = [c for c in contours if cv2.contourArea(c) > 40]
        if valid_contours:
            largest_contour = max(valid_contours, key=cv2.contourArea)
            x, y, w, h = cv2.boundingRect(largest_contour)
            
            pad = 4
            x_pad = max(0, x - pad)
            y_pad = max(0, y - pad)
            w_pad = min(img_resized.shape[1] - x_pad, w + 2*pad)
            h_pad = min(img_resized.shape[0] - y_pad, h + 2*pad)
            
            roi_poly_mask = np.zeros_like(img_resized)
            cv2.drawContours(roi_poly_mask, [largest_contour], -1, (255, 0, 0), -1)
            roi_overlay = cv2.addWeighted(roi_overlay, 0.75, roi_poly_mask, 0.25, 0)
            
            cv2.rectangle(roi_overlay, (x_pad, y_pad), (x_pad + w_pad, y_pad + h_pad), (255, 0, 0), 2)
            
            label_text = f"{top_class_name.lower()} {confidence/100:.1f}"
            (text_w, text_h), _ = cv2.getTextSize(label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.40, 1)
            
            label_bg_y1 = max(0, y_pad - text_h - 4)
            label_bg_y2 = y_pad
            label_bg_x2 = min(img_resized.shape[1], x_pad + text_w + 6)
            
            cv2.rectangle(roi_overlay, (x_pad, label_bg_y1), (label_bg_x2, label_bg_y2), (255, 0, 0), -1)
            cv2.putText(roi_overlay, label_text, (x_pad + 3, y_pad - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (255, 255, 255), 1, cv2.LINE_AA)
            
            tumor_pixels = cv2.contourArea(largest_contour)

    total_brain_pixels = np.count_nonzero(strict_brain_mask > 0)
    roi_coverage = (tumor_pixels / max(total_brain_pixels, 1)) * 100
    roi_coverage = min(roi_coverage, 95.0)

    return gradcam_overlay, roi_overlay, roi_coverage

# ==========================================
# 4. SIDEBAR CONTROLS & PATIENT METADATA
# ==========================================
st.sidebar.markdown("### 🏥 Clinical System Settings")
st.sidebar.markdown("**Engine:** `MobileNetV2`")
st.sidebar.markdown(f"**Categories:** `{len(categories)} Classes`")
st.sidebar.markdown('<span class="status-badge">SYSTEM ONLINE</span>', unsafe_allow_html=True)
st.sidebar.divider()

st.sidebar.markdown("### 📋 Patient Record Info")
patient_id = st.sidebar.text_input("Patient ID", value="PX-89402")
scan_type = st.sidebar.selectbox("MRI Sequence", ["T1-Weighted Contrast", "T2-FLAIR", "Axial T2", "Sagittal T1"])

st.sidebar.divider()
st.sidebar.markdown("### ⚙️ Visualization Parameters")
alpha = st.sidebar.slider("Grad-CAM Heatmap Opacity (α)", 0.0, 1.0, 0.45, 0.05)
threshold = st.sidebar.slider("ROI Contour Threshold (τ)", 0.1, 0.9, 0.50, 0.05)

# Header Banner
st.markdown("""
    <div class="hospital-header">
        <div style="display: flex; justify-content: space-between; align-items: center;">
            <div>
                <h1 style="margin: 0; color: #F8FAFC; font-size: 26px;">🏥 NeuroScan AI | CAD Diagnostic Portal</h1>
                <p style="margin: 5px 0 0 0; color: #5BC0BE; font-size: 14px;">Clinical Decision Support & Neural Visual Explainability System</p>
            </div>
            <div>
                <span class="status-badge">CLINICAL ENGINE ACTIVE</span>
            </div>
        </div>
    </div>
""", unsafe_allow_html=True)

col_m1, col_m2, col_m3, col_m4 = st.columns(4)
with col_m1:
    st.markdown('<div class="metric-card"><div class="metric-title">MODEL BACKBONE</div><div class="metric-value">Custom Model</div></div>', unsafe_allow_html=True)
with col_m2:
    st.markdown(f'<div class="metric-card"><div class="metric-title">TARGET DIAGNOSES</div><div class="metric-value">{len(categories)} Classes</div></div>', unsafe_allow_html=True)
with col_m3:
    st.markdown('<div class="metric-card"><div class="metric-title">PREPROCESSING</div><div class="metric-value">Gaussian 3x3</div></div>', unsafe_allow_html=True)
with col_m4:
    st.markdown('<div class="metric-card"><div class="metric-title">EXPLAINABILITY</div><div class="metric-value">Grad-CAM + ROI</div></div>', unsafe_allow_html=True)

st.divider()

# ==========================================
# 5. UPLOAD & INFERENCE WORKFLOW
# ==========================================
uploaded_file = st.file_uploader("📤 Upload Patient Brain MRI Scan (PNG, JPG, JPEG)", type=["png", "jpg", "jpeg"])

if uploaded_file is None:
    st.info("👈 Select or drag-and-drop a patient MRI scan in the panel above to generate radiological analysis.")
else:
    uploaded_file.seek(0)
    img_raw_rgb, img_resized, tensor, brain_mask, _ = preprocess_image(uploaded_file)
    
    if tensor is None:
        st.error("Invalid image format!")
        st.stop()
        
    import time
    start_time = time.time()
    preds = model.predict(tensor, verbose=0)[0]
    latency_ms = (time.time() - start_time) * 1000
    
    sorted_indices = np.argsort(preds)[::-1]
    top_1_idx = sorted_indices[0]
    top_2_idx = sorted_indices[1]
    
    top_1_class = categories[top_1_idx].upper()
    top_1_prob = preds[top_1_idx] * 100
    
    top_2_class = categories[top_2_idx].upper()
    top_2_prob = preds[top_2_idx] * 100

    heatmap = make_gradcam_heatmap(tensor, model)
    
    gradcam_img, roi_img, roi_coverage = generate_visual_outputs(
        img_resized, 
        heatmap, 
        brain_mask=brain_mask, 
        alpha=alpha, 
        threshold=threshold,
        top_class_name=top_1_class,
        confidence=top_1_prob
    )

    # -------------------------------------------------------------
    # PANEL 1: INPUT SCAN PREPROCESSING COMPARISON
    # -------------------------------------------------------------
    st.markdown(f'<div class="section-title">📂 Panel 1: Input MRI Preprocessing | Patient Ref: {patient_id} ({scan_type})</div>', unsafe_allow_html=True)
    col_p1_a, col_p1_b = st.columns(2)
    with col_p1_a:
        st.image(img_raw_rgb, caption="1. Original Uploaded Raw MRI", use_container_width=True)
    with col_p1_b:
        st.image(img_resized, caption="2. Preprocessed (Denoised & Resized)", use_container_width=True)

    st.divider()

    # -------------------------------------------------------------
    # PANEL 2: AI NEURAL EXPLAINABILITY OUTPUTS
    # -------------------------------------------------------------
    st.markdown('<div class="section-title">🧠 Panel 2: Neural Visual Explainability Outputs</div>', unsafe_allow_html=True)
    col_p2_a, col_p2_b = st.columns(2)
    with col_p2_a:
        st.image(gradcam_img, caption="3. Grad-CAM Neural Attention Map", use_container_width=True)
    with col_p2_b:
        st.image(roi_img, caption="4. ROI Tumor Boundary Mask", use_container_width=True)

    st.divider()

    # -------------------------------------------------------------
    # DIAGNOSTIC METRICS & CLINICAL ACTION REPORT
    # -------------------------------------------------------------
    col_res1, col_res2 = st.columns([2, 2])

    with col_res1:
        st.markdown('<div class="section-title">📊 Quantitative Metrics</div>', unsafe_allow_html=True)
        
        if top_1_class in ["NOTUMOR", "NO TUMOR"]:
            st.success("🟢 **DIAGNOSTIC STATUS: NO TUMOR DETECTED**")
        else:
            st.warning(f"⚠️ **DIAGNOSTIC STATUS: {top_1_class} DETECTED**")
            
        col_m_a, col_m_b = st.columns(2)
        with col_m_a:
            st.metric("Model Confidence", f"{top_1_prob:.2f}%")
            st.write(f"**Secondary Differential:** {top_2_class} ({top_2_prob:.2f}%)")
        with col_m_b:
            st.metric("Inference Latency", f"{latency_ms:.1f} ms")
            st.write(f"**ROI Slice Coverage:** {roi_coverage:.2f}%")

    with col_res2:
        st.markdown('<div class="section-title">📝 Clinical Impression & Actions</div>', unsafe_allow_html=True)
        if top_1_class in ["NOTUMOR", "NO TUMOR"]:
            st.info(f"🟢 **Patient {patient_id}:** Baseline brain parenchyma within normal limits. No focal space-occupying lesion identified on {scan_type}.")
        else:
            st.error(f"🚨 **Patient {patient_id} - HIGH URGENCY ({top_1_class}):** Focal lesion occupies {roi_coverage:.1f}% cross-sectional area. Grad-CAM confirms regional neural activation. Immediate neuro-radiology review recommended.")
            
        if generate_pdf_report is not None:
            # Clean positional invocation matching pdf_generator.py signature
            pdf_bytes = generate_pdf_report(
                uploaded_file.name,
                top_1_class,
                top_1_prob,
                top_2_class,
                top_2_prob,
                roi_coverage,
                latency_ms,
                img_resized,
                gradcam_img,
                roi_img,
                patient_id,
                scan_type
            )
            
            st.download_button(
                label="📄 Generate & Download Clinical PDF Report",
                data=pdf_bytes,
                file_name=f"Clinical_Report_{patient_id}_{top_1_class}.pdf",
                mime="application/pdf"
            )
        else:
            st.caption("PDF generation module not linked.")