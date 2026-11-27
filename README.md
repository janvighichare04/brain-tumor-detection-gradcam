# 🧠 NeuroScan AI | Clinical CAD Diagnostic Portal

An end-to-end Computer-Aided Diagnostic (CAD) system designed for brain MRI classification, Grad-CAM neural attention localization, and automated clinical reporting.

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?style=for-the-badge&logo=python)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-orange?style=for-the-badge&logo=tensorflow)
![Streamlit](https://img.shields.io/badge/Streamlit-1.x-red?style=for-the-badge&logo=streamlit)
![OpenCV](https://img.shields.io/badge/OpenCV-4.x-green?style=for-the-badge&logo=opencv)

---

## 📸 Key Features

* **Hospital-Grade Responsive UI**: Dark-themed, high-contrast dashboard with responsive container caps optimized for displays above $1300\times1000$ resolutions.
* **Multi-Modal Visual Explainability**: 
  * **Panel 1**: Side-by-side comparison of Raw Uploaded MRI vs. Gaussian Denoised & Stripped Preprocessed input.
  * **Panel 2**: Fused Grad-CAM Attention Map (`COLORMAP_JET`) with Morphological Skull-Stripping alongside an exact ROI Bounding Box Mask.
* **Metadata-Driven PDF Diagnostic Reports**: Automated ReportLab PDF generation baking patient identification, scan sequence, model confidence scores, cross-sectional tumor area coverage, and visual overlays into a formal document.
* **Multi-Class Tumor Diagnostics**: Detects and differentiates between `Glioma`, `Meningioma`, `Pituitary`, and `No Tumor` conditions.

---

## 📁 Repository Structure

```text
├── app.py                   # Main Streamlit web application & UI pipeline
├── train_model.py           # Deep learning fine-tuning pipeline (MobileNetV2)
├── pdf_generator.py         # ReportLab clinical PDF generator module
├── brain_tumor_model.h5     # Trained Keras model weights (MobileNetV2)
├── categories.npy           # Dynamic array storing category class names
├── requirements.txt         # Required Python dependencies
└── README.md                # Project documentation
```

---

## 🛠️ Tech Stack & Architecture

* **Model Backbone**: Transfer Learning via **MobileNetV2** pre-trained on ImageNet.
* **Frontend UI**: **Streamlit** with custom CSS grid containers.
* **Computer Vision**: **OpenCV**, **PIL**, and **NumPy** for morphological filtering and contour detection.
* **Document Engine**: **ReportLab** for building PDF documents.

---

## 🚀 Quick Start Guide

### 1. Prerequisites
Ensure Python 3.10 or higher is installed on your system.

### 2. Clone Repository & Install Dependencies
```bash
git clone https://github.com/your-username/neuroscan-ai.git
cd neuroscan-ai

# Install required Python packages
pip install tensorflow opencv-python-headless streamlit reportlab matplotlib seaborn scikit-learn pillow
```

### 3. Model Training (Optional)
If `brain_tumor_model.h5` is already present, you can skip this step. Otherwise, train the backbone locally or on Google Colab:
```bash
python train_model.py
```

### 4. Run the CAD Diagnostic Portal
Launch the Streamlit interactive dashboard:
```bash
streamlit run app.py
```

Open your web browser and navigate to `http://localhost:8501`.

---

## 📊 Evaluation & Metrics

The system logs key quantitative metrics during training and live inference:
* **Inference Latency**: Real-time milliseconds per image slice prediction.
* **Cross-Sectional Lesion Coverage**: Percentage area of localized mass relative to interior brain parenchyma.
* **Model Explainability**: Layer-wise gradient extraction targeting the final Convolutional layer.

---

## 🏥 Clinical Workflow

1. **Upload Scan**: Drag and drop a patient brain MRI (`PNG`, `JPG`, `JPEG`).
2. **Metadata Input**: Enter Patient ID and select the MRI Sequence type (e.g., `T1-Weighted Contrast`).
3. **Analyze Results**: Review the two dual comparison panels and diagnostic metrics.
4. **Generate Report**: Download the formal PDF report for radiological attestation.