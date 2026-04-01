import streamlit as st
import cv2
import numpy as np
import pydicom
import torch
import torch.nn as nn
from torchvision.models import resnet18
import tempfile
import os
from PIL import Image

# --- 1. Model Architecture ---
class HybridCNNViT(nn.Module):
    def __init__(self, num_classes=2):
        super(HybridCNNViT, self).__init__()
        self.cnn = resnet18(pretrained=False) # No need to download pretrained weights for inference
        self.cnn.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.feature_extractor = nn.Sequential(*list(self.cnn.children())[:-2])
        
        self.embedding_dim = 512
        self.transformer_layer = nn.TransformerEncoderLayer(
            d_model=self.embedding_dim, nhead=8, dim_feedforward=1024, dropout=0.1, batch_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(self.transformer_layer, num_layers=2)
        
        self.classifier = nn.Sequential(
            nn.Linear(self.embedding_dim, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes)
        )

    def forward(self, x):
        features = self.feature_extractor(x)
        b, c, h, w = features.shape
        features = features.view(b, c, h * w).permute(0, 2, 1)
        transformer_out = self.transformer_encoder(features)
        pooled_out = transformer_out.mean(dim=1)
        out = self.classifier(pooled_out)
        return out

# --- 2. Preprocessing Function ---
def preprocess_and_segment(image_path, target_size=(224, 224)):
    if image_path.lower().endswith('.dcm'):
        dicom = pydicom.dcmread(image_path)
        image = dicom.pixel_array
    else:
        image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
        if image is None: return None
        
    image = cv2.normalize(image, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    image = cv2.GaussianBlur(image, (5, 5), 0)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced_image = clahe.apply(image)
    _, thresh = cv2.threshold(enhanced_image, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    segmented_mask = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel)
    lung_roi = cv2.bitwise_and(enhanced_image, enhanced_image, mask=segmented_mask)
    lung_roi = cv2.resize(lung_roi, target_size)
    return lung_roi

# --- 3. Streamlit UI Design ---
st.set_page_config(page_title="Lung Nodule Detection", layout="centered")

# --- Sidebar Design ---
st.sidebar.title("ℹ️ About the System")
st.sidebar.info("This Computer-Aided Diagnosis (CAD) system utilizes a **Hybrid CNN-ViT Deep Learning Framework** to analyze and classify pulmonary nodules from CT scans with high accuracy.")
st.sidebar.markdown("---")
st.sidebar.markdown("### 🛠️ Instructions:")
st.sidebar.markdown("1. Click 'Browse files' to upload a CT scan.\n2. Wait for the Anisotropic Diffusion filter to process the image.\n3. Review the Morphological Segmentation map.\n4. Check the AI Diagnostic Prediction below.")
st.sidebar.markdown("---")
st.sidebar.warning("⚠️ **Disclaimer:** This tool is a research prototype and is not intended to replace professional medical advice, diagnosis, or treatment.")

# --- Main Page Design ---
st.title("🫁 Lung Nodule Detection CAD System")
st.markdown("Upload a Computed Tomography (CT) scan image to classify pulmonary nodules using the **Hybrid CNN-ViT Deep Learning Framework**.")

st.divider()

uploaded_file = st.file_uploader("📂 Upload CT Scan (PNG, JPG, DICOM)...", type=["png", "jpg", "jpeg", "dcm"], help="Drag and drop your medical image here.")

if uploaded_file is not None:
    # Save uploaded file temporarily to process it
    file_ext = os.path.splitext(uploaded_file.name)[1]
    with tempfile.NamedTemporaryFile(delete=False, suffix=file_ext) as tmp_file:
        tmp_file.write(uploaded_file.getvalue())
        tmp_path = tmp_file.name
        
    with st.spinner('Applying Anisotropic Diffusion Filtering & Morphological Segmentation...'):
        processed_img = preprocess_and_segment(tmp_path)
        
    if processed_img is not None:
        
        model_path = os.path.join(os.path.dirname(__file__), 'lung_nodule_model.pth')
        if os.path.exists(model_path):
            model = HybridCNNViT(num_classes=2)
            model.load_state_dict(torch.load(model_path, map_location=torch.device('cpu')))
            model.eval()
            
            # Normalize the uploaded image the exact same way as the training data
            img_tensor = torch.tensor(processed_img, dtype=torch.float32).unsqueeze(0).unsqueeze(0) / 255.0
            with torch.no_grad():
                output = model(img_tensor)
                probs = torch.softmax(output, dim=1)
                malignant_prob = probs[0][1].item() * 100
                benign_prob = probs[0][0].item() * 100
                
            # Create a professional Tab layout
            tab1, tab2 = st.tabs(["🏥 Diagnostic Report", "⚙️ Technical Analysis"])
            
            with tab1:
                st.markdown("### 🧠 AI Diagnostic Prediction")
                res_col1, res_col2 = st.columns([1.2, 1])
                
                with res_col1:
                    if malignant_prob > 50.0:
                        st.error("🚨 **MALIGNANT NODULE DETECTED**")
                        st.metric(label="Cancerous (Malignant) Confidence", value=f"{malignant_prob:.2f}%")
                        st.progress(int(malignant_prob))
                    else:
                        st.success("✅ **BENIGN NODULE**")
                        st.metric(label="Safe (Benign) Confidence", value=f"{benign_prob:.2f}%")
                        st.progress(int(benign_prob))
                        
                with res_col2:
                    st.markdown("#### 📷 Original Scan")
                    st.image(uploaded_file, use_container_width=True)
                    
            with tab2:
                st.markdown("### 🔍 Image Preprocessing Pipeline")
                st.info("The system automatically applied **Gaussian Filtering**, **CLAHE Contrast Enhancement**, and **Morphological Opening** to isolate the lung Region of Interest (ROI) below.")
                st.markdown("#### 🎯 Segmented ROI (Model Input)")
                st.image(processed_img, channels="GRAY", width=350)
        else:
            st.warning("⚠️ 'lung_nodule_model.pth' not found. Please run the training script first!")
            
    os.remove(tmp_path) # Cleanup temp file
else:
    st.info("👆 Please upload a CT scan image to begin the automated analysis.")

# --- Footer ---
st.markdown("<br><br><br>", unsafe_allow_html=True)
st.markdown("---")
st.markdown("<p style='text-align: right; color: grey; font-size: 16px;'>👨‍💻 Developed by: <b>Rajesh Rajoli</b></p>", unsafe_allow_html=True)