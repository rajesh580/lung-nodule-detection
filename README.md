# Lung Nodule Detection in CT Images Using Deep Learning

## Overview

This project implements a hybrid deep learning framework for automated detection and classification of pulmonary nodules in Computed Tomography (CT) images. The system combines **Convolutional Neural Networks (ResNet18)** for local feature extraction with **Vision Transformers (ViT)** for global contextual modeling.

The framework addresses high false-positive rates and class imbalance through advanced preprocessing and the Synthetic Minority Oversampling Technique (SMOTE), providing a reliable Computer-Aided Diagnosis (CAD) system to support clinical decision-making in early lung cancer detection.

## Key Features

- **Advanced Preprocessing:** Automated DICOM/PNG/JPG parsing, anisotropic diffusion filtering, CLAHE contrast enhancement, and morphological lung region segmentation.
- **Class Balancing:** Implements SMOTE to address class imbalance between benign and malignant nodules.
- **Hybrid Architecture:** Integrates ResNet18 (CNN) with Vision Transformer (ViT) encoder.
- **Interactive Web Interface:** Streamlit-based application for CT scan analysis with real-time diagnostic predictions and confidence scores.

## Dataset

The project utilizes the **Chest CT-Scan Dataset** (`mohamedhanyyy/chest-ctscan-images`) sourced from Kaggle. The dataset contains CT scan image slices categorized into **Normal (Benign)** and **Cancerous (Malignant)** classes. All images are dynamically loaded and normalized to a 0.0 - 1.0 scale to ensure numerical stability during training.

## Architecture & Methodology

The framework combines classical computer vision with state-of-the-art deep learning techniques:

### Image Preprocessing
- **Gaussian Filtering:** Noise reduction on medical images
- **CLAHE (Contrast Limited Adaptive Histogram Equalization):** Enhanced visualization of lung structures
- **Otsu's Thresholding & Morphological Opening:** Lung region segmentation and ROI isolation

### Class Balancing
**SMOTE (Synthetic Minority Over-sampling Technique)** generates synthetic examples for minority classes to eliminate bias and ensure balanced training data.

### Feature Extraction & Modeling
- **ResNet18 (CNN):** Frozen backbone network for high-level local feature extraction from CT scans
- **Vision Transformer (ViT):** Self-attention mechanisms for global spatial relationship analysis and feature sequence modeling

### Training Configuration
- **Optimizer:** Adam (learning rate: 1e-4)
- **Loss Function:** CrossEntropyLoss

## Dependencies

Key libraries and their purposes:

| Library | Purpose |
|---------|----------|
| **PyTorch** (`torch`, `torch.nn`, `torch.optim`) | Deep learning framework for model definition and training |
| **OpenCV** (`cv2`) | Image processing and manipulation |
| **NumPy** | Numerical computations and array operations |
| **torchvision** | Pre-trained models and vision utilities |
| **scikit-learn** | Data splitting, metrics, and preprocessing |
| **imbalanced-learn** | SMOTE implementation for class balancing |
| **Streamlit** | Web-based interactive interface |
| **pydicom** | DICOM medical image format parsing |
| **Pillow** (`PIL`) | Image rendering and manipulation |
| **Kaggle API** | Dataset downloading and authentication |
| **Requests** | HTTP library for API communication |

## Installation & Setup

### 1. System Requirements

- Python 3.8 or higher
- CUDA support recommended for GPU acceleration (optional)
- Kaggle API credentials configured locally

### 2. Install Dependencies

Install the required packages:

```bash
pip install -r requirements.txt
```

### 3. Download the Dataset

Download the CT scan dataset using the provided script (requires configured Kaggle API credentials):

```bash
python download_dataset.py
```

This downloads images to the `Lung_CT_Dataset` folder.

### 4. Train the Model

Execute the training pipeline:

```bash
python model.py
```

The script processes images, balances classes using SMOTE, and trains the CNN-ViT hybrid network. The trained model is saved as `lung_nodule_model.pth`.

### 5. Launch the Web Interface

Start the interactive diagnostic system:

```bash
streamlit run app.py
```

The application opens in your browser, allowing you to upload CT images and receive immediate diagnostic predictions with confidence scores.

## Performance & Validation

The model is evaluated using cross-validation metrics including accuracy, sensitivity (recall), specificity, and ROC-AUC scores. The framework demonstrates significant reduction in false-positive rates while maintaining high fidelity in malignant nodule classification, supporting early clinical intervention.

---
*Disclaimer: This tool is built for research and educational purposes and should not replace professional medical diagnosis.*