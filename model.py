import os
import cv2
import numpy as np
import pydicom
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from torchvision.models import resnet18
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, recall_score, roc_auc_score, confusion_matrix
from imblearn.over_sampling import SMOTE

def preprocess_and_segment(image_path, target_size=(224, 224)):
    """
    Reads an image (DICOM, PNG, JPG), applies preprocessing and segments the lung region.
    """
    # 1. Image Acquisition
    if image_path.lower().endswith('.dcm'):
        dicom = pydicom.dcmread(image_path)
        image = dicom.pixel_array
    else:
        image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
        if image is None:
            return None
    
    # Normalize pixel intensity to 0-255
    image = cv2.normalize(image, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    
    # 2. Noise Reduction (Gaussian Filter)
    image = cv2.GaussianBlur(image, (5, 5), 0)
    
    # 3. Contrast Enhancement (CLAHE)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced_image = clahe.apply(image)
    
    # 4. Lung Region Segmentation (Thresholding & Morphological Operations)
    # Otsu's thresholding
    _, thresh = cv2.threshold(enhanced_image, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    
    # Refine boundaries with morphological opening
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    segmented_mask = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel)
    
    # Apply mask to the enhanced image
    lung_roi = cv2.bitwise_and(enhanced_image, enhanced_image, mask=segmented_mask)
    
    # Resize to match CNN input
    lung_roi = cv2.resize(lung_roi, target_size)
    
    return lung_roi

def prepare_data_loaders(X, y, batch_size=32):
    """
    Applies SMOTE to balance the dataset and prepares PyTorch DataLoaders.
    X: numpy array of shape (N, 224, 224)
    y: numpy array of shape (N,)
    """
    n_samples = X.shape[0]
    
    # Flatten images for SMOTE
    X_flat = X.reshape(n_samples, -1)
    
    # Apply SMOTE to balance the classes
    print("Applying SMOTE...")
    smote = SMOTE(random_state=42)
    X_resampled, y_resampled = smote.fit_resample(X_flat, y)
    
    # Reshape back to 2D images with 1 channel (grayscale)
    X_resampled = X_resampled.reshape(-1, 1, 224, 224)
    
    # Train-Validation split (80/20)
    X_train, X_val, y_train, y_val = train_test_split(
        X_resampled, y_resampled, test_size=0.2, random_state=42, stratify=y_resampled
    )
    
    # Convert to PyTorch tensors
    train_dataset = TensorDataset(torch.tensor(X_train, dtype=torch.float32), 
                                  torch.tensor(y_train, dtype=torch.long))
    val_dataset = TensorDataset(torch.tensor(X_val, dtype=torch.float32), 
                                torch.tensor(y_val, dtype=torch.long))
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    
    return train_loader, val_loader

class HybridCNNViT(nn.Module):
    def __init__(self, num_classes=2):
        super(HybridCNNViT, self).__init__()
        
        # --- Local Feature Extraction: CNN ---
        self.cnn = resnet18(pretrained=True)
        
        # FREEZE the pretrained CNN weights to drastically speed up training
        for param in self.cnn.parameters():
            param.requires_grad = False
            
        self.cnn.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.feature_extractor = nn.Sequential(*list(self.cnn.children())[:-2])
        
        # --- Global Contextual Modeling: Vision Transformer ---
        self.embedding_dim = 512
        self.transformer_layer = nn.TransformerEncoderLayer(
            d_model=self.embedding_dim, 
            nhead=8, 
            dim_feedforward=1024, 
            dropout=0.1, 
            batch_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(self.transformer_layer, num_layers=2)
        
        # --- Classification Head ---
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

def train_and_evaluate(model, train_loader, val_loader, epochs=10):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=1e-4)
    
    print(f"Training on {device}...")
    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()
        print(f"Epoch [{epoch+1}/{epochs}] - Loss: {running_loss/len(train_loader):.4f}")
    
    # Evaluation
    model.eval()
    all_preds, all_labels, all_probs = [], [], []
    with torch.no_grad():
        for images, labels in val_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            probs = torch.softmax(outputs, dim=1)[:, 1]
            preds = torch.argmax(outputs, dim=1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())
            
    accuracy = accuracy_score(all_labels, all_preds)
    sensitivity = recall_score(all_labels, all_preds)
    auc_roc = roc_auc_score(all_labels, all_probs)
    
    print("\n--- Final Model Evaluation ---")
    print(f"Accuracy:    {accuracy * 100:.2f}%")
    print(f"Sensitivity: {sensitivity * 100:.2f}%")
    print(f"AUC-ROC:     {auc_roc:.3f}")
    print(f"Confusion Matrix:\n{confusion_matrix(all_labels, all_preds)}")
    
    # Save the trained model so the UI can use it
    model_save_path = os.path.join(os.path.dirname(__file__), 'lung_nodule_model.pth')
    torch.save(model.state_dict(), model_save_path)
    print(f"\nModel successfully saved to: {model_save_path}")

if __name__ == "__main__":
    dataset_path = os.path.join(os.path.dirname(__file__), 'Lung_CT_Dataset')
    print(f"Loading real CT scan images from {dataset_path}...")
    
    X_data = []
    y_data = []
    
    # Traverse the downloaded dataset directory
    for root, dirs, files in os.walk(dataset_path):
        for file in files:
            if file.lower().endswith(('.png', '.jpg', '.jpeg')):
                file_path = os.path.join(root, file)
                
                # Label 0 for normal (benign), 1 for cancerous (malignant)
                label = 0 if 'normal' in root.lower() else 1
                    
                processed_img = preprocess_and_segment(file_path)
                
                if processed_img is not None:
                    X_data.append(processed_img)
                    y_data.append(label)
                    
    if len(X_data) == 0:
        print("No images found! Please ensure the dataset downloaded correctly.")
    else:
        print(f"Successfully loaded and preprocessed {len(X_data)} images.")
        # Normalize the pixel values to 0.0 - 1.0 (Crucial for Neural Networks)
        X_data = np.array(X_data, dtype=np.float32) / 255.0
        y_data = np.array(y_data, dtype=np.int64)
        
        train_loader, val_loader = prepare_data_loaders(X_data, y_data, batch_size=64)
        
        model = HybridCNNViT(num_classes=2)
        train_and_evaluate(model, train_loader, val_loader, epochs=10)
