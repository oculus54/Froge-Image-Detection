# 🐸 Frogery-V1: Image Forgery & Tampering Detection

Frogery-V1 is an **Image Forgery Detection** pipeline that classifies images as *Authentic* or *Tampered* using a fine-tuned **Swin Transformer** (Swin Tiny) architecture trained on the CASIA 2.0 image tampering dataset. 

It provides both a command-line inference script with **Grad-CAM** attention mapping and a **FastAPI** backend server to connect seamlessly with React or other frontends.

---

## ✨ Features

- **High-Performance Classification:** Fine-tuned Swin Transformer (`swin_tiny_patch4_window7_224`) model weights.
- **Explainable AI (Grad-CAM):** Generates attention heatmaps highlighting modified/tampered regions of the image to show *why* the model made its decision.
- **Production-Ready API:** FastAPI server with CORS enabled to serve requests from a web client.
- **Dataset Integration:** Simple script to pull the CASIA 2.0 dataset from Kaggle.

---

## 🛠️ Tech Stack & Dependencies

- **Framework:** PyTorch & Torchvision
- **Model Registry:** Timm (Hugging Face PyTorch Image Models)
- **API Server:** FastAPI & Uvicorn
- **Visualization:** PyTorch Grad-CAM, Matplotlib, OpenCV, Pillow

---

## 📂 Project Structure

```text
├── code/
│   ├── best_ensemble_model_1.pth  # Fine-tuned Swin Transformer model weights (Git LFS)
│   ├── server.py                 # FastAPI backend server
│   ├── model2.py                 # Standalone inference & Grad-CAM visualizer
│   ├── model_test.py             # Alternative test / evaluation script
│   ├── data_load2.py             # Kaggle CASIA 2.0 dataset downloader
│   └── .gitattributes            # Git LFS tracking configuration
├── requirements.txt              # Project package dependencies
└── .gitignore                    # Git ignore file configured for code-only tracking
```

---

## 🚀 Getting Started

### 1. Prerequisites
Make sure you have Python 3.8+ installed.

### 2. Setup Virtual Environment
Run the following commands in your terminal:
```bash
# Create a virtual environment
python -m venv venv

# Activate the virtual environment
# On Windows (PowerShell):
.\venv\Scripts\Activate.ps1
# On Windows (CMD):
.\venv\Scripts\activate.bat
# On macOS/Linux:
source venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

---

## 💻 How to Use

### Run Standalone Inference (with Grad-CAM Plot)
To run a test prediction and save a Grad-CAM visualization report (`swin_inference_report.png`), execute:
```bash
python code/model2.py
```

### Start the FastAPI Backend Server
To launch the server so your React application can communicate with the model:
```bash
uvicorn code.server:app --reload --port 8000
```
- The backend will start on: `http://127.0.0.1:8000`
- Interactive API documentation will be available at: `http://127.0.0.1:8000/docs`

---

## 📡 API Endpoint Details

### **POST** `/analyze`
Uploads an image to classify and receives the predicted status, confidence levels, and a Grad-CAM heatmap.

- **Request:** `multipart/form-data` with a `file` field.
- **Response Format:**
```json
{
  "success": true,
  "prediction": "Tampered Image",
  "confidence": 98.45,
  "gradcam_base64": "data:image/png;base64,iVBORw0KGgo...",
  "probabilities": {
    "Authentic Image": 1.55,
    "Tampered Image": 98.45
  }
}
```

---

## 📦 Large File Tracking (Git LFS)
The model weights (`best_ensemble_model_1.pth`) are tracked using **Git LFS**. When cloning or pushing this repository, make sure you have Git LFS installed on your machine:
```bash
git lfs install
git lfs pull
```
