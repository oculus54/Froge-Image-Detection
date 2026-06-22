import io
import base64
import torch
import numpy as np
import timm
import torchvision.transforms as transforms
from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from PIL import Image
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
import os

# Initialize FastAPI app
app = FastAPI()

# Enable CORS for React frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Adjust this in production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize Model and Transforms Globally
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Loading model on {device}...")

script_dir = os.path.dirname(os.path.abspath(__file__))
checkpoint_path = os.path.join(script_dir, "best_ensemble_model_1.pth")

model = timm.create_model("swin_tiny_patch4_window7_224", pretrained=False, num_classes=2)
model.load_state_dict(torch.load(checkpoint_path, map_location=device)['swin_model'])
model = model.to(device)
model.eval()

test_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

class_names = ["Authentic Image", "Tampered Image"]
target_layers = [model.layers[-1].blocks[-1].norm1]

def reshape_transform(tensor, height=7, width=7):
    if len(tensor.shape) == 4:
        B, H, W, C = tensor.shape
        result = tensor.permute(0, 3, 1, 2)
        return result
    elif len(tensor.shape) == 3:
        B, N, C = tensor.shape
        result = tensor.reshape(B, height, width, C)
        result = result.permute(0, 3, 1, 2)
        return result
    return tensor

cam = GradCAM(model=model, target_layers=target_layers, reshape_transform=reshape_transform)

@app.post("/analyze")
async def analyze_image(file: UploadFile = File(...)):
    try:
        # Read image
        contents = await file.read()
        rgb_img = Image.open(io.BytesIO(contents)).convert("RGB")
        
        # Preprocess
        input_tensor = test_transform(rgb_img).unsqueeze(0).to(device)
        
        # Predict
        with torch.no_grad():
            output = model(input_tensor)
            probabilities = torch.softmax(output, dim=1)[0]
            
        pred_class_id = torch.argmax(probabilities).item()
        pred_class_name = class_names[pred_class_id]
        pred_confidence = probabilities[pred_class_id].item() * 100
        
        # Generate Grad-CAM
        grayscale_cam = cam(input_tensor=input_tensor, targets=None)[0, :]
        
        img_resized = rgb_img.resize((224, 224))
        img_array = np.float32(img_resized) / 255.0
        visualization = show_cam_on_image(img_array, grayscale_cam, use_rgb=True)
        
        # Convert visualization to base64
        vis_img = Image.fromarray((visualization * 255).astype(np.uint8))
        buffered = io.BytesIO()
        vis_img.save(buffered, format="PNG")
        vis_base64 = base64.b64encode(buffered.getvalue()).decode("utf-8")
        
        return JSONResponse({
            "success": True,
            "prediction": pred_class_name,
            "confidence": pred_confidence,
            "gradcam_base64": f"data:image/png;base64,{vis_base64}",
            "probabilities": {
                class_names[0]: probabilities[0].item() * 100,
                class_names[1]: probabilities[1].item() * 100,
            }
        })
        
    except Exception as e:
        return JSONResponse(status_code=500, content={"success": False, "error": str(e)})

@app.get("/")
def read_root():
    return {"status": "Frogery-V1 Backend is running."}
