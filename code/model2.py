import os
import torch
import torch.nn as nn
import torchvision.transforms as transforms
import numpy as np
import matplotlib.pyplot as plt
import timm
from PIL import Image
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image

def reshape_transform(tensor, height=7, width=7):
    """
    Reshapes the 3D tensor sequence from Swin Transformer blocks 
    back into a 4D spatial grid map for Grad-CAM processing.
    """
    if len(tensor.shape) == 4:
        return tensor.permute(0, 3, 1, 2)
    elif len(tensor.shape) == 3:
        B, N, C = tensor.shape
        result = tensor.reshape(B, height, width, C)
        return result.permute(0, 3, 1, 2)
    return tensor

def main():
    # 1. Hardware Configuration
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[*] Executing pipeline on device target: {device}")
    
    # 2. File Parameters and Absolute Path Resolution
    script_dir = os.path.dirname(os.path.abspath(__file__))
    checkpoint_path = os.path.join(script_dir, "best_ensemble_model_1.pth") 
    image_path = os.path.join(script_dir, "oop.jpg")                           
    
    class_names = ["Authentic Image", "Tampered Image"]

    # 3. Model Architecture Instantiation
    print("[*] Initializing Swin Tiny Architecture...")
    model = timm.create_model("swin_tiny_patch4_window7_224", pretrained=False, num_classes=2)
    
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"[!] Target weights file missing at track: '{checkpoint_path}'")
        
    print(f"[*] Loading state weights dictionary from: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['swin_model'])
    model = model.to(device)
    model.eval()

    # 4. Input Normalization Pipeline
    test_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    if not os.path.exists(image_path):
        raise FileNotFoundError(f"[!] Input verification target image missing: '{image_path}'")

    # 5. Image Preprocessing
    rgb_img = Image.open(image_path).convert("RGB")
    input_tensor = test_transform(rgb_img).unsqueeze(0).to(device)

    # 6. Model Inference Evaluation
    with torch.no_grad():
        output = model(input_tensor)
        probabilities = torch.softmax(output, dim=1)[0]
        
    pred_class_id = torch.argmax(probabilities).item()
    pred_class_name = class_names[pred_class_id]
    pred_confidence = probabilities[pred_class_id].item() * 100

    print("\n" + "="*50)
    print(f" Prediction: {pred_class_name}")
    print(f" Confidence: {round(pred_confidence, 2)}%")
    print("="*50 + "\n")

    # 7. Grad-CAM Mapping for Swin Transformer Attention Block
    print("[*] Processing Attention Feature Maps via target layer norm...")
    target_layers = [model.layers[-1].blocks[-1].norm1]
    
    cam = GradCAM(model=model, target_layers=target_layers, reshape_transform=reshape_transform)
    grayscale_cam = cam(input_tensor=input_tensor, targets=None)[0, :]

    # 8. Render Visualizations 
    img_resized = rgb_img.resize((224, 224))
    img_array = np.float32(img_resized) / 255.0
    visualization = show_cam_on_image(img_array, grayscale_cam, use_rgb=True)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 6))

    ax1.imshow(img_resized)
    ax1.set_title("Input Test Image", fontsize=12, fontweight='bold')
    ax1.axis("off")

    ax2.imshow(visualization)
    ax2.set_title(f"Grad-CAM Map ({pred_class_name}: {round(pred_confidence, 2)}%)", fontsize=12, fontweight='bold')
    ax2.axis("off")

    plt.tight_layout()
    output_plot_path = os.path.join(script_dir, "swin_inference_report.png")
    plt.savefig(output_plot_path, dpi=300)
    print(f"[+] Output analytical report saved as: {output_plot_path}")
    plt.show()

if __name__ == "__main__":
    main()