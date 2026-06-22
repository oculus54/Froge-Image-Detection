import os
import cv2
import torch
import torch.nn as nn
import torchvision.transforms as transforms
import numpy as np
import matplotlib.pyplot as plt
import timm
from PIL import Image
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

def main():
    # 1. Force exact configuration configuration parameters matching notebook
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[*] Running model inference engine on execution device: {device}")
    
    IMG_SIZE = 224
    checkpoint_path = "D:\DownLoads\truthlens-react\Frogery-V1\model\best_ensemble_model_1.pth"  # Ensure your model file is in the same folder
    image_path = "img.jpg"                 # Change this to your verification image path
    
    classes = {
        0: "Authentic Image",
        1: "Tampered Image"
    }

    # 2. Reconstruct exactly identical Model Framework Architectures
    print("[*] Instantiating Network backbones (EfficientNetV2 + Swin Tiny)...")
    efficientnet_model = timm.create_model('tf_efficientnetv2_b0', pretrained=False, num_classes=2)
    swin_model = timm.create_model('swin_tiny_patch4_window7_224', pretrained=False, num_classes=2)
    
    # 3. Safe unpack mapped context components from complete dictionary bundle
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"[!] Error: Could not locate weight dictionary model checkpoint artifact path: '{checkpoint_path}'")
        
    print(f"[*] Extracting weight weights matrices profiles directly from bundle checkpoint reference: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location=device)
    
    efficientnet_model.load_state_dict(checkpoint['efficientnet_model'])
    swin_model.load_state_dict(checkpoint['swin_model'])
    
    efficientnet_model = efficientnet_model.to(device)
    swin_model = swin_model.to(device)
    
    efficientnet_model.eval()
    swin_model.eval()
    print("[+] Model structures successfully mapped into active memory inside validation state.")

    # 4. Standard validation image transformations mapping rules context
    test_transform = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    if not os.path.exists(image_path):
        raise FileNotFoundError(f"[!] Target verification image missing at location index context path: '{image_path}'")

    # 5. Read baseline frames for output array and tensor maps tracking
    original = cv2.imread(image_path)
    original = cv2.cvtColor(original, cv2.COLOR_BGR2RGB)
    original_resized = cv2.resize(original, (IMG_SIZE, IMG_SIZE))
    rgb_float = np.float32(original_resized) / 255.0

    pil_img = Image.fromarray(original)
    input_tensor = test_transform(pil_img).unsqueeze(0).to(device)

    # 6. Mathematical implementation ensemble probability fusion step
    with torch.no_grad():
        eff_outputs = efficientnet_model(input_tensor)
        swin_outputs = swin_model(input_tensor)
        
        # Ensembling identical to the framework design equation
        outputs = (eff_outputs + swin_outputs) / 2
        probabilities = torch.softmax(outputs, dim=1)
        prediction = torch.argmax(probabilities, dim=1).item()
        confidence = probabilities[0][prediction].item()

    print("\n" + "="*50)
    print(f" Prediction Decision Outcome : {classes[prediction]}")
    print(f" Mathematical Confidence Track: {round(confidence * 100, 2)}%")
    print("="*50 + "\n")

    # 7. Generate Target GradCAM Heatmap using the Convolutional Base Head
    print("[*] Computing activation feature mappings patterns via target EfficientNet Conv Head...")
    targets = [ClassifierOutputTarget(prediction)]
    target_layers = [efficientnet_model.conv_head]
    
    cam = GradCAM(model=efficientnet_model, target_layers=target_layers)
    grayscale_cam = cam(input_tensor=input_tensor, targets=targets)[0]
    visualization = show_cam_on_image(rgb_float, grayscale_cam, use_rgb=True)

    # 8. Auxiliary Forensic Extraction Matrices Transformations (FFT Spectrum + Noise Residual)
    gray = cv2.cvtColor(original_resized, cv2.COLOR_RGB2GRAY)
    fft = np.fft.fft2(gray)
    fft_shift = np.fft.fftshift(fft)
    magnitude = 20 * np.log(np.abs(fft_shift) + 1)

    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    noise = cv2.absdiff(gray, blur)
    
    threshold_value = 0.45
    binary_mask = np.where(grayscale_cam > threshold_value, 255, 0).astype(np.uint8)

    # 9. Plural axis visual grid framework rendering execution
    print("[*] Generating forensic feature maps multi-axis evaluation panel grid...")
    plt.figure(figsize=(18, 10))

    plt.subplot(2, 3, 1)
    plt.imshow(original_resized)
    plt.title("Original Image (Resized)")
    plt.axis('off')

    plt.subplot(2, 3, 2)
    plt.imshow(visualization)
    plt.title("GradCAM Heatmap (EfficientNet Conv Head)")
    plt.axis('off')

    plt.subplot(2, 3, 3)
    plt.imshow(binary_mask, cmap='gray')
    plt.title(f"Tampered Mask Segmentation Bounds (Threshold > {threshold_value})")
    plt.axis('off')

    plt.subplot(2, 3, 4)
    plt.imshow(magnitude, cmap='gray')
    plt.title("Frequency Spectrum Distribution (FFT)")
    plt.axis('off')

    plt.subplot(2, 3, 5)
    plt.imshow(noise, cmap='gray')
    plt.title("Noise Residual Artifacts Map")
    plt.axis('off')

    plt.tight_layout()
    output_plot_name = "forensic_analysis_report.png"
    plt.savefig(output_plot_name, dpi=300)
    print(f"[+] Multi-spectral plot metrics maps successfully written onto file track: {output_plot_name}")
    plt.show()

if __name__ == '__main__':
    main()