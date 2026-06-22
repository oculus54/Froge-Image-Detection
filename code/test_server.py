import os
import sys

# Resolve current directory and append it to path
current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.append(current_dir)

from fastapi.testclient import TestClient
from server import app

client = TestClient(app)

image_path = os.path.join(current_dir, "iiu.jpg")
print(f"[*] Locating test image at: {image_path}")

if not os.path.exists(image_path):
    print("[!] Test image iiu.jpg not found.")
    sys.exit(1)

print("[*] Sending mock POST request to /analyze-frogery...")
try:
    with open(image_path, "rb") as f:
        response = client.post("/analyze", files={"file": ("iiu.jpg", f, "image/jpeg")})
    
    print(f"\n[+] Response Status: {response.status_code}")
    print(f"[+] Response JSON keys: {list(response.json().keys()) if response.status_code == 200 else 'N/A'}")
    if response.status_code != 200:
        print(f"[!] Error Response: {response.text}")
except Exception as e:
    print(f"[!] TestClient exception: {str(e)}")
