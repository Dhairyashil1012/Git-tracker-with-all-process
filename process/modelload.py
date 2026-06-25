import os
import torch
from ultralytics import YOLO

# ==========================================
# MODEL CONFIGURATION
# ==========================================

MODEL_DIR = "models"
MODEL_NAME = "yolo26n.pt"

MODEL_PATH = os.path.join(
    MODEL_DIR,
    MODEL_NAME
)

os.makedirs(
    MODEL_DIR,
    exist_ok=True
)

# ==========================================
# SELECT DEVICE
# ==========================================

DEVICE = torch.device(
    "cuda:0" if torch.cuda.is_available() else "cpu"
)

# ==========================================
# LOAD MODEL
# ==========================================

def load_model():

    print(f"\nLoading model : {MODEL_PATH}")

    model = YOLO(MODEL_PATH)

    model.to(DEVICE)

    print("Model loaded successfully.")
    print(f"Running on : {DEVICE}")

    if DEVICE.type == "cuda":
        print(f"GPU : {torch.cuda.get_device_name(0)}")

    print()

    return model