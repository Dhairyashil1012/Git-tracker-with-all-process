from ultralytics import YOLO
import os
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



def load_model():


    model = YOLO(MODEL_PATH)

    print("Model loaded successfully.\n")

    return model
