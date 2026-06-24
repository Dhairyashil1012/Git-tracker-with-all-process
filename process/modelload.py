# from ultralytics import YOLO
# import os
# import shutil


# MODEL_DIR = "models"
# MODEL_NAME = "yolo26n.pt"  # change to a valid model

# MODEL_PATH = os.path.join(
#     MODEL_DIR,
#     MODEL_NAME
# )

# os.makedirs(
#     MODEL_DIR,
#     exist_ok=True
# )


# def load_model():

#     if not os.path.exists(MODEL_PATH):

#         print(f"[INFO] {MODEL_NAME} not found.")
#         print("[INFO] Downloading model...")

#         # Ultralytics automatically downloads
#         model = YOLO(MODEL_NAME)

#         downloaded_path = model.ckpt_path

#         if downloaded_path and os.path.exists(downloaded_path):
#             shutil.copy(
#                 downloaded_path,
#                 MODEL_PATH
#             )

#         print("[INFO] Download complete.")

#     model = YOLO(MODEL_PATH)

#     print("Model loaded successfully.")

#     return model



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