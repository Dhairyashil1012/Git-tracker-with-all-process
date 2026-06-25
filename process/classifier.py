import os
import cv2
import numpy as np
import onnxruntime as ort

# ==========================================
# MODEL PATHS
# ==========================================

MODEL_DIR = "process/models"

MODEL_PATH = os.path.join(
    MODEL_DIR,
    "final_model.onnx"
)

LABEL_PATH = os.path.join(
    MODEL_DIR,
    "labels.txt"
)

# ==========================================
# CREATE ONNX SESSION
# ==========================================

available_providers = ort.get_available_providers()

if "CUDAExecutionProvider" in available_providers:

    PROVIDER = ["CUDAExecutionProvider"]

else:

    PROVIDER = ["CPUExecutionProvider"]

print(f"\nUsing ONNX Provider : {PROVIDER[0]}")

session = ort.InferenceSession(
    MODEL_PATH,
    providers=PROVIDER
)

# ==========================================
# LOAD LABELS
# ==========================================

with open(LABEL_PATH, "r") as f:

    labels = [
        line.strip()
        for line in f
        if line.strip()
    ]

print(f"Loaded {len(labels)} labels")

# ==========================================
# CACHE INPUT NAME
# ==========================================

input_name = session.get_inputs()[0].name

# ==========================================
# CLASSIFICATION
# ==========================================

def classify(crop):

    try:

        if crop is None or crop.size == 0:
            return "Unknown"

        crop = cv2.resize(
            crop,
            (224, 224)
        )

        crop = crop.astype(np.float32)

        crop /= 255.0

        crop = np.transpose(
            crop,
            (2, 0, 1)
        )

        crop = np.expand_dims(
            crop,
            axis=0
        )

        output = session.run(
            None,
            {
                input_name: crop
            }
        )[0]

        pred_idx = int(np.argmax(output))

        if pred_idx >= len(labels):
            return "Unknown"

        return labels[pred_idx]

    except Exception as e:

        print(f"Classification Error : {e}")

        return "Unknown"