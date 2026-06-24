import cv2
import numpy as np
import onnxruntime as ort

MODEL_PATH = r"D:\Dhairyashil Projects\Git-tracker-with-all-process\process\models\final_model.onnx"

LABEL_PATH = r"D:\Dhairyashil Projects\Git-tracker-with-all-process\process\models\labels.txt"

session = ort.InferenceSession(
    MODEL_PATH,
    providers=["CPUExecutionProvider"]
)

with open(LABEL_PATH, "r") as f:
    labels = [
        line.strip()
        for line in f.readlines()
        if line.strip()
    ]

print("\nLoaded Labels:")
for idx, label in enumerate(labels):
    print(f"{idx}: {label}")

print(
    "\nModel Input Shape:",
    session.get_inputs()[0].shape
)

print(
    "Model Output Shape:",
    session.get_outputs()[0].shape
)


def classify(crop):

    try:

        if crop is None:
            return "Unknown"

        if crop.size == 0:
            return "Unknown"

        crop = cv2.resize(
            crop,
            (224, 224)
        )

        crop = crop.astype(
            np.float32
        ) / 255.0

        crop = np.transpose(
            crop,
            (2, 0, 1)
        )

        crop = np.expand_dims(
            crop,
            axis=0
        )

        input_name = (
            session.get_inputs()[0].name
        )

        outputs = session.run(
            None,
            {input_name: crop}
        )

        output = outputs[0]

        pred_idx = int(
            np.argmax(output)
        )

        print(
            f"Prediction Index: {pred_idx}"
        )

        print(
            f"Labels Count: {len(labels)}"
        )

        if pred_idx >= len(labels):

            return (
                f"Class_{pred_idx}"
            )

        return labels[pred_idx]

    except Exception as e:

        print(
            f"Classification Error: {e}"
        )

        return "Unknown"